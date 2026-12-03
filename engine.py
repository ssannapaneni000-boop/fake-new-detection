"""Inference engine: TF-IDF + DistilBERT + BiLSTM ensemble, evidence retrieval,
claim extraction, attention visualisation and robustness testing."""
import os, random, re
import joblib, numpy as np
from nltk.tokenize import sent_tokenize

import nlp_utils as nu

M = "models"
CLICK = ["BREAKING!!!", "SHOCKING:", "You won't believe this!", "EXPOSED!"]


def _p(name):
    return os.path.join(M, name)


class Engine:
    def __init__(self):
        self.tfidf = joblib.load(_p("model.joblib")) if os.path.exists(_p("model.joblib")) else None
        self.explainer = joblib.load(_p("explainer.joblib")) if os.path.exists(_p("explainer.joblib")) else None
        self.lda = joblib.load(_p("lda.joblib")) if os.path.exists(_p("lda.joblib")) else None
        self.bert = self.tok = self.lstm = self.vocab = None
        self.embedder = self.ev_emb = self.ev_meta = None
        self.dev = "cpu"
        self._load_bert(); self._load_lstm(); self._load_index()

    # ---------- loaders ----------
    def _load_bert(self):
        if not os.path.isdir(_p("distilbert")):
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.tok = AutoTokenizer.from_pretrained(_p("distilbert"))
            self.bert = AutoModelForSequenceClassification.from_pretrained(_p("distilbert")).to(self.dev).eval()
        except Exception as e:
            print("BERT load failed:", e)

    def _load_lstm(self):
        if not os.path.exists(_p("lstm.pt")):
            return
        try:
            import torch
            from lstm_model import AttnBiLSTM
            ck = torch.load(_p("lstm.pt"), map_location="cpu")
            self.vocab = ck["vocab"]
            self.lstm = AttnBiLSTM(len(self.vocab), ck["emb_dim"], ck["hidden"])
            self.lstm.load_state_dict(ck["state"]); self.lstm.eval()
        except Exception as e:
            print("LSTM load failed:", e)

    def _load_index(self):
        if os.path.exists(_p("evidence_emb.npy")):
            import pandas as pd
            self.ev_emb = np.load(_p("evidence_emb.npy"))
            self.ev_meta = pd.read_csv(_p("evidence_meta.csv"))

    def available(self):
        names = []
        if self.tfidf: names.append("TF-IDF + LogReg/SVM")
        if self.lstm: names.append("Word2Vec + BiLSTM-Attn")
        if self.bert: names.append("DistilBERT (fine-tuned)")
        return names

    # ---------- per-model P(real) ----------
    def p_tfidf(self, texts):
        return self.tfidf.predict_proba([nu.clean_text(t) for t in texts])[:, 1]

    def p_bert(self, texts, bs=16):
        import torch
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok([nu.light_clean(t) for t in texts[i:i + bs]], truncation=True,
                           max_length=256, padding=True, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                out += torch.softmax(self.bert(**enc).logits, -1)[:, 1].cpu().tolist()
        return np.array(out)

    def p_lstm(self, texts):
        import torch
        from lstm_model import encode
        X = torch.tensor([encode(nu.clean_text(t).split(), self.vocab) for t in texts])
        with torch.no_grad():
            return torch.softmax(self.lstm(X)[0], -1)[:, 1].numpy()

    def predict_all(self, texts, only=None):
        fns = {"TF-IDF + LogReg/SVM": (self.tfidf, self.p_tfidf),
               "Word2Vec + BiLSTM-Attn": (self.lstm, self.p_lstm),
               "DistilBERT (fine-tuned)": (self.bert, self.p_bert)}
        return {n: f(texts) for n, (m, f) in fns.items() if m is not None and (only is None or n in only)}

    def ensemble(self, texts, weights):
        """Weighted soft-voting. weights: {model_name: weight}."""
        probs = self.predict_all(texts, only=list(weights))
        tot = sum(weights[n] for n in probs) or 1
        return sum(probs[n] * weights[n] for n in probs) / tot

    def proba_matrix(self, texts, weights):
        """[P(fake), P(real)] matrix - used by LIME."""
        pr = self.ensemble(list(texts), weights)
        return np.vstack([1 - pr, pr]).T

    # ---------- BiLSTM attention visualisation ----------
    def attention(self, text):
        if not self.lstm:
            return None
        import torch
        from lstm_model import encode, MAX_LEN
        toks = nu.clean_text(text).split()[:MAX_LEN]
        X = torch.tensor([encode(toks, self.vocab)])
        with torch.no_grad():
            _, w = self.lstm(X)
        return toks, w[0][:len(toks)].numpy()

    # ---------- claims + semantic evidence ----------
    def claims(self, text, k=5):
        nlp = nu.get_spacy(); scored = []
        for s in sent_tokenize(text):
            if len(s.split()) < 6:
                continue
            sc = int(bool(re.search(r"\d", s))) + int(bool(re.search(r"[\"“”]", s)))
            sc += int(bool(re.search(r"\b(said|says|claimed|claims|announced|reported|according to|confirmed|denied)\b", s, re.I)))
            if nlp:
                sc += min(len([e for e in nlp(s).ents if e.label_ in {"PERSON", "ORG", "GPE", "NORP", "EVENT"}]), 2)
            scored.append((sc, s))
        scored.sort(key=lambda x: -x[0])
        return [s for sc, s in scored[:k] if sc > 0]

    def evidence(self, claim, k=3):
        if self.ev_emb is None:
            return None
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        q = self.embedder.encode([claim], normalize_embeddings=True)[0]
        sims = self.ev_emb @ q
        top = sims.argsort()[::-1][:k]
        return [(float(sims[i]), self.ev_meta.iloc[i]["title"], self.ev_meta.iloc[i]["date"]) for i in top]

    # ---------- adversarial robustness ----------
    @staticmethod
    def perturbations(text, seed=0):
        rnd = random.Random(seed); words = text.split()
        def typo(w):
            if len(w) > 4 and rnd.random() < 0.15:
                i = rnd.randrange(1, len(w) - 2); return w[:i] + w[i + 1] + w[i] + w[i + 2:]
            return w
        return {
            "Original": text,
            "Typos (15% words)": " ".join(typo(w) for w in words),
            "ALL CAPS": text.upper(),
            "Clickbait prefix": rnd.choice(CLICK) + " " + text,
            "Exclamation spam": text.replace(".", "!!!"),
            "Truncated (first 40%)": " ".join(words[:max(10, int(len(words) * 0.4))]),
            "Shuffled sentences": " ".join(random.Random(seed).sample(sent_tokenize(text), len(sent_tokenize(text)))),
        }
