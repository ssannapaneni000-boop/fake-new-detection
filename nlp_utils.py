"""Reusable NLP helpers: preprocessing, stylometry, sentiment, NER, keywords."""
import re
from collections import Counter

import nltk
import textstat

# ---------- NLTK setup ----------
def _ensure_nltk():
    pkgs = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "vader_lexicon": "sentiment/vader_lexicon.zip",
    }
    for pkg, path in pkgs.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

_ensure_nltk()
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer

STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()
VADER = SentimentIntensityAnalyzer()

CLICKBAIT = {
    "shocking", "unbelievable", "breaking", "you won't believe", "secret",
    "exposed", "bombshell", "destroyed", "slams", "epic", "miracle",
    "hoax", "truth", "they don't want you to know", "must see", "viral",
}

# ---------- 1. Cleaning & preprocessing ----------
def strip_leakage(text: str) -> str:
    """Remove dataset artefacts like 'WASHINGTON (Reuters) -' that leak the label."""
    text = re.sub(r"^.{0,80}?\(Reuters\)\s*-?\s*", "", text)
    text = re.sub(r"(?i)featured image via.*$", "", text)
    return text

def clean_text(text: str) -> str:
    text = strip_leakage(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<.*?>", " ", text)                    # HTML
    text = re.sub(r"[^a-zA-Z\s]", " ", text)              # keep letters
    return re.sub(r"\s+", " ", text).lower().strip()

def tokenize(text: str):
    return word_tokenize(clean_text(text))

def preprocess(text: str, lemmatize: bool = True):
    """Tokenize -> remove stopwords -> lemmatize."""
    toks = [t for t in tokenize(text) if t not in STOP and len(t) > 2]
    return [LEMMA.lemmatize(t) for t in toks] if lemmatize else toks

def preprocess_str(text: str) -> str:
    return " ".join(preprocess(text))

# ---------- 2. Stylometric / linguistic features ----------
def style_features(text: str) -> dict:
    raw = str(text)
    words = re.findall(r"\b\w+\b", raw)
    n_words = max(len(words), 1)
    letters = [c for c in raw if c.isalpha()]
    caps = sum(c.isupper() for c in letters)
    lower = raw.lower()
    return {
        "words": len(words),
        "sentences": len(sent_tokenize(raw)) if raw.strip() else 0,
        "avg_word_len": round(sum(len(w) for w in words) / n_words, 2),
        "lexical_diversity": round(len(set(w.lower() for w in words)) / n_words, 3),
        "caps_ratio": round(caps / max(len(letters), 1), 3),
        "exclamations": raw.count("!"),
        "questions": raw.count("?"),
        "clickbait_hits": sum(1 for c in CLICKBAIT if c in lower),
        "flesch_reading_ease": round(textstat.flesch_reading_ease(raw), 1) if raw.strip() else 0,
        "grade_level": round(textstat.flesch_kincaid_grade(raw), 1) if raw.strip() else 0,
    }

def sensational_score(f: dict) -> float:
    """Heuristic 0-100 'sensationalism' score from style features."""
    s = (f["caps_ratio"] * 150 + f["exclamations"] * 6 + f["questions"] * 3
         + f["clickbait_hits"] * 12)
    return round(min(s, 100), 1)

# ---------- 3. Sentiment ----------
def sentiment(text: str) -> dict:
    return VADER.polarity_scores(str(text))

# ---------- 4. Named Entity Recognition ----------
_NLP = None
def get_spacy():
    global _NLP
    if _NLP is None:
        try:
            import spacy
            try:
                _NLP = spacy.load("en_core_web_sm")
            except OSError:
                from spacy.cli import download
                download("en_core_web_sm")
                _NLP = spacy.load("en_core_web_sm")
        except Exception:
            _NLP = False
    return _NLP

def entities(text: str):
    nlp = get_spacy()
    if not nlp:
        return []
    doc = nlp(str(text)[:100000])
    return [(e.text, e.label_) for e in doc.ents]

# ---------- 5. Keyword extraction ----------
def keywords(text: str, k: int = 12):
    toks = preprocess(text)
    uni = Counter(toks)
    bi = Counter(zip(toks, toks[1:]))
    top_bi = [(" ".join(b), c) for b, c in bi.most_common(k) if c > 1]
    return uni.most_common(k), top_bi

# ---------- 6. Explainability (linear model contributions) ----------
def explain_linear(pipeline, text: str, top_n: int = 10):
    """Per-word contribution = tfidf_value * coefficient. +ve -> REAL, -ve -> FAKE."""
    import numpy as np
    vec, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    x = vec.transform([clean_text(text)])
    names = np.array(vec.get_feature_names_out())
    idx = x.nonzero()[1]
    contrib = x[0, idx].toarray().ravel() * clf.coef_[0][idx]
    order = np.argsort(contrib)
    fake = [(names[idx[i]], float(contrib[i])) for i in order[:top_n] if contrib[i] < 0]
    real = [(names[idx[i]], float(contrib[i])) for i in order[::-1][:top_n] if contrib[i] > 0]
    return real, fake

# ---------- 7. Light cleaning for transformers (keeps case/punctuation) ----------
def light_clean(text: str) -> str:
    text = strip_leakage(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
