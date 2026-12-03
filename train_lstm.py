"""Train Word2Vec + Bi-LSTM(+Attention). Run: python train_lstm.py [--epochs 3]"""
import argparse, json
from collections import Counter
import numpy as np, pandas as pd, torch, torch.nn as nn
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

import nlp_utils as nu
from lstm_model import AttnBiLSTM, encode, MAX_LEN

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--limit", type=int, default=20000); args = ap.parse_args()

fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0
real = pd.read_csv("data/True.csv"); real["label"] = 1
df = pd.concat([fake, real]).sample(frac=1, random_state=42).reset_index(drop=True)
df["content"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).map(nu.clean_text)
df = df[df.content.str.len() > 50].drop_duplicates("content").head(args.limit)

X_tr, X_te, y_tr, y_te = train_test_split(df.content, df.label, test_size=0.2,
                                          stratify=df.label, random_state=42)
tok_tr = [t.split() for t in X_tr]; tok_te = [t.split() for t in X_te]

# ---- vocab + Word2Vec ----
freq = Counter(w for s in tok_tr for w in s)
vocab = {"<pad>": 0, "<unk>": 1}
for w, c in freq.most_common(30000):
    if c >= 3: vocab[w] = len(vocab)
print("Vocab size:", len(vocab))
w2v = Word2Vec(tok_tr, vector_size=100, window=5, min_count=3, workers=4, epochs=5)
emb = np.random.normal(0, 0.1, (len(vocab), 100)); emb[0] = 0
for w, i in vocab.items():
    if w in w2v.wv: emb[i] = w2v.wv[w]

def tensors(toks, y):
    X = torch.tensor([encode(t, vocab) for t in toks]); return TensorDataset(X, torch.tensor(y.values))
dl_tr = DataLoader(tensors(tok_tr, y_tr), batch_size=64, shuffle=True)
dl_te = DataLoader(tensors(tok_te, y_te), batch_size=128)

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AttnBiLSTM(len(vocab), 100, 128, emb).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3); loss_fn = nn.CrossEntropyLoss()

for ep in range(args.epochs):
    model.train(); tot = 0
    for xb, yb in dl_tr:
        xb, yb = xb.to(dev), yb.to(dev)
        opt.zero_grad(); out, _ = model(xb); loss = loss_fn(out, yb); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
    print(f"epoch {ep+1} loss={tot/len(dl_tr):.4f}")

model.eval(); preds = []
with torch.no_grad():
    for xb, _ in dl_te:
        preds += model(xb.to(dev))[0].argmax(1).cpu().tolist()
m = {"accuracy": accuracy_score(y_te, preds), "precision": precision_score(y_te, preds),
     "recall": recall_score(y_te, preds), "f1": f1_score(y_te, preds)}
print(m)
torch.save({"state": model.cpu().state_dict(), "vocab": vocab, "emb_dim": 100, "hidden": 128},
           "models/lstm.pt")
json.dump(m, open("models/lstm_metrics.json", "w"), indent=2)
