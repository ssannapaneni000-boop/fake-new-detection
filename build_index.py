"""Build semantic evidence index from REAL news using Sentence-Transformers.
Run: python build_index.py"""
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
import nlp_utils as nu

real = pd.read_csv("data/True.csv").drop_duplicates("title").sample(frac=1, random_state=1).head(15000)
texts = (real["title"].fillna("") + ". " + real["text"].fillna("").map(nu.light_clean).str[:300]).tolist()
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
np.save("models/evidence_emb.npy", emb)
real[["title", "subject", "date"]].to_csv("models/evidence_meta.csv", index=False)
print("Index built:", emb.shape)
