"""Train & compare classical ML models + LDA topic model on the ISOT dataset.

Dataset (Kaggle: 'Fake and Real News Dataset'): put Fake.csv and True.csv in ./data/
Run:  python train.py
"""
import json, os
import joblib, numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from nlp_utils import clean_text

os.makedirs("models", exist_ok=True)

fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0
real = pd.read_csv("data/True.csv"); real["label"] = 1
df = pd.concat([fake, real]).sample(frac=1, random_state=42).reset_index(drop=True)
df["content"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).map(clean_text)
df = df[df["content"].str.len() > 50].drop_duplicates("content")
print("Samples:", len(df), "| real:", df.label.sum(), "| fake:", (df.label == 0).sum())

X_tr, X_te, y_tr, y_te = train_test_split(
    df["content"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), max_features=100_000,
                           stop_words="english", sublinear_tf=True, min_df=3)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=3),
    "Linear SVM (calibrated)": CalibratedClassifierCV(LinearSVC(C=1)),
    "Multinomial NB": MultinomialNB(alpha=0.1),
}

results, fitted = {}, {}
for name, clf in models.items():
    pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    results[name] = {
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    fitted[name] = pipe
    print(f"{name:26s} acc={results[name]['accuracy']:.4f} f1={results[name]['f1']:.4f}")

best = max(results, key=lambda n: results[n]["f1"])
print("Best model:", best)
joblib.dump(fitted[best], "models/model.joblib")
joblib.dump(fitted["Logistic Regression"], "models/explainer.joblib")  # for word contributions

# ---- Topic modelling (LDA) ----
cv = CountVectorizer(max_features=5000, stop_words="english", min_df=5, max_df=0.5)
counts = cv.fit_transform(df["content"].sample(min(len(df), 15000), random_state=1))
lda = LatentDirichletAllocation(n_components=8, random_state=42, max_iter=10).fit(counts)
terms = np.array(cv.get_feature_names_out())
topics = [", ".join(terms[t.argsort()[-8:][::-1]]) for t in lda.components_]
joblib.dump((cv, lda), "models/lda.joblib")

json.dump({"best": best, "results": results, "topics": topics,
           "n_train": len(X_tr), "n_test": len(X_te)},
          open("models/metrics.json", "w"), indent=2)
print("Saved to ./models")
