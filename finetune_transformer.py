"""Fine-tune DistilBERT. Run: python finetune_transformer.py --n 6000 --epochs 2
GPU recommended (Google Colab is fine). On CPU keep --n small."""
import argparse, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)
import nlp_utils as nu

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6000); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--model", default="distilbert-base-uncased"); args = ap.parse_args()

fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0
real = pd.read_csv("data/True.csv"); real["label"] = 1
df = pd.concat([fake, real]).sample(frac=1, random_state=42).reset_index(drop=True)
df["content"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).map(nu.light_clean)
df = df[df.content.str.len() > 50].drop_duplicates("content").head(args.n)
X_tr, X_te, y_tr, y_te = train_test_split(df.content.tolist(), df.label.tolist(),
                                          test_size=0.2, stratify=df.label, random_state=42)
tok = AutoTokenizer.from_pretrained(args.model)

class DS(torch.utils.data.Dataset):
    def __init__(self, X, y): self.enc = tok(X, truncation=True, max_length=256, padding=True); self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        d = {k: torch.tensor(v[i]) for k, v in self.enc.items()}; d["labels"] = torch.tensor(self.y[i]); return d

def metrics(p):
    pred = np.argmax(p.predictions, 1)
    return {"accuracy": accuracy_score(p.label_ids, pred), "precision": precision_score(p.label_ids, pred),
            "recall": recall_score(p.label_ids, pred), "f1": f1_score(p.label_ids, pred)}

model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
targs = TrainingArguments(output_dir="bert_out", num_train_epochs=args.epochs,
                          per_device_train_batch_size=16, per_device_eval_batch_size=32,
                          learning_rate=2e-5, weight_decay=0.01, eval_strategy="epoch",
                          save_strategy="no", logging_steps=50, report_to="none")
trainer = Trainer(model=model, args=targs, train_dataset=DS(X_tr, y_tr),
                  eval_dataset=DS(X_te, y_te), compute_metrics=metrics)
trainer.train()
res = trainer.evaluate(); print(res)
model.save_pretrained("models/distilbert"); tok.save_pretrained("models/distilbert")
json.dump({k.replace("eval_", ""): v for k, v in res.items() if k.startswith("eval_")
           and k in ("eval_accuracy", "eval_precision", "eval_recall", "eval_f1")},
          open("models/bert_metrics.json", "w"), indent=2)
