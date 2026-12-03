"""TruthLens Pro - Advanced Fake News Detector (Streamlit)."""
import json, os
import numpy as np, pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import nlp_utils as nu
from engine import Engine

st.set_page_config(page_title="TruthLens Pro", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_engine():
    return Engine()


@st.cache_resource
def get_emotion():
    from transformers import pipeline
    return pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None)


@st.cache_resource
def get_summarizer():
    from transformers import pipeline
    return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")


def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fetch_url(url):
    import trafilatura
    html = trafilatura.fetch_url(url)
    return trafilatura.extract(html) if html else None


eng = get_engine()
if not eng.available():
    st.error("No trained models found. Run `python train.py` first (see README).")
    st.stop()

# ================= sidebar =================
st.sidebar.title("🔍 TruthLens Pro")
st.sidebar.caption("Ensemble NLP fake news detection")
names = eng.available()
st.sidebar.subheader("Ensemble weights")
weights = {n: st.sidebar.slider(n, 0.0, 1.0, 1.0, 0.1) for n in names}
if sum(weights.values()) == 0:
    st.sidebar.warning("All weights are 0 - using equal weights.")
    weights = {n: 1.0 for n in names}
use_emotion = st.sidebar.checkbox("Emotion detection (DistilRoBERTa)")
use_sum = st.sidebar.checkbox("Summarization (DistilBART)")

st.title("🔍 TruthLens Pro – Advanced Fake News Detector")

# ================= input =================
mode = st.radio("Input", ["Paste text", "Article URL"], horizontal=True)
title, body = "", ""
if mode == "Paste text":
    title = st.text_input("Headline (optional)")
    body = st.text_area("Article text", height=200,
                        value="BREAKING!!! SHOCKING secret EXPOSED: Scientists DESTROYED by government "
                              "cover-up. You won't believe what they are hiding from the public! "
                              "Insiders say 90% of the data was deleted overnight.")
else:
    url = st.text_input("URL")
    if url:
        with st.spinner("Scraping article..."):
            try:
                body = fetch_url(url) or ""
            except Exception as e:
                st.error(f"Could not fetch: {e}")
        if body:
            st.success(f"Fetched {len(body.split())} words")
            st.text_area("Extracted text", body[:3000], height=150)

if st.button("Analyze", type="primary") and (title + body).strip():
    st.session_state["text"] = f"{title}. {body}" if title else body

text = st.session_state.get("text")
if not text:
    st.stop()

# ================= core computation =================
per_model = eng.predict_all([text])
p_real = float(eng.ensemble([text], weights)[0])
spread = float(np.std([v[0] for v in per_model.values()])) if len(per_model) > 1 else 0.0
feats = nu.style_features(text); sens = nu.sensational_score(feats)

tabs = st.tabs(["🧪 Verdict", "🧠 Explainability", "📰 Claims & Evidence",
                "🏷️ Linguistics", "🛡️ Robustness", "📊 Model Zoo", "📚 Concepts"])

# ---------- Verdict ----------
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verdict", "✅ Likely REAL" if p_real >= 0.5 else "🚩 Likely FAKE")
    c2.metric("P(real)", f"{p_real:.1%}")
    c3.metric("Model disagreement", f"{spread:.2f}")
    c4.metric("Sensationalism", f"{sens}/100")
    st.progress(p_real)
    if spread > 0.25:
        st.warning("⚠️ Models disagree strongly - treat this prediction with caution.")
    st.subheader("Per-model predictions")
    st.bar_chart(pd.Series({k: float(v[0]) for k, v in per_model.items()}, name="P(real)"))
    if use_sum:
        with st.spinner("Summarizing..."):
            try:
                st.info(get_summarizer()(text[:3000], max_length=80, min_length=25, do_sample=False)[0]["summary_text"])
            except Exception as e:
                st.warning(f"Summarizer unavailable: {e}")

# ---------- Explainability ----------
with tabs[1]:
    st.subheader("1) TF-IDF word contributions")
    if eng.explainer:
        real_w, fake_w = nu.explain_linear(eng.explainer, text)
        a, b = st.columns(2)
        a.markdown("**→ REAL**"); a.dataframe(pd.DataFrame(real_w, columns=["word", "weight"]), hide_index=True)
        b.markdown("**→ FAKE**"); b.dataframe(pd.DataFrame(fake_w, columns=["word", "weight"]), hide_index=True)

    att = eng.attention(text)
    if att:
        st.subheader("2) BiLSTM attention heatmap")
        toks, w = att
        w = w / (w.max() + 1e-9)
        html = " ".join(f"<span style='background:rgba(255,140,0,{0.05 + 0.9 * x:.2f});padding:1px 3px;"
                        f"border-radius:3px;margin:1px;display:inline-block'>{t}</span>" for t, x in zip(toks, w))
        components.html(f"<div style='font-family:sans-serif;font-size:14px;line-height:2;color:#111'>{html}</div>",
                        height=250, scrolling=True)

    st.subheader("3) LIME (model-agnostic, uses the ensemble)")
    n_samp = st.slider("LIME samples (more = slower)", 100, 1000, 300, 100)
    if st.button("Run LIME"):
        from lime.lime_text import LimeTextExplainer
        with st.spinner("Perturbing text & querying models..."):
            ex = LimeTextExplainer(class_names=["FAKE", "REAL"])
            exp = ex.explain_instance(text, lambda x: eng.proba_matrix(x, weights),
                                      num_features=12, num_samples=n_samp)
        components.html(exp.as_html(), height=420, scrolling=True)

# ---------- Claims & Evidence ----------
with tabs[2]:
    st.subheader("Check-worthy claims (numbers, quotes, entities, reporting verbs)")
    cl = eng.claims(text)
    if not cl:
        st.write("No check-worthy claims detected.")
    for c in cl:
        with st.expander(c[:110] + ("..." if len(c) > 110 else "")):
            ev = eng.evidence(c)
            if ev is None:
                st.caption("Run `python build_index.py` to enable semantic evidence search.")
                continue
            best = ev[0][0]
            st.write("🟢 Similar reporting found in trusted corpus" if best > 0.6 else
                     "🟡 Weak match" if best > 0.4 else "🔴 No corroboration found")
            for s, t, d in ev:
                st.write(f"- **{s:.2f}** · {t} _({d})_")
    st.caption("Evidence corpus = Reuters articles (2016-17 dataset). A missing match means "
               "'not in corpus', not automatically 'false'.")

# ---------- Linguistics ----------
with tabs[3]:
    l1, l2 = st.columns(2)
    with l1:
        st.subheader("Named entities")
        ents = nu.entities(text)
        if ents:
            st.dataframe(pd.DataFrame(ents, columns=["entity", "type"]).value_counts()
                         .reset_index(name="count"), hide_index=True)
        st.subheader("Keywords / bigrams")
        uni, bi = nu.keywords(text)
        st.write(", ".join(f"{w}({c})" for w, c in uni))
        st.write(", ".join(f"{w}({c})" for w, c in bi) or "-")
    with l2:
        st.subheader("Stylometry")
        st.dataframe(pd.DataFrame([feats]).T.rename(columns={0: "value"}))
        st.subheader("Sentiment (VADER)")
        st.bar_chart(pd.Series(nu.sentiment(text)))
    if use_emotion:
        with st.spinner("Detecting emotions..."):
            try:
                r = get_emotion()(text[:1500])[0]
                st.subheader("Emotions"); st.bar_chart(pd.Series({x["label"]: x["score"] for x in r}))
            except Exception as e:
                st.warning(f"Emotion model unavailable: {e}")
    if eng.lda:
        cv, lda = eng.lda
        t = lda.transform(cv.transform([nu.clean_text(text)]))[0]
        topics = (load_json("models/metrics.json") or {}).get("topics", [])
        i = int(t.argmax())
        st.markdown(f"**LDA topic #{i}** ({t[i]:.0%}): `{topics[i] if topics else ''}`")

# ---------- Robustness ----------
with tabs[4]:
    st.subheader("Adversarial robustness test")
    st.caption("We perturb the article and see whether the ensemble prediction flips.")
    pert = eng.perturbations(text)
    rows = []
    for name, t in pert.items():
        pr = float(eng.ensemble([t], weights)[0])
        rows.append({"perturbation": name, "P(real)": round(pr, 3),
                     "verdict": "REAL" if pr >= .5 else "FAKE", "Δ vs original": round(pr - p_real, 3)})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True)
    flips = (df["verdict"] != df.loc[0, "verdict"]).sum()
    st.metric("Verdict flips", f"{flips}/{len(df) - 1}")

# ---------- Model Zoo ----------
with tabs[5]:
    rows = []
    m = load_json("models/metrics.json")
    if m:
        r = m["results"][m["best"]]
        rows.append({"model": f"TF-IDF + {m['best']}", **{k: round(r[k], 4) for k in ["accuracy", "precision", "recall", "f1"]}})
    for lbl, f in [("Word2Vec + BiLSTM-Attn", "lstm_metrics.json"), ("DistilBERT (fine-tuned)", "bert_metrics.json")]:
        j = load_json(f"models/{f}")
        if j:
            rows.append({"model": lbl, **{k: round(j[k], 4) for k in ["accuracy", "precision", "recall", "f1"]}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if m:
        st.subheader("Classical model comparison")
        st.dataframe(pd.DataFrame([{"model": n, **{k: round(v, 4) for k, v in r.items() if k != "confusion_matrix"}}
                                   for n, r in m["results"].items()]), hide_index=True)
        st.subheader("LDA topics")
        for i, t in enumerate(m["topics"]):
            st.write(f"**{i}:** {t}")

# ---------- Concepts ----------
with tabs[6]:
    st.markdown("""
| # | NLP / ML topic | Where |
|---|---|---|
| 1 | Cleaning, regex, label-leakage removal | `nlp_utils.clean_text` |
| 2 | Tokenization, stopwords, lemmatization | `nlp_utils.preprocess` |
| 3 | BoW / TF-IDF / n-grams | `train.py` |
| 4 | Classical ML comparison (LR, SVM, NB) | `train.py` |
| 5 | Word2Vec embeddings | `train_lstm.py` |
| 6 | BiLSTM + Attention (PyTorch) | `lstm_model.py` |
| 7 | Transformer fine-tuning (DistilBERT) | `finetune_transformer.py` |
| 8 | Soft-voting ensemble + uncertainty | `engine.ensemble` |
| 9 | Explainability: coefficients, attention, LIME | Explainability tab |
| 10 | NER (spaCy) | Linguistics tab |
| 11 | Sentiment (VADER) + emotion (DistilRoBERTa) | Linguistics tab |
| 12 | Stylometry & readability | `style_features` |
| 13 | Topic modelling (LDA) | `train.py` |
| 14 | Claim detection | `engine.claims` |
| 15 | Semantic search / evidence retrieval (Sentence-BERT) | `build_index.py` |
| 16 | Abstractive summarization | sidebar |
| 17 | Adversarial robustness testing | Robustness tab |
| 18 | Web scraping (trafilatura) | URL input |
""")
