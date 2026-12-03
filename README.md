# TruthLens Pro – Advanced Fake News Detector (NLP + Deep Learning + Streamlit)

## Setup
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Data
Kaggle "Fake and Real News Dataset" -> put `Fake.csv` and `True.csv` in `data/`.

## Train (in this order)
```bash
python train.py                                   # TF-IDF + LR/SVM/NB + LDA   (minutes)
python train_lstm.py --epochs 3                   # Word2Vec + BiLSTM-Attention (CPU ok)
python finetune_transformer.py --n 6000 --epochs 2  # DistilBERT (use GPU / Colab)
python build_index.py                             # Sentence-BERT evidence index
```
Each step is optional after `train.py` - the app uses whatever models exist.

## Run
```bash
streamlit run app.py
```

## Report/viva talking points
- **Label leakage:** "(Reuters)" tag removed so accuracy is honest.
- **Ensemble disagreement** = uncertainty signal.
- **Robustness tab:** shows when typos/CAPS/clickbait flip predictions.
- **Limitation:** dataset is 2016-17 US politics -> models learn style + topic, not truth. Evidence retrieval is corpus-limited.
- **Future work:** cross-dataset test on LIAR/FakeNewsNet, multilingual (XLM-R), live fact-check API.
