"""Bi-LSTM + Attention classifier initialised with Word2Vec embeddings."""
import torch
import torch.nn as nn

MAX_LEN = 300

class AttnBiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden=128, emb_matrix=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        if emb_matrix is not None:
            self.emb.weight.data.copy_(torch.tensor(emb_matrix, dtype=torch.float))
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(hidden * 2, 1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        mask = x != 0
        h, _ = self.lstm(self.drop(self.emb(x)))
        scores = self.att(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=1)                 # attention weights
        ctx = (h * w.unsqueeze(-1)).sum(1)
        return self.fc(self.drop(ctx)), w

def encode(tokens, vocab, max_len=MAX_LEN):
    ids = [vocab.get(t, 1) for t in tokens[:max_len]]   # 0=PAD, 1=UNK
    return ids + [0] * (max_len - len(ids))
