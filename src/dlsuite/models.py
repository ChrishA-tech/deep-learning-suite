"""The four task models. Small by design — they train on CPU in seconds, and the
point is the shared harness + technique coverage, not leaderboard numbers.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class TinyCNN(nn.Module):
    """Convnet for 1x8x8 digit images."""
    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
            nn.Linear(64, n_classes))

    def forward(self, x): return self.net(x)


class LSTMForecaster(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class EncoderBlock(nn.Module):
    """Custom pre-norm Transformer block (no fused fast-path), so the feed-forward
    linears (linear1/linear2) are plain nn.Linear that LoRA can wrap safely."""
    def __init__(self, dim, heads, ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.linear1, self.linear2 = nn.Linear(dim, ff), nn.Linear(ff, dim)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x, key_padding_mask=None):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(a)
        h = self.n2(x)
        x = x + self.drop(self.linear2(self.drop(self.act(self.linear1(h)))))
        return x


class TransformerTextClassifier(nn.Module):
    """Char-level Transformer encoder. FFN linears named so LoRA can target them."""
    def __init__(self, vocab_size, max_len, n_classes=2, dim=64, heads=4, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, dim * 2) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        mask = x == 0
        h = self.emb(x) + self.pos[:, : x.size(1)]
        for blk in self.blocks:
            h = blk(h, key_padding_mask=mask)
        h = self.norm(h)
        h = h.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True).clamp(min=1)
        return self.fc(h)


class MFRecommender(nn.Module):
    """Matrix factorisation with user/item biases — a two-tower dot-product model."""
    def __init__(self, n_users, n_items, dim=32, global_mean=3.5):
        super().__init__()
        self.u = nn.Embedding(n_users, dim); self.i = nn.Embedding(n_items, dim)
        self.ub = nn.Embedding(n_users, 1); self.ib = nn.Embedding(n_items, 1)
        self.mean = global_mean
        for e in (self.u, self.i):
            nn.init.normal_(e.weight, std=0.05)
        for b in (self.ub, self.ib):
            nn.init.zeros_(b.weight)

    def forward(self, u, i):
        dot = (self.u(u) * self.i(i)).sum(-1)
        return self.mean + dot + self.ub(u).squeeze(-1) + self.ib(i).squeeze(-1)
