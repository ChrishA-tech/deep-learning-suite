"""LoRA (Low-Rank Adaptation) implemented from scratch.

Wraps an ``nn.Linear`` so the base weight is frozen and only two small low-rank
matrices (A, B) train. This is the core idea behind parameter-efficient
fine-tuning: cut trainable parameters by 10-100x while keeping the base model
fixed. ``inject_lora`` swaps targeted linears in any model in place.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False  # freeze the pretrained weight
        self.r = r
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # B stays zero: adapter starts as identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * (self.drop(x) @ self.A.t() @ self.B.t())


def inject_lora(model: nn.Module, r=8, alpha=16, targets=("q_proj", "v_proj", "out", "fc")) -> int:
    """Replace matching nn.Linear submodules with LoRALinear. Returns count injected."""
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(t in child_name for t in targets):
                setattr(module, child_name, LoRALinear(child, r, alpha))
                n += 1
    return n


def trainable_report(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": train,
            "trainable_pct": round(100 * train / max(total, 1), 3)}
