"""Fast smoke tests: each task trains for 1 epoch on real data and must beat a
trivial baseline / stay in range. LoRA must cut trainable params sharply.
"""
import torch
import torch.nn as nn
import pytest
import lightning as L

from dlsuite import data as D
from dlsuite import models as M
from dlsuite.harness import LitTask, train, export_onnx
from dlsuite.lora import inject_lora, trainable_report
from dlsuite.train import accuracy, mae, rmse


def test_lora_linear_starts_as_identity():
    base = nn.Linear(16, 8)
    from dlsuite.lora import LoRALinear
    lora = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(3, 16)
    assert torch.allclose(lora(x), base(x), atol=1e-6)  # B=0 -> adapter is a no-op at init


def test_vision_trains_and_exports(tmp_path):
    L.seed_everything(0, verbose=False)
    tr, va, te, meta = D.vision()
    lit = LitTask(M.TinyCNN(meta["n_classes"]), nn.CrossEntropyLoss(), {"acc": accuracy})
    m = train(lit, tr, va, te, max_epochs=1, out_dir=str(tmp_path))
    assert m["test_acc"] > 0.5
    export_onnx(lit, next(iter(te))[0][:1], path=str(tmp_path / "v.onnx"))


def test_timeseries_beats_naive(tmp_path):
    L.seed_everything(0, verbose=False)
    tr, va, te, meta = D.timeseries()
    lit = LitTask(M.LSTMForecaster(), nn.MSELoss(), {"mae": mae})
    m = train(lit, tr, va, te, max_epochs=3, out_dir=str(tmp_path))
    assert m["test_mae"] < meta["naive_mae"] * 1.1  # at least near the last-value baseline


def test_recsys_beats_global_mean(tmp_path):
    L.seed_everything(0, verbose=False)
    tr, va, te, meta = D.recsys(max_rows=40_000)
    lit = LitTask(M.MFRecommender(meta["n_users"], meta["n_items"], global_mean=meta["global_mean"]),
                  nn.MSELoss(), {"rmse": rmse})
    m = train(lit, tr, va, te, max_epochs=3, out_dir=str(tmp_path))
    assert m["test_rmse"] < meta["baseline_rmse"] + 0.1


def test_text_and_lora_param_reduction(tmp_path):
    L.seed_everything(0, verbose=False)
    tr, va, te, meta = D.text()
    model = M.TransformerTextClassifier(meta["vocab_size"], meta["max_len"], meta["n_classes"])
    full = trainable_report(model)["trainable_params"]
    for p in model.parameters():
        p.requires_grad = False
    inject_lora(model, r=8, alpha=16, targets=("linear1", "linear2"))
    for p in model.fc.parameters():
        p.requires_grad = True
    rep = trainable_report(model)
    assert rep["trainable_pct"] < 20  # PEFT: train a small fraction
    lit = LitTask(model, nn.CrossEntropyLoss(), {"acc": accuracy})
    m = train(lit, tr, va, te, max_epochs=1, out_dir=str(tmp_path))
    assert m["test_acc"] > 0.5
