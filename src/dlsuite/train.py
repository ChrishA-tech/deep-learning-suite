"""One CLI, four tasks. ``python -m dlsuite.train <task> [--lora] [--onnx] [--mlflow]``

task in {vision, timeseries, text, recsys}. Each builds real data + a model and
trains through the shared harness, then optionally exports ONNX.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import yaml
import torch
import torch.nn as nn
import lightning as L

from dlsuite import data as D
from dlsuite import models as M
from dlsuite.harness import LitTask, train, export_onnx
from dlsuite.lora import inject_lora, trainable_report

# ---- metrics -------------------------------------------------------------------
def accuracy(o, y): return (o.argmax(-1) == y).float().mean()
def mae(o, y): return (o - y).abs().mean()
def rmse(o, y): return ((o - y) ** 2).mean().sqrt()

DEFAULTS = {
    "vision":     {"epochs": 8,  "lr": 1e-3},
    "timeseries": {"epochs": 15, "lr": 5e-3},
    "text":       {"epochs": 5,  "lr": 1e-3},
    "recsys":     {"epochs": 6,  "lr": 5e-3},
}


def cfg(task):
    p = Path(f"conf/{task}.yaml")
    base = dict(DEFAULTS[task])
    if p.exists():
        base.update(yaml.safe_load(p.read_text()) or {})
    return base


def build(task):
    if task == "vision":
        tr, va, te, meta = D.vision()
        model = M.TinyCNN(meta["n_classes"])
        lit = LitTask(model, nn.CrossEntropyLoss(), {"acc": accuracy})
        sample = next(iter(te))[0][:1]
    elif task == "timeseries":
        tr, va, te, meta = D.timeseries()
        model = M.LSTMForecaster()
        lit = LitTask(model, nn.MSELoss(), {"mae": mae})
        sample = next(iter(te))[0][:1]
    elif task == "text":
        tr, va, te, meta = D.text()
        model = M.TransformerTextClassifier(meta["vocab_size"], meta["max_len"], meta["n_classes"])
        lit = LitTask(model, nn.CrossEntropyLoss(), {"acc": accuracy})
        sample = next(iter(te))[0][:1]
    elif task == "recsys":
        tr, va, te, meta = D.recsys()
        model = M.MFRecommender(meta["n_users"], meta["n_items"], global_mean=meta["global_mean"])
        lit = LitTask(model, nn.MSELoss(), {"rmse": rmse})
        (u, i), _ = next(iter(te)); sample = (u[:1], i[:1])
    else:
        raise SystemExit(f"unknown task {task}")
    return lit, tr, va, te, meta, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(DEFAULTS))
    ap.add_argument("--lora", action="store_true", help="inject from-scratch LoRA (text only)")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    c = cfg(a.task)
    L.seed_everything(42, verbose=False)
    lit, tr, va, te, meta, sample = build(a.task)

    report = {"task": a.task, "meta": meta}
    if a.lora and a.task == "text":
        # PEFT-style: freeze the whole backbone, train only LoRA adapters + the head.
        for p in lit.model.parameters():
            p.requires_grad = False
        n = inject_lora(lit.model, r=8, alpha=16, targets=("linear1", "linear2"))
        for p in lit.model.fc.parameters():  # task head stays trainable (standard)
            p.requires_grad = True
        report["lora"] = {"layers_injected": n, **trainable_report(lit.model)}

    lit.lr = c["lr"]
    metrics = train(lit, tr, va, te, max_epochs=a.epochs or c["epochs"],
                    use_mlflow=a.mlflow, run_name=a.task)
    report["metrics"] = metrics
    if a.onnx:
        report["onnx"] = export_onnx(lit, sample, path=f"runs/{a.task}.onnx")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
