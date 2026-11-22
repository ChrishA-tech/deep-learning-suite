"""Shared training harness: one LightningModule that serves every task.

A task supplies a model, a loss, and metric functions; the harness handles the
optimisation loop, logging, and ONNX export. This is the reusable core — the
four task modules differ only in model + data, not training code.
"""
from __future__ import annotations
from pathlib import Path
from typing import Callable
import torch
import lightning as L


def _to_device_batch(batch):
    x, y = batch
    return x, y


class LitTask(L.LightningModule):
    def __init__(self, model: torch.nn.Module, loss_fn: Callable,
                 metrics: dict[str, Callable], lr: float = 1e-3, weight_decay: float = 0.0):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.metrics = metrics
        self.lr = lr
        self.weight_decay = weight_decay

    def forward(self, x):
        return self.model(*x) if isinstance(x, (list, tuple)) else self.model(x)

    def _step(self, batch, stage):
        x, y = batch
        out = self(x)
        loss = self.loss_fn(out, y)
        self.log(f"{stage}_loss", loss, prog_bar=(stage != "train"), batch_size=_bs(y))
        for name, fn in self.metrics.items():
            self.log(f"{stage}_{name}", fn(out, y), prog_bar=(stage == "val"), batch_size=_bs(y))
        return loss

    def training_step(self, b, _): return self._step(b, "train")
    def validation_step(self, b, _): return self._step(b, "val")
    def test_step(self, b, _): return self._step(b, "test")

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)


def _bs(y):
    return y[0].shape[0] if isinstance(y, (list, tuple)) else y.shape[0]


def train(lit: LitTask, train_dl, val_dl, test_dl, max_epochs=5, out_dir="runs",
          use_mlflow=False, run_name="task"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    loggers = [L.pytorch.loggers.CSVLogger(out_dir, name=run_name)]
    if use_mlflow:  # optional: pip install -e '.[tracking]'
        try:
            loggers.append(L.pytorch.loggers.MLFlowLogger(
                experiment_name="dl-suite", run_name=run_name,
                tracking_uri="sqlite:///mlflow.db"))
        except Exception:
            pass
    trainer = L.Trainer(max_epochs=max_epochs, accelerator="cpu", logger=loggers,
                        enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, log_every_n_steps=10)
    trainer.fit(lit, train_dl, val_dl)
    res = trainer.test(lit, test_dl, verbose=False)[0]
    return {k: round(float(v), 4) for k, v in res.items()}


def export_onnx(lit: LitTask, sample, path="model.onnx"):
    """Export to ONNX and verify the runtime loads it. ``sample`` is a model input."""
    import onnx, onnxruntime  # noqa
    lit.eval()
    args = tuple(sample) if isinstance(sample, (list, tuple)) else (sample,)
    torch.onnx.export(lit.model, args, path, input_names=[f"in{i}" for i in range(len(args))],
                      output_names=["out"], opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    onnxruntime.InferenceSession(path)  # loads without error
    return path
