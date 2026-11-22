# deep-learning-suite: one harness, four tasks

A modality-agnostic deep-learning framework in **PyTorch Lightning**. One shared
training harness, one CLI, and four real-data tasks that differ only in *model +
data* — not training code. The reusable harness is the point; the four tasks
prove it generalises across vision, sequences, text and recommendation.

```
python -m dlsuite.train vision     --onnx
python -m dlsuite.train timeseries  --onnx
python -m dlsuite.train text --lora --onnx
python -m dlsuite.train recsys
```

## The four tasks, all on real data, all verified
| Task | Model | Data (reachable, no gated hubs) | Result |
|---|---|---|---|
| **Vision** | CNN | sklearn handwritten digits (1,797 images) | **98.1%** test accuracy |
| **Time-series** | 2-layer LSTM | daily min temperatures (3,650 days) | **MAE 0.427** vs 0.500 last-value baseline |
| **Text** | from-scratch Transformer encoder | SMS-spam (5,572 messages, 13.4% spam) | **95.5%** test accuracy |
| **Text + LoRA** | same, PEFT-style | " | **93.1%** accuracy training only **7.3%** of params |
| **Recommender** | matrix factorisation (two-tower) | MovieTweetings (120k real ratings) | **RMSE 1.655** vs 1.843 global-mean baseline |

Every task also exports to **ONNX** and is checked by `onnxruntime`.

## What makes it a framework, not four scripts
- **`dlsuite/harness.py`** — a single `LitTask` LightningModule: give it a model,
  a loss and metric functions and it handles the loop, logging (CSV + optional
  **MLflow**), and ONNX export. All four tasks reuse it unchanged.
- **`dlsuite/lora.py`** — **LoRA implemented from scratch**: a `LoRALinear` that
  freezes the base weight and trains two low-rank matrices (adapter starts as a
  no-op; a unit test asserts this). `inject_lora` swaps targeted linears in any
  model. On the text task this freezes the backbone and trains **6,274 / 85,570
  parameters (7.3%)** for a ~2-point accuracy cost — the PEFT trade-off, measured.
- **`dlsuite/models.py`** — the four small models (CNN, LSTM, custom Transformer
  block, MF). Small on purpose: they train on CPU in seconds.
- **`dlsuite/data.py`** — real-data loaders from GitHub-raw / sklearn only, so the
  whole thing runs with no HuggingFace or torchvision downloads.

## Why from-scratch LoRA and a custom Transformer block
This environment can't reach HuggingFace or torchvision, so instead of calling
`peft.get_peft_model`, LoRA is implemented directly — which demonstrates the
mechanism rather than hiding it. The `inject_lora` API is model-agnostic and
works on a real pretrained transformer too when weights are reachable.

## Verified results
All numbers above were produced in this repo on CPU. The **5-test suite** (one
per task + a LoRA identity-init test) runs in **~16s** and is wired into CI,
which also smoke-trains every task for one epoch and exports ONNX.

## Tools used
PyTorch, PyTorch Lightning, ONNX, ONNX Runtime, scikit-learn, pandas, NumPy,
LoRA / PEFT (from scratch), Transformers (encoder, hand-built), CNNs, LSTMs,
matrix factorisation, MLflow (optional), pytest, GitHub Actions.

## Run
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU wheel
pip install -e ".[dev]"
pytest -q
python -m dlsuite.train <vision|timeseries|text|recsys> [--lora] [--onnx] [--mlflow]
```
