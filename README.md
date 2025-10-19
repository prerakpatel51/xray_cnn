# XRAY CNN Project

Comprehensive framework for multi-label thoracic pathology detection on chest X-rays. The repository hosts data preparation utilities, multiple ResNet34-based training pipelines (baseline CNN, pretrained CNN, and Mamba-enhanced hybrids), as well as visualization and reporting tooling.

---

## Directory Overview

| Path | Description |
| --- | --- |
| `configs/` | JSON configs such as `normalization_stats.json` (per-channel dataset mean/std). |
| `data/` | CSV label splits (`train_labels.csv`, `val_labels.csv`, `test_labels.csv`) and metadata. |
| `dataset/images/` | Raw chest X-ray PNGs (ignored by git to avoid large binary commits). |
| `logs/` | Console log dumps from training jobs. |
| `models/` | Reserved for exported TorchScript or ONNX models (optional). |
| `notebooks/` | Exploratory Jupyter notebooks. |
| `scripts/` | Core Python training/evaluation scripts and helper utilities (see below). |
| `checkpoint_*/` | Per-experiment checkpoints (`.pth`) and metrics (`losses.csv`). |
| `plots/` | Generated loss/score plots (`plot_metrics.py`). |
| `report.docx` | Auto-generated project report summarising goals, architecture, and expectations. |

---

## Key Scripts

- `scripts/prepare_data.py` / `scripts/normalize_data.py`: build train/val/test splits and compute channel statistics.
- `scripts/train_cnn.py`: baseline ResNet34 CNN training loop (legacy accuracy metric).
- `scripts/train_cnn_mamba.py`: ResNet34 + Mamba hybrid trained from scratch with stabilised optimisation.
- `scripts/train_pretrained_cnn_mamba.py`: Pretrained ResNet34 + Mamba experiment with freezing, LR warm-up, and safety checks.
- `scripts/train_cnn_mamba.py` & `scripts/train_pretrained_cnn_mamba.py`: expose CLI flags (`--lr`, `--warmup_epochs`, `--clip_grad`, etc.) to run ablations without editing code.
- `scripts/visualize_results.py`: qualitative inspection, confusion matrices, and per-class metrics.
- `plot_metrics.py`: create per-experiment loss/macrof1 plots from the `losses.csv` files.
- `scripts/run_*.sh`: SLURM-friendly wrappers to launch the corresponding Python trainers.

---

## Data & Preprocessing

1. **Images**: Stored as single-channel PNGs in `dataset/images/`; loaders convert to RGB tensors for ResNet compatibility.
2. **Labels**: CSVs list image IDs with 14 pathology indicators plus `No Finding`.
3. **Transforms**: Resize to 224×224, convert to tensors, normalise with dataset stats; training sets additionally use random horizontal flips and ±10° rotations.
4. **Loss Function**: `torch.nn.BCEWithLogitsLoss` for multi-label classification.

---

## Training Features

- **Gradient Safety**: `torch.isfinite` guards plus `clip_grad_norm_` (default 1.0) protect against exploding logits in Mamba experiments.
- **Scheduler**: Warm-up (default 3 epochs) followed by cosine decay with configurable floor (`--min_lr_scale`).
- **Backbone Freezing**: Optional `--freeze_epochs` parameter holds pretrained backbones fixed for early epochs.
- **Metrics**: Macro-F1 (threshold 0.5) tracked for hybrid models; legacy scripts still record element-wise accuracy.
- **Checkpoints**: Each epoch stores `.pth` files with model, optimizer, and metric metadata.

---

## Experiment Catalogue

### Experiment 1 – Baseline ResNet34 CNN
Training a vanilla torchvision ResNet34 from scratch with its final fully connected layer swapped to match the pathology count. No pretraining, schedulers, or auxiliary modules were used. This run provided baseline loss curves, F1 scores, and convergence behaviour to benchmark all subsequent variants.

### Experiment 2 – Pretrained ResNet34 CNN (ImageNet weights)
The same architecture initialised with ImageNet-pretrained weights to quantify the impact of transfer learning. Expected outcome: faster convergence and improved initial accuracy thanks to richer low-level features carried over from natural images.

### Experiment 3 – ResNet34 + Mamba (from scratch)
Introduced two LayerNorm-residual Mamba blocks on top of a scratch-trained ResNet34. This tested whether the state-space head could capture long-range context absent from purely convolutional models, without relying on pretrained priors.

### Experiment 4 – Pretrained ResNet34 + Mamba
Combined the pretrained ResNet34 backbone with the Mamba head. The goal was to blend strong pretrained spatial features with Mamba’s dynamic modelling to improve generalisation and stability.

### Experiment 5 – Updated Pretrained ResNet34 + Mamba (Stabilised)
Addressed NaN/Inf issues seen previously by freezing the backbone for five epochs, adding LayerNorm + residual scaling around Mamba blocks, enabling gradient clipping, and adopting warm-up + cosine LR scheduling. Also introduced macro-F1 logging for balanced evaluation.

### Experiment 6 – Updated ResNet34 + Mamba (from scratch, stabilised)
Applied the same stabilisation stack from Experiment 5 to the scratch variant—ensuring LayerNorm, residual scaling, warm-up/cosine scheduling, and gradient safety extend to non-pretrained setups. Demonstrated that robust training is achievable even from random initialisation.

---

## Visualisation & Reporting

- Run `python plot_metrics.py` to regenerate loss and macro-F1 plots for all experiments.
- `report.docx` captures the project rationale, architecture comparisons, and expected outcomes; update with actual metrics after each training cycle.

---

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Prepare data splits and stats (if needed)
python scripts/prepare_data.py
python scripts/normalize_data.py

# Launch an experiment (example: pretrained Mamba)
python scripts/train_pretrained_cnn_mamba.py --epochs 50 --lr 1e-4

# Plot metrics after training
python plot_metrics.py
```

Adjust CLI flags such as `--freeze_epochs`, `--clip_grad`, or `--warmup_epochs` to reproduce alternative configurations described in the experiment catalogue.

