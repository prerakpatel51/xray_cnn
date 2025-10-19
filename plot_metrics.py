#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

# Matplotlib is imported lazily inside plot_metric so the script works even in
# environments where plotting is optional.


ModelSpec = Tuple[str, Path]


DEFAULT_MODELS: Tuple[ModelSpec, ...] = (
    ("cnn", Path("checkpoint_cnn/losses.csv")),
    ("cnn_mamba", Path("checkpoint_cnn_mamba/losses.csv")),
    ("pretrained_cnn_mamba", Path("checkpoint_pretrained_cnn_mamba/losses.csv")),
)


SCORE_METRIC_CANDIDATES = [
    ("Train Macro F1", "train_macro_f1"),
    ("Train F1", "train_f1"),
    ("Train Accuracy", "train_acc"),
    ("Train Score", "train_score"),
]

VAL_SCORE_METRIC_CANDIDATES = [
    ("Val Macro F1", "val_macro_f1"),
    ("Val F1", "val_f1"),
    ("Val Accuracy", "val_acc"),
    ("Val Score", "val_score"),
]


def load_metrics(csv_path: Path) -> Dict[str, List[float]]:
    """Read a metrics CSV into a dict[str, List[float]], coercing non-numeric values to NaN."""
    data: Dict[str, List[float]] = {}
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No headers found in metrics file: {csv_path}")

        for column in reader.fieldnames:
            data[column] = []

        for row in reader:
            for column in reader.fieldnames:
                raw_value = row.get(column, "")
                if raw_value is None:
                    raw_value = ""

                raw_value = raw_value.strip()
                if raw_value == "":
                    data[column].append(math.nan)
                    continue

                try:
                    data[column].append(float(raw_value))
                except ValueError:
                    lowered = raw_value.lower()
                    if lowered in {"nan", "+inf", "inf", "infinity"}:
                        data[column].append(float(raw_value))
                    elif lowered == "-inf":
                        data[column].append(float("-inf"))
                    else:
                        data[column].append(math.nan)
    return data


def plot_metric(
    data: Dict[str, List[float]],
    model_name: str,
    metric_pairs: Iterable[Tuple[str, str]],
    ylabel: str,
    title_suffix: str,
    output_path: Path,
) -> None:
    """Plot the given metric pairs (display label, column) against epochs."""
    import matplotlib.pyplot as plt  # Delayed import to avoid unnecessary dependency at import time

    epochs = data.get("epoch")
    if epochs is None:
        raise ValueError(f"'epoch' column missing for model '{model_name}'")

    epochs_array = np.asarray(epochs, dtype=float)
    valid_epochs = np.isfinite(epochs_array)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    plotted_any = False

    for label, column in metric_pairs:
        series = data.get(column)
        if series is None:
            continue
        values = np.asarray(series, dtype=float)
        if values.shape != epochs_array.shape:
            continue
        mask = valid_epochs & np.isfinite(values)
        if not mask.any():
            continue
        ax.plot(epochs_array[mask], values[mask], label=label)
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        raise ValueError(f"No finite values to plot for model '{model_name}' in {output_path.name}")

    pretty_name = model_name.replace("_", " ").title()
    ax.set_title(f"{pretty_name} {title_suffix}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def resolve_models(include: Iterable[str] | None) -> Tuple[ModelSpec, ...]:
    if include is None:
        return DEFAULT_MODELS

    include_set = {name.strip() for name in include}
    resolved = []
    for name, path in DEFAULT_MODELS:
        if name in include_set:
            resolved.append((name, path))
            include_set.remove(name)
    if include_set:
        missing = ", ".join(sorted(include_set))
        raise ValueError(f"Unknown model name(s): {missing}")
    return tuple(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot training/validation loss and accuracy curves for the available models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional list of model names to include. Defaults to all known models.",
    )
    parser.add_argument(
        "--output-dir",
        default="plots",
        help="Directory where the generated plots are saved (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    models = resolve_models(args.models)

    for model_name, csv_path in models:
        if not csv_path.exists():
            raise FileNotFoundError(f"Metrics file not found for model '{model_name}': {csv_path}")
        data = load_metrics(csv_path)

        loss_path = output_dir / f"{model_name}_loss.png"
        acc_path = output_dir / f"{model_name}_accuracy.png"

        score_pairs = []
        for label, column in SCORE_METRIC_CANDIDATES:
            if column in data:
                score_pairs.append((label, column))
                break
        for label, column in VAL_SCORE_METRIC_CANDIDATES:
            if column in data:
                score_pairs.append((label, column))
                break

        plot_metric(
            data,
            model_name,
            metric_pairs=(("Train Loss", "train_loss"), ("Val Loss", "val_loss")),
            ylabel="Loss",
            title_suffix="Loss",
            output_path=loss_path,
        )
        if score_pairs:
            plot_metric(
                data,
                model_name,
                metric_pairs=score_pairs,
                ylabel="Score",
                title_suffix="Score",
                output_path=acc_path,
            )
        else:
            acc_path.unlink(missing_ok=True)
            print(f"[{model_name}] Warning: no accuracy/F1 columns found to plot.")
            acc_path = None

        if acc_path:
            print(f"[{model_name}] Saved plots to {loss_path} and {acc_path}")
        else:
            print(f"[{model_name}] Saved loss plot to {loss_path}")


if __name__ == "__main__":
    main()
