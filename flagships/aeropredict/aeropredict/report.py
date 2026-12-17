"""Summarise runs.jsonl into a Markdown table and figures.

python -m aeropredict.report --results results
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_ORDER = ("constant", "ridge", "gbt", "cnn", "lstm")
LABELS = {
    "constant": "Constant (mean)",
    "ridge": "Ridge regression",
    "gbt": "Gradient-boosted trees",
    "cnn": "1D CNN",
    "lstm": "LSTM",
}


def load_runs(path: Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def selected_by_validation(runs: list[dict]) -> list[dict]:
    """For each subset and seed, keep the model with the lowest validation RMSE.

    This is the number a practitioner would get without peeking at test data.
    """
    groups = defaultdict(list)
    for run in runs:
        groups[(run["subset"], run["seed"])].append(run)
    return [min(group, key=lambda r: r["val"]["rmse"]) for group in groups.values()]


def _mean_std(values) -> str:
    values = np.asarray(values, float)
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f}" if len(values) > 1 else f"{values.mean():.2f}"


def summary_table(runs: list[dict]) -> str:
    by_key = defaultdict(list)
    for run in runs:
        by_key[(run["subset"], run["model"])].append(run)
    chosen = selected_by_validation(runs)
    lines = []
    for subset in sorted({r["subset"] for r in runs}):
        first = next(r for r in runs if r["subset"] == subset)
        seeds = sorted({r["seed"] for r in runs if r["subset"] == subset})
        lines += [
            f"### {subset}",
            "",
            f"{first['train_engines']} training / {first['val_engines']} validation engines "
            f"(split by engine), {first['test_engines']} official test engines, {len(seeds)} seeds.",
            "",
            "| Model | Test RMSE | Test MAE | NASA score | Validation RMSE | Fit time (s) |",
            "|---|---|---|---|---|---|",
        ]
        for model in MODEL_ORDER:
            group = by_key.get((subset, model))
            if not group:
                continue
            lines.append(
                f"| {LABELS[model]} | {_mean_std([r['test']['rmse'] for r in group])} "
                f"| {_mean_std([r['test']['mae'] for r in group])} "
                f"| {_mean_std([r['test']['nasa_score'] for r in group])} "
                f"| {_mean_std([r['val']['rmse'] for r in group])} "
                f"| {np.mean([r['fit_seconds'] for r in group]):.1f} |"
            )
        picks = [r for r in chosen if r["subset"] == subset]
        names = ", ".join(sorted({r["model"] for r in picks}))
        lines += [
            f"| **Selected on validation** ({names}) | {_mean_std([r['test']['rmse'] for r in picks])} "
            f"| {_mean_std([r['test']['mae'] for r in picks])} "
            f"| {_mean_std([r['test']['nasa_score'] for r in picks])} "
            f"| {_mean_std([r['val']['rmse'] for r in picks])} | |",
            "",
        ]
    return "\n".join(lines)


def load_predictions(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def figures(runs: list[dict], predictions: list[dict], out: Path, cap: float) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    subsets = sorted({r["subset"] for r in runs})
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in runs) and m != "constant"]
    written = []

    # 1. Test RMSE per subset and model, mean and std over seeds.
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(models)
    for k, model in enumerate(models):
        stats = [[r["test"]["rmse"] for r in runs if r["subset"] == s and r["model"] == model] for s in subsets]
        ax.bar(
            np.arange(len(subsets)) + (k - (len(models) - 1) / 2) * width,
            [np.mean(v) for v in stats],
            width,
            yerr=[np.std(v, ddof=1) if len(v) > 1 else 0 for v in stats],
            capsize=3,
            label=LABELS[model],
        )
    ax.set_xticks(range(len(subsets)), subsets)
    ax.set_ylabel("Test RMSE (cycles, lower is better)")
    ax.set_title("C-MAPSS test RMSE, mean ± std over seeds")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "test_rmse.png", dpi=120)
    plt.close(fig)
    written.append("test_rmse.png")

    # 2. Predicted vs true RUL for the validation-selected model, seed 0.
    chosen = {(r["subset"], r["seed"]): r["model"] for r in selected_by_validation(runs)}
    fig, axes = plt.subplots(1, len(subsets), figsize=(3.2 * len(subsets), 3.3), squeeze=False)
    for ax, subset in zip(axes[0], subsets, strict=True):
        seed = min(r["seed"] for r in runs if r["subset"] == subset)
        model = chosen[(subset, seed)]
        rows = [p for p in predictions if p["subset"] == subset and int(p["seed"]) == seed and p["model"] == model]
        truth = np.minimum([float(p["true_rul"]) for p in rows], cap)
        pred = np.array([float(p["predicted_rul"]) for p in rows])
        order = np.argsort(truth)
        ax.plot(truth[order], label="True RUL (capped)", color="black", linewidth=1)
        ax.scatter(range(len(order)), pred[order], s=6, label=f"{LABELS[model]}", color="tab:blue")
        ax.set_title(f"{subset}, seed {seed}", fontsize=9)
        ax.set_xlabel("Test engines sorted by true RUL", fontsize=8)
        ax.set_ylabel("RUL (cycles)", fontsize=8)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=120)
    plt.close(fig)
    written.append("predictions.png")

    # 3. Absolute error by true-RUL band, validation-selected models, all seeds.
    bands = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 1_000)]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for k, subset in enumerate(subsets):
        rows = [p for p in predictions if p["subset"] == subset and chosen.get((subset, int(p["seed"]))) == p["model"]]
        truth = np.array([float(p["true_rul"]) for p in rows])
        err = np.abs(np.array([float(p["predicted_rul"]) for p in rows]) - np.minimum(truth, cap))
        in_band = [(truth >= lo) & (truth < hi) for lo, hi in bands]
        means = [err[mask].mean() if mask.any() else 0.0 for mask in in_band]
        ax.bar(np.arange(len(bands)) + (k - 1.5) * 0.2, means, 0.2, label=subset)
    ax.set_xticks(range(len(bands)), ["0–24", "25–49", "50–74", "75–99", "100+"])
    ax.set_xlabel("True remaining life (cycles)")
    ax.set_ylabel("Mean absolute error (cycles)")
    ax.set_title("Error by remaining life, validation-selected model")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "error_by_rul.png", dpi=120)
    plt.close(fig)
    written.append("error_by_rul.png")
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    folders = sorted(p.parent for p in args.results.glob("*/runs.jsonl"))
    if not folders:
        parser.error(f"No */runs.jsonl under {args.results}")
    runs = [r for folder in folders for r in load_runs(folder / "runs.jsonl")]
    predictions = [p for folder in folders for p in load_predictions(folder / "predictions.csv")]
    envs = [json.loads((folder / "environment.json").read_text()) for folder in folders]
    env = envs[0]
    figure_names = figures(runs, predictions, args.results / "figures", env["rul_cap"])
    commits = sorted({e["git_commit"] for e in envs if e["git_commit"]})
    body = [
        "# AeroPredict results",
        "",
        "Generated by `python -m aeropredict.report` from `*/runs.jsonl`. Do not edit by hand.",
        "",
        *[f"- {e['subset']}: `{e['command']}`" for e in envs],
        f"- Code commit: {', '.join(f'`{c}`' for c in commits) or 'unknown'}",
        f"- Dataset SHA-256: `{env['dataset_sha256']}`",
        f"- Window {env['window']} cycles, RUL cap {env['rul_cap']:g}, max {env['max_epochs']} epochs",
        f"- Python {env['python']}, PyTorch {env['torch']} ({env['torch_threads']} CPU threads), "
        f"scikit-learn {env['scikit_learn']}, NumPy {env['numpy']}",
        f"- Platform: {env['platform']}",
        "",
        "Test metrics are computed once per test engine at its last observed cycle, against the",
        f"true RUL clipped at {env['rul_cap']:g}. Values are mean ± sample standard deviation over seeds.",
        "Each seed changes the train/validation engine split and the model initialisation.",
        "",
        summary_table(runs),
        *[f"![{name}](figures/{name})" for name in figure_names],
        "",
    ]
    (args.results / "summary.md").write_text("\n".join(body))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
