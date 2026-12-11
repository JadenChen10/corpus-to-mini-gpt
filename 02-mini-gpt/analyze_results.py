#!/usr/bin/env python3
"""
Summarise the hyperparameter experiments.

Reads runs/<name>/history.json for every run and
  1. writes results/results_summary.json (final and best metrics for every run),
  2. draws figures/loss_curves.png and figures/perplexity_curves.png, one panel per
     hyperparameter, each variant compared with the baseline,
  3. copies the checkpoint of the run with the lowest final validation perplexity to
     mini_gpt_checkpoint.pt (the submitted model).

Usage:
    python analyze_results.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # render to files, no display needed
import matplotlib.pyplot as plt           # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent

# What each run changes relative to the baseline (lr 1e-3, batch 32, 2 layers, 128-dim, seq 128).
CHANGED = {
    "baseline": "- (baseline)",
    "lr_5e-4": "learning rate 5e-4",
    "bs_16": "batch size 16",
    "bs_64": "batch size 64",
    "layers_1": "1 layer",
    "emb_64": "embedding 64",
    "emb_256": "embedding 256",
    "seq_64": "seq length 64 (batch 64)",
}
# One figure panel per hyperparameter: (title, [(run, legend label), ...]).
GROUPS = [
    ("Learning rate", [("baseline", "lr 1e-3"), ("lr_5e-4", "lr 5e-4")]),
    ("Batch size", [("bs_16", "batch 16"), ("baseline", "batch 32"), ("bs_64", "batch 64")]),
    ("Number of layers", [("layers_1", "1 layer"), ("baseline", "2 layers")]),
    ("Embedding size", [("emb_64", "64-dim"), ("baseline", "128-dim"), ("emb_256", "256-dim")]),
    ("Sequence length", [("seq_64", "seq 64 (batch 64)"), ("baseline", "seq 128 (batch 32)")]),
]
BASELINE_COLOR = "tab:blue"
OTHER_COLORS = ["tab:orange", "tab:green"]


def resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else SCRIPT_DIR / path


def load_histories(runs_dir: Path) -> dict[str, dict]:
    histories = {}
    for path in sorted(runs_dir.glob("*/history.json")):
        with open(path, encoding="utf-8") as f:
            history = json.load(f)
        if history.get("completed"):
            histories[history["run_name"]] = history
        else:
            print(f"[warn] {path.parent.name} is not completed; left out")
    return histories


def largest_loss_jump(step_log: list[dict], window: int = 5) -> dict:
    """Biggest rise of the logged training loss above the minimum of the previous `window` entries,
    and the first later step at which the loss is back near its pre-jump level."""
    best = {"jump": 0.0, "step": None, "loss": None, "recovered_by_step": None}
    for i in range(window, len(step_log)):
        before = [s["train_loss"] for s in step_log[i - window:i]]
        jump = step_log[i]["train_loss"] - min(before)
        if jump > best["jump"]:
            level = sum(before) / window + 0.05
            recovered = next((s["step"] for s in step_log[i + 1:] if s["train_loss"] <= level), None)
            best = {"jump": jump, "step": step_log[i]["step"], "loss": step_log[i]["train_loss"],
                    "recovered_by_step": recovered}
    return best


def summarise(name: str, history: dict) -> dict:
    cfg, train_args = history["model_config"], history["train_args"]
    trained = [e for e in history["epochs"] if e["epoch"] > 0]
    final = trained[-1]
    best = min(trained, key=lambda e: e["val_loss"])
    speeds = [e["train_tokens_per_s"] for e in trained]
    return {
        "run": name,
        "changed": CHANGED.get(name, "?"),
        "n_layer": cfg["n_layer"], "n_head": cfg["n_head"], "n_embd": cfg["n_embd"],
        "seq_len": cfg["block_size"], "batch_size": train_args["batch_size"], "lr": train_args["lr"],
        "params_total": history["params_total"],
        "params_non_embedding": history["params_non_embedding"],
        "tokens_per_step": history["tokens_per_step"],
        "epochs": final["epoch"],
        "optimizer_steps": final["optimizer_steps"],
        "initial_val_loss": history["epochs"][0]["val_loss"],
        "final_train_loss": final["train_loss"], "final_train_ppl": final["train_ppl"],
        "final_val_loss": final["val_loss"], "final_val_ppl": final["val_ppl"],
        "best_val_ppl": best["val_ppl"], "best_epoch": best["epoch"],
        "total_time_s": history["total_time_s"],
        "train_tokens_per_s": round(sum(speeds) / len(speeds)),
        "train_tokens_per_s_range": [min(speeds), max(speeds)],
        "val_loss_by_epoch": [e["val_loss"] for e in history["epochs"]],
        "largest_loss_jump": largest_loss_jump(history["step_log"]),
    }


def panel_colors(members: list[tuple[str, str]]) -> dict[str, str]:
    others = iter(OTHER_COLORS)
    return {run: BASELINE_COLOR if run == "baseline" else next(others) for run, _ in members}


def draw_style_key(ax, entries: list[tuple[dict, str]], title: str) -> None:
    """Use the spare 6th grid cell to explain the line styles."""
    ax.axis("off")
    handles = [plt.Line2D([], [], color="0.3", **style) for style, _ in entries]
    ax.legend(handles, [label for _, label in entries], loc="center", frameon=False, fontsize=10,
              title=title, title_fontsize=10)


def plot_loss_curves(histories: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    axes = axes.ravel()
    lowest = min(min(e["val_loss"] for e in h["epochs"]) for h in histories.values())
    lowest = min(lowest, min(s["train_loss"] for h in histories.values() for s in h["step_log"]))
    for ax, (title, members) in zip(axes, GROUPS):
        colors = panel_colors(members)
        for run, label in members:
            if run not in histories:
                continue
            h = histories[run]
            steps = h["step_log"]
            ax.plot([s["tokens_seen"] / 1e6 for s in steps], [s["train_loss"] for s in steps],
                    color=colors[run], linewidth=0.8, alpha=0.75)
            ax.plot([e["tokens_seen"] / 1e6 for e in h["epochs"]], [e["val_loss"] for e in h["epochs"]],
                    color=colors[run], marker="o", markersize=4, linestyle="--", linewidth=1.2, label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("training tokens seen (millions)")
        ax.set_ylabel("cross-entropy loss")
        ax.set_ylim(lowest - 0.3, 8.0)   # clipped at 8 so later differences stay visible
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    draw_style_key(axes[-1], [({"linewidth": 0.8}, "training loss (mean of every 10 steps)"),
                              ({"marker": "o", "linestyle": "--"}, "validation loss (end of each epoch)")],
                   "Line styles\n(y-axis clipped at 8; start = 10.85)")
    fig.suptitle("Training and validation loss", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_perplexity_curves(histories: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    axes = axes.ravel()
    for ax, (title, members) in zip(axes, GROUPS):
        colors = panel_colors(members)
        for run, label in members:
            if run not in histories:
                continue
            epochs = histories[run]["epochs"]
            ax.plot([e["epoch"] for e in epochs], [e["val_ppl"] for e in epochs],
                    color=colors[run], marker="o", markersize=4, linewidth=1.4, label=label)
            trained = [e for e in epochs if e["epoch"] > 0]
            ax.plot([e["epoch"] for e in trained], [e["train_ppl"] for e in trained],
                    color=colors[run], linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_ylabel("perplexity (log scale)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
    draw_style_key(axes[-1], [({"marker": "o", "linewidth": 1.4}, "validation perplexity"),
                              ({"linestyle": ":", "linewidth": 1.2}, "training perplexity (dropout on)")],
                   "Line styles\n(epoch 0 = before training)")
    fig.suptitle("Perplexity per epoch", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise runs, plot curves, pick the submitted checkpoint")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--best-checkpoint", default="mini_gpt_checkpoint.pt")
    args = parser.parse_args()

    runs_dir = resolve(args.runs_dir)
    histories = load_histories(runs_dir)
    if not histories:
        raise SystemExit(f"No completed runs in {runs_dir}")
    expected = [name for name in CHANGED if name not in histories]
    if expected:
        print(f"[warn] missing runs: {', '.join(expected)}")

    order = [name for name in CHANGED if name in histories] + [n for n in histories if n not in CHANGED]
    rows = [summarise(name, histories[name]) for name in order]
    best = min(rows, key=lambda r: r["final_val_ppl"])

    results_dir, figures_dir = resolve(args.results_dir), resolve(args.figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_loss_curves(histories, figures_dir / "loss_curves.png")
    plot_perplexity_curves(histories, figures_dir / "perplexity_curves.png")

    best_out = resolve(args.best_checkpoint)
    shutil.copyfile(runs_dir / best["run"] / "checkpoint.pt", best_out)

    reference = histories.get("baseline", next(iter(histories.values())))
    summary = {"runs": rows, "best_run": best["run"], "submitted_checkpoint": args.best_checkpoint,
               "completed_runs": len(rows), "expected_runs": len(CHANGED),
               "device": reference["device"], "torch_version": reference["torch_version"]}
    with open(results_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"{'run':10s} {'changed':26s} {'params':>10s} {'steps':>6s} {'tok/step':>8s} "
          f"{'train loss':>10s} {'val loss':>9s} {'val ppl':>8s} {'best ppl (ep)':>14s} {'time':>6s}")
    for r in rows:
        print(f"{r['run']:10s} {r['changed']:26s} {r['params_total']:>10,} {r['optimizer_steps']:>6} "
              f"{r['tokens_per_step']:>8,} {r['final_train_loss']:>10.4f} {r['final_val_loss']:>9.4f} "
              f"{r['final_val_ppl']:>8.1f} {r['best_val_ppl']:>9.1f} ({r['best_epoch']}) {r['total_time_s']:>5.0f}s")
    print(f"{len(rows)}/{len(CHANGED)} runs completed. Best final validation perplexity: {best['run']} "
          f"({best['final_val_ppl']:.1f}) -> {best_out.name}")


if __name__ == "__main__":
    main()
