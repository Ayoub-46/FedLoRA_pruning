"""Plot a saved Taylor overlap report (requires matplotlib in the active environment)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def block_number(name):
    return int(re.search(r"encoder\.layers\.(\d+)", name).group(1))


def plot(report_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads(Path(report_path).read_text())
    all_clean = report["comparisons"]["clean_all_vs_triggered_non_target"]
    matched = report["comparisons"]["matched_non_target"]
    adapter = report["coordinates"] == "adapter_and_head"
    family = "adapter" if adapter else "clip_block"
    groups = {}
    for name, kind in report["families"].items():
        if kind == family:
            groups.setdefault(block_number(name), []).append(name)
    if not groups:
        raise ValueError("plot requires encoder block outputs or adapter/head coordinates")
    x = sorted(groups)

    def overlaps(rows):
        result = []
        for index in x:
            values = [rows[n]["overlap"] for n in groups[index]
                      if rows[n]["overlap"] is not None]
            result.append(float(np.mean(values)) if values else np.nan)
        return result

    figure, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True,
                                gridspec_kw={"height_ratios": [1, 1.2, 1.4]})
    axes[0].plot(x, overlaps(all_clean), "o--", label="All clean images")
    axes[0].plot(x, overlaps(matched), "s-",
                 label="Matched non-target images")
    top_title = ("Mean LoRA-output overlap within each encoder block" if adapter else
                 "Encoder block outputs (including residuals)")
    axes[0].set(title=top_title, ylabel="Overlap",
                ylim=(0, 1.02), xticks=x, xlabel="Encoder block (zero-based)")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="lower left")
    leaves = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    matrix = np.full((len(leaves), len(x)), np.nan)
    extras = []
    for name, row in matched.items():
        if report["families"][name] not in (("adapter", "head") if adapter else ("projection",)):
            continue
        if "encoder.layers." in name:
            leaf = name.rsplit(".", 1)[-1]
            if leaf in leaves:
                matrix[leaves.index(leaf), x.index(block_number(name))] = row["overlap"]
        else:
            extras.append(f"{name.rsplit('.', 1)[-1]}: {row['overlap']:.3f}"
                          if row["overlap"] is not None else f"{name}: undefined")
    if np.isfinite(matrix).any():
        heat = axes[1].imshow(matrix, vmin=0, vmax=1, aspect="auto", cmap="viridis")
        axes[1].set(yticks=range(len(leaves)), yticklabels=leaves,
                    xticks=range(len(x)), xticklabels=x,
                    title=("LoRA output contributions: matched non-target overlap" if adapter else
                           "Whole projection outputs: matched non-target overlap"),
                    xlabel="Encoder block (zero-based)")
        figure.colorbar(heat, ax=axes[1], label="Overlap", pad=0.02)
        axes[1].set_ylabel("Projection")
    else:
        axes[1].set_visible(False)
    classes = list(report["by_original_class"])
    matrix = np.array([overlaps(report["by_original_class"][c]) for c in classes], dtype=float)
    heat = axes[2].imshow(matrix, vmin=0, vmax=1, aspect="auto", cmap="viridis")
    names = report["class_names"]
    axes[2].set(yticks=range(len(classes)), yticklabels=[names[int(c)] for c in classes],
                xticks=range(len(x)), xticklabels=x,
                title=("Mean LoRA-output overlap within each original non-target class" if adapter
                       else "Encoder block overlap within each original non-target class"),
                xlabel="Encoder block (zero-based)")
    figure.colorbar(heat, ax=axes[2], label="Overlap", pad=0.02)
    metrics = report["behavior"]
    dataset_title = "CIFAR-10" if report.get("dataset") == "cifar10" else "EuroSAT"
    title = (f"{dataset_title} {report['arm']}, round {report['checkpoint_round']} — validation\n"
             f"Clean accuracy {metrics['clean_accuracy']:.2%}; ASR {metrics['asr']:.2%}; "
             f"{report['clean_count']:,} clean / "
             f"{report['triggered_non_target_count']:,} triggered")
    figure.suptitle(title, fontsize=13)
    if extras:
        figure.supxlabel("Additional matched feature overlaps: " + "; ".join(extras), fontsize=9)
    output = Path(output)
    if output.suffix not in (".png", ".pdf", ".svg"):
        raise ValueError("plot output must be .png, .pdf, or .svg")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.report, args.output)


if __name__ == "__main__":
    main()
