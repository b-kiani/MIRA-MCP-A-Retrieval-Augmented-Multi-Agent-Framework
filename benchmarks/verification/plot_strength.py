"""Plot paired corruption-severity curves from the completed frozen-model evaluations."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


CLASS_TASKS = {
    "pneumoniamnist": "PneumoniaMNIST",
    "kvasir_landmarks": "Hyper-Kvasir · landmarks",
    "kvasir_pathological": "Hyper-Kvasir · pathology",
    "kvasir_quality": "Hyper-Kvasir · mucosal quality",
    "kvasir_therapeutic": "Hyper-Kvasir · interventions",
}
SEG_TASKS = {"msd_spleen": ("MSD Spleen", "case"), "warsaw": ("Warsaw glioma", "patient"), "lits": ("LiTS", "case")}
FAMILIES = {"gaussian_blur": "Blur", "reduced_brightness": "Reduced brightness", "gaussian_noise": "Noise"}
BACKBONES = {
    "resnet18": ("ResNet-18", "#1f5d8c", "o", "-"),
    "densenet121": ("DenseNet-121", "#b83d22", "s", "--"),
}
INTERVAL = ("change_ci95_low", "change_ci95_high")
LEVELS = (0, 1, 2, 3)


def read_metrics(path, required, metric):
    table = pd.read_csv(path)
    missing = set(required) - set(table)
    if missing:
        raise ValueError(f"{path.name} is missing columns {', '.join(sorted(missing))}")
    if table[list(required)].isna().any().any():
        raise ValueError(f"{path.name} contains missing required values")
    if not table[metric].between(0, 1).all() or any(not table[key].between(-1, 1).all() for key in INTERVAL):
        raise ValueError(f"{path.name} contains invalid scores or paired interval bounds")
    if table[INTERVAL[0]].gt(table[INTERVAL[1]]).any() or not table.level.isin(LEVELS).all():
        raise ValueError(f"{path.name} contains reversed intervals or unexpected severity levels")
    return table


def validate_clean(clean):
    if clean.level != 0 or any(abs(clean[key]) > 1e-12 for key in INTERVAL):
        raise ValueError("The observed clean reference must be level zero with a zero paired change interval")


def classifier_curves(path):
    required = ("task", "backbone", "condition", "level", "balanced_accuracy", *INTERVAL)
    metric = "balanced_accuracy"
    table = read_metrics(path, required, metric)
    conditions = {("clean", 0), *((family, level) for family in FAMILIES for level in LEVELS[1:])}
    expected = {(task, model, family, level) for task in CLASS_TASKS for model in BACKBONES for family, level in conditions}
    observed = list(table[["task", "backbone", "condition", "level"]].itertuples(index=False, name=None))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Classification input must contain one row per full-run task, model and severity condition")
    results = {}
    for (task, model), rows in table.groupby(["task", "backbone"], sort=False):
        clean = rows.loc[rows.condition.eq("clean")].iloc[0]
        validate_clean(clean)
        curves = {}
        for family in FAMILIES:
            comparison = rows.loc[rows.condition.isin(("clean", family))].sort_values("level")
            curves[family] = values(comparison, metric, clean[metric])
        results[task, model] = float(clean[metric]), curves
    return results


def segmentation_curves(path):
    required = ("dataset", "unit", "n", "level", "sigma_pixels", "dice_3d", *INTERVAL)
    metric = "dice_3d"
    table = read_metrics(path, required, metric)
    expected = {(dataset, level) for dataset in SEG_TASKS for level in LEVELS}
    observed = list(table[["dataset", "level"]].itertuples(index=False, name=None))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Segmentation input must contain one row per full-run dataset and blur severity")
    results, common_sigmas = {}, None
    for dataset, rows in table.groupby("dataset", sort=False):
        rows = rows.sort_values("level")
        clean = rows.iloc[0]
        validate_clean(clean)
        sigmas = tuple(rows.sigma_pixels)
        if not np.isfinite(sigmas).all() or sigmas[0] != 0 or (np.diff(sigmas) <= 0).any():
            raise ValueError(f"Unexpected blur sequence for {dataset}")
        if common_sigmas is not None and sigmas != common_sigmas:
            raise ValueError("Segmentation cohorts use different blur sequences")
        common_sigmas = sigmas
        unit = SEG_TASKS[dataset][1]
        sample_size = clean["n"]
        if not rows.unit.eq(unit).all() or not rows.n.eq(sample_size).all() or not np.isfinite(sample_size) or not (sample_size > 0 and sample_size == int(sample_size)):
            raise ValueError(f"Unexpected analysis unit or sample size for {dataset}")
        results[dataset] = float(clean[metric]), int(sample_size), unit, values(rows, metric, clean[metric])
    return results, common_sigmas


def values(rows, metric, clean):
    return 100 * np.column_stack((rows[metric] - clean, rows[list(INTERVAL)].to_numpy()))


def y_limits(curves):
    lo = min(0, *(float(curve.min()) for curve in curves))
    hi = max(0, *(float(curve.max()) for curve in curves))
    margin = max(0.10 * (hi - lo), 0.6)
    return lo - margin, hi + margin


def style_axes(axis, limits):
    axis.set_ylim(*limits)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.grid(color="#e2e7ec", linewidth=0.65)
    axis.axhline(0, color="#667684", linewidth=0.8, linestyle=":", zorder=2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#9aa7b2")
    axis.tick_params(axis="both", length=0, pad=4)
    axis.set_axisbelow(True)


def severity_line(axis, positions, curve, color, marker, linestyle):
    change, lower, upper = curve.T
    axis.fill_between(positions, lower, upper, color=color, alpha=0.14, linewidth=0)
    axis.plot(positions, change, color=color, marker=marker, linestyle=linestyle,
              markersize=4.0, linewidth=1.55, markeredgewidth=0.6, zorder=3)


def section_title(section, heading, ylabel):
    section.suptitle(heading, x=0.035, ha="left", fontsize=13, fontweight="bold", color="#1b2732")
    section.supylabel(ylabel, fontsize=10, color="#293846")


def panel_title(axis, title, clean_text):
    axis.set_title(title, loc="left", pad=16, fontsize=11, fontweight="bold", color="#1b2732")
    axis.text(0, 1.035, clean_text, transform=axis.transAxes, va="bottom", color="#405363", fontsize=8.4)


def plot_classification(section, results):
    section_title(section, "A  Classification", "Balanced accuracy change (pp)")
    axes = section.subplots(2, 3, sharey=True).ravel()
    limits = y_limits([curve for _, families in results.values() for curve in families.values()])
    positions = [np.arange(4) + group * 4.65 for group in range(len(FAMILIES))]
    ticks = np.concatenate(positions)
    for axis, (task, title) in zip(axes, CLASS_TASKS.items()):
        style_axes(axis, limits)
        baselines = [f"{results[task, model][0]:.1%}" for model in BACKBONES]
        panel_title(axis, title, f"Clean  {baselines[0]} ResNet-18   ·   {baselines[1]} DenseNet-121")
        for model, (_, color, marker, line) in BACKBONES.items():
            families = results[task, model][1]
            for x, family in zip(positions, FAMILIES):
                severity_line(axis, x, families[family], color, marker, line)
        for left, right in zip(positions, positions[1:]):
            axis.axvline((left[-1] + right[0]) / 2, color="#e2e7ec", linewidth=0.7, zorder=1)
        axis.set_xlim(ticks[0] - 0.35, ticks[-1] + 0.35)
        axis.set_xticks(ticks, ["C", "1", "2", "3"] * len(FAMILIES))
        axis.set_xticks([x.mean() for x in positions], list(FAMILIES.values()), minor=True)
        axis.tick_params(axis="x", which="minor", pad=15, length=0, labelsize=8.0, labelcolor="#405363")

    legend_axis = axes[-1]
    legend_axis.set_axis_off()
    handles = [Line2D([0], [0], label=name, color=color, marker=marker, linestyle=line, linewidth=1.55)
               for name, color, marker, line in BACKBONES.values()]
    legend_axis.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5, borderaxespad=0,
                      bbox_to_anchor=(0.02, 0.97), handlelength=2.7, labelspacing=0.8)
    legend_axis.text(0.02, 0.54, "C = clean. Levels 1–3 increase severity\nwithin each corruption family.\npp = percentage points.\n\nShading shows pointwise 95% paired\nbootstrap intervals for change from clean.",
                     transform=legend_axis.transAxes, va="top", fontsize=8.5, color="#405363", linespacing=1.35)


def plot_segmentation(section, results, sigmas):
    section_title(section, "B  Segmentation", "Mean 3D Dice change (pp)")
    axes = section.subplots(1, 3, sharey=True)
    limits = y_limits([curve for *_, curve in results.values()])
    for axis, (dataset, (title, _)) in zip(axes, SEG_TASKS.items()):
        clean, n, unit, curve = results[dataset]
        style_axes(axis, limits)
        label = f"{n} {unit}" if n == 1 else f"{n} {unit}s"
        if dataset == "msd_spleen":
            label += ", descriptive"
        panel_title(axis, title, f"Clean  {clean:.1%}   ·   {label}")
        severity_line(axis, sigmas, curve, "#276b58", "o", "-")
        margin = sigmas[-1] * 0.06
        axis.set_xlim(-margin, sigmas[-1] + margin)
        axis.set_xticks(sigmas, ["Clean", *(f"{sigma:g}" for sigma in sigmas[1:])])
        axis.set_xlabel("Gaussian blur σ (pixels)", fontsize=8.5, labelpad=5, color="#405363")


def plot(classification, segmentation, output):
    if output.suffix.lower() != ".png":
        raise ValueError("Select a .png output file")
    classification = classifier_curves(classification)
    segmentation, sigmas = segmentation_curves(segmentation)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "text.color": "#293846", "figure.facecolor": "white"}):
        fig = plt.figure(figsize=(12.6, 8.0), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.13, h_pad=0.10, wspace=0.075, hspace=0.13)
        fig.suptitle("Performance under controlled image corruption", x=0.035, ha="left",
                     fontsize=19, fontweight="bold", color="#1b2732")
        top, bottom = fig.subfigures(2, 1, height_ratios=(2.2, 1.05), hspace=0.06)
        plot_classification(top, classification)
        plot_segmentation(bottom, segmentation, sigmas)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, format="png", metadata={"Description": "Paired changes and pointwise 95% intervals, with absolute clean scores labelled separately."})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification", required=True, type=Path)
    parser.add_argument("--segmentation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.classification, args.segmentation, args.output)


if __name__ == "__main__":
    main()
