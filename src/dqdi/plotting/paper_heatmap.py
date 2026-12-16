"""Paper version of the isolation heatmap.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from dqdi.plotting.isolation_heatmap import (
    MINMAX, aggregate_over_seeds, change_from_clean, collect_rows, format_std, format_value,
)

#rows dropped from other experiments on other datasets
EXCLUDED_METRICS = {"PatientLevelCompletenessAge", "MetadataCompleteness", "MMD_device_age", "MMD_device_sex",
                    "SignalCompleteness", "Resolution", "IQR_age"}

TARGETED_DEGRADATION_MEASURES = {"SNR", "LabelAgreement", "RareClassPrevalence"}

TARGET_CLUSTER = "Targeted degradation"

N_RARE_CLASSES = 2


def add_rare_class_prevalence(raw_results: list[dict]) -> list[str]:
    clean = next(r for r in raw_results if r["theta"] == 0)["train_class_prevalence"]
    rare = sorted(clean, key=clean.get)[:N_RARE_CLASSES]
    for r in raw_results:
        prev = r["train_class_prevalence"]
        r.setdefault("custom_metrics", {})["RareClassPrevalence"] = {
            "value": float(np.mean([prev[c] for c in rare]))}
    return rare

CLUSTER_ORDER = ["Measurement Process", "Representativeness", "Timeliness", "Consistency", "Informativeness"]
METRIC_CLUSTERS = {
    **dict.fromkeys(["MetadataCompleteness", "MetadataCompleteness_full", "SampleEntropy", "SNR",
                     "SignalCompleteness", "CompletenessMeasurements", "PatientLevelCompletenessAge",
                     "LabelAgreement"], "Measurement Process"),
    **dict.fromkeys(["DatasetSize", "Resolution", "MultiClassGeneralizedImbalanceRatio",
                     "MultiLabelGeneralizedImbalanceRatio", "HillNumbers_device", "HillNumbers_sex",
                     "IQR_age", "Range_age", "StdDev_age", "Range_height", "StdDev_height",
                     "Range_weight", "StdDev_weight", "DetailOfData", "SamplingFrequency"], "Representativeness"),
    "CurrencyHeinrich": "Timeliness",
    **dict.fromkeys(["MMD_sex_age", "MMD_sex_height", "MMD_sex_weight",
                     "MMD_device_age", "MMD_device_sex"], "Consistency"),
    **dict.fromkeys(["Duplicates", "PCC_age", "PCC_sex", "PCC_device"], "Informativeness"),
}



DISPLAY_RANGES = {
    **dict.fromkeys(["MetadataCompleteness", "MetadataCompleteness_full", "SignalCompleteness",
                     "CompletenessMeasurements", "PatientLevelCompletenessAge", "LabelAgreement",
                     "Duplicates", "CurrencyHeinrich", "MultiClassGeneralizedImbalanceRatio",
                     "MultiLabelGeneralizedImbalanceRatio", "PCC_age", "PCC_sex", "PCC_device", "perf",
                     "RareClassPrevalence"],
                    "[0, 1]"),
    "SNR": "[−∞, ∞]",
    "Resolution": "[1, ∞)",
    **dict.fromkeys(["SampleEntropy", "DatasetSize", "DetailOfData", "SamplingFrequency",
                     "IQR_age", "Range_age", "StdDev_age", "Range_height", "StdDev_height",
                     "Range_weight", "StdDev_weight",
                     "MMD_sex_age", "MMD_sex_height", "MMD_sex_weight"], "[0, ∞)"),
}


DISPLAY_NAMES = {
    "RareClassPrevalence": "Rare-class prevalence",
    "LabelAgreement": "Label agreement",
    "SNR": "Signal-to-noise ratio",
    "SampleEntropy": "Sample entropy",
    "MetadataCompleteness_full": "Metadata completeness",
    "SignalCompleteness": "Signal completeness",
    "CompletenessMeasurements": "Completeness of measurements",
    "DatasetSize": "Dataset size",
    "Resolution": "Resolution",
    "MultiClassGeneralizedImbalanceRatio": "Generalized imbalance ratio (multi-class)",
    "MultiLabelGeneralizedImbalanceRatio": "Generalized imbalance ratio (multi-label)",
    "HillNumbers_device": "Hill numbers (device)",
    "HillNumbers_sex": "Hill numbers (sex)",
    "IQR_age": "Interquartile range (age)",
    "Range_age": "Range (age)",
    "StdDev_age[std]": "Standard deviation (age)",
    "StdDev_age[mean]": "Mean (age)",
    "Range_height": "Range (height)",
    "StdDev_height[std]": "Standard deviation (height)",
    "StdDev_height[mean]": "Mean (height)",
    "Range_weight": "Range (weight)",
    "StdDev_weight[std]": "Standard deviation (weight)",
    "StdDev_weight[mean]": "Mean (weight)",
    "DetailOfData": "Detail of data",
    "SamplingFrequency": "Sampling frequency",
    "CurrencyHeinrich": "Currency Heinrich",
    "MMD_sex_age": "MMD (age between sexes)",
    "MMD_sex_height": "MMD (height between sexes)",
    "MMD_sex_weight": "MMD (weight between sexes)",
    "Duplicates": "Duplicates",
    "PCC_age": "Pearson correlation (age)",
    "PCC_sex": "Pearson correlation (sex)",
    "PCC_device": "Pearson correlation (device)",
}


def _display_range(base: str, natural_range) -> str:
    if base.startswith("HillNumbers") and isinstance(natural_range, tuple):
        return f"[{format_value(natural_range[0])}, {format_value(natural_range[1])}]"
    return DISPLAY_RANGES.get(base, "")


def _label_width(labels: list[str], fontsize: float, bold_rows: set[int]) -> float:
    """Width in inches of the widest row label (target rows are bold), plus the
    tick padding, so the label column ends exactly where the longest label starts."""
    fig = plt.figure()
    renderer = fig.canvas.get_renderer()
    w = max((fig.text(0, 0, l, fontsize=fontsize,
                      fontweight="bold" if i in bold_rows else "normal")
             .get_window_extent(renderer).width for i, l in enumerate(labels)), default=0.0)
    plt.close(fig)
    return w / fig.dpi + plt.rcParams["ytick.major.pad"] / 72


def _cluster_spans(clusters: list[str]) -> list[tuple[int, int, str]]:
    """(first row, n rows, cluster) for each run of equal consecutive clusters."""
    spans = []
    for i, c in enumerate(clusters):
        if spans and spans[-1][2] == c:
            spans[-1] = (spans[-1][0], spans[-1][1] + 1, c)
        else:
            spans.append((i, 1, c))
    return spans


def plot_paper_heatmap(raw_results: list[dict], out_path: Path, target_metric: str,
                       performance_label: str = "Test AUC", title: str | None = None,
                       show_clusters: bool = False, final: bool = False,
                       normalize_theta: bool = False) -> None:
    target_suffix = ""
    if target_metric == "RareClassPrevalence":
        raw_results = copy.deepcopy(raw_results)
        target_suffix = f" ({', '.join(add_rare_class_prevalence(raw_results))})"
    results, stds = aggregate_over_seeds(raw_results)
    thetas = [r["theta"] for r in results]
    if normalize_theta:
        thetas = [t / max(thetas) for t in thetas]
    metric_rows, _ = collect_rows(results)
    std_rows = {} if stds is None else {k: v[0] for k, v in collect_rows(stds)[0].items()}
    std_rows[performance_label] = [float(r["test_accuracy"]) for r in stds] if stds else None

    ordered = [(performance_label, performance_label, [float(r["test_accuracy"]) for r in results], MINMAX, "perf")]
    target_keys = [k for k, (_, _, base) in metric_rows.items() if base == target_metric]
    if not target_keys:
        raise KeyError(f"target {target_metric!r} not found in the results")
    ordered += [(k, k.replace(target_metric, target_metric + target_suffix, 1), metric_rows[k][0], MINMAX,
                 target_metric) for k in target_keys]
    n_target = len(target_keys)
    others = [(k, k, vals, rng, base) for k, (vals, rng, base) in metric_rows.items()
              if k not in target_keys and base not in EXCLUDED_METRICS | TARGETED_DEGRADATION_MEASURES]
    if show_clusters:
        missing = sorted({row[4] for row in others} - METRIC_CLUSTERS.keys())
        if missing:
            raise KeyError(f"no METRIC cluster known for {missing} - add them to METRIC_CLUSTERS")
        others.sort(key=lambda row: CLUSTER_ORDER.index(METRIC_CLUSTERS[row[4]]))  # stable
    ordered += others

    labels, colors, annot = [], [], []
    for key, label, vals, rng, base in ordered:
        c, flat, scale = change_from_clean(base, vals, rng)
        if final:
            name = label.replace(" (MetricLib)", "").replace(" (custom)", "")
            rng_text = _display_range(base, metric_rows[key][1] if key in metric_rows else None)
            if target_suffix and base == target_metric:
                # rare classes go on the range line, so the bold label stays short
                name = name.replace(target_suffix, "", 1)
                rng_text = f"{target_suffix.strip()} {rng_text}"
            name = DISPLAY_NAMES.get(name, name)
            labels.append(f"{name}\n{rng_text}" if rng_text else name)
            colors.append(c)
            s = std_rows.get(key)
            annot.append([f"{format_value(x)}\n{format_std(sd)}" for x, sd in zip(vals, s)] if s
                         else [format_value(x) for x in vals])
            continue
        # no "(constant)" / "[rel.]" tag in the paper - the cells show both
        label = label if base in ("perf", target_metric) or flat or scale == "[rel.]" else f"{label}  {scale}"
        # metric name on line 1, "(MetricLib) [range]" on line 2 - fits the fixed label column
        # (the two imbalance ratios are too long for one line and get hyphenated too)
        labels.append(label.replace(" (", "\n(", 1).replace("GeneralizedImbalance", "Generalized-\nImbalance"))
        colors.append(c)
        s = std_rows.get(key)
        annot.append([f"{format_value(x)}\n{format_std(sd)}" for x, sd in zip(vals, s)] if s
                     else [format_value(x) for x in vals])
    colors, annot = np.array(colors), np.array(annot)

    n_rows, n_cols = colors.shape

    # explicit layout in inches: [labels | heatmap | colorbars]
    cell_w, cell_h = 1.15, 0.36
    bold_rows = set(range(1, 1 + n_target))
    label_w = _label_width(labels, fontsize=8, bold_rows=bold_rows) + 0.03  # fit the longest row label, no gap to the cluster column
    cluster_w = 1.3 if show_clusters else 0.0  # [clusters | labels | heatmap | colorbars]
    hm_w, hm_h = cell_w * n_cols, cell_h * n_rows
    cbar_gap, cbar_w, cbar_label_w = 0.25, 0.18, 1.0
    top, bottom, right = 0.5, 0.8, 0.2
    W = cluster_w + label_w + hm_w + cbar_gap + cbar_w + cbar_label_w + right
    H = top + hm_h + bottom
    fig = plt.figure(figsize=(W, H))

    def box(x, y_top, w, h):  # inches from left / from top -> figure fractions
        return [x / W, 1 - (y_top + h) / H, w / W, h / H]

    ax = fig.add_axes(box(cluster_w + label_w, top, hm_w, hm_h))
    if show_clusters:
        # performance row has no cluster; target rows get TARGET_CLUSTER, the rest their METRIC cluster
        clusters = [""] + [TARGET_CLUSTER] * n_target + [METRIC_CLUSTERS[row[4]] for row in ordered[1 + n_target:]]
        cax_cl = fig.add_axes(box(0, top, cluster_w, hm_h))
        cax_cl.set_xlim(0, 1)
        cax_cl.set_ylim(n_rows, 0)
        cax_cl.axis("off")
        shade = 0
        for start, n, cluster in _cluster_spans(clusters):
            if not cluster:
                continue
            if cluster == TARGET_CLUSTER:  # no background, only the text
                cax_cl.text(0.5, start + n / 2, cluster.replace(" ", "\n"), ha="center", va="center",
                            fontsize=8, fontweight="bold")
                continue
            cax_cl.add_patch(plt.Rectangle((0, start), 1, n, facecolor=("#e6e6e6", "#f3f3f3")[shade % 2],
                                           edgecolor="white", linewidth=1.0))
            shade += 1
            cax_cl.text(0.5, start + n / 2, cluster.replace(" ", "\n"), ha="center", va="center",
                        fontsize=8, fontweight="bold")
        cax_cl.axhline(1, color="white", linewidth=4)
        if not final:
            cax_cl.set_title("METRIC cluster", fontsize=9)
    x_cbar = cluster_w + label_w + hm_w + cbar_gap
    cbar_perf = fig.add_axes(box(x_cbar, top, cbar_w, 0.3 * hm_h))
    cbar_dq = fig.add_axes(box(x_cbar, top + 0.4 * hm_h, cbar_w, 0.6 * hm_h))

    perf_mask = np.zeros_like(colors, dtype=bool)
    perf_mask[1:] = True
    common = dict(ax=ax, vmin=0.0, vmax=1.0, annot=annot, fmt="", linewidths=1.0, linecolor="white",
                  annot_kws={"fontsize": 7}, xticklabels=[f"θ={t:g}" for t in thetas], yticklabels=labels)
    sns.heatmap(colors, mask=~perf_mask, cmap="Blues", cbar_ax=cbar_dq,
                cbar_kws={"label": "data quality metrics\n[change from θ=0 to max(value range)]"}, **common)
    sns.heatmap(colors, mask=perf_mask, cmap="Reds", cbar_ax=cbar_perf,
                cbar_kws={"label": f"model performance\n[change from θ={thetas[0]:g} to θ={thetas[-1]:.1f}]"}, **common)
    ax.axhline(1, color="white", linewidth=4)
    if not show_clusters:
        ax.axhline(1 + n_target, color="white", linewidth=4)  
    else:
        x_end = (cluster_w + label_w + hm_w) / W
        for start, _, _ in _cluster_spans(clusters):
            if start > 1:
                y = 1 - (top + start * cell_h) / H
                fig.add_artist(plt.Line2D([0, x_end], [y, y], color="#404040", linewidth=1.2))
    ax.tick_params(axis="both", length=0)
    plt.setp(ax.get_xticklabels(), rotation=0)
    ax.set_xlabel("Degradation severity (θ)")
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    for i, tick in enumerate(ax.get_yticklabels()):
        if i in bold_rows:
            tick.set_fontweight("bold")
    ax.set_title(title or "Isolation check & performance per theta", fontsize=11)

    for cax in (cbar_perf, cbar_dq):
        cax.tick_params(labelsize=7)
        cax.yaxis.label.set_size(7)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--target", required=True, help="Target metric of the degradation")
    parser.add_argument("--title", default=None)
    parser.add_argument("--clusters", action="store_true", help="Add a METRIC cluster column in front")
    parser.add_argument("--final", action="store_true",
                        help="Paper-final labels: no (MetricLib)/(custom) tag, value ranges, no cluster title; "
                             "writes *_final.png")
    parser.add_argument("--performance-label", default="Test AUC")
    parser.add_argument("--normalize-theta", action="store_true",
                        help="Label the theta columns as theta / max(theta), i.e. 0..1 (display only)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Default: paper_heatmap.png (paper_heatmap_clusters.png with --clusters) next to results.json")
    args = parser.parse_args()
    name = "paper_heatmap_clusters" if args.clusters else "paper_heatmap"
    name += "_final.png" if args.final else ".png"
    out = args.out or args.results_json.parent / name
    plot_paper_heatmap(json.loads(args.results_json.read_text()), out, target_metric=args.target,
                       title=args.title, show_clusters=args.clusters, final=args.final,
                       performance_label=args.performance_label, normalize_theta=args.normalize_theta)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
