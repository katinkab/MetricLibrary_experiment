from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

NATURAL_RANGES = {
    "MetadataCompleteness": (0.0, 1.0),
    "MetadataCompleteness_full": (0.0, 1.0),
    "SignalCompleteness": (0.0, 1.0),
    "CompletenessMeasurements": (0.0, 1.0),
    "PatientLevelCompletenessAge": (0.0, 1.0),
    "ImagePixelCompleteness": (0.0, 1.0),
    "LabelAgreement": (0.0, 1.0),
    "Duplicates": (0.0, 1.0),
    "CurrencyHeinrich": (0.0, 1.0),
    "MultiClassGeneralizedImbalanceRatio": (0.0, 1.0),
    "MultiLabelGeneralizedImbalanceRatio": (0.0, 1.0),
    "PearsonCorrelation": (-1.0, 1.0),
    "PCC_age": (0.0, 1.0),
    "PCC_sex": (0.0, 1.0),
    "PCC_device": (0.0, 1.0),
    "ImageEntropy": (0.0, 8.0),
    "SNR": (0.0, 1.0),
}

SNR_AS_NOISE_FRACTION = {"SNR"}

MINMAX = "minmax"


def format_value(v: float) -> str:
    if not np.isfinite(v):
        return "inf" if v > 0 else ("-inf" if v < 0 else "n/a")
    if float(v).is_integer() and abs(v) < 1e7:
        return f"{int(v)}"
    if abs(v) >= 1000:
        return f"{v:.0f}"
    return f"{v:.4g}"


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _mean_std(values: list):
    first = values[0]
    if isinstance(first, dict):
        pairs = {k: _mean_std([v[k] for v in values if isinstance(v, dict) and k in v]) for k in first}
        return {k: m for k, (m, _) in pairs.items()}, {k: s for k, (_, s) in pairs.items()}
    if isinstance(first, bool):
        return all(values), all(values)
    if _is_number(first) and all(_is_number(v) for v in values):
        v = np.asarray(values, dtype=float)
        if np.all(v == v[0]):  # also covers +-inf (SNR without noise), where np.std would be nan
            return first, 0.0
        return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    if isinstance(first, (list, tuple)) and all(isinstance(v, (list, tuple)) and len(v) == len(first) for v in values):
        pairs = [_mean_std([v[i] for v in values]) for i in range(len(first))]
        return [m for m, _ in pairs], [s for _, s in pairs]
    return first, None


def aggregate_over_seeds(results: list[dict]) -> tuple[list[dict], list[dict] | None]:
    by_theta: dict[float, list[dict]] = {}
    for r in results:
        by_theta.setdefault(r["theta"], []).append(r)
    if all(len(rows) == 1 for rows in by_theta.values()):
        return results, None
    means, stds = [], []
    for theta, rows in by_theta.items():
        mean, std = _mean_std(rows)
        mean.update(theta=theta, n_seeds=len(rows))
        std.update(theta=theta)
        mean.pop("seed", None)  # averaged seed ids mean nothing
        means.append(mean)
        stds.append(std)
    return means, stds


def format_std(s: float) -> str:
    return f"±{s:.2g}" if np.isfinite(s) else "±n/a"


def _is_number_or_list(v) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)

COMPONENT_NAMES = {"StdDev": ("std", "mean")}


def expand_components(name: str, values: list) -> dict[str, list[float]]:
    if not any(isinstance(v, (list, tuple)) for v in values):
        return {name: [float(v) for v in values]}
    width = max(len(v) for v in values if isinstance(v, (list, tuple)))
    names = next((n for prefix, n in COMPONENT_NAMES.items() if name.startswith(prefix) and len(n) == width),
                 tuple(range(width)))
    return {f"{name}[{names[i]}]": [float(v[i]) if isinstance(v, (list, tuple)) and i < len(v) else np.nan
                                    for v in values] for i in range(width)}


def _natural_range(name: str, entries: list[dict]) -> tuple[float, float] | None:
    if name.startswith("HillNumbers"):
        n_types = [e.get("threshold") for e in entries]
        if all(isinstance(n, (int, float)) and n > 1 for n in n_types):
            return 1.0, float(max(n_types))
        return None
    return NATURAL_RANGES.get(name)


def collect_rows(results: list[dict]) -> tuple[dict[str, tuple[list[float], tuple | None, str]], list[str]]:
    rows, failed = {}, []
    for group, tag in (("metriclib_metrics", "MetricLib"), ("custom_metrics", "custom")):
        names = list(dict.fromkeys(n for r in results for n in r.get(group, {})))
        for name in names:
            entries = [r.get(group, {}).get(name) for r in results]
            ok = all(e is not None and e.get("ok", True) and _is_number_or_list(e.get("value")) for e in entries)
            if not ok:
                failed.append(name)
                continue
            rng = _natural_range(name, entries)
            for sub, vals in expand_components(name, [e["value"] for e in entries]).items():
                rows[f"{sub} ({tag})"] = (vals, rng, name)
    return rows, failed


def change_from_clean(name: str, values, natural_range: tuple[float, float] | str | None) -> tuple[np.ndarray, bool, str]:
    v = np.asarray(values, dtype=float)
    flat = len({format_value(x) for x in v}) == 1
    if name in SNR_AS_NOISE_FRACTION:
        with np.errstate(over="ignore"):
            v = 1.0 / (1.0 + np.power(10.0, v / 10.0))
    if flat or not np.isfinite(v).all():
        return np.zeros(len(v)), flat, ""
    if natural_range == MINMAX:
        return np.abs(v - v[0]) / np.ptp(v), False, "[min-max]"
    if natural_range is not None:
        lo, hi = natural_range
        if lo - 1e-9 <= v.min() and v.max() <= hi + 1e-9 and hi > lo:
            return np.abs(v - v[0]) / (hi - lo), False, f"[{format_value(lo)}, {format_value(hi)}]"
    denom = abs(v[0]) if v[0] != 0 else np.abs(v).max()
    return np.clip(np.abs(v - v[0]) / denom, 0.0, 1.0), False, "[rel.]"


def plot_isolation_heatmap(results: list[dict], out_path: Path, target_metric: str | None = None,
                           performance_label: str = "Test performance",
                           auc_by_sex: bool = False, title: str | None = None,
                           auc_by_device: bool = False) -> None:
    results, stds = aggregate_over_seeds(results)
    thetas = [r["theta"] for r in results]
    metric_rows, failed = collect_rows(results)

    def performance_rows(rows: list[dict]) -> dict[str, list[float]]:
        perf = {performance_label: [float(r["test_accuracy"]) for r in rows]}
        for key, wanted in (("test_auc_by_sex", auc_by_sex), ("test_auc_by_device", auc_by_device)):
            if wanted and all(key in r for r in rows):
                for group in rows[0][key]:
                    perf[f"{performance_label} - {group}"] = [float(r[key][group]) for r in rows]
        return perf

    perf_rows = performance_rows(results)
    # std per row label, built with the same expansion as the means so labels line up
    std_rows = {} if stds is None else {**performance_rows(stds), **{k: v[0] for k, v in collect_rows(stds)[0].items()}}

    target_labels = [k for k, (_, _, base) in metric_rows.items() if base == target_metric]
    ordered = [(label, label, vals, MINMAX, "perf") for label, vals in perf_rows.items()]
    ordered += [(k, f"{k}  ◀ target", metric_rows[k][0], MINMAX, metric_rows[k][2]) for k in target_labels]
    ordered += [(k, k, vals, rng, base) for k, (vals, rng, base) in metric_rows.items() if k not in target_labels]

    labels, colors, annot = [], [], []
    for key, label, vals, rng, base in ordered:
        c, flat, scale = change_from_clean(base, vals, rng)
        labels.append(f"{label}  (constant)" if flat else f"{label}  {scale}")
        colors.append(c)
        if key in std_rows:
            annot.append([f"{format_value(x)}\n{format_std(s)}" for x, s in zip(vals, std_rows[key])])
        else:
            annot.append([format_value(x) for x in vals])
    colors, annot = np.array(colors), np.array(annot)
    n_perf = len(perf_rows)

    n_rows, n_cols = colors.shape
    row_height = 0.36 if stds is None else 0.5  # two text lines per cell with seeds
    fig, ax = plt.subplots(figsize=(2.2 + 1.15 * n_cols + 0.08 * max(map(len, labels)), 1.6 + row_height * n_rows))
    cbar_perf = fig.add_axes([0.0, 0.0, 0.01, 0.01])  # repositioned after layout
    cbar_dq = fig.add_axes([0.0, 0.0, 0.01, 0.01])
    perf_mask = np.zeros_like(colors, dtype=bool)
    perf_mask[n_perf:] = True
    common = dict(ax=ax, vmin=0.0, vmax=1.0, annot=annot, fmt="", linewidths=1.0, linecolor="white",
                  annot_kws={"fontsize": 8 if stds is None else 7}, xticklabels=[f"θ={t:g}" for t in thetas], yticklabels=labels)
    sns.heatmap(colors, mask=~perf_mask, cmap="Blues", cbar_ax=cbar_dq,
                cbar_kws={"label": "data-quality metric:\n|change from clean|\n(fraction of range)"}, **common)
    sns.heatmap(colors, mask=perf_mask, cmap="Reds", cbar_ax=cbar_perf,
                cbar_kws={"label": "performance:\n|change from clean|\n(fraction of range)"}, **common)
    ax.axhline(n_perf, color="white", linewidth=4)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("Degradation severity (theta)")
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    for tick in ax.get_yticklabels():
        if "◀ target" in tick.get_text():
            tick.set_fontweight("bold")
    ax.set_title(title or "Isolation check & performance per theta", fontsize=11)
    note = ["Colour = |value − clean (first θ) value| as a fraction of the metric's natural range [lo, hi]; "
            "unbounded metrics [rel.] use |change| / |clean value|, capped at 100%; "
            "performance and target rows [min-max] use their own observed min-max."]
    if stds is not None:
        n_seeds = sorted({r["n_seeds"] for r in results})
        note.append(f"Cells: mean ± sample standard deviation over {'/'.join(map(str, n_seeds))} seeds per θ; "
                    "colour from the mean.")
    if any(base in SNR_AS_NOISE_FRACTION for *_, base in ordered):
        note.append("SNR coloured via its noise share of total power, 1/(1+10^(dB/10)) in [0, 1]; text stays in dB.")
    if failed:
        note.append("Failed at ≥1 theta (not shown): " + ", ".join(failed))
    fig.text(0.01, 0.005, "\n".join(note), fontsize=7, color="dimgrey", va="bottom", wrap=True)

    with warnings.catch_warnings():  # the two manually placed colorbar axes aren't tight_layout-compatible
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(rect=(0, 0.02 + 0.02 * len(note), 0.86, 1))
    pos = ax.get_position()
    cbar_perf.set_position([0.88, pos.y1 - 0.22 * pos.height, 0.015, 0.22 * pos.height])
    cbar_dq.set_position([0.88, pos.y0, 0.015, 0.65 * pos.height])
    for cax in (cbar_perf, cbar_dq):
        cax.tick_params(labelsize=7)
        cax.yaxis.label.set_size(7)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_json", nargs="+", type=Path)
    parser.add_argument("--target", default=None, help="Target metric to highlight (e.g. ImagePixelCompleteness)")
    parser.add_argument("--performance-label", default="Test performance")
    args = parser.parse_args()
    for path in args.results_json:
        results = json.loads(path.read_text())
        out = path.parent / "isolation_heatmap.png"
        plot_isolation_heatmap(results, out, target_metric=args.target, performance_label=args.performance_label,
                               title=f"{path.parent.name}: isolation check & performance")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
