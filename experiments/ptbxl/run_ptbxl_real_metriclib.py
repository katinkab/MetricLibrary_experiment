"""Full pipeline: Load PTB-XL data and splits, degrade along chosen degradation, calculate metrics via MetricLib for each step,
train model and evaluate for each step. Generate figures: heatmap plot, isolation plot
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from data_loader import DIAGNOSTIC_SUPERCLASSES, SEX_CODES, fixed_size_split, load_ptbxl  
from degradations import (  
    DEGRADATIONS, DEPLETED_DEVICES, PAIRED_WITH_CLEAN_REFERENCE, TARGET_METRICS, USES_RESERVE,
)
from metriclib_wiring import score_ptbxl_split  
from training import train_and_eval  
from dqdi.plotting.isolation_heatmap import aggregate_over_seeds, expand_components, plot_isolation_heatmap  

RESULTS_ROOT = Path("results/paperresults/ptbxl")

def make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def metric_value(row: dict, name: str, default=np.nan):
    for group in ("metriclib_metrics", "custom_metrics"):
        m = row[group].get(name)
        if m is not None and m.get("ok", True):
            return m["value"]
    return default


def metric_source(row: dict, name: str) -> str:
    return "custom" if name in row["custom_metrics"] and name not in row["metriclib_metrics"] else "MetricLib"

UNCHANGED_PCT = 1.0
REL_CHANGE_FLOOR = 0.1

def pct_change_vs_clean(values) -> tuple[np.ndarray, int]:
    values = np.array(values, dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(values))
    if finite_idx.size == 0:
        return np.full_like(values, np.nan), 0
    ref_idx = int(finite_idx[0])
    denom = max(abs(values[ref_idx]), REL_CHANGE_FLOOR)
    pct = np.where(np.isfinite(values), 100.0 * (values - values[ref_idx]) / denom, np.nan)
    return pct, ref_idx

def plot_results(results: list[dict], out_dir: Path) -> None:
    """Plots built from the results.json rows"""
    all_rows = results 
    results, stds = aggregate_over_seeds(results)
    degradation = results[0]["degradation"]
    target_metric = TARGET_METRICS[degradation]
    target_label = f"{target_metric} ({metric_source(results[0], target_metric)})"
    target_name = target_metric
    degradation_title = f"PTB-XL ({degradation.replace('_', ' ')} degradation)"
    thetas = [r["theta"] for r in results]
    target_vals = np.array([metric_value(r, target_metric) for r in results], dtype=float)
    auc_vals = [r["test_accuracy"] for r in results]
    target_err = auc_err = None
    if stds is not None:
        target_err = np.where(np.isfinite(target_vals), [metric_value(s, target_metric) for s in stds], 0.0).astype(float)
        auc_err = [s["test_accuracy"] for s in stds]

    fig, ax = plt.subplots(figsize=(7, 4))
    handles = [ax.errorbar(thetas, target_vals, yerr=target_err, marker="o", capsize=3, color="tab:blue", label=target_name)]
    ax.set_xlabel("Degradation severity (θ)")
    ax.set_ylabel(target_name, color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(True, alpha=0.3)
    for theta, v in zip(thetas, target_vals):
        if np.isinf(v):  
            ax.annotate(f"{target_metric}={'+' if v > 0 else '-'}inf\n(clean)", xy=(theta, 0.0),
                        xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8, color="tab:blue")
    ax2 = ax.twinx()
    handles.append(ax2.errorbar(thetas, auc_vals, yerr=auc_err, marker="s", capsize=3, color="tab:orange", label="Test macro AUC"))
    if degradation in PLOT_AUC_BY_SEX and "test_auc_by_sex" in results[0]:
        for sex, style in (("male", "--"), ("female", ":")):
            handles += ax2.plot(thetas, [r["test_auc_by_sex"][sex] for r in results], marker="s", linestyle=style,
                                color="tab:orange", alpha=0.7, label=f"Test macro AUC - {sex} test records")
    ax2.set_ylabel("Test macro AUC (clean test set)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    # legend below the axes so it never covers a curve
    ax.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=len(handles), frameon=False, fontsize=9)
    ax.set_title(degradation_title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / f"performance_vs_{degradation}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    series = {}
    all_metric_names = list(results[0]["metriclib_metrics"].keys())
    ok_everywhere = [n for n in all_metric_names if all(r["metriclib_metrics"].get(n, {}).get("ok") for r in results)]
    for name in ok_everywhere:
        if name == target_metric:
            continue
        for sub, vals in expand_components(name, [r["metriclib_metrics"][name]["value"] for r in results]).items():
            series[f"{sub} (MetricLib)"] = vals
    for name in results[0]["custom_metrics"]:
        if name == target_metric:
            continue
        vals = [r["custom_metrics"].get(name, {}).get("value", np.nan) for r in results]
        if all(isinstance(v, (int, float)) for v in vals):
            series[f"{name} (custom)"] = vals

    def max_abs_pct(vals):
        pct = pct_change_vs_clean(vals)[0]
        return np.nanmax(np.abs(pct)) if np.isfinite(pct).any() else 0.0

    moving = sorted((k for k in series if max_abs_pct(series[k]) >= UNCHANGED_PCT),
                    key=lambda k: -max_abs_pct(series[k]))
    flat = [k for k in series if k not in moving]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.get_cmap("tab10").colors
    target_pct, target_ref = pct_change_vs_clean(target_vals)
    ref_note = "" if target_ref == 0 else f", vs. theta={thetas[target_ref]:g}"
    ax.plot(thetas, target_pct, marker="o", linewidth=2.8, color="black",
            label=f"{target_label} - targeted  (max {max_abs_pct(target_vals):.1f}%{ref_note})")
    for theta, v in zip(thetas, target_vals):
        if not np.isfinite(v):
            ax.plot(theta, 0, marker="o", markersize=7, markerfacecolor="white", markeredgecolor="black", zorder=5)
            ax.annotate(f"{target_metric}={v:+g}\n(clean)", xy=(theta, 0), xytext=(0, -10), va="top",
                        textcoords="offset points", ha="center", fontsize=7)
    pad = 0.05 * (max(thetas) - min(thetas) or 1.0)
    ax.set_xlim(min(thetas) - pad, max(thetas) + pad)
    for i, label in enumerate(moving):
        ax.plot(thetas, pct_change_vs_clean(series[label])[0], marker=".", alpha=0.8, color=colors[i % len(colors)],
                linestyle=["-", "--", ":"][i // len(colors) % 3], label=f"{label}  (max {max_abs_pct(series[label]):.1f}%)")
    if flat:
        ax.axhspan(-UNCHANGED_PCT, UNCHANGED_PCT, color="grey", alpha=0.15,
                   label=f"unchanged, <{UNCHANGED_PCT:g}% ({len(flat)}):\n" + "\n".join(flat))
    ax.axhline(0, color="grey", linewidth=0.8)
    failed = [n for n in all_metric_names if n not in ok_everywhere]
    if failed:
        ax.text(0.0, -0.18, "failed at >=1 theta (not plotted): " + ", ".join(failed),
                transform=ax.transAxes, fontsize=7, color="grey", va="top")

    ax.set_xlabel(f"Degradation severity (theta, {degradation})")
    ax.set_ylabel("% change vs. clean data (theta=0)")
    ax.set_title(f"PTB-XL isolation check: does only {target_metric} move?")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "isolation_check_all_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    plot_isolation_heatmap(all_rows, out_dir / "isolation_heatmap.png", target_metric=target_metric,
                           performance_label="Test macro AUC",
                           auc_by_sex=degradation in PLOT_AUC_BY_SEX,
                           auc_by_device=degradation in PLOT_AUC_BY_DEVICE,
                           title=f"PTB-XL ({degradation}): isolation check & macro AUC" + (
                               f"\ndevices removed from train: {', '.join(DEPLETED_DEVICES)}"
                               if degradation in PLOT_AUC_BY_DEVICE else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str)
    parser.add_argument("--replot", type=str, metavar="RESULTS_JSON",
                        help="Only regenerate the plots from an existing results.json (written next to it) - no loading/training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--thetas", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="One full run (degrade -> score -> train) per seed and theta. The seed drives the "
                             "degradation's random choices and the training (init, batch order, crops)")
    parser.add_argument("--train-size", type=int, default=10000,
                        help="Fixed number of train records, the same clean subset for every seed and theta "
                             "(0 = all train-fold records, leaving no reserve)")
    parser.add_argument("--subset-seed", type=int, default=0, help="Seed for drawing the fixed --train-size subset")
    parser.add_argument("--degradation", type=str, choices=list(DEGRADATIONS.keys()), default="metadata_completeness")
    parser.add_argument("--out-dir", type=str, default=None,
                        help=f"Default: {RESULTS_ROOT}/<degradation>")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip MetricLib scoring - training/convergence diagnostics only")
    parser.add_argument("--exclude-metrics", type=str, nargs="+", default=[], metavar="NAME",
                        help="MetricLib metrics (output keys) to leave out, e.g. SampleEntropy for a quick local run")
    args = parser.parse_args()

    if args.replot:
        results_path = Path(args.replot)
        plot_results(json.loads(results_path.read_text()), results_path.parent)
        print(f"Saved plots to {results_path.parent}/")
        return
    if not args.data_dir:
        parser.error("--data-dir is required unless --replot is given")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_ROOT / args.degradation
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PTB-XL ...")
    train_split, test_split = load_ptbxl(data_dir)
    n_train = args.train_size or len(train_split.labels)
    train_split, reserve_split = fixed_size_split(train_split, n_train, seed=args.subset_seed)
    print(f"Train: {len(train_split.labels)} samples (reserve: {len(reserve_split.labels)}), Test: {len(test_split.labels)} samples")
    print(f"Train label balance (per-class positive rate): " + ", ".join(f"{n}={train_split.labels[:, i].mean():.3f}" for i, n in enumerate(DIAGNOSTIC_SUPERCLASSES)))

    test_sex = test_split.full_metadata["sex"].to_numpy(dtype=float)
    sex_subgroups = {name: test_sex == code for name, code in SEX_CODES.items()}
    print("Test records by sex: " + ", ".join(f"{k}={int(m.sum())}" for k, m in sex_subgroups.items()))
    test_device = test_split.full_metadata["device"]
    device_subgroups = {}
    for name, n in test_device.value_counts().items():
        if n >= MIN_TEST_RECORDS_PER_DEVICE:
            device_subgroups[f"{' '.join(name.split())} (n={n})"] = (test_device == name).to_numpy()
    print("Test devices scored separately: " + ", ".join(device_subgroups))

    degrade_fn = DEGRADATIONS[args.degradation]
    target_metric = TARGET_METRICS[args.degradation]

    results_path = out_dir / "results.json"
    degrade_kwargs = {"reserve": reserve_split} if args.degradation in USES_RESERVE else {}
    results = []
    for seed in args.seeds:
        for theta in args.thetas:
            t0 = time.time()
            print(f"\n=== seed={seed} theta={theta:.2f} (degradation={args.degradation}) ===")

            degraded_train = degrade_fn(train_split, theta, seed=seed, **degrade_kwargs)

            if args.skip_metrics:
                print("Skipping MetricLib scoring (--skip-metrics set) - training/convergence diagnostics only.")
                dq = {"metriclib_metrics": {}, "metriclib_dimension_scores": {}, "custom_metrics": {}}
            else:
                print("Scoring with real MetricLib metrics ...")
                reference = train_split if args.degradation in PAIRED_WITH_CLEAN_REFERENCE else None
                dq = score_ptbxl_split(degraded_train, name=f"train_seed{seed}_theta{theta:.2f}", reference=reference,
                                        exclude=tuple(args.exclude_metrics))

                n_ok = sum(1 for m in dq["metriclib_metrics"].values() if m.get("ok"))
                n_total = len(dq["metriclib_metrics"])
                print(f"MetricLib metrics: {n_ok}/{n_total} succeeded")
                for name, m in dq["metriclib_metrics"].items():
                    if m.get("ok"):
                        print(f"  OK   {name}: {m['value']}")
                    else:
                        print(f"  FAIL {name}: {m['error']}")
                print("Custom metrics:")
                for name, m in dq["custom_metrics"].items():
                    print(f"  {name}: {m['value']}")

            print("Training ...")
            eval_result = train_and_eval(degraded_train, test_split, args.epochs, device, seed,
                                         subgroups={**sex_subgroups, **device_subgroups})
            by_group = eval_result["subgroups"]
            acc = eval_result["macro_auc"]

            elapsed = time.time() - t0
            row = {
                "theta": theta,
                "seed": seed,
                "degradation": args.degradation,
                "n_train_samples": len(degraded_train.labels),
                "train_class_prevalence": {
                    n: float(degraded_train.labels[:, i].mean()) for i, n in enumerate(DIAGNOSTIC_SUPERCLASSES)
                },
                "test_accuracy": acc,
                "test_per_class_auc": eval_result["per_class_auc"],
                "test_exact_match_accuracy": eval_result["exact_match_accuracy"],
                "test_auc_by_sex": {k: by_group[k]["macro_auc"] for k in sex_subgroups},
                "test_per_class_auc_by_sex": {k: by_group[k]["per_class_auc"] for k in sex_subgroups},
                "test_auc_by_device": {k: by_group[k]["macro_auc"] for k in device_subgroups},
                "test_per_class_auc_by_device": {k: by_group[k]["per_class_auc"] for k in device_subgroups},
                "train_device_counts": {
                    " ".join(k.split()): int(v) for k, v in degraded_train.full_metadata["device"].value_counts().items()
                },
                "train_sex_counts": {
                    k: int((degraded_train.full_metadata["sex"] == code).sum()) for k, code in SEX_CODES.items()
                },
                "metriclib_metrics": dq["metriclib_metrics"],
                "metriclib_dimension_scores": dq["metriclib_dimension_scores"],
                "custom_metrics": dq["custom_metrics"],
                "runtime_sec": elapsed,
            }
            results.append(make_json_safe(row))
            results_path.write_text(json.dumps(results, indent=2))

            target_value = metric_value(dq, target_metric, default="N/A")
            signal_completeness = dq["custom_metrics"].get("SignalCompleteness", {}).get("value", float("nan"))
            print(
                f"seed={seed} theta={theta:.2f}  {target_metric}={target_value}  n_train={len(degraded_train.labels)}  "
                f"signal_completeness={signal_completeness:.3f}  test_macro_auc={acc:.4f}  "
                f"auc_by_sex={row['test_auc_by_sex']}  train_sex_counts={row['train_sex_counts']}  "
                f"per_class_auc={eval_result['per_class_auc']}  ({elapsed:.1f}s)"
            )

    print(f"\nSaved results to {results_path}")

    plot_results(results, out_dir)

    print(f"Saved plots to {out_dir}/")
    print(f"\n--- paste-friendly summary (mean ± std over {len(args.seeds)} seeds) ---")
    means, stds = aggregate_over_seeds(results)
    for k, r in enumerate(means):
        def pm(get):
            spread = "" if stds is None else f"±{get(stds[k]):.2g}"
            return f"{get(r):.4f}{spread}"
        target = pm(lambda row: metric_value(row, target_metric))
        by_sex = " ".join(f"auc_{sex}={pm(lambda row: row['test_auc_by_sex'][sex])}" for sex in r["test_auc_by_sex"])
        print(f"theta={r['theta']:.2f} {target_metric}={target} n_train={r['n_train_samples']} "
              f"accuracy={pm(lambda row: row['test_accuracy'])} {by_sex}")


if __name__ == "__main__":
    main()
