"""Loading PTB-XL data: 500Hz signals (wfdb format), multi-label, full metadata tables, 10 folds.
"""

from __future__ import annotations
import ast
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class PTBXLSplit:
    signals: np.ndarray    # (N, 1000, 12) float64
    labels: np.ndarray     # (N, 5) float32, multi-hot over DIAGNOSTIC_SUPERCLASSES
    full_metadata: pd.DataFrame  
    patient_ids: np.ndarray 


def subset(split: PTBXLSplit, index) -> PTBXLSplit:
    index = np.asarray(index)
    if index.dtype == bool:
        index = np.flatnonzero(index)
    return PTBXLSplit(
        signals=split.signals[index], labels=split.labels[index].copy(),
        full_metadata=split.full_metadata.iloc[index].reset_index(drop=True),
        patient_ids=split.patient_ids[index],
    )


def fixed_size_split(split: PTBXLSplit, n: int, seed: int) -> tuple[PTBXLSplit, PTBXLSplit]:
    """We choose random training set of size n. Rest is pool for replacement"""
    total = len(split.labels)
    if n > total:
        raise ValueError(f"Error: We requested {n} records, but the split only has {total}.")
    perm = np.random.default_rng(seed).permutation(total)
    return subset(split, np.sort(perm[:n])), subset(split, np.sort(perm[n:]))

DIAGNOSTIC_SUPERCLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]

SEX_CODES = {"male": 0.0, "female": 1.0}

def _aggregate_diagnostic_superclass(scp_codes_str: str, diag_agg_df: pd.DataFrame) -> list[str]:
    try:
        codes = ast.literal_eval(scp_codes_str)
    except (ValueError, SyntaxError):
        return []
    classes = set()
    for key in codes.keys():
        if key in diag_agg_df.index:
            c = diag_agg_df.loc[key].diagnostic_class
            if isinstance(c, str) and c == c: 
                classes.add(c)
    return sorted(classes)


def _load_or_build_signals_500hz(data_dir: Path, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Load chached signals from folder or build cache."""
    cache_path = data_dir / "raw500_cache.npz"
    if cache_path.exists():
        print(f"Loading cached 500Hz signals from {cache_path} ...")
        cached = np.load(cache_path)
        return cached["signals"], cached["valid_mask"]

    print(f"Building 500Hz signal cache via wfdb ({len(df)} records) ...")
    import wfdb
    signals_list = []
    valid_mask = np.zeros(len(df), dtype=bool)
    n_missing = 0
    for i, rel_path in enumerate(df["filename_hr"]):
        try:
            record = wfdb.rdsamp(str(data_dir / rel_path))
            signals_list.append(record[0].astype(np.float32))
            valid_mask[i] = True
        except FileNotFoundError:
            n_missing += 1
        if (i + 1) % 2000 == 0:
            print(f"  processed {i + 1}/{len(df)} ({n_missing} missing so far)", flush=True)

    signals = np.stack(signals_list, axis=0)
    print(f"Done: {len(signals_list)} loaded, {n_missing} missing/skipped.")

    np.savez(cache_path, signals=signals, valid_mask=valid_mask)
    print(f"Cached to {cache_path}")
    return signals, valid_mask


def load_ptbxl(data_dir: Path, test_folds=(10,)):
    df = pd.read_csv(data_dir / "ptbxl_database.csv")
    signals, valid_mask = _load_or_build_signals_500hz(data_dir, df)
    df = df[valid_mask].reset_index(drop=True)  # keep df aligned to only the rows we actually have signals for
    assert len(df) == len(signals), (
        f"Alignment check failed: df has {len(df)} rows after filtering but signals "
        f"has {len(signals)}."
    )

    agg_df = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diag_agg_df = agg_df[agg_df.diagnostic == 1.0]
    label_lists = df["scp_codes"].apply(lambda s: _aggregate_diagnostic_superclass(s, diag_agg_df))

    from sklearn.preprocessing import MultiLabelBinarizer
    mlb = MultiLabelBinarizer(classes=DIAGNOSTIC_SUPERCLASSES)
    labels = mlb.fit_transform(label_lists).astype(np.float32)  # (n, 5)

    # we keep only samples with at least one diagnostic superclass label
    has_label = labels.sum(axis=1) > 0
    df = df[has_label].reset_index(drop=True)
    signals = signals[has_label]
    labels = labels[has_label]

    exclude_cols = {"filename_lr", "filename_hr"}
    full_metadata = df[[c for c in df.columns if c not in exclude_cols]].copy()

    patient_ids = df["patient_id"].to_numpy()

    is_test = df["strat_fold"].isin(test_folds).to_numpy()
    is_train = ~is_test

    train = PTBXLSplit(
        signals=signals[is_train],
        labels=labels[is_train],
        full_metadata=full_metadata[is_train].reset_index(drop=True),
        patient_ids=patient_ids[is_train],
    )
    test = PTBXLSplit(
        signals=signals[is_test],
        labels=labels[is_test],
        full_metadata=full_metadata[is_test].reset_index(drop=True),
        patient_ids=patient_ids[is_test],
    )
    return train, test
