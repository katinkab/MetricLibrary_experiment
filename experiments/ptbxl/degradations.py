"""Degradation types for PTB-XL training set. Each takes (split, theta, seed) and returns a
new PTBXLSplit. Selectable with --degradation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import DIAGNOSTIC_SUPERCLASSES, SEX_CODES, PTBXLSplit, subset


#TARGET CLASS BALANCE
#number of superclasses undersampled in degradation step. Two rarest classes.
N_IMBALANCE_CLASSES = 2
#number of superclasses used to replace. Here the two major classes.
N_REPLACEMENT_CLASSES = 2
MIN_KEEP_FRACTION = 0.005

def degrade_target_class_balance(split: PTBXLSplit, theta: float, seed: int, reserve: PTBXLSplit) -> PTBXLSplit:
    rng = np.random.default_rng(seed)
    by_prevalence = np.argsort(split.labels.mean(axis=0), kind="stable")
    rare, large = by_prevalence[:N_IMBALANCE_CLASSES], by_prevalence[-N_REPLACEMENT_CLASSES:]

    candidates = rng.permutation(np.flatnonzero(split.labels[:, rare].any(axis=1)))
    replacements = rng.permutation(np.flatnonzero(
        reserve.labels[:, large].any(axis=1) & ~reserve.labels[:, rare].any(axis=1)))

    keep_fraction = MIN_KEEP_FRACTION ** theta
    n_swap = len(candidates) - round(len(candidates) * keep_fraction)
    if n_swap > len(replacements):
        raise ValueError(
            f"target_class_balance needs {n_swap} replacement records at theta={theta} but the reserve "
            f"only has {len(replacements)} eligible ones. Use a smaller --train-size."
        )
    out_idx, in_idx = candidates[:n_swap], replacements[:n_swap]

    print(f"  class_balance: rare={[DIAGNOSTIC_SUPERCLASSES[c] for c in rare]}, "
          f"replaced by={[DIAGNOSTIC_SUPERCLASSES[c] for c in large]}, keep_fraction={keep_fraction:.4f}, "
          f"swapped {n_swap}/{len(split.labels)} records")
    return _swap_in(split, reserve, out_idx, in_idx)


def _swap_in(split: PTBXLSplit, reserve: PTBXLSplit, out_idx, in_idx) -> PTBXLSplit:
    signals, labels, patient_ids = split.signals.copy(), split.labels.copy(), split.patient_ids.copy()
    signals[out_idx] = reserve.signals[in_idx]
    labels[out_idx] = reserve.labels[in_idx]
    patient_ids[out_idx] = reserve.patient_ids[in_idx]
    incoming = reserve.full_metadata.iloc[in_idx].set_axis(out_idx, axis=0)
    full_metadata = pd.concat([split.full_metadata.drop(index=out_idx), incoming]).sort_index()
    return PTBXLSplit(signals=signals, labels=labels, full_metadata=full_metadata, patient_ids=patient_ids)



#SIGNAL NOISE - MUSCLE ARTIFACTS
#: PTB-XL sampling rate
SAMPLING_RATE_HZ = 500
NOISE_CHUNK_SIZE = 1000

def _add_scaled_noise(split: PTBXLSplit, theta: float, seed: int, make_noise) -> PTBXLSplit:
    rng = np.random.default_rng(seed)
    signals = split.signals.copy()
    if theta > 0:
        for start in range(0, len(signals), NOISE_CHUNK_SIZE):
            chunk = signals[start:start + NOISE_CHUNK_SIZE]
            lead_std = chunk.std(axis=1, keepdims=True, dtype=np.float64)  # (n, 1, 12)
            noise = make_noise(rng, chunk.shape)
            chunk += (theta * lead_std * noise).astype(chunk.dtype) 
    return PTBXLSplit(
        signals=signals, labels=split.labels.copy(),
        full_metadata=split.full_metadata, patient_ids=split.patient_ids,
    )

def _unit_rms(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2, axis=1, keepdims=True))
    return x / np.maximum(rms, 1e-12)


#EMG band - surface EMG power sits mostly in 20-150Hz, overlapping the QRS spectrum
MA_BAND_HZ = (20.0, 150.0)

def _muscle_artifact_noise(rng, shape):
    """Gaussian white noise band-pass filtered to MA_BAND_HZ, drawn independently per record and lead."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, MA_BAND_HZ, btype="bandpass", fs=SAMPLING_RATE_HZ, output="sos")
    white = rng.standard_normal(shape)
    return _unit_rms(sosfiltfilt(sos, white, axis=1))

def degrade_muscle_artifact(split: PTBXLSplit, theta: float, seed: int) -> PTBXLSplit:
    return _add_scaled_noise(split, theta, seed, _muscle_artifact_noise)


#LABEL NOISE
def degrade_label_noise_symmetric(split: PTBXLSplit, theta: float, seed: int) -> PTBXLSplit:
    rng = np.random.default_rng(seed)
    flip = rng.random(split.labels.shape) < theta
    labels = np.where(flip, 1.0 - split.labels, split.labels).astype(split.labels.dtype)
    print(f"  label_noise: flipped {int(flip.sum())}/{flip.size} label bits, "
          f"{int((labels.sum(axis=1) == 0).sum())} records now have no positive class")
    return PTBXLSplit(
        signals=split.signals, labels=labels,
        full_metadata=split.full_metadata, patient_ids=split.patient_ids,
    )


DEGRADATIONS = {
    "target_class_balance": degrade_target_class_balance,
    "muscle_artifact": degrade_muscle_artifact,
    "label_noise_symmetric": degrade_label_noise_symmetric,
}

TARGET_METRICS = {
    "target_class_balance": "MultiClassGeneralizedImbalanceRatio",
    "muscle_artifact": "SNR",
    "label_noise_symmetric": "LabelAgreement",
}

PAIRED_WITH_CLEAN_REFERENCE = {"muscle_artifact", "label_noise_symmetric"}

USES_RESERVE = {"target_class_balance"}
