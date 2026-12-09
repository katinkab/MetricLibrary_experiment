"""Wires MetricLib (Seyferth et al.). Adds costum data quality metrics, where no metric is available in the package.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from data_loader import DIAGNOSTIC_SUPERCLASSES, SEX_CODES, PTBXLSplit
from dqdi.dq.metriclib_adapter import score_all


# Costum metrics
def signal_pixel_completeness(split: PTBXLSplit) -> dict:
    signals = split.signals
    is_deleted = np.all(signals == 0, axis=-1)
    fraction_deleted = float(is_deleted.mean())
    return {
        "description": "Signal Completeness (custom, not MetricLib)",
        "value": 1.0 - fraction_deleted,
        "cluster": "Measurement Process",
        "threshold": 1.0,
        "source": "dqdi (custom)",
    }


def completeness_measurements(split: PTBXLSplit) -> dict:
    signals = split.signals
    has_nan = np.isnan(signals).any(axis=(1, 2))  
    complete_fraction = float((~has_nan).mean())
    return {
        "description": "Completeness (measurements) - custom, no MetricLib class exists for this",
        "value": complete_fraction,
        "cluster": "Measurement Process",
        "threshold": 1.0,
        "source": "dqdi (custom)",
    }


def patient_level_completeness(split: PTBXLSplit, column: str = "age") -> dict:
    df = split.full_metadata.copy()
    df["_patient_id"] = split.patient_ids
    has_value = df.groupby("_patient_id")[column].apply(lambda s: s.notna().any())
    fraction = float(has_value.mean())
    return {
        "description": f"Patient-level completeness ({column}) - custom, no MetricLib class exists for this",
        "value": fraction,
        "cluster": "Measurement Process",
        "threshold": 1.0,
        "source": "dqdi (custom)",
    }


def detail_of_data(split: PTBXLSplit) -> dict:
    n_cols = len(split.full_metadata.columns)
    return {
        "description": "Detail of data / granularity (metadata) - custom, no MetricLib class exists for this",
        "value": n_cols,
        "cluster": "Representativeness",
        "threshold": None,
        "source": "dqdi (custom)",
    }


def sampling_frequency_note() -> dict:
    return {
        "description": "Sampling frequency (measurements) - custom fact, not computed; 500Hz, matching Table 3",
        "value": 500,
        "cluster": "Representativeness",
        "threshold": None,
        "source": "dqdi (custom)",
    }


def label_agreement(split: PTBXLSplit, reference: PTBXLSplit) -> dict:
    return {
        "description": "Label agreement with clean reference - custom, no MetricLib class exists for this",
        "value": float((split.labels == reference.labels).mean()),
        "cluster": "Measurement Process",
        "threshold": 1.0,
        "source": "dqdi (custom)",
    }


#: metadata columns that get a PCC row
PCC_COLUMNS = ["age", "sex", "device"]


def feature_target_correlation(split: PTBXLSplit, column: str) -> dict:
    col = split.full_metadata[column]
    present = col.notna().to_numpy()
    labels = split.labels[present]
    if pd.api.types.is_numeric_dtype(col):
        features = {column: col[present].to_numpy(dtype=float)}
    else:
        dummies = pd.get_dummies(col[present])
        features = {f"{column}={v}": dummies[v].to_numpy(dtype=float) for v in dummies.columns}

    value, strongest = float("nan"), None
    for feature_name, x in features.items():
        for c, class_name in enumerate(DIAGNOSTIC_SUPERCLASSES):
            y = labels[:, c]
            if len(x) < 2 or x.std() == 0 or y.std() == 0:  # r undefined for a constant
                continue
            r = abs(float(np.corrcoef(x, y)[0, 1]))
            if strongest is None or r > value:
                value, strongest = r, f"{feature_name} ~ {class_name}"
    return {
        "description": f"|Pearson r| of {column} with its most correlated diagnostic superclass - custom",
        "value": value,
        "strongest": strongest,
        "cluster": "Informativeness",
        "threshold": None,
        "source": "dqdi (custom)",
    }


def custom_metrics(split: PTBXLSplit, reference: PTBXLSplit | None = None) -> dict:
    metrics = {
        "SignalCompleteness": signal_pixel_completeness(split),
        "CompletenessMeasurements": completeness_measurements(split),
        "PatientLevelCompletenessAge": patient_level_completeness(split, column="age"),
        "DetailOfData": detail_of_data(split),
        "SamplingFrequency": sampling_frequency_note(),
        **{f"PCC_{col}": feature_target_correlation(split, col) for col in PCC_COLUMNS},
    }
    if reference is not None:
        metrics["LabelAgreement"] = label_agreement(split, reference)
    return metrics


# MetricLib adapter
def build_ptbxl_metriclib_dataset(split: PTBXLSplit, name: str):
    from metriclib.data import Dataset as MetricLibDataset

    class PTBXLMetricLibDataset(MetricLibDataset):
        def __init__(self, split: PTBXLSplit, name: str | None = None):
            super().__init__(name=name)
            self.signals = split.signals
            self.labels = split.labels
            self.meta_df = split.full_metadata.reset_index(drop=True)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index: int):
            if index < 0 or index >= len(self):
                raise IndexError(index)
            signal = self.signals[index].T  # (1000, 12) -> (12, 1000) for MetricLib
            label = self.labels[index]  # multi-hot vector (5,) - not a scalar
            row = self.meta_df.iloc[index]
            metadata = {
                "age": float(row["age"]) if pd.notna(row["age"]) else float("nan"),
                "sex": float(row["sex"]) if pd.notna(row["sex"]) else float("nan"),
                "height": float(row["height"]) if pd.notna(row["height"]) else float("nan"),
                "weight": float(row["weight"]) if pd.notna(row["weight"]) else float("nan"),
                "device": str(row["device"]) if pd.notna(row["device"]) else None,
                "recording_date": str(row["recording_date"]) if pd.notna(row["recording_date"]) else None,
            }
            return signal, label, metadata

        def get_metadata(self):
            return super().get_metadata().copy()

        def view_X(self, x) -> bytes:
            import io
            buf = io.BytesIO()
            np.save(buf, x)
            return buf.getvalue()

    return PTBXLMetricLibDataset(split, name=name)


#metadata columns that get MMD_sex
MMD_SEX_COLUMNS = ["age", "height", "weight"]

#MMD_device
MMD_DEVICE_COLUMNS = ["age", "sex"]

MMD_DEVICE_PAIR = ("CS100    3", "AT-6 C 5.8")

#for range and std_dev
NUMERIC_SUMMARY_COLUMNS = ["age", "height", "weight"]


def build_metric_configs(metadata: pd.DataFrame) -> dict:
    device_types = sorted({v for v in metadata["device"] if pd.notna(v)}) + [None]
    sex_types = sorted({v for v in metadata["sex"] if pd.notna(v)}) + [None]
    return {
        **{f"Range_{col}": {"column": col} for col in NUMERIC_SUMMARY_COLUMNS},
        **{f"StdDev_{col}": {"column": col} for col in NUMERIC_SUMMARY_COLUMNS},
        "IQR_age": {"column": "age"},
        "WassersteinDistance1DTabular": {"column": "age"},
        "CurrencyHeinrich": {"created_at_field": "recording_date"},
        "SyntacticConsistency": {"column": "sex", "allowed_values": [0.0, 1.0]},
        "HillNumbers_device": {"column": "device", "types": device_types},
        "HillNumbers_sex": {"column": "sex", "types": sex_types},
        **{f"MMD_sex_{col}": {"groups": {"sex": list(SEX_CODES.values())}, "feature_cols": [col]}
           for col in MMD_SEX_COLUMNS},
    }


CURATED_REQUESTS = [(name, name) for name in [
    "MetadataCompleteness", "DatasetSize", "Resolution", "Duplicates",
    "MultiClassGeneralizedImbalanceRatio", "MultiLabelGeneralizedImbalanceRatio",
    "SampleEntropy", "WassersteinDistance1DTabular",
    "CurrencyHeinrich", "SyntacticConsistency",
]] + [(f"MMD_sex_{col}", "MMD") for col in MMD_SEX_COLUMNS] + [("HillNumbers_device", "HillNumbers"), ("HillNumbers_sex", "HillNumbers"), ("IQR_age", "IQR")] + [
    (f"{cls}_{col}", cls) for col in NUMERIC_SUMMARY_COLUMNS for cls in ("Range", "StdDev")
]


def score_ptbxl_split(split: PTBXLSplit, name: str, reference: PTBXLSplit | None = None,
                      exclude: tuple[str, ...] = ()) -> dict:
    ds = build_ptbxl_metriclib_dataset(split, name=name)

    dq = score_all(
        ds,
        custom_metrics_fn=lambda _d: custom_metrics(split, reference),
        dataset_name=name,
        metric_configs=build_metric_configs(split.full_metadata),
        metric_requests=[req for req in CURATED_REQUESTS if req[0] not in exclude],
    )

    dq_full = score_all(
        ds,
        dataset_name=f"{name}_fullmeta",
        metric_requests=[("MetadataCompleteness_full", "MetadataCompleteness")],
        base_metadata=split.full_metadata,
    )
    dq["metriclib_metrics"]["MetadataCompleteness_full"] = dq_full["metriclib_metrics"]["MetadataCompleteness_full"]

    device_meta = split.full_metadata[MMD_DEVICE_COLUMNS + ["device"]].reset_index(drop=True)
    device_codes = {name: code for code, name in enumerate(sorted(device_meta["device"].dropna().unique()))}
    device_meta["device"] = device_meta["device"].map(device_codes).astype(float)
    pair_codes = [device_codes.get(name, -1) for name in MMD_DEVICE_PAIR]  # -1: absent -> fails
    dq_device = score_all(
        ds,
        dataset_name=f"{name}_mmd_device",
        metric_configs={f"MMD_device_{col}": {"groups": {"device": pair_codes}, "feature_cols": [col]}
                        for col in MMD_DEVICE_COLUMNS},
        metric_requests=[(f"MMD_device_{col}", "MMD") for col in MMD_DEVICE_COLUMNS],
        base_metadata=device_meta,
    )
    dq["metriclib_metrics"].update(dq_device["metriclib_metrics"])

    if reference is not None:
        with np.errstate(divide="ignore"):  # zero noise power -> SNR=+inf, expected (see docstring)
            dq_snr = score_all(
                ds,
                dataset_name=f"{name}_snr",
                metric_requests=[("SNR", "SNR")],
                reference_ds=build_ptbxl_metriclib_dataset(reference, name=f"{name}_clean_reference"),
            )
        dq["metriclib_metrics"]["SNR"] = dq_snr["metriclib_metrics"]["SNR"]
    return dq
