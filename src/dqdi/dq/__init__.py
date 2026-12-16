# PathMNIST-only modules (image_metrics, metriclib_dataset) and the dqdi.data /
# dqdi.degrade packages were archived to archive/src/dqdi/ when PathMNIST was closed -
# this package now only exports the dataset-agnostic MetricLib adapter.
from .metriclib_adapter import ALL_KNOWN_METRICLIB_METRICS, CURATED_METRICS, DIMENSION_TO_METRICLIB_METRICS, score_all

__all__ = [
    "ALL_KNOWN_METRICLIB_METRICS",
    "CURATED_METRICS",
    "DIMENSION_TO_METRICLIB_METRICS",
    "score_all",
]
