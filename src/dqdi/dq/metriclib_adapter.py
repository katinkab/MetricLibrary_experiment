"""Adapter MetricLib metrics.
"""
from __future__ import annotations

CURATED_METRICS: list[str] = [
    "MetadataCompleteness",
    "DatasetSize",
    "Resolution",
    "Duplicates",
    "MultiClassGeneralizedImbalanceRatio",
    "MultiLabelGeneralizedImbalanceRatio",
    "SampleEntropy",
    "Range",
    "IQR",
    "StdDev",
    "WassersteinDistance1DTabular",
    "CurrencyHeinrich",
    "HillNumbers",
    "PearsonCorrelation",
    "SyntacticConsistency",
]

ALL_KNOWN_METRICLIB_METRICS: dict[str, list[str]] = {
    "measurement_process": ["LimitofQuantification", "SampleEntropy", "SNR", "MetadataCompleteness"],
    "timeliness": ["CurrencyHeinrich"],
    "representativeness": [
        "Range", "IQR", "StdDev", "HillNumbers",
        "WassersteinDistance1DTabular", "WassersteinDistance2DTabular",
        "MultiClassGeneralizedImbalanceRatio", "MultiLabelGeneralizedImbalanceRatio",
        "MultiClassDemographicParity", "MultiLabelDemographicParity",
        "Resolution", "DatasetSize",
    ],
    "informativeness": ["Duplicates", "PearsonCorrelation"],
    "consistency": ["SyntacticConsistency", "MMD"],
}
DIMENSION_TO_METRICLIB_METRICS = ALL_KNOWN_METRICLIB_METRICS


def _run_one_metric(ds, metric_class, base_metadata, cfg: dict | None, reference_ds=None):
    from metriclib.metric import StreamMetric, TabularMetric
    import metriclib.report  # noqa: F401 - side effect: registers all metric classes

    metric_instance = metric_class()
    if issubclass(metric_class, TabularMetric):
        data = base_metadata.copy()  # defensive copy - isolates this call completely
        return metric_instance.compute(data=data, reference=None, metric_config=cfg)
    elif issubclass(metric_class, StreamMetric):
        if reference_ds is None:
            for data_point in ds:
                metric_instance.aggregate(data_point, reference=None, metric_config=cfg)
        else:
            if len(reference_ds) != len(ds):
                raise ValueError(f"reference_ds has {len(reference_ds)} points but ds has {len(ds)} - not row-aligned")
            for data_point, reference_point in zip(ds, reference_ds):
                metric_instance.aggregate(data_point, reference=reference_point, metric_config=cfg)
        return metric_instance.compute(data=metric_instance.result, reference=None, metric_config=cfg)
    else:
        raise TypeError(f"{metric_class} is neither TabularMetric nor StreamMetric")


def score_all(ds, custom_metrics_fn=None, dataset_name: str = "train", metric_configs: dict | None = None,
              metric_names: list[str] | None = None, metric_requests: list[tuple[str, str]] | None = None,
              base_metadata=None, reference_ds=None) -> dict:
    from metriclib.metric import StreamMetric, TabularMetric
    import metriclib.report  # noqa: F401 - side effect: registers all metric classes

    if metric_requests is None:
        names = metric_names if metric_names is not None else CURATED_METRICS
        metric_requests = [(name, name) for name in names]

    configs = metric_configs or {}
    meta_df = base_metadata if base_metadata is not None else ds.get_metadata()

    metriclib_metrics = {}
    dimension_scores: dict[str, float] = {}
    for output_key, class_name in metric_requests:
        metric_class = TabularMetric.registry.get(class_name) or StreamMetric.registry.get(class_name)
        if metric_class is None:
            metriclib_metrics[output_key] = {"ok": False, "error": f"'{class_name}' not found in metriclib's registry.", "source": "metriclib"}
            continue
        try:
            result = _run_one_metric(ds, metric_class, meta_df, configs.get(output_key), reference_ds=reference_ds)
            metriclib_metrics[output_key] = {
                "ok": True,
                "description": result.description,
                "value": result.value,
                "cluster": result.cluster,
                "threshold": result.threshold,
                "source": "metriclib",
            }
            if result.cluster and result.threshold:
                try:
                    deviation = 1 + min(result.value - result.threshold, 0) / result.threshold
                    if dimension_scores.get(result.cluster, 0) < deviation:
                        dimension_scores[result.cluster] = deviation
                except TypeError:
                    pass  # value/threshold not directly comparable (e.g. a tuple value) - skip scoring
        except Exception as exc:  # noqa: BLE001
            metriclib_metrics[output_key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "source": "metriclib"}

    custom_metrics = custom_metrics_fn(ds) if custom_metrics_fn else {}

    return {
        "metriclib_metrics": metriclib_metrics,
        "metriclib_dimension_scores": dimension_scores,
        "custom_metrics": custom_metrics,
    }
