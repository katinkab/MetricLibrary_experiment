"""dqdi: Data-Quality Downstream Impact.

Demonstrates the value of the METRIC-framework (Schwabe et al., 2024) by degrading a
MedMNIST training set along each METRIC dimension, scoring it with MetricLib, and
measuring the resulting drop in downstream model performance.
"""

__version__ = "0.1.0"
