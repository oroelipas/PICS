"""Analysis helpers for validated experiment-result comparisons."""

from tfm_cc.analysis.comparisons import (
    PairedMetricSummary,
    average_method_ranks,
    compare_result_spaces,
    fold_coverage,
    summarize_metric_by,
    summarize_paired_metric,
)

__all__ = [
    "PairedMetricSummary",
    "average_method_ranks",
    "compare_result_spaces",
    "fold_coverage",
    "summarize_metric_by",
    "summarize_paired_metric",
]
