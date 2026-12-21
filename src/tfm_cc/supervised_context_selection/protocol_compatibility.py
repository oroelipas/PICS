"""Prevent nominal percentage comparisons across incompatible budget protocols."""


def percentage_protocol(result):
    """Unknown historical fields stay unknown until source evidence annotates them."""
    config = result.get("config", {})
    rows = result.get("evaluation_rows", ()) or result.get("search_rows", ())
    denominator = result.get("budget_denominator", config.get("budget_denominator"))
    fits = {row.get("budget_denominator") for row in rows if row.get("budget_denominator")}
    if denominator:
        fits.add(denominator)
    if len(fits) > 1:
        raise ValueError("Result contains mixed percentage denominators.")
    denominator = next(iter(fits), "Not recorded")
    preprocessing = result.get("dataset", {}).get("preprocessing_fit", "Not recorded")
    is_outer_only = bool(rows) and all(
        row.get("method") == "random_balanced" or (row.get("method") == "taco"
        and row.get("context_source_pool") == "outer_train") for row in rows
    )
    # Outer-only random/TACO have no holdout: all training rows are legitimate fit
    # data. This is the explicit exception in the agreed training-only protocol.
    if preprocessing == "inner_train_only" or (
        is_outer_only and denominator == "outer_train" and preprocessing == "outer_train"
    ):
        preprocessing = "training_only"
    style = result.get("dataset", {}).get("preprocessing_mode", "Not recorded")
    return denominator, preprocessing, style


def require_compatible_percentage_protocols(results):
    protocols = {percentage_protocol(result) for result in results}
    if len(protocols) > 1:
        raise ValueError(f"Incompatible percentage/preprocessing protocols: {sorted(protocols)}. "
                         "Compare exact K under an explicitly documented design instead.")
    return next(iter(protocols), ("Not recorded", "Not recorded", "Not recorded"))
