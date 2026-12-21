"""Single-target convenience report delegating to the common generation/evaluation."""
from pathlib import Path
import numpy as np
from .generation import create_contexts
from .evaluation import evaluate_contexts
from tfm_cc.supervised_context_selection.campaign import atomic_json


def run_comparison(request, methods, *, test_evaluator_factory, output=None, provenance=None):
    directory = Path(output) if output is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(directory / "protocol.json", provenance or {})
    sources = create_contexts(request, methods,
        output=directory / "contexts" if directory is not None else None, provenance=provenance)
    evaluations = evaluate_contexts(sources, {"evaluation": test_evaluator_factory})
    metrics = {row["source"]: row["test_metrics"] for row in evaluations}
    records = []
    for source in sources:
        result = source.context
        record = dict(method=result.method, requested_rows=result.requested_rows, actual_rows=len(result.y_context),
            compression_seconds=source.provenance["compression_seconds"], seed=request.seed,
            options=source.provenance["options"], metadata=result.metadata, test_metrics=metrics[source.name])
        records.append(record)
        if directory is not None:
            np.savez_compressed(directory / f"{source.name}.npz", X_context=result.X_context, y_context=result.y_context,
                source_indices=np.asarray([] if result.source_indices is None else result.source_indices, dtype=int))
            atomic_json(directory / f"{source.name}.search.json", {k: v for k, v in record.items() if k != "test_metrics"})
    if directory is not None:
        atomic_json(directory / "comparison.json", records)
    return records
