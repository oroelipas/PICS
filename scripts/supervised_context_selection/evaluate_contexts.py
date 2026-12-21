"""Evaluate saved contexts using their fitted feature representation and named targets."""
import argparse
import json
from pathlib import Path
import numpy as np

from tfm_cc.context_compression.evaluation import evaluate_contexts, load_context
from tfm_cc.context_compression.models import make_evaluator, EvaluationTarget
from tfm_cc.supervised_context_selection.campaign import environment_manifest, file_sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", nargs="+", required=True)
    parser.add_argument("--splits", required=True, help="Raw NPZ X_test/y_test; source preprocessing is replayed without fitting")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    sources = [load_context(path) for path in args.contexts]
    with np.load(args.splits, allow_pickle=False) as data:
        X, y = data["X_test"], data["y_test"]
    targets = {name: EvaluationTarget(**target, evaluator_factory=make_evaluator) for name, target in config["targets"].items()}
    evaluate_contexts(sources, targets, X_test=X, y_test=y, output=args.output, provenance=dict(
        config=config, splits_sha256=file_sha256(args.splits), environment=environment_manifest()))


if __name__ == "__main__":
    main()
