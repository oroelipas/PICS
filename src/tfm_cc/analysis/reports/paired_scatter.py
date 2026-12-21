"""Shared paired method scatterplots for supervised and unsupervised reports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_cc.analysis.comparisons import compare_result_spaces


def draw_paired_scatter(ax, x, y, *, limits=None, alpha=.55,
                        x_color="#2457A6", y_color="#A34F91", size=45):
    """Draw real paired coordinates, an equal-scale dashed identity and no jitter.

    Above the diagonal means Y is larger. Colors encode that direction, not
    statistical significance. Returns artists for inspection by callers/tests.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Expected nonempty equally sized one-dimensional pairs")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Scatter pairs must be finite")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if limits is None:
        low, high = min(x.min(), y.min()), max(x.max(), y.max())
        margin = max(.01, (high - low) * .05)
        limits = (max(0., low - margin), min(1., high + margin))
    low, high = limits
    if not np.isfinite(limits).all() or low >= high:
        raise ValueError("Invalid axis limits")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    diagonal, = ax.plot([low, high], [low, high], "--", color="#555555",
                        linewidth=1.1, zorder=1)
    artists = []
    for mask, color in ((y > x, y_color), (y < x, x_color), (y == x, "#808080")):
        if mask.any():
            artists.append(ax.scatter(x[mask], y[mask], s=size, alpha=alpha,
                                      color=color, edgecolors="none", zorder=3))
    return diagonal, artists


def prepare_pairs(rows, x_series, y_series, budgets):
    """Pair saved observations by exact recorded split/seed before dataset means."""
    rows = pd.DataFrame(rows).copy()
    keys = ["dataset", "repeat", "fold", "sample", "seed", "axis_value"]
    required = set(keys + ["series", "auc", "source_file"])
    if not required <= set(rows):
        raise ValueError(f"Missing columns: {sorted(required - set(rows))}")
    if x_series == y_series:
        raise ValueError("Choose two different methods")
    rows["axis_value"] = pd.to_numeric(rows["axis_value"], errors="raise")
    budgets = sorted(set(map(float, budgets)))
    selected = rows[rows.series.isin([x_series, y_series]) & rows.axis_value.isin(budgets)]
    for name in (x_series, y_series):
        if not (selected.series == name).any():
            raise ValueError(f"No observations for {name}")
    for key in keys:
        if selected[key].isna().any() or selected[key].astype(str).isin(["", "Not recorded"]).any():
            raise ValueError(f"Unrecorded pairing key: {key}")
    # Existing common helper rejects duplicates rather than pairing rows by order.
    paired = compare_result_spaces(
        selected[selected.series == x_series], selected[selected.series == y_series],
        keys=keys, metrics=["auc"], primary_metric="auc", fallback_metric=None,
        tolerance=1e-12, require_complete=False)
    if paired.empty:
        raise ValueError("No shared split/seed observations")
    # Freeze one dataset cohort and the same paired identities at every budget.
    identity = ["dataset", "repeat", "fold", "sample", "seed"]
    coverage = [set(map(tuple, paired.loc[paired.axis_value == b, identity].to_numpy())) for b in budgets]
    common = set.intersection(*coverage)
    if not common:
        raise ValueError("No paired identities complete at every requested budget")
    paired = paired[[tuple(row) in common for row in paired[identity].to_numpy()]].copy()
    points = paired.groupby(["dataset", "axis_value"], as_index=False)[
        ["auc_reference", "auc_candidate"]].mean()
    points["delta_auc"] = points.auc_candidate - points.auc_reference
    return paired, points, selected


def verify_test_indices(selected, paired):
    """Verify exact held-out row order and task identity from sibling manifests."""
    keys = ["dataset", "repeat", "fold", "sample", "seed", "axis_value"]
    valid = set(map(tuple, paired[keys].to_numpy()))
    evidence = []
    for key, group in selected.groupby(keys, sort=True):
        if key not in valid:
            continue
        manifests = []
        for source in group.source_file:
            path = Path(source).parent / "manifest.json"
            data = json.loads(path.read_text())
            if not data.get("test_indices"):
                raise ValueError(f"No test indices in {path}")
            manifests.append((path, data))
        if len(manifests) != 2:
            raise ValueError("Expected exactly two source observations per pair")
        left, right = [entry[1] for entry in manifests]
        if left["test_indices"] != right["test_indices"]:
            raise ValueError(f"Held-out test row/order mismatch: {key}")
        for field in ("task_id", "dataset_id", "dataset_version", "classes"):
            if left["dataset"].get(field) != right["dataset"].get(field):
                raise ValueError(f"Dataset identity mismatch: {field}")
        for path, _ in manifests:
            evidence.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Normalized saved observation CSV")
    parser.add_argument("--x-series", required=True)
    parser.add_argument("--y-series", required=True)
    parser.add_argument("--x-label")
    parser.add_argument("--y-label")
    parser.add_argument("--budgets", nargs="+", type=float, required=True)
    parser.add_argument("--budget-unit", default="%")
    parser.add_argument("--alpha", type=float, default=.55)
    parser.add_argument("--verify-test-indices", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    paired, points, selected = prepare_pairs(pd.read_csv(args.input), args.x_series, args.y_series, args.budgets)
    evidence = verify_test_indices(selected, paired) if args.verify_test_indices else []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    args.output.mkdir(parents=True, exist_ok=True)
    x_label, y_label = args.x_label or args.x_series, args.y_label or args.y_series
    values = points[["auc_reference", "auc_candidate"]].to_numpy()
    padding = max(.01, (values.max() - values.min()) * .05)
    limits = (max(0., values.min() - padding), min(1., values.max() + padding))
    summaries = []
    fig, axes = plt.subplots(1, len(args.budgets), figsize=(6 * len(args.budgets), 6), squeeze=False)
    for ax, budget in zip(axes[0], args.budgets):
        subset = points[points.axis_value == budget]
        delta = subset.delta_auc
        summary = dict(budget=budget, n_datasets=len(subset),
                       y_wins=int((delta > 1e-12).sum()), ties=int((abs(delta) <= 1e-12).sum()),
                       x_wins=int((delta < -1e-12).sum()), mean_delta=float(delta.mean()),
                       median_delta=float(delta.median()))
        summaries.append(summary)
        def panel(target):
            draw_paired_scatter(target, subset.auc_reference, subset.auc_candidate,
                                limits=limits, alpha=args.alpha)
            target.set_xlabel(f"{x_label} — test AUC")
            target.set_ylabel(f"{y_label} — test AUC")
            target.set_title(f"{budget:g}{args.budget_unit} · {len(subset)} paired datasets\n"
                             f"Y wins / ties / X wins: {summary['y_wins']} / {summary['ties']} / {summary['x_wins']}")
            target.grid(color="#E5E7EB", alpha=.6)
            target.spines[["top", "right"]].set_visible(False)
        panel(ax)
        single, single_ax = plt.subplots(figsize=(6.6, 6.6), layout="constrained")
        panel(single_ax)
        for suffix in ("png", "pdf"):
            single.savefig(args.output / f"paired_scatter_{budget:g}.{suffix}", dpi=180)
        plt.close(single)
    fig.suptitle(f"{y_label} versus {x_label}", fontsize=14)
    fig.text(.5, .02, "One point per dataset; same cohort across budgets. Above dashed y=x: Y higher. No jitter.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .94))
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"paired_scatter.{suffix}", dpi=180)
    plt.close(fig)
    paired.to_csv(args.output / "paired_observations.csv", index=False)
    points.to_csv(args.output / "dataset_points.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output / "summary.csv", index=False)
    sources = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in sorted({Path(p) for p in selected.source_file})]
    metadata = dict(x_series=args.x_series, y_series=args.y_series, budgets=args.budgets,
                    input=str(args.input), input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    alpha=args.alpha, limits=list(limits), source_files=sources, test_index_evidence=evidence,
                    excluded_datasets=sorted(set(selected.dataset) - set(points.dataset)),
                    pairing="Exact recorded dataset/repeat/fold/sample/seed; complete same identities across budgets; then dataset means",
                    caveat="Paired observations do not establish equivalent training/selection/preprocessing protocols.")
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))
    return points


if __name__ == "__main__":
    main()
