"""Validated warm starts from completed exp8 search artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tfm_cc.synthetic_context_generation import SFLSDE
from tfm_cc.supervised_context_selection.campaign import file_sha256


def _source_runs(source):
    root = Path(source).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Warm-start source directory does not exist: {root}")
    if (root / "manifest.json").is_file():
        return (root,)
    parent = root / "runs" if (root / "runs").is_dir() else root
    runs = tuple(sorted(
        path for path in parent.iterdir()
        if path.is_dir() and (path / "manifest.json").is_file()
    ))
    if not runs:
        raise ValueError(
            f"Warm-start source must be an exp8 run or campaign with runs: {root}"
        )
    return runs


def warm_start_fingerprint(source):
    """Digest all source search artifacts before assigning a target campaign ID."""
    digest = hashlib.sha256()
    for run in _source_runs(source):
        files = (
            [run / "manifest.json"]
            + sorted((run / "search").glob("*.json"))
            + sorted((run / "contexts").glob("*.npz"))
        )
        for path in files:
            digest.update(str(path.relative_to(run.parent)).encode())
            digest.update(file_sha256(path).encode())
    return digest.hexdigest()


def _same_json(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _matches_split(manifest, data):
    return (
        _same_json(manifest.get("dataset"), data.metadata)
        and manifest.get("train_indices") == data.train_indices.tolist()
        and manifest.get("validation_indices") == data.validation_indices.tolist()
        and manifest.get("test_indices") == data.test_indices.tolist()
    )


def load_warm_start(source, data, budgets, low, high, grid, seed=None):
    """Find one source run for this exact prepared split and validate each context."""
    matches = []
    for run in _source_runs(source):
        manifest = json.loads((run / "manifest.json").read_text())
        if _matches_split(manifest, data):
            matches.append((run, manifest))
    if len(matches) > 1 and seed is not None:
        same_seed = [
            item for item in matches
            if item[1].get("search_config", {}).get("seed") == seed
        ]
        if same_seed:
            matches = same_seed
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one warm-start run for this dataset/split in {source}; "
            f"found {len(matches)}. Check task, fold, seed, preprocessing, and source."
        )
    run, manifest = matches[0]
    expected_classes = np.unique(data.y[data.train_indices])
    contexts = {}
    hashes = {}
    for budget in budgets:
        unit_path = run / "search" / f"{budget.label}.json"
        context_path = run / "contexts" / f"{budget.label}.npz"
        if not unit_path.is_file() or not context_path.is_file():
            raise ValueError(f"Missing completed warm-start budget {budget.label} in {run}")
        unit = json.loads(unit_path.read_text())
        context_hash = file_sha256(context_path)
        if (
            unit.get("status") != "complete"
            or unit.get("budget") != budget.rows
            or unit.get("context_file") != f"contexts/{budget.label}.npz"
            or unit.get("context_sha256") != context_hash
        ):
            raise ValueError(f"Incomplete or corrupt warm-start budget {budget.label} in {run}")
        with np.load(context_path, allow_pickle=False) as arrays:
            X = np.array(arrays["X_context"], dtype=float, copy=True)
            y = np.array(arrays["y_context"], copy=True)
        if X.shape != (budget.rows, data.X.shape[1]) or y.shape != (budget.rows,):
            raise ValueError(f"Warm-start shape mismatch for {budget.label} in {run}")
        if not np.all(np.isfinite(X)) or not np.array_equal(
            np.unique(y), expected_classes
        ):
            raise ValueError(f"Invalid warm-start values or class labels for {budget.label}")
        formatted = SFLSDE._format(X, low, high, grid)
        if not np.allclose(X, formatted, rtol=0, atol=1e-12):
            raise ValueError(
                f"Warm-start context violates current feature bounds/grid for {budget.label}"
            )
        contexts[budget.label] = (X, y)
        hashes[budget.label] = {
            "context_sha256": context_hash,
            "search_unit_sha256": file_sha256(unit_path),
        }
    source_config = manifest.get("search_config", {})
    provenance = {
        "source_run": str(run),
        "source_run_id": run.name,
        "source_manifest_sha256": file_sha256(run / "manifest.json"),
        "source_search_backend": source_config.get("search_backend", "tabdpt"),
        "source_search_objective": source_config.get("search_objective", "labels"),
        "source_search_config": source_config,
        "source_tabdpt_checkpoint": manifest.get("tabdpt_checkpoint"),
        "source_teacher_checkpoint": manifest.get("teacher_checkpoint"),
        "budgets": hashes,
    }
    return provenance, contexts
