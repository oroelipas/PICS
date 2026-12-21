"""Prepare and evaluate a frozen source campaign on compatible target models."""

import argparse
import json
from pathlib import Path
import subprocess

from tfm_cc.data.artifacts import file_sha256
from tfm_cc.supervised_context_selection.experiments.evaluate_context_transfer import evaluate


ROOT = Path(__file__).resolve().parents[2]
TARGETS = ("tabpfn", "tabdpt", "tabicl", "tabfm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One completed PICS campaign data directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--index", type=int, help="Evaluate only one task index")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    tasks = {}
    for path in sorted(args.source.rglob("runs/*/result.json")):
        result = json.loads(path.read_text())
        if result.get("status") != "complete":
            continue
        task = int(result["dataset"]["task_id"])
        if task in tasks:
            raise ValueError(f"Multiple completed source runs for task {task}; select a single campaign")
        tasks[task] = dict(task_id=task, target=args.target, source_result=str(path.resolve()),
                           source_result_sha256=file_sha256(path),
                           source_manifest_sha256=file_sha256(path.parent / "manifest.json"))
    if len(tasks) != 38:
        raise ValueError(f"Expected the complete 38-task campaign, got {len(tasks)} tasks")
    model = dict(checkpoint_path=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint),
                 prediction_batch_size=4096)
    if args.target == "tabicl":
        model["checkpoint_version"] = "tabicl-classifier-v2-20260212.ckpt"
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(output_root=str(output), code_commit=commit,
                    tasks=[tasks[key] for key in sorted(tasks)], models={args.target: model})
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "transfer_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing manifest differs; use a new output directory")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.prepare_only:
        indices = range(len(tasks)) if args.index is None else [args.index]
        for index in indices:
            evaluate(manifest_path, index)


if __name__ == "__main__":
    main()
