"""Run a PICS preset or pass the original benchmark options through."""

import argparse
from pathlib import Path
import sys

from tfm_cc.benchmarks.pics.exp10_tabpfnv3_fivefold import main

HERE = Path(__file__).resolve().parent


def arguments(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--preset", choices=["iris", "paper"])
    options, remaining = parser.parse_known_args(argv)
    if not options.preset:
        return remaining
    if remaining:
        parser.error("Presets are fixed. Use --config directly for custom runs.")
    args = ["--config", str(HERE / "configs" / f"{options.preset}.yaml")]
    if options.preset == "paper":
        manifest = HERE.parents[1] / "config/tabarena_v0.1_classification_tasks.txt"
        tasks = [line.partition("#")[0].strip() for line in manifest.read_text().splitlines()]
        ids = [str(int(task)) for task in tasks if task]
        if len(ids) != 38 or len(set(ids)) != 38:
            raise ValueError("Expected 38 distinct TabArena classification tasks")
        args += ["--tasks", *ids]
    return args


if __name__ == "__main__":
    main(arguments(sys.argv[1:]))
