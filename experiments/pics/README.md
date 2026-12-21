# PICS benchmark

Use the [benchmark installation](../../docs/REPRODUCIBILITY.md) and [TabPFNv3 cache](../../docs/pics/README.md). Run from the source root. The CPU check uses Iris, one iteration and a 10% budget.

```bash
uv run --no-project --python .venv/bin/python python experiments/pics/run.py --preset iris
uv run --no-project --python .venv/bin/python python experiments/pics/report.py artifacts/experiments/pics_iris/data/*
```

Expect 120 training rows, 30 held-out rows and 12 prototypes. The report compares PICS and the full training context on the same split. Pass a single campaign directory if multiple runs exist.

## Main construction protocol

```bash
uv run --no-project --python .venv/bin/python python experiments/pics/run.py --preset paper
uv run --no-project --python .venv/bin/python python experiments/pics/report.py artifacts/experiments/pics/data/*
```

The [paper preset](configs/paper.yaml) reads the [38-task manifest](../../config/tabarena_v0.1_classification_tasks.txt). It needs OpenML access and an appropriate GPU. Use a compute allocation on a cluster. This is the serial reference runner. Scheduled production uses the site's dedicated campaign launcher.

| Setting | Value |
| --- | --- |
| Official repeat, fold, sample and seed | 0, 0, 0, 0 |
| Number of prototypes | max(number of classes, ceil(outer training rows × percentage / 100)) |
| Percentages | 1, 2, 4, 8 |
| Teacher | Five stratified OOF folds, eight estimators, preprocessing fitted without the query fold |
| Search | Two estimators, balanced initialization, full training pool, KL plus 0.1 balanced cross-entropy |
| SFLSDE | Population 20, 150 generations, legacy random initialization |
| Evaluation | Eight estimators, held-out rows, 4096 prediction batch size |

Inspect `campaign.json`, `invocation.json`, `summary.json`, `teacher_results.csv`, `search_results.csv` and `evaluation_results.csv` in the hashed output directory. Contexts and split-specific probabilities live under `runs/`. The report requires one full control and every budget per completed run and rejects incomplete or duplicate pairs. It reports mean AUC across runs. Recovery, five-seed Random comparisons, cross-model transfer and timing are separate analyses.

Presets are fixed. To vary a setting, use `--config` with a separate YAML and a new output directory. Use `--help` for the underlying CLI. Preserve the original invocation and environment when resuming.

## Additional construction backends

Install the transfer extra alongside the benchmark environment. Inspect the corresponding CLI before setting task IDs and a fresh output directory.

```bash
uv run --no-project --python .venv/bin/python python -m tfm_cc.supervised_context_selection.experiments.exp10_tabdpt_fivefold --help
uv run --no-project --python .venv/bin/python python -m tfm_cc.supervised_context_selection.experiments.exp10_tabiclv2_fivefold --help
```

The final paper uses eight teacher, two search and eight evaluation estimators for all three backbones. The earlier TabDPT construction default uses one ensemble member, so specify `--teacher-n-ensembles 8 --search-n-ensembles 2 --evaluation-n-ensembles 8` for the final protocol. TabICL requires a local checkpoint and its SHA-256. These workflows require separate model access and validation.
