# PICS reproducibility

## Reproduce the paper from saved measurements

Run `bash reproduce.sh` from the root (Linux with Bash and uv). Output files are written under `artifacts/paper/`. Set `OUT_DIR` to change this location. This path requires CPU plotting dependencies only.

| Paper item | Inputs | Calculation |
|---|---|---|
| Table 1 | hyperparameters.csv | Fixed experimental configuration |
| Table 2 | transfer.csv | Same-backbone AUC, recovery and Random gain |
| Table 3 | classification.csv | Dataset-weighted mean AUC and recovery |
| Table 4 | classification.csv | Dataset-wise ranks, Friedman, paired Wilcoxon and Holm correction |
| Table 5 | transfer.csv | Twelve source/target pairs, with nine cross-model pairs in the transfer average |
| Table 6 | runtime.json | Measured runtime components and projected query workloads |
| Figure 1 | figures/PICS_figure_1.pdf | Original workflow artwork |
| Figure 2 | classification.csv | Mean AUC recovery |
| Figure 3 | classification.csv, training_size_groups.csv | Recovery by training size and context rows |
| Figure 4 | classification.csv, training_size_groups.csv | Recovery after excluding Diabetes130US and Amazon_employee_access |
| Figure 5 | paired_memory.csv | Resident GPU memory of full and 1% contexts |

### Results files

- `classification.csv`: 1,254 held-out observations. All 38 full-context records occur once at 100%; PICS, ICD and k-NN have 152 observations each across 1/2/4/8% budgets. Random has 760 observations (five draws per dataset and budget). A seed or split coordinate that was unavailable in the historical record is retained as recorded.
- `transfer.csv`: 1,824 paired dataset-budget-backbone-target measurements, including each target's full-context score and the exact-size five-draw Random mean. The TabDPT construction rows are from the audited 8/2/8 replacement campaign of November 24. This file contains Random means, not individual transfer-specific draws.
- `training_size_groups.csv`: the 38 official task IDs, names, outer training sizes and groups. Small < 2,000, medium 2,000–20,000, large > 20,000.
- `paired_memory.csv`: 38 paired resident GPU measurements at 1%. The historical contexts were generated with a holdout protocol; this comparison is restricted to their resident memory footprint.
- `runtime.json`: 38 measured search, teacher, final fit, first cache-building batch, warm-batch and query-specific retrieval timings. Projections are derived using batches up to 8,192; partial batches use linear interpolation and a first-batch cold-start premium.
- `hyperparameters.csv`: Table 1 configuration.
- `provenance.json`: original manuscript evidence file hashes and observation counts.

The classification table and figures first average the five Random AUCs per dataset, then weight each dataset equally. For a method and dataset, recovery is 100 × method AUC / full-context AUC for that same predictor and dataset. Mean recovery averages those ratios. Random gains are 100 × the difference in AUC from the matched Random mean. Rankings use exact AUC ties; Wilcoxon differences are rounded to 12 decimal places before the asymptotic signed-rank test. Post hoc comparisons are reported only after a significant budget-wise Friedman test, with Holm correction across the three baselines.

## Run the experiments

The complete cohort is given in `config/tabarena_v0.1_classification_tasks.txt` (TabArena v0.1 classification, OpenML suite 457). Use the official repeat/fold/sample 0/0/0 and training-only preprocessing. Access to model checkpoints and sufficient GPU memory are required for new experiments. The historical timing measurements used isolated V100 GPUs. Record hardware, package and checkpoint versions, invocation and split indices.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[pics,benchmarks,transfer,reports]'
source .venv/bin/activate
mapfile -t tasks < <(awk '!/^#/ && NF {print $1}' config/tabarena_v0.1_classification_tasks.txt)
```

### PICS construction

The [PICS experiment guide](../experiments/pics/README.md) documents the small Iris check and main paper preset.

```bash
python experiments/pics/run.py --preset paper
python experiments/pics/report.py artifacts/experiments/pics/data/*
```

The main preset uses five stratified OOF teacher folds with eight estimators, two student estimators during 150 generations of SFLSDE (population 20, balanced initialization, KL + 0.1 balanced cross-entropy), and eight final estimators. Budgets are 1/2/4/8% of the outer training rows, rounded up with a minimum of the number of classes. The test split is held out.

### Backbone comparison

For TabDPT specify the final 8/2/8 configuration explicitly. The previously used one-estimator construction is an earlier campaign.

```bash
python -m tfm_cc.supervised_context_selection.experiments.exp10_tabdpt_fivefold \
  --tasks "${tasks[@]}" --percentages 1 2 4 8 \
  --teacher-n-ensembles 8 --search-n-ensembles 2 --evaluation-n-ensembles 8 \
  --model-weight-path "$TABDPT_CHECKPOINT" \
  --preprocessing legacy --output artifacts/experiments/pics_tabdpt/data

# Supply the locally obtained TabICL checkpoint and its SHA-256.
python -m tfm_cc.supervised_context_selection.experiments.exp10_tabiclv2_fivefold \
  --tasks "${tasks[@]}" --percentages 1 2 4 8 \
  --teacher-tabicl-n-estimators 8 --search-tabicl-n-estimators 2 --tabicl-n-estimators 8 \
  --tabicl-checkpoint "$TABICL_CHECKPOINT" --tabicl-checkpoint-sha256 "$TABICL_SHA256" \
  --preprocessing legacy --output artifacts/experiments/pics_tabicl/data
```

### Full context and class-balanced Random controls

The independent full-context runner uses all outer-training rows. Run once per task and target. Random uses the exact budget, class-balanced sampling without replacement and five seeds; use the same target backend and eight estimators. For cross-model control, install and identify the correct target checkpoint.

```bash
for target in tabpfn tabdpt tabicl tabfm; do
  full_args=()
  random_args=()
  case "$target" in
    tabicl)
      full_args=(--checkpoint-path "$TABICL_CHECKPOINT")
      random_args=(--tabicl-checkpoint "$TABICL_CHECKPOINT" --tabicl-checkpoint-sha256 "$TABICL_SHA256")
      ;;
    tabdpt)
      full_args=(--checkpoint-path "$TABDPT_CHECKPOINT")
      random_args=(--model-weight-path "$TABDPT_CHECKPOINT")
      ;;
    tabfm)
      full_args=(--checkpoint-path "$TABFM_CHECKPOINT")
      random_args=(--tabfm-checkpoint "$TABFM_CHECKPOINT")
      ;;
  esac
  for task in "${tasks[@]}"; do
    python -m tfm_cc.supervised_context_selection.experiments.evaluate_full_context \
      "artifacts/full/$target" --task-id "$task" --model "$target" --n-estimators 8 "${full_args[@]}"
    for seed in 0 1 2 3 4; do
      python -m tfm_cc.supervised_context_selection.experiments.evaluate_random_balanced \
        "artifacts/random/$target" --task-id "$task" --evaluator "$target" --seed "$seed" \
        --validation-size 0 --preprocessing legacy --preprocessing-fit outer_train \
        --budget-denominator outer_train --percentages 1 2 4 8 \
        --tabpfn-n-estimators 8 --tabdpt-n-ensembles 8 --tabfm-n-estimators 8 "${random_args[@]}"
    done
  done
done
```

### Retrieval and ICD

```bash
for task in "${tasks[@]}"; do
  python -m tfm_cc.supervised_context_selection.experiments.evaluate_knn_retrieval \
    artifacts/knn --task-id "$task" --evaluator tabpfn --validation-size 0 \
    --budget-denominator outer_train --percentages 1 2 4 8 --tabpfn-n-estimators 8
done

python -m tfm_cc.supervised_context_selection.experiments.exp9_icd_context_optimization \
  --tasks "${tasks[@]}" --percentages 1 2 4 8 --gradient-backend tabpfn \
  --evaluators tabpfn --gradient-tabpfn-n-estimators 2 --tabpfn-exact-estimators \
  --tabpfn-n-estimators 8 --epochs 200 --patience 20 --batch-size 128 \
  --learning-rate 0.01 --validation-size 0.2 --budget-denominator outer_train \
  --output artifacts/icd --no-full-control
```

ICD uses Adam, training cross-entropy and best validation AUC, with a stratified inner validation split. All final predictions use the outer test split.

### Transfer

For every source (TabPFN, TabDPT, TabICL), evaluate each saved context on all four target models using eight estimators and identical test rows. The [transfer runner](../experiments/pics/transfer.py) builds a manifest from one complete source campaign, verifies all source result, manifest and saved context hashes, reloads the recorded split, and preserves the source artifact. Run from a clean Git clone and set the target checkpoint variables to the local model files. The TabPFN checkpoint must be the default v3 classifier file.

```bash
for source in pics pics_tabdpt pics_tabicl; do
  for target in tabpfn tabdpt tabicl tabfm; do
    case "$target" in
      tabpfn) checkpoint="$TABPFN_MODEL_CACHE_DIR/tabpfn-v3-classifier-v3_default.ckpt" ;;
      tabdpt) checkpoint="$TABDPT_CHECKPOINT" ;;
      tabicl) checkpoint="$TABICL_CHECKPOINT" ;;
      tabfm) checkpoint="$TABFM_CHECKPOINT" ;;
    esac
    python experiments/pics/transfer.py --source "artifacts/experiments/$source/data" \
      --target "$target" --checkpoint "$checkpoint" --output "artifacts/transfer/$source/$target"
  done
done
```

Use `--prepare-only` to build the manifest without predictions or `--index` to schedule one task at a time. The resulting per-task JSON files record each test score and matched context hash.

### Runtime and resident memory

Table 6 and Figure 5 can be reproduced exactly from the included measurements. A fresh runtime measurement requires the PICS teacher and optimizer durations, a final fit and fused first prediction/cache construction, warm prediction measurements at the batch sizes listed in `runtime.json`, and sequential model-evaluated k-NN queries. Use one isolated V100, four CPU threads, CUDA synchronization at timing boundaries and a warmed model. Keep test queries in their original split; seed-zero shuffle and cyclic replay provide the projected larger workloads. Exclude constant-feature and single-class shortcuts from the k-NN model-query rate. See `paper/tables.py` for the precise projection and break-even calculation.

The [portable efficiency runner](../experiments/pics/measure_efficiency.py) repeats these measurements for a completed run. On an isolated GPU allocation, supply the directory's `result.json` (which must contain the 1% context):

```bash
python experiments/pics/measure_efficiency.py "$RUN_RESULT" --kind runtime --output artifacts/timing/task.json
python experiments/pics/measure_efficiency.py "$RUN_RESULT" --kind memory --output artifacts/memory/task.json
```

Run each measurement independently for every dataset, using fresh output paths. The runtime command records raw warm-cache and retrieval timings and the modeled batch costs. Use the same search settings, including a search batch size of 8192 for multi-batch timing runs, and retain the original measured teacher and search durations. For full-context GPU memory, the runner reuses the [resident-memory measurement functions](../scripts/supervised_context_selection/analysis/measure_full_train_vram.py) to retain all eight estimator KV caches on CUDA and count unique weight and cache tensor storages in decimal GB. Temporary allocations and allocator overhead are excluded from the plotted resident weights-plus-cache measure.

The original paper's runtime search campaigns used 18 single-batch datasets at 4096 and 20 multi-batch datasets at 8192. Its VRAM comparison used the matched historical holdout PICS contexts. These original context artifacts and Slurm logs are outside the compact archive; the released measurements permit exact Table 6 and Figure 5 calculation. Fresh runs use the supplied contexts and may produce different timings and memory footprints.
