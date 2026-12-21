#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
out=${OUT_DIR:-artifacts/paper}
mkdir -p "$out/figures" "$out/tables"
cp figures/PICS_figure_1.pdf "$out/figures/"

plot() {
    local version=$1 script=$2 filename=$3
    uv run --no-project --python 3.14 --with "matplotlib==$version" --with numpy==2.5.5 \
        python "paper/$script.py" --output "$out/figures/$filename"
}

plot 3.10.9 main_recovery main_auc_recovery.pdf
plot 3.10.9 by_size auc_by_dataset_instances.pdf
plot 3.11.2 failure_recovery failure_auc_recovery_panels.pdf
plot 3.11.2 vram tabpfnv3_full_vs_pics_1pct_vram.pdf
uv run --no-project --python 3.12 --with numpy==2.4.3 --with scipy==1.17.1 \
    python paper/tables.py --output "$out/tables"
