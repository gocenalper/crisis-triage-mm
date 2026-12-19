#!/usr/bin/env bash
# Full experiment matrix: one process per task, 5 seeds each. Usage: scripts/run_all.sh <new output dir>
set -euo pipefail
OUT=$1; PY=${PY:-python}
mkdir "$OUT"   # fails if it exists: run_experiments.py appends, so never mix two runs
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
$PY scripts/make_clean_damage.py features features_clean
pids=()
for t in informative humanitarian damage; do
  $PY -m src.run_experiments --tasks $t --seeds 5 --out "$OUT/$t.jsonl" > "$OUT/$t.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cat "$OUT"/{informative,humanitarian,damage}.jsonl > "$OUT/runs.jsonl"
$PY -m src.run_experiments --features features_clean --tasks damage --only E1 --seeds 5 \
  --out "$OUT/damage_clean.jsonl" > "$OUT/damage_clean.log" 2>&1
for t in informative humanitarian; do $PY scripts/agreed_labels.py $t "$OUT/agreed_$t.csv"; done
$PY -m src.analyze --runs "$OUT/runs.jsonl" --out "$OUT"
$PY scripts/summary_stats.py "$OUT" > "$OUT/summary_stats.txt"
