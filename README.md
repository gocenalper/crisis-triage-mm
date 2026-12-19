# YZM 5110 Project 2: post-earthquake social media triage on CrisisMMD

Fuses images (CLIP ViT-B/32) with multilingual tweet text. Tasks: informative, humanitarian, damage.
Experiments: E1 main comparison, E2 Shapley ablation, E3 missing/noisy modality, E4 Turkish translation, E5 training without earthquakes and testing on them.

## Folders
- `code/`: source code (`src/`, `tests/`, `scripts/`, `requirements.txt`)
- `logs/`: installation, download, test, translation and feature extraction logs
- `results/`: experiment results (`runs.jsonl` raw records, `tables.md` tables, `summary_stats.txt` summary)
- `report/`: report (`report.pdf`, source `report.tex`) and experiment log (`experiment_log.md`)

## Running
Run from `code/` with the dependencies in `requirements.txt` installed:

    bash scripts/download_data.sh
    python -m src.extract --root data/CrisisMMD_v2.0 --splits data/crisismmd_datasplit_all --out features
    mkdir -p results && scripts/run_all.sh results/run1
    python scripts/build_report_tables.py results/run1 ../report/tables

The dataset, the extracted features and the Turkish translations are not in this repository because they contain or derive from the original tweets. `src.extract` recreates the translations and features.
