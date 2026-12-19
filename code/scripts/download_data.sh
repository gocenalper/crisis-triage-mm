#!/usr/bin/env bash
# CrisisMMD v2.0 (Alam et al., ICWSM 2018) + official train/dev/test splits.
# crisisnlp.qcri.org no longer resolves (checked 2026-11-29). Images: QCRI's own HF repo
# (same data_image/ layout). Splits: Internet Archive capture of the official zip.
set -euo pipefail
mkdir -p data && cd data
hf download QCRI/CrisisMMD --repo-type dataset --include 'data_image/*' --local-dir CrisisMMD_v2.0
BASE=https://web.archive.org/web/20250715063618id_/https://crisisnlp.qcri.org/data/crisismmd
[ -d crisismmd_datasplit_all ] || { curl -fL --retry 5 -o crisismmd_datasplit_all.zip "$BASE/crisismmd_datasplit_all.zip"; unzip -q crisismmd_datasplit_all.zip; }
ls
