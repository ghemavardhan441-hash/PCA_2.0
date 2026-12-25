#!/bin/bash
#SBATCH -J pca_v32_swmerge
#SBATCH -p cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
# Runs after the SWE-pool jobs: one folder with the new runs plus the earlier tier-1 / pool runs on the same frozen
# folds, the usual report (report.md) and the ensemble / bootstrap report (ensemble_report.md, paired tests against
# the pre-declared main variant). New timestamped folder each time, nothing is deleted.
cd "$REPO"; export PATH="$ENV/bin:$PATH"
F="$REPO/outputs/param_swepool_final/run_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$F"
for d in "$REPO"/outputs/param_swepool/*/ "$REPO"/outputs/param_tier1/*/ "$REPO"/outputs/param_pool/*/; do [ -d "$d" ] || continue; n=$(basename "$d")
  cp -n "$d"/oof_*.csv "$d"/val_*.csv "$F"/ 2>/dev/null; cp -n "$d"/folds_seed*.csv "$F"/ 2>/dev/null
  [ -f "$d/run_log.txt" ] && cp "$d/run_log.txt" "$F/log_$n.txt"; done
cp data/stage1_v32_cv_folds.csv.sha256 data/stage1_labels_v3_2_majority.csv.sha256 data/stage1_realpool_labels_v3_2.csv.sha256 \
   data/stage1_v32_votes.csv.sha256 data/stage1_swepool_prompts.csv.sha256 data/stage1_swepool_labels_v3_2.csv.sha256 \
   data/stage1_swepool_votes.csv.sha256 data/stage1_v32_swe_test_files.csv.sha256 "$F"/
python experiments/stage1_relabel/train_codebert_cv.py --summarize --out "$F" 2>&1 | grep -v -i warn
python experiments/stage1_relabel/ensemble_eval.py --runs "$F" --main "codebert+pool+pw+es+soft+freeze+ht+tag+pst" --out "$F" 2>&1 | grep -v -i warn
python -m pip freeze > "$F/environment.txt" 2>/dev/null || conda list -p "$ENV" > "$F/environment.txt"
python -c "import shutil; shutil.make_archive('$HOME/stage1_v32_swepool_param', 'zip', '$F')"
echo "DONE $(date). Results zip: $HOME/stage1_v32_swepool_param.zip  (folder $F)"
