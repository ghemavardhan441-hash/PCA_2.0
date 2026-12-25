#!/bin/bash
#SBATCH -J pca_v32_t1merge
#SBATCH -p cpu
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
# Runs after the tier-1 jobs (and the pool jobs, if they were still queued): one folder with every run on the
# same frozen folds, the usual report (report.md) and the ensemble / fusion / bootstrap report
# (ensemble_report.md). New timestamped folder each time, nothing is deleted.
cd "$REPO"; export PATH="$ENV/bin:$PATH"
F="$REPO/outputs/param_tier1_final/run_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$F"
for d in "$REPO"/outputs/param_tier1/*/ "$REPO"/outputs/param_pool/*/; do [ -d "$d" ] || continue; n=$(basename "$d")
  cp -n "$d"/oof_*.csv "$d"/val_*.csv "$F"/ 2>/dev/null; cp -n "$d"/folds_seed*.csv "$F"/ 2>/dev/null
  [ -f "$d/run_log.txt" ] && cp "$d/run_log.txt" "$F/log_$n.txt"; done
cp -n "$REPO"/outputs/param_run/final/oof_new_codebert_seed*.csv "$F"/ 2>/dev/null || echo "note: earlier plain CodeBERT run not found"
cp data/stage1_v32_cv_folds.csv.sha256 data/stage1_labels_v3_2_majority.csv.sha256 data/stage1_realpool_prompts.csv.sha256 \
   data/stage1_realpool_labels_v3_2.csv.sha256 data/stage1_v32_votes.csv.sha256 "$F"/
python experiments/stage1_relabel/train_codebert_cv.py --summarize --out "$F" 2>&1 | grep -v -i warn
python experiments/stage1_relabel/ensemble_eval.py --runs "$F" --main "codebert+pool+pw+es+soft+freeze+ht+tag+pst" --out "$F" 2>&1 | grep -v -i warn
python -m pip freeze > "$F/environment.txt" 2>/dev/null || conda list -p "$ENV" > "$F/environment.txt"
python -c "import shutil; shutil.make_archive('$HOME/stage1_v32_tier1_param', 'zip', '$F')"
echo "DONE $(date). Results zip: $HOME/stage1_v32_tier1_param.zip  (folder $F)"
