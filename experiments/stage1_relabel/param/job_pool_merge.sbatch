#!/bin/bash
#SBATCH -J pca_v32_pmerge
#SBATCH -p cpu
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
# Runs after the pool jobs: one report with the pool variants, the synthetic variants and plain CodeBERT
# (whichever of those earlier runs exist on the same frozen folds) and the baselines.
# Writes into a new timestamped folder each time, so nothing is ever deleted.
cd "$REPO"; export PATH="$ENV/bin:$PATH"
F="$REPO/outputs/param_pool_final/run_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$F"
for d in "$REPO"/outputs/param_pool/*/; do n=$(basename "$d")
  cp "$d"/oof_*.csv "$F"/ 2>/dev/null; cp "$d"/folds_seed*.csv "$F"/ 2>/dev/null
  [ -f "$d/run_log.txt" ] && cp "$d/run_log.txt" "$F/log_$n.txt"; done
for d in "$REPO"/outputs/param_synth/*/; do [ "$(basename "$d")" = final ] && continue
  cp -n "$d"/oof_new_codebert*.csv "$F"/ 2>/dev/null; done
cp -n "$REPO"/outputs/param_run/final/oof_new_codebert_seed*.csv "$F"/ 2>/dev/null \
  || echo "note: earlier plain CodeBERT run not found"
cp data/stage1_v32_cv_folds.csv.sha256 data/stage1_labels_v3_2_majority.csv.sha256 data/stage1_synth530_labels_v3_2.csv.sha256 \
   data/stage1_realpool_prompts.csv.sha256 data/stage1_realpool_labels_v3_2.csv.sha256 "$F"/
python experiments/stage1_relabel/train_codebert_cv.py --summarize --out "$F" 2>&1 | grep -v -i warn
python -m pip freeze > "$F/environment.txt" 2>/dev/null || conda list -p "$ENV" > "$F/environment.txt"
python -c "import shutil; shutil.make_archive('$HOME/stage1_v32_codebert_pool_param', 'zip', '$F')"
echo "DONE $(date). Results zip: $HOME/stage1_v32_codebert_pool_param.zip  (folder $F)"
