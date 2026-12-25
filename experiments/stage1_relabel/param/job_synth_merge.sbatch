#!/bin/bash
#SBATCH -J pca_v32_merge
#SBATCH -p cpu
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
# Runs after the variant jobs: one report with every variant, the earlier plain CodeBERT run and the baselines.
cd "$REPO"; export PATH="$ENV/bin:$PATH"
F="$REPO/outputs/param_synth/final"; rm -rf "$F"; mkdir -p "$F"
cp "$REPO"/outputs/param_synth/*/oof_*.csv "$F"/ 2>/dev/null
cp "$REPO"/outputs/param_synth/*/run_log.txt "$F"/ 2>/dev/null
for d in "$REPO"/outputs/param_synth/*/; do n=$(basename "$d"); [ -f "$d/run_log.txt" ] && cp "$d/run_log.txt" "$F/log_$n.txt"; done
rm -f "$F/run_log.txt"
# plain CodeBERT (no synthetic data) from the earlier PARAM job on the same frozen folds
ls "$REPO"/outputs/param_run/final/oof_new_codebert_seed*.csv >/dev/null 2>&1 \
  && cp "$REPO"/outputs/param_run/final/oof_new_codebert_seed*.csv "$F"/ \
  || echo "note: earlier plain CodeBERT run not found, report will not include it"
cp "$REPO"/outputs/param_synth/*/folds_seed*.csv "$F"/ 2>/dev/null
cp data/stage1_v32_cv_folds.csv.sha256 data/stage1_labels_v3_2_majority.csv.sha256 data/stage1_synth530_labels_v3_2.csv.sha256 "$F"/
python experiments/stage1_relabel/train_codebert_cv.py --summarize --out "$F" 2>&1 | grep -v -i warn
python -m pip freeze > "$F/environment.txt" 2>/dev/null || conda list -p "$ENV" > "$F/environment.txt"
rm -f "$HOME/stage1_v32_codebert_synth_param.zip"
python -c "import shutil; shutil.make_archive('$HOME/stage1_v32_codebert_synth_param', 'zip', '$F')"
echo "DONE $(date). Results zip: $HOME/stage1_v32_codebert_synth_param.zip"
