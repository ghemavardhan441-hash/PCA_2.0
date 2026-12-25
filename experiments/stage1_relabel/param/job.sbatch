#!/bin/bash
#SBATCH -J pca_v32_cv
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
# CodeBERT, grouped 5-fold CV, 3 seeds: NEW v3.2 labels and OLD labels, same frozen folds.
set -o pipefail
cd "$REPO"; export PATH="$ENV/bin:$PATH"   # works for a venv and for a conda env
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "host $(hostname) | $(date)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); assert torch.cuda.is_available(), 'NO GPU visible to torch'"  || exit 1
OUT="$REPO/outputs/param_run"; mkdir -p "$OUT"
S=experiments/stage1_relabel/train_codebert_cv.py

# 1. baselines (CPU, ~3 min) and comparison with the local reference run
python $S --no-codebert --out "$OUT/baselines" 2>&1 | grep -v -i warn | grep -E "prompts|frozen|positive" || true
python - <<'EOF'
import pandas as pd
ref = pd.read_csv("outputs/stage1_relabel_v3_2/cv_baselines_local/summary.csv")
got = pd.read_csv("outputs/param_run/baselines/summary.csv")
m = ref.merge(got, on=["scope", "labels", "method"], suffixes=("_ref", "_param"))
d = (m["macro_f1_mean_param"] - m["macro_f1_mean_ref"]).abs().max()
print(f"baselines: {len(m)} rows compared, max macro-F1 difference {d:.4f} ->", "BASELINES MATCH THE LOCAL RUN" if d < 0.005 else "WARNING: baselines differ")
EOF

# 2. CodeBERT: both label sets at once if the GPU has >= 30 GB, otherwise one after the other
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
run() { if python $S --labels $1 --seeds 42 43 44 --out "$OUT/out_$1" > "$OUT/log_$1.txt" 2>&1; then echo "$1 finished OK"; else echo "$1 FAILED (see $OUT/log_$1.txt)"; fi; }
if [ "${MEM:-0}" -ge 30000 ]; then echo "GPU ${MEM} MiB: new and old in parallel"; run new & run old & wait
else echo "GPU ${MEM} MiB: new then old"; run new; run old; fi
grep -h -E "fold|Error" "$OUT"/log_*.txt | tail -40

# 3. merge into one report and zip
F="$OUT/final"; mkdir -p "$F"
cp "$OUT"/out_*/oof_*.csv "$OUT"/out_new/folds_seed*.csv "$OUT"/log_*.txt "$F"/
cp data/stage1_v32_cv_folds.csv.sha256 data/stage1_labels_v3_2_majority.csv.sha256 "$F"/
python $S --summarize --out "$F" 2>&1 | grep -v -i warn
python -m pip freeze > "$F/environment.txt" 2>/dev/null || conda list -p "$ENV" > "$F/environment.txt"; nvidia-smi > "$F/gpu.txt"
cd "$OUT" && rm -f "$HOME/stage1_v32_codebert_cv_param.zip" && python -c "import shutil; shutil.make_archive('$HOME/stage1_v32_codebert_cv_param', 'zip', 'final')"
echo "DONE $(date). Results zip: $HOME/stage1_v32_codebert_cv_param.zip"
