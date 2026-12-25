#!/bin/bash
#SBATCH -J pca_v32_swepool
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
# One detector variant ($VARIANT) on the v3.2 labels, grouped 5-fold CV, 3 seeds, the same frozen folds.
# '+swepool' adds the labelled SWE-bench pool issues (Django issues outside the 111 test issues) to FIT only;
# per fold, every pool issue whose gold patch edits a file edited by a SWE-bench test prompt of that fold is left out.
# Test set is always the same 301 real prompts. Also writes val_*.csv for the seed-ensemble analysis.
# Resumable: finished seeds are skipped, so resubmitting after a timeout continues where it stopped.
set -o pipefail
cd "$REPO"; export PATH="$ENV/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "variant $VARIANT | host $(hostname) | $(date)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU visible to torch'; print('torch', torch.__version__)" || exit 1
NAME=$(echo "$VARIANT" | tr '+' '_')
OUT="$REPO/outputs/param_swepool/$NAME"; mkdir -p "$OUT"
python experiments/stage1_relabel/train_codebert_cv.py --labels new --pool --swepool --variants "$VARIANT" \
    --seeds 42 43 44 --out "$OUT" > "$OUT/run_log.txt" 2>&1 && echo "$VARIANT finished OK" || echo "$VARIANT FAILED (see $OUT/run_log.txt)"
grep -E "swepool|soft|trainable|saved|Error" "$OUT/run_log.txt" | tail -40
echo "END $(date)"
