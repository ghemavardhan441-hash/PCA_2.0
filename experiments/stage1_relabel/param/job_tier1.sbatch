#!/bin/bash
#SBATCH -J pca_v32_tier1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
# One detector variant ($VARIANT) on the v3.2 labels, grouped 5-fold CV, 3 seeds, the same frozen folds.
# Options in the name (see train_codebert_cv.py): +pool real pool prompts in FIT only, +pw class weights,
# +es best epoch on inner validation, +soft annotator votes/3 as training targets, +freeze top 4 layers only,
# +ht keep start and end of long prompts, +tag benchmark name in the input, +pst one threshold per benchmark.
# Also writes val_*.csv (validation probabilities) for the seed-ensemble / fusion analysis.
# Resumable: finished seeds are skipped, so resubmitting after a timeout continues where it stopped.
set -o pipefail
cd "$REPO"; export PATH="$ENV/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "variant $VARIANT | host $(hostname) | $(date)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU visible to torch'; print('torch', torch.__version__)" || exit 1
NAME=$(echo "$VARIANT" | tr '+' '_')
OUT="$REPO/outputs/param_tier1/$NAME"; mkdir -p "$OUT"
python experiments/stage1_relabel/train_codebert_cv.py --labels new --pool --variants "$VARIANT" \
    --seeds 42 43 44 --out "$OUT" > "$OUT/run_log.txt" 2>&1 && echo "$VARIANT finished OK" || echo "$VARIANT FAILED (see $OUT/run_log.txt)"
grep -E "soft|trainable|saved|Error" "$OUT/run_log.txt" | tail -40
echo "END $(date)"
