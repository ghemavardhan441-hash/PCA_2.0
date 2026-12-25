#!/bin/bash
#SBATCH -J pca_v32_pool
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
# One CodeBERT variant ($VARIANT) on the v3.2 labels, grouped 5-fold CV, 3 seeds, the same frozen folds.
# "+pool"  = the new real pool prompts (v3.2 three-model labels) join the FIT part of every fold only;
#            pool prompts from a file that holds a test prompt of the fold are left out.
# "+synth" = the 530 synthetic prompts join the FIT part only.
# Resumable: finished seeds are skipped, so resubmitting after a timeout continues where it stopped.
set -o pipefail
cd "$REPO"; export PATH="$ENV/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "variant $VARIANT | host $(hostname) | $(date)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU visible to torch'; print('torch', torch.__version__)" || exit 1
NAME=$(echo "$VARIANT" | tr '+' '_')
OUT="$REPO/outputs/param_pool/$NAME"; mkdir -p "$OUT"
python experiments/stage1_relabel/train_codebert_cv.py --labels new --synth --pool --variants "$VARIANT" \
    --seeds 42 43 44 --out "$OUT" > "$OUT/run_log.txt" 2>&1 && echo "$VARIANT finished OK" || echo "$VARIANT FAILED (see $OUT/run_log.txt)"
grep -E "pool|synthetic|saved|Error" "$OUT/run_log.txt" | tail -40
echo "END $(date)"
