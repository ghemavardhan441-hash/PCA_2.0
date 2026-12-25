#!/bin/bash
# PARAM Rudra (IIT Patna): prepare on the LOGIN node (no training), then submit the GPU job.
# Run from your home folder.
#   Use an existing conda env (no internet needed):
#     ENV_DIR=~/miniconda3/envs/myenv bash PCA_2.O/experiments/stage1_relabel/param/setup_and_submit.sh
#   Or let it build a venv (needs pip internet access):
#     bash PCA_2.O/experiments/stage1_relabel/param/setup_and_submit.sh
#   Synthetic-data CodeBERT variants (3 GPU jobs + 1 merge job):
#     MODE=synth ENV_DIR=~/miniconda3/envs/myenv bash PCA_2.O/experiments/stage1_relabel/param/setup_and_submit.sh
#   New real pool prompts (3 GPU jobs + 1 merge job):
#     MODE=pool  ENV_DIR=~/miniconda3/envs/myenv bash PCA_2.O/experiments/stage1_relabel/param/setup_and_submit.sh
#   Improved detector (soft labels, partial freezing, head+tail, source tag, per-benchmark thresholds), CodeBERT and
#   UniXcoder (2 GPU jobs + 1 merge job that also waits for queued pool jobs):
#     MODE=tier1 ENV_DIR=~/miniconda3/envs/myenv bash PCA_2.O/experiments/stage1_relabel/param/setup_and_submit.sh
#   Improved detector + labelled SWE-bench pool issues in training, CodeBERT and UniXcoder (2 GPU jobs + 1 merge job):
#     MODE=swepool ENV_DIR=~/miniconda3/envs/myenv bash PCA_2.O/experiments/stage1_relabel/param/setup_and_submit.sh
set -e
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
BASE="$HOME"; [ -d "/scratch/$USER" ] && [ -w "/scratch/$USER" ] && BASE="/scratch/$USER"
NEED="import torch, transformers, sklearn, pandas, openpyxl, scipy"

if [ -n "$ENV_DIR" ]; then
  ENV="$(cd "$ENV_DIR" && pwd)"
  "$ENV/bin/python" -c "$NEED" || { echo "STOP: $ENV is missing one of: torch transformers scikit-learn pandas openpyxl scipy"; exit 1; }
else
  ENV="$BASE/pca_env"
  if ! "$ENV/bin/python" -c "$NEED" 2>/dev/null; then
    rm -rf "$ENV"
    PY=""
    for c in python3.13 python3.12 python3.11 python3.10; do command -v $c >/dev/null 2>&1 && PY=$(command -v $c) && break; done
    [ -n "$PY" ] || { echo "STOP: no Python >= 3.10 found; pass ENV_DIR=<conda env>"; exit 1; }
    echo "Python: $PY ($($PY --version))"
    "$PY" -m venv "$ENV"
    "$ENV/bin/pip" install -q torch scikit-learn==1.6.1 pandas==2.2.3 transformers==5.24.1 tokenizers==0.23.3 \
        safetensors==0.8.0 huggingface_hub==1.33.0 openpyxl==3.1.5 scipy
  fi
fi
"$ENV/bin/python" -c "import torch, sklearn, transformers, pandas; print('env', '$ENV', '| torch', torch.__version__, 'cuda build', torch.version.cuda, '| sklearn', sklearn.__version__, '| transformers', transformers.__version__, '| pandas', pandas.__version__)"

# CodeBERT: reuse any cache that already has it, else try to download (GPU nodes may have no internet)
HF_HOME=""
for d in "$BASE/hf_cache" "$HOME/hf_cache" "$HOME/.cache/huggingface"; do
  [ -d "$d/hub/models--microsoft--codebert-base" ] && HF_HOME="$d" && break
done
export HF_HOME="${HF_HOME:-$BASE/hf_cache}"
if ! HF_HUB_OFFLINE=1 "$ENV/bin/python" -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('microsoft/codebert-base'); AutoModel.from_pretrained('microsoft/codebert-base')" 2>/dev/null; then
  echo "CodeBERT not in $HF_HOME yet: downloading..."
  timeout 600 "$ENV/bin/python" -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('microsoft/codebert-base'); AutoModel.from_pretrained('microsoft/codebert-base')" \
    || { echo "STOP: cannot download CodeBERT here (no internet). Upload it from your PC (see the chat), then rerun."; exit 1; }
fi
echo "CodeBERT cached in $HF_HOME"

# tier1 also needs UniXcoder in the cache
if [ "${MODE:-}" = "tier1" ] || [ "${MODE:-}" = "swepool" ]; then
  if ! HF_HUB_OFFLINE=1 "$ENV/bin/python" -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('microsoft/unixcoder-base'); AutoModel.from_pretrained('microsoft/unixcoder-base')" 2>/dev/null; then
    echo "UniXcoder not in $HF_HOME yet: downloading..."
    timeout 600 "$ENV/bin/python" -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('microsoft/unixcoder-base'); AutoModel.from_pretrained('microsoft/unixcoder-base')" \
      || { echo "STOP: cannot download UniXcoder here."; exit 1; }
  fi
  echo "UniXcoder cached in $HF_HOME"
fi

ACC=$(sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | grep -v '^$' | head -1); ACC=${ACC:-iitp}
mkdir -p "$REPO/param_logs"
if [ "${MODE:-}" = "swepool" ]; then
  for f in data/stage1_realpool_labels_v3_2.csv data/stage1_v32_votes.csv data/stage1_swepool_prompts.csv \
           data/stage1_swepool_labels_v3_2.csv data/stage1_swepool_votes.csv data/stage1_v32_swe_test_files.csv; do
    test -f "$REPO/$f" || { echo "STOP: $f missing"; exit 1; }; done
  echo "SWE-bench pool issues labelled: $(( $(wc -l < "$REPO/data/stage1_swepool_labels_v3_2.csv") - 1 ))"
  IDS=""
  for V in codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst; do
    J=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" \
        --export=ALL,REPO="$REPO",ENV="$ENV",HF_HOME="$HF_HOME",VARIANT="$V" "$REPO/experiments/stage1_relabel/param/job_swepool.sbatch")
    echo "SUBMITTED $V as job $J"; IDS="$IDS:$J"
  done
  M=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" --dependency=afterany$IDS \
      --export=ALL,REPO="$REPO",ENV="$ENV" "$REPO/experiments/stage1_relabel/param/job_swepool_merge.sbatch")
  echo "SUBMITTED merge job $M (starts after the two above finish)"
  echo ""
  echo "Watch them with:   squeue -u $USER"
  echo "Results zip when done:   ~/stage1_v32_swepool_param.zip"
  exit 0
fi
if [ "${MODE:-}" = "tier1" ]; then
  for f in data/stage1_realpool_labels_v3_2.csv data/stage1_v32_votes.csv; do
    test -f "$REPO/$f" || { echo "STOP: $f missing"; exit 1; }; done
  IDS=""
  for V in codebert+pool+pw+es+soft+freeze+ht+tag+pst unixcoder+pool+pw+es+soft+freeze+ht+tag+pst; do
    J=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" \
        --export=ALL,REPO="$REPO",ENV="$ENV",HF_HOME="$HF_HOME",VARIANT="$V" "$REPO/experiments/stage1_relabel/param/job_tier1.sbatch")
    echo "SUBMITTED $V as job $J"; IDS="$IDS:$J"
  done
  # also wait for pool jobs that are still queued or running, so the merged report includes them
  for P in $(squeue -h -u "$USER" -n pca_v32_pool -o %i); do IDS="$IDS:$P"; done
  M=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" --dependency=afterany$IDS \
      --export=ALL,REPO="$REPO",ENV="$ENV" "$REPO/experiments/stage1_relabel/param/job_tier1_merge.sbatch")
  echo "SUBMITTED merge job $M (waits for jobs${IDS//:/ })"
  echo ""
  echo "Watch them with:   squeue -u $USER"
  echo "Results zip when done:   ~/stage1_v32_tier1_param.zip"
  exit 0
fi
if [ "${MODE:-}" = "pool" ]; then
  # new real pool prompts (+ synthetic): one GPU job per variant, then a merge job
  test -f "$REPO/data/stage1_realpool_labels_v3_2.csv" || { echo "STOP: data/stage1_realpool_labels_v3_2.csv missing"; exit 1; }
  IDS=""
  for V in codebert+pool+pw+es codebert+synth+pool+pw+es codebert+pool; do
    J=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" \
        --export=ALL,REPO="$REPO",ENV="$ENV",HF_HOME="$HF_HOME",VARIANT="$V" "$REPO/experiments/stage1_relabel/param/job_pool.sbatch")
    echo "SUBMITTED $V as job $J"; IDS="$IDS:$J"
  done
  M=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" --dependency=afterany$IDS \
      --export=ALL,REPO="$REPO",ENV="$ENV" "$REPO/experiments/stage1_relabel/param/job_pool_merge.sbatch")
  echo "SUBMITTED merge job $M (starts after the three above finish)"
  echo ""
  echo "Watch them with:   squeue -u $USER"
  echo "Results zip when done:   ~/stage1_v32_codebert_pool_param.zip"
  exit 0
fi
if [ "${MODE:-}" = "synth" ]; then
  # one GPU job per CodeBERT variant (they can run on different nodes at once), then a merge job
  IDS=""
  for V in codebert+synth codebert+synth+pw+es codebert+pw+es; do
    J=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" \
        --export=ALL,REPO="$REPO",ENV="$ENV",HF_HOME="$HF_HOME",VARIANT="$V" "$REPO/experiments/stage1_relabel/param/job_synth.sbatch")
    echo "SUBMITTED $V as job $J"; IDS="$IDS:$J"
  done
  M=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" --dependency=afterany$IDS \
      --export=ALL,REPO="$REPO",ENV="$ENV" "$REPO/experiments/stage1_relabel/param/job_synth_merge.sbatch")
  echo "SUBMITTED merge job $M (starts after the three above finish)"
  echo ""
  echo "Watch them with:   squeue -u $USER"
  echo "Results zip when done:   ~/stage1_v32_codebert_synth_param.zip"
  exit 0
fi
JOB=$(sbatch --parsable -A "$ACC" -o "$REPO/param_logs/%j.out" \
      --export=ALL,REPO="$REPO",ENV="$ENV",HF_HOME="$HF_HOME" "$REPO/experiments/stage1_relabel/param/job.sbatch")
echo ""
echo "SUBMITTED job $JOB (account $ACC). Watch it with:"
echo "  squeue -u $USER"
echo "  tail -f $REPO/param_logs/$JOB.out"
