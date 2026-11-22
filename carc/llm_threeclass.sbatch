#!/bin/bash
# Three-way LLM test (scripts/llm_threeclass.py). From the project root:
#   sbatch --export=ALL,PROMPT=improved,EVIDENCE=topk/top20,SPLIT=dev carc/llm_threeclass.sbatch
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.8-27B,PROMPT=improved,EVIDENCE=topk/top20,SPLIT=dev,LIMIT=20 carc/llm_threeclass.sbatch
# MODEL defaults to openai/gpt-oss-20b; other models run in .venv-llm5 (carc/setup_llm5_env.sh).
# LIMIT judges only the next N citations (a speed check). Resubmitting continues where a run left off.
# Train in 6 parallel parts (2,130 citations, about 355 each; give each part 12 hours):
#   for i in 0 1 2 3 4 5; do sbatch --time=12:00:00 --export=ALL,PROMPT=improved,EVIDENCE=topk/top20,SPLIT=train,SHARDS=6,SHARD=$i carc/llm_threeclass.sbatch; done
#SBATCH --job-name=ci-llm3
#SBATCH --account=vsharan_1861
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
MODEL=${MODEL:-openai/gpt-oss-20b}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
SHARD_ARG="--shards ${SHARDS:-1} --shard ${SHARD:-0}"
if [ "$MODEL" = openai/gpt-oss-20b ]; then
    PY=../.venv-gptoss/bin/python
else
    PY=../.venv-llm5/bin/python
    export HF_HOME="$PWD/.hf-cache"
fi
echo "model=$MODEL prompt=$PROMPT evidence=$EVIDENCE split=$SPLIT limit=${LIMIT:-all} shard=${SHARD:-0}/${SHARDS:-1} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
cd scripts
$PY llm_threeclass.py --model "$MODEL" --prompt "$PROMPT" --evidence "$EVIDENCE" --split "$SPLIT" $LIMIT_ARG $SHARD_ARG
