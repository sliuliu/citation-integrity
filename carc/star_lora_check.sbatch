#!/bin/bash
# Feasibility check for STaR LoRA on gpt-oss-20b (scripts/star_lora_check.py). From the project root:
#   uv pip install --python .venv-gptoss/bin/python peft==0.17.1     # once, on a login node
#   sbatch carc/star_lora_check.sbatch
#   sbatch --export=ALL,N=20 carc/star_lora_check.sbatch            # smaller, if the queue is long
# Needs runs/llm-threeclass-gptoss20b/train-improved-topk_top20.part*of6.jsonl (the train run).
#SBATCH --job-name=ci-star-check
#SBATCH --account=vsharan_1861
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
echo "n=${N:-100} max_memory=${MAX_MEMORY:-21GiB,25GiB} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd scripts
../.venv-gptoss/bin/python star_lora_check.py --n "${N:-100}" --max-memory "${MAX_MEMORY:-21GiB,25GiB}"
