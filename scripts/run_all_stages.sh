#!/bin/bash
# ============================================================
# GLIDE Draft Model Training - Full 3-Stage Pipeline
# ============================================================
#
# Runs all three training stages sequentially:
#   Stage 1: Base training on SlimPajama-6B (1024 tokens)
#   Stage 2: Long-context fine-tuning (32k tokens)
#   Stage 3: Long chain-of-thought adaptation (32k tokens)
#
# Prerequisites:
#   - 8x A100 GPUs (40GB+ VRAM recommended)
#   - Training data prepared for all stages
#   - wandb login completed
#   - All dependencies installed (pip install -r requirements.txt)
#
# Usage:
#   bash scripts/run_all_stages.sh
#
# ============================================================

set -euo pipefail

GPUS="localhost:0,1,2,3,4,5,6,7"

echo "============================================"
echo "GLIDE Draft Model Training Pipeline"
echo "============================================"
echo ""

# Stage 1: Base Training
echo "[Stage 1/3] Base training on SlimPajama-6B..."
echo "  - Sequence length: 1024"
echo "  - Learning rate: 5e-4"
echo "  - DeepSpeed ZeRO-1"
echo ""

deepspeed --include "$GPUS" \
    scripts/train.py \
    -cp config/experiments \
    -cn stage1_base_training

echo ""
echo "[Stage 1/3] Complete."
echo ""

# Stage 2: Long-Context Fine-Tuning
echo "[Stage 2/3] Long-context fine-tuning..."
echo "  - Sequence length: 32768"
echo "  - Learning rate: 5e-6"
echo "  - DeepSpeed ZeRO-3"
echo ""

deepspeed --include "$GPUS" \
    scripts/train.py \
    -cp config/experiments \
    -cn stage2_long_context

echo ""
echo "[Stage 2/3] Complete."
echo ""

# Stage 3: Long Chain-of-Thought
echo "[Stage 3/3] Long chain-of-thought adaptation..."
echo "  - Sequence length: 32768"
echo "  - Learning rate: 5e-6"
echo "  - DeepSpeed ZeRO-3"
echo ""

deepspeed --include "$GPUS" \
    scripts/train.py \
    -cp config/experiments \
    -cn stage3_long_cot

echo ""
echo "[Stage 3/3] Complete."
echo ""
echo "============================================"
echo "All stages complete!"
echo "Final draft model weights available at:"
echo "  <output_dir>/checkpoint-last/draft_model_weights.pth"
echo "============================================"
