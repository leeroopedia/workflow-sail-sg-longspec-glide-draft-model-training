# GLIDE Draft Model Training

> Multi-stage training pipeline for the GLIDE (Global-Local Informed Draft Engine) draft model, enabling faster LLM inference through speculative decoding.

## Overview

### What is this?

This workflow trains a lightweight "draft model" that works alongside a large language model to speed up text generation. Instead of the large model generating one token at a time, the small draft model rapidly predicts several candidate tokens, which the large model then verifies in parallel. This technique, called speculative decoding, can provide 2-3x inference speedups with no loss in output quality.

### Why use this?

Large language models like QwQ-32B are slow at inference because they generate tokens sequentially. Speculative decoding breaks this bottleneck by using a tiny draft model to propose tokens in bulk. However, the draft model must closely match the large model's output distribution to be effective. This training pipeline creates that draft model through a carefully designed three-stage process that progressively extends its capabilities from short to long contexts.

Without this workflow, you would need to manually configure DeepSpeed distributed training across multiple stages, handle checkpoint extraction between stages, and manage the complex data pipeline for each training phase.

### When to use this?

Use this workflow when you need to:
- Train a new GLIDE draft model for a Qwen2 or Llama target LLM
- Customize a draft model for a specific domain or context length
- Reproduce the LongSpec training pipeline from the paper

**Example use cases:**
- Training a draft model for QwQ-32B-Preview to accelerate long-context reasoning
- Adapting an existing draft model to a new dataset domain
- Extending draft model capabilities to handle 32k+ token contexts

---

## Quick Start

### Prerequisites

- Python 3.10+
- 8x NVIDIA A100 GPUs (40GB+ VRAM each)
- CUDA 12.0+ with NCCL support
- [Weights & Biases](https://wandb.ai) account for experiment tracking

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sail-sg-longspec-glide-draft-model-training.git
cd workflow-sail-sg-longspec-glide-draft-model-training
pip install -r requirements.txt
```

Flash Attention and DeepSpeed must be installed separately if not already present:

```bash
pip install flash-attn --no-build-isolation
pip install deepspeed
```

### Basic Usage

```bash
# Authenticate with Weights & Biases
wandb login

# Run Stage 1: Base training
deepspeed --include localhost:0,1,2,3,4,5,6,7 \
    scripts/train.py -cp config/experiments -cn stage1_base_training \
    model_name_or_path=/path/to/QwQ-32B-Preview \
    train_file=/path/to/SlimPajama-6B/train_data.jsonl \
    output_path_prefix=/path/to/checkpoints/
```

Or run all three stages sequentially:

```bash
bash scripts/run_all_stages.sh
```

---

## Project Structure

```
workflow-sail-sg-longspec-glide-draft-model-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── experiments/
│       ├── stage1_base_training.yaml      # Stage 1: Base training config
│       ├── stage2_long_context.yaml       # Stage 2: Long-context config
│       └── stage3_long_cot.yaml           # Stage 3: Long-CoT config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py                     # MultiMappingDataset and variants
│   │   ├── collators.py                   # Batch collation for each stage
│   │   ├── input_aligner.py               # Data preprocessing transforms
│   │   └── input_utils.py                 # File I/O and template composition
│   ├── models/
│   │   ├── __init__.py
│   │   └── glide_model.py                 # GLIDE architecture and weight extraction
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                     # Training loop with DeepSpeed
│   │   └── evaluator.py                   # Evaluation pipeline
│   └── utils/
│       ├── __init__.py
│       ├── training_utils.py              # Seeds, data loading, scheduling
│       ├── dist_utils.py                  # Distributed training setup
│       └── logging_utils.py               # WandB metrics writer
└── scripts/
    ├── train.py                           # Main training entry point
    ├── extract_draft_weights.py           # Draft weight extraction tool
    └── run_all_stages.sh                  # Full pipeline runner
```

**Why this structure?** The repository follows standard ML training conventions with clear separation between data processing (`src/data/`), model architecture (`src/models/`), training logic (`src/training/`), and shared utilities (`src/utils/`). Configuration files are organized by training stage under `config/experiments/`, making it straightforward to add new stages or experiment variants. Entry points in `scripts/` provide both fine-grained control (individual stages) and convenience (full pipeline).

---

## Configuration

Training is configured through Hydra YAML files in `config/experiments/`. Each stage has its own config that specifies the model, data, hyperparameters, and DeepSpeed settings.

### Key Parameters

| Parameter | Stage 1 | Stage 2 | Stage 3 | Description |
|-----------|---------|---------|---------|-------------|
| `learning_rate` | `5e-4` | `5e-6` | `5e-6` | Optimizer learning rate |
| `collator.max_seq_length` | `1024` | `32768` | `32768` | Maximum sequence length |
| `per_gpu_train_batch_size` | `2` | `1` | `1` | Samples per GPU per step |
| `gradient_accumulation_steps` | `128` | `8` | `32` | Steps before optimizer update |
| `ds_cfg.zero_optimization` | ZeRO-1 | ZeRO-3 | ZeRO-3 | DeepSpeed sharding strategy |
| `warmup_proportion` | `0.1` | `0.1` | `0.1` | LR warmup fraction |
| `save_steps` | `200` | `200` | `200` | Checkpoint interval (steps) |

### Overriding Config Values

Any parameter can be overridden from the command line:

```bash
deepspeed --include localhost:0,1,2,3,4,5,6,7 \
    scripts/train.py -cp config/experiments -cn stage1_base_training \
    learning_rate=1e-4 \
    gradient_accumulation_steps=64 \
    seed=123
```

---

## Detailed Usage

### Step-by-Step Training Guide

#### 1. Prepare Training Data

Each stage requires its own dataset in JSONL format:

- **Stage 1**: General text data (e.g., [SlimPajama-6B](https://huggingface.co/datasets/cerebras/SlimPajama-627B))
- **Stage 2**: Long-context documents (code, books, arxiv papers, conversations)
- **Stage 3**: Long chain-of-thought reasoning data (e.g., QwQ-LongCoT-130K)

Each JSONL line should contain fields referenced by the data pipeline (varies by stage).

#### 2. Configure Paths

Edit the YAML config for your stage and update these paths:

```yaml
model_path_prefix: "/your/path/to/models/"
output_path_prefix: "/your/path/to/checkpoints/"
train_file: "/your/path/to/data/train_data.jsonl"
```

Or override via CLI:

```bash
deepspeed ... scripts/train.py -cp config/experiments -cn stage1_base_training \
    model_path_prefix=/models \
    train_file=/data/SlimPajama-6B/train_data.jsonl
```

#### 3. Run Training

```bash
# Stage 1: Base training (~1024 token sequences)
deepspeed --include localhost:0,1,2,3,4,5,6,7 \
    scripts/train.py -cp config/experiments -cn stage1_base_training
```

Monitor training via WandB dashboard at [wandb.ai](https://wandb.ai).

#### 4. Extract Draft Weights (if needed)

After training, extract the draft model weights:

```bash
python scripts/extract_draft_weights.py \
    --checkpoint_dir checkpoints/stage1/checkpoint-last \
    --output_path draft_model_weights.pth
```

#### 5. Continue to Next Stage

Update Stage 2 config to point to Stage 1 output:

```yaml
model_name_or_path: "/checkpoints/stage1/checkpoint-last/"
```

Then run Stage 2 and Stage 3 similarly.

### Training Stages Explained

```
Stage 1 (Base)           Stage 2 (Long-Context)    Stage 3 (Long-CoT)
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│ SlimPajama-6B   │      │ Long docs/code  │      │ QwQ-LongCoT-130K│
│ 1024 tokens     │─────>│ 32768 tokens    │─────>│ 32768 tokens    │
│ lr=5e-4         │      │ lr=5e-6         │      │ lr=5e-6         │
│ ZeRO-1          │      │ ZeRO-3          │      │ ZeRO-3          │
└─────────────────┘      └─────────────────┘      └─────────────────┘
```

Each stage builds on the previous stage's checkpoint. The draft model progressively learns to:
1. Approximate the target LLM's output distribution on short sequences
2. Maintain accuracy on long-context inputs (up to 32k tokens)
3. Handle extended reasoning chains typical of math/logic tasks

### Checkpoint Structure

After training, each stage produces:

```
<output_dir>/
├── checkpoint-last/
│   ├── draft_model_weights.pth    # Extracted draft model weights
│   ├── training_config.yaml       # Hydra config snapshot
│   └── tokenizer files            # Saved tokenizer
├── last_ds/                       # DeepSpeed checkpoint (rotating)
└── last_2ds/                      # Previous DeepSpeed checkpoint
```

The `draft_model_weights.pth` file contains only the trainable draft model parameters and can be used directly for speculative decoding inference.

---

## References

- **LongSpec Paper**: [LongSpec: Long-Context Speculative Decoding](https://arxiv.org/abs/2502.17421)
- **Source Repository**: [sail-sg/LongSpec](https://github.com/sail-sg/LongSpec)
- **DeepSpeed Documentation**: [deepspeed.ai](https://www.deepspeed.ai/docs/)
- **Hydra Configuration**: [hydra.cc](https://hydra.cc/docs/intro/)

---

## License

This project is based on the [LongSpec](https://github.com/sail-sg/LongSpec) repository. Please refer to the original repository for license terms.
