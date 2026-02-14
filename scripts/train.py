#!/usr/bin/env python3
"""
GLIDE Draft Model Training Script

Main entry point for training the GLIDE (Global-Local Informed Draft Engine)
draft model for LongSpec speculative decoding. Supports multi-stage progressive
training with DeepSpeed distributed training.

Usage:
    # Stage 1: Base training on SlimPajama-6B (short sequences)
    deepspeed --include localhost:0,1,2,3,4,5,6,7 \
        scripts/train.py -cp config/experiments -cn stage1_base_training

    # Stage 2: Long-context fine-tuning (32k sequences)
    deepspeed --include localhost:0,1,2,3,4,5,6,7 \
        scripts/train.py -cp config/experiments -cn stage2_long_context

    # Stage 3: Long chain-of-thought adaptation
    deepspeed --include localhost:0,1,2,3,4,5,6,7 \
        scripts/train.py -cp config/experiments -cn stage3_long_cot

    # Override parameters via CLI
    deepspeed --include localhost:0,1,2,3,4,5,6,7 \
        scripts/train.py -cp config/experiments -cn stage1_base_training \
        learning_rate=1e-4 seed=123

Environment Variables:
    HYDRA_FULL_ERROR=1    Show full Hydra error traces
    WANDB__SERVICE_WAIT   WandB service timeout (seconds)
    NCCL_BLOCKING_WAIT    Enable blocking NCCL operations
"""

import datetime
import logging
import os
import sys

import deepspeed
import fairscale.nn.model_parallel.initialize as mpu
import hydra
import torch
from deepspeed import comm as dist
from fairscale.nn.model_parallel.initialize import initialize_model_parallel
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from src.training.trainer import save_model, train
from src.utils.dist_utils import get_pipeline_parallel_rank, get_pipeline_parallel_world_size
from src.utils.training_utils import get_last_checkpoint, set_seed

logger = logging.getLogger(__name__)


@hydra.main(config_path="../config", config_name="config", version_base="1.2")
def main(cfg: DictConfig) -> None:
    """Hydra entry point for GLIDE training.

    Initializes distributed training, loads the model and tokenizer,
    and launches the training loop.
    """
    # Configure local rank from environment
    if "LOCAL_RANK" in os.environ and os.environ["LOCAL_RANK"] != -1:
        cfg.local_rank = int(os.environ["LOCAL_RANK"])

    # Device setup
    if cfg.local_rank == -1 or cfg.no_cuda:
        device = str(torch.device("cuda" if torch.cuda.is_available() and not cfg.no_cuda else "cpu"))
        cfg.n_gpu = torch.cuda.device_count()
        cfg.dp_size = 1
    else:
        torch.cuda.set_device(cfg.local_rank)
        device = str(torch.device("cuda", cfg.local_rank))
        deepspeed.init_distributed(dist_backend="nccl", timeout=datetime.timedelta(seconds=9600))
        cfg.n_gpu = 1
        cfg.world_size = dist.get_world_size()
        cfg.dp_size = dist.get_world_size()
        if cfg.tp_size > 1:
            initialize_model_parallel(cfg.tp_size)
            cfg.dp_size = mpu.get_data_parallel_world_size()

    cfg.device = device

    # Logging setup
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed: %s, fp16: %s",
        cfg.local_rank, cfg.device, cfg.n_gpu,
        bool(cfg.local_rank != -1), cfg.fp16,
    )
    logger.warning("CPU cores: %d", os.cpu_count())
    logger.warning("Global rank: %d", dist.get_rank() if dist.is_initialized() else -1)

    if mpu.model_parallel_is_initialized():
        dp_size = mpu.get_data_parallel_world_size()
        dp_rank = mpu.get_data_parallel_rank()
        mp_size = mpu.get_model_parallel_world_size()
        mp_rank = mpu.get_model_parallel_rank()
        pp_size = get_pipeline_parallel_world_size()
        pp_rank = get_pipeline_parallel_rank()
        logger.warning(
            "Local: %d, Global: %d, DP: %d/%d, MP: %d/%d, PP: %d/%d",
            cfg.local_rank, dist.get_rank(),
            dp_rank, dp_size, mp_rank, mp_size, pp_rank, pp_size,
        )

    set_seed(cfg)

    # Training
    if cfg.do_train:
        use_barrier = not os.path.exists(cfg.model_name_or_path)
        if use_barrier and cfg.local_rank not in [-1, 0]:
            dist.barrier()

        # Load pretrained state dict if specified
        pretrain_state_dict = None
        if cfg.pretrain:
            pretrain_state_dict = torch.load(cfg.pretrain, map_location="cpu")

        # Initialize tokenizer
        if getattr(cfg, "tokenizer_init", None):
            tokenizer = hydra.utils.call(cfg.tokenizer_init)
        else:
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)

        # Initialize model via Hydra
        try:
            model = hydra.utils.call(cfg.model, cfg.model_name_or_path, state_dict=pretrain_state_dict)
            if cfg.draft_model_name_or_path is not None:
                model.draft_model.load_state_dict(torch.load(cfg.draft_model_name_or_path))
        except Exception as e:
            logger.warning("Model loading with path failed: %s", e)
            model = hydra.utils.call(cfg.model)

        if use_barrier and cfg.local_rank == 0:
            dist.barrier()

        if dist.is_initialized():
            dist.barrier()

        # Save config
        if (cfg.local_rank == -1 or dist.get_rank() == 0) and cfg.do_train:
            os.makedirs(cfg.output_dir, exist_ok=True)
            OmegaConf.save(cfg, os.path.join(cfg.output_dir, "training_config.yaml"))

        # Check for resume
        continue_from_global_step = 0
        if os.path.exists(cfg.output_dir) and getattr(cfg, "resume", None):
            if cfg.resume == "latest":
                checkpoint = get_last_checkpoint(cfg.output_dir)
            else:
                checkpoint = cfg.resume
            if checkpoint:
                logger.info("Resuming from checkpoint: %s", checkpoint)
                continue_from_global_step = int(checkpoint.split("-")[-1])

        try:
            global_step, tr_loss = train(cfg, model, tokenizer, continue_from_global_step)
        except KeyboardInterrupt:
            logger.info("Training interrupted by user.")
            sys.exit(0)

        logger.info("global_step = %s, average loss = %s", global_step, tr_loss)


if __name__ == "__main__":
    os.environ["HYDRA_FULL_ERROR"] = "1"
    os.environ["WANDB__SERVICE_WAIT"] = "1200"
    os.environ["NCCL_BLOCKING_WAIT"] = "1"
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

    # Convert torch.distributed CLI args to Hydra format
    hydra_formatted_args = []
    for arg in sys.argv:
        if arg.startswith("--"):
            hydra_formatted_args.append(arg[len("--"):])
        else:
            hydra_formatted_args.append(arg)
    sys.argv = hydra_formatted_args

    main()
