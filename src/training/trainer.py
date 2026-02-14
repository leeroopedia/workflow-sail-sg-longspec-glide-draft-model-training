"""Main training loop for GLIDE draft model training with DeepSpeed.

Implements the complete training pipeline including dataset loading,
DeepSpeed initialization, the training loop with gradient accumulation,
checkpoint management, evaluation, and WandB logging.
"""

import datetime
import logging
import os
import shutil
import sys
from collections import OrderedDict
from typing import Dict, Tuple, Union

import deepspeed
import fairscale.nn.model_parallel.initialize as mpu
import hydra
import torch
import wandb
from deepspeed import comm as dist
from fairscale.nn.model_parallel.initialize import initialize_model_parallel
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm, trange
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from src.utils.dist_utils import (
    get_pipeline_parallel_rank,
    get_pipeline_parallel_world_size,
    prepare_distributed_sampler,
)
from src.utils.training_utils import (
    batch_to_device,
    get_last_checkpoint,
    load_and_cache_examples,
    note_best_checkpoint,
    organize_multiple_dataset,
    set_seed,
    set_seed_int,
)

logger = logging.getLogger(__name__)

torch.backends.cuda.matmul.allow_tf32 = True

GLOBAL_SEED = 1
GLOBAL_WORKER_ID = None


def get_zero_stage(cfg: DictConfig) -> int:
    """Extract the DeepSpeed ZeRO optimization stage from config.

    Args:
        cfg: DeepSpeed configuration section.

    Returns:
        ZeRO stage number (0, 1, 2, or 3).
    """
    if hasattr(cfg, "zero_optimization"):
        return int(getattr(cfg.zero_optimization, "stage", 0))
    return 0


def worker_init_fn(worker_id: int) -> None:
    """Initialize random seeds for data loader workers."""
    global GLOBAL_WORKER_ID
    GLOBAL_WORKER_ID = worker_id
    set_seed_int(GLOBAL_SEED + worker_id)


def extract_and_rename(state_dict: OrderedDict, prefix: str = "draft_model.") -> OrderedDict:
    """Extract draft model weights from a combined state dict.

    Filters keys starting with the given prefix, strips the prefix,
    and returns the extracted weights.

    Args:
        state_dict: Full model state dict.
        prefix: Key prefix identifying draft model parameters.

    Returns:
        OrderedDict with only draft model parameters (prefix stripped).
    """
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith(prefix):
            new_key = key[len(prefix):]
            new_state_dict[new_key] = value
    return new_state_dict


def save_model(
    model: Union[deepspeed.DeepSpeedEngine, deepspeed.PipelineEngine],
    cfg: DictConfig,
    output_dir: str,
    tokenizer: PreTrainedTokenizer = None,
    state_dict: Dict = None,
) -> None:
    """Save model checkpoint with draft weight extraction.

    Saves the full DeepSpeed checkpoint state and separately extracts
    the draft model weights (prefix ``"draft_model."``), saving them as
    ``draft_model_weights.pth`` for use in later training stages or inference.

    For ZeRO-3, consolidates the sharded 16-bit state dict before extraction.

    Args:
        model: DeepSpeed engine wrapping the GLIDE model.
        cfg: Training configuration.
        output_dir: Directory to save the checkpoint.
        tokenizer: Optional tokenizer to save alongside.
        state_dict: Optional pre-computed state dict.
    """
    unwrapped_model = model.module
    assert isinstance(unwrapped_model, PreTrainedModel)

    save_ds_state = getattr(cfg, "save_ds_state", True)
    zero_stage = get_zero_stage(cfg.ds_cfg)

    if not save_ds_state and zero_stage == 3:
        logger.warning("ZeRO-3 requires saving checkpoint states (model is sharded).")

    # Rotating checkpoint tags
    if not hasattr(save_model, "tag") or save_model.tag == "last_2ds":
        save_model.tag = "last_ds"
        save_model.hf_tag = "checkpoint-last"
    else:
        save_model.tag = "last_2ds"
        save_model.hf_tag = "checkpoint-2last"

    if save_ds_state:
        os.makedirs(f"{cfg.output_dir}/{save_model.tag}", exist_ok=True)
        model.save_checkpoint(cfg.output_dir, tag=save_model.tag)

    # Get full state dict
    if zero_stage == 3:
        state_dict = model._zero3_consolidated_16bit_state_dict()
    else:
        state_dict = model.module.state_dict()

    # Determine data-parallel rank
    if mpu.model_parallel_is_initialized():
        dp_rank = mpu.get_data_parallel_rank()
    else:
        dp_rank = dist.get_rank() if dist.is_initialized() else -1

    if dist.is_initialized() and dp_rank != 0:
        dist.barrier()

    if dp_rank in [-1, 0]:
        hf_output_dir = f"{cfg.output_dir}/{save_model.hf_tag}"
        os.makedirs(hf_output_dir, exist_ok=True)

        # Extract and save draft model weights
        draft_model_weights = extract_and_rename(state_dict, prefix="draft_model.")
        torch.save(draft_model_weights, os.path.join(hf_output_dir, "draft_model_weights.pth"))

        if tokenizer is not None:
            tokenizer.save_pretrained(hf_output_dir)

        OmegaConf.save(cfg, os.path.join(hf_output_dir, "training_config.yaml"))
        logger.info("Saving model checkpoint to %s", hf_output_dir)

        if dist.is_initialized():
            dist.barrier()


def forward_step(model, inputs: Dict[str, torch.Tensor]) -> Tuple[float, dict]:
    """Execute a single forward-backward-optimizer step.

    Args:
        model: DeepSpeed engine.
        inputs: Batch of input tensors.

    Returns:
        Tuple of (loss_value, model_outputs).
    """
    outputs = model(**inputs)
    if isinstance(outputs, tuple):
        loss = outputs[0]
    else:
        loss = outputs["loss"]
    model.backward(loss)
    model.step()
    return loss.item(), outputs


def train(cfg: DictConfig, model, tokenizer: PreTrainedTokenizer,
          continue_from_global_step: int = 0) -> Tuple[int, float]:
    """Main training loop.

    Handles multi-file dataset iteration, distributed data loading,
    gradient accumulation, periodic checkpointing, evaluation, and
    WandB metric logging.

    Args:
        cfg: Full Hydra training configuration.
        model: Initialized GLIDE model.
        tokenizer: HuggingFace tokenizer.
        continue_from_global_step: Step to resume from (0 = start fresh).

    Returns:
        Tuple of (global_step, average_training_loss).
    """
    # Initialize metrics writer on rank 0
    if cfg.local_rank in [-1, 0]:
        tb_helper = (
            hydra.utils.instantiate(cfg.summary_helper)
            if "summary_helper" in cfg and cfg.summary_helper
            else None
        )
    else:
        tb_helper = None

    cfg.train_batch_size = cfg.per_gpu_train_batch_size

    files, total_dataset_len = organize_multiple_dataset(cfg, tokenizer, _split="train")
    logger.warning("Rank %d has %d samples.", dist.get_rank(), total_dataset_len)

    if getattr(cfg, "do_preprocess", False):
        return 0, 0.0

    # Compute training schedule
    dp_degree = cfg.dp_size
    actual_batch_size = cfg.train_batch_size * cfg.gradient_accumulation_steps * dp_degree
    if cfg.max_steps > 0:
        t_total = cfg.max_steps
        cfg.num_train_epochs = cfg.max_steps // (total_dataset_len // actual_batch_size) + 1
    else:
        t_total = total_dataset_len // actual_batch_size * cfg.num_train_epochs

    num_warmup_steps = (
        int(t_total * cfg.warmup_proportion) if cfg.warmup_proportion else cfg.warmup_steps
    )

    # Configure DeepSpeed scheduler
    ds_config = cfg.ds_cfg
    if "total_num_steps" in ds_config.scheduler.params:
        ds_config.scheduler.params.total_num_steps = t_total
    ds_config.scheduler.params.warmup_num_steps = num_warmup_steps
    ds_config = OmegaConf.to_container(ds_config, resolve=True)

    optimizer = (
        hydra.utils.instantiate(cfg.optimizer, model)
        if getattr(cfg, "optimizer", None)
        else None
    )

    # Initialize DeepSpeed engine
    model, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config,
        mpu=mpu if mpu.model_parallel_is_initialized() else None,
        optimizer=optimizer,
    )
    logger.info(optimizer.optimizer)

    unwrapped_model = model.module
    assert isinstance(unwrapped_model, PreTrainedModel)

    # Log training parameters
    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", total_dataset_len)
    logger.info("  Num Epochs = %d", cfg.num_train_epochs)
    logger.info("  Batch size per GPU = %d", cfg.per_gpu_train_batch_size)
    logger.info("  Total batch size = %d", actual_batch_size)
    logger.info("  Gradient Accumulation steps = %d", cfg.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %d", t_total)
    logger.info("  Warmup steps = %d", num_warmup_steps)

    # Resume from checkpoint if available
    save_tag = "last_ds"
    save_tag_buffer = "last_2ds"
    if continue_from_global_step > 0:
        logger.info("Resuming from global step %d...", continue_from_global_step)
        model.load_checkpoint(cfg.output_dir)
    elif os.path.exists(os.path.join(cfg.output_dir, save_tag)) or \
         os.path.exists(os.path.join(cfg.output_dir, save_tag_buffer)):
        try:
            model.load_checkpoint(os.path.join(cfg.output_dir, save_tag))
        except RuntimeError:
            model.load_checkpoint(os.path.join(cfg.output_dir, save_tag_buffer))

    # Initialize WandB
    if cfg.local_rank in [-1, 0]:
        wandb.init(
            project=getattr(cfg, "wandb_project", "wandb_project"),
            name=cfg.exp_name,
            notes=cfg.exp_notes,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        wandb.define_metric(
            cfg.prediction_cfg.metric,
            summary=("max" if cfg.prediction_cfg.measure > 0 else "min"),
        )

    global_step = 0
    tr_loss, logging_loss = 0.0, 0.0
    set_seed(cfg)

    train_iterator = trange(
        int(cfg.num_train_epochs), desc="Epoch",
        disable=cfg.local_rank not in [-1, 0],
    )

    for epoch in train_iterator:
        for _file in files:
            sub_train_dataset = load_and_cache_examples(cfg, tokenizer, _split="train", _file=_file)

            if cfg.local_rank == -1:
                sub_train_sampler = (
                    RandomSampler(sub_train_dataset)
                    if getattr(cfg, "shuffle_dataset", True)
                    else SequentialSampler(sub_train_dataset)
                )
            else:
                sub_train_sampler = prepare_distributed_sampler(
                    sub_train_dataset, cfg.seed, getattr(cfg, "shuffle_dataset", True),
                )

            sub_train_collator = (
                hydra.utils.instantiate(cfg.collator)
                if "collator" in cfg and cfg.collator
                else None
            )
            sub_train_dataloader = DataLoader(
                dataset=sub_train_dataset,
                sampler=sub_train_sampler,
                batch_size=cfg.train_batch_size,
                collate_fn=sub_train_collator,
                num_workers=cfg.num_workers,
                pin_memory=True,
                drop_last=True,
                prefetch_factor=cfg.prefetch_factor,
            )

            epoch_iterator = tqdm(
                sub_train_dataloader, desc="Iteration",
                disable=cfg.local_rank not in [-1, 0], dynamic_ncols=True,
            )
            if cfg.local_rank != -1:
                sub_train_dataloader.sampler.set_epoch(epoch)

            if dist.is_initialized():
                dist.barrier()

            for step, batch in enumerate(epoch_iterator):
                if global_step < continue_from_global_step:
                    if (step + 1) % cfg.gradient_accumulation_steps == 0:
                        global_step += 1
                    continue

                batch = batch_to_device(batch, cfg.device)
                model.train()

                loss, outputs = forward_step(model, batch)
                loss /= cfg.gradient_accumulation_steps

                if tb_helper is not None:
                    tb_helper.update(last_batch=batch, last_outputs=outputs)

                tr_loss += loss

                if (step + 1) % cfg.gradient_accumulation_steps == 0:
                    global_step += 1
                    log_metrics = {}

                    if cfg.local_rank in [-1, 0]:
                        log_metrics["lr"] = scheduler.get_lr()[0]
                        log_metrics["loss"] = tr_loss - logging_loss
                        logging_loss = tr_loss

                        if tb_helper is not None:
                            log_metrics.update(tb_helper(clear=True))

                    # Save checkpoint
                    if cfg.save_steps > 0 and global_step % cfg.save_steps == 0:
                        ckpt_dir = os.path.join(cfg.output_dir, f"checkpoint-{global_step}")
                        if cfg.local_rank in [-1, 0] and not os.path.exists(ckpt_dir):
                            os.makedirs(ckpt_dir, exist_ok=True)
                        save_model(model, cfg, ckpt_dir, tokenizer)

                    # Evaluation
                    if (cfg.evaluate_during_training and cfg.eval_steps > 0
                            and global_step % cfg.eval_steps == 0):
                        if cfg.ddp_eval or cfg.local_rank in [-1, 0]:
                            from src.training.evaluator import evaluate
                            results = evaluate(cfg, model, tokenizer, prefix=str(global_step), _split="dev")
                            if cfg.local_rank in [-1, 0]:
                                for key, value in results.items():
                                    log_metrics[f"eval/{key}"] = value
                            sub_path = os.path.join(cfg.output_dir, f"checkpoint-{global_step}")
                            flag = note_best_checkpoint(cfg, results, sub_path)
                            if cfg.save_best and flag:
                                save_model(model, cfg, cfg.output_dir, tokenizer)

                    if len(log_metrics) > 0 and cfg.local_rank in [-1, 0]:
                        wandb.log(log_metrics, step=global_step)
                        if global_step % cfg.logging_steps == 0:
                            logger.info(log_metrics)

                    del batch
                    del log_metrics

                if 0 < cfg.max_steps < global_step:
                    epoch_iterator.close()
                    break

            if 0 < cfg.max_steps < global_step:
                train_iterator.close()
                break

        if 0 < cfg.max_steps < global_step:
            break

    # Clean up DeepSpeed checkpoint storage
    if mpu.model_parallel_is_initialized():
        dp_rank = mpu.get_data_parallel_rank()
    else:
        dp_rank = dist.get_rank() if dist.is_initialized() else -1

    if dp_rank in [-1, 0]:
        for tag in [save_tag, save_tag_buffer]:
            tag_path = os.path.join(cfg.output_dir, tag)
            if os.path.exists(tag_path):
                shutil.rmtree(tag_path)

    return global_step, tr_loss / global_step
