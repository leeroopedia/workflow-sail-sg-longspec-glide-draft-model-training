"""Evaluation pipeline for GLIDE draft model training.

Provides a default evaluation loop that runs inference on a validation
set and collects metrics via a configurable post-processor.
"""

import logging
from typing import Dict

import hydra
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, SequentialSampler
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from src.utils.dist_utils import prepare_distributed_sampler
from src.utils.training_utils import batch_to_device, load_and_cache_examples

logger = logging.getLogger(__name__)


class DefaultForwardFn:
    """Default forward function for evaluation that passes inputs to the model."""

    def __call__(self, model, batch):
        with torch.no_grad():
            outputs = model(**batch)
        return outputs


class SFTLossOnlyPostProcessor:
    """Post-processor that accumulates and averages SFT loss during evaluation."""

    def __init__(self):
        self.total_loss = 0.0
        self.total_count = 0

    def __call__(self, outputs, batch):
        if isinstance(outputs, tuple):
            loss = outputs[0]
        else:
            loss = outputs["loss"]
        self.total_loss += loss.item()
        self.total_count += 1

    def get_results(self) -> Dict[str, float]:
        """Return averaged metrics."""
        if self.total_count == 0:
            return {"loss": 0.0}
        return {"loss": self.total_loss / self.total_count}


def evaluate(
    cfg: DictConfig,
    model,
    tokenizer: PreTrainedTokenizer,
    prefix: str = "",
    _split: str = "dev",
) -> Dict[str, float]:
    """Run evaluation on a data split and return metrics.

    Args:
        cfg: Training configuration.
        model: The GLIDE model (DeepSpeed engine or unwrapped).
        tokenizer: HuggingFace tokenizer.
        prefix: Prefix for logging (e.g. current step number).
        _split: Data split to evaluate on.

    Returns:
        Dictionary of evaluation metrics.
    """
    eval_dataset = load_and_cache_examples(cfg, tokenizer, _split=_split)

    if cfg.local_rank == -1:
        eval_sampler = SequentialSampler(eval_dataset)
    else:
        eval_sampler = prepare_distributed_sampler(eval_dataset, shuffle=False)

    eval_collator = (
        hydra.utils.instantiate(cfg.collator) if "collator" in cfg and cfg.collator else None
    )
    eval_dataloader = DataLoader(
        dataset=eval_dataset,
        sampler=eval_sampler,
        batch_size=cfg.per_gpu_eval_batch_size,
        collate_fn=eval_collator,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    eval_forward_fn = (
        hydra.utils.instantiate(cfg.eval_forward_fn)
        if "eval_forward_fn" in cfg and cfg.eval_forward_fn
        else DefaultForwardFn()
    )
    post_processor = (
        hydra.utils.instantiate(cfg.post_process)
        if "post_process" in cfg and cfg.post_process
        else SFTLossOnlyPostProcessor()
    )

    logger.info("***** Running evaluation [%s] *****", prefix)
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", cfg.per_gpu_eval_batch_size)

    model.eval()
    for batch in tqdm(eval_dataloader, desc="Evaluating", disable=cfg.local_rank not in [-1, 0]):
        batch = batch_to_device(batch, cfg.device)
        outputs = eval_forward_fn(model, batch)
        post_processor(outputs, batch)

    results = post_processor.get_results()
    logger.info("Evaluation results [%s]: %s", prefix, results)
    return results
