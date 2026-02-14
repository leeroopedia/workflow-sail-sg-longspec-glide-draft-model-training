"""Core training utilities for seed management, data loading, and optimization.

Provides functions for reproducible training setup, distributed data loading,
optimizer initialization, and learning rate scheduling.
"""

import glob
import logging
import os
import random
import re
from typing import Dict, List

import hydra
import numpy as np
import omegaconf
import torch
import torch.distributed as dist
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def set_seed(args: DictConfig) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        args: Config containing ``seed`` and ``n_gpu`` fields.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def set_seed_int(seed: int) -> None:
    """Set random seeds using an integer value.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rank() -> int:
    """Get the current process rank, or -1 if not in distributed mode."""
    if dist.is_initialized():
        return dist.get_rank()
    return -1


def return_torch_dtype(dtype: str) -> torch.dtype:
    """Convert a string dtype name to the corresponding torch dtype.

    Args:
        dtype: One of ``"float16"``, ``"bfloat16"``, ``"float32"``, ``"int8"``.

    Returns:
        The corresponding ``torch.dtype``.
    """
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int8": torch.int8,
    }
    return dtype_map.get(dtype, dtype)


def batch_to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    """Move a batch of tensors to the specified device.

    Removes ``meta_data`` and ``index`` keys before transferring.

    Args:
        batch: Dictionary of tensors and metadata.
        device: Target device string (e.g. ``"cuda:0"``).

    Returns:
        Dictionary with tensors moved to the target device.
    """
    batch.pop("meta_data", None)
    batch.pop("index", None)

    batch_on_device = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch_on_device[k] = v.to(device)
        else:
            batch_on_device[k] = v
    return batch_on_device


def initialize_dataset(cfg: DictConfig, file_path: str, tokenizer: PreTrainedTokenizer):
    """Recursively instantiate dataset(s) from a Hydra config.

    If the config contains a ``_target_`` key, instantiates a single dataset.
    Otherwise, concatenates datasets from all sub-configs.

    Args:
        cfg: Dataset configuration (Hydra-compatible).
        file_path: Path to the data file.
        tokenizer: HuggingFace tokenizer.

    Returns:
        A PyTorch Dataset instance.
    """
    if "_target_" in cfg:
        return hydra.utils.call(cfg, file_path=file_path, tokenizer=tokenizer)
    else:
        datasets = [initialize_dataset(cfg[key], file_path, tokenizer) for key in cfg.keys()]
        assert len(datasets)
        return ConcatDataset(datasets)


def load_and_cache_examples(cfg: DictConfig, tokenizer: PreTrainedTokenizer,
                            _split: str = "train", _file: str = None):
    """Load a dataset split with distributed barriers for coordination.

    Args:
        cfg: Training configuration.
        tokenizer: HuggingFace tokenizer.
        _split: Data split name (``"train"``, ``"dev"``, or ``"test"``).
        _file: Optional specific file path to load.

    Returns:
        A PyTorch Dataset instance.
    """
    if_barrier = False

    if _file is not None:
        input_file = _file
        if_barrier = True
    else:
        if _split == "train":
            input_file = cfg.train_file
            if_barrier = True
        elif _split == "dev":
            input_file = cfg.dev_file
            if cfg.ddp_eval and cfg.local_rank != -1:
                if_barrier = True
        elif _split == "test":
            input_file = cfg.test_file
            if cfg.ddp_eval and cfg.local_rank != -1:
                if_barrier = True
        else:
            raise RuntimeError(f"Unknown split: {_split}")

    if getattr(cfg, "dist_load_data_barrier", True) and if_barrier and cfg.local_rank not in [-1, 0]:
        dist.barrier()

    logger.info("Creating features from dataset file at %s", input_file)
    sub_config = f"read_tensor_{_split}"
    if sub_config in cfg:
        dataset = initialize_dataset(cfg[sub_config], file_path=input_file, tokenizer=tokenizer)
    else:
        dataset = initialize_dataset(cfg.read_tensor, file_path=input_file, tokenizer=tokenizer)

    if getattr(cfg, "dist_load_data_barrier", True) and if_barrier and cfg.local_rank == 0:
        dist.barrier()

    return dataset


def organize_multiple_dataset(cfg: DictConfig, tokenizer: PreTrainedTokenizer, _split: str = "train"):
    """Resolve and aggregate multiple training data files.

    Supports single files, glob patterns, lists, HuggingFace datasets, and
    Hydra-instantiated file resolvers. Computes total dataset length with
    distributed coordination.

    Args:
        cfg: Training configuration with ``train_file`` field.
        tokenizer: HuggingFace tokenizer.
        _split: Data split name.

    Returns:
        Tuple of (file_list, total_dataset_length).
    """
    if "_target_" in cfg.train_file:
        files = hydra.utils.instantiate(cfg.train_file)
    elif isinstance(cfg.train_file, omegaconf.ListConfig):
        files = list(cfg.train_file)
    elif cfg.train_file.startswith("hf:"):
        files = [cfg.train_file[3:]]
    elif cfg.train_file.startswith("list:"):
        files = [cfg.train_file[5:]]
    elif os.path.exists(cfg.train_file):
        files = [cfg.train_file]
    else:
        files = list(glob.glob(cfg.train_file))
    logger.info("Training files: %s", files)

    if getattr(cfg, "total_dataset_len", -1) > 0:
        total_dataset_len = cfg.total_dataset_len
    else:
        total_dataset_len = 0
        if dist.is_initialized() and dist.get_rank() != 0:
            dist.barrier()

        if not dist.is_initialized() or dist.get_rank() == 0:
            for _file in tqdm(files, total=len(files)):
                sub_train_dataset = load_and_cache_examples(cfg, tokenizer, _split="train", _file=_file)
                total_dataset_len += len(sub_train_dataset)
                del sub_train_dataset

            if dist.is_initialized():
                dist.barrier()

        if dist.is_initialized():
            if dist.get_rank() == 0:
                objects = [total_dataset_len for _ in range(dist.get_world_size())]
            else:
                objects = [None for _ in range(dist.get_world_size())]
            output_list = [None]
            dist.scatter_object_list(output_list, objects, src=0)
            if dist.get_rank() != 0:
                total_dataset_len = output_list[0]

            assert total_dataset_len > 0

    logger.warning("Rank %d has %d samples.", cfg.local_rank, total_dataset_len)
    cfg.total_dataset_len = total_dataset_len

    return files, total_dataset_len


PREFIX_CHECKPOINT_DIR = "checkpoint"
_re_checkpoint = re.compile(r"^" + PREFIX_CHECKPOINT_DIR + r"-(\d+)$")


def get_last_checkpoint(folder: str):
    """Find the latest checkpoint directory in the output folder.

    Args:
        folder: Directory containing checkpoint-N subdirectories.

    Returns:
        Path to the latest checkpoint, or None if no checkpoints found.
    """
    content = os.listdir(folder)
    checkpoints = [
        path for path in content
        if _re_checkpoint.search(path) is not None
        and os.path.isdir(os.path.join(folder, path))
    ]
    if len(checkpoints) == 0:
        return None
    return os.path.join(
        folder,
        max(checkpoints, key=lambda x: int(_re_checkpoint.search(x).groups()[0])),
    )


def note_best_checkpoint(cfg: DictConfig, results: Dict[str, float], sub_path: str) -> bool:
    """Track the best checkpoint based on the configured metric.

    Args:
        cfg: Config with ``prediction_cfg.metric``, ``measure``, and tracking fields.
        results: Evaluation results dictionary.
        sub_path: Path to the current checkpoint.

    Returns:
        True if this checkpoint is the new best, False otherwise.
    """
    metric = results[cfg.prediction_cfg.metric]
    if (not cfg.prediction_cfg.best_result) or (
            cfg.prediction_cfg.measure > 0 and metric > cfg.prediction_cfg.best_result) or (
            cfg.prediction_cfg.measure < 0 and metric < cfg.prediction_cfg.best_result):
        cfg.prediction_cfg.best_result = metric
        cfg.prediction_cfg.best_checkpoint = sub_path
        return True
    return False
