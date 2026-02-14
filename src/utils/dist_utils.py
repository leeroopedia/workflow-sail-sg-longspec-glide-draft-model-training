"""Distributed training utilities for multi-GPU and multi-node setups.

Provides initialization functions for PyTorch DDP and SLURM-based distributed
training, along with helpers for distributed sampling and logging.
"""

import datetime
import logging
import os

import fairscale.nn.model_parallel.initialize as mpu
import torch
import torch.distributed as dist
from fairscale.nn.model_parallel.initialize import get_pipeline_parallel_group
from omegaconf import DictConfig
from torch.utils.data.distributed import DistributedSampler

logger = logging.getLogger(__name__)


def vanilla_torch_dist(cfg: DictConfig, backend: str = "nccl") -> None:
    """Initialize standard PyTorch distributed training.

    Sets up the distributed process group using the specified backend
    and configures device placement based on local rank.

    Args:
        cfg: Configuration with ``local_rank`` and ``no_cuda`` fields.
        backend: Communication backend (default: ``"nccl"``).
    """
    if "LOCAL_RANK" in os.environ and os.environ["LOCAL_RANK"] not in [-1, "-1"]:
        cfg.local_rank = int(os.environ["LOCAL_RANK"])

    if cfg.local_rank == -1 or cfg.no_cuda:
        device = str(torch.device("cuda" if torch.cuda.is_available() and not cfg.no_cuda else "cpu"))
        cfg.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(cfg.local_rank)
        device = str(torch.device("cuda", cfg.local_rank))
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=7200))
        cfg.n_gpu = 1
        cfg.world_size = dist.get_world_size()
    cfg.device = device


def print_rank_0(msg: str, rank: int = 0) -> None:
    """Print a message only on rank 0."""
    if rank <= 0:
        print(msg)


def get_pipeline_parallel_world_size() -> int:
    """Return the world size for the pipeline parallel group."""
    return torch.distributed.get_world_size(group=get_pipeline_parallel_group())


def get_pipeline_parallel_rank() -> int:
    """Return the rank within the pipeline parallel group."""
    return torch.distributed.get_rank(group=get_pipeline_parallel_group())


def prepare_distributed_sampler(
    dataset: torch.utils.data.Dataset,
    random_seed: int = 42,
    shuffle: bool = True,
) -> DistributedSampler:
    """Create a distributed sampler with model/data parallelism support.

    If model parallelism is initialized (via fairscale), creates a sampler
    scoped to the data-parallel group. Otherwise, uses the default world.

    Args:
        dataset: The dataset to sample from.
        random_seed: Random seed for shuffling.
        shuffle: Whether to shuffle the dataset.

    Returns:
        A ``DistributedSampler`` configured for the current parallel topology.
    """
    if mpu.model_parallel_is_initialized():
        sampler = DistributedSampler(
            dataset,
            shuffle=shuffle,
            num_replicas=mpu.get_data_parallel_world_size(),
            rank=mpu.get_data_parallel_rank(),
            seed=random_seed,
        )
    else:
        sampler = DistributedSampler(dataset, shuffle=shuffle)

    logger.info("Distributed Shuffling: %s", shuffle)
    return sampler
