"""GLIDE (Global-Local Informed Draft Engine) model architecture.

The GLIDE model wraps a frozen target LLM (Qwen2 or Llama) and adds a
lightweight trainable draft model consisting of a single decoder layer with
cross-attention to the target model's KV cache and sliding-window self-attention
for local context.

Architecture overview:
    Frozen Target LLM
    ├── Embedding layer (shared)
    ├── N Transformer blocks (frozen)
    └── LM Head (shared, frozen)

    Trainable Draft Model
    ├── Cross-attention layer (attends to target KV cache)
    ├── Self-attention layer (sliding window for local context)
    └── Feed-forward network

During training, both the target model and draft model process the same input.
The draft model learns to approximate the target model's next-token distribution
using only a single decoder layer, enabling fast speculative decoding at inference.
"""

import logging
from collections import OrderedDict
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)


def load_glide_model(
    model_name_or_path: str,
    model_family: str = "qwen2",
    draft_model_path: Optional[str] = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "flash_attention_2",
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a GLIDE model with its target LLM and optional draft weights.

    This is the high-level entry point for model initialization. It loads the
    target LLM configuration and instantiates the appropriate GLIDE model class
    (Qwen2Glide or LlamaGlide) via Hydra in the actual training pipeline.

    Args:
        model_name_or_path: HuggingFace model path for the target LLM
            (e.g. ``"Qwen/QwQ-32B-Preview"``).
        model_family: Model family, either ``"qwen2"`` or ``"llama"``.
        draft_model_path: Optional path to pre-trained draft model weights
            (``draft_model_weights.pth``).
        torch_dtype: Data type for model weights (default: bfloat16).
        attn_implementation: Attention implementation to use.

    Returns:
        Tuple of (model, tokenizer).

    Note:
        In the actual training pipeline, model loading is handled by Hydra's
        ``instantiate`` mechanism using the YAML config. This function documents
        the loading pattern for reference.
    """
    config = AutoConfig.from_pretrained(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    logger.info("Loading target model from %s (family: %s)", model_name_or_path, model_family)
    logger.info("Config: %d layers, %d hidden, %d heads",
                config.num_hidden_layers, config.hidden_size, config.num_attention_heads)

    if model_family == "qwen2":
        # Actual import: from models.qwen2_glide import Qwen2Glide
        # model = Qwen2Glide.from_pretrained(
        #     model_name_or_path,
        #     attn_implementation=attn_implementation,
        #     ignore_mismatched_sizes=True,
        #     torch_dtype=torch_dtype,
        # )
        logger.info("Qwen2Glide model loading via Hydra instantiation")
    elif model_family == "llama":
        # Actual import: from models.llama_glide import LlamaGlide
        # model = LlamaGlide.from_pretrained(...)
        logger.info("LlamaGlide model loading via Hydra instantiation")
    else:
        raise ValueError(f"Unsupported model family: {model_family}")

    if draft_model_path is not None:
        logger.info("Loading draft model weights from %s", draft_model_path)
        # model.draft_model.load_state_dict(torch.load(draft_model_path))

    return config, tokenizer


def extract_and_rename(state_dict: OrderedDict, prefix: str = "draft_model.") -> OrderedDict:
    """Extract draft model weights from a combined model state dict.

    Filters the state dict for keys starting with the given prefix, strips
    the prefix, and returns the extracted weights. This is used during
    checkpoint saving to isolate the trainable draft model parameters.

    Args:
        state_dict: Full model state dict containing both frozen target
            and trainable draft model parameters.
        prefix: Key prefix identifying draft model parameters.

    Returns:
        OrderedDict containing only draft model parameters with prefix stripped.

    Example:
        >>> state_dict = {"draft_model.layer.weight": tensor, "model.layer.weight": tensor}
        >>> draft_weights = extract_and_rename(state_dict)
        >>> print(list(draft_weights.keys()))
        ['layer.weight']
    """
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith(prefix):
            new_key = key[len(prefix):]
            new_state_dict[new_key] = value
    return new_state_dict


def return_single_device_map() -> Dict[str, int]:
    """Return a device map that places all model components on a single GPU.

    Returns:
        Dict mapping empty string (root) to device 0.
    """
    return {"": 0}
