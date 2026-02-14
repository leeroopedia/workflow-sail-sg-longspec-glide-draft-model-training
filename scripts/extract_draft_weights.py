#!/usr/bin/env python3
"""
Extract Draft Model Weights from a GLIDE Checkpoint

Extracts the trainable draft model parameters from a combined GLIDE model
checkpoint. This is useful for:
  - Extracting weights from a DeepSpeed checkpoint manually
  - Preparing draft weights for the next training stage
  - Packaging draft weights for distribution (e.g. HuggingFace Hub)

Usage:
    python scripts/extract_draft_weights.py \
        --checkpoint_dir checkpoints/stage1/checkpoint-last \
        --output_path draft_model_weights.pth

    python scripts/extract_draft_weights.py \
        --checkpoint_dir checkpoints/stage1/checkpoint-last \
        --output_path draft_model_weights.pth \
        --prefix "draft_model."
"""

import argparse
import logging
import os
from collections import OrderedDict
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def extract_and_rename(state_dict: OrderedDict, prefix: str = "draft_model.") -> OrderedDict:
    """Extract draft model weights from combined state dict.

    Args:
        state_dict: Full model state dict.
        prefix: Key prefix identifying draft model parameters.

    Returns:
        OrderedDict containing only draft model parameters with prefix stripped.
    """
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith(prefix):
            new_key = key[len(prefix):]
            new_state_dict[new_key] = value
    return new_state_dict


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint_dir", type=str, required=True,
        help="Path to the checkpoint directory or .pth/.bin file",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Output path for the extracted draft model weights (.pth)",
    )
    parser.add_argument(
        "--prefix", type=str, default="draft_model.",
        help="Key prefix identifying draft model parameters (default: 'draft_model.')",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint_dir)

    # Load state dict
    if checkpoint_path.is_file():
        logger.info("Loading state dict from file: %s", checkpoint_path)
        state_dict = torch.load(str(checkpoint_path), map_location="cpu")
    elif checkpoint_path.is_dir():
        # Look for common checkpoint file patterns
        candidates = [
            checkpoint_path / "pytorch_model.bin",
            checkpoint_path / "model.safetensors",
            checkpoint_path / "mp_rank_00_model_states.pt",
        ]
        found = None
        for candidate in candidates:
            if candidate.exists():
                found = candidate
                break

        if found is None:
            # Try glob for DeepSpeed checkpoints
            ds_files = list(checkpoint_path.glob("**/mp_rank_*_model_states.pt"))
            if ds_files:
                found = ds_files[0]

        if found is None:
            logger.error("No checkpoint file found in %s", checkpoint_path)
            logger.error("Looked for: %s", [str(c) for c in candidates])
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")

        logger.info("Loading state dict from: %s", found)
        state_dict = torch.load(str(found), map_location="cpu")

        # Handle DeepSpeed checkpoint format
        if "module" in state_dict:
            state_dict = state_dict["module"]
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    # Extract draft model weights
    logger.info("Total keys in state dict: %d", len(state_dict))
    draft_weights = extract_and_rename(state_dict, prefix=args.prefix)
    logger.info("Extracted %d draft model parameters (prefix: '%s')", len(draft_weights), args.prefix)

    if len(draft_weights) == 0:
        logger.warning("No keys found with prefix '%s'. Available prefixes:", args.prefix)
        prefixes = set()
        for key in state_dict.keys():
            parts = key.split(".")
            if len(parts) > 1:
                prefixes.add(parts[0] + ".")
        for p in sorted(prefixes):
            count = sum(1 for k in state_dict if k.startswith(p))
            logger.warning("  %s (%d keys)", p, count)
        return

    # Log parameter statistics
    total_params = sum(p.numel() for p in draft_weights.values())
    logger.info("Draft model total parameters: %s (%.2f M)", f"{total_params:,}", total_params / 1e6)

    # Save
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(draft_weights, str(output_path))
    logger.info("Saved draft model weights to: %s", output_path)

    # Summary
    logger.info("--- Extracted Parameter Groups ---")
    param_groups = {}
    for key in draft_weights:
        group = key.split(".")[0] if "." in key else key
        if group not in param_groups:
            param_groups[group] = 0
        param_groups[group] += draft_weights[key].numel()
    for group, count in sorted(param_groups.items()):
        logger.info("  %s: %s params", group, f"{count:,}")


if __name__ == "__main__":
    main()
