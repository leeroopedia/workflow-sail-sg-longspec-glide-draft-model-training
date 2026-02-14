"""Logging and metrics tracking utilities.

Provides a WandB-compatible metrics writer that accumulates and averages
training metrics across gradient accumulation steps.
"""

import logging
from typing import Any, Dict, Tuple, Union

from torch import Tensor

logger = logging.getLogger(__name__)


class WandbWriter:
    """Accumulate and average metrics for Weights & Biases logging.

    Tracks batch-level and output-level metrics across gradient accumulation
    steps, then returns averaged values for logging at each optimizer step.

    Args:
        batch_index_or_keys: Dict mapping metric names to batch dict keys.
        outputs_index_or_keys: Dict mapping metric names to output dict keys.
    """

    def __init__(
        self,
        batch_index_or_keys: Dict[str, Union[int, str]] = None,
        outputs_index_or_keys: Dict[str, Union[int, str]] = None,
    ):
        self.batch_index_or_keys = batch_index_or_keys
        self.outputs_index_or_keys = outputs_index_or_keys
        self.logs: Dict[str, float] = {}
        self.logs_accumulation: Dict[str, int] = {}

        logger.info("WandbWriter configured:")
        logger.info("  batch keys: %s", self.batch_index_or_keys)
        logger.info("  output keys: %s", self.outputs_index_or_keys)

    def update(
        self,
        last_batch: Union[Dict, Tuple] = None,
        last_outputs: Union[Dict, Tuple] = None,
    ) -> None:
        """Accumulate metrics from a single forward step.

        Args:
            last_batch: Current training batch (dict or tuple).
            last_outputs: Model outputs (dict or tuple).
        """
        for source, keys in [
            (last_batch, self.batch_index_or_keys),
            (last_outputs, self.outputs_index_or_keys),
        ]:
            if source is not None and keys is not None:
                for name, k in keys.items():
                    if source[k] is not None:
                        scalar = source[k].item() if isinstance(source[k], Tensor) else source[k]
                        if name not in self.logs:
                            self.logs[name] = scalar
                            self.logs_accumulation[name] = 1
                        else:
                            self.logs[name] += scalar
                            self.logs_accumulation[name] += 1

    def __call__(self, clear: bool = True) -> Dict[str, Any]:
        """Return averaged metrics and optionally clear accumulators.

        Args:
            clear: Whether to reset the accumulators after returning.

        Returns:
            Dictionary of averaged metric values.
        """
        logs = {k: v / self.logs_accumulation[k] for k, v in self.logs.items()}
        if clear:
            self.logs = {}
            self.logs_accumulation = {}
        return logs
