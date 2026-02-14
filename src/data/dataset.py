"""Dataset classes for GLIDE training data loading.

Provides flexible dataset implementations that support template-based text
formatting, configurable aligners for data preprocessing, key-value mapping,
and distributed data splitting.
"""

import json
import logging
import os.path
from copy import deepcopy
from typing import List, Dict, Callable, Optional

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from src.data.input_aligner import empty_aligner
from src.data.input_utils import json_read_fn

logger = logging.getLogger(__name__)


class MultiMappingDataset(Dataset):
    """Flexible template-based dataset with key-value mapping support.

    Reads data from a file using a configurable read function, applies an
    aligner for preprocessing, formats fields via template strings, and
    optionally remaps output keys.

    Args:
        file_path: Path to the data file.
        tokenizer: HuggingFace tokenizer instance.
        template: Dict mapping output field names to format strings.
        aligner: Callable to preprocess loaded data records.
        instruction: Optional instruction text added to each record.
        few_shot_prompt: Optional few-shot prompt text.
        flush_file: Path to a file tracking already-processed records.
        split_size: Number of data splits for distributed loading.
        split_id: Index of this split (0-indexed).
        index_field: Field name used as the record identifier.
        max_data_num: Maximum number of records to use (-1 for all).
        read_fn: Callable that reads the data file.
        kv_mapping: Optional dict mapping source keys to output keys.
    """

    def __init__(
        self,
        file_path: str,
        tokenizer: PreTrainedTokenizer,
        template: Optional[Dict[str, str]] = None,
        aligner: Callable = empty_aligner,
        instruction: str = "",
        few_shot_prompt: str = "",
        api_based: bool = False,
        service_based: bool = False,
        service_processor: Optional[Callable] = None,
        flush_file: Optional[str] = None,
        split_size: int = -1,
        split_id: int = 0,
        index_field: str = "id",
        max_data_num: int = -1,
        read_fn: Callable = json_read_fn,
        kv_mapping: Optional[Dict[str, str]] = None,
    ):
        self.tokenizer = tokenizer
        self.template = template
        self.instruction = instruction
        self.few_shot_prompt = few_shot_prompt
        self.api_based = api_based
        self.service_based = service_based
        self.service_processor = service_processor
        self.flush_file = flush_file
        self.split_size = split_size
        self.split_id = split_id
        self.index_field = index_field
        self.max_data_num = max_data_num
        self.kv_mapping = kv_mapping

        data = read_fn(file_path)
        self.data: List[Dict] = aligner(data)

        for item in self.data:
            if self.instruction:
                item["instruction"] = self.instruction
            if self.few_shot_prompt:
                item["few_shot_prompt"] = self.few_shot_prompt

        # Filter already-processed records
        flushed_data = set()
        if flush_file is not None and os.path.exists(flush_file):
            with open(flush_file, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    if "response" in item and item["response"]:
                        flushed_data.add(item["id"])
            logger.info("Loaded flushed data: %d from %s", len(flushed_data), flush_file)

        self.data = [
            item for item in self.data
            if item[self.index_field] not in flushed_data
            and str(item[self.index_field]) not in flushed_data
        ]

        if split_size > 0:
            batch_size = (len(self.data) + split_size - 1) // split_size
            self.data = self.data[split_id * batch_size: (split_id + 1) * batch_size]

    def __len__(self) -> int:
        if self.max_data_num > 0:
            return min(self.max_data_num, len(self.data))
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]

        if self.template is None:
            inputs = deepcopy(item)
        else:
            inputs = {}
            for k, v in self.template.items():
                item[k] = v.format(**item)
                inputs[k] = item[k]
        inputs["meta_data"] = item

        if not self.kv_mapping:
            return inputs

        res = {v: item[k] for k, v in self.kv_mapping.items()}
        res["meta_data"] = item
        return res
