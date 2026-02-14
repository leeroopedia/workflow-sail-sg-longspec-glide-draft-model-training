"""Data transformation aligners for preprocessing raw data records.

Each aligner is a factory function that returns a callable transforming a list
of data dictionaries. Aligners handle tasks like adding sequential IDs,
extracting fields, flattening nested structures, and formatting options.
"""

import copy
import logging
from typing import Dict, List, Callable, Union

logger = logging.getLogger(__name__)


def empty_aligner(data: List[Dict]) -> List[Dict]:
    """Pass-through aligner that returns data unchanged."""
    return data


def add_id_aligner(id_field: str = "id"):
    """Return an aligner that adds sequential integer IDs to each record.

    Args:
        id_field: The field name to store the ID in.
    """

    def func(data: List[Dict]) -> List[Dict]:
        for i, item in enumerate(data):
            item[id_field] = i
        return data

    return func


def concat_aligner(aligners: List[Callable]):
    """Return an aligner that chains multiple aligners in sequence.

    Args:
        aligners: List of aligner callables to apply in order.
    """

    def func(data: List[Dict]) -> List[Dict]:
        for aligner in aligners:
            data = aligner(data)
        return data

    return func


def flat_aligner(input_index_field: str, extract_field: Union[str, List[str]], mode: str = "single"):
    """Return an aligner that flattens list-valued fields into separate samples.

    Args:
        input_index_field: Field used as the base ID for new records.
        extract_field: Field name(s) containing lists to flatten.
        mode: ``"single"`` to take only the first element, ``"all"`` for all.
    """
    if isinstance(extract_field, str):
        extract_field = [extract_field]

    def func(data: List[Dict]) -> List[Dict]:
        outputs = []
        for item in data:
            item_id = item[input_index_field]
            if any(item[_field] in [None, "", []] for _field in extract_field):
                continue

            num = len(item[extract_field[0]])
            for _field in extract_field[1:]:
                assert len(item[_field]) == num, f"Length mismatch: {item[_field]}"

            for i in range(num):
                new_item = copy.deepcopy(item)
                if any(item[_field][i] in [None, "", []] for _field in extract_field):
                    continue
                for _field in extract_field:
                    new_item[_field] = item[_field][i]
                new_item[input_index_field] = f"{item_id}_{i}"
                outputs.append(new_item)
                if mode == "single":
                    break
        return outputs

    return func


def sharegpt_aligner(id_field: str = "id"):
    """Return an aligner that normalizes ShareGPT conversation format.

    Converts ``{"from": "gpt"/"human", "value": ...}`` turns into
    ``{"role": "assistant"/"user", "content": ...}`` format.

    Args:
        id_field: Field name to store sequential IDs.
    """

    def func(data: List[Dict]) -> List[Dict]:
        conversations = []
        for i, source in enumerate(data):
            if source["conversations"] and source["conversations"][0]["from"] == "gpt":
                source["conversations"] = source["conversations"][1:]
            new_source = []
            for item in source["conversations"]:
                role = "assistant" if item["from"] == "gpt" else "user"
                content = item["value"]
                new_source.append({"role": role, "content": content})
            if len(new_source) > 0:
                conversations.append({
                    id_field: i,
                    "conversations": new_source,
                })
        return conversations

    return func
