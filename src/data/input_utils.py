"""I/O utilities for reading data files and composing templates.

Provides read functions (JSON, JSONL, HuggingFace datasets) and template
composition utilities used by the dataset classes.
"""

import json
from typing import Dict

from datasets import load_dataset


def read_text(file_path: str) -> str:
    """Read a text file and return its contents."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def json_read_fn():
    """Return a callable that reads a JSON file into a Python object."""

    def func(file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    return func


def hf_datasets_load_fn(**kwargs):
    """Return a callable that loads a HuggingFace dataset.

    Args:
        **kwargs: Additional keyword arguments passed to ``load_dataset``.
    """

    def func(file_path: str):
        return load_dataset(file_path, **kwargs)

    return func


def jsonl_read_fn():
    """Return a callable that reads a JSONL (line-delimited JSON) file."""

    def func(file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    return func


def compose_message(system_prompt: str = ""):
    """Return a callable that wraps text into a chat-style message list.

    Args:
        system_prompt: Optional system prompt prepended to the messages.
    """

    def compose_fn(text: str):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": text})
        return messages

    return compose_fn


def recompose_template(units: Dict[str, str], compositions: Dict[str, str]) -> Dict[str, str]:
    """Build template strings by substituting unit values into composition patterns.

    Args:
        units: Named string fragments (e.g. chat_prefix, pos, chat_suffix).
        compositions: Format strings referencing unit names.

    Returns:
        Dictionary mapping composition keys to fully resolved template strings.
    """
    templates = {}
    for k, v in compositions.items():
        templates[k] = v.format(**units)
    return templates


def compose_template(units: Dict[str, str], composition: str) -> str:
    """Apply a single composition pattern using the given units.

    Args:
        units: Named string fragments.
        composition: A format string referencing unit names.

    Returns:
        The fully resolved template string.
    """
    return composition.format(**units)
