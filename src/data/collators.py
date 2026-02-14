"""Data collators for batching and tokenizing training samples.

Each collator handles a specific data format (DPO pairs, long-context documents,
chain-of-thought reasoning) and produces model-ready batches with input_ids,
labels, and attention masks.
"""

import logging
from typing import List, Dict

import torch
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class DPODataSFTCollator:
    """Collator for DPO-style data treated as supervised fine-tuning.

    Takes prompt/chosen pairs, tokenizes them, and creates labels with
    prompt tokens masked so the model only trains on response tokens.

    Args:
        tokenizer: HuggingFace tokenizer.
        max_seq_length: Maximum sequence length for truncation.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, max_seq_length: int):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        prompt = [item["prompt"] for item in batch]
        chosen = [item["chosen"] for item in batch]
        indices = [item["index"] for item in batch]

        encoded_prompts = self.tokenizer(
            prompt, padding="longest", truncation=True,
            max_length=self.max_seq_length, return_tensors="pt",
        )
        input_lens = torch.sum(encoded_prompts["attention_mask"], dim=-1)

        encoded_inputs = self.tokenizer(
            chosen, padding="longest", truncation=True,
            max_length=self.max_seq_length, return_tensors="pt",
        )
        if self.tokenizer.padding_side == "left":
            padding_len = torch.sum(1 - encoded_inputs["attention_mask"], dim=-1)
            input_lens = input_lens + padding_len

        labels = encoded_inputs["input_ids"].clone()
        prompt_mask = torch.arange(labels.size(1))[None, :] < input_lens[:, None]
        if prompt_mask.sum() == labels.numel():
            logger.warning("Prompt mask is all True. Indices: %s", indices)
            prompt_mask[0, -1] = False

        labels[prompt_mask] = self.tokenizer.pad_token_id

        encoded_inputs["labels"] = labels
        encoded_inputs["meta_data"] = {
            "index": indices,
            "prompt": prompt,
            "chosen": chosen,
            "response": chosen,
        }
        return encoded_inputs


class LongDataNoMaskSFTCollator:
    """Collator for long-context data without prompt masking.

    Handles multiple data sources (code, book, arxiv, tulu-v2) with
    source-specific formatting. Trains on both prompts and responses,
    supporting sequences up to 32k tokens.

    Args:
        tokenizer: HuggingFace tokenizer.
        max_seq_length: Maximum sequence length (e.g. 32768).
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, max_seq_length: int):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        indices = [item["index"] for item in batch]
        input_ids = torch.ones((len(batch), self.max_seq_length)).long().fill_(self.tokenizer.pad_token_id)
        labels = input_ids.clone()

        real_max_len = 0
        system_prompt = "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n"
        system_prompt_id = self.tokenizer(
            system_prompt, padding="longest", truncation=True,
            max_length=self.max_seq_length, return_tensors="pt",
        ).input_ids

        for idx, item in enumerate(batch):
            if item["source"] in ("code", "book"):
                encoded = self.tokenizer(
                    item["text"], padding="longest", truncation=True,
                    max_length=self.max_seq_length, return_tensors="pt",
                ).input_ids
                input_ids[idx] = encoded[0]
                labels[idx] = encoded[0]
                real_max_len = max(real_max_len, encoded.size(1))

            elif item["source"] == "arxiv":
                input_ids[idx, :system_prompt_id.size(1)] = system_prompt_id[0]
                content_len = system_prompt_id.size(1)

                articles = item["article"] if isinstance(item["article"], list) else [item["article"]]
                abstracts = item["abstract"] if isinstance(item["abstract"], list) else [item["abstract"]]

                for article, abstract in zip(articles, abstracts):
                    if content_len >= self.max_seq_length:
                        break
                    prompt_text = f"<|im_start|>user\nPlease summarize the following article: {article}<|im_end|>\n"
                    answer_text = f"<|im_start|>assistant\n{abstract}<|im_end|>\n"
                    text = prompt_text + answer_text
                    text_id = self.tokenizer(
                        text, padding="longest", truncation=True,
                        max_length=self.max_seq_length, return_tensors="pt",
                    ).input_ids
                    prev_len = content_len
                    content_len = min(prev_len + text_id.size(1), self.max_seq_length)
                    input_ids[idx, prev_len:content_len] = text_id[0, :content_len - prev_len]
                    labels[idx, prev_len:content_len] = text_id[0, :content_len - prev_len]
                    real_max_len = max(real_max_len, content_len)

            elif item["source"] == "tulu-v2":
                input_ids[idx, :system_prompt_id.size(1)] = system_prompt_id[0]
                content_len = system_prompt_id.size(1)
                for turn in item["conversation"]:
                    if content_len >= self.max_seq_length:
                        break
                    if turn["role"] == "user":
                        text = f"<|im_start|>user\n{turn['content']}<|im_end|>\n"
                    elif turn["role"] == "assistant":
                        text = f"<|im_start|>assistant\n{turn['content']}<|im_end|>\n"
                    else:
                        continue
                    text_id = self.tokenizer(
                        text, padding="longest", truncation=True,
                        max_length=self.max_seq_length, return_tensors="pt",
                    ).input_ids
                    prev_len = content_len
                    content_len = min(prev_len + text_id.size(1), self.max_seq_length)
                    input_ids[idx, prev_len:content_len] = text_id[0, :content_len - prev_len]
                    labels[idx, prev_len:content_len] = text_id[0, :content_len - prev_len]
                    real_max_len = max(real_max_len, content_len)
            else:
                raise ValueError(f"Unknown data source: {item['source']}")

        return {
            "input_ids": input_ids[:, :real_max_len],
            "labels": labels[:, :real_max_len],
            "meta_data": {"index": indices},
        }


class LongCoTDataSFTCollator:
    """Collator for long chain-of-thought reasoning data.

    Formats problem/reasoning pairs into chat-template format for training
    the draft model on extended reasoning traces.

    Args:
        tokenizer: HuggingFace tokenizer.
        max_seq_length: Maximum sequence length (e.g. 32768).
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, max_seq_length: int):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        indices = [item["index"] for item in batch]
        input_ids = torch.ones((len(batch), self.max_seq_length)).long().fill_(self.tokenizer.pad_token_id)
        labels = input_ids.clone()

        real_max_len = 0
        system_prompt = "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n"
        system_prompt_id = self.tokenizer(
            system_prompt, padding="longest", truncation=True,
            max_length=self.max_seq_length, return_tensors="pt",
        ).input_ids

        for idx, item in enumerate(batch):
            input_ids[idx, :system_prompt_id.size(1)] = system_prompt_id[0]
            content_len = system_prompt_id.size(1)

            prompt = f"<|im_start|>user\n{item['problem']}<|im_end|>\n"
            prompt_id = self.tokenizer(
                prompt, padding="longest", truncation=True,
                max_length=self.max_seq_length - 1024, return_tensors="pt",
            ).input_ids
            prev_len = content_len
            content_len = min(prev_len + prompt_id.size(1), self.max_seq_length)
            input_ids[idx, prev_len:content_len] = prompt_id[0, :content_len - prev_len]

            answer = f"<|im_start|>assistant\n{item['qwq']}<|im_end|>\n"
            answer_id = self.tokenizer(
                answer, padding="longest", truncation=True,
                max_length=self.max_seq_length, return_tensors="pt",
            ).input_ids
            prev_len = content_len
            content_len = min(prev_len + answer_id.size(1), self.max_seq_length)
            input_ids[idx, prev_len:content_len] = answer_id[0, :content_len - prev_len]
            labels[idx, prev_len:content_len] = answer_id[0, :content_len - prev_len]

            real_max_len = max(real_max_len, content_len)

        return {
            "input_ids": input_ids[:, :real_max_len],
            "labels": labels[:, :real_max_len],
            "meta_data": {"index": indices},
        }
