from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizerBase


def load_wikiann(lang_code: str) -> DatasetDict:
    """
    Load the WikiAnn dataset for a single language code (e.g., 'en', 'ja').
    WikiAnn provides splits: train / validation / test (validation may be missing).
    """
    return load_dataset("wikiann", lang_code)


def get_label_list(dataset: DatasetDict) -> List[str]:
    """Extract the ordered label names from the train split."""
    return dataset["train"].features["ner_tags"].feature.names


def compute_label_distribution(dataset_split: Dataset, label_list: List[str]) -> Dict[str, Any]:
    """
    Count label occurrences in a split and return counts + proportions keyed by label name.
    """
    counter = Counter()
    for example in dataset_split:
        counter.update(example["ner_tags"])

    total = sum(counter.values())
    return {
        label_list[i]: {
            "count": counter.get(i, 0),
            "proportion": counter.get(i, 0) / total if total > 0 else 0.0,
        }
        for i in range(len(label_list))
    }


def get_dataset_stats(lang_code: str, dataset: Optional[DatasetDict] = None) -> Dict[str, Any]:
    """
    Load (or reuse) WikiAnn for the language and return split sizes and train label distribution.
    """
    dataset = dataset if dataset is not None else load_wikiann(lang_code)
    label_list = get_label_list(dataset)
    return {
        "lang": lang_code,
        "splits": {split: len(dataset[split]) for split in dataset.keys()},
        "label_distribution": compute_label_distribution(dataset["train"], label_list),
    }


def tokenize_and_align_labels(
    examples: Dict[str, List],
    tokenizer: PreTrainedTokenizerBase,
    label_all_tokens: bool = False,
) -> Dict[str, List]:
    """
    Tokenize already-split tokens and align word-level labels with subwords.
    """
    if not getattr(tokenizer, "is_fast", False):
        return _tokenize_and_align_labels_slow(examples, tokenizer, label_all_tokens)

    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
    )

    all_labels: List[List[int]] = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids: List[int] = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)  
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            else:
                label_ids.append(labels[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx
        all_labels.append(label_ids)

    tokenized["labels"] = all_labels
    return tokenized


def _tokenize_and_align_labels_slow(
    examples: Dict[str, List],
    tokenizer: PreTrainedTokenizerBase,
    label_all_tokens: bool = False,
) -> Dict[str, List]:
    """
    Alignment for tokenizers without word_ids (non-fast). We expand each word into sub-tokens
    manually and align labels, adding special tokens. Padding is deferred to the data collator.
    """
    all_input_ids: List[List[int]] = []
    all_attention_masks: List[List[int]] = []
    all_token_type_ids: List[List[int]] = []
    all_labels: List[List[int]] = []

    cls_token = tokenizer.cls_token or "[CLS]"
    sep_token = tokenizer.sep_token or "[SEP]"
    pad_token_id = tokenizer.pad_token_id
    max_length = getattr(tokenizer, "model_max_length", 512)

    for tokens, ner_tags in zip(examples["tokens"], examples["ner_tags"]):
        piece_tokens: List[str] = [cls_token]
        label_ids: List[int] = [-100]

        for word, label in zip(tokens, ner_tags):
            word_pieces = tokenizer.tokenize(word)
            if not word_pieces:
                word_pieces = [tokenizer.unk_token or "[UNK]"]
            piece_tokens.extend(word_pieces)
            label_ids.extend([label] + ([label if label_all_tokens else -100] * (len(word_pieces) - 1)))

        piece_tokens.append(sep_token)
        label_ids.append(-100)
        piece_tokens = piece_tokens[:max_length]
        label_ids = label_ids[:max_length]

        input_ids = tokenizer.convert_tokens_to_ids(piece_tokens)
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)

        all_input_ids.append(input_ids)
        all_attention_masks.append(attention_mask)
        all_token_type_ids.append(token_type_ids)
        all_labels.append(label_ids)

    result: Dict[str, List[List[int]]] = {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_masks,
        "labels": all_labels,
    }
    if pad_token_id is not None and tokenizer.model_input_names and "token_type_ids" in tokenizer.model_input_names:
        result["token_type_ids"] = all_token_type_ids
    return result


def encode_dataset(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    label_all_tokens: bool = False,
) -> DatasetDict:
    """
    Apply tokenization + label alignment across an entire DatasetDict.
    """
    remove_cols = dataset["train"].column_names
    return dataset.map(
        lambda batch: tokenize_and_align_labels(batch, tokenizer, label_all_tokens),
        batched=True,
        remove_columns=remove_cols,
    )


def pick_eval_split(encoded_dataset: DatasetDict) -> str:
    """
    Choose a validation split if available, otherwise fall back to test.
    """
    return "validation" if "validation" in encoded_dataset else "test"
