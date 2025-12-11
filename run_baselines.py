import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from .data_utils import (
    encode_dataset,
    get_dataset_stats,
    get_label_list,
    load_wikiann,
    pick_eval_split,
)
from .training import train_ner_model


def print_stats(title: str, stats: dict) -> None:
    print(f"=== {title} ===")
    print(json.dumps(stats, indent=2))


def main() -> None:
    en_lang = "en"
    ja_lang = "ja"
    en_model_name = "bert-base-cased"
    ja_model_name = "cl-tohoku/bert-base-japanese-v3"

    outputs_root = Path("outputs")
    outputs_root.mkdir(exist_ok=True)

    dataset_en = load_wikiann(en_lang)
    dataset_ja = load_wikiann(ja_lang)

    label_list = get_label_list(dataset_en)

    stats_en = get_dataset_stats(en_lang, dataset=dataset_en)
    stats_ja = get_dataset_stats(ja_lang, dataset=dataset_ja)
    print_stats("Dataset Stats: EN", stats_en)
    print_stats("Dataset Stats: JA", stats_ja)

    tokenizer_en = AutoTokenizer.from_pretrained(en_model_name)
    try:
        tokenizer_ja = AutoTokenizer.from_pretrained(ja_model_name, use_fast=True)
    except Exception as exc:
        print(f"Failed to load {ja_model_name} with fast tokenizer, falling back to slow: {exc}")
        tokenizer_ja = AutoTokenizer.from_pretrained(ja_model_name, use_fast=False)

    if not getattr(tokenizer_ja, "is_fast", False):
        print(f"Using slow tokenizer for {ja_model_name}; alignment will be handled manually.")

    encoded_en = encode_dataset(dataset_en, tokenizer_en, label_all_tokens=False)
    encoded_ja = encode_dataset(dataset_ja, tokenizer_ja, label_all_tokens=False)

    fast_dev_run = os.environ.get("FAST_DEV_RUN")
    if fast_dev_run:
        cap_train = int(os.environ.get("FAST_DEV_TRAIN", "1000"))
        cap_eval = int(os.environ.get("FAST_DEV_EVAL", "500"))
        print(f"FAST_DEV_RUN enabled: train->{cap_train}, eval/test->{cap_eval}")
        encoded_en["train"] = encoded_en["train"].select(range(min(cap_train, len(encoded_en["train"]))))
        encoded_ja["train"] = encoded_ja["train"].select(range(min(cap_train, len(encoded_ja["train"]))))
        for split in ["validation", "test"]:
            if split in encoded_en:
                encoded_en[split] = encoded_en[split].select(range(min(cap_eval, len(encoded_en[split]))))
            if split in encoded_ja:
                encoded_ja[split] = encoded_ja[split].select(range(min(cap_eval, len(encoded_ja[split]))))

    eval_split_en = pick_eval_split(encoded_en)
    eval_split_ja = pick_eval_split(encoded_ja)

    print(f"=== Training English baseline ({en_model_name}) ===")
    Path("outputs/en-bert-base").mkdir(parents=True, exist_ok=True)
    metrics_en = train_ner_model(
        encoded_dataset=encoded_en,
        tokenizer=tokenizer_en,
        model_name=en_model_name,
        label_list=label_list,
        output_dir="outputs/en-bert-base",
        eval_split=eval_split_en,
        num_train_epochs=float(os.environ.get("NUM_TRAIN_EPOCHS", 3.0)),
    )
    print("English test metrics:", metrics_en)

    print(f"=== Training Japanese baseline ({ja_model_name}) ===")
    Path("outputs/ja-bert-base").mkdir(parents=True, exist_ok=True)
    metrics_ja = train_ner_model(
        encoded_dataset=encoded_ja,
        tokenizer=tokenizer_ja,
        model_name=ja_model_name,
        label_list=label_list,
        output_dir="outputs/ja-bert-base",
        eval_split=eval_split_ja,
        num_train_epochs=float(os.environ.get("NUM_TRAIN_EPOCHS", 3.0)),
    )
    print("Japanese test metrics:", metrics_ja)

    print("=== Summary (entity-level F1) ===")
    print(f"EN ({en_model_name}): F1 = {metrics_en.get('eval_f1')}")
    print(f"JA ({ja_model_name}): F1 = {metrics_ja.get('eval_f1')}")


if __name__ == "__main__":
    main()
