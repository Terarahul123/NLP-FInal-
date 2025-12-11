import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from datasets import DatasetDict
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from .data_utils import encode_dataset, get_label_list, load_wikiann, pick_eval_split
from .metrics import compute_metrics_fn
from .training import train_ner_model


def apply_fast_dev_cap(encoded_dataset: DatasetDict) -> DatasetDict:
    """
    Optionally cap dataset sizes for quick sanity checks when FAST_DEV_RUN is set.
    """
    fast_dev_run = os.environ.get("FAST_DEV_RUN")
    if not fast_dev_run:
        return encoded_dataset

    capped = encoded_dataset.copy()
    cap_train = int(os.environ.get("FAST_DEV_TRAIN", "1000"))
    cap_eval = int(os.environ.get("FAST_DEV_EVAL", "500"))
    capped["train"] = capped["train"].select(range(min(cap_train, len(capped["train"]))))
    for split in ["validation", "test"]:
        if split in capped:
            capped[split] = capped[split].select(range(min(cap_eval, len(capped[split]))))
    print(f"FAST_DEV_RUN enabled: train->{cap_train}, eval/test->{cap_eval}")
    return capped


def evaluate_zero_shot(
    checkpoint_dir: Path,
    tokenizer_name: str,
    encoded_ja: DatasetDict,
    label_list: List[str],
    batch_size: int,
    eval_split: str,
) -> Dict[str, float]:
    """
    Load an EN-finetuned checkpoint and evaluate on JA without additional training.
    """
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}. Run run_multilingual first.")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint_dir)

    output_dir = checkpoint_dir.parent / f"{checkpoint_dir.name}-ja-eval"
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_eval_batch_size=batch_size,
        dataloader_drop_last=False,
    )
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=encoded_ja.get("test", encoded_ja[eval_split]),
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn(label_list),
    )
    metrics = trainer.evaluate()
    return metrics


def build_ja_subset(encoded_ja: DatasetDict, n: int, seed: int) -> DatasetDict:
    """
    Create a DatasetDict with a shuffled JA train subset of size n.
    """
    train_split = encoded_ja["train"]
    actual_n = min(n, len(train_split))
    subset = train_split.shuffle(seed=seed).select(range(actual_n))
    new_ds = DatasetDict(train=subset)
    for split in ["validation", "test"]:
        if split in encoded_ja:
            new_ds[split] = encoded_ja[split]
    return new_ds


def save_results_csv(rows: Iterable[Dict[str, float]], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames = ["model_name", "ja_train_size", "eval_precision", "eval_recall", "eval_f1"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def save_results_json(rows: Iterable[Dict[str, float]], path: Path) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def print_markdown_table(rows: Iterable[Dict[str, float]]) -> None:
    rows = list(rows)
    print("\n=== JA Test Results ===")
    print("| Model | JA train size | F1 | Precision | Recall |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows:
        model_name = row.get("model_name")
        train_size = row.get("ja_train_size")
        f1 = row.get("eval_f1")
        precision = row.get("eval_precision")
        recall = row.get("eval_recall")
        if all(v is not None for v in [f1, precision, recall]):
            print(f"| {model_name} | {train_size} | {f1:.4f} | {precision:.4f} | {recall:.4f} |")
        else:
            print(f"| {model_name} | {train_size} | {f1} | {precision} | {recall} |")


def main() -> None:
    outputs_root = Path("outputs")
    outputs_root.mkdir(exist_ok=True)

    # Hyperparameters
    num_train_epochs = float(os.environ.get("NUM_TRAIN_EPOCHS", "3.0"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "2e-5"))
    batch_size = int(os.environ.get("BATCH_SIZE", "16"))
    few_shot_sizes: Sequence[int] = (100, 500, 1000)
    few_shot_seed = int(os.environ.get("FEW_SHOT_SEED", "42"))

    # Datasets and labels
    dataset_en = load_wikiann("en")
    dataset_ja = load_wikiann("ja")
    label_list = get_label_list(dataset_en)

    eval_split_ja = pick_eval_split(dataset_ja)

    model_configs: List[Tuple[str, str, Path]] = [
        ("bert-base-multilingual-cased", "bert-base-multilingual-cased", outputs_root / "en-mbert"),
        ("xlm-roberta-base", "xlm-roberta-base", outputs_root / "en-xlm-roberta"),
    ]

    all_results: List[Dict[str, float]] = []

    for model_name, tokenizer_name, checkpoint_dir in model_configs:
        print(f"\n=== Processing {model_name} ===")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        encoded_ja = encode_dataset(dataset_ja, tokenizer, label_all_tokens=False)
        encoded_ja = apply_fast_dev_cap(encoded_ja)

        # Zero-shot evaluation
        print(f"Evaluating zero-shot EN->JA for {model_name}")
        zero_metrics = evaluate_zero_shot(
            checkpoint_dir=checkpoint_dir,
            tokenizer_name=tokenizer_name,
            encoded_ja=encoded_ja,
            label_list=label_list,
            batch_size=batch_size,
            eval_split=eval_split_ja,
        )
        print(f"Zero-shot metrics ({model_name}):", zero_metrics)
        all_results.append(
            {
                "model_name": model_name,
                "ja_train_size": 0,
                "eval_precision": zero_metrics.get("eval_precision"),
                "eval_recall": zero_metrics.get("eval_recall"),
                "eval_f1": zero_metrics.get("eval_f1"),
            }
        )

        # Few-shot fine-tuning on JA subsets
        for n in few_shot_sizes:
            print(f"\nFine-tuning {model_name} on JA subset N={n}")
            ja_subset = build_ja_subset(encoded_ja, n=n, seed=few_shot_seed)
            output_dir = outputs_root / f"ja-{checkpoint_dir.name}-fewshot-{n}"
            metrics = train_ner_model(
                encoded_dataset=ja_subset,
                tokenizer=tokenizer,
                model_name=str(checkpoint_dir),
                label_list=label_list,
                output_dir=str(output_dir),
                eval_split=eval_split_ja,
                num_train_epochs=num_train_epochs,
                learning_rate=learning_rate,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
            )
            print(f"N={n} metrics ({model_name}):", metrics)
            all_results.append(
                {
                    "model_name": model_name,
                    "ja_train_size": n,
                    "eval_precision": metrics.get("eval_precision"),
                    "eval_recall": metrics.get("eval_recall"),
                    "eval_f1": metrics.get("eval_f1"),
                }
            )

    results_csv = outputs_root / "crosslingual_ja_results.csv"
    results_json = outputs_root / "crosslingual_ja_results.json"
    save_results_csv(all_results, results_csv)
    save_results_json(all_results, results_json)
    print_markdown_table(all_results)
    print(f"\nSaved results to {results_csv} and {results_json}")


if __name__ == "__main__":
    main()
