import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from datasets import DatasetDict
from transformers import AutoTokenizer

from .data_utils import (
    encode_dataset,
    get_dataset_stats,
    get_label_list,
    load_wikiann,
    pick_eval_split,
)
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


def run_english_model(
    model_name: str,
    dataset_en: DatasetDict,
    label_list: List[str],
    eval_split: str,
    output_dir: Path,
    num_train_epochs: float,
    learning_rate: float,
    batch_size: int,
) -> Dict[str, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoded = encode_dataset(dataset_en, tokenizer, label_all_tokens=False)
    encoded = apply_fast_dev_cap(encoded)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = train_ner_model(
        encoded_dataset=encoded,
        tokenizer=tokenizer,
        model_name=model_name,
        label_list=label_list,
        output_dir=str(output_dir),
        eval_split=eval_split,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
    )
    return metrics


def save_results_csv(rows: Iterable[Dict[str, float]], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames = ["model_name", "eval_precision", "eval_recall", "eval_f1"]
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
    print("\n=== EN -> EN Results (entity F1) ===")
    print("| Model | F1 | Precision | Recall |")
    print("| --- | --- | --- | --- |")
    for row in rows:
        f1 = row.get("eval_f1")
        precision = row.get("eval_precision")
        recall = row.get("eval_recall")
        print(
            f"| {row.get('model_name')} | "
            f"{f1:.4f} | {precision:.4f} | {recall:.4f} |"
            if all(v is not None for v in [f1, precision, recall])
            else f"| {row.get('model_name')} | {f1} | {precision} | {recall} |"
        )


def main() -> None:
    outputs_root = Path("outputs")
    outputs_root.mkdir(exist_ok=True)

    dataset_en = load_wikiann("en")
    label_list = get_label_list(dataset_en)
    eval_split = pick_eval_split(dataset_en)

    stats_en = get_dataset_stats("en", dataset=dataset_en)
    print("=== Dataset Stats: EN ===")
    print(json.dumps(stats_en, indent=2))

    num_train_epochs = float(os.environ.get("NUM_TRAIN_EPOCHS", "3.0"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "2e-5"))
    batch_size = int(os.environ.get("BATCH_SIZE", "16"))

    model_configs: List[Tuple[str, Path]] = [
        ("bert-base-cased", outputs_root / "en-bert-base"),
        ("bert-base-multilingual-cased", outputs_root / "en-mbert"),
        ("xlm-roberta-base", outputs_root / "en-xlm-roberta"),
    ]

    results: List[Dict[str, float]] = []
    for model_name, output_dir in model_configs:
        print(f"\n=== Training EN-only model ({model_name}) ===")
        metrics = run_english_model(
            model_name=model_name,
            dataset_en=dataset_en,
            label_list=label_list,
            eval_split=eval_split,
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
        )
        print(f"Finished {model_name}. Metrics:", metrics)
        results.append(
            {
                "model_name": model_name,
                "eval_precision": metrics.get("eval_precision"),
                "eval_recall": metrics.get("eval_recall"),
                "eval_f1": metrics.get("eval_f1"),
            }
        )

    results_csv = outputs_root / "multilingual_en_results.csv"
    results_json = outputs_root / "multilingual_en_results.json"
    save_results_csv(results, results_csv)
    save_results_json(results, results_json)
    print_markdown_table(results)
    print(f"\nSaved results to {results_csv} and {results_json}")


if __name__ == "__main__":
    main()
