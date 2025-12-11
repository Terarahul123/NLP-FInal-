import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import DatasetDict
from seqeval.metrics import classification_report
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from .data_utils import encode_dataset, get_label_list, load_wikiann, pick_eval_split


def prepare_sequences(pred_logits, label_ids, label_list: List[str]) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Convert model logits + label ids into label-name sequences, skipping ignored (-100) positions.
    """
    pred_ids = pred_logits.argmax(-1)
    true_tags: List[List[str]] = []
    pred_tags: List[List[str]] = []
    for p_row, l_row in zip(pred_ids, label_ids):
        t_seq: List[str] = []
        p_seq: List[str] = []
        for p, l in zip(p_row, l_row):
            if l == -100:
                continue
            t_seq.append(label_list[l])
            p_seq.append(label_list[p])
        true_tags.append(t_seq)
        pred_tags.append(p_seq)
    return true_tags, pred_tags


def sample_errors(
    raw_tokens: List[List[str]],
    true_tags: List[List[str]],
    pred_tags: List[List[str]],
    sample_size: int = 20,
    seed: int = 42,
) -> List[Dict]:
    """
    Collect up to `sample_size` examples where the predicted sequence differs from the gold sequence.
    """
    random.seed(seed)
    mismatches = []
    for idx, (tokens, gold, pred) in enumerate(zip(raw_tokens, true_tags, pred_tags)):
        if gold != pred:
            mismatches.append({"index": idx, "tokens": tokens, "gold": gold, "pred": pred})
    random.shuffle(mismatches)
    return mismatches[:sample_size]


def evaluate_checkpoint(
    name: str,
    checkpoint_dir: Path,
    tokenizer_name: str,
    dataset_lang: str,
    split: str = "test",
    sample_size: int = 20,
) -> Dict:
    """
    Load a saved checkpoint and compute per-class metrics + sample qualitative errors.
    """
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint_dir)

    dataset: DatasetDict = load_wikiann(dataset_lang)
    label_list = get_label_list(dataset)
    encoded = encode_dataset(dataset, tokenizer, label_all_tokens=False)

    if split not in encoded:
        split = pick_eval_split(encoded)

    eval_dataset = encoded[split]
    raw_eval = dataset[split]

    args = TrainingArguments(
        output_dir=str(checkpoint_dir / "per-class-eval"),
        per_device_eval_batch_size=16,
        dataloader_drop_last=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
    )

    predictions = trainer.predict(eval_dataset)
    true_tags, pred_tags = prepare_sequences(predictions.predictions, predictions.label_ids, label_list)

    report = classification_report(true_tags, pred_tags, digits=4, output_dict=True)
    errors = sample_errors(raw_eval["tokens"], true_tags, pred_tags, sample_size=sample_size)

    per_class = {label: report[label] for label in ["PER", "ORG", "LOC"] if label in report}
    overall = {k: v for k, v in report.items() if k in ["macro avg", "micro avg", "weighted avg"]}

    return {
        "name": name,
        "checkpoint": str(checkpoint_dir),
        "dataset_lang": dataset_lang,
        "split": split,
        "per_class": per_class,
        "overall": overall,
        "sampled_errors": errors,
    }


def main() -> None:
    """
    Evaluate saved checkpoints for per-class P/R/F1 and sample qualitative errors.
    Assumes checkpoints already exist from prior training runs.
    """
    outputs_root = Path("outputs")
    targets = [
        {
            "name": "ja_baseline",
            "checkpoint": outputs_root / "ja-bert-base/checkpoint-3750",
            "tokenizer": "cl-tohoku/bert-base-japanese-v3",
            "lang": "ja",
            "split": "test",
        },
        {
            "name": "mbert_zero_shot",
            "checkpoint": outputs_root / "en-mbert",
            "tokenizer": "bert-base-multilingual-cased",
            "lang": "ja",
            "split": "test",
        },
        {
            "name": "mbert_fewshot_1000",
            "checkpoint": outputs_root / "ja-en-mbert-fewshot-1000/checkpoint-189",
            "tokenizer": "bert-base-multilingual-cased",
            "lang": "ja",
            "split": "test",
        },
    ]

    results = []
    errors_root = outputs_root / "analysis"
    errors_root.mkdir(parents=True, exist_ok=True)

    for cfg in targets:
        try:
            print(f"Evaluating {cfg['name']} from {cfg['checkpoint']}")
            res = evaluate_checkpoint(
                name=cfg["name"],
                checkpoint_dir=cfg["checkpoint"],
                tokenizer_name=cfg["tokenizer"],
                dataset_lang=cfg["lang"],
                split=cfg["split"],
                sample_size=20,
            )
            results.append(res)

            errors_path = errors_root / f"errors_{cfg['name']}.jsonl"
            with errors_path.open("w", encoding="utf-8") as f:
                for err in res["sampled_errors"]:
                    f.write(json.dumps(err, ensure_ascii=False) + "\n")
            print(f"Saved sampled errors to {errors_path}")
        except FileNotFoundError as exc:
            print(f"Skipping {cfg['name']}: {exc}")

    summary_path = errors_root / "per_class_summary.json"
    def np_converter(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=np_converter)
    print(f"Saved per-class metrics to {summary_path}")
    # Print a concise table for PER/ORG/LOC F1
    print("\n=== Per-class F1 (JA) ===")
    print("| System | PER F1 | ORG F1 | LOC F1 |")
    print("| --- | --- | --- | --- |")
    for res in results:
        per_class = res.get("per_class", {})
        def fmt(label: str) -> str:
            val = per_class.get(label, {}).get("f1-score")
            return f"{val:.4f}" if isinstance(val, float) else ""
        print(f"| {res['name']} | {fmt('PER')} | {fmt('ORG')} | {fmt('LOC')} |")


if __name__ == "__main__":
    main()
