from __future__ import annotations

from typing import Any, Dict, List

from datasets import DatasetDict
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from .metrics import compute_metrics_fn


def train_ner_model(
    encoded_dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    model_name: str,
    label_list: List[str],
    output_dir: str,
    num_train_epochs: float = 3.0,
    learning_rate: float = 2e-5,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 16,
    weight_decay: float = 0.01,
    logging_steps: int = 50,
    eval_split: str = "validation",
) -> Dict[str, Any]:
    """
    Train a token classification model and return evaluation metrics on the test split.
    """
    id2label = {i: label for i, label in enumerate(label_list)}
    label2id = {label: i for i, label in enumerate(label_list)}

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
    )

    if eval_split not in encoded_dataset:
        eval_split = "test"

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        logging_steps=logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
    )

    compute_metrics = compute_metrics_fn(label_list)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_dataset["train"],
        eval_dataset=encoded_dataset[eval_split],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    test_split = "test" if "test" in encoded_dataset else eval_split
    metrics = trainer.evaluate(encoded_dataset[test_split])
    return metrics

