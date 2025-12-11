import numpy as np
from typing import Dict, List
from seqeval.metrics import f1_score, precision_score, recall_score


def compute_metrics_fn(label_list: List[str]):
    """
    Build a metrics callable for HuggingFace Trainer using seqeval entity scores.
    """

    def compute_metrics(eval_pred) -> Dict[str, float]:
        predictions = getattr(eval_pred, "predictions", None)
        labels = getattr(eval_pred, "label_ids", None)

        if predictions is None or labels is None:
            predictions, labels = eval_pred

        predictions = np.argmax(predictions, axis=2)

        true_labels = []
        true_predictions = []
        for pred, lab in zip(predictions, labels):
            curr_true_labels = []
            curr_pred_labels = []
            for p_i, l_i in zip(pred, lab):
                if l_i == -100:
                    continue
                curr_true_labels.append(label_list[l_i])
                curr_pred_labels.append(label_list[p_i])
            true_labels.append(curr_true_labels)
            true_predictions.append(curr_pred_labels)

        precision = precision_score(true_labels, true_predictions)
        recall = recall_score(true_labels, true_predictions)
        f1 = f1_score(true_labels, true_predictions)

        return {"precision": precision, "recall": recall, "f1": f1}

    return compute_metrics

