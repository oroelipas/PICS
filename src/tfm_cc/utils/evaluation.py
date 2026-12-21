import numpy as np
import pandas as pd
import logging
from sklearn.metrics import roc_auc_score
from collections import Counter

logger = logging.getLogger("tfm_cc")

def _to_numpy(values):
    if isinstance(values, pd.Series):
        return values.to_numpy()
    if isinstance(values, pd.DataFrame):
        return values.to_numpy()
    return np.asarray(values)


def auc_score(y_test, logits):
    if logits.shape[1] == 2:
        # Standard binary AUC
        return float(roc_auc_score(y_test, logits[:, 1]))
    else:
        # One-vs-Rest AUC for multiclass
        return float(roc_auc_score(y_test, logits, multi_class="ovr"))


def imbalance_ratio(y):
    """Return the ratio between the majority and minority class sizes."""
    counts = Counter(_to_numpy(y).reshape(-1))
    if not counts:
        return float("nan")
    return float(max(counts.values()) / min(counts.values()))


def ucd(y, num_classes):
    """Return the fraction of dataset classes represented in ``y``."""
    y = _to_numpy(y).reshape(-1)
    if y.size == 0:
        return float("nan")

    num_classes = int(num_classes)
    if num_classes <= 0:
        raise ValueError("num_classes must be a positive integer")
    return float(len(np.unique(y)) / num_classes)


def _align_logits(logits, class_labels, all_classes):
    """
    Align logits to the same class labels.
    This function takes the predicted logits and their corresponding class labels, and aligns them to a common set of class labels (all_classes).
    It creates a new array of logits where the columns correspond to the classes in all_classes, and fills in the predicted logits in the correct positions based on class_labels.
    If a class in all_classes is not present in class_labels, its logits will be filled with zeros.
    """
    logits = np.asarray(logits)
    class_labels = np.asarray(class_labels)
    all_classes = np.asarray(all_classes)

    aligned = np.zeros((logits.shape[0], len(all_classes)), dtype=float)
    for source_idx, class_label in enumerate(class_labels):
        matches = np.where(all_classes == class_label)[0]
        if len(matches) == 0:
            continue
        aligned[:, matches[0]] = logits[:, source_idx]
    return aligned


def _safe_auc(y_true, logits, class_labels):
    """Compute AUC after aligning predicted scores to observed labels.

    Handles binary and multiclass one-vs-rest AUC, ignores classes absent from
    y_true, and returns NaN instead of raising when AUC is not defined.
    """
    from sklearn.metrics import roc_auc_score

    y_true = _to_numpy(y_true)
    class_labels = np.asarray(class_labels)
    observed_labels = np.unique(y_true)
    observed_positions = []
    for label in observed_labels:
        matches = np.where(class_labels == label)[0]
        if len(matches) == 0:
            continue
        observed_positions.append(matches[0])

    if len(observed_positions) < 2:
        return float("nan")

    observed_labels = np.asarray([class_labels[idx] for idx in observed_positions])
    logits = np.asarray(logits)[:, observed_positions]
    label_to_index = {label: idx for idx, label in enumerate(observed_labels)}
    encoded_y_true = np.asarray([label_to_index[label] for label in y_true])

    try:
        if logits.shape[1] == 2:
            return float(roc_auc_score(encoded_y_true, logits[:, 1]))
        return float(roc_auc_score(encoded_y_true, logits, multi_class="ovr"))
    except Exception:
        logger.exception("AUC could not be computed for the current evaluation.")
        return float("nan")
