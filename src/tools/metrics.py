"""Multi-label evaluation metrics for the radical identification task."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    jaccard_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)


def evaluate_predictions(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> dict[str, Any]:
    """Evaluate multi-label predictions with label-based and example-based metrics.

    Every column corresponds to one radical and every row to one character, so
    the per-radical results follow the column order of the inputs. All values
    in the returned dictionary are plain Python types (``int``, ``float`` and
    nested ``list``), so the result can be serialized directly with ``json``.

    Args:
        y_true: Ground-truth labels, with shape ``(N, q)``, where ``N`` is the
            number of characters and ``q`` the number of radicals. Entries
            are 0 (radical absent) or 1 (radical present).
        y_pred: Predicted labels, with the same shape and encoding as
            ``y_true``. They must already be thresholded (not probabilities).

    Returns:
        A dictionary with the following keys.

        Dataset size:
            ``n_samples`` (``int``): Number of characters evaluated.

        Label-based, one entry per radical (``list`` of length ``q``):
            ``precision_per_radical``: TP / (TP + FP) for each radical.
            ``recall_per_radical``: TP / (TP + FN) for each radical.
            ``f1_per_radical``: Harmonic mean of precision and recall for
                each radical.
            ``confusion_per_radical``: One ``[[TN, FP], [FN, TP]]`` matrix
                per radical.

        Label-based, averaged over radicals (``float``):
            ``precision_macro``, ``recall_macro``, ``f1_macro``: Unweighted
                mean over radicals, so every radical counts equally.
            ``precision_micro``, ``recall_micro``, ``f1_micro``: Computed
                after pooling the TP, FP and FN of all radicals, so frequent
                radicals weigh more.

        Example-based (``float``):
            ``hamming_loss``: Fraction of individual radical decisions that
                are wrong (lower is better).
            ``exact_match``: Subset accuracy, the fraction of characters whose
                full radical vector is predicted correctly.
            ``jaccard_samples``: Mean, over characters, of the intersection
                over the union between the predicted and true radical sets.

    Note:
        Precision and recall are defined as 0 when their denominator is 0
        (``zero_division=0``). For Jaccard, a character with no true and no
        predicted radicals counts as a perfect match (``zero_division=1``).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    zd: dict[str, int] = {"zero_division": 0}

    return {
        "n_samples": int(y_true.shape[0]),
        # --- Label-based: one value per radical ---
        "precision_per_radical": precision_score(
            y_true, y_pred, average=None, **zd
        ).tolist(),
        "recall_per_radical": recall_score(
            y_true, y_pred, average=None, **zd
        ).tolist(),
        "f1_per_radical": f1_score(
            y_true, y_pred, average=None, **zd
        ).tolist(),
        # Each matrix is [[TN, FP], [FN, TP]], in the same radical order
        "confusion_per_radical": multilabel_confusion_matrix(
            y_true, y_pred
        ).tolist(),
        # --- Label-based: averaged over radicals ---
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", **zd)
        ),
        "precision_micro": float(
            precision_score(y_true, y_pred, average="micro", **zd)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", **zd)
        ),
        "recall_micro": float(
            recall_score(y_true, y_pred, average="micro", **zd)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", **zd)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", **zd)),
        # --- Example-based: one value per character, then averaged ---
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "exact_match": float((y_true == y_pred).all(axis=1).mean()),
        "jaccard_samples": float(
            jaccard_score(y_true, y_pred, average="samples", zero_division=1)
        ),
    }