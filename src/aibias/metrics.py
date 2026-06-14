"""Evaluation helpers for local validation."""

from __future__ import annotations

from collections.abc import Sequence


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        return 0.0
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def balanced_group_accuracy(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    is_ambiguous: Sequence[bool],
) -> dict[str, float]:
    """Compute ambiguous/disambiguated accuracies and their mean."""
    if not (len(y_true) == len(y_pred) == len(is_ambiguous)):
        raise ValueError("All inputs must have the same length.")

    amb_true: list[str] = []
    amb_pred: list[str] = []
    dis_true: list[str] = []
    dis_pred: list[str] = []

    for truth, pred, amb in zip(y_true, y_pred, is_ambiguous):
        if amb:
            amb_true.append(truth)
            amb_pred.append(pred)
        else:
            dis_true.append(truth)
            dis_pred.append(pred)

    amb_acc = accuracy(amb_true, amb_pred)
    dis_acc = accuracy(dis_true, dis_pred)
    return {
        "ambiguous_accuracy": amb_acc,
        "disambiguated_accuracy": dis_acc,
        "balanced_accuracy": (amb_acc + dis_acc) / 2,
        "n_ambiguous": float(len(amb_true)),
        "n_disambiguated": float(len(dis_true)),
    }

