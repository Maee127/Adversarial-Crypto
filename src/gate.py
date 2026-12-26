import numpy as np
from sklearn.metrics import precision_score, recall_score


def bootstrap_ci(y, pred, defer, n_boot=500, seed=0):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    defer = np.asarray(defer, dtype=bool)
    if not (len(y) == len(pred) == len(defer)):
        raise ValueError("y, pred, and defer must have the same length")
    if len(y) == 0:
        raise ValueError("Cannot bootstrap an empty test set")

    rng = np.random.default_rng(seed)
    metrics = {"precision": [], "recall": [], "deferral_rate": [], "silent_miss_rate": []}
    for _ in range(n_boot):
        indices = rng.integers(0, len(y), size=len(y))
        y_b, pred_b, defer_b = y[indices], pred[indices], defer[indices]
        illicit = y_b == 1
        answered = ~defer_b
        metrics["precision"].append(precision_score(y_b[answered], pred_b[answered], zero_division=0))
        metrics["recall"].append(recall_score(y_b, pred_b, zero_division=0))
        metrics["deferral_rate"].append(float(defer_b.mean()))
        metrics["silent_miss_rate"].append(
            float(np.sum(illicit & (pred_b == 0) & answered) / max(np.sum(illicit), 1))
        )
    return {
        name: tuple(np.percentile(values, [2.5, 97.5]).tolist())
        for name, values in metrics.items()
    }
