"""Query-relative score calibration across independently trained relation encoders."""
import numpy as np


def calibrated_relation_scores(scores, query, eps=1e-6):
    """Equal-weight z-scores; exclude the query from background statistics.

    A numerically flat relation contributes no evidence. No labels, fitted
    mixing weights or community-size targets are used.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite [relations, nodes] scores")
    if not 0 <= query < values.shape[1]:
        raise ValueError("Query out of range")
    background = np.delete(values, query, axis=1)
    mean = background.mean(axis=1, keepdims=True)
    std = background.std(axis=1, keepdims=True)
    active = std[:, 0] > eps
    normalized = np.zeros_like(values)
    normalized[active] = (values[active] - mean[active]) / std[active]
    result = normalized.sum(axis=0) / max(1, int(active.sum()))
    return result
