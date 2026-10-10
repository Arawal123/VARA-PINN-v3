"""Wu et al. RAD distribution and explicitly fixed-budget greedy RAR variant."""
import numpy as np


def rad_probabilities(residual, k=1.0, c=1.0):
    residual = np.asarray(residual, dtype=float).reshape(-1)
    if not len(residual) or not np.isfinite(residual).all() or (residual < 0).any():
        raise ValueError("Residual magnitudes must be finite and nonnegative")
    if k < 0 or c < 0:
        raise ValueError("RAD k and c must be nonnegative")
    # Scaling prevents overflow without changing the probability law.
    powered = (residual / max(residual.max(), 1e-300)) ** k
    if powered.mean() == 0:
        return np.full(len(residual), 1 / len(residual))
    scores = powered / powered.mean() + c
    return scores / scores.sum()


def select_candidates(residual, count, rng, method='rad', k=1.0, c=1.0):
    p = rad_probabilities(residual, k, c)
    if count < 1 or count > len(p):
        raise ValueError("Candidate pool must cover collocation budget")
    if method == 'rad':
        if np.count_nonzero(p) < count:
            raise ValueError("Insufficient positive-probability candidates; increase c")
        return rng.choice(len(p), size=count, replace=False, p=p)
    if method == 'rar_fixed':
        return np.argsort(-np.asarray(residual).reshape(-1), kind='stable')[:count]
    raise ValueError(method)
