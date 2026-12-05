"""Channel-symmetric targeting for the Kovasznay region-only contrast."""
import numpy as np

POOL_NAME = "pooled_region"


def pooled_severity(scores):
    # Sort first so floating summation, including ties, is permutation invariant.
    return np.sort(scores, axis=0).mean(axis=0)


def common_channel_scales(raw):
    return np.array([max(float(np.median(row[row > 0])), 1e-12)
                     if np.any(row > 0) else 1.0 for row in raw])


def pooled_local_loss(candidate, pointwise, batch, grid, sources):
    terms = []
    for name in candidate.loss_names:
        values = pointwise[name]
        mask = grid.assign_torch(batch[sources[name]]) == candidate.patch_id
        if mask.any():
            terms.append(values[mask].mean() / values.detach().mean().clamp_min(1e-12))
    if not terms:
        return sum(v.mean() for n, v in pointwise.items() if n != "pde")
    return sum(terms) / len(terms)
