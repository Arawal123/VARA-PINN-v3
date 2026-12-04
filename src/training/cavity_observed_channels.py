"""Regional adapters for the active Re=100 cavity objective."""
from __future__ import annotations

import numpy as np
import torch

from src.losses.base_losses import (
    WALL_COMPONENTS,
    balanced_wall_mean,
    compute_pointwise_losses,
)
from src.losses.local_losses import compute_budgeted_patch_losses


WALL = "bc_uvp_balanced"
REGION = "regional_severity"
CHANNELS = {
    "continuity_residual": "continuity",
    "momentum_u_residual": "momentum_u",
    "momentum_v_residual": "momentum_v",
    "raw_momentum_tail": "raw_pde_tail",
    "balanced_wall_mismatch": WALL,
    "observed_u_mismatch": "cfd_u_mse",
    "observed_v_mismatch": "cfd_v_mse",
}
COORDS = {
    **{name: "xy_f" for name in ("continuity", "momentum_u", "momentum_v", "raw_pde_tail")},
    "cfd_u_mse": "xy_data",
    "cfd_v_mse": "xy_data",
}


def pointwise(trainer, batch, residual_mode, residual_delta, profile=None):
    walls = {}
    losses = compute_pointwise_losses(
        trainer.model, batch, trainer.benchmark, trainer.steady,
        residual_loss_mode=residual_mode, pseudo_huber_delta=residual_delta,
        regularization_config=trainer._active_loss_config(),
        runtime_profile=profile, wall_coordinates=walls,
    )
    return losses, walls


def patch_weights(ids, values, profile, bounds):
    """Normalize over actual support and keep the normalized weights bounded."""
    weights = torch.as_tensor(profile, dtype=values.dtype, device=values.device)[ids]
    if not weights.numel():
        return weights.reshape(values.shape)
    relative = weights / weights.mean()
    low, high = bounds
    epsilon = torch.finfo(relative.dtype).eps
    scale = torch.minimum(
        (1.0 - low) / (1.0 - relative.min()).clamp_min(epsilon),
        (high - 1.0) / (relative.max() - 1.0).clamp_min(epsilon),
    ).clamp_max(1.0)
    return (1.0 + scale * (relative - 1.0)).reshape(values.shape)


def reduced_losses(losses, walls, batch, grid, multipliers, wall_weights, bounds):
    reduced = compute_budgeted_patch_losses(losses, batch, grid, {}, reduction="mean")
    regional = multipliers.get(REGION)
    for loss, coord_name in COORDS.items():
        profile = multipliers.get(loss, regional)
        if profile is not None:
            values = losses[loss]
            ids = grid.assign_torch(batch[coord_name])
            reduced[loss] = (values * patch_weights(ids, values, profile, bounds)).mean()

    profile = multipliers.get(WALL, regional)
    if profile is not None:
        localized = {}
        for name in WALL_COMPONENTS:
            values = losses[name]
            ids = grid.assign_torch(walls[name])
            localized[name] = values * patch_weights(ids, values, profile, bounds)
        reduced[WALL] = balanced_wall_mean(localized, wall_weights, losses[WALL])
    return reduced


def loss_patch_ids(grid, batch, walls):
    return {
        **{name: grid.assign_torch(batch[coords]) for name, coords in COORDS.items()},
        **{name: grid.assign_torch(coords) for name, coords in walls.items()},
    }


def patch_terms(losses, ids, wall_weights, patch):
    """Return actual unweighted patch losses, with absent terms omitted."""
    terms = {}
    counts = {}
    for name in COORDS:
        values = losses[name][ids[name] == patch]
        counts[name] = values.numel()
        if values.numel():
            terms[name] = values.mean()

    wall_values = {name: losses[name][ids[name] == patch] for name in WALL_COMPONENTS}
    counts[WALL] = sum(
        values.numel() for name, values in wall_values.items() if wall_weights.get(name, 1.0) > 0
    )
    if counts[WALL]:
        terms[WALL] = balanced_wall_mean(wall_values, wall_weights, losses[WALL])
    return terms, counts


def fixed_composite(raw, support, scales):
    """Equal supported-channel mean, invariant to channel order and labels."""
    scaled = np.where(support, raw / scales[:, None], 0.0)
    count = support.sum(axis=0)
    return np.sort(scaled, axis=0).sum(axis=0) / np.maximum(count, 1)


def bounded_shortlist(controller, weak, block, routes, effective, regional):
    """Rotate coverage across weak targets and distribute the action families.

    One coverage pass offers each distinct target before adding alternate families
    for previously visited targets. The shared V2 ranker then orders the shortlist.
    """
    if not weak:
        return []
    ordered = sorted(weak, key=lambda wr: wr.patch_id if regional else wr.variable)
    offset = block % len(ordered)
    ordered = ordered[offset:] + ordered[:offset]
    families = ("local_loss", "sampling", "joint")
    keys = set()
    candidates = []
    for coverage_pass in range(len(families)):
        for slot, target in enumerate(ordered):
            start = (block + slot + coverage_pass) % len(families)
            for index in range(len(families)):
                family = families[(start + index) % len(families)]
                candidate = controller._candidate(target, family)
                candidate.loss_names = [] if family == "sampling" else [routes[target.variable]]
                identity = effective(candidate)
                if identity is None or identity in keys:
                    continue
                keys.add(identity)
                candidates.append(candidate)
                break
            if len(candidates) == controller.config.max_candidates:
                return candidates
    return candidates
