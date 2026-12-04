"""Opt-in observation and active-wall adapters for the shared cavity V2 loop."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from src.losses.base_losses import cavity_wall_masks
from src.training.cavity_full_guard_revision import (
    CONFIG as INHERITED_CONFIG,
    GUARDS as PHYSICS_GUARDS,
    RevisionTrainer,
    state_hash,
    validate_protocol as validate_inherited,
)
from src.training.cavity_observed_channels import (
    CHANNELS, COORDS, REGION, WALL, bounded_shortlist, fixed_composite,
    loss_patch_ids, patch_terms, patch_weights, pointwise, reduced_losses,
)
from src.training.vara_v2_trainer import VARAV2Trainer, _cosine
from src.utils.config import deep_update, load_config
from src.utils.io import save_json


CONFIG = "configs/vara_v2/lid_cavity_observed_velocity_5seed.yaml"
BASE_SHA = "ee80c76c6e64a83eb7fa5365e743b2d9789a3c85"
BRANCH = "codex/cavity-v2-observed-velocity-5seed"
REMOTE = "https://github.com/Arawal123/VARA-PINN-v3.git"
METHODS = ("vanilla", "vara_v2_region_only", "vara_v2_full_guard")
SEEDS = tuple(range(5))
STEPS = 4000
OBS_GUARD = "cfd_velocity_mse_sparse"
OBS_COMPONENTS = ("cfd_u_mse_sparse", "cfd_v_mse_sparse")
GUARDS = (*PHYSICS_GUARDS, OBS_GUARD)
PRIMARY = "velocity_full_rel_l2"
SCORE_METRICS = (
    PRIMARY, "u_full_rel_l2", "v_full_rel_l2", "u_centerline_rmse",
    "v_centerline_rmse", OBS_GUARD, *OBS_COMPONENTS,
    *PHYSICS_GUARDS,
)
ROOT = Path(__file__).resolve().parents[2]


def resolved_config():
    return deep_update(load_config(ROOT / INHERITED_CONFIG), load_config(ROOT / CONFIG))


def arm_config(config, seed, method, output, device="cuda"):
    if seed not in SEEDS or method not in METHODS:
        raise ValueError("Unknown arm")
    config = deepcopy(config)
    config.update(seed=seed, device=device, experiments={"root": str(output), "flat_layout": True})
    config["data_supervision"]["seed"] = seed
    config["controller_v2"]["variable_awareness_enabled"] = method == METHODS[2]
    return config


def validate_protocol(config):
    inherited = deepcopy(config)
    ctrl = config["controller_v2"]
    weights = config["training"]["weights"]
    data = config["data_supervision"]
    protocol = config["observed_cavity_protocol"]
    conditions = (
        config["seed"] in SEEDS and config["seed"] == data["seed"],
        tuple(ctrl["guard_metrics"]) == GUARDS,
        [weights[key] for key in ("cfd_velocity_mse", "cfd_u_mse", "cfd_v_mse", WALL, "bc")]
        == [0.0, 3.0, 3.0, 27.0, 0.0],
        tuple(config["diagnostics"]["variables"]) == tuple(CHANNELS),
        tuple(protocol["seeds"]) == SEEDS and tuple(protocol["methods"]) == METHODS,
        protocol["primary_metric"] == PRIMARY,
        (protocol["eligible_count"], protocol["selected_count"]) == (63940, 1279),
        data["cfd"]["sampling"]["mode"] == "uniform" and data["velocity_only_npz"] is True,
        not config.get("warm_start_checkpoint"),
        config["benchmark_params"]["reference"] == "none",
        config["benchmark_params"]["full_field_reference_path"] is None,
        (ctrl["total_steps"], ctrl["warmup_steps"], ctrl["control_blocks"],
         ctrl["block_steps"], ctrl["probe_steps"]) == (STEPS, 800, 16, 200, 10),
        (ctrl["counterfactual_target_margin"], ctrl["counterfactual_guard_margin"]) == (.005, .02),
        config["training"]["log_every"] <= 50,
    )
    if not all(conditions):
        raise ValueError("Invalid observed cavity protocol")
    inherited["seed"] = 0
    inherited["controller_v2"].update(guard_metrics=list(PHYSICS_GUARDS), variable_awareness_enabled=True)
    inherited["training"]["weights"]["cfd_velocity_mse"] = 3.0
    validate_inherited(inherited)


def strict_metrics(metrics, keys):
    result = {key: float(metrics[key]) for key in keys}
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError(f"Nonfinite required metrics: {result}")
    return result


class ObservedCavityTrainer(RevisionTrainer):
    _validate_protocol = staticmethod(validate_protocol)

    def __init__(self, config, method, event=None):
        if method not in METHODS or (method == METHODS[2]) != config["controller_v2"]["variable_awareness_enabled"]:
            raise ValueError("Method and configured channel awareness disagree")
        self.event = event
        self._regional = method == METHODS[1]
        self._scale = None
        self.diagnostic_records = []
        self.retained_batches = []
        self._phase = "initialization"
        self._block = None
        super().__init__(config, method)
        pool = self.sparse_manifest
        protocol = config["observed_cavity_protocol"]
        if (pool["eligible_count"], pool["selected_count"]) != (protocol["eligible_count"], protocol["selected_count"]):
            raise RuntimeError("Frozen CFD pool shape changed")
        if set(self.cfd_supervision.targets) != {"u", "v"} or self.benchmark.has_reference:
            raise RuntimeError("Evaluation reference available during training")
        if sum(parameter.numel() for parameter in self.model.parameters()) != 8707:
            raise RuntimeError("Unexpected parameter count")
        self.wall_weights = config["losses"]["uvp_boundary_balance"]["relative_weights"]
        self.weight_bounds = (self.v2_config.multiplier_min, self.v2_config.multiplier_max)
        self.weak_detector.min_active_patches = 0
        if self._regional:
            self.weak_detector.top_k_per_variable = protocol["region_top_k"]
        _, _, coords = self.validation_grid()
        interior = coords[((coords > 0.0) & (coords < 1.0)).all(axis=1)]
        self._diagnostic_batch = self.make_batch(
            torch.as_tensor(interior, device=self.device, dtype=torch.float32),
            self._probe_batch["xy_bc"], self.cfd_supervision.coords,
        )
        for key in ("regional_forwards", "regional_interior_points", "regional_boundary_points",
                    "guard_evaluations", "guard_grid_points", "guard_sparse_forwards",
                    "gradient_screen_sparse_points"):
            self.work[key] = 0
        save_json({"patches": [asdict(patch) for patch in self.patch_grid.patches],
                   "channels": CHANNELS, "point_coordinates": COORDS,
                   "wall_relative_weights": self.wall_weights,
                   "diagnostic_batch_sha256": state_hash(self._diagnostic_batch),
                   "screen_batch_sha256": state_hash(self._probe_batch)},
                  self.run_dir / "channels_and_patches.json")

    def _guarded(self):
        return self.revision_method != METHODS[0]

    def _make_probe_batch(self):
        probe = super()._make_probe_batch()
        # Two evenly spaced probe points per side segment in the 4x4 grid.
        # Using the four physical walls prevents missing screen support at sparse patches.
        axis = (torch.arange(8, device=self.device, dtype=torch.float32) + 0.5) / 8
        zero, one = torch.zeros_like(axis), torch.ones_like(axis)
        boundary = torch.cat([torch.stack(side, dim=1) for side in
                              ((axis, zero), (axis, one), (zero, axis), (one, axis))])
        return self.make_batch(probe["xy_f"], boundary, self.cfd_supervision.coords)

    def _v2_batch_losses(self, batch, scalar_weights, residual_mode, residual_delta, profile):
        losses, walls = pointwise(self, batch, residual_mode, residual_delta, profile)
        return reduced_losses(
            losses, walls, batch, self.patch_grid, self.v2_controller.state.loss_multipliers,
            self.wall_weights, self.weight_bounds,
        )

    def _patch_scores(self):
        batch = self._diagnostic_batch
        losses, walls = pointwise(self, batch, *self._residual_loss_settings())
        ids = loss_patch_ids(self.patch_grid, batch, walls)
        names = list(CHANNELS.values())
        raw = np.zeros((len(names), self.patch_grid.num_patches))
        support = np.zeros_like(raw, dtype=int)
        for patch in range(self.patch_grid.num_patches):
            terms, counts = patch_terms(losses, ids, self.wall_weights, patch)
            for index, name in enumerate(names):
                support[index, patch] = counts[name]
                if name in terms:
                    raw[index, patch] = float(terms[name].detach().cpu())
        if not np.isfinite(raw).all():
            raise FloatingPointError("Nonfinite regional scores")
        return raw, support

    def _diagnose_reference_free(self, update_history=True):
        started = time.perf_counter()
        batch = self._diagnostic_batch
        self.work["regional_forwards"] += 1
        self.work["diagnostic_evaluations"] += 1
        self.work["regional_interior_points"] += len(batch["xy_f"])
        self.work["regional_boundary_points"] += len(batch["xy_bc"])
        self.work["diagnostic_grid_point_visits"] += len(batch["xy_f"])
        self.work["sparse_data_evaluations"] += len(batch["xy_data"])
        raw, counts = self._patch_scores()
        support = counts > 0
        if self._scale is None:
            if not update_history:
                raise RuntimeError("Comparison requires frozen pre-probe scales")
            self._scale = np.maximum(
                raw.sum(axis=1) / np.maximum(support.sum(axis=1), 1),
                self.config["observed_cavity_protocol"]["fixed_scale_floor"],
            )
        targets = raw
        names = list(CHANNELS)
        ranking = np.where(support, raw / self._scale[:, None], 0.0)
        if self._regional:
            targets = fixed_composite(raw, support, self._scale)[None, :]
            ranking = targets
            names = [REGION]
            support = support.any(axis=0, keepdims=True)

        if update_history:
            scorer = self.patch_scorer
            if scorer.previous is not None:
                ranking = scorer.ema_rho * scorer.previous + (1.0 - scorer.ema_rho) * ranking
            scorer.previous = ranking.copy()
            weak = self.weak_detector.detect(
                ranking, names, self.patch_grid, support=support & (targets > 0),
            )
        else:
            # Probe targets use raw measurements on identical support. No detector query
            # or EMA update is needed for evaluating an already chosen target.
            weak = []
        self.diagnostic_records.append({
            "block": self._block, "phase": self._phase, "history_updated": update_history,
            "channels": list(CHANNELS), "raw_patch_losses": raw, "support_counts": counts,
            "fixed_scales": self._scale, "target_names": names, "target_values": targets,
            "ranking_scores": ranking, "weak_regions": [asdict(region) for region in weak],
        })
        self.controller_seconds += time.perf_counter() - started
        return {}, targets, names, weak, self.validation_grid()[2]

    def _guard_metrics(self, coords):
        started = time.perf_counter()
        self.work["guard_evaluations"] += 1
        self.work["diagnostic_evaluations"] += 1
        self.work["guard_grid_points"] += len(coords)
        self.work["diagnostic_grid_point_visits"] += len(coords)
        self.work["guard_sparse_forwards"] += 1
        self.work["sparse_data_evaluations"] += self.cfd_supervision.sample_count
        mode = self.model.training
        try:
            physics = VARAV2Trainer._guard_metrics(self, coords)
            observed = self._cfd_sparse_metrics()
            result = strict_metrics({**physics, **observed}, (*GUARDS, *OBS_COMPONENTS))
        finally:
            self.model.train(mode)
            self.controller_seconds += time.perf_counter() - started
        self.diagnostic_records[-1]["guard_metrics"] = result
        return result

    def _shortlist(self, weak, block, batch):
        ctrl = self.v2_controller
        before = ctrl.state.snapshot()
        routes = {REGION: REGION} if self._regional else CHANNELS
        # Screen support is checked on each target's actual gradient coordinates.
        screen_ids = self.patch_grid.assign_torch(self._probe_batch["xy_f"])
        train_ids = {loss: self.patch_grid.assign_torch(batch[coords]) for loss, coords in COORDS.items()}
        wall_ids = self.patch_grid.assign_torch(batch["xy_bc"])
        wall_support = tuple(wall_ids[mask] for name, mask in
                             cavity_wall_masks(batch["xy_bc"], self.benchmark.bounds).items()
                             if any(self.wall_weights.get(f"bc_{name}_{comp}", 1.0) > 0 for comp in ("u", "v")))
        skipped = []

        def effective(candidate):
            target = routes[candidate.variable]
            patch = candidate.patch_id
            if target in COORDS and COORDS[target] == "xy_f" and not torch.any(screen_ids == patch):
                skipped.append({"key": candidate.key(), "reason": "no_screen_support"})
                return None
            try:
                ctrl.apply(candidate)
                after = ctrl.state.snapshot()
                sampling = not np.allclose(
                    before["sampling_mass"], after["sampling_mass"], atol=1e-12, rtol=0.0
                )
                if candidate.action_type == "local_loss" and not candidate.loss_names:
                    return None
                for loss in candidate.loss_names:
                    field = after["loss_multipliers"][loss]
                    old = before["loss_multipliers"].get(loss, np.ones_like(field))
                    if loss == REGION:
                        support_ids = (*train_ids.values(), *wall_support)
                    elif loss == WALL:
                        support_ids = wall_support
                    else:
                        support_ids = (train_ids[loss],)
                    changed = False
                    for ids in support_ids:
                        if torch.any(ids == patch):
                            ones = torch.ones_like(ids, dtype=torch.float32)
                            new_weights = patch_weights(ids, ones, field, self.weight_bounds)
                            old_weights = patch_weights(ids, ones, old, self.weight_bounds)
                            changed |= not torch.allclose(new_weights, old_weights, atol=1e-7, rtol=0.0)
                    if not changed:
                        skipped.append({"key": candidate.key(), "reason": "no_effective_local_support"})
                        return None
                if candidate.action_type in {"sampling", "joint"} and not sampling:
                    skipped.append({"key": candidate.key(), "reason": "sampling_at_bound"})
                    return None
                return state_hash(after)
            finally:
                ctrl.state.restore(before)

        candidates = bounded_shortlist(ctrl, weak, block, routes, effective, self._regional)
        self.diagnostic_records[-1]["unsupported_or_saturated"] = skipped
        return candidates

    def _candidate_influence(self, candidates):
        if not candidates:
            return {}
        started = time.perf_counter()
        batch = self._probe_batch
        self.work["gradient_screen_evaluations"] += 1
        self.work["gradient_screen_collocation_points"] += len(batch["xy_f"])
        self.work["gradient_screen_boundary_points"] += len(batch["xy_bc"])
        self.work["gradient_screen_sparse_points"] += len(batch["xy_data"])
        self.work["sparse_data_evaluations"] += len(batch["xy_data"])
        losses, walls = pointwise(self, batch, *self._residual_loss_settings())
        ids = loss_patch_ids(self.patch_grid, batch, walls)
        # Each equation once, plus the active balanced wall and velocity observations.
        guard = sum(losses[name].mean() for name in (
            "raw_continuity_mse", "raw_momentum_u_mse", "raw_momentum_v_mse", WALL,
            "cfd_u_mse", "cfd_v_mse",
        ))
        parameters = self._influence_parameters()

        def gradient(value):
            self.work["gradient_backpropagations"] += 1
            self.compute_tracker.record_controller_gradient_evaluation(
                sum(len(batch[key]) for key in ("xy_f", "xy_bc", "xy_data"))
            )
            result = self._flat_gradient(value, parameters)
            if not torch.isfinite(result).all():
                raise FloatingPointError("Nonfinite screen gradient")
            return result

        guard_gradient = gradient(guard)
        result = {}
        scores = {}
        for candidate in candidates:
            terms, _ = patch_terms(losses, ids, self.wall_weights, candidate.patch_id)
            if self._regional:
                parts = [terms[loss] / self._scale[index]
                         for index, loss in enumerate(CHANNELS.values()) if loss in terms]
                target = torch.stack(parts).sort().values.mean()
            else:
                target = terms[CHANNELS[candidate.variable]]
            target_gradient = gradient(target)
            cosine = _cosine(target_gradient, guard_gradient)
            result[candidate.key()] = {"gradient_compatibility": max(0.0, cosine),
                                       "gradient_conflict": max(0.0, -cosine)}
            scores[candidate.key()] = {
                "target_loss": float(target.detach().cpu()), "cosine": cosine,
                "target_gradient_sha256": state_hash(target_gradient),
                "guard_gradient_sha256": state_hash(guard_gradient),
                "target_gradient_norm": float(target_gradient.norm().cpu()),
            }
        self.controller_seconds += time.perf_counter() - started
        self.diagnostic_records[-1]["gradient_screen"] = scores
        return result

    def snapshot(self):
        state = super().snapshot()
        ctrl = self.v2_controller
        state.update(
            model_training=self.model.training,
            gradients=[None if p.grad is None else p.grad.detach().clone() for p in self.model.parameters()],
            ema=deepcopy(self.patch_scorer.previous), detector=deepcopy(self.weak_detector._history),
            controller={key: deepcopy(getattr(ctrl, key)) for key in
                        ("trust_radius", "effectiveness", "score_history", "metric_history", "decisions")},
            last_losses=deepcopy(self.last_losses),
            boundary_summary=deepcopy(self.last_boundary_sampling_summary),
            interior_summary=deepcopy(self.last_interior_sampling_summary),
            curriculum=deepcopy(self.current_cavity_curriculum),
        )
        return state

    def restore(self, state):
        super().restore(state)
        self.model.train(state["model_training"])
        for parameter, grad in zip(self.model.parameters(), state["gradients"]):
            parameter.grad = None if grad is None else grad.clone()
        self.patch_scorer.previous = deepcopy(state["ema"])
        self.weak_detector._history = deepcopy(state["detector"])
        for key, value in state["controller"].items():
            setattr(self.v2_controller, key, deepcopy(value))
        self.last_losses = deepcopy(state["last_losses"])
        self.last_boundary_sampling_summary = deepcopy(state["boundary_summary"])
        self.last_interior_sampling_summary = deepcopy(state["interior_summary"])
        self.current_cavity_curriculum = deepcopy(state["curriculum"])

    def _record_retained_batch(self, batch, start_step):
        self.retained_batches.append({
            "start_step": start_step, "interior_sha256": state_hash(batch["xy_f"]),
            "boundary_sha256": state_hash(batch["xy_bc"]),
            "observations_sha256": state_hash((batch["xy_data"], batch["targets_data"])),
            "neutral_sampling": bool(np.allclose(
                self.v2_controller.state.sampling_mass, 1 / self.patch_grid.num_patches,
                rtol=0, atol=1e-12,
            )),
        })
        save_json(self.retained_batches, self.run_dir / "retained_batches.json")

    def _progress(self, phase, block):
        self._phase, self._block = phase, block
        if self.event is not None:
            tracker = self.compute_tracker
            self.event(
                "progress", phase=phase, block=block, elapsed=tracker.elapsed(),
                committed=tracker.applied_optimizer_steps, physical=tracker.optimizer_steps,
                accepted=self.accepted_interventions, rejected=self.rejected_interventions,
                prefiltered=self.prefiltered_interventions, discarded_steps=tracker.rollback_optimizer_steps,
                work=self.work.copy(),
            )

    def _v2_optimizer_step_recorded(self, cycle, phase):
        self.work["sparse_data_evaluations"] += self.cfd_supervision.sample_count
        if phase in ("neutral_probe", "action_probe"):
            self.work[f"{phase}_steps"] += 1
        if getattr(self, "_step_journal", None) is not None:
            row = (self.compute_tracker.optimizer_steps, self.compute_tracker.applied_optimizer_steps,
                   self.global_step + 1, cycle, phase)
            self._step_journal.write(",".join(map(str, row)) + "\n")

    def _train_v2_steps(self, batch, steps, cycle, phase, probe=False, applied=True):
        if probe:
            self._progress(phase, cycle)
        previous = self.compute_tracker.optimizer_steps
        for offset in range(0, steps, 50):
            count = min(50, steps - offset)
            VARAV2Trainer._train_v2_steps(self, batch, count, cycle, phase, probe, applied)
            self._progress(phase, cycle)
        if self.compute_tracker.optimizer_steps - previous != steps:
            raise RuntimeError(f"Truncated optimizer phase {phase}")
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise FloatingPointError("Nonfinite model")

    def flush(self):
        super().flush()
        save_json(self.diagnostic_records, self.run_dir / "regional_diagnostics.json")

    def _record_final_plot_data(self, X, Y, maps, streamline_x, streamline_y, streamline_u, streamline_v):
        profile = self.benchmark.profile_reference_np()
        with torch.no_grad():
            for index, component in enumerate(("u", "v")):
                coords = torch.as_tensor(profile[f"{component}_xy"], device=self.device, dtype=torch.float32)
                profile[f"{component}_pred"] = self.model(coords)[:, index:index + 1].cpu().numpy()
        np.savez_compressed(
            self.run_dir / "final_figure_data.npz", X=X, Y=Y,
            streamline_x=streamline_x, streamline_y=streamline_y,
            streamline_u=streamline_u, streamline_v=streamline_v,
            **{f"grid_{name}": value for name, value in maps.items() if isinstance(value, np.ndarray)},
            **{f"ghia_{name}": value for name, value in profile.items()},
        )

    def run(self):
        journal = self.run_dir / "physical_calls.csv"
        with journal.open("x", encoding="utf-8", buffering=1) as self._step_journal:
            self._step_journal.write("physical,committed,trajectory_step,block,phase\n")
            try:
                manifest = super().run()
                strict_metrics(manifest["metrics"], SCORE_METRICS)
                return manifest
            finally:
                self._step_journal.flush()
                self._step_journal = None
