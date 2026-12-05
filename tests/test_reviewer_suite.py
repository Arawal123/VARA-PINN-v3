
"""Targeted regressions for reviewer policy, numerical and workflow contrasts."""
from copy import deepcopy
from pathlib import Path
import json
import zipfile

import numpy as np
import pytest
import torch

from scripts.run_reviewer_suite import freeze_read, freeze_write, package, run_jobs
from scripts.verify_reviewer_suite import verify_archive
from src.baseline_comparisons.numerical_operators import finite_difference, least_squares_difference
from src.baseline_comparisons.pars import allocate_budget, pareto_fronts, pareto_weights
from src.baseline_comparisons.protocol import load_config, source_hashes
from src.baseline_comparisons.region_policy import pooled_severity
from src.baseline_comparisons.reviewer_protocol import decision_audit, make_plan, report
from src.baseline_comparisons.runner import ComparisonRun
from src.baseline_comparisons.statistics import paired_effect
from src.controllers.v2_controller import VARAV2Controller, V2Candidate, V2ControllerConfig
from src.training.kovasznay_v2_publication import digest, runtime_info


@pytest.fixture(autouse=True)
def tiny_runtime():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


DEFAULTS = dict(checkpoint_every=5)
POLICY = dict(checkpoint_every=5, pars_openreview=dict(population=4, generations=2, window=5, objective_points=6))


def test_allen_cahn_publication_materializes_and_pairs_507_sparse_observations(tmp_path):
    cfg = load_config("allen_cahn", 0, "cpu")
    assert cfg["training"]["n_sparse_data"] == 507
    assert cfg["controller_v2"]["total_steps"] == 4000
    vanilla = ComparisonRun(cfg, "vanilla", tmp_path / "vanilla")
    full = ComparisonRun(cfg, "vara_v2", tmp_path / "full")
    assert len(vanilla.backend.sparse_coordinates) == len(full.backend.sparse_coordinates) == 507
    assert vanilla.fair["observation_hash"] == full.fair["observation_hash"]
    assert load_config("allen_cahn", 999, "cpu", smoke=True)["training"]["n_sparse_data"] == 8


def test_legacy_no_guard_exports_actual_controller_flags(tmp_path):
    cfg = load_config("allen_cahn", 999, "cpu", smoke=True)
    run = ComparisonRun(cfg, "ac_legacy_no_guard", tmp_path / "legacy", smoke=True)
    exported = json.loads((run.path / "resolved_config.json").read_text())
    controller = exported["effective_controller"]
    assert not controller["counterfactual_probe_enabled"]
    assert not controller["gradient_prefilter_enabled"]
    assert not controller["rollback_enabled"]


def test_veto_removes_only_component_rejection():
    settings = dict(num_patches=4, guard_metrics=("boundary_condition_error",))
    on = VARAV2Controller(V2ControllerConfig(**settings))
    off = VARAV2Controller(V2ControllerConfig(**settings, component_guard_veto_enabled=False))
    candidate = V2Candidate("continuity_residual", 0, "sampling", ["continuity"], 2., 1, 0.)
    for target, after, mode, expected in ((.98, 1.03, "counterfactual", (False, True)),
            (.998, 1.03, "counterfactual", (False, False)),
            (.98, 1.01, "counterfactual", (True, True)),
            (.98, 1.03, "temporal", (False, False))):
        results = [x.evaluate(candidate, 1., target, {"boundary_condition_error": 1.},
                    {"boundary_condition_error": after}, target_threshold=.005, guard_threshold=.02,
                    comparison_mode=mode, update_state=False) for x in (on, off)]
        assert tuple(x[0] for x in results) == expected
        for name in ("observed_target_improvement", "guard_changes", "guard_noise", "target_noise"):
            assert results[0][1][name] == results[1][1][name]
    historical = dict(candidate.to_record(), accepted=False, prefiltered=False, block=0,
                      rollback_reason="pareto_guard_violation", comparison_mode="temporal_no_rollback",
                      guard_changes={"boundary_condition_error": .03}, guard_noise={"boundary_condition_error": .02})
    assert decision_audit([historical])["counts"] == {"unguarded_actions_applied": 1}
    assert not decision_audit([historical])["veto_examples"]


def test_region_only_proposal_is_symmetric_and_changes_actual_sampler_and_loss(tmp_path):
    cfg = load_config("kovasznay", 999, "cpu", True)
    run = ComparisonRun(cfg, "region_only", tmp_path / "pooled", POLICY, True)
    t = run.backend
    names = ["continuity_residual", "momentum_u_residual", "momentum_v_residual",
             "boundary_mismatch", "sparse_u_mismatch", "sparse_v_mismatch", "sparse_p_mismatch"]
    default = t.initial_batch()
    region = int(t.patch_grid.assign_torch(default["xy_f"])[0])
    scores = np.ones((len(names), t.patch_grid.num_patches))
    scores[1, region], scores[-1, region] = 12, 10
    scores[0, (region + 1) % scores.shape[1]] = 9
    permutation = [6, 0, 2, 5, 4, 1, 3]
    np.testing.assert_array_equal(pooled_severity(scores), pooled_severity(scores[permutation]))
    detector = deepcopy(t.weak_detector)
    regions, candidates = t._rank_publication_candidates(names, scores, scores, {})
    t.weak_detector = detector
    _, reordered = t._rank_publication_candidates([names[i] for i in permutation],
                                                      scores[permutation], scores[permutation], {})
    assert regions[0].patch_id == region
    assert [c.loss_names for c in candidates] == [c.loss_names for c in reordered]
    assert all(c.variable == "pooled_region" for c in candidates)
    candidate = next(c for c in candidates if c.action_type == "joint" and c.patch_id == region)
    state = t._snapshot()
    original, _, _ = t.loss(default)
    neutral = t.initial_batch()["xy_f"]
    t._restore(state)
    t.v2_controller.apply(candidate)
    with torch.no_grad():
        per_loss = [t.v2_controller.state.multiplier(n)[region] - 1 for n in candidate.loss_names]
    assert len(per_loss) >= 3 and min(per_loss) > 0
    assert per_loss == pytest.approx([per_loss[0]] * len(per_loss))
    assert sum(per_loss) == pytest.approx(.5 * t.v2_controller.trust_radius * scores.shape[1] / 2)
    assert not torch.equal(t.initial_batch()["xy_f"], neutral)
    modified, _, _ = t.loss(default)
    assert not torch.equal(modified, original)
    assert t.v2_controller.config.component_guard_veto_enabled
    assert t.v2_controller.config.gradient_prefilter_enabled


def test_pars_equations_budget_and_real_update(tmp_path):
    values = np.array([[1., 3.], [3., 1.], [4., 4.]])
    assert next(pareto_fronts(values)).tolist() == [0, 1]
    assert pareto_weights(values[:2], np.array([2., 4.]), np.ones(2)) == pytest.approx(
        2 * np.exp([.5, 1.]) / np.exp([.5, 1.]).sum())
    assert allocate_budget(np.array([0., .2, .8]), 17).tolist() == [1, 4, 12]
    cfg = load_config("allen_cahn", 999, "cpu", True)
    trainer = ComparisonRun(cfg, "pars_openreview", tmp_path / "pars", POLICY, True)
    result = trainer.run()
    assert result["compute"]["counts"]["evolutionary_objective_evaluations"] == 24
    updates = json.loads((tmp_path / "pars" / "policy_updates.json").read_text())
    assert len(updates) == 2
    for update in updates:
        assert sum(update["region_counts"]) == cfg["training"]["n_collocation"]
        assert sum(update["weights"]) == pytest.approx(6.)
    assert trainer.fair["initialization_hash"] != digest(trainer.model.state_dict())


def test_ropinn_calibration_changes_next_actual_adam_update(tmp_path):
    cfg = load_config("allen_cahn", 999, "cpu", True)
    calibrated = ComparisonRun(cfg, "ropinn", tmp_path / "calibrated", POLICY, True)
    fixed = ComparisonRun(cfg, "ropinn", tmp_path / "fixed", POLICY, True)
    fixed.ropinn.calibrate = lambda gradients: None
    for run in (calibrated, fixed):
        run.resample()
        run.train_step()
        run.train_step()
    assert digest(calibrated.model.state_dict()) == digest(fixed.model.state_dict())
    history = np.stack(calibrated.ropinn.history)
    variability = (history.std(axis=0) / (np.abs(history).mean(axis=0) + 1e-6)).mean()
    expected = np.clip(1e-4 / variability, 0., .01)
    assert calibrated.ropinn.radius == pytest.approx(expected)
    assert calibrated.ropinn.radius != pytest.approx(fixed.ropinn.radius)
    calibrated.train_step()
    fixed.train_step()
    assert calibrated.logs[-1]["ropinn_radius"] == pytest.approx(expected)
    assert digest(calibrated.optimizer.state_dict()) != digest(fixed.optimizer.state_dict())


class AnalyticFlow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.amplitude = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))

    def forward(self, x):
        a, b = x.unbind(1)
        return self.amplitude * torch.stack([torch.sin(a) + b*b, a*a - torch.cos(b), a-3*b], dim=1)


@pytest.mark.parametrize("operator", ["fd", "lsfd"])
def test_numerical_operators_signed_derivatives_walls_and_gradients(operator):
    errors = []
    flow = AnalyticFlow()
    for n in (10, 19):
        axis = torch.linspace(0., 1., n, dtype=torch.float64)
        xy = torch.cartesian_prod(axis, axis)
        x, y = xy.unbind(1)
        stencil = (finite_difference(xy, (0., 1., 0., 1.), 1./(2*n)) if operator == "fd"
                   else least_squares_difference(xy))
        base, d = stencil.derivatives(flow, xy)
        derivative = torch.stack([
            torch.stack([x.cos(), 2*x, torch.ones_like(x)], dim=1),
            torch.stack([2*y, y.sin(), -3*torch.ones_like(y)], dim=1),
            torch.stack([-x.sin(), 2*torch.ones_like(x), torch.zeros_like(x)], dim=1),
            torch.stack([2*torch.ones_like(y), y.cos(), torch.zeros_like(y)], dim=1)
        ], dim=1)
        errors.append(float((d.detach()-derivative).abs().max()))
        assert stencil.condition_max < 1e5
        if operator == "fd":
            assert stencil.closure_centers > 0 and torch.all((0. <= stencil.support) & (stencil.support <= 1.))
        else:
            assert (stencil.neighbors != torch.arange(len(xy))[:, None]).all()
        result = stencil.residuals(flow, xy, .025)
        exact_u = base[:, 0]*x.cos() + base[:, 1]*2*y + 1 - .025*(-x.sin()+2)
        exact_v = base[:, 0]*2*x + base[:, 1]*y.sin() - 3 - .025*(2+y.cos())
        exact_c = x.cos()+y.sin()
        exact_loss = sum(term.square().mean() for term in (exact_u, exact_v, exact_c))
        # Pressure and derivatives scale by the same model trainable parameter.
        a = flow.amplitude
        analytic_u = base[:, 0]*(a*x.cos()) + base[:, 1]*(2*a*y) + a - .025*a*(-x.sin()+2)
        analytic_v = base[:, 0]*(2*a*x) + base[:, 1]*(a*y.sin()) - 3*a - .025*a*(2+y.cos())
        analytic_loss = (analytic_u.square()+analytic_v.square()+(a*exact_c).square()).mean()
        numerical_loss = sum(value.square().mean() for value in result.values())
        assert float(numerical_loss.detach()) == pytest.approx(float(exact_loss.detach()), rel=.03)
        expected_grad, = torch.autograd.grad(analytic_loss, a)
        gradient, = torch.autograd.grad(numerical_loss, a)
        assert float(gradient) == pytest.approx(float(expected_grad), rel=.03)
    assert errors[1] < .55*errors[0]


@pytest.mark.parametrize("benchmark,method", [
    ("allen_cahn", "pars_openreview"), ("kovasznay", "region_only"), ("kovasznay", "lsfd")])
def test_new_arm_replays_from_checkpoint(tmp_path, benchmark, method):
    cfg = load_config(benchmark, 999, "cpu", True)
    full = ComparisonRun(cfg, method, tmp_path / "full", POLICY, True)
    full.run()
    partial = ComparisonRun(cfg, method, tmp_path / "replay", POLICY, True)
    checkpoint = partial.checkpoint
    def interrupt(active=False):
        checkpoint(active)
        if partial.step >= 5:
            raise KeyboardInterrupt()
    partial.checkpoint = interrupt
    with pytest.raises(KeyboardInterrupt):
        partial.run()
    resumed = ComparisonRun(cfg, method, tmp_path / "replay", POLICY, True, resume=True)
    resumed.run()
    assert digest(full.model.state_dict()) == digest(resumed.model.state_dict())
    assert digest(full.optimizer.state_dict()) == digest(resumed.optimizer.state_dict())
    assert full.compute.counts == resumed.compute.counts


def test_exact_statistics_ties_missing_denominator_and_degenerate_variance():
    result = paired_effect([0, 1, 3], [0, 2, 2], resamples=50)
    assert result["seedwise_percent_gains"] == [None, 50., -50.]
    assert result["valid_percent_denominators"] == 2
    assert (result["favorable"], result["ties"], result["unfavorable"]) == (1, 1, 1)
    assert result["exact_sign_flip_p"] == 1.
    assert paired_effect([0, 0], [0, 0], resamples=50)["ratio_of_means"] is None
    assert paired_effect([1, 1], [2, 2], resamples=50)["paired_cohen_dz"] is None
    with pytest.raises(ValueError):
        paired_effect([1.], [1.])


def test_pilot_uses_diagnostics_only_and_freeze_roundtrip(tmp_path, monkeypatch):
    cfg = load_config("allen_cahn", 999, "cpu", True)
    run = ComparisonRun(cfg, "vanilla", tmp_path / "mini_pilot", POLICY, True, pilot=True)
    def forbidden():
        raise AssertionError("Pilot accessed the held-out evaluator")
    monkeypatch.setattr(run, "evaluate", forbidden)
    result = run.run()
    assert set(result["pilot_scales"]) == set(result["metrics"])
    runtime = runtime_info(torch.device("cpu"))
    plan = make_plan("allen_cahn", "pilot", ["core"], "five", DEFAULTS, commit="test-commit",
                     sources={}, runtime=runtime)
    rows = [dict(seed=j["seed"], arm=j["arm"], status="COMPLETE", summary=result) for j in plan["jobs"]]
    for row in rows:
        if row["arm"] == "ropinn--alternative":
            row["status"] = "FAILED"
    path, freeze = freeze_write(tmp_path, plan, rows)
    assert freeze_read(path, "allen_cahn", "test-commit", {}, runtime) == freeze
    assert freeze["selected"]["ropinn"]["candidate"] == "default"
    with pytest.raises(ValueError, match="runtime mismatch"):
        freeze_read(path, "allen_cahn", "test-commit", {}, {**runtime, "gpu": "changed"})
    path.write_text(path.read_text().replace('"candidate": "default"', '"candidate": "alternative"', 1))
    with pytest.raises(ValueError, match="hash mismatch"):
        freeze_read(path, "allen_cahn", "test-commit", {}, runtime)


def test_suite_partial_archive_resumes_and_does_not_drop_blocked(tmp_path):
    source = source_hashes()
    import subprocess
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan = make_plan("allen_cahn", "smoke", ["core"], "five", DEFAULTS, commit=commit,
                     sources=source, runtime=runtime_info(torch.device("cpu")))
    rows = run_jobs(tmp_path, plan, None)
    paths = {row["arm"]: row.get("path") for row in rows}
    assert all(paths[arm] for arm in paths if arm != "pars")
    assert len(rows) == 8
    rerun = run_jobs(tmp_path, plan, None)
    assert paths == {row["arm"]: row.get("path") for row in rerun}
    work = next(r["summary"] for r in rows if r["arm"] == "vanilla_extra_work")
    assert work["committed_steps"] == work["work_reference"]["model_optimizer_calls"]
    packed = tmp_path / "smoke.zip"
    assert package(tmp_path, packed, plan, rerun)["coverage"] == "PARTIAL"
    assert verify_archive(packed)["panel_status"] == {"core": "PARTIAL"}
    with zipfile.ZipFile(packed) as raw, zipfile.ZipFile(tmp_path / "tampered.zip", "w") as output:
        for name in raw.namelist():
            output.writestr(name, b"{}" if name == "paired_report.json" else raw.read(name))
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_archive(tmp_path / "tampered.zip")


def test_reviewer_primary_and_subset_plans_share_the_frozen_reference():
    plan = make_plan("allen_cahn", "final", ["all"], "ten", DEFAULTS, commit="fixture",
                     sources={}, runtime={"device": "cuda"})
    assert plan["known_final_seeds"] == list(range(5))
    assert plan["fresh_final_seeds"] == list(range(5, 10))
    assert plan["panels"]["sensitivity"]["seeds"] == [0, 1, 2]
    assert len([job for job in plan["jobs"] if job["arm"] == "vara_v2"]) == 10
    assert plan["panels"]["core"]["primary"]
    missing = [dict(seed=j["seed"], arm=j["arm"], status="UNAVAILABLE" if j["arm"] == "pars"
                    else "INCOMPLETE") for j in plan["jobs"]]
    result = report(plan, missing, lambda row: None)
    assert result["panels"]["core"]["arms"]["pars"]["9"] == "UNAVAILABLE"
    assert result["panels"]["core"]["contrasts"]["ropinn"]["inference"] is None

def test_real_tiny_pilot_freezes_and_regenerates_from_archive(tmp_path, monkeypatch):
    import subprocess
    import scripts.run_reviewer_suite as cli
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    runtime = runtime_info(torch.device("cpu"))
    plan = make_plan("kovasznay", "pilot", ["core"], "five", DEFAULTS, commit=commit,
                     sources=source_hashes(), runtime=runtime)
    plan["panels"] = {name: plan["panels"][name] for name in ("vanilla", "fd")}
    plan["jobs"] = [dict(job, step_cap=12) for job in plan["jobs"] if job["method"] in plan["panels"]]
    monkeypatch.setattr(cli, "load_config", lambda benchmark, seed, device, smoke:
                        load_config(benchmark, seed, device, True))
    rows = run_jobs(tmp_path, plan, None)
    assert len(rows) == 6 and all(row["status"] == "COMPLETE" for row in rows)
    _, freeze = freeze_write(tmp_path, plan, rows)
    out = tmp_path / "pilot.zip"
    assert package(tmp_path, out, plan, rows, freeze)["evidence_status"] == "reference_free_development"
    assert verify_archive(out)["coverage"] == "COMPLETE"
