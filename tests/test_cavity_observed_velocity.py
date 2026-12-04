"""Non-training verification of the observed-cavity protocol."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.cavity_observed_progress import SweepProgress
from scripts.package_cavity_observed_velocity import build_archive, paired_results
from scripts.verify_cavity_observed_zip import verify
from src.controllers.v2_controller import V2ControllerConfig, VARAV2Controller
from src.diagnostics.weak_region_detector import WeakRegion
from src.losses.base_losses import compute_pointwise_losses, weighted_sum
from src.training.cavity_full_guard_revision import CONFIG as INHERITED, file_hash, state_hash
from src.training.cavity_observed_channels import (
    CHANNELS, REGION, WALL, bounded_shortlist, fixed_composite, pointwise, reduced_losses,
)
from src.training.cavity_observed_revision import (
    GUARDS, METHODS, OBS_COMPONENTS, SCORE_METRICS, SEEDS, ObservedCavityTrainer,
    arm_config, resolved_config, strict_metrics,
)
from src.training.cavity_observed_storage import (
    REFERENCES, REQUIRED_ARTIFACTS, SEAL, arm_identity, arm_path, atomic_json,
    audit_suite, digest, file_manifest, select_completed,
)
from src.utils.config import load_config
from src.utils.seed import set_seed


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def trainer_at(tmp_path, method, seed=2):
    path = tmp_path / method
    return ObservedCavityTrainer(arm_config(resolved_config(), seed, method, path, "cpu"), method)


def test_nonuniform_neutral_objective_gradient_and_effective_routes(tmp_path):
    trainer = trainer_at(tmp_path, METHODS[2])
    batch = {
        "xy_f": torch.tensor([[.15, .2], [.12, .2], [.66, .51], [.9, .8]]),
        "xy_bc": torch.tensor([[0., 1.], [.15, 1.], [.62, 1.], [.83, 1.],
                               [0., .66], [0., .1], [.2, 0.], [.7, 0.]]),
        "xy_data": torch.tensor([[.1, .1], [.12, .1], [.2, .2], [.7, .6], [.95, .9]]),
        "targets_data": {"u": torch.tensor([[1.], [2.], [3.], [1.], [-2.]]),
                         "v": torch.tensor([[0.], [.2], [.4], [.8], [1.]])},
    }
    old = compute_pointwise_losses(trainer.model, batch, trainer.benchmark, True,
                                  "pseudo_huber", regularization_config=trainer._active_loss_config())
    weights = trainer.config["training"]["weights"]
    expected = weighted_sum({k: v.mean() if v.numel() else v.new_zeros(()) for k, v in old.items()},
                            load_config(INHERITED)["training"]["weights"]) + trainer.pressure_gauge_loss()
    values, wall_coords = pointwise(trainer, batch, "pseudo_huber", 1.0)
    assert wall_coords["bc_right_u"].numel() == 0
    assert [0., 1.] in wall_coords["bc_top_u"].tolist()
    assert [0., 1.] in wall_coords["bc_left_u"].tolist()

    def reduced(profiles):
        return reduced_losses(values, wall_coords, batch, trainer.patch_grid, profiles,
                              trainer.wall_weights, trainer.weight_bounds)

    neutral = reduced({name: np.ones(16) for name in CHANNELS.values()})
    objective = weighted_sum(neutral, weights) + trainer.pressure_gauge_loss()
    torch.testing.assert_close(objective, expected, rtol=2e-7, atol=2e-7)
    parameters = list(trainer.model.parameters())
    for left, right in zip(torch.autograd.grad(objective, parameters, retain_graph=True),
                           torch.autograd.grad(expected, parameters, retain_graph=True)):
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-6)
    frame = np.full(16, .95)
    frame[0] = 1.75
    for component in ("u", "v"):
        term = f"cfd_{component}_mse"
        changed = reduced({term: frame})
        assert not torch.isclose(changed[term], neutral[term])
        assert all(torch.equal(changed[name], value) for name, value in neutral.items() if name != term)
    frame = np.full(16, .95)
    frame[12] = 1.75
    assert not torch.isclose(reduced({WALL: frame})[WALL], neutral[WALL])
    assert torch.equal(reduced({WALL: np.ones(16)})[WALL], old[WALL].mean())
    empty = {**batch, "xy_bc": batch["xy_bc"][:0]}
    empty_values, empty_coords = pointwise(trainer, empty, "pseudo_huber", 1.0)
    assert reduced_losses(empty_values, empty_coords, empty, trainer.patch_grid, {WALL: frame},
                          trainer.wall_weights, trainer.weight_bounds)[WALL].item() == 0


def test_label_permutation_and_coverage():
    raw = np.arange(1, 113, dtype=float).reshape(7, 16)
    support = (raw % 3) != 0
    scales = np.arange(1, 8, dtype=float)
    permutation = [6, 2, 4, 3, 0, 1, 5]
    score = fixed_composite(raw, support, scales)
    assert np.array_equal(score, fixed_composite(raw[permutation], support[permutation], scales[permutation]))
    controller = VARAV2Controller(V2ControllerConfig(num_patches=16))
    weak = [WeakRegion(index, name, float(index + 1), .5, (0, 1, 0, 1, None, None), "mixed")
            for index, name in enumerate(CHANNELS)]

    def effective(candidate):
        return candidate.patch_id, candidate.action_type, tuple(candidate.loss_names)

    coverage = [proposal for block in range(16)
                for proposal in bounded_shortlist(controller, weak, block, CHANNELS, effective, False)]
    assert {proposal.variable for proposal in coverage} == set(CHANNELS)
    assert {proposal.action_type for proposal in coverage} == {"local_loss", "sampling", "joint"}
    swapped = dict(zip(CHANNELS, reversed(tuple(CHANNELS))))
    renamed_weak = [replace(region, variable=swapped[region.variable]) for region in weak]
    renamed_routes = {swapped[name]: route for name, route in CHANNELS.items()}
    first = bounded_shortlist(controller, weak, 0, CHANNELS, effective, False)
    second = bounded_shortlist(controller, renamed_weak, 0, renamed_routes, effective, False)
    local_routes = lambda rows: [(row.patch_id, row.loss_names) for row in rows if row.loss_names]
    assert local_routes(first) != local_routes(second)

    def region_keys(values):
        regions = [replace(weak[0], patch_id=patch, variable=REGION, severity=values[patch])
                   for patch in np.argsort(values)[-4:]]
        rows = bounded_shortlist(controller, regions, 0, {REGION: REGION}, effective, True)
        return [(row.key(), row.loss_names) for row in rows]

    assert region_keys(score) == region_keys(fixed_composite(raw[permutation], support[permutation], scales[permutation]))
    assert all(name.startswith(REGION) for name, _ in region_keys(score))


def test_guards_screen_and_read_only_probe_diagnostics(tmp_path):
    trainer = trainer_at(tmp_path, METHODS[1])
    _, raw, names, weak, coords = trainer._diagnose_reference_free()
    assert names == [REGION]
    before = trainer.snapshot()
    trainer._diagnose_reference_free(False)
    assert state_hash(before) == state_hash(trainer.snapshot())
    guard = trainer._guard_metrics(coords)
    assert set(guard) == {*GUARDS, *OBS_COMPONENTS}
    assert guard["cfd_velocity_mse_sparse"] == pytest.approx(sum(guard[k] for k in OBS_COMPONENTS))
    assert not trainer.benchmark.has_profile_reference and not trainer.benchmark.has_reference
    candidates = trainer._shortlist(weak, 0, trainer.initial_batch())
    assert any(candidate.action_type == "local_loss" for candidate in candidates)
    influence = trainer._candidate_influence(candidates)
    assert set(influence) == {candidate.key() for candidate in candidates}
    assert all(row["target_gradient_norm"] > 0
               for row in trainer.diagnostic_records[-1]["gradient_screen"].values())
    candidate = candidates[0]
    assert trainer.v2_controller.evaluate(candidate, 1., .97, guard, guard, update_state=False)[0]
    harmed = {**guard, "cfd_velocity_mse_sparse": guard["cfd_velocity_mse_sparse"] * 1.03}
    accepted, decision = trainer.v2_controller.evaluate(candidate, 1., .97, guard, harmed,
                                                      target_threshold=.005, guard_threshold=.02, update_state=False)
    assert not accepted and decision["rollback_reason"] == "pareto_guard_violation"
    with pytest.raises(KeyError):
        strict_metrics({}, GUARDS)
    with pytest.raises(FloatingPointError):
        strict_metrics({**guard, GUARDS[0]: np.nan}, GUARDS)
    detector = trainer.weak_detector
    history = deepcopy(detector._history)
    detector.detect(raw, names, trainer.patch_grid, update_history=False)
    assert detector._history == history


def test_forced_neutral_snapshot_sampler_and_schedule_parity(tmp_path):
    trainers = [trainer_at(tmp_path, method) for method in METHODS]

    def artificial_update(trainer, batch, steps):
        for _ in range(steps):
            trainer.optimizer.zero_grad(set_to_none=True)
            parameter = next(trainer.model.parameters())
            parameter.grad = torch.full_like(parameter, .03) + batch["xy_f"].mean() * .001
            trainer.prepare_optimizer_step()
            trainer.optimizer.step()
            trainer.global_step += 1
            random.random()
            np.random.random()
            torch.rand(1)

    def path(trainer, probes):
        batch = trainer.initial_batch()
        artificial_update(trainer, batch, 1)
        state = trainer.snapshot()
        original = state_hash(state)
        next_batch = trainer._resample_v2_batch({}, None)
        artificial_update(trainer, next_batch, 2)
        kept = trainer.snapshot()
        if probes:
            for _ in range(2):
                trainer.restore(state)
                assert state_hash(trainer.snapshot()) == original
                trial = trainer._resample_v2_batch({}, None)
                artificial_update(trainer, trial, 2)
                trainer.model.eval()
                trainer.weak_detector._history[("synthetic", 0)] += 1
                trainer.v2_controller.state.sampling_mass[0] = .2
                assert state_hash(state) == original
            trainer.restore(kept)
            assert state_hash(trainer.snapshot()) == state_hash(kept)
        return (state_hash(batch), state_hash(next_batch), trainer.initial_hash,
                trainer.sparse_manifest["combined_sparse_dataset_sha256"], state_hash(trainer.snapshot()))

    set_seed(trainers[0].seed)
    vanilla = path(trainers[0], False)
    for trainer in trainers[1:]:
        set_seed(trainer.seed)
        assert path(trainer, True) == vanilla


def test_progress_only_advances_on_commit_and_verified_restart():
    p = SweepProgress()
    p.consume({"kind": "inventory", "completed_arms": 14, "committed": 56000, "physical": 56400})
    p.consume({"kind": "arm_started", "seed": 4, "method": METHODS[2]})
    p.consume({"kind": "progress", "committed": 50, "suite_physical": 56450, "phase": "warmup"})
    p.consume({"kind": "progress", "committed": 50, "suite_physical": 56460, "phase": "neutral_probe"})
    assert p.bars == (56050, 14, 50) and p.physical == 56460
    p.consume({"kind": "progress", "committed": 60, "suite_physical": 56470, "phase": "retained_probe"})
    assert p.bars == (56060, 14, 60)
    p.consume({"kind": "arm_finished_pending_verification", "committed": 4000})
    p.consume({"kind": "suite_failed", "error": "synthetic interruption"})
    assert p.bars == (59999, 14, 3999) and p.error
    p = SweepProgress()
    p.consume({"kind": "inventory", "completed_arms": 15, "committed": 60000, "physical": 60600})
    assert p.bars[0] == 59999
    p.consume({"kind": "suite_verified", "completed_arms": 15, "physical": 60600})
    assert p.bars[:2] == (60000, 15)


def test_verified_resume_and_synthetic_supplement(tmp_path):
    cfg = resolved_config()
    suite = tmp_path / "suite"
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    identity = {"source_sha": sha, "resolved_config_sha256": digest(cfg),
                "references": {name: {"working_sha256": file_hash(name)} for name in REFERENCES}}
    sparse = {"selected_indices": np.arange(1279), "coordinates": np.full((1279, 2), .3),
              "u_targets": np.full((1279, 1), 2.), "v_targets": np.full((1279, 1), 4.)}
    reference_sha = identity["references"][REFERENCES[0]]["working_sha256"]
    model = {"dummy": torch.ones(8707)}
    observed = {}
    for seed in SEEDS:
        for i, method in enumerate(METHODS):
            path = arm_path(suite, seed, method) / "attempt-synthetic"
            path.mkdir(parents=True)
            expected = arm_identity(cfg, identity, path, seed, method)
            atomic_json(path / "attempt.json", {"identity": expected})
            torch.save({"epoch": 4000, "model_state": model}, path / "model.pt")
            (path / "checkpoints").mkdir()
            (path / "model.pt").replace(path / "checkpoints/final.pt")
            np.savez(path / "sparse_dataset.npz", **sparse)
            coords = np.array([[.25, .25], [.5, .5], [.75, .75]])
            np.savez(path / "final_figure_data.npz", **{
                f"ghia_{component}_{name}": array
                for component in ("u", "v")
                for name, array in (("xy", coords), ("pred", np.array([1., 2., 3.])),
                                    ("ref", np.array([1.1, 2.1, 3.1])))
            })
            work = {"committed_steps": 4000, "total_optimizer_calls": 4000, "discarded_branch_steps": 0,
                    "rollback_optimizer_steps": 0, "action_probe_steps": 0, "retained_probe_steps": 0,
                    "neutral_probe_steps": 0, "regional_forwards": (16 if i else 0)}
            manifest = {
                "method": method, "seed": seed, "completed": True, "parameter_count": 8707,
                "config": arm_config(cfg, seed, method, path),
                "final_state_rule": "final_committed_adam", "guard_active": i != 0,
                "initial_model_sha256": "shared", "final_model_sha256": state_hash(model),
                "final_checkpoint_sha256": file_hash(path / "checkpoints/final.pt"),
                "metrics": {key: (1. + seed / 50 + (i - 1) * ((seed % 3) - 1) / 10)
                            for key in SCORE_METRICS},
                "compute": work, "guard_execution": {"accepted": 0, "rejected": 0},
                "boundary_schedule_hashes": ["shared"] * 20, "trajectory_batch_schedule": list(range(20)),
                "sparse": {"eligible_count": 63940, "selected_count": 1279, "pool_seed": seed,
                           "source_cfd_sha256": reference_sha,
                           "combined_sparse_dataset_sha256": state_hash({**sparse, "source_cfd_sha256": reference_sha}),
                           **{name + "_sha256": state_hash(value) for name, value in sparse.items()}},
                **{key: False for key in ("sparse_polish", "repair", "restore_best",
                                          "early_stopping", "controller_reference_access")},
            }
            atomic_json(path / "revision_manifest.json", manifest)
            atomic_json(path / "retained_batches.json", [{"start_step": block * 200, "interior_sha256": str(block),
                        "boundary_sha256": "b", "observations_sha256": "d", "neutral_sampling": True}
                       for block in range(20)])
            (path / "physical_calls.csv").write_text(
                "physical,committed,trajectory_step,block,phase\n" +
                "".join(f"{n},{n},{n},0,warmup\n" for n in range(1, 4001)), encoding="utf8")
            for name in REQUIRED_ARTIFACTS:
                if not (path / name).exists():
                    (path / name).parent.mkdir(parents=True, exist_ok=True)
                    (path / name).write_text("[]" if name != "events.jsonl" else "", encoding="utf8")
            atomic_json(path / SEAL, {"identity": expected, "attempt": path.name, "files": file_manifest(path)})
            observed[seed, method] = path
    audit, selected = audit_suite(suite, cfg, identity)
    assert audit["passed"], [row for row in audit["checks"] if not row["passed"]]
    paired, summary = paired_results(selected)
    assert len(paired[paired.primary]) == 10 and len(summary[summary.primary]) == 2
    assert {"loss", "tie", "win"} <= set(paired.outcome)
    target = observed[2, METHODS[1]]
    bad = deepcopy(identity)
    bad["resolved_config_sha256"] = "changed"
    assert select_completed(suite, cfg, bad, 2, METHODS[1])[0] is None
    original = (target / "summary.json").read_bytes()
    (target / "summary.json").write_text("altered", encoding="utf-8")
    assert select_completed(suite, cfg, identity, 2, METHODS[1])[0] is None
    (target / "summary.json").write_bytes(original)
    interrupted = arm_path(suite, 3, METHODS[2]) / "attempt-interrupted"
    interrupted.mkdir()
    (interrupted / "physical_calls.csv").write_bytes(b"physical,committed,trajectory_step,block,phase\n1,0,1,0,neutral_probe\n2")
    result = build_archive(suite, cfg, identity)
    archive = Path(result["zip"])
    assert verify(archive) == result == build_archive(suite, cfg, identity)
    with zipfile.ZipFile(archive) as bundle:
        import json
        costs = json.loads(bundle.read("compute/attempt_costs.json"))
        assert any(row["count"] == 1 and row["partial_record"] and not row["selected"] for row in costs)
        assert json.loads(bundle.read("guard_evidence/intervention_trace.json"))["trace"] is None
        assert len(pd.read_csv(bundle.open("results/primary_vs_vanilla.csv"))) == 5
    broken = tmp_path / "altered.zip"
    with zipfile.ZipFile(archive) as bundle, zipfile.ZipFile(broken, "w") as output:
        for name in bundle.namelist():
            output.writestr(name, b"changed" if name == "README.md" else bundle.read(name))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify(broken)
