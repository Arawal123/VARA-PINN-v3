"""Synthetic backtracking checks with scalar losses and a fixed optimizer direction."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from scripts.ad_backtracking_progress import SuiteProgress
from scripts.run_ad_v2_forced_neutral import state_hash
from src.pde_generalization import ad_stability_trainer as module
from src.pde_generalization.ad_stability_trainer import ADStabilityTrainer
from src.pde_generalization.ad_step_audit import BACKTRACKING_FRACTIONS, BACKTRACKING_PROTOCOL, attempt_counts


CONFIGS = Path(__file__).resolve().parents[1] / "configs/pde_generalization"


def scalar_trainer(direction):
    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.position = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    class FixedAdamDirection:
        def __init__(self, position):
            self.position = position
            self.calls = 0
            self.clipped_gradient = None

        def zero_grad(self, **kwargs):
            self.position.grad = None

        def step(self):
            self.calls += 1
            self.clipped_gradient = float(self.position.grad)
            with torch.no_grad():
                self.position.add_(direction)

    t = object.__new__(ADStabilityTrainer)
    t.model = Scalar()
    t.optimizer = FixedAdamDirection(t.model.position)
    t.config = {"training": {"gradient_clip": 0.25, "lr": 1.0}, "controller_v2": {"total_steps": 4000}}
    t.revision = {"armijo_step_safeguard": True, "step_fractions": BACKTRACKING_FRACTIONS,
                  "armijo_coefficient": 1e-4}
    t.protocol_revision = BACKTRACKING_PROTOCOL
    t.backtracking = True
    t.mode, t.seed, t.controller = "vanilla", 0, None
    t.weights = t.patch_grid = t.benchmark = None
    t.objective_evaluation_count = t.safeguard_objective_evaluations = 0
    t.applied_optimizer_steps = t.optimizer_step_calls = t.progress_committed_steps = 0
    t.noop_parameter_steps = t.accepted_parameter_steps = 0
    t.loss_rows, t.step_audit = [], []
    return t


def test_frozen_config_only_changes_identity_and_trial_cap():
    base = yaml.safe_load((CONFIGS / "advection_diffusion_v2_stable.yaml").read_text())
    revision = yaml.safe_load((CONFIGS / "advection_diffusion_v2_backtracking.yaml").read_text())
    assert revision["protocol_revision"] == BACKTRACKING_PROTOCOL
    assert tuple(revision["ad_stability_revision"]["step_fractions"]) == BACKTRACKING_FRACTIONS
    assert revision["ad_stability_revision"]["step_fractions"][:5] == base["ad_stability_revision"]["step_fractions"]
    base["protocol_revision"] = revision["protocol_revision"]
    base["ad_stability_revision"]["step_fractions"] = revision["ad_stability_revision"]["step_fractions"]
    assert base == revision


@pytest.mark.parametrize("direction, expected", [(-2.0, 1/128), (-1/64, 1.0)])
def test_geometric_search_and_old_prefix(monkeypatch, direction, expected):
    t = scalar_trainer(direction)
    def objective(model, *args):
        loss = (model.position + 0.01).square() * 100
        return SimpleNamespace(total=loss, components={})
    monkeypatch.setattr(module, "compute_training_loss", objective)
    rows = t._train_steps({}, 1, "warmup")
    row = t.step_audit[0]
    assert row["accepted_fraction"] == expected
    assert row["accepted_below_v1_floor"] == (expected < 1/16)
    assert len(row["trials"]) == (8 if expected < 1/16 else 1)
    if expected < 1/16:
        assert row["trials"][4][1] > row["loss_before"]
    assert row["gradient_dot_direction"] == pytest.approx(2 * direction)
    assert t.optimizer.clipped_gradient == pytest.approx(.25, abs=1e-6)
    assert t.optimizer.calls == t.optimizer_step_calls == 1
    assert t.objective_evaluation_count == 1 + len(row["trials"])
    assert rows[0]["physical_call"] == 1


def test_exhaustion_nonfinite_trials_restore_parameters(monkeypatch):
    t = scalar_trainer(-1)
    calls = 0
    def objective(model, *args):
        nonlocal calls
        calls += 1
        if calls == 1:
            loss = 1 + model.position
        else:
            loss = model.position.new_tensor(float("nan") if calls % 2 else 2)
        return SimpleNamespace(total=loss, components={})
    monkeypatch.setattr(module, "compute_training_loss", objective)
    t._train_steps({}, 1, "warmup")
    row = t.step_audit[0]
    assert row["accepted_fraction"] == 0 and row["trial_cap_exhausted"] and row["zero_parameter_update"]
    assert t.model.position.item() == 0 and t.optimizer.calls == 1
    assert len(row["trials"]) == 11 and any(value is None for _, value in row["trials"])
    assert t.objective_evaluation_count == 12
    counts = attempt_counts([row], [row])
    assert counts["last_nonzero_committed_step"] == 0 and counts["trailing_noop_attempts"] == 1
    json.dumps(t.step_audit, allow_nan=False)


def test_non_descent_fallback_uses_clipped_step_and_raw_slope(monkeypatch):
    t = scalar_trainer(1.0)
    monkeypatch.setattr(module, "compute_training_loss", lambda model, *args: SimpleNamespace(
        total=(model.position + 2).square(), components={}))
    t._train_steps({}, 1, "warmup")
    row = t.step_audit[0]
    assert row["direction"] == "gradient_fallback"
    assert row["gradient_dot_direction"] == pytest.approx(-1, abs=1e-6)
    assert t.model.position.item() == pytest.approx(-.25, abs=1e-6)
    assert t.optimizer.calls == 1


def test_rejected_mock_probe_restores_private_adam_parameters_and_rng():
    t = scalar_trainer(-1.0)
    t.optimizer = torch.optim.Adam(t.model.parameters(), lr=0.01)
    t.device = torch.device("cpu")
    t.sampling_rng = np.random.default_rng(39)
    t.controller = SimpleNamespace(state=SimpleNamespace(snapshot=lambda: {}, restore=lambda _: None))

    def attempt():
        t.optimizer.zero_grad()
        (t.model.position - 1).square().backward()
        t.optimizer.step()
        return t.sampling_rng.uniform(size=8)

    attempt()
    incumbent = t._state()
    attempt()
    neutral = t._state()
    expected_next = attempt()
    t._restore(incumbent)
    attempt()
    attempt()
    t._restore(neutral)
    assert state_hash(t.optimizer.state_dict()) == state_hash(neutral["adam"])
    assert state_hash(t.model.state_dict()) == state_hash(neutral["model"])
    assert np.array_equal(attempt(), expected_next)
    t._restore(neutral)
    assert state_hash(t.optimizer.state_dict()) == state_hash(neutral["adam"])


def test_progress_ignores_provisional_work_and_requires_verified_completion():
    progress = SuiteProgress([0], 4000)
    def send(event, committed, in_flight, method="vara_v2"):
        return progress.parse("@@PROGRESS " + json.dumps({
            "event": event, "seed": 0, "mode": method, "committed_steps": committed,
            "in_flight_step": in_flight,
        }))
    send("arm_start", 0, 0)
    send("training", 500, 500)
    send("training", 500, 575)
    assert progress.suite_steps == 500 and not progress.completed
    send("training", 525, 525)
    send("training", 4000, 4000)
    with pytest.raises(RuntimeError, match="Only 0/2"):
        progress.require_complete()
    send("arm_complete", 4000, 4000)
    assert progress.suite_steps == 4000 and len(progress.completed) == 1
    send("arm_verified", 4000, 4000, "vanilla")
    progress.require_complete()
    resumed = SuiteProgress([0], 4000)
    assert resumed.suite_steps == 0 and resumed.parse("interrupted before first event") is None


@pytest.mark.parametrize("provisional_accept", [False, True])
def test_forced_neutral_synthetic_block_matches_vanilla(monkeypatch, capsys, provisional_accept):
    def make_trainer(mode):
        t = scalar_trainer(-1)
        t.mode = mode
        t.device = torch.device("cpu")
        t.optimizer = torch.optim.Adam(t.model.parameters(), lr=0.01)
        t.revision.update(neutral_sampler_parity=True, all_channel_candidate_availability=True,
                          guard_recheck_steps=2, continuation_guard_rechecks=True)
        t.resumed, t.start_block = False, 0
        t.continuation_replay_calls = t.continuation_rollback_count = 0
        t.rejected_interventions = t.accepted_interventions = t.prefiltered_interventions = 0
        t.proposal_audit, t.long_guard_audit = [], []
        t.sampling_rng = np.random.default_rng(4)
        t.patch_grid = SimpleNamespace(num_patches=2)
        t._sample_uniform = lambda count, rng: rng.uniform(size=count)
        t._training_batch = lambda adaptive: {"points": (
            t._sample_adaptive(8) if adaptive else t._sample_uniform(8, t.sampling_rng))}
        t._validation = lambda: {}
        t._log_allocation = lambda block: None
        t._checkpoint = lambda block: None
        if mode == "vara_v2":
            allocation = SimpleNamespace(sampling_mass=np.array([.5, .5]))
            allocation.snapshot = lambda: allocation.sampling_mass.copy()
            allocation.restore = lambda mass: setattr(allocation, "sampling_mass", mass.copy())
            t.controller = SimpleNamespace(state=allocation, update_history=lambda *args: None,
                rank=lambda cs, _: cs, apply=lambda c: None,
                evaluate=lambda *args, **kwargs: (provisional_accept, {}),
                commit_evaluation=lambda *args: args[-1])
            candidate = SimpleNamespace(prefiltered=False, to_record=lambda: {})
            snapshot = SimpleNamespace(names=[], normalized_scores=[], raw_scores=[], revision_metrics={})
            t._diagnose = lambda: snapshot
            t._controller_metrics = lambda _: {}
            t._all_channel_candidates = lambda _: [candidate]
            t._filter_ablation_candidates = lambda candidates: candidates
            t._candidate_influence = lambda _: {}
            t._candidate_score = lambda *args: 1
            t._guard_safe = lambda *_: False
            t._record_decision = lambda *args: None
            t.config["controller_v2"].update(counterfactual_target_margin=.005, counterfactual_guard_margin=.02)
        return t

    def objective(model, benchmark, batch, *args):
        loss = (model.position - float(batch["points"].mean())).square()
        return SimpleNamespace(total=loss, components={})
    monkeypatch.setattr(module, "compute_training_loss", objective)
    schedule = {"warmup_steps": 2, "control_blocks": 1, "block_steps": 4, "probe_steps": 1}
    baseline = make_trainer("vanilla")
    baseline._run_vanilla(schedule)
    candidate = make_trainer("vara_v2")
    candidate._run_vara(schedule)
    assert candidate.applied_optimizer_steps == baseline.applied_optimizer_steps == 6
    assert candidate.optimizer_step_calls == 7 + 2 * provisional_accept
    assert state_hash(candidate.model.state_dict()) == state_hash(baseline.model.state_dict())
    assert state_hash(candidate.optimizer.state_dict()) == state_hash(baseline.optimizer.state_dict())
    assert np.array_equal(candidate._sample_adaptive(8), baseline._sample_uniform(8, baseline.sampling_rng))
    events = [json.loads(line.removeprefix("@@PROGRESS ")) for line in capsys.readouterr().out.splitlines()]
    candidate_events = [event for event in events if event["mode"] == "vara_v2"]
    probe = next(event for event in candidate_events if event["phase"] == "stable_candidate_probe_0")
    assert probe["committed_steps"] == 2
    assert candidate_events[-1]["committed_steps"] == 6 and candidate_events[-1]["discarded_probe_calls"] == 1
    if provisional_accept:
        speculative = next(event for event in candidate_events if event["phase"] == "probe_provisional_0")
        assert speculative["committed_steps"] == 2 and speculative["in_flight_step"] == 3
