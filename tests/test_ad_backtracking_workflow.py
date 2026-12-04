"""Exercise the production runner, resume and ZIP code on generated completions."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest
import torch
import yaml

from scripts import package_ad_v2_stability as packager
from scripts import run_ad_v2_stability as runner
from scripts.verify_ad_stability_zip import verify
from src.pde_generalization.ad_step_audit import BACKTRACKING_FRACTIONS, BACKTRACKING_PROTOCOL, attempt_counts
from src.pde_generalization.models import build_pde_model, model_parameter_hash


class SyntheticArm:
    launched = []

    def __init__(self, config, method, run):
        self.config, self.method, self.run_dir = config, method, run
        self.launched.append((config["seed"], method))
        torch.manual_seed(config["seed"])
        self.model = build_pde_model(config)
        self.initial_model_parameter_hash = model_parameter_hash(self.model)
        points = torch.zeros((8, 3))
        targets = torch.zeros((8, 1))
        self.boundary_coordinates, self.boundary_targets = points, targets
        self.initial_coordinates, self.initial_targets = points, targets
        self.sparse_coordinates, self.sparse_targets = points, targets
        self.sparse_sample_hash = runner._tensor_hash(points, targets)
        self.diagnostic_batch = {"interior": points}
        (run / "checkpoints").mkdir(parents=True)
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(config))

    def _model_snapshot(self):
        return self.model.state_dict()

    def run(self):
        audit = []

        def record(phase, step, length, fraction):
            trials = [[alpha, 2.0] for alpha in BACKTRACKING_FRACTIONS[:length]]
            if fraction:
                trials[-1][1] = 0.5
            else:
                trials[1][1] = None
            row = {"phase": phase, "committed_step": step, "physical_call": len(audit) + 1, "direction": "adam",
                   "loss_before": 1.0, "loss_after": 0.5 if fraction else 1.0, "gradient_dot_direction": -1.0,
                   "accepted_fraction": fraction, "trials": trials, "adam_moments_advanced": True,
                   "parameter_noop": not fraction, "zero_parameter_update": not fraction,
                   "trial_cap_exhausted": not fraction, "accepted_below_v1_floor": 0 < fraction < 1/16}
            audit.append(row)

        record("warmup", 1, 1, 1.0)
        if self.method == "vara_v2":
            record("stable_neutral_probe_0", None, 1, 1.0)
            record("stable_candidate_probe_0", 2, 8, 1/128)
        else:
            record("stable_vanilla_block_0", 2, 8, 1/128)
        record("stable_continuation_0", 3, 11, 0.0)
        committed = [row for row in audit if row["committed_step"] is not None]
        retained_keys = ("physical_call", "phase", "direction", "zero_parameter_update", "trial_cap_exhausted",
                         "adam_moments_advanced", "accepted_below_v1_floor", "parameter_noop")
        rows = [{"step": row["committed_step"], "step_fraction": row["accepted_fraction"],
                 "trial_count": len(row["trials"]), **{key: row[key] for key in retained_keys}} for row in committed]
        for filename in ("metrics.csv", "losses.csv"):
            with (self.run_dir / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        seed = self.config["seed"]
        field = (0.04 + seed * 0.01) * (1 if self.method == "vanilla" else [0.8, 0.9, 1, 1.2, 0.95][seed])
        trials = sum(len(row["trials"]) for row in audit)
        metrics = {
            "advdiff_u_rel_l2": field,
            "advdiff_pde_residual_mean": field * 0.1,
            "advdiff_layer_band_rel_l2": field * 0.2,
            "advdiff_layer_band_mse": field * 0.3,
            "advdiff_boundary_error": field * 0.4,
            "advdiff_initial_condition_error": field * 0.5,
            "advdiff_u_mse_sparse": field * 0.6,
            "applied_optimizer_steps": len(committed),
            "optimizer_step_calls": len(audit),
            "objective_evaluation_count": len(audit) + trials + 1,
            "diagnostic_evaluation_count": 1,
            "optimization_wall_clock_sec": 1.0,
            "safeguard_objective_evaluations": trials + 1,
            "continuation_replay_calls": 0,
            "noop_physical_parameter_steps": 1,
            "zero_physical_parameter_updates": 1,
            "continuation_rollback_count": 0,
            **attempt_counts(audit, committed),
        }
        runner.write_json(self.run_dir / "summary.json", {"protocol_revision": BACKTRACKING_PROTOCOL,
                          "git_commit": runner.git("rev-parse", "HEAD"), "metrics": metrics,
                          "initial_model_parameter_hash": self.initial_model_parameter_hash,
                          "sparse_sample_hash": self.sparse_sample_hash})
        runner.write_json(self.run_dir / "step_safeguard_audit.json", audit)
        runner.write_json(self.run_dir / "continuation_guard_audit.json", [])
        runner.write_json(self.run_dir / "all_channel_proposal_audit.json", [])
        if self.method == "vara_v2":
            (self.run_dir / "vara_v2_decisions.csv").write_text("block,accepted\n0,True\n")
            runner.write_json(self.run_dir / "vara_v2_allocation_history.json", [])
        torch.save({"model_state_dict": self._model_snapshot()}, self.run_dir / "checkpoints/final.pt")
        return metrics


def test_synthetic_ten_arms_restart_verify_and_package(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(runner, "ADStabilityTrainer", SyntheticArm)
    monkeypatch.setattr(SyntheticArm, "launched", [])
    original_git = runner.git
    monkeypatch.setattr(runner, "git", lambda *args: "" if args == ("status", "--porcelain") else original_git(*args))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "synthetic GPU")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (0, 0))
    real_output = subprocess.check_output
    def check_output(args, **kwargs):
        return "synthetic driver" if args[0] == "nvidia-smi" else real_output(args, **kwargs)
    monkeypatch.setattr(subprocess, "check_output", check_output)

    config = yaml.safe_load((runner.ROOT / "configs/pde_generalization/advection_diffusion_v2_backtracking.yaml").read_text())
    config["model"]["hidden_layers"] = [8, 8]
    config["evaluation"].update(nx=6, ny=6)
    config["controller_v2"].update(total_steps=3, warmup_steps=1, control_blocks=1, block_steps=2, probe_steps=1)
    cfg_file = tmp_path / "synthetic.yaml"
    cfg_file.write_text(yaml.safe_dump(config))
    results = tmp_path / "runs"
    incomplete = results / "seed_1/vara_v2"
    incomplete.mkdir(parents=True)
    (incomplete / "summary.json").write_text("partial seed state")
    argv = ["run_ad_v2_stability.py", "--config", str(cfg_file), "--device", "cuda", "--seeds",
            "0", "1", "2", "3", "4", "--output-dir", str(results), "--resume"]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    assert len(SyntheticArm.launched) == 10
    archived = list((results / "interrupted_attempts/seed_1/vara_v2").glob("*/summary.json"))
    assert len(archived) == 1 and archived[0].read_text() == "partial seed state"
    runner.main()
    assert len(SyntheticArm.launched) == 10

    package = tmp_path / "supplement"
    monkeypatch.setattr(sys, "argv", ["package_ad_v2_stability.py", "--results", str(results), "--output", str(package)])
    packager.main()
    zip_path = package.with_suffix(".zip")
    result = verify(zip_path)
    assert result["verified_pairs"] == 5 and result["protocol_revision"] == BACKTRACKING_PROTOCOL
    standalone = subprocess.check_output(
        [sys.executable, str(package / "verify_ad_stability_zip.py"), str(zip_path)], cwd=tmp_path, text=True)
    assert json.loads(standalone)["verified_pairs"] == 5
    with ZipFile(zip_path) as zip_file:
        report = json.loads(zip_file.read("statistics/backtracking_outcomes.json"))
        assert report["primary_gates"]["strict_wins"] == 3
        assert report["worst_absolute_difference"]["seed"] == 3
        assert not report["primary_gates"]["all_within_ten_percent_of_matched_vanilla"]

    complete = results / "seed_0/vanilla/step_safeguard_audit.json"
    complete.write_text("tampered")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="Completed arm checksum mismatch"):
        runner.main()
    assert len(SyntheticArm.launched) == 10
