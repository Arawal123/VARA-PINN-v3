"""Source identity, restart verification, and three-arm fairness checks."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import subprocess

import numpy as np
import torch

from src.training.cavity_full_guard_revision import file_hash, state_hash
from src.training.cavity_observed_revision import (
    BASE_SHA, BRANCH, GUARDS, METHODS, OBS_COMPONENTS, REMOTE, ROOT, SCORE_METRICS,
    SEEDS, STEPS, arm_config, resolved_config, strict_metrics,
)
from src.utils.io import JsonNumpyEncoder


REF_ROOT = "data/references/lid_driven_cavity"
REFERENCES = tuple(f"{REF_ROOT}/{name}" for name in (
    "full_field/re_0100_paddlescience.npz",
    "full_field/raw_paddlescience/ldc_Re100.mat",
    "full_field/reference_map.csv",
    "full_field/reference_provenance.csv",
    "full_field/reference_vs_ghia_validation.csv",
    "ghia_1982_u_centerline.csv",
    "ghia_1982_v_centerline.csv",
    "metadata.yaml",
))
SEAL = "COMPLETE.json"
EVENT_PREFIX = "CAVITY_EVENT "
REQUIRED_ARTIFACTS = {
    "revision_manifest.json", "resolved_config.yaml", "checkpoints/final.pt",
    "sparse_dataset.npz", "sparse_manifest.json", "initialization.json",
    "channels_and_patches.json", "revision_decisions.json", "revision_proposals.json",
    "probe_pairs.json", "retained_batches.json", "regional_diagnostics.json",
    "physical_calls.csv", "events.jsonl", "final_figure_data.npz", "summary.json",
    "logs/losses.csv", "attempt.json",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    packed = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, cls=JsonNumpyEncoder, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def source_identity(source, config_hash):
    if len(source) != 40 or git("rev-parse", "HEAD").decode().strip() != source:
        raise RuntimeError("Checkout differs from the literal runtime pin")
    if git("status", "--porcelain", "--untracked-files=all").strip():
        raise RuntimeError("Runtime checkout contains local changes")
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE_SHA, source], cwd=ROOT, check=True)
    config = resolved_config()
    if digest(config) != config_hash:
        raise RuntimeError("Resolved config differs from the notebook pin")
    references = {}
    for path in REFERENCES:
        blob = git("rev-parse", f"{BASE_SHA}:{path}").decode().strip()
        original = git("cat-file", "blob", blob)
        working = (ROOT / path).read_bytes()
        canonical = working.replace(b"\r\n", b"\n") if Path(path).suffix in (".csv", ".yaml") else working
        if canonical != original:
            raise RuntimeError(f"Reference differs from the pinned base: {path}")
        references[path] = {"git_blob": blob, "git_sha256": hashlib.sha256(original).hexdigest(),
                            "working_sha256": hashlib.sha256(working).hexdigest()}
    return config, {
        "base_sha": BASE_SHA, "source_sha": source, "resolved_config_sha256": config_hash,
        "repository": REMOTE, "branch": BRANCH, "references": references,
    }


def suite_path(output, identity):
    path = Path(output).resolve() / identity["source_sha"] / identity["resolved_config_sha256"]
    if path.is_relative_to(ROOT):
        raise ValueError("Result directory must be outside the source tree")
    return path


def arm_path(suite, seed, method):
    return suite / "runs" / f"seed_{seed}" / method


def arm_identity(config, identity, attempt, seed, method):
    effective = arm_config(config, seed, method, attempt)
    effective["experiments"]["root"] = "<attempt>"
    return {
        "seed": seed, "method": method, "source_sha": identity["source_sha"],
        "resolved_config_sha256": identity["resolved_config_sha256"],
        "arm_config_sha256": digest(effective),
    }


def file_manifest(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symlink in attempt: {path}")
        if path.is_file() and path != directory / SEAL:
            files[path.relative_to(directory).as_posix()] = file_hash(path)
    return files


def verify_attempt(attempt, expected):
    seal = read_json(attempt / SEAL)
    if seal["identity"] != expected or seal["attempt"] != attempt.name:
        raise ValueError("Attempt identity mismatch")
    actual = file_manifest(attempt)
    if not REQUIRED_ARTIFACTS.issubset(actual) or actual != seal["files"]:
        raise ValueError("Missing files or mismatched attempt checksums")
    manifest = read_json(attempt / "revision_manifest.json")
    if expected != read_json(attempt / "attempt.json")["identity"]:
        raise ValueError("Attempt input manifest identity mismatch")
    cfg = manifest["config"]
    cfg["experiments"]["root"] = "<attempt>"
    work = manifest["compute"]
    phase_physical = int(work["total_optimizer_calls"])
    if (not manifest["completed"] or manifest["seed"] != expected["seed"]
            or manifest["method"] != expected["method"] or digest(cfg) != expected["arm_config_sha256"]
            or manifest["parameter_count"] != 8707 or work["committed_steps"] != STEPS
            or phase_physical != STEPS + work["discarded_branch_steps"]
            or actual["checkpoints/final.pt"] != manifest["final_checkpoint_sha256"]):
        raise ValueError("Completed arm violates protocol or physical accounting")
    payload = torch.load(attempt / "checkpoints/final.pt", map_location="cpu", weights_only=True)
    if payload["epoch"] != STEPS or state_hash(payload["model_state"]) != manifest["final_model_sha256"]:
        raise ValueError("Checkpoint does not contain the last committed state")
    strict_metrics(manifest["metrics"], SCORE_METRICS)
    shapes = {"selected_indices": (1279,), "coordinates": (1279, 2),
              "u_targets": (1279, 1), "v_targets": (1279, 1)}
    with np.load(attempt / "sparse_dataset.npz", allow_pickle=False) as sparse:
        arrays = {name: sparse[name] for name in shapes}
        for name, shape in shapes.items():
            if arrays[name].shape != shape or state_hash(arrays[name]) != manifest["sparse"][name + "_sha256"]:
                raise ValueError(f"Bad frozen observation array: {name}")
    indices = arrays["selected_indices"]
    sparse_manifest = manifest["sparse"]
    if not np.all(np.diff(indices) > 0) or state_hash({
        **arrays, "source_cfd_sha256": sparse_manifest["source_cfd_sha256"],
    }) != sparse_manifest["combined_sparse_dataset_sha256"]:
        raise ValueError("Frozen observation index or combined hash mismatch")
    calls = physical_ledger(attempt)
    if calls["count"] != phase_physical or calls["committed"] != STEPS or calls["partial_record"] or calls["read_error"]:
        raise ValueError("Physical-call ledger does not match the completed arm")
    return manifest


def attempts_for(suite, seed, method):
    return sorted(path for path in arm_path(suite, seed, method).glob("attempt-*") if path.is_dir())


def select_completed(suite, config, identity, seed, method):
    invalid = []
    for attempt in attempts_for(suite, seed, method):
        if not (attempt / SEAL).exists():
            continue
        try:
            expected = arm_identity(config, identity, attempt, seed, method)
            return (attempt, verify_attempt(attempt, expected)), invalid
        except (OSError, KeyError, ValueError, FloatingPointError, RuntimeError, pickle.UnpicklingError) as exc:
            invalid.append({"attempt": attempt.name, "reason": str(exc)})
    return None, invalid


def physical_ledger(attempt):
    path = attempt / "physical_calls.csv"
    count = committed = 0
    sources = {}
    partial = False
    error = ""
    if path.exists():
        try:
            content = path.read_bytes()
            partial = bool(content and not content.endswith(b"\n"))
            lines = content.decode("utf-8").splitlines()
            if partial:
                lines.pop()
            for item in csv.DictReader(lines):
                number = int(item["physical"])
                applied = int(item["committed"])
                if number != count + 1 or not (committed <= applied <= number):
                    raise ValueError("Nonmonotonic physical-call ledger")
                count, committed = number, applied
                phase = item["phase"]
                sources[phase] = sources.get(phase, 0) + 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = str(exc)
    return {"count": count, "committed": committed, "partial_record": partial,
            "read_error": error, "phase_counts": sources}


def audit_suite(suite, config, identity):
    selected = {}
    checks = []

    def check(seed, name, passed):
        checks.append({"seed": seed, "check": name, "passed": bool(passed)})

    for seed in SEEDS:
        group = {}
        for method in METHODS:
            verified, _ = select_completed(suite, config, identity, seed, method)
            check(seed, method + "_verified", verified is not None)
            if verified is None:
                continue
            path, manifest = verified
            group[method] = manifest
            selected[seed, method] = verified
            work = manifest["compute"]
            sparse = manifest["sparse"]
            check(seed, method + "_frozen_pool",
                  (sparse["eligible_count"], sparse["selected_count"], sparse["pool_seed"]) == (63940, 1279, seed)
                  and sparse["source_cfd_sha256"] == identity["references"][REFERENCES[0]]["working_sha256"])
            check(seed, method + "_last_state_policy",
                  manifest["final_state_rule"] == "final_committed_adam"
                  and all(manifest[key] is False for key in
                          ("sparse_polish", "repair", "restore_best", "early_stopping", "controller_reference_access")))
            decisions = read_json(path / "revision_decisions.json")
            pairs = read_json(path / "probe_pairs.json")
            proposals = read_json(path / "revision_proposals.json")
            evaluated = [decision for decision in decisions if not decision.get("prefiltered")]
            check(seed, method + "_guard_configuration", manifest["guard_active"] == (method != METHODS[0]))
            check(seed, method + "_decision_accounting",
                  len(pairs) == len(evaluated) and len(decisions) <= len(proposals)
                  and sum(row["accepted"] for row in evaluated) == manifest["guard_execution"]["accepted"]
                  and sum(not row["accepted"] for row in evaluated) == manifest["guard_execution"]["rejected"]
                  and all(0 <= row["block"] < 16 for row in proposals)
                  and len({(row["block"], row["variable"], row["patch_id"], row["action_type"])
                           for row in proposals}) == len(proposals)
                  and all(sum(row["block"] == block for row in proposals) <= 4 for block in range(16)))
            check(seed, method + "_probe_work",
                  len(pairs) * 10 == work["action_probe_steps"]
                  and work["retained_probe_steps"] == work["neutral_probe_steps"]
                  and work["action_probe_steps"] == work["discarded_branch_steps"] == work["rollback_optimizer_steps"])
            check(seed, method + "_state_identity",
                  all(row["neutral_start_sha256"] == row["action_start_sha256"]
                      and row["pre_state_sha256"] == row["restored_state_sha256"]
                      and row["rng_allocation_state_sha256"] == row["restored_rng_allocation_sha256"] for row in pairs)
                  and all(row["rollback_state_sha256"] == row["neutral_state_sha256"]
                          for row in evaluated if row["rollback_executed"]))
            check(seed, method + "_guard_inputs_and_thresholds",
                  all(set(row["guard_changes"]) == set(GUARDS)
                      and strict_metrics(row["guard_neutral"], (*GUARDS, *OBS_COMPONENTS))
                      and strict_metrics(row["guard_candidate"], (*GUARDS, *OBS_COMPONENTS))
                      and set(row["observation_changes"]) == set(OBS_COMPONENTS)
                      and (not row["accepted"] or (row["observed_target_improvement"] > .005
                           and max(row["guard_changes"].values()) <= .02)) for row in evaluated))
            check(seed, method + "_method_routing",
                  (not proposals and work["total_optimizer_calls"] == STEPS) if method == METHODS[0]
                  else (work["regional_forwards"] >= 16 and
                        all((row["variable"] == "regional_severity") == (method == METHODS[1]) for row in proposals)))
        if set(group) != set(METHODS):
            continue
        vanilla = group[METHODS[0]]
        shared = ("initial_model_sha256", "parameter_count", "sparse", "boundary_schedule_hashes",
                  "trajectory_batch_schedule", "final_state_rule")
        for method in METHODS[1:]:
            manifest = group[method]
            for key in shared:
                check(seed, method + "_paired_" + key, manifest[key] == vanilla[key])
            reference_batches = read_json(selected[seed, METHODS[0]][0] / "retained_batches.json")
            candidate_batches = read_json(selected[seed, method][0] / "retained_batches.json")
            aligned = len(reference_batches) == len(candidate_batches) == 20
            before_intervention = True
            for left, right in zip(reference_batches, candidate_batches):
                before_intervention &= right["neutral_sampling"]
                paired = ("start_step", "boundary_sha256", "observations_sha256")
                aligned &= all(left[key] == right[key] for key in paired)
                aligned &= not before_intervention or left["interior_sha256"] == right["interior_sha256"]
            check(seed, method + "_paired_retained_batches", aligned)
    audit = {"passed": len(selected) == len(SEEDS) * len(METHODS) and all(row["passed"] for row in checks),
             "checks": checks}
    return audit, selected
