"""Run the pinned five-seed, three-arm sparse-observation cavity comparison."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("MPLBACKEND", "Agg")

import torch

from src.training.cavity_full_guard_audit import compare_initial
from src.training.cavity_observed_revision import (
    METHODS, SEEDS, STEPS, ObservedCavityTrainer, arm_config, state_hash,
)
from src.training.cavity_observed_storage import (
    EVENT_PREFIX, SEAL, arm_identity, arm_path, atomic_json, attempts_for,
    audit_suite, file_manifest, physical_ledger, select_completed, source_identity, suite_path, utc,
)


def environment():
    return {
        "utc": utc(), "invocation": [sys.executable, *sys.argv],
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: version(name) for name in
                     ("torch", "numpy", "pandas", "matplotlib", "pyyaml", "scipy", "tqdm", "pytest")},
        "cuda_runtime": torch.version.cuda,
        "cuda_driver_and_devices": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            check=True, text=True, capture_output=True,
        ).stdout.strip(),
        "gpu": torch.cuda.get_device_name(0),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": True, "tf32": False,
    }


def emit(stream, kind, **fields):
    event = {"kind": kind, "utc": utc(), **fields}
    wire = json.dumps(event, allow_nan=False, separators=(",", ":"))
    stream.write(wire + "\n")
    stream.flush()
    print(EVENT_PREFIX + wire, flush=True)


def preflight(config):
    with tempfile.TemporaryDirectory(prefix="cavity-observed-preflight-") as temporary:
        for seed in SEEDS:
            trainers = [
                ObservedCavityTrainer(arm_config(config, seed, method, Path(temporary) / str(seed) / method,
                                                device="cpu"), method)
                for method in METHODS
            ]
            vanilla = trainers[0]
            base = vanilla.snapshot()
            parity = {}
            for trainer in trainers[1:]:
                vanilla.restore(base)
                result = compare_initial(vanilla, trainer)
                result["screen_batch"] = state_hash(vanilla._probe_batch) == state_hash(trainer._probe_batch)
                parity[trainer.revision_method] = result
                if not all(result.values()):
                    raise RuntimeError(f"Seed {seed} pairing violation: {result}")
            print(json.dumps({"seed": seed, "pairing": parity, "observations": vanilla.sparse_manifest}))


def run_suite(suite, config, identity):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. In Colab, select a GPU runtime before starting.")
    runtime = environment()
    os.chdir(ROOT)
    session = suite / "sessions" / (utc().replace(":", "-") + "-" + uuid.uuid4().hex[:8])
    atomic_json(session / "invocation.json", {"identity": identity, "environment": runtime})
    atomic_json(session / "resolved_config.json", config)
    with (session / "events.jsonl").open("x", encoding="utf-8", buffering=1) as journal:
        current = {}
        try:
            completed = {}
            incomplete = []
            for seed in SEEDS:
                for method in METHODS:
                    verified, invalid = select_completed(suite, config, identity, seed, method)
                    if verified:
                        completed[seed, method] = verified
                    else:
                        incomplete.append((seed, method))
                    for row in invalid:
                        emit(journal, "invalid_completion", seed=seed, method=method, **row)
            selected_paths = {path for path, _ in completed.values()}
            previous_calls = sum(
                physical_ledger(path)["count"] for seed in SEEDS for method in METHODS
                for path in attempts_for(suite, seed, method) if path not in selected_paths
            )
            suite_physical = previous_calls + sum(
                manifest["compute"]["total_optimizer_calls"] for _, manifest in completed.values()
            )
            emit(journal, "inventory", completed_arms=len(completed), committed=len(completed) * STEPS,
                 physical=suite_physical, prior_unselected_physical=previous_calls,
                 verified=[{"seed": seed, "method": method, "attempt": path.name}
                           for (seed, method), (path, _) in completed.items()])
            for seed, method in incomplete:
                attempt = arm_path(suite, seed, method) / (
                    "attempt-" + utc().replace(":", "-") + "-" + uuid.uuid4().hex[:8]
                )
                attempt.mkdir(parents=True, exist_ok=False)
                current = {"seed": seed, "method": method, "attempt": attempt.name}
                expected = arm_identity(config, identity, attempt, seed, method)
                atomic_json(attempt / "attempt.json", {"identity": expected, "environment": runtime})
                with (attempt / "events.jsonl").open("x", encoding="utf-8", buffering=1) as arm_journal:
                    def event(kind, **fields):
                        merged = {
                            **current, **fields, "completed_arms": len(completed),
                            "suite_physical": suite_physical + fields.get("physical", 0),
                        }
                        record = {"kind": kind, "utc": utc(), **merged}
                        arm_journal.write(json.dumps(record, allow_nan=False) + "\n")
                        arm_journal.flush()
                        emit(journal, kind, **merged)

                    event("arm_started")
                    trainer = None
                    try:
                        trainer = ObservedCavityTrainer(arm_config(config, seed, method, attempt), method, event)
                        manifest = trainer.run()
                        event("arm_finished_pending_verification", committed=STEPS,
                              physical=manifest["compute"]["total_optimizer_calls"])
                    except BaseException as exc:
                        physical = trainer.compute_tracker.optimizer_steps if trainer else 0
                        committed = trainer.compute_tracker.applied_optimizer_steps if trainer else 0
                        event("arm_failed", error=repr(exc), physical=physical, committed=committed)
                        atomic_json(attempt / "attempt_failure.json", {"utc": utc(), "error": repr(exc),
                                    "physical": physical, "committed": committed})
                        raise

                seal = {"identity": expected, "attempt": attempt.name, "utc": utc(),
                        "files": file_manifest(attempt)}
                atomic_json(attempt / SEAL, seal)
                verified, invalid = select_completed(suite, config, identity, seed, method)
                if not verified:
                    raise RuntimeError(f"Arm failed completion verification: {invalid}")
                completed[seed, method] = verified
                suite_physical += manifest["compute"]["total_optimizer_calls"]
                emit(journal, "arm_verified", **current, completed_arms=len(completed),
                     committed=STEPS, overall_committed=len(completed) * STEPS,
                     physical=manifest["compute"]["total_optimizer_calls"], suite_physical=suite_physical,
                     accepted=manifest["guard_execution"]["accepted"], rejected=manifest["guard_execution"]["rejected"],
                     discarded_steps=manifest["compute"]["discarded_branch_steps"])
                del trainer
                torch.cuda.empty_cache()
                current = {}

            audit, _ = audit_suite(suite, config, identity)
            atomic_json(suite / "fairness_audit.json", audit)
            if not audit["passed"]:
                raise RuntimeError("Three-arm paired fairness audit failed")
            emit(journal, "suite_verified", completed_arms=len(completed), committed=len(completed) * STEPS,
                 physical=suite_physical)
        except BaseException as exc:
            emit(journal, "suite_failed", **current, error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--config-sha", required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Constructor and fixed-sampler checks only")
    args = parser.parse_args()
    os.chdir(ROOT)
    config, identity = source_identity(args.source_sha, args.config_sha)
    if args.preflight:
        preflight(config)
    elif args.output_root is not None:
        run_suite(suite_path(args.output_root, identity), config, identity)
    else:
        parser.error("--output-root is required for training")


if __name__ == "__main__":
    main()
