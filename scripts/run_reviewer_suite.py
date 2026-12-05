
"""Execute the prespecified reviewer suite and export a verified evidence ZIP."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml

from src.baseline_comparisons.protocol import load_config, source_hashes, verify_pair
from src.baseline_comparisons.reviewer_protocol import (
    COHORTS, DEVELOPMENT_SEEDS, GROUPS, EXTRA, PILOT_STEPS, PRESET_CONTROLS,
    make_plan, pilot_selection, report,
)
from src.baseline_comparisons.registry import ADAPTIVE
from src.baseline_comparisons.runner import ComparisonRun
from src.baseline_comparisons.storage import atomic_json, replace
from src.training.kovasznay_v2_publication import digest, file_sha, runtime_info


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def announce(kind, **fields):
    print("@@SUITE " + json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Immutable record mismatch at {path}")
    else:
        atomic_json(path, value)


def freeze_write(root, plan, rows):
    freeze = pilot_selection(plan, rows)
    freeze["normalization_scales"] = {str(k): v for k, v in freeze["normalization_scales"].items()}
    freeze["content_sha256"] = digest(freeze)
    path = root / "freeze" / (freeze["content_sha256"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    immutable_json(path, freeze)
    pointer = root / "freeze" / "latest.json"
    atomic_json(pointer, dict(content_sha256=freeze["content_sha256"]))
    return path, freeze


def freeze_read(path, benchmark, commit, sources, runtime):
    freeze = read_json(path)
    expected = freeze.pop("content_sha256")
    if digest(freeze) != expected:
        raise ValueError("Pilot freeze content hash mismatch")
    if (freeze["benchmark"], freeze["commit"], freeze["source_hashes"], freeze["runtime"]) != (
            benchmark, commit, sources, runtime):
        raise ValueError("Pilot benchmark, implementation, source, or hardware/runtime mismatch")
    if freeze["development_seeds"] != DEVELOPMENT_SEEDS or freeze["smoke"]:
        raise ValueError("Final runs require the prespecified non-smoke development cohort")
    return {**freeze, "content_sha256": expected}


def verify_run(folder, plan, job, work_reference=None):
    files = read_json(folder / "artifact_manifest.json")
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
              and p.name != "artifact_manifest.json" and not p.name.endswith(".tmp")}
    if set(files) != actual:
        raise ValueError(f"Run artifact manifest coverage mismatch at {folder}")
    for name, checksum in files.items():
        if file_sha(folder / name) != checksum:
            raise ValueError(f"Run artifact checksum mismatch at {folder / name}")
    summary = read_json(folder / "summary.json")
    resolved = read_json(folder / "resolved_config.json")
    requested = load_config(plan["benchmark"], job["seed"], plan["runtime"]["device"], plan["stage"] == "smoke")
    if (summary["method"], summary["seed"], summary["benchmark"], summary["smoke"]) != (
            job["method"], job["seed"], plan["benchmark"], plan["stage"] == "smoke"):
        raise ValueError("Archived run identity differs from the requested job")
    if (summary["manifest"]["source_hashes"], summary["manifest"]["runtime"],
            summary["manifest"]["git_commit"]) != (plan["source_hashes"], plan["runtime"], plan["commit"]):
        raise ValueError("Completed run source/hardware mismatch")
    if (resolved["benchmark"] != requested or resolved["policy"] != job["policy"] or
            summary["budget_seconds"] != job["budget_seconds"] or summary["work_reference"] != work_reference):
        raise ValueError("Completed run configuration or compute rule mismatch")
    cap = work_reference["model_optimizer_calls"] if work_reference else job["step_cap"]
    if cap is None:
        cap = requested["controller_v2"]["total_steps"]
    if job["budget_seconds"] is None and summary["committed_steps"] != cap:
        raise ValueError("Terminal retained update count is incomplete")
    if plan["stage"] != "pilot":
        value = summary["metrics"].get(plan["metric"])
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FloatingPointError("The frozen primary evaluator returned a missing or nonfinite error")
    return summary


def run_jobs(root, plan, freeze):
    rows = []
    paired = {}
    by_key = {}
    setup = time.perf_counter()
    total = sum(job["availability"] != "blocked" for job in plan["jobs"])
    ordinal = 0
    for job in plan["jobs"]:
        arm, seed = job["arm"], job["seed"]
        record = dict(arm=arm, seed=seed, method=job["method"])
        dependency = by_key.get((seed, job["work_dependency"]))
        slot = root / "runs" / f"seed_{seed}" / arm
        if job["availability"] == "blocked":
            record.update(status="UNAVAILABLE", reason=job["reason"])
        elif freeze and job["method"] not in {*PRESET_CONTROLS, EXTRA, *freeze["selected"]}:
            record.update(status="UNAVAILABLE", reason="No complete finite paired development setting")
        elif job["work_dependency"] and (not dependency or dependency["status"] != "COMPLETE"):
            record.update(status="INCOMPLETE", reason="The full V2 audited work dependency is incomplete")
        else:
            ordinal += 1
            work_reference = None
            if dependency:
                full = dependency["summary"]
                work_reference = dict(model_optimizer_calls=full["compute"]["counts"]["model_optimizer_calls"],
                    training_seconds=full["compute"]["seconds"], summary_sha256=dependency["summary_sha256"])
            cap = work_reference["model_optimizer_calls"] if work_reference else job["step_cap"]
            cfg = load_config(plan["benchmark"], seed, plan["runtime"]["device"], plan["stage"] == "smoke")
            attempts = sorted(slot.glob("attempt_*"))
            elapsed = time.perf_counter() - setup
            announce("job", arm=arm, seed=seed, job=ordinal, total_jobs=total,
                     total_steps=cap or cfg["controller_v2"]["total_steps"], elapsed_seconds=elapsed,
                     eta_seconds=elapsed * (total-ordinal+1) / (ordinal-1) if ordinal > 1 else None)
            try:
                successful = [p for p in attempts if (p / "artifact_manifest.json").exists()]
                if successful:
                    folder = successful[-1]
                    summary = verify_run(folder, plan, job, work_reference)
                else:
                    folder = attempts[-1] if attempts else None
                    resumable = (folder is not None and (folder / "comparison_checkpoint.pt").exists() and
                        (folder / "status.json").exists() and
                        read_json(folder / "status.json").get("status") == "INTERRUPTED")
                    if not resumable:
                        folder = slot / f"attempt_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
                    run = ComparisonRun(cfg, job["method"], folder, job["policy"], plan["stage"] == "smoke",
                        job["budget_seconds"], resume=bool(resumable), step_cap=cap,
                        pilot=plan["stage"] == "pilot", work_reference=work_reference,
                        progress=lambda row: announce("step", **row))
                    if seed in paired:
                        verify_pair(paired[seed], run.fair)
                    run.run()
                    summary = verify_run(folder, plan, job, work_reference)
                if seed in paired:
                    verify_pair(paired[seed], summary["manifest"])
                else:
                    paired[seed] = summary["manifest"]
                status = "CENSORED" if summary["time_budget_censored_by_step_ceiling"] else "COMPLETE"
                record.update(status=status, path=folder.relative_to(root).as_posix(),
                              summary_sha256=file_sha(folder / "summary.json"), summary=summary)
            except KeyboardInterrupt:
                record.update(status="INTERRUPTED", path=folder.relative_to(root).as_posix())
                rows.append(record)
                break
            except Exception as exc:
                record.update(status="FAILED", path=folder.relative_to(root).as_posix(), reason=repr(exc))
                announce("failure", seed=seed, arm=arm, reason=repr(exc))
            announce("job_done", arm=arm, seed=seed, job=ordinal, total_jobs=total, status=record["status"])
        if "path" in record:
            record["attempt_paths"] = [path.relative_to(root).as_posix() for path in sorted(slot.glob("attempt_*"))]
        rows.append(record)
        by_key[(seed, arm)] = record
    for job in plan["jobs"][len(rows):]:
        blocked = job["availability"] == "blocked"
        rows.append(dict(seed=job["seed"], arm=job["arm"], method=job["method"],
            status="UNAVAILABLE" if blocked else "INCOMPLETE",
            reason=job["reason"] if blocked else "Invocation interrupted before job launch"))
    return rows


def csv_text(rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def package(root, output, plan, rows, freeze=None, freeze_error=None):
    def decisions(row):
        path = root / row["path"] / "decisions.json"
        return read_json(path) if path.exists() else None
    result = report(plan, rows, decisions)
    public_rows = [{k: v for k, v in row.items() if k != "summary"} for row in rows]
    metrics = [dict(seed=r["seed"], arm=r["arm"], status=r["status"], metric=k, value=v,
                    run_path=r["path"], commit=plan["commit"])
               for r in rows if "summary" in r for k, v in r["summary"]["metrics"].items()
               if isinstance(v, (float, int))]
    work = [dict(seed=r["seed"], arm=r["arm"], status=r["status"], run_path=r["path"],
                 retained_steps=r["summary"]["committed_steps"], compute=r["summary"]["compute"],
                 init_seconds=r["summary"]["initialization_seconds"],
                 preprocessing_seconds=r["summary"]["preprocessing_seconds"],
                 evaluation=r["summary"]["evaluation_compute"],
                 work_reference=r["summary"]["work_reference"])
            for r in rows if "summary" in r]
    paths = {f"source/{name}": ROOT / name for name in plan["source_hashes"]}
    for path in (ROOT / "docs").glob("REVIEWER_*.md"):
        paths["supplement/" + path.name] = path
    for path in (ROOT / "docs/baseline_sources").glob("*"):
        if path.is_file():
            paths["source/" + path.relative_to(ROOT).as_posix()] = path
    paths["verify_reviewer_suite.py"] = ROOT / "scripts/verify_reviewer_suite.py"
    for row in rows:
        for attempt in set(row.get("attempt_paths", []) + ([row["path"]] if "path" in row else [])):
            for p in (root / attempt).rglob("*"):
                if p.is_file() and not p.name.endswith(".tmp"):
                    paths["raw/" + p.relative_to(root).as_posix()] = p
    payloads = {
        "plan.json": json_bytes(plan), "arm_manifest.json": json_bytes(public_rows),
        "paired_report.json": json_bytes(result), "compute_ledger.json": json_bytes(work),
        "plot_data.csv": csv_text(metrics, ["seed", "arm", "status", "metric", "value", "run_path", "commit"]).encode(),
    }
    if freeze:
        payloads["pilot_freeze.json"] = json_bytes(freeze)
    if freeze_error:
        payloads["pilot_freeze_status.json"] = json_bytes({"status": "INCOMPLETE", "reason": freeze_error})
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    hashes = {name: file_sha(path) for name, path in paths.items()}
    hashes.update({name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()})
    with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in sorted(paths.items()):
            archive.write(path, name)
        for name, value in payloads.items():
            archive.writestr(name, value)
        archive.writestr("SHA256.json", json_bytes(hashes))
    from scripts.verify_reviewer_suite import verify_archive
    verification = verify_archive(tmp)
    replace(tmp, output)
    return verification


def cost(plan):
    stage = plan["stage"]
    retained = 12 if stage == "smoke" else PILOT_STEPS if stage == "pilot" else 4000
    active = [j for j in plan["jobs"] if j["availability"] != "blocked"]
    def discarded(job):
        if job["method"] not in ADAPTIVE or job["method"] == "ac_legacy_no_guard":
            return 0
        if stage == "smoke":
            return 4 if job["method"] == "ac_probe_50" else 2
        probes = 1 if stage == "pilot" else 7
        length = {"ac_probe_10": 10, "ac_probe_50": 50}.get(job["method"], 25)
        return probes * length

    extra = (2 if stage == "smoke" else 175) * sum(job["method"] == EXTRA for job in active)
    search = (24 if stage == "smoke" else 60 if stage == "pilot" else 420) * sum(
        job["method"] == "pars_openreview" for job in active)
    return dict(jobs=len(plan["jobs"]), runnable_upper_bound=len(active),
        unavailable=len(plan["jobs"]) - len(active),
        base_retained_step_ceiling=retained * len(active),
        additional_discarded_probe_calls_ceiling=sum(discarded(job) for job in active),
        additional_retained_vanilla_calls_ceiling=extra,
        pars_search_evaluations_ceiling=search,
        wall_seconds_per_job=next((job["budget_seconds"] for job in active if job["budget_seconds"]), None),
        wall_time_rule="Common budget is median Vanilla pilot seconds per retained step times 3200. Baseline stop per step; V2 stop at retained block boundary, at most one full block overshoot. Ceiling censoring excluded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=GROUPS, required=True)
    parser.add_argument("--stage", choices=["smoke", "pilot", "final"], default="smoke")
    parser.add_argument("--groups", nargs="+", default=["core"])
    parser.add_argument("--cohort", choices=COHORTS, default="five")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recover-stale-lock", action="store_true",
                        help="Clear a lock after confirming the prior runtime stopped")
    args = parser.parse_args()
    if args.groups != ["all"] and (len(set(args.groups)) != len(args.groups) or
                                  set(args.groups) - set(GROUPS[args.benchmark])):
        parser.error("Unknown or duplicate run groups for this benchmark")
    if not args.dry_run and args.stage != "smoke" and args.device != "cuda":
        parser.error("Local execution is restricted to tiny CPU smoke; select CUDA for pilots and final runs")
    if not args.dry_run and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = source_hashes()
    if args.device == "cuda" and not torch.cuda.is_available():
        runtime = {"device": "cuda", "gpu": "unresolved dry run"}
    else:
        runtime = runtime_info(torch.device(args.device))
    defaults = yaml.safe_load((ROOT / "configs/baseline_comparisons/methods.yaml").read_text(encoding="utf-8"))
    base = args.output / args.benchmark
    freeze = None
    if args.stage == "final" and not (args.dry_run and args.freeze is None):
        if not args.freeze:
            pointer = read_json(base / "pilot" / "freeze" / "latest.json")
            args.freeze = base / "pilot" / "freeze" / (pointer["content_sha256"] + ".json")
        freeze = freeze_read(args.freeze, args.benchmark, commit, sources, runtime)
    plan = make_plan(args.benchmark, args.stage, args.groups, args.cohort, defaults, commit=commit,
                     sources=sources, runtime=runtime, freeze=freeze)
    resolved_configs = {str(seed): load_config(args.benchmark, seed, args.device, args.stage == "smoke")
                        for seed in plan["seeds"]}
    plan["frozen_configs"] = {seed: digest(cfg) for seed, cfg in resolved_configs.items()}
    sparse_key = "n_sparse_data" if args.benchmark == "allen_cahn" else "n_data"
    plan["sparse_observations_per_seed"] = {seed: cfg["training"][sparse_key]
                                            for seed, cfg in resolved_configs.items()}
    print(json.dumps({"panels": plan["panels"], "seeds": plan["seeds"], "cost": cost(plan),
                      "sparse_observations_per_seed": plan["sparse_observations_per_seed"],
                      "availability": {job["arm"]: (job["reason"] or job["availability"]) for job in plan["jobs"]}},
                     indent=2), flush=True)
    if args.dry_run:
        return
    if args.stage != "smoke":
        changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                          cwd=ROOT, text=True)
        if changed.strip():
            parser.error("Scientific stages require the clean pinned implementation")
    root = base / (f"final-{args.cohort}-{plan['freeze_hash'][:12]}" if args.stage == "final" else args.stage)
    root.mkdir(parents=True, exist_ok=True)
    contract = {k: plan[k] for k in ("benchmark", "stage", "cohort", "runtime", "commit", "source_hashes", "freeze_hash")}
    immutable_json(root / "contract.json", contract)
    lock = root / "active.lock"
    if args.recover_stale_lock:
        try:
            lock.rmdir()
        except FileNotFoundError:
            pass
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f"Another invocation may be using this study. If the Colab runtime terminated, remove the empty lock directory {lock} after confirming no writer is active")
    try:
        run_id = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
        invocation = root / "invocations" / run_id
        invocation.mkdir(parents=True)
        atomic_json(invocation / "plan.json", plan)
        rows = run_jobs(root, plan, freeze)
        atomic_json(invocation / "arm_manifest.json", [{k: v for k, v in row.items() if k != "summary"} for row in rows])
        freeze_error = None
        if args.stage == "pilot":
            try:
                if any(r["status"] in {"INTERRUPTED", "INCOMPLETE"} for r in rows):
                    raise ValueError("Pilot execution remains incomplete")
                path, freeze = freeze_write(root, plan, rows)
                announce("freeze", path=str(path), hash=freeze["content_sha256"])
            except ValueError as error:
                freeze_error = str(error)
                announce("freeze_incomplete", reason=freeze_error)
        path = base / "exports" / f"{args.benchmark}_{args.stage}_{run_id}.zip"
        status = package(root, path, plan, rows, freeze, freeze_error)
        announces = dict(path=str(path), verified_status=status["coverage"],
                         n_planned=len(rows), n_complete=sum(r["status"] == "COMPLETE" for r in rows))
        announce("archive", **announces)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
