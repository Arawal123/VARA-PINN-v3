"""Independent standard-library-only ZIP integrity and paired-budget verifier."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
import zipfile

V1_PROTOCOL = "ad_v2_stable_v1"
BACKTRACKING_PROTOCOL = "ad_v2_stable_v2_backtracking"
BACKTRACKING_ARM_FILES = (
    "summary.json", "resolved_config.yaml", "metrics.csv", "losses.csv",
    "fairness_manifest.json", "permitted_training_pools.npz", "checkpoints/initial.pt",
    "checkpoints/final.pt", "step_safeguard_audit.json", "continuation_guard_audit.json",
    "all_channel_proposal_audit.json",
)
BACKTRACKING_CONTROLLER_FILES = ("vara_v2_decisions.csv", "vara_v2_allocation_history.json")


def verify_backtracking_arm(read, identity, seed, method):
    """Check an atomic completion record and reconcile every retained attempt."""
    if Path(__file__).with_name("ad_step_audit.py").is_file():
        from ad_step_audit import BACKTRACKING_FRACTIONS, V1_FRACTION_FLOOR, attempt_counts
    else:
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from src.pde_generalization.ad_step_audit import BACKTRACKING_FRACTIONS, V1_FRACTION_FLOOR, attempt_counts

    marker = json.loads(read("arm_complete.json"))
    files = (*BACKTRACKING_ARM_FILES, *(BACKTRACKING_CONTROLLER_FILES if method == "vara_v2" else ()))
    if (marker["seed"], marker["method"], marker["source_commit"], marker["protocol_revision"]) != (
        seed, method, identity["source_commit"], BACKTRACKING_PROTOCOL
    ) or set(marker["sha256"]) != set(files):
        raise ValueError("Backtracking arm completion identity mismatch")
    for name in files:
        if hashlib.sha256(read(name)).hexdigest() != marker["sha256"][name]:
            raise ValueError(f"Completed arm checksum mismatch: {name}")

    summary = json.loads(read("summary.json"))
    manifest = json.loads(read("fairness_manifest.json"))
    if any(record["protocol_revision"] != BACKTRACKING_PROTOCOL for record in (summary, manifest)):
        raise ValueError("Backtracking protocol mixing")
    if summary["git_commit"] != identity["source_commit"] or manifest["source_commit"] != identity["source_commit"]:
        raise ValueError("Backtracking arm source mismatch")
    if (manifest["seed"], manifest["method"]) != (seed, method) or manifest["controller_reference_metrics_enabled"]:
        raise ValueError("Backtracking fairness manifest mismatch")
    if marker["sha256"]["resolved_config.yaml"] != manifest["resolved_config_sha256"]:
        raise ValueError("Backtracking resolved config hash mismatch")
    for key in ("initial_model_parameter_hash", "sparse_sample_hash"):
        if manifest[key] != summary[key]:
            raise ValueError(f"Backtracking summary/manifest mismatch: {key}")

    protocol = identity["protocol"]
    steps = protocol["controller_v2"]["total_steps"]
    revision = protocol["ad_stability_revision"]
    fractions = revision["step_fractions"]
    if tuple(fractions) != BACKTRACKING_FRACTIONS or revision["armijo_coefficient"] != 1e-4:
        raise ValueError("Backtracking Armijo schedule mismatch")
    metrics = summary["metrics"]
    if metrics["applied_optimizer_steps"] != steps or manifest["committed_budget"] != steps:
        raise ValueError("Backtracking committed budget mismatch")
    retained = list(csv.DictReader(io.StringIO(read("losses.csv").decode())))
    if [int(row["step"]) for row in retained] != list(range(1, steps + 1)):
        raise ValueError("Backtracking retained step sequence mismatch")
    audit = json.loads(read("step_safeguard_audit.json"))
    if [r["physical_call"] for r in audit] != list(range(1, metrics["optimizer_step_calls"] + 1)):
        raise ValueError("Backtracking physical step sequence mismatch")

    for row in audit:
        trials = row["trials"]
        fraction = row["accepted_fraction"]
        base, end, slope = (row[key] for key in ("loss_before", "loss_after", "gradient_dot_direction"))
        if (not trials or len(trials) > len(fractions)
            or [trial_alpha for trial_alpha, _ in trials] != fractions[:len(trials)]
            or not math.isfinite(base) or not math.isfinite(end)
            or not row["adam_moments_advanced"] or row["direction"] not in ("adam", "gradient_fallback")):
            raise ValueError("Malformed backtracking trial record")
        admissible = [
            (alpha, value) for alpha, value in trials if slope is not None and value is not None
            and math.isfinite(value) and value <= base + revision["armijo_coefficient"] * alpha * slope
        ]
        if row["trial_cap_exhausted"] != (fraction == 0) or row["parameter_noop"] != (fraction == 0):
            raise ValueError("Backtracking exhaustion flag mismatch")
        if row["accepted_below_v1_floor"] != (0 < fraction < V1_FRACTION_FLOOR):
            raise ValueError("Backtracking tiny-step flag mismatch")
        if fraction:
            if admissible != [(fraction, end)] or trials[-1] != [fraction, end]:
                raise ValueError("Backtracking failed first-sufficient-decrease check")
        elif admissible or len(trials) != len(fractions) or not row["zero_parameter_update"] or end != base:
            raise ValueError("Backtracking failed parameter restoration or trial exhaustion")

    committed = []
    for row in retained:
        call = int(row["physical_call"])
        if not 1 <= call <= len(audit):
            raise ValueError("Backtracking retained call missing from physical audit")
        physical = audit[call - 1]
        if physical["committed_step"] != int(row["step"]) or physical["phase"] != row["phase"]:
            raise ValueError("Backtracking retained call mismatch")
        for key in ("direction", "zero_parameter_update", "trial_cap_exhausted", "adam_moments_advanced",
                    "accepted_below_v1_floor", "parameter_noop"):
            if row[key] != str(physical[key]):
                raise ValueError(f"Backtracking retained/physical mismatch: {key}")
        if (int(row["trial_count"]) != len(physical["trials"]) or
            float(row["step_fraction"]) != physical["accepted_fraction"]):
            raise ValueError("Backtracking retained trial log mismatch")
        committed.append(physical)
    if [r["physical_call"] for r in audit if r["committed_step"] is not None] != [
        r["physical_call"] for r in committed
    ]:
        raise ValueError("Discarded attempts appear in the committed backtracking path")
    for key, expected in attempt_counts(audit, committed).items():
        if metrics[key] != expected:
            raise ValueError(f"Backtracking optimizer accounting mismatch: {key}")
    if (metrics["zero_physical_parameter_updates"] != len(audit) - metrics["physical_effective_updates"]
        or metrics["noop_physical_parameter_steps"] != sum(row["trial_cap_exhausted"] for row in audit)
        or metrics["continuation_replay_calls"] != sum("_neutral_replay_" in row["phase"] for row in audit)
        or metrics["line_search_trial_evaluations"] > metrics["safeguard_objective_evaluations"]
        or metrics["objective_evaluation_count"] < len(audit) + metrics["line_search_trial_evaluations"]):
        raise ValueError("Backtracking physical work accounting mismatch")
    if not all(math.isfinite(v) for k, v in metrics.items() if k.startswith("advdiff_")):
        raise ValueError("Nonfinite backtracking endpoint")
    return metrics


def verify(path):
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(names)!=len(set(names)):raise ValueError("Duplicate archive members")
        for name in names:
            p=PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name:raise ValueError("Unsafe archive member")
        checks=json.loads(archive.read("checksums/SHA256.json"))
        expected=set(names)-{"checksums/SHA256.json"}
        if set(checks)!=expected:raise ValueError("Checksum coverage mismatch")
        for name,digest in checks.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError(f"Checksum mismatch: {name}")
        identity=json.loads(archive.read("raw/study_identity.json"))
        protocol_revision = identity["protocol"].get("protocol_revision", V1_PROTOCOL)
        if protocol_revision not in (V1_PROTOCOL, BACKTRACKING_PROTOCOL):
            raise ValueError("Unknown AD stability protocol")
        if protocol_revision == BACKTRACKING_PROTOCOL:
            config_lf = archive.read("raw/input_config.yaml").replace(b"\r\n", b"\n")
            if hashlib.sha256(config_lf).hexdigest() != identity["input_config_sha256_lf"]:
                raise ValueError("Backtracking input config hash mismatch")
            if identity["seeds"] != list(range(5)):
                raise ValueError("Backtracking supplement requires the complete five-seed cohort")
        for seed in identity["seeds"]:
            summaries=[];manifests=[]
            for method in ("vanilla","vara_v2"):
                prefix=f"raw/seed_{seed}/{method}/"
                summary=json.loads(archive.read(prefix+"summary.json"));manifest=json.loads(archive.read(prefix+"fairness_manifest.json"))
                if summary["protocol_revision"] != protocol_revision:raise ValueError("Protocol mixing")
                if protocol_revision == BACKTRACKING_PROTOCOL:
                    verify_backtracking_arm(lambda name: archive.read(prefix + name), identity, seed, method)
                if summary["git_commit"]!=identity["source_commit"] or manifest["source_commit"]!=identity["source_commit"]:raise ValueError("Source SHA mismatch")
                if manifest["controller_reference_metrics_enabled"]:raise ValueError("Reference gating enabled")
                if hashlib.sha256(archive.read(prefix+"resolved_config.yaml")).hexdigest()!=manifest["resolved_config_sha256"]:raise ValueError("Resolved config hash mismatch")
                metrics=summary["metrics"];steps=identity["protocol"]["controller_v2"]["total_steps"]
                if metrics["applied_optimizer_steps"]!=steps:raise ValueError("Committed-step budget mismatch")
                rows=list(csv.DictReader(io.StringIO(archive.read(prefix+"losses.csv").decode())))
                if [int(r["step"]) for r in rows]!=list(range(1,steps+1)):raise ValueError("Retained loss-log steps mismatch")
                audit=json.loads(archive.read(prefix+"step_safeguard_audit.json"))
                if identity["protocol"]["ad_stability_revision"]["armijo_step_safeguard"]:
                    if len(audit)!=metrics["optimizer_step_calls"]:raise ValueError("Physical Adam calls/audit mismatch")
                    if any(r["loss_after"]>r["loss_before"] for r in audit):raise ValueError("Step safeguard violated")
                    if sum(r["parameter_noop"] for r in audit)!=metrics["noop_physical_parameter_steps"]:raise ValueError("No-op count mismatch")
                for name,value in metrics.items():
                    if name.startswith("advdiff_") and not math.isfinite(value):raise ValueError("Nonfinite primary/secondary metric retained")
                for file in ("checkpoints/initial.pt","checkpoints/final.pt","permitted_training_pools.npz"):
                    if prefix+file not in names:raise ValueError(f"Missing {prefix+file}")
                summaries.append(summary);manifests.append(manifest)
            for key in ("initial_model_parameter_hash","sparse_sample_hash"):
                if summaries[0][key]!=summaries[1][key]:raise ValueError(f"Paired {key} mismatch")
            for key in ("boundary_pool_sha256","initial_pool_sha256","diagnostic_pool_sha256","final_state_rule","resolved_config_sha256"):
                if manifests[0][key]!=manifests[1][key]:raise ValueError(f"Paired {key} mismatch")
        return {"verified_files":len(checks),"verified_pairs":len(identity["seeds"]),"source_commit":identity["source_commit"],
                **({"protocol_revision": protocol_revision} if protocol_revision == BACKTRACKING_PROTOCOL else {}),
                "scope":"Byte integrity, recorded fairness, log/budget/safeguard consistency; no claim about scientific superiority"}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("zip")
    print(json.dumps(verify(parser.parse_args().zip),indent=2))
