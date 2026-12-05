
"""Verify a reviewer-suite ZIP without loading any model checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source" if (HERE / "source").is_dir() else HERE.parent))
from src.baseline_comparisons.reviewer_protocol import report, pilot_selection


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        indexed = archive.namelist()
        require(len(indexed) == len(set(indexed)), "Duplicate ZIP members")
        for name in indexed:
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts and "\\" not in name,
                    f"Invalid ZIP member {name}")

        def read(name):
            return json.loads(archive.read(name))

        hashes = read("SHA256.json")
        require(set(indexed) == set(hashes) | {"SHA256.json"}, "ZIP hash inventory coverage mismatch")
        for name, expected in hashes.items():
            with archive.open(name) as handle:
                actual = hashlib.sha256()
                for chunk in iter(lambda: handle.read(2**20), b""):
                    actual.update(chunk)
                require(actual.hexdigest() == expected, f"ZIP checksum mismatch for {name}")
        plan, rows = read("plan.json"), read("arm_manifest.json")
        for name, expected in plan["source_hashes"].items():
            require(hashes.get("source/" + name) == expected, f"Source hash mismatch for {name}")
        jobs = {(job["seed"], job["arm"]): job for job in plan["jobs"]}
        allowed = {"COMPLETE", "CENSORED", "FAILED", "INTERRUPTED", "INCOMPLETE", "UNAVAILABLE"}
        paired = {}
        for row in rows:
            job = jobs[(row["seed"], row["arm"])]
            require(row["status"] in allowed and row["method"] == job["method"], "Invalid arm status")
            if job["availability"] == "blocked":
                require(row["status"] == "UNAVAILABLE", "Blocked implementation reported as available")
            if row["status"] not in {"COMPLETE", "CENSORED"}:
                continue
            prefix = "raw/" + row["path"] + "/"
            checksum = hashes.get(prefix + "summary.json")
            require(checksum == row["summary_sha256"], "Raw summary hash mismatch")
            inside = read(prefix + "artifact_manifest.json")
            require({prefix + k: v for k, v in inside.items()} ==
                    {k: v for k, v in hashes.items() if k.startswith(prefix) and
                     k != prefix + "artifact_manifest.json"}, "Raw run inventory mismatch")
            summary = read(prefix + "summary.json")
            config = read(prefix + "resolved_config.json")
            require((summary["seed"], summary["method"], summary["benchmark"]) ==
                    (row["seed"], job["method"], plan["benchmark"]), "Raw summary identity mismatch")
            require(summary["manifest"]["git_commit"] == plan["commit"] and
                    summary["manifest"]["runtime"] == plan["runtime"] and
                    summary["manifest"]["source_hashes"] == plan["source_hashes"] and
                    summary["budget_seconds"] == job["budget_seconds"] and config["policy"] == job["policy"],
                    "Raw summary config, runtime, or source mismatch")
            require(bool(summary["time_budget_censored_by_step_ceiling"]) == (row["status"] == "CENSORED"),
                    "Incorrect time-ceiling status")
            require(summary["smoke"] == (plan["stage"] == "smoke"), "Mixed smoke and scientific data")
            fair = {k: summary["manifest"][k] for k in ("contract_hash", "initialization_hash",
                    "initial_optimizer_hash", "observation_hash", "evaluation_grid_hash", "reference_definition_hash")}
            require(paired.setdefault(row["seed"], fair) == fair, "Mismatched paired observations or initialization")
            row["summary"] = summary

        def decisions(row):
            name = "raw/" + row["path"] + "/decisions.json"
            return read(name) if name in hashes else None

        regenerated = report(plan, rows, decisions)
        require(regenerated == read("paired_report.json"), "Paired statistics or guard report differs from raw evidence")
        if "pilot_freeze.json" in hashes:
            freeze = read("pilot_freeze.json")
            content_hash = freeze.pop("content_sha256")
            require(digest(freeze) == content_hash, "Pilot freeze hash mismatch")
            require(freeze["commit"] == plan["commit"] and freeze["runtime"] == plan["runtime"],
                    "Pilot and suite runtime or implementation mismatch")
            if plan["stage"] == "pilot":
                reranked = pilot_selection(plan, rows)
                reranked["normalization_scales"] = {str(k): v for k, v in reranked["normalization_scales"].items()}
                require(freeze == reranked, "Pilot selection differs from raw diagnostics")
            if plan["stage"] == "final":
                require(content_hash == plan["freeze_hash"], "Final cohort freeze mismatch")
        else:
            require(plan["stage"] != "final", "Final campaign lacks its pilot freeze")
        return dict(coverage=regenerated["coverage"], evidence_status=regenerated["evidence_status"],
                    checked_files=len(hashes), panel_status={k: v["coverage"] for k, v in regenerated["panels"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(verify_archive(parser.parse_args().archive), indent=2))
