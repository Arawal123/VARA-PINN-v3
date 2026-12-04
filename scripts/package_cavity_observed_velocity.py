"""Build a checksummed publication supplement from all 15 verified cavity arms."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.package_cavity_full_guard_revision import flatten, tables
from scripts.verify_cavity_observed_zip import CHECKSUMS, verify
from src.training.cavity_full_guard_revision import file_hash
from src.training.cavity_observed_revision import METHODS, PRIMARY, SCORE_METRICS, SEEDS
from src.training.cavity_observed_storage import (
    SEAL, atomic_json, attempts_for, audit_suite, physical_ledger, read_json, source_identity, suite_path,
)

ZIP_NAME = "Cavity_Re100_Unified_V2_2pct_5Seed_supplement.zip"
LABELS = dict(zip(METHODS, ("Vanilla", "Guarded region-only V2", "Full V2")))
CONTRASTS = METHODS[:2]


def paired_results(selected):
    rows, summaries = [], []
    for baseline, metric in itertools.product(CONTRASTS, SCORE_METRICS):
        for seed in SEEDS:
            left = selected[seed, baseline][1]["metrics"][metric]
            right = selected[seed, METHODS[2]][1]["metrics"][metric]
            delta = right - left
            rows.append({"contrast": f"full_v2_vs_{baseline}", "baseline_method": baseline,
                         "metric": metric, "primary": metric == PRIMARY, "seed": seed,
                         "baseline": left, "full_v2": right, "full_minus_baseline": delta,
                         "gain_percent": -100 * delta / abs(left) if left != 0 else np.nan,
                         "outcome": "win" if delta < 0 else "loss" if delta > 0 else "tie",
                         "source_baseline": selected[seed, baseline][0].name,
                         "source_full": selected[seed, METHODS[2]][0].name})
    paired = pd.DataFrame(rows)
    resamples = np.asarray(list(itertools.product(range(len(SEEDS)), repeat=len(SEEDS))))
    for (contrast, metric), group in paired.groupby(["contrast", "metric"], sort=False):
        deltas = group.full_minus_baseline.to_numpy()
        percentages = group.gain_percent.dropna()
        low, high = np.percentile(deltas[resamples].mean(axis=1), [2.5, 97.5])
        worst = group.loc[group.full_minus_baseline.idxmax()]
        loss = worst.full_minus_baseline > 0
        percentage_low, percentage_high = (np.nan, np.nan)
        if len(percentages) == len(SEEDS):
            percentage_low, percentage_high = np.percentile(
                percentages.to_numpy()[resamples].mean(axis=1), [2.5, 97.5]
            )
        summaries.append({"contrast": contrast, "metric": metric, "primary": metric == PRIMARY,
                          "pairs": len(group), "mean_difference": deltas.mean(), "median_difference": np.median(deltas),
                          "mean_gain_percent": percentages.mean(), "median_gain_percent": percentages.median(),
                          "pairs_with_defined_gain_percent": len(percentages),
                          "descriptive_95pct_mean_difference_low": low, "descriptive_95pct_mean_difference_high": high,
                          "descriptive_95pct_mean_gain_low": percentage_low, "descriptive_95pct_mean_gain_high": percentage_high,
                          "wins": int((deltas < 0).sum()), "ties": int((deltas == 0).sum()),
                          "losses": int((deltas > 0).sum()), "worst_regression": max(0.0, worst.full_minus_baseline),
                          "worst_regression_seed": worst.seed if loss else None,
                          "worst_regression_gain_percent": worst.gain_percent if loss else None})
    return paired, pd.DataFrame(summaries)


def evidence(selected, directory):
    records, pair_rows = [], []
    for (seed, method), (attempt, _) in selected.items():
        records.extend({"method": method, "attempt": attempt.name, **row}
                       for row in read_json(attempt / "revision_decisions.json"))
        pair_rows.extend({"seed": seed, "method": method, "attempt": attempt.name, **row}
                         for row in read_json(attempt / "probe_pairs.json"))
    directory.mkdir()
    flatten(records).to_csv(directory / "decisions.csv", index=False)
    atomic_json(directory / "decisions.json", records)
    atomic_json(directory / "probe_pairs.json", pair_rows)
    observed = [row for row in records if row.get("comparison_mode") == "counterfactual"]
    highlight = next((row for row in observed if row["accepted"]), None)
    if highlight is None and observed:
        highlight = max(observed, key=lambda row: max(row["guard_changes"].values()))
    atomic_json(directory / "intervention_trace.json", {
        "selection": "First accepted in seed and method order, otherwise largest measured guard change.",
        "probed_count": len(observed), "trace": highlight,
        "provenance": "Match seed, method, attempt, block and candidate in raw/runs.",
    })
    return highlight


def figures(root, selected, paired, highlight):
    directory = root / "figures"
    directory.mkdir()
    result = paired[paired.primary]
    result.to_csv(directory / "paired_primary_data.csv", index=False)
    fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(8, 3.8), sharey=True, layout="constrained")
    for ax, baseline in zip(axes, CONTRASTS):
        group = result[result.baseline_method == baseline]
        for row in group.itertuples():
            color = {"win": "#00695c", "loss": "#a12e32", "tie": "#626d78"}[row.outcome]
            ax.plot([0, 1], [row.baseline, row.full_v2], marker="o", color=color, alpha=.8)
            ax.annotate(str(row.seed), (1, row.full_v2), xytext=(6, 0), textcoords="offset points")
        ax.set_xticks([0, 1], [LABELS[baseline], "Full V2"])
        ax.set_xlim(-.15, 1.20)
    axes[0].set_ylabel("Full-field velocity relative L2")
    save_figure(fig, directory / "paired_primary")

    fig, axes = plt.subplots(2, len(SEEDS), figsize=(13, 5.1), layout="constrained")
    profile_rows = []
    for seed in SEEDS:
        for method in METHODS:
            attempt = selected[seed, method][0]
            with np.load(attempt / "final_figure_data.npz", allow_pickle=False) as source:
                for index, component in enumerate(("u", "v")):
                    position = source[f"ghia_{component}_xy"][:, 1 - index]
                    prediction = source[f"ghia_{component}_pred"].ravel()
                    reference = source[f"ghia_{component}_ref"].ravel()
                    order = position.argsort()
                    ax = axes[index, seed]
                    line = ax.plot(position[order], prediction[order], label=LABELS[method])[0]
                    if method == METHODS[0]:
                        ax.scatter(position, reference, s=12, c="#262626", label="Ghia", zorder=4)
                    ax.set_title(f"Seed {seed}" if index == 0 else "")
                    ax.set_xlabel(("y", "x")[index])
                    if seed == 0:
                        ax.set_ylabel(f"{component} centerline velocity")
                    profile_rows.extend({"seed": seed, "method": method, "component": component,
                                         "position": p, "prediction": v, "ghia": ref}
                                        for p, v, ref in zip(position, prediction, reference))
    axes[0, 0].legend(fontsize=7, loc="best")
    pd.DataFrame(profile_rows).to_csv(directory / "ghia_centerline_data.csv", index=False)
    save_figure(fig, directory / "ghia_centerlines")

    if highlight is not None:
        changes = highlight["guard_changes"]
        names, values = list(changes), 100 * np.asarray(list(changes.values()))
        frame = pd.DataFrame({"guard": names, "percent_change": values, "allowed_percent": 2.0})
        frame.to_csv(directory / "intervention_guard_data.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
        ax.barh(names, values, color=np.where(values > 2., "#a12e32", "#00695c"))
        ax.axvline(2, linestyle="--", c="#626d78", label="Guard limit")
        ax.legend()
        ax.set_xlabel("Action vs neutral guard change (%)")
        status = "Accepted" if highlight["accepted"] else "Rejected"
        ax.set_title(f"{status} probe · Seed {highlight['seed']} · Block {highlight['block'] + 1}")
        save_figure(fig, directory / "intervention_guards")


def save_figure(fig, prefix):
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(prefix.with_suffix(suffix), dpi=220)
    plt.close(fig)


def write_report(directory, suite, selected, identity, config, audit, lineage):
    results = directory / "results"
    paired, summary = paired_results(selected)
    tables(paired, results, "all_paired_values")
    tables(summary, results, "all_paired_summaries")
    for method in CONTRASTS:
        tables(paired[paired.primary & (paired.baseline_method == method)], results, f"primary_vs_{method}")
    tables(summary[summary.primary], results, "primary_summary")
    tables(paired[paired.outcome == "loss"], results, "negative_outcomes")
    pd.DataFrame([{"seed": seed, "method": method, **manifest["metrics"]}
                  for (seed, method), (_, manifest) in selected.items()]).to_csv(results / "arm_metrics.csv", index=False)
    tables(pd.DataFrame([{"seed": seed, "method": method, **manifest["compute"]}
                         for (seed, method), (_, manifest) in selected.items()]), directory / "compute", "completed_arms")
    attempt_rows = []
    selection = {path for path, _ in selected.values()}
    for seed, method in itertools.product(SEEDS, METHODS):
        for attempt in attempts_for(suite, seed, method):
            ledger = physical_ledger(attempt)
            records = event_rows(attempt / "events.jsonl")
            elapsed = max((row.get("elapsed", 0) for row in records), default=0.)
            attempt_rows.append({"seed": seed, "method": method, "attempt": attempt.name,
                                 "selected": attempt in selection, "sealed": (attempt / SEAL).exists(),
                                 "last_recorded_elapsed_seconds": elapsed, **ledger})
    atomic_json(directory / "compute" / "attempt_costs.json", attempt_rows)
    pd.json_normalize(attempt_rows).to_csv(directory / "compute" / "attempt_costs.csv", index=False)
    atomic_json(directory / "provenance" / "identity.json", identity)
    atomic_json(directory / "provenance" / "lineage.json", lineage)
    atomic_json(directory / "provenance" / "resolved_config.json", config)
    atomic_json(directory / "fairness" / "audit.json", audit)
    pd.DataFrame(audit["checks"]).to_csv(directory / "fairness" / "audit.csv", index=False)
    trace = evidence(selected, directory / "guard_evidence")
    figures(directory, selected, paired, trace)
    for path, expected in identity["references"].items():
        dest = directory / "reference" / Path(path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, dest)
        if file_hash(dest) != expected["working_sha256"]:
            raise RuntimeError(f"Reference changed during packaging: {path}")
    source = directory / "provenance" / "pinned_source.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(source), identity["source_sha"],
                    "src", "configs", "scripts", "requirements.txt", "requirements-cavity-revision.txt"],
                   cwd=ROOT, check=True)
    shutil.copy2(ROOT / "scripts/verify_cavity_observed_zip.py", directory / "verify_cavity_observed_zip.py")
    (directory / "README.md").write_text(README, encoding="utf-8")


def event_rows(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    # A hard disconnect may leave one partial line. The raw file is preserved.
    return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith(b"\n")]


def build_archive(suite, config, identity):
    audit, selected = audit_suite(suite, config, identity)
    if not audit["passed"]:
        raise RuntimeError("All 15 arms and their paired fairness checks must pass")
    paths = [path for section in ("runs", "sessions") for path in (suite / section).rglob("*") if path.is_file()]
    lineage = {
        "source_sha": identity["source_sha"], "resolved_config_sha256": identity["resolved_config_sha256"],
        "selected": {f"{seed}/{method}": path.relative_to(suite).as_posix()
                     for (seed, method), (path, _) in selected.items()},
        "raw_sha256": {path.relative_to(suite).as_posix(): file_hash(path) for path in sorted(paths)},
    }
    archive = suite / ZIP_NAME
    if archive.exists():
        try:
            result = verify(archive)
            with zipfile.ZipFile(archive) as previous:
                if json.loads(previous.read("provenance/lineage.json")) == lineage:
                    return result
        except (ValueError, OSError, KeyError, zipfile.BadZipFile):
            pass
    with tempfile.TemporaryDirectory(prefix="cavity-observed-package-") as directory:
        stage = Path(directory)
        write_report(stage, suite, selected, identity, config, audit, lineage)
        members = {path.relative_to(stage).as_posix(): file_hash(path)
                   for path in stage.rglob("*") if path.is_file()}
        members.update({f"raw/{name}": value for name, value in lineage["raw_sha256"].items()})
        local_zip = stage / ZIP_NAME
        with zipfile.ZipFile(local_zip, "x", zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
            for member, expected in sorted(members.items()):
                path = suite / member.removeprefix("raw/") if member.startswith("raw/") else stage / member
                bundle.write(path, member)
            bundle.writestr(CHECKSUMS, "".join(f"{value}  {name}\n" for name, value in sorted(members.items())))
        local = verify(local_zip)
        drive_temp = suite / f".{ZIP_NAME}.{uuid.uuid4().hex}.partial"
        try:
            shutil.copy2(local_zip, drive_temp)
            if file_hash(drive_temp) != local["sha256"]:
                raise RuntimeError("Drive copy failed verification")
            drive_temp.replace(archive)
        finally:
            drive_temp.unlink(missing_ok=True)
    return verify(archive)


README = """# Re=100 lid-driven cavity supplementary evidence

The primary endpoint is velocity_full_rel_l2 on the inherited 96 by 96 final
test grid against the pinned full-field CFD reference. Report full V2 versus
Vanilla and full V2 versus guarded region-only independently. Negative paired
outcomes, including u and v centerline regressions, remain in the tables.
The first contrast measures transfer of the shared controller to this task.
The second measures the increment from component-aware targeting and routing.
All endpoints use the last committed Adam state and seeds 0 through 4.

Full V2 uses actual patch losses for continuity, both momentum equations,
raw momentum tail, the active balanced wall, and sparse u and v. Weak scores
are scaled by their first post-warmup mean over supported patches, floored at
1e-12, with inherited EMA. Region-only uses the arithmetic mean of these
fixed-scale scores over supported channels, one patch-keyed multiplier field,
and patch-only memory. The support mean is order-invariant. Full V2 compares
raw target losses. Both guarded arms rotate bounded shortlist priority by
block across available weak targets, offering one effective proposal per
target before additional action families, with sampling, local and joint
families available to each. Existing V2 rank, trust, memory and Pareto logic
selects from that shortlist. Whole-pool velocity MSE is guarded and both
sparse component changes are audited. Candidate and neutral probes share
the same pre-state and retain exactly one ten-step trajectory when tried.

Differences are full V2 minus baseline; percentage gains are the negative
difference divided by the absolute baseline. A zero baseline leaves the
percentage undefined. Exact zero differences count as ties. Descriptive
percentile bootstrap intervals enumerate all 5^5 ordered resamples of the
paired seeds and summarize the mean. With five seeds, these intervals are
descriptive. Baseline-specific tables retain all five paired values.

Each arm uses 4,000 committed steps. Physical Adam calls include discarded
trial work; diagnostic and gradient work is reported separately. Attempts
abandoned on interruption remain in raw data and attempt accounting, which
reports the durable physical-call prefix. Work in flight at hardware or
filesystem failure can be unobserved. No interrupted trajectory is resumed.

The lineage maps to the exact raw attempt for each arm. Raw logs contain
proposal status, guard values, observation changes, supported patches,
pre-state identities, rollback, and trust and action memory. The highlighted
mechanism trace comes from an actual accepted or rejected probe when present.
Final figure inputs and the reference provenance are archived alongside the
raw metrics and final checkpoints. Run verify_cavity_observed_zip.py with
the archive path to verify CRC and every recorded SHA-256.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--config-sha", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config, identity = source_identity(args.source_sha, args.config_sha)
    print(json.dumps(build_archive(suite_path(args.output_root, identity), config, identity)))


if __name__ == "__main__":
    main()
