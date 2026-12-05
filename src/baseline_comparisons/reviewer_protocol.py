
"""Prespecified arm groups, pilot selection, and per-group evidence accounting."""
from collections import Counter
from copy import deepcopy
import math
import statistics

from .registry import ADAPTIVE, METHODS
from .statistics import holm, paired_effect

PRIMARY_METRIC = {"allen_cahn": "allen_cahn_u_rel_l2", "kovasznay": "velocity_rel_l2"}
DEVELOPMENT_SEEDS = [1000, 1001]
PILOT_STEPS = 1000
GOLD = "vara_v2"
VANILLA = "vanilla"
EXTRA = "vanilla_extra_work"
COHORTS = {"five": list(range(5)), "ten": list(range(10))}
WALL_ARMS = {"time_vanilla": VANILLA, "time_vara_v2": GOLD, "time_ropinn": "ropinn",
             "time_pars_openreview": "pars_openreview", "time_region_only": "region_only"}
GROUPS = {
    "allen_cahn": {
        "core": [VANILLA, GOLD, "ropinn", "pars", "pars_openreview", "rad", "relobralo", EXTRA],
        "guard": [GOLD, "ac_guard_veto_off", "ac_legacy_no_guard"],
        "sensitivity": [GOLD, "ac_probe_10", "ac_probe_50", "ac_guard_01", "ac_guard_04"],
        "historical": [VANILLA, GOLD, "rar", "rar_fixed", "self_adaptive_legacy", "residual_attention",
                       "gradient_balanced", "relobralo_legacy", "relobralo"],
        "enhanced": [VANILLA, GOLD, "self_adaptive", "gpinn"],
        "wall_time": ["time_vanilla", "time_vara_v2", "time_ropinn", "time_pars_openreview"],
    },
    "kovasznay": {
        "core": [VANILLA, GOLD, "region_only"],
        "components": [GOLD, "sampling_only", "local_loss_only", "guard_veto_off"],
        "operators": [VANILLA, "fd", "lsfd", GOLD],
        "wall_time": ["time_vanilla", "time_vara_v2", "time_region_only"],
    },
}
ALTERNATIVES = {
    "ropinn": {"initial_region": 3e-4},
    "pars_openreview": {"radius": .02},
    "rad": {"k": 2., "c": 0.},
    "relobralo": {"temperature": .3},
    "self_adaptive": {"lr": .001},
    "gpinn": {"weight": .001},
    "fd": {"spacing": .0125},
}
DEFAULT_OVERRIDES = {
    "pars_openreview": dict(regions=3, population=12, generations=4, window=100, radius=.01,
                           data_threshold=.001, gamma=2., objective_points=64),
    "fd": {"spacing": .025},
    "lsfd": {"neighbors": 18, "condition_limit": 1e5},
    "gradient_balanced": {"update_every": 10, "ema": .9, "minimum": .05, "maximum": 20.},
    "residual_attention": {"decay": .999, "eta": .01, "maximum": 10.},
    "self_adaptive_legacy": {"lr": .01, "maximum": 20., "logit_limit": 8.},
    "relobralo_legacy": {"temperature": .1, "alpha": .999, "random_lookback_probability": .999},
}
REFERENCES = {"wall_time": "time_vara_v2", "operators": VANILLA}
PRESET_CONTROLS = ADAPTIVE - {GOLD}


def arm_method(arm):
    return WALL_ARMS.get(arm, arm.split("--")[0])


def method_settings(method, defaults, candidate=None):
    section = "rad" if method in ("rar", "rar_fixed") else method
    policy = {"checkpoint_every": defaults["checkpoint_every"]}
    settings = deepcopy(defaults.get(section, DEFAULT_OVERRIDES.get(section, {})))
    if candidate == "alternative":
        settings.update(ALTERNATIVES[method])
    if settings:
        policy[section] = settings
    return policy


def make_plan(benchmark, stage, groups, cohort, defaults, *, commit, sources, runtime, freeze=None):
    if stage == "pilot":
        seeds = DEVELOPMENT_SEEDS
        panel = {}
        methods = list(dict.fromkeys(arm_method(a) for group in GROUPS[benchmark].values() for a in group))
        for method in methods:
            if method in PRESET_CONTROLS or method == EXTRA or METHODS[method]["status"] == "blocked":
                continue
            panel[method] = [method + "--default"]
            if method in ALTERNATIVES:
                panel[method].append(method + "--alternative")
        panels = {name: {"arms": arms, "seeds": seeds, "primary": False} for name, arms in panel.items()}
    else:
        seeds = [999] if stage == "smoke" else COHORTS[cohort]
        chosen = list(GROUPS[benchmark]) if groups == ["all"] else groups
        panels = {
            name: dict(arms=GROUPS[benchmark][name],
                       seeds=seeds[:3] if name == "sensitivity" else seeds,
                       primary=stage == "final" and name == "core")
            for name in chosen
        }
    arms = list(dict.fromkeys(a for panel in panels.values() for a in panel["arms"]))
    jobs = []
    for seed in seeds:
        for arm in arms:
            if not any(seed in p["seeds"] and arm in p["arms"] for p in panels.values()):
                continue
            method = arm_method(arm)
            candidate = arm.partition("--")[2] if stage == "pilot" else (
                freeze["selected"].get(method, {}).get("candidate") if freeze else None)
            policy = method_settings(method, defaults, candidate)
            if stage == "smoke":
                policy["checkpoint_every"] = 5
                if "rad" in policy:
                    policy["rad"].update(candidate_pool=40, chunk_size=20)
                if "pars_openreview" in policy:
                    policy["pars_openreview"].update(population=4, generations=2, window=5, objective_points=6)
            jobs.append(dict(arm=arm, method=method, seed=seed, policy=policy,
                availability=METHODS[method]["status"], reason=METHODS[method].get("reason"),
                source=METHODS[method], step_cap=PILOT_STEPS if stage == "pilot" else None,
                work_dependency=GOLD if arm == EXTRA else None,
                budget_seconds=freeze["wall_seconds"] if arm in WALL_ARMS and freeze else None))
    return dict(schema=1, benchmark=benchmark, metric=PRIMARY_METRIC[benchmark],
        stage=stage, cohort=cohort if stage == "final" else None, seeds=seeds,
        known_final_seeds=[s for s in seeds if stage == "final" and s < 5],
        fresh_final_seeds=[s for s in seeds if stage == "final" and 5 <= s < 10],
        runtime=runtime, commit=commit, source_hashes=sources, panels=panels, jobs=jobs,
        freeze_hash=freeze["content_sha256"] if freeze else None)


def pilot_selection(plan, rows, smoke=False):
    index = {(row["seed"], row["arm"]): row for row in rows}
    scales = {}
    selections = {}
    attempted = []
    for seed in plan["seeds"]:
        control = index.get((seed, "vanilla--default"), {})
        if control.get("status") != "COMPLETE":
            raise ValueError("A complete Vanilla diagnostic baseline is required for each development seed")
        scales[seed] = {k: max(v, 1e-12) for k, v in control["summary"]["pilot_scales"].items()}
    for method, panel in sorted(plan["panels"].items()):
        ranked = []
        for position, arm in enumerate(panel["arms"]):
            results = []
            for seed in panel["seeds"]:
                row = index[(seed, arm)]
                score = None
                if row["status"] == "COMPLETE":
                    values = row["summary"]["metrics"]
                    if set(values) == set(scales[seed]) and all(
                            isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()):
                        score = statistics.mean(values[n] / s for n, s in scales[seed].items())
                results.append(score)
                attempted.append(dict(seed=seed, arm=arm, status=row["status"], score=score,
                    raw_path=row.get("path"), summary_sha256=row.get("summary_sha256"),
                    policy=next(j["policy"] for j in plan["jobs"] if j["seed"] == seed and j["arm"] == arm)))
            if all(result is not None for result in results):
                ranked.append((statistics.mean(results), position, arm))
        if ranked:
            score, _, arm = min(ranked)
            selections[method] = dict(candidate=arm.partition("--")[2], score=score, arm=arm)
    vanilla = [index[(seed, "vanilla--default")]["summary"] for seed in plan["seeds"]]
    seconds = statistics.median(row["compute"]["seconds"] / row["committed_steps"] for row in vanilla) * 3200
    unspent = {method: (2 - len(panel["arms"])) * len(panel["seeds"]) * PILOT_STEPS
               for method, panel in plan["panels"].items()}
    return dict(benchmark=plan["benchmark"], development_seeds=plan["seeds"], commit=plan["commit"],
        source_hashes=plan["source_hashes"], runtime=plan["runtime"], selected=selections,
        wall_seconds=seconds, tried=attempted, normalization_scales=scales,
        methods_without_finite_complete_candidate=sorted(set(plan["panels"]) - set(selections)),
        unspent_retained_step_allowance=unspent,
        preset_controls_without_tuning=sorted({arm_method(a) for arms in GROUPS[plan["benchmark"]].values()
                                               for a in arms} & PRESET_CONTROLS),
        criterion="Mean over common diagnostic pointwise MSE channels divided by seed-specific initial Vanilla MSE; minimize the mean over development seeds. Default first on exact ties. A failed or incomplete setting is ineligible.",
        smoke=smoke)


def decision_audit(decisions):
    categories = Counter()
    accepted = Counter()
    guard = {}
    vetoes = []
    for row in decisions:
        changes = row.get("guard_changes", {k.removeprefix("guard_changes_"): v for k, v in row.items()
                                           if k.startswith("guard_changes_")})
        limits = row.get("guard_noise", {k.removeprefix("guard_noise_"): v for k, v in row.items()
                                        if k.startswith("guard_noise_")})
        reason = row.get("rollback_reason")
        if row.get("prefiltered"):
            categories["prefiltered"] += 1
        elif changes and row.get("comparison_mode") == "counterfactual":
            categories["paired_probe"] += 1
            categories["target_passed"] += row["observed_target_improvement"] > row["target_noise"]
            categories["rolled_back"] += not row["accepted"]
        elif row.get("comparison_mode") == "temporal_no_rollback":
            categories["unguarded_actions_applied"] += 1
            continue
        else:
            categories["other_decision"] += 1
        if row["accepted"]:
            categories["accepted"] += 1
            accepted[(row["variable"], row["patch_id"], row["action_type"])] += 1
        if reason == "pareto_guard_violation" and row.get("comparison_mode") == "counterfactual" and changes:
            vetoes.append(dict(block=row["block"], proposal=row, protected_violations={
                name: val for name, val in changes.items() if val > limits[name]}))
        for name, change in changes.items():
            data = guard.setdefault(name, dict(n=0, worsened=0, beyond_limit=0, retained_worsened=0,
                                              positive_changes=[], accepted_changes=[]))
            data["n"] += 1
            data["worsened"] += change > 0
            data["beyond_limit"] += change > limits[name]
            data["retained_worsened"] += row["accepted"] and change > 0
            if change > 0:
                data["positive_changes"].append(change)
            if row["accepted"]:
                data["accepted_changes"].append(change)
    return dict(proposals=len(decisions), counts=dict(categories), protected=guard,
                acceptance_counts=[dict(channel=k[0], patch=k[1], action=k[2], count=v)
                                   for k, v in sorted(accepted.items())],
                veto_examples=vetoes)


def report(plan, rows, read_decisions):
    index = {(row["seed"], row["arm"]): row for row in rows}
    if len(index) != len(rows) or set(index) != {(j["seed"], j["arm"]) for j in plan["jobs"]}:
        raise ValueError("The status manifest must cover every planned job exactly once")
    panels, guard_audits = {}, []
    metric = plan["metric"]
    for name, panel in plan["panels"].items():
        completeness = {}
        for arm in panel["arms"]:
            completeness[arm] = {str(seed): index[(seed, arm)]["status"] for seed in panel["seeds"]}
        statuses = {state for seeds in completeness.values() for state in seeds.values()}
        coverage = "COMPLETE" if statuses == {"COMPLETE"} else "PARTIAL"
        available_coverage = "COMPLETE" if statuses <= {"COMPLETE", "UNAVAILABLE"} else "PARTIAL"
        contrasts = {}
        if plan["stage"] != "pilot":
            reference = REFERENCES.get(name, GOLD)
            for arm in panel["arms"]:
                if arm == reference:
                    continue
                pairs = []
                for seed in panel["seeds"]:
                    a, b = index[(seed, reference)], index[(seed, arm)]
                    if a["status"] == b["status"] == "COMPLETE":
                        left, right = a["summary"]["metrics"][metric], b["summary"]["metrics"][metric]
                        pairs.append(dict(seed=seed, reference_error=left, competitor_error=right,
                                          difference=left - right,
                                          percent_gain=100 * (right - left) / right if right else None))
                inference = None
                if plan["stage"] == "final" and len(pairs) == len(panel["seeds"]):
                    inference = paired_effect([p["reference_error"] for p in pairs],
                                              [p["competitor_error"] for p in pairs])
                contrasts[arm] = dict(reference=reference, pairs=pairs, inference=inference)
            if name == "operators":
                contrasts[GOLD]["role"] = "adaptive AD context"
            if panel["primary"]:
                family = list(contrasts)
                if plan["benchmark"] == "kovasznay":
                    family = ["region_only"]
                if plan["benchmark"] == "allen_cahn":
                    # Keep ACS PaRS in the prespecified family at p=1 while unavailable.
                    # The OpenReview adaptation appears in this family as a separate contrast.
                    family.remove(EXTRA)
                pvalues = {arm: contrasts[arm]["inference"]["exact_sign_flip_p"]
                           if contrasts[arm]["inference"] else 1. for arm in family}
                for arm, adjusted in holm(pvalues).items():
                    contrasts[arm]["holm_exact_sign_flip_p"] = adjusted if contrasts[arm]["inference"] else None
                contrasts[EXTRA if plan["benchmark"] == "allen_cahn" else VANILLA]["role"] = "context"
        panels[name] = dict(coverage=coverage, available_coverage=available_coverage,
                            arms=completeness, primary=panel["primary"], contrasts=contrasts)
    for row in rows:
        if row["status"] in {"COMPLETE", "CENSORED"}:
            decisions = read_decisions(row)
            if decisions is not None:
                guard_audits.append(dict(seed=row["seed"], arm=row["arm"], **decision_audit(decisions)))
    full_vetoes = [(row["seed"], ex["block"], ex) for row in guard_audits if row["arm"] == GOLD
                   for ex in row["veto_examples"]]
    earliest = min(full_vetoes, key=lambda x: x[:2]) if full_vetoes else None
    return dict(stage=plan["stage"], benchmark=plan["benchmark"], metric=metric, panels=panels,
        evidence_status="engineering_fixture" if plan["stage"] == "smoke" else
            "reference_free_development" if plan["stage"] == "pilot" else "prespecified_final",
        coverage="COMPLETE" if all(x["coverage"] == "COMPLETE" for x in panels.values()) else "PARTIAL",
        guard_audits=guard_audits,
        guard_example_rule="Earliest seed ID, then earliest retained full V2 block with target pass and component veto versus same-duration neutral probe.",
        guard_example={"seed": earliest[0], **earliest[2]} if earliest else None)
