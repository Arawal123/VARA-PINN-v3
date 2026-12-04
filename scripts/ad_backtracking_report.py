"""Reference outcomes and predeclared comparisons for the backtracking follow-up."""

import json
from statistics import mean, median

from src.pde_generalization.ad_step_audit import BACKTRACKING_FRACTIONS, BACKTRACKING_PROTOCOL

# Exact fields and trailing zero-update counts from the two supplied ZIPs.
V1_ARCHIVE_SHA256 = "04c89a493e319b6888bd91606c38243e8ec6d7ecb1c9efbfc0a4482e0054b7a9"
HISTORICAL_ARCHIVE_SHA256 = "4d86aef428651e152ed2dadb1d5d303957a72868de161a8a9328e372f064f6b6"
V1_VARA_FIELD = (0.03703700751066208, 0.04571981355547905, 0.043148744851350784,
                 0.04306734353303909, 0.03344199061393738)
V1_TRAILING_NOOPS = {"vanilla": (2430, 2674, 1968, 1969, 1444),
                     "vara_v2": (1899, 2311, 1919, 1969, 1444)}
HISTORICAL_VARA_FIELD = {1: 0.049375057220458984, 3: 0.19134284555912018}
FIELD_METRIC = "advdiff_u_rel_l2"


def write_backtracking_report(package, metrics, seeds):
    vanilla = [metrics[seed, "vanilla"][FIELD_METRIC] for seed in seeds]
    vara = [metrics[seed, "vara_v2"][FIELD_METRIC] for seed in seeds]
    gates = []
    tails = []
    for seed, baseline, candidate in zip(seeds, vanilla, vara):
        if seed in HISTORICAL_VARA_FIELD:
            historical = HISTORICAL_VARA_FIELD[seed]
            gates.append({"seed": seed, "vanilla": baseline, "vara_v2": candidate,
                          "historical_v2": historical, "beats_or_ties_matched_vanilla": candidate <= baseline,
                          "improves_historical_v2": candidate < historical})
        for method, v1_counts in V1_TRAILING_NOOPS.items():
            tail = metrics[seed, method]["trailing_noop_attempts"]
            tails.append({"seed": seed, "method": method, "trailing_noop_attempts": tail,
                          "last_nonzero_committed_step": metrics[seed, method]["last_nonzero_committed_step"],
                          "v1_trailing_noop_attempts": v1_counts[seed],
                          "v1_scale_tail_at_least_1444_attempts": tail >= 1444})

    prior_vara = [V1_VARA_FIELD[seed] for seed in seeds]
    largest_gap = max(zip(seeds, vanilla, vara), key=lambda row: row[2] - row[1])
    worst_seed, worst_vanilla, worst_vara = largest_gap
    ratios = [(seed, candidate / baseline) for seed, baseline, candidate in zip(seeds, vanilla, vara)
              if baseline > 0]
    worst_ratio = max(ratios, key=lambda pair: pair[1], default=None)
    wins = sum(candidate < baseline for baseline, candidate in zip(vanilla, vara))
    report = {
        "protocol_revision": BACKTRACKING_PROTOCOL,
        "report_endpoint": FIELD_METRIC,
        "reference_archives_sha256": {"v1": V1_ARCHIVE_SHA256, "historical": HISTORICAL_ARCHIVE_SHA256},
        "armijo_fractions": BACKTRACKING_FRACTIONS,
        "trial_cap": len(BACKTRACKING_FRACTIONS),
        "primary_gates": {
            "strict_wins": wins,
            "ties": sum(candidate == baseline for baseline, candidate in zip(vanilla, vara)),
            "losses": sum(candidate > baseline for baseline, candidate in zip(vanilla, vara)),
            "at_least_four_strict_wins": wins >= 4,
            "mean_v2_minus_vanilla": mean(candidate - baseline for baseline, candidate in zip(vanilla, vara)),
            "mean_v2_below_vanilla": mean(vara) < mean(vanilla),
            "all_within_ten_percent_of_matched_vanilla": all(
                candidate <= 1.10 * baseline for baseline, candidate in zip(vanilla, vara)),
            "historical_failure_seeds": gates,
        },
        "worst_absolute_difference": {"seed": worst_seed, "v2_minus_vanilla": worst_vara - worst_vanilla,
                                      "vanilla": worst_vanilla, "vara_v2": worst_vara},
        "worst_defined_v2_over_vanilla_ratio": worst_ratio,
        "v2_absolute_accuracy_vs_v1": {
            "v1_mean": mean(prior_vara), "backtracking_mean": mean(vara), "mean_improved": mean(vara) < mean(prior_vara),
            "v1_median": median(prior_vara), "backtracking_median": median(vara),
            "median_improved": median(vara) < median(prior_vara),
        },
        "terminal_noop_tails": tails,
        "any_v1_scale_tail_at_least_1444_attempts": any(t["v1_scale_tail_at_least_1444_attempts"] for t in tails),
    }
    (package / "statistics" / "backtracking_outcomes.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
