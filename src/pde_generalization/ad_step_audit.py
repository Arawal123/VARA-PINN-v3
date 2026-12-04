"""Committed and physical optimizer accounting for the AD backtracking protocol."""

from itertools import groupby

V1_PROTOCOL = "ad_v2_stable_v1"
BACKTRACKING_PROTOCOL = "ad_v2_stable_v2_backtracking"
BACKTRACKING_FRACTIONS = tuple(2.0 ** -power for power in range(11))
V1_FRACTION_FLOOR = BACKTRACKING_FRACTIONS[4]


def attempt_counts(physical, committed):
    """Use the retained call IDs to attribute branch work and terminal stalls."""
    retained_calls = {row["physical_call"] for row in committed}
    discarded = [row for row in physical if row["physical_call"] not in retained_calls]
    discarded_probe_calls = sum("_probe_" in row["phase"] for row in discarded)
    moved = [not row["zero_parameter_update"] for row in committed]
    last_nonzero = max((i for i, changed in enumerate(moved, 1) if changed), default=0)
    return {
        "committed_effective_updates": sum(moved),
        "committed_noop_attempts": moved.count(False),
        "committed_cap_exhaustions": sum(row["parameter_noop"] for row in committed),
        "committed_tiny_steps": sum(row["accepted_below_v1_floor"] for row in committed),
        "last_nonzero_committed_step": last_nonzero,
        "trailing_noop_attempts": len(committed) - last_nonzero,
        "longest_noop_streak": max((sum(1 for _ in streak) for changed, streak in groupby(moved)
                                   if not changed), default=0),
        "physical_effective_updates": sum(not row["zero_parameter_update"] for row in physical),
        "line_search_trial_evaluations": sum(len(row["trials"]) for row in physical),
        "discarded_probe_calls": discarded_probe_calls,
        "discarded_continuation_calls": len(discarded) - discarded_probe_calls,
    }
