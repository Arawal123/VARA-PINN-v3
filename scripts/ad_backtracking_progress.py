"""Parse the pinned AD runner's progress stream without assuming tentative work is retained."""

import json

PROGRESS_PREFIX = "@@PROGRESS "


class SuiteProgress:
    def __init__(self, seeds, steps_per_arm):
        self.steps_per_arm = steps_per_arm
        self.committed = {(seed, method): 0 for seed in seeds for method in ("vanilla", "vara_v2")}
        self.completed = set()

    def parse(self, line):
        if not line.startswith(PROGRESS_PREFIX):
            return None
        event = json.loads(line[len(PROGRESS_PREFIX):])
        arm = event["seed"], event["mode"]
        step = event["committed_steps"]
        status = event["event"]
        if arm not in self.committed or arm in self.completed:
            raise ValueError(f"Unexpected AD progress arm: {arm}")
        if not self.committed[arm] <= step <= self.steps_per_arm:
            raise ValueError(f"Invalid committed progress for AD arm {arm}: {step}")
        if status in ("arm_complete", "arm_verified"):
            if step != self.steps_per_arm:
                raise ValueError(f"AD arm completed before its committed budget: {arm}")
            self.completed.add(arm)
        elif status not in ("arm_start", "arm_restart", "training"):
            raise ValueError(f"Unknown AD progress event: {status}")
        self.committed[arm] = step
        return event

    @property
    def suite_steps(self):
        return sum(self.committed.values())

    def require_complete(self):
        if self.completed != set(self.committed):
            raise RuntimeError(f"Only {len(self.completed)}/{len(self.committed)} AD arms were verified")
