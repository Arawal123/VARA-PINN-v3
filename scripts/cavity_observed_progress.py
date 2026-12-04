"""State reducer for the Colab progress display. Events come from the runner."""
from __future__ import annotations

from dataclasses import dataclass
import time


@dataclass
class SweepProgress:
    arm_steps: int = 4000
    total_arms: int = 15
    completed: int = 0
    committed: int = 0
    physical: int = 0
    arm_physical: int = 0
    accepted: int = 0
    rejected: int = 0
    discarded: int = 0
    prefiltered: int = 0
    seed: int | None = None
    method: str | None = None
    block: int | None = None
    phase: str = "waiting for verified inventory"
    elapsed: float = 0.0
    arm_verified: bool = False
    suite_verified: bool = False
    error: str = ""
    inventory_committed: int = 0
    clock_start: float | None = None

    def consume(self, event):
        kind = event["kind"]
        if kind == "inventory":
            self.completed = event["completed_arms"]
            self.inventory_committed = event["committed"]
            self.physical = event["physical"]
            self.clock_start = time.monotonic()
            self.phase = "restored verified inventory"
        elif kind == "arm_started":
            self.seed, self.method = event["seed"], event["method"]
            self.committed = self.arm_physical = self.accepted = self.rejected = self.discarded = self.prefiltered = 0
            self.elapsed = 0.0
            self.block = None
            self.arm_verified = False
            self.phase = "initializing"
        elif kind in ("progress", "arm_finished_pending_verification", "arm_verified", "arm_failed"):
            committed = event.get("committed", self.committed)
            if not self.committed <= committed <= self.arm_steps:
                raise ValueError("Nonmonotonic or excessive committed progress")
            self.committed = committed
            self.elapsed = event.get("elapsed", self.elapsed)
            self.block = event.get("block", self.block)
            self.phase = event.get("phase", kind)
            self.physical = event.get("suite_physical", self.physical)
            self.arm_physical = event.get("physical", self.arm_physical)
            self.accepted = event.get("accepted", self.accepted)
            self.rejected = event.get("rejected", self.rejected)
            self.discarded = event.get("discarded_steps", self.discarded)
            self.prefiltered = event.get("prefiltered", self.prefiltered)
            if kind == "arm_verified":
                self.completed = event["completed_arms"]
                self.arm_verified = True
                self.phase = "arm verified"
            elif kind == "arm_failed":
                self.error = event["error"]
        elif kind == "suite_verified":
            self.completed = event["completed_arms"]
            self.physical = event["physical"]
            self.suite_verified = True
            self.phase = "suite verified"
        elif kind == "suite_failed":
            self.error = event["error"]
            self.phase = "failed"

    @property
    def overall_committed(self):
        return self.completed * self.arm_steps + (0 if self.arm_verified else self.committed)

    @property
    def bars(self):
        # Hold the last unit until the matching verification boundary has passed.
        return (
            min(self.overall_committed, self.total_arms * self.arm_steps - int(not self.suite_verified)),
            min(self.completed, self.total_arms - int(not self.suite_verified)),
            min(self.committed, self.arm_steps - int(not self.arm_verified)),
        )

    def arm_eta(self):
        return (self.arm_steps - self.committed) * self.elapsed / self.committed if self.committed else None

    def overall_eta(self):
        progress = self.overall_committed - self.inventory_committed
        if progress <= 0 or self.clock_start is None:
            return None
        return max(0, self.total_arms * self.arm_steps - self.overall_committed) * (
            time.monotonic() - self.clock_start
        ) / progress
