"""
job_state.py

Deterministic finite-state machine for a long-running AI workload (training
or inference job) running on a GPU cluster.

Design principle: a job's state must always be one of a small, closed set
of named states. There is no "unknown" or implicit state — if the system
crashes, the job is always resumable from whichever named state it last
durably recorded (see ledger.py for how that durability is enforced).

States:
    QUEUED       -> job accepted, not yet running
    RUNNING      -> actively executing on allocated GPU(s)
    CHECKPOINTED -> a checkpoint has been durably written; safe resume point
    NODE_FAILED  -> the underlying node/hardware was detected as unhealthy
    RESUMING     -> recovery in progress: reallocating + restoring from
                    last checkpoint
    COMPLETED    -> job finished successfully
    FAILED       -> job failed permanently (retries exhausted)
"""

from __future__ import annotations
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


class JobState(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CHECKPOINTED = "CHECKPOINTED"
    NODE_FAILED = "NODE_FAILED"
    RESUMING = "RESUMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# Explicit legal-transition table. Any transition not listed here is a bug,
# not a possibility — this is what makes the machine deterministic.
LEGAL_TRANSITIONS: dict[JobState, set[JobState]] = {
    JobState.QUEUED: {JobState.RUNNING},
    JobState.RUNNING: {JobState.CHECKPOINTED, JobState.NODE_FAILED, JobState.COMPLETED},
    JobState.CHECKPOINTED: {JobState.RUNNING, JobState.NODE_FAILED, JobState.COMPLETED},
    JobState.NODE_FAILED: {JobState.RESUMING, JobState.FAILED},
    JobState.RESUMING: {JobState.RUNNING, JobState.NODE_FAILED, JobState.FAILED},
    JobState.COMPLETED: set(),   # terminal
    JobState.FAILED: set(),      # terminal
}


class IllegalTransitionError(Exception):
    """Raised when code attempts a transition not present in LEGAL_TRANSITIONS."""


@dataclass
class JobRecord:
    job_id: str
    state: JobState = JobState.QUEUED
    last_checkpoint_seq: int = 0          # monotonically increasing checkpoint counter
    retry_count: int = 0
    max_retries: int = 3
    metadata: dict = field(default_factory=dict)

    def can_transition_to(self, new_state: JobState) -> bool:
        return new_state in LEGAL_TRANSITIONS[self.state]

    def transition(self, new_state: JobState) -> None:
        if not self.can_transition_to(new_state):
            raise IllegalTransitionError(
                f"Job {self.job_id}: illegal transition {self.state} -> {new_state}. "
                f"Legal targets from {self.state}: {LEGAL_TRANSITIONS[self.state]}"
            )
        self.state = new_state
