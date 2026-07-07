"""
executor.py

Ties together job_state.py, ledger.py, and timeline.py into a single
runtime loop that executes a job's checkpoints one at a time, and a
RecoveryCoordinator that can resume a job after a simulated node failure
using *only* the durable ledger + timeline — never the in-memory JobRecord
that was lost when the "node" died.

This separation is the whole point of the design: after a real crash there
is no in-memory state left. The only question that matters is "what does
the durable record say actually happened?" — so recovery here deliberately
never touches the pre-crash JobRecord object, to prove the logic doesn't
secretly depend on it.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional

from job_state import JobRecord, JobState, IllegalTransitionError
from ledger import IdempotencyLedger, ReceiptStatus, DuplicateCommitError
from timeline import ExecutionTimeline


class SimulatedNodeFailure(Exception):
    """Raised by a FailureInjector to simulate a node dying mid-execution."""
    def __init__(self, at_point: str, checkpoint_seq: int):
        self.at_point = at_point
        self.checkpoint_seq = checkpoint_seq
        super().__init__(f"Simulated node failure at {at_point} (checkpoint {checkpoint_seq})")


# A FailureInjector is any callable(checkpoint_seq: int, point: str) -> None
# that may raise SimulatedNodeFailure. `point` is one of:
#   "before_intent", "after_intent_before_commit", "after_commit"
FailureInjector = Callable[[int, str], None]


def no_failures(checkpoint_seq: int, point: str) -> None:
    """Default injector: never fails."""
    return None


@dataclass
class RunResult:
    completed: bool
    final_state: JobState
    checkpoints_committed: int
    node_failures_encountered: int


class JobExecutor:
    """
    Runs a job forward through `total_checkpoints` checkpoints. On a
    SimulatedNodeFailure, transitions to NODE_FAILED and stops — the caller
    is expected to invoke RecoveryCoordinator.resume() to continue, exactly
    as a real system would restart the process and re-attach to durable
    state.
    """

    def __init__(self, ledger: IdempotencyLedger, timeline: ExecutionTimeline):
        self.ledger = ledger
        self.timeline = timeline

    def run(self, job: JobRecord, total_checkpoints: int,
            inject_failure: FailureInjector = no_failures,
            start_from_seq: int = 1) -> RunResult:
        if job.state == JobState.QUEUED:
            job.transition(JobState.RUNNING)
            self.timeline.append(job.job_id, "job_started", {"total_checkpoints": total_checkpoints})
        # Note: transitioning out of NODE_FAILED/RESUMING into RUNNING is
        # RecoveryCoordinator.resume()'s responsibility, not this method's —
        # run() always expects to be called with a job already in RUNNING
        # (or QUEUED, handled above).

        failures_seen = 0

        for seq in range(start_from_seq, total_checkpoints + 1):
            try:
                inject_failure(seq, "before_intent")

                self.ledger.record_intent(job.job_id, seq)
                self.timeline.append(job.job_id, "checkpoint_intent", {"checkpoint_seq": seq})

                inject_failure(seq, "after_intent_before_commit")

                self.ledger.record_commit(job.job_id, seq)
                job.last_checkpoint_seq = seq
                job.transition(JobState.CHECKPOINTED)
                self.timeline.append(job.job_id, "checkpoint_committed", {"checkpoint_seq": seq})

                inject_failure(seq, "after_commit")

                if seq < total_checkpoints:
                    job.transition(JobState.RUNNING)

            except SimulatedNodeFailure as fail:
                failures_seen += 1
                # A node failure can occur even before RUNNING->CHECKPOINTED
                # completed, so we may be transitioning from RUNNING or from
                # CHECKPOINTED depending on when it hit. Both are legal
                # sources for NODE_FAILED per job_state.py's transition table
                # only from RUNNING though, so normalize first if needed.
                if job.state == JobState.CHECKPOINTED:
                    job.transition(JobState.RUNNING)
                job.transition(JobState.NODE_FAILED)
                self.timeline.append(job.job_id, "node_failed", {
                    "at_point": fail.at_point,
                    "attempted_checkpoint_seq": fail.checkpoint_seq,
                })
                return RunResult(
                    completed=False,
                    final_state=job.state,
                    checkpoints_committed=self.ledger.last_committed_seq(job.job_id),
                    node_failures_encountered=failures_seen,
                )

        job.transition(JobState.COMPLETED)
        self.timeline.append(job.job_id, "job_completed", {})
        return RunResult(
            completed=True,
            final_state=job.state,
            checkpoints_committed=self.ledger.last_committed_seq(job.job_id),
            node_failures_encountered=failures_seen,
        )


class RecoveryCoordinator:
    """
    Determines the correct resume point for a job after a node failure,
    using only the durable ledger — not the in-memory JobRecord that
    existed before the failure. This mirrors a real restart: a fresh
    process reattaching to a job only has the durable log to consult.
    """

    def __init__(self, ledger: IdempotencyLedger, timeline: ExecutionTimeline):
        self.ledger = ledger
        self.timeline = timeline

    def determine_resume_point(self, job_id: str) -> int:
        """
        Returns the checkpoint_seq that execution should resume FROM
        (i.e. the next checkpoint to attempt).

        Logic:
        - If there's a dangling INTENDED record with no matching COMMITTED
          record, that checkpoint was interrupted mid-write. We must retry
          that exact checkpoint (not skip it, not assume it landed).
        - Otherwise, resume from the checkpoint after the last COMMITTED one.
        """
        dangling = self.ledger.has_uncommitted_intent(job_id)
        if dangling is not None:
            return dangling
        return self.ledger.last_committed_seq(job_id) + 1

    def resume(self, job: JobRecord, executor: JobExecutor, total_checkpoints: int,
               inject_failure: FailureInjector = no_failures) -> RunResult:
        resume_seq = self.determine_resume_point(job.job_id)
        job.transition(JobState.RESUMING)
        self.timeline.append(job.job_id, "recovery_started", {"resume_from_seq": resume_seq})
        job.transition(JobState.RUNNING)
        return executor.run(job, total_checkpoints, inject_failure, start_from_seq=resume_seq)
