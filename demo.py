"""
demo.py

Runnable demonstration: a 6-checkpoint job hits a simulated node failure
exactly mid-write on checkpoint 4 (the worst-case race: intent recorded,
commit not yet confirmed), then resumes using only the durable ledger and
timeline — proving it neither loses checkpoint 4 nor re-applies it.

Run with:  python demo.py
"""

import sys
sys.path.insert(0, "src")

from job_state import JobRecord
from ledger import IdempotencyLedger
from timeline import ExecutionTimeline
from executor import JobExecutor, RecoveryCoordinator, SimulatedNodeFailure


def make_fail_once_injector(fail_at_seq: int, fail_at_point: str):
    """
    Fails exactly once, at the given checkpoint/point, then goes quiet —
    simulating a node that's been replaced/repaired before the retry, not
    an infinitely broken one. (An injector that never resets would make
    every recovery attempt fail forever, which isn't the scenario being
    tested here — see tests/test_recovery.py for the full 9-case matrix.)
    """
    state = {"has_failed": False}

    def injector(checkpoint_seq: int, point: str) -> None:
        if not state["has_failed"] and checkpoint_seq == fail_at_seq and point == fail_at_point:
            state["has_failed"] = True
            raise SimulatedNodeFailure(point, checkpoint_seq)

    return injector


def main():
    total_checkpoints = 6
    ledger = IdempotencyLedger()
    timeline = ExecutionTimeline()
    executor = JobExecutor(ledger, timeline)
    recovery = RecoveryCoordinator(ledger, timeline)

    job = JobRecord(job_id="demo-job-001")
    injector = make_fail_once_injector(fail_at_seq=4, fail_at_point="after_intent_before_commit")

    print(f"Starting job {job.job_id} — {total_checkpoints} checkpoints, "
          f"simulated node failure mid-write on checkpoint 4\n")

    result = executor.run(job, total_checkpoints, inject_failure=injector)
    print(f"[after failure]  state={result.final_state.value}  "
          f"checkpoints_committed={result.checkpoints_committed}  "
          f"node_failures={result.node_failures_encountered}")

    resume_point = recovery.determine_resume_point(job.job_id)
    print(f"[recovery]       resuming from checkpoint {resume_point} "
          f"(the interrupted one — not skipped, not re-run from scratch)")

    final = recovery.resume(job, executor, total_checkpoints,
                             inject_failure=injector)
    print(f"[after recovery] state={final.final_state.value}  "
          f"checkpoints_committed={final.checkpoints_committed}  "
          f"completed={final.completed}\n")

    print("Full execution timeline:")
    for e in timeline.events():
        print(f"  {e.event_type:<22} {e.payload}")

    print(f"\nTimeline tamper-evidence check: verify() = {timeline.verify()}")


if __name__ == "__main__":
    main()
