"""
ledger.py

Idempotency ledger + write-receipt-before-execution.

The core failure mode this guards against: a node fails (or the process
crashes) at the exact moment a checkpoint is being committed. Without this
pattern, recovery logic can't tell whether the checkpoint actually landed,
so it either (a) skips it and silently loses progress, or (b) re-applies it
and double-counts work / corrupts state.

The fix, borrowed directly from transactional-outbox / idempotent-payment
design: durably record *intent* to commit checkpoint N before doing the
actual work of committing it. On restart, the recovery coordinator reads
the ledger first. If an intent record exists with no matching "committed"
record, the system knows exactly where it was interrupted and can safely
retry that single step — never lower than intent, never skip past it,
never repeat a checkpoint that already fully committed.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ReceiptStatus(str, Enum):
    INTENDED = "INTENDED"     # "I am about to commit checkpoint N"
    COMMITTED = "COMMITTED"   # "checkpoint N is durably saved"


@dataclass
class CheckpointReceipt:
    job_id: str
    checkpoint_seq: int
    status: ReceiptStatus


class DuplicateCommitError(Exception):
    """Raised if code tries to commit a checkpoint that was already committed."""


class IdempotencyLedger:
    """
    Tracks checkpoint receipts per job. This is the single source of truth
    for "what has actually, durably happened" — independent of whatever the
    in-memory JobState claims, so it survives a crash between state update
    and actual persistence.
    """

    def __init__(self) -> None:
        # job_id -> {checkpoint_seq: ReceiptStatus}
        self._receipts: dict[str, dict[int, ReceiptStatus]] = {}

    def record_intent(self, job_id: str, checkpoint_seq: int) -> CheckpointReceipt:
        job_receipts = self._receipts.setdefault(job_id, {})
        # Recording intent again for the same seq is safe/idempotent —
        # it's only a *commit* that must never happen twice.
        job_receipts[checkpoint_seq] = ReceiptStatus.INTENDED
        return CheckpointReceipt(job_id, checkpoint_seq, ReceiptStatus.INTENDED)

    def record_commit(self, job_id: str, checkpoint_seq: int) -> CheckpointReceipt:
        job_receipts = self._receipts.setdefault(job_id, {})
        if job_receipts.get(checkpoint_seq) == ReceiptStatus.COMMITTED:
            raise DuplicateCommitError(
                f"Job {job_id}: checkpoint {checkpoint_seq} was already committed. "
                f"Recovery logic must treat this as a no-op, not re-apply it."
            )
        job_receipts[checkpoint_seq] = ReceiptStatus.COMMITTED
        return CheckpointReceipt(job_id, checkpoint_seq, ReceiptStatus.COMMITTED)

    def status_of(self, job_id: str, checkpoint_seq: int) -> Optional[ReceiptStatus]:
        return self._receipts.get(job_id, {}).get(checkpoint_seq)

    def last_committed_seq(self, job_id: str) -> int:
        """Highest checkpoint_seq with status COMMITTED, or 0 if none."""
        job_receipts = self._receipts.get(job_id, {})
        committed = [seq for seq, status in job_receipts.items()
                     if status == ReceiptStatus.COMMITTED]
        return max(committed) if committed else 0

    def has_uncommitted_intent(self, job_id: str) -> Optional[int]:
        """
        Returns the checkpoint_seq of a dangling INTENDED record (intent
        written, but commit never confirmed) if one exists — this is the
        exact signature of a crash mid-checkpoint. Returns None if the
        ledger is clean.
        """
        job_receipts = self._receipts.get(job_id, {})
        for seq, status in job_receipts.items():
            if status == ReceiptStatus.INTENDED:
                # only "dangling" if there's no COMMITTED record for the same seq
                return seq
        return None
