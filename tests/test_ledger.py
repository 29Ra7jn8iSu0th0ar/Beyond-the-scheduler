import pytest
from ledger import IdempotencyLedger, ReceiptStatus, DuplicateCommitError


def test_record_intent_then_commit():
    ledger = IdempotencyLedger()
    ledger.record_intent("j1", 1)
    assert ledger.status_of("j1", 1) == ReceiptStatus.INTENDED
    ledger.record_commit("j1", 1)
    assert ledger.status_of("j1", 1) == ReceiptStatus.COMMITTED


def test_double_commit_raises():
    ledger = IdempotencyLedger()
    ledger.record_intent("j1", 1)
    ledger.record_commit("j1", 1)
    with pytest.raises(DuplicateCommitError):
        ledger.record_commit("j1", 1)


def test_last_committed_seq_tracks_highest():
    ledger = IdempotencyLedger()
    for seq in (1, 2, 3):
        ledger.record_intent("j1", seq)
        ledger.record_commit("j1", seq)
    assert ledger.last_committed_seq("j1") == 3


def test_last_committed_seq_zero_when_none():
    ledger = IdempotencyLedger()
    assert ledger.last_committed_seq("nonexistent-job") == 0


def test_dangling_intent_detected():
    ledger = IdempotencyLedger()
    ledger.record_intent("j1", 1)
    ledger.record_commit("j1", 1)
    ledger.record_intent("j1", 2)  # crash happens here, before commit
    assert ledger.has_uncommitted_intent("j1") == 2


def test_no_dangling_intent_when_clean():
    ledger = IdempotencyLedger()
    ledger.record_intent("j1", 1)
    ledger.record_commit("j1", 1)
    assert ledger.has_uncommitted_intent("j1") is None


def test_ledgers_are_isolated_per_job():
    ledger = IdempotencyLedger()
    ledger.record_intent("job-a", 1)
    ledger.record_commit("job-a", 1)
    assert ledger.last_committed_seq("job-b") == 0
