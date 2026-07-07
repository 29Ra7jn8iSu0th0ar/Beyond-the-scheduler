import pytest
from timeline import ExecutionTimeline, TamperDetectedError, GENESIS_HASH


def test_first_event_chains_to_genesis():
    tl = ExecutionTimeline()
    event = tl.append("j1", "job_started", {})
    assert event.prev_hash == GENESIS_HASH


def test_events_chain_sequentially():
    tl = ExecutionTimeline()
    e1 = tl.append("j1", "job_started", {})
    e2 = tl.append("j1", "checkpoint_intent", {"checkpoint_seq": 1})
    assert e2.prev_hash == e1.hash


def test_clean_chain_verifies():
    tl = ExecutionTimeline()
    tl.append("j1", "job_started", {})
    tl.append("j1", "checkpoint_intent", {"checkpoint_seq": 1})
    tl.append("j1", "checkpoint_committed", {"checkpoint_seq": 1})
    assert tl.verify() is True


def test_tampering_with_payload_breaks_chain():
    tl = ExecutionTimeline()
    tl.append("j1", "job_started", {})
    tl.append("j1", "checkpoint_intent", {"checkpoint_seq": 1})

    # Simulate tampering: directly mutate a stored event's payload.
    # TimelineEvent is frozen, so we reach into the internal list to
    # replace it with a modified copy — exactly the kind of "quiet edit"
    # this design is meant to catch.
    tampered = tl._events[1]
    object.__setattr__(tampered, "payload", {"checkpoint_seq": 999})

    with pytest.raises(TamperDetectedError):
        tl.verify()


def test_reordering_events_breaks_chain():
    tl = ExecutionTimeline()
    tl.append("j1", "job_started", {})
    tl.append("j1", "checkpoint_intent", {"checkpoint_seq": 1})
    tl.append("j1", "checkpoint_committed", {"checkpoint_seq": 1})

    tl._events[1], tl._events[2] = tl._events[2], tl._events[1]

    with pytest.raises(TamperDetectedError):
        tl.verify()


def test_events_are_queryable():
    tl = ExecutionTimeline()
    tl.append("j1", "job_started", {})
    tl.append("j1", "node_failed", {"at_point": "after_commit"})
    types = [e.event_type for e in tl.events()]
    assert types == ["job_started", "node_failed"]
