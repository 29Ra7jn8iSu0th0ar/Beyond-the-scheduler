"""
timeline.py

Immutable, hash-chained execution timeline.

Every state transition a job goes through is appended as an event. Each
event's hash includes the previous event's hash, so the sequence cannot be
silently reordered, edited, or have events removed without breaking the
chain — the same tamper-evidence pattern used for audit trails in
regulated/enterprise contexts (e.g. proving to a customer exactly what
happened to their job and when, which matters for SOC2/HIPAA-style
compliance obligations).

This is deliberately storage-agnostic: in a real system this would be
backed by a durable append-only store (e.g. a WAL or object store), not an
in-memory list. The in-memory version here exists to make the tamper-
evidence property easy to test.
"""

from __future__ import annotations
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional


GENESIS_HASH = "0" * 64


def _hash_event(prev_hash: str, job_id: str, event_type: str,
                payload: dict, timestamp: float) -> str:
    canonical = json.dumps(
        {
            "prev_hash": prev_hash,
            "job_id": job_id,
            "event_type": event_type,
            "payload": payload,
            "timestamp": timestamp,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class TimelineEvent:
    job_id: str
    event_type: str
    payload: dict
    timestamp: float
    prev_hash: str
    hash: str


class TamperDetectedError(Exception):
    """Raised when verify() finds a broken hash chain."""


class ExecutionTimeline:
    """Append-only, hash-chained event log for a single job's lifecycle."""

    def __init__(self) -> None:
        self._events: list[TimelineEvent] = []

    def append(self, job_id: str, event_type: str, payload: Optional[dict] = None,
               timestamp: Optional[float] = None) -> TimelineEvent:
        payload = payload or {}
        ts = timestamp if timestamp is not None else time.time()
        prev_hash = self._events[-1].hash if self._events else GENESIS_HASH
        event_hash = _hash_event(prev_hash, job_id, event_type, payload, ts)
        event = TimelineEvent(
            job_id=job_id,
            event_type=event_type,
            payload=payload,
            timestamp=ts,
            prev_hash=prev_hash,
            hash=event_hash,
        )
        self._events.append(event)
        return event

    def events(self) -> list[TimelineEvent]:
        return list(self._events)

    def verify(self) -> bool:
        """
        Recompute every hash in the chain and confirm it matches what's
        stored, and that each event's prev_hash matches the actual previous
        event's hash. Returns True if the chain is intact.

        Raises TamperDetectedError with details if any link is broken.
        """
        prev_hash = GENESIS_HASH
        for i, event in enumerate(self._events):
            if event.prev_hash != prev_hash:
                raise TamperDetectedError(
                    f"Event {i} ({event.event_type}) has prev_hash={event.prev_hash} "
                    f"but the actual previous event's hash was {prev_hash}"
                )
            recomputed = _hash_event(
                event.prev_hash, event.job_id, event.event_type,
                event.payload, event.timestamp,
            )
            if recomputed != event.hash:
                raise TamperDetectedError(
                    f"Event {i} ({event.event_type}) hash does not match its own "
                    f"content — recomputed={recomputed}, stored={event.hash}"
                )
            prev_hash = event.hash
        return True
