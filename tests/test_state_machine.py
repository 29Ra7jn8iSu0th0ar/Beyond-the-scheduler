import pytest
from job_state import JobRecord, JobState, IllegalTransitionError


def test_initial_state_is_queued():
    job = JobRecord(job_id="j1")
    assert job.state == JobState.QUEUED


def test_legal_transition_succeeds():
    job = JobRecord(job_id="j1")
    job.transition(JobState.RUNNING)
    assert job.state == JobState.RUNNING


def test_illegal_transition_raises():
    job = JobRecord(job_id="j1")  # starts QUEUED
    with pytest.raises(IllegalTransitionError):
        job.transition(JobState.COMPLETED)  # can't skip straight to COMPLETED


def test_completed_is_terminal():
    job = JobRecord(job_id="j1", state=JobState.COMPLETED)
    with pytest.raises(IllegalTransitionError):
        job.transition(JobState.RUNNING)


def test_failed_is_terminal():
    job = JobRecord(job_id="j1", state=JobState.FAILED)
    with pytest.raises(IllegalTransitionError):
        job.transition(JobState.RESUMING)


def test_full_happy_path_sequence():
    job = JobRecord(job_id="j1")
    job.transition(JobState.RUNNING)
    job.transition(JobState.CHECKPOINTED)
    job.transition(JobState.RUNNING)
    job.transition(JobState.COMPLETED)
    assert job.state == JobState.COMPLETED


def test_failure_and_recovery_sequence():
    job = JobRecord(job_id="j1")
    job.transition(JobState.RUNNING)
    job.transition(JobState.NODE_FAILED)
    job.transition(JobState.RESUMING)
    job.transition(JobState.RUNNING)
    job.transition(JobState.COMPLETED)
    assert job.state == JobState.COMPLETED


def test_retries_exhausted_leads_to_failed():
    job = JobRecord(job_id="j1")
    job.transition(JobState.RUNNING)
    job.transition(JobState.NODE_FAILED)
    job.transition(JobState.FAILED)
    assert job.state == JobState.FAILED
