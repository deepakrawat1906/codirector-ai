"""Unit tests for the Phase 6 batch job queue.

Covers JobStore CRUD/persistence and JobProcessor execution through an
injectable fake pipeline — no FFmpeg, models, or real video files required.
"""

from __future__ import annotations

import time
from pathlib import Path

from core.job_queue import JobProcessor, JobStore


def _store_with_jobs(tmp_path, n: int = 3) -> JobStore:
    store = JobStore(tmp_path / "jobs.json")
    for i in range(n):
        store.add(f"/tmp/clip{i}.mp4", profile="cinematic", execution_mode="fully_automated")
    return store


def _fake_pipeline(processed: list | None = None):
    """Returns a pipeline stub that records calls and reports an output path."""
    processed = [] if processed is None else processed

    def pipeline(video_path: str, profile: str, execution_mode: str) -> dict:
        processed.append((video_path, profile, execution_mode))
        return {"output_path": f"outputs/{Path(video_path).stem}_batch.mp4", "output_duration_sec": 10.0, "segments_rendered": 3}

    return pipeline


# ---------------------------------------------------------------------------
# JobStore
# ---------------------------------------------------------------------------


def test_add_assigns_unique_ids_and_defaults(tmp_path):
    store = _store_with_jobs(tmp_path)
    assert len(store.list()) == 3
    assert len({job.job_id for job in store.list()}) == 3
    assert all(job.status == "pending" for job in store.list())
    assert all(job.execution_mode == "fully_automated" for job in store.list())
    assert store.list()[0].output_path is None


def test_persistence_round_trip(tmp_path):
    store = _store_with_jobs(tmp_path)
    store.set_status(store.list()[0].job_id, "completed", output_path="outputs/clip0_batch.mp4")
    reloaded = JobStore(tmp_path / "jobs.json")
    assert len(reloaded.list()) == 3
    completed = [j for j in reloaded.list() if j.status == "completed"]
    assert len(completed) == 1
    assert completed[0].output_path == "outputs/clip0_batch.mp4"
    assert completed[0].finished_at is not None


def test_get_and_remove(tmp_path):
    store = _store_with_jobs(tmp_path, n=2)
    job = store.list()[0]
    assert store.get(job.job_id) is job
    assert store.get("nope") is None
    assert store.remove(job.job_id) is True
    assert store.get(job.job_id) is None
    assert store.remove(job.job_id) is False


def test_set_status_failed_sets_error(tmp_path):
    store = _store_with_jobs(tmp_path, n=1)
    job = store.list()[0]
    store.set_status(job.job_id, "failed", error="boom")
    updated = store.get(job.job_id)
    assert updated.status == "failed"
    assert updated.error == "boom"
    assert updated.finished_at is not None


def test_pending_filters_to_active_statuses(tmp_path):
    store = _store_with_jobs(tmp_path, n=2)
    store.set_status(store.list()[0].job_id, "completed")
    assert len(store.pending()) == 1


def test_load_corrupt_file_degrades_to_empty(tmp_path):
    path = tmp_path / "jobs.json"
    path.write_text("[not json", encoding="utf-8")
    assert JobStore(path).list() == []


# ---------------------------------------------------------------------------
# JobProcessor
# ---------------------------------------------------------------------------


def test_process_one_runs_pipeline_and_marks_completed(tmp_path):
    processed: list = []
    store = _store_with_jobs(tmp_path, n=1)
    processor = JobProcessor(store=store, pipeline=_fake_pipeline(processed))
    result = processor.process_one()
    assert result["status"] == "completed"
    assert result["output_path"].endswith("_batch.mp4")
    assert processed == [("/tmp/clip0.mp4", "cinematic", "fully_automated")]
    job = store.list()[0]
    assert job.status == "completed"
    assert job.output_path.endswith("_batch.mp4")


def test_process_one_returns_none_when_idle(tmp_path):
    store = JobStore(tmp_path / "jobs.json")
    processor = JobProcessor(store=store, pipeline=_fake_pipeline())
    assert processor.process_one() is None


def test_process_one_marks_failed_on_pipeline_error(tmp_path):
    def bad_pipeline(video_path: str, profile: str, execution_mode: str) -> dict:
        raise RuntimeError("render exploded")

    store = _store_with_jobs(tmp_path, n=1)
    processor = JobProcessor(store=store, pipeline=bad_pipeline)
    result = processor.process_one()
    assert result["status"] == "failed"
    assert "render exploded" in result["error"]
    assert processor.last_error == "render exploded"
    job = store.list()[0]
    assert job.status == "failed"
    assert job.error == "render exploded"


def test_process_all_drains_queue_in_order(tmp_path):
    processed: list = []
    store = _store_with_jobs(tmp_path, n=3)
    processor = JobProcessor(store=store, pipeline=_fake_pipeline(processed))
    results = processor.process_all()
    assert len(results) == 3
    assert all(r["status"] == "completed" for r in results)
    assert [v for v, _, _ in processed] == [f"/tmp/clip{i}.mp4" for i in range(3)]
    assert all(job.status == "completed" for job in store.list())
    assert processor.process_one() is None


def test_worker_drains_queue_in_background(tmp_path):
    processed: list = []
    store = _store_with_jobs(tmp_path, n=3)
    processor = JobProcessor(store=store, pipeline=_fake_pipeline(processed))
    thread = processor.start_worker(interval=0.05)
    deadline = time.time() + 3.0
    while time.time() < deadline and len(processed) < 3:
        time.sleep(0.05)
    processor.stop_worker()
    thread.join(timeout=1.0)
    assert len(processed) == 3
    assert all(job.status == "completed" for job in store.list())
    assert processor.worker_running is False
