"""Unattended batch render queue (Phase 6).

:class:`JobStore` persists :class:`~core.schema.EditJob` records to
``data/jobs.json``; :class:`JobProcessor` drains the queue sequentially through
an injectable pipeline (analyze → plan → render) so tests can substitute a fake.
A daemon worker thread enables fully unattended batch processing, while
``process_one()`` runs a single job synchronously for tests and manual stepping.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

from core.schema import EditJob, ExecutionMode, JobStatus

DEFAULT_JOBS_PATH = Path("data/jobs.json")

# Statuses that mean "work still to do" for queue-draining purposes.
_ACTIVE_STATUSES = ("pending", "analyzing", "rendering", "review_ready")


class JobStore:
    """CRUD over the ``jobs.json`` queue file (invalid file → empty queue)."""

    def __init__(self, path: Path | str | None = None) -> None:
        # Resolve at call time (not as a bound default) so tests can monkeypatch
        # DEFAULT_JOBS_PATH to isolate file writes.
        self.path = Path(path) if path is not None else DEFAULT_JOBS_PATH
        self.jobs: list[EditJob] = []
        self.load()

    # -- persistence --------------------------------------------------------

    def load(self) -> None:
        if not self.path.exists():
            self.jobs = []
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.jobs = [EditJob(**job) for job in data]
        except (json.JSONDecodeError, ValueError, OSError):
            self.jobs = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [job.model_dump(mode="json") for job in self.jobs]
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # -- mutations ----------------------------------------------------------

    def add(self, video_path: str, profile: str = "cinematic", execution_mode: ExecutionMode = "manual_approval") -> EditJob:
        """Enqueue a new job and persist the queue."""
        job = EditJob(
            job_id=uuid.uuid4().hex[:12],
            video_path=video_path,
            profile=profile,
            execution_mode=execution_mode,
        )
        self.jobs.append(job)
        self.save()
        return job

    def get(self, job_id: str) -> EditJob | None:
        return next((job for job in self.jobs if job.job_id == job_id), None)

    def list(self) -> list[EditJob]:
        return sorted(self.jobs, key=lambda job: job.created_at)

    def pending(self) -> list[EditJob]:
        return [job for job in self.list() if job.status in _ACTIVE_STATUSES]

    def update(self, job_id: str, **fields) -> EditJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        updated = job.model_copy(update=fields)
        self.jobs = [updated if existing.job_id == job_id else existing for existing in self.jobs]
        self.save()
        return updated

    def set_status(self, job_id: str, status: JobStatus, **extra) -> EditJob | None:
        fields: dict = {"status": status, **extra}
        if status in ("completed", "failed"):
            # Naive local time matches EditJob.created_at (also naive).
            fields["finished_at"] = datetime.now()  # noqa: DTZ005
        return self.update(job_id, **fields)

    def remove(self, job_id: str) -> bool:
        before = len(self.jobs)
        self.jobs = [job for job in self.jobs if job.job_id != job_id]
        if len(self.jobs) != before:
            self.save()
            return True
        return False


class JobProcessor:
    """Drains pending jobs sequentially through an injectable pipeline.

    ``pipeline(video_path, profile, execution_mode)`` returns a report dict and
    is called once per job; any exception marks the job ``failed``.
    """

    def __init__(self, store: JobStore | None = None, pipeline=None) -> None:
        self.store = store or JobStore()
        self.pipeline = pipeline or self._default_pipeline
        self._lock = threading.Lock()
        self.last_error: str | None = None

    # -- execution ----------------------------------------------------------

    def process_one(self) -> dict | None:
        """Run the next pending job to completion; ``None`` when idle."""
        with self._lock:
            job = self._next_pending()
            if job is None:
                return None
            self.store.set_status(job.job_id, "analyzing")
            try:
                report = self.pipeline(job.video_path, job.profile, job.execution_mode)
            except Exception as exc:  # noqa: BLE001 — a failed job must not kill the worker
                self.last_error = str(exc)
                self.store.set_status(job.job_id, "failed", error=str(exc))
                return {"job_id": job.job_id, "status": "failed", "error": str(exc)}
            self.store.set_status(job.job_id, "completed", output_path=report.get("output_path"))
            return {"job_id": job.job_id, "status": "completed", **report}

    def process_all(self) -> list[dict]:
        """Drain the queue until empty; returns one result dict per job."""
        results: list[dict] = []
        while True:
            result = self.process_one()
            if result is None:
                return results
            results.append(result)

    def _next_pending(self) -> EditJob | None:
        return next((job for job in self.store.list() if job.status == "pending"), None)

    # -- background worker ----------------------------------------------------

    @property
    def worker_running(self) -> bool:
        """True while the daemon worker thread is alive."""
        thread = getattr(self, "_thread", None)
        return thread is not None and thread.is_alive()

    def start_worker(self, interval: float = 2.0) -> threading.Thread:
        """Start a daemon thread that drains the queue until ``stop_worker``."""
        if self.worker_running:
            return self._thread
        self._stop = threading.Event()
        thread = threading.Thread(target=self._worker_loop, args=(interval,), name="batch-worker", daemon=True)
        self._thread = thread
        thread.start()
        return thread

    def _worker_loop(self, interval: float) -> None:
        while not self._stop.is_set():
            try:
                self.process_one()
            except Exception as exc:  # noqa: BLE001 — keep the worker alive
                self.last_error = str(exc)
            self._stop.wait(interval)

    def stop_worker(self) -> None:
        if hasattr(self, "_stop"):
            self._stop.set()

    # -- default pipeline ----------------------------------------------------

    def _default_pipeline(self, video_path: str, profile: str, execution_mode: ExecutionMode) -> dict:
        """Real batch job: audio analysis → edit plan → FFmpeg render.

        Analysis and plan degrade gracefully (mock analysis / rule-based plan)
        so unattended jobs complete even when models or Ollama are offline.
        """
        from core.audio_analyzer import (
            AudioAnalyzer,
            generate_mock_audio_analysis,
            is_librosa_available,
            is_whisper_available,
        )
        from core.editing_engine import EditingEngine
        from core.executor import RenderExecutor

        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"source not found: {video_path}")
        if is_whisper_available() and is_librosa_available():
            analysis = AudioAnalyzer().analyze(path)
        else:
            analysis = generate_mock_audio_analysis(path.name)
        plan = EditingEngine().build_edit_plan(
            analysis,
            video_title=path.name,
            profile_key=profile,
            execution_mode=execution_mode,
        )
        output = Path("outputs") / f"{path.stem}_batch.mp4"
        report = RenderExecutor().render(plan, path, output_path=output)
        return {
            "output_path": str(output),
            "output_duration_sec": report.get("output_duration_sec"),
            "segments_rendered": report.get("segments_rendered"),
        }
