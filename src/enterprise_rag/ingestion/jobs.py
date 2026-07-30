from __future__ import annotations

import asyncio
from contextlib import suppress

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from enterprise_rag.db.models import IngestionJob
from enterprise_rag.ingestion.service import IngestionService
from enterprise_rag.runtime.snapshot import SnapshotManager


class IngestionWorker:
    def __init__(
        self,
        *,
        service: IngestionService,
        snapshot_manager: SnapshotManager,
        session_factory: sessionmaker[Session],
        queue_size: int,
    ) -> None:
        self.service = service
        self.snapshot_manager = snapshot_manager
        self.session_factory = session_factory
        self.queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=queue_size)
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._task is not None:
            return
        self.snapshot_manager.recover_interrupted_builds()
        with self.session_factory.begin() as session:
            running = session.scalars(
                select(IngestionJob).where(IngestionJob.status == "running")
            ).all()
            for job in running:
                job.status = "queued"
                job.error_message = "recovered after interrupted worker"
            session.flush()
            pending = list(
                session.scalars(
                    select(IngestionJob)
                    .where(IngestionJob.status == "queued")
                    .order_by(IngestionJob.created_at, IngestionJob.id)
                )
            )
            pending_ids = [job.id for job in pending]
        self._task = asyncio.create_task(self._run())
        for job_id in pending_ids:
            await self.enqueue(job_id)

    async def stop(self) -> None:
        if self._task is None:
            return
        await self.queue.put(None)
        await self._task
        self._task = None

    async def enqueue(self, job_id: str) -> None:
        await self.queue.put(job_id)

    async def _run(self) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                if job_id is None:
                    return
                with suppress(Exception):
                    await asyncio.to_thread(self.service.process_job, job_id)
            finally:
                self.queue.task_done()
