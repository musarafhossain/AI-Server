import asyncio
import logging
import shutil
import time

from .store import JobStore

log = logging.getLogger(__name__)


class InferenceService:
    def __init__(self, settings, engine, llm):
        self.settings = settings
        self.engine = engine
        self.llm = llm
        self.store = JobStore(settings.data_dir / 'jobs.sqlite3', settings.queue_limit, settings.per_user_limit)
        self.sessions = {}
        self.tasks = []
        self.subscribers = {}
        self.progress = {}

    def publish(self, job_id, event):
        for queue in self.subscribers.get(job_id, ()):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    def snapshot(self, job_id, owner):
        job = self.store.get(job_id, owner)
        if job is None:
            return None
        terminal = job['status'] in ('completed', 'failed', 'cancelled')
        progress = {'stage': 'complete', 'value': 100} if job['status'] == 'completed' else self.progress.get(job_id)
        return {'type': 'done' if job['status'] == 'completed' else 'error' if terminal else 'status',
                'job_id': job_id, **{k: job[k] for k in ('status', 'queue_position', 'result', 'error')},
                'progress': progress}

    def report_progress(self, job_id, event):
        value = max(0, min(99, int(event['value'])))
        previous = self.progress.get(job_id)
        if previous:
            value = max(value, previous['value'])
        self.progress[job_id] = {'stage': event.get('stage', 'processing'), 'value': value}
        self.publish(job_id, {'type': 'progress', 'job_id': job_id, 'status': 'running',
                              **self.progress[job_id]})

    def folder(self, job_id):
        return self.settings.data_dir / 'jobs' / job_id

    async def start(self):
        self.store.recover()
        startup = []
        if hasattr(self.engine, 'start'):
            startup.append(self.engine.start())
        if hasattr(self.llm, 'start'):
            startup.append(self.llm.start())
        if startup:
            await asyncio.gather(*startup)
        self.tasks = [asyncio.create_task(self.worker()) for _ in range(self.settings.slots)]
        self.tasks.append(asyncio.create_task(self.cleanup()))

    async def stop(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if hasattr(self.engine, 'stop'):
            await self.engine.stop()

    async def worker(self):
        while True:
            try:
                job = self.store.claim()
                if job is None:
                    await asyncio.sleep(.25)
                    continue
                folder = self.folder(job['id'])
                folder.mkdir(parents=True, exist_ok=True)
                session = self.sessions.get(job['id'])
                self.publish(job['id'], self.snapshot(job['id'], job['owner']))
                try:
                    async with asyncio.timeout(self.settings.job_timeout):
                        if job['kind'] == 'transcription':
                            options = {}
                            if getattr(self.engine, 'supports_progress', False):
                                options['on_progress'] = lambda event: self.report_progress(job['id'], event)
                            result = await self.engine.transcribe(folder, job['payload'], **options)
                        elif job['kind'] == 'llm':
                            result = await self.llm.chat(job['payload'])
                        elif job['kind'] == 'notes':
                            result = await self.llm.notes(job['payload'])
                        elif session is not None:
                            result = await session.process(self.engine, folder, job['payload'])
                        else:
                            raise RuntimeError('Live client no longer connected')
                    self.store.finish(job['id'], 'completed', result=result)
                    if session:
                        await session.emit({'type': 'done', 'job_id': job['id'], 'result': result})
                except asyncio.CancelledError:
                    raise  # Leave durable work recoverable on restart.
                except ConnectionError:
                    self.store.finish(job['id'], 'cancelled', error='Client disconnected')
                except Exception:
                    log.exception('Job %s failed', job['id'])
                    self.store.finish(job['id'], 'failed', error='Processing failed; consult server logs with job ID')
                    if session:
                        try:
                            await session.emit({'type': 'error', 'job_id': job['id'], 'message': 'Processing failed'})
                        except Exception:
                            pass
                finally:
                    self.publish(job['id'], self.snapshot(job['id'], job['owner']))
                    self.progress.pop(job['id'], None)
                    if session:
                        session.finished.set()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('Worker iteration failed; retrying')
                await asyncio.sleep(1)

    async def cleanup(self):
        while True:
            try:
                cutoff = time.time() - self.settings.retention_hours * 3600
                for job_id in self.store.expired(cutoff):
                    folder = self.folder(job_id)
                    if folder.exists():
                        await asyncio.to_thread(shutil.rmtree, folder)
                    self.store.delete(job_id)
            except Exception:
                log.exception('Retention cleanup failed')
            await asyncio.sleep(60)
