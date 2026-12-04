"""T06: local BlobStore (resumable, verified, owner-scoped, pinned, cleaned) and artifact-based jobs. No models."""
import hashlib
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server.api import create_app
from server.jobs.blobs import BlobConflict, BlobError, BlobLimitError, BlobNotFound, BlobQuotaError, BlobStore
from test_server import HEADERS, FixtureLLM, KEY, completed, configuration
from test_stages import StageEngine

OTHER = {'X-API-Key': KEY, 'X-User-ID': 'user-b'}
DATA = bytes(range(256)) * 40          # 10240 bytes
SHA = hashlib.sha256(DATA).hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class BlobStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = self.make()

    def tearDown(self):
        self.temp.cleanup()

    def make(self, **overrides):
        options = dict(max_bytes=1 << 20, chunk_bytes=4096, quota_bytes=1 << 20, owner_quota_bytes=1 << 20,
                       max_uploads=8, owner_max_uploads=4, min_free_bytes=0, upload_ttl=60, artifact_ttl=60)
        options.update(overrides)
        return BlobStore(self.root / 'jobs.sqlite3', self.root / 'blobs', **options)

    def upload(self, owner='a', data=DATA, store=None, meeting_id=None):
        store = store or self.store
        artifact = store.init_upload(owner, len(data), sha(data), meeting_id)['artifact_id']
        for offset in range(0, len(data), 4096):
            store.write_chunk(owner, artifact, offset, data[offset:offset + 4096])
        return artifact

    def test_interrupted_upload_resumes_after_restart(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.store.write_chunk('a', artifact, 0, DATA[:4096])
        restarted = self.make()                        # a new process: state comes from SQLite + disk
        restarted.recover()
        self.assertEqual(restarted.status('a', artifact)['received'], 4096)
        restarted.write_chunk('a', artifact, 4096, DATA[4096:8192])
        restarted.write_chunk('a', artifact, 8192, DATA[8192:])
        self.assertEqual(restarted.commit('a', artifact)['status'], 'committed')
        self.assertEqual(restarted.committed_path('a', artifact).read_bytes(), DATA)

    def test_recover_truncates_unrecorded_bytes(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.store.write_chunk('a', artifact, 0, DATA[:4096])
        partial = self.store.storage.path('a', artifact, partial=True)
        with open(partial, 'ab') as file:          # crash after writing, before the database update
            file.write(b'garbage')
        self.assertEqual(self.make().recover(), 1)
        self.assertEqual(partial.stat().st_size, 4096)

    def test_recover_finishes_commit_interrupted_after_rename(self):
        artifact = self.upload()
        self.store.storage.publish(self.store.storage.path('a', artifact, partial=True),
                                   self.store.storage.path('a', artifact))   # renamed; DB not yet updated
        self.make().recover()
        self.assertEqual(self.store.status('a', artifact)['status'], 'committed')

    def test_recover_removes_orphans(self):
        orphan = self.store.storage.root / 'deadbeef' / 'art_orphan'
        orphan.parent.mkdir()
        orphan.write_bytes(b'x')
        self.make().recover()
        self.assertFalse(orphan.exists())

    def test_duplicate_chunks_are_idempotent(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.assertFalse(self.store.write_chunk('a', artifact, 0, DATA[:4096])['duplicate'])
        self.assertTrue(self.store.write_chunk('a', artifact, 0, DATA[:4096])['duplicate'])
        # An overlapping retry with new bytes appended only writes the new part.
        self.assertEqual(self.store.write_chunk('a', artifact, 2048, DATA[2048:6144])['received'], 6144)
        self.store.write_chunk('a', artifact, 6144, DATA[6144:])
        self.store.commit('a', artifact)
        self.assertTrue(self.store.write_chunk('a', artifact, 0, DATA[:10])['duplicate'])
        self.assertEqual(self.store.committed_path('a', artifact).read_bytes(), DATA)

    def test_conflicting_retry_is_rejected(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.store.write_chunk('a', artifact, 0, DATA[:4096])
        with self.assertRaises(BlobConflict) as caught:
            self.store.write_chunk('a', artifact, 0, b'X' * 4096)
        self.assertEqual(caught.exception.code, 'chunk_conflict')

    def test_invalid_offsets(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        for offset, code in ((4096, 'offset_mismatch'), (-1, 'invalid_offset'), (len(DATA) + 1, 'beyond_size')):
            with self.assertRaises(BlobError) as caught:
                self.store.write_chunk('a', artifact, offset, DATA[:2])
            self.assertEqual(caught.exception.code, code)
        self.store.write_chunk('a', artifact, 0, DATA[:4096])
        with self.assertRaises(BlobConflict) as caught:
            self.store.write_chunk('a', artifact, len(DATA) - 1, DATA[:2])
        self.assertIn(caught.exception.code, ('beyond_size', 'offset_mismatch'))
        with self.assertRaises(BlobError) as caught:
            self.store.write_chunk('a', artifact, 4096, b'x' * 4097)
        self.assertEqual(caught.exception.status, 413)

    def test_incomplete_commit_is_rejected(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.store.write_chunk('a', artifact, 0, DATA[:4096])
        with self.assertRaises(BlobConflict) as caught:
            self.store.commit('a', artifact)
        self.assertEqual(caught.exception.code, 'incomplete')
        with self.assertRaises(BlobConflict):
            self.store.committed_path('a', artifact)

    def test_corrupted_upload_is_rejected_and_quota_released(self):
        bad = DATA[:-1] + b'\x00'
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        for offset in range(0, len(bad), 4096):
            self.store.write_chunk('a', artifact, offset, bad[offset:offset + 4096])
        with self.assertRaises(BlobConflict) as caught:
            self.store.commit('a', artifact)
        self.assertEqual(caught.exception.code, 'checksum_mismatch')
        self.assertEqual(self.store.status('a', artifact)['status'], 'failed')
        self.assertEqual(self.store.usage('a')['bytes'], 0)
        self.assertFalse(any(self.store.storage.root.rglob('*' + artifact + '*')))

    def test_commit_is_idempotent(self):
        artifact = self.upload()
        first = self.store.commit('a', artifact)
        self.assertEqual(self.store.commit('a', artifact), first)

    def test_owner_isolation(self):
        artifact = self.upload()
        self.store.commit('a', artifact)
        for call in (lambda: self.store.status('b', artifact), lambda: self.store.committed_path('b', artifact),
                     lambda: self.store.write_chunk('b', artifact, 0, b'x'), lambda: self.store.abort('b', artifact),
                     lambda: self.store.pin('b', artifact, 'job-b')):
            with self.assertRaises(BlobNotFound):
                call()

    def test_meeting_scope_is_enforced(self):
        artifact = self.upload(meeting_id='m1')
        self.store.commit('a', artifact)
        with self.assertRaises(BlobConflict) as caught:
            self.store.pin('a', artifact, 'job-1', 'm2')
        self.assertEqual(caught.exception.code, 'meeting_mismatch')
        self.store.pin('a', artifact, 'job-1', 'm1')

    def test_traversal_and_symlinks_are_refused(self):
        for bad in ('../../etc/passwd', 'art_..', '..', 'art_x/../../y', ''):
            with self.assertRaises(BlobNotFound):
                self.store.status('a', bad)
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        partial = self.store.storage.path('a', artifact, partial=True)
        outside = self.root / 'outside'
        outside.write_bytes(b'')
        partial.unlink()
        try:
            os.symlink(outside, partial)
        except (OSError, NotImplementedError):
            self.skipTest('symlinks are not permitted on this system')
        with self.assertRaises(BlobConflict) as caught:
            self.store.write_chunk('a', artifact, 0, DATA[:4096])
        self.assertEqual(caught.exception.code, 'unsafe_path')
        self.assertEqual(outside.read_bytes(), b'')
        self.make().recover()
        self.assertFalse(partial.is_symlink())

    def test_concurrent_reservations_never_exceed_quota(self):
        store = self.make(owner_quota_bytes=5 * len(DATA), quota_bytes=1 << 20, owner_max_uploads=100,
                          max_uploads=100)
        results, barrier = [], threading.Barrier(12)

        def reserve():
            barrier.wait()
            try:
                results.append(store.init_upload('a', len(DATA), SHA)['artifact_id'])
            except BlobQuotaError:
                results.append(None)

        threads = [threading.Thread(target=reserve) for _ in range(12)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(sum(r is not None for r in results), 5)
        self.assertLessEqual(store.usage('a')['bytes'], 5 * len(DATA))

    def test_upload_count_and_disk_limits(self):
        store = self.make(owner_max_uploads=2)
        store.init_upload('a', 10, SHA)
        store.init_upload('a', 10, SHA)
        with self.assertRaises(BlobLimitError):
            store.init_upload('a', 10, SHA)
        store.init_upload('b', 10, SHA)                 # other owners are not affected
        with self.assertRaises(BlobQuotaError) as caught:
            self.make(min_free_bytes=1 << 62).init_upload('c', 10, SHA)
        self.assertEqual(caught.exception.code, 'insufficient_storage')
        with self.assertRaises(BlobError):
            store.init_upload('c', (1 << 20) + 1, SHA)

    def test_pins_survive_restart_and_block_cleanup(self):
        artifact = self.upload()
        self.store.commit('a', artifact)
        self.store.pin('a', artifact, 'job-1')
        restarted = self.make()
        restarted.recover()
        self.assertEqual(restarted.pinned_jobs(), ['job-1'])
        self.assertEqual(restarted.cleanup(now=time.time() + 10_000), [])
        with self.assertRaises(BlobConflict) as caught:
            restarted.abort('a', artifact)
        self.assertEqual(caught.exception.code, 'in_use')
        restarted.unpin('job-1')
        self.assertEqual(restarted.cleanup(now=time.time() + 10_000), [artifact])
        with self.assertRaises(BlobNotFound):
            restarted.status('a', artifact)

    def test_cleanup_removes_abandoned_and_failed_but_not_active(self):
        abandoned = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        active = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.store._set(abandoned, updated=time.time() - 120)
        self.assertEqual(self.store.cleanup(), [abandoned])
        self.assertEqual(self.store.status('a', active)['status'], 'uploading')

    def test_cleanup_skips_artifact_touched_after_scan(self):
        artifact = self.store.init_upload('a', len(DATA), SHA)['artifact_id']
        self.store._set(artifact, updated=time.time() - 120)
        original = self.store._lock

        def lock_then_write(artifact_id):
            # A chunk arrives between cleanup's scan and its delete: the upload is no longer abandoned.
            self.store._lock = original
            self.store.write_chunk('a', artifact, 0, DATA[:4096])
            return original(artifact_id)

        self.store._lock = lock_then_write
        self.assertEqual(self.store.cleanup(), [])
        self.assertEqual(self.store.status('a', artifact)['received'], 4096)

    def test_pin_and_cleanup_race(self):
        for _ in range(20):
            artifact = self.upload()
            self.store.commit('a', artifact)
            self.store._set(artifact, last_used=time.time() - 120)
            outcome, barrier = {}, threading.Barrier(2)

            def pin():
                barrier.wait()
                try:
                    self.store.pin('a', artifact, 'job-' + artifact)
                    outcome['pinned'] = True
                except BlobError:
                    outcome['pinned'] = False

            def clean():
                barrier.wait()
                outcome['removed'] = artifact in self.store.cleanup()

            threads = [threading.Thread(target=pin), threading.Thread(target=clean)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            # Exactly one wins; a pinned artifact always still has its file.
            self.assertNotEqual(outcome['pinned'], outcome['removed'])
            if outcome['pinned']:
                self.assertEqual(self.store.committed_path('a', artifact).read_bytes(), DATA)
                self.store.unpin('job-' + artifact)


class ArtifactApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = configuration(Path(self.temp.name), max_upload_bytes=1024, blob_chunk_bytes=4096)
        self.engine = StageEngine()
        self.app = create_app(self.settings, self.engine, FixtureLLM())
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.service = self.app.state.service

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def artifact(self, data=DATA, headers=HEADERS, commit=True, **extra):
        response = self.client.post('/v1/artifacts', headers=headers,
                                    json={'size': len(data), 'sha256': sha(data), **extra})
        self.assertEqual(response.status_code, 201, response.text)
        artifact = response.json()['artifact_id']
        for offset in range(0, len(data), 4096):
            r = self.client.put(f'/v1/artifacts/{artifact}/chunks?offset={offset}', headers=headers,
                                content=data[offset:offset + 4096])
            self.assertEqual(r.status_code, 200, r.text)
        if commit:
            self.assertEqual(self.client.post(f'/v1/artifacts/{artifact}/commit', headers=headers).status_code, 200)
        return artifact

    def transcribe(self, artifact, query='diarize=false', headers=HEADERS):
        return self.client.post(f'/v1/artifacts/{artifact}/transcriptions?{query}', headers=headers)

    def test_upload_errors_map_to_http(self):
        artifact = self.artifact(commit=False)
        r = self.client.put(f'/v1/artifacts/{artifact}/chunks?offset=0', headers=HEADERS, content=b'Z' * 10)
        self.assertEqual((r.status_code, r.json()['detail']['error']), (409, 'chunk_conflict'))
        r = self.client.put(f'/v1/artifacts/{artifact}/chunks?offset=0', headers=HEADERS, content=b'x' * 5000)
        self.assertEqual(r.status_code, 413)
        r = self.client.post('/v1/artifacts', headers=HEADERS, json={'size': 10, 'sha256': 'nothex'})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.client.get(f'/v1/artifacts/{artifact}', headers=OTHER).status_code, 404)
        self.assertEqual(self.transcribe(artifact, headers=OTHER).status_code, 404)

    def test_uncommitted_or_corrupt_artifact_cannot_be_transcribed(self):
        partial = self.client.post('/v1/artifacts', headers=HEADERS,
                                   json={'size': len(DATA), 'sha256': SHA}).json()['artifact_id']
        r = self.transcribe(partial)
        self.assertEqual((r.status_code, r.json()['detail']['error']), (409, 'not_committed'))
        corrupt = self.artifact(data=DATA, commit=False)
        self.service.blobs.storage.write_at(self.service.blobs.storage.path('user-a', corrupt, partial=True),
                                            0, b'\xff')
        r = self.client.post(f'/v1/artifacts/{corrupt}/commit', headers=HEADERS)
        self.assertEqual((r.status_code, r.json()['detail']['error']), (409, 'checksum_mismatch'))
        self.assertEqual(self.engine.calls, [])

    def test_artifact_is_reused_by_transcription_and_diarization_without_copies(self):
        artifact = self.artifact()
        r = self.transcribe(artifact)
        self.assertEqual(r.status_code, 202, r.text)
        job_id = r.json()['job_id']
        self.assertEqual(completed(self.client, job_id)['status'], 'completed')
        diarization = self.client.post('/v1/diarizations', headers=HEADERS,
                                       json={'source_job_id': job_id}).json()['job_id']
        self.assertEqual(completed(self.client, diarization)['status'], 'completed')
        self.assertEqual(self.engine.calls[-1][1], DATA)             # diarization read the same bytes
        blob = self.service.artifact_path('user-a', artifact)
        job_audio = self.settings.data_dir / 'jobs' / job_id / 'audio'
        if job_audio.exists():
            self.assertTrue(os.path.samefile(blob, job_audio))       # hardlink, not a copy
        self.assertEqual(blob.read_bytes(), DATA)
        self.service.release_pins()
        self.assertEqual(self.service.blobs.pinned_jobs(), [])
        self.assertFalse(self.client.get(f'/v1/artifacts/{artifact}', headers=HEADERS).json()['pinned'])

    def test_running_job_pins_its_artifact_until_it_ends(self):
        artifact = self.artifact()
        self.engine.release.clear()
        job_id = self.transcribe(artifact, query='diarize=true').json()['job_id']
        diarization = None
        try:
            self.assertEqual(completed(self.client, job_id)['status'], 'completed')
            diarization = self.client.post('/v1/diarizations', headers=HEADERS,
                                           json={'source_job_id': job_id}).json()['job_id']
            for _ in range(200):
                if self.engine.calls and self.engine.calls[-1][0] == 'diarize':
                    break
                time.sleep(.01)
            self.client.post(f'/v1/jobs/{diarization}/cancel', headers=HEADERS)
            self.service.release_pins()             # cancelled but still running: the pin must stay
            self.assertIn(diarization, self.service.blobs.pinned_jobs())
            self.assertEqual(self.client.delete(f'/v1/artifacts/{artifact}', headers=HEADERS).status_code, 409)
        finally:
            self.engine.release.set()
        completed(self.client, diarization)
        for _ in range(200):
            if diarization not in self.service.running:
                break
            time.sleep(.01)
        self.service.release_pins()
        self.assertEqual(self.service.blobs.pinned_jobs(), [])
        self.assertEqual(self.client.delete(f'/v1/artifacts/{artifact}', headers=HEADERS).status_code, 204)

    def test_idempotent_artifact_submit_keeps_one_pin(self):
        artifact = self.artifact()
        query = 'diarize=false&idempotency_key=k1'
        first = self.transcribe(artifact, query).json()['job_id']
        second = self.transcribe(artifact, query).json()['job_id']
        self.assertEqual(first, second)
        completed(self.client, first)
        self.service.release_pins()
        self.assertEqual(self.service.blobs.pinned_jobs(), [])

    def test_legacy_upload_still_works(self):
        job_id = self.client.post('/v1/transcriptions?diarize=false', headers=HEADERS,
                                  content=b'audio-bytes').json()['job_id']
        self.assertEqual(completed(self.client, job_id)['status'], 'completed')


if __name__ == '__main__':
    unittest.main()
