"""T08: independent stage dispatch and retry through /v1/ai. AdonisJS (simulated here) sequences every stage;
Python never starts a downstream stage itself. Fixture engines only; no real models run."""
import hashlib
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_ai_socket as base
from test_ai_socket import frame


def ident(stage, attempt=1, meeting='m1'):
    return {'meeting_id': meeting, 'workflow_id': 'wf1', 'stage': stage, 'attempt': attempt}


class StageDispatchTests(base.AISocketTests):
    """Reuses the T07 socket fixture (StageEngine + GateLLM); only the T08 scenarios are defined here."""

    def setUp(self):
        super().setUp()
        self.engine = self.app.state.service.engine
        self.peer, _ = self.connect()
        self.n = 0

    def call(self, op, **kw):
        self.n += 1
        return self.peer.call(f'r{self.n}', op, owner=kw.pop('owner', 'user-a'), **kw)

    def kinds(self, owner='user-a'):
        return sorted(j['kind'] for j in self.app.state.service.store.list_jobs(owner))

    def upload(self, owner='user-a'):
        data = b'meeting-recording-' * 50
        art = self.call('artifact.create', owner=owner, size=len(data),
                        sha256=hashlib.sha256(data).hexdigest())['artifact_id']
        self.peer.ws.send_bytes(frame({'id': 'up', 'owner': owner, 'artifact_id': art, 'offset': 0}, data))
        self.peer.reply('up')
        self.assertEqual(self.call('artifact.commit', owner=owner, artifact_id=art)['status'], 'committed')
        return art

    def run_stage(self, kind, identity=None, owner='user-a', **kw):
        ack = self.call('submit', owner=owner, kind=kind, identity=identity, **kw)
        self.assertEqual(ack['type'], 'ack', ack)
        snap = self.wait_job(self.peer, owner, ack['job_id'])
        self.assertEqual(snap['type'], 'done', snap)
        return ack['job_id']

    def stored(self, job_id, owner='user-a'):
        return self.app.state.service.store.get(job_id, owner)

    def settle(self):
        time.sleep(.2)   # gives any (forbidden) automatic follow-up stage a chance to appear

    def sequence(self, art, attempt=1):
        """The full pipeline as AdonisJS drives it: one command per stage, each after the previous finished."""
        t = self.run_stage('transcription', ident('transcription', attempt), artifact_id=art,
                           params={'diarize': False})
        self.settle()
        self.assertEqual(self.engine.calls[-1], ('transcribe', False))
        d = self.run_stage('diarization', ident('diarization', attempt), params={'source_job_id': t})
        m = self.run_stage('merge', ident('merge', attempt), params={'diarization_job_id': d})
        n = self.run_stage('notes', ident('notes', attempt), params={'source_job_id': m})
        return t, d, m, n

    # ---- independent dispatch -------------------------------------------------------------------------------
    def test_backend_driven_sequence_without_automatic_downstream(self):
        art = self.upload()
        t = self.run_stage('transcription', ident('transcription'), artifact_id=art, params={'diarize': False})
        self.settle()
        self.assertEqual(self.kinds(), ['transcription'])        # no diarization was started for us
        self.assertEqual(self.engine.calls, [('transcribe', False)])
        self.assertFalse(any(w.get('speaker') for s in self.stored(t)['result']['segments'] for w in s['words']))
        d = self.run_stage('diarization', ident('diarization'), params={'source_job_id': t})
        self.settle()
        self.assertEqual(self.kinds(), ['diarization', 'transcription'])   # no merge started
        m = self.run_stage('merge', ident('merge'), params={'diarization_job_id': d})
        self.settle()
        self.assertEqual(self.kinds(), ['diarization', 'merge', 'transcription'])   # no notes started
        self.assertEqual(self.stored(m)['result']['speakers'], ['SPEAKER_00', 'SPEAKER_01'])
        n = self.run_stage('notes', ident('notes'), params={'source_job_id': m})
        transcript = self.stored(n)['payload']['transcript']
        self.assertIn('SPEAKER_00:', transcript)
        self.assertIn('SPEAKER_01:', transcript)
        self.assertNotIn('source_job_id', self.stored(n)['payload'])
        self.assertEqual([c[0] for c in self.engine.calls], ['transcribe', 'diarize'])

    # ---- retry ----------------------------------------------------------------------------------------------
    def test_retry_all_from_original_recording_without_live_session(self):
        art = self.upload()
        first = self.sequence(art, attempt=1)
        self.assertEqual(self.app.state.service.sessions, {})   # no live session is involved
        second = self.sequence(art, attempt=2)
        self.assertTrue(set(first).isdisjoint(second))
        self.assertEqual([c[0] for c in self.engine.calls], ['transcribe', 'diarize'] * 2)
        # Attempt isolation: attempt 1 results stay readable; a late attempt-1 submit is refused as stale.
        self.assertEqual(self.stored(first[2])['status'], 'completed')
        stale = self.call('submit', kind='transcription', identity=ident('transcription', 1), artifact_id=art,
                          params={'diarize': False})
        self.assertEqual((stale['type'], stale['error']['code']), ('error', 'stale_attempt'))
        # Idempotency: the same attempt-2 notes request is a duplicate, not a new job.
        again = self.call('submit', kind='notes', identity=ident('notes', 2), params={'source_job_id': second[2]})
        self.assertTrue(again['duplicate'])
        self.assertEqual(again['job_id'], second[3])

    def test_retry_notes_only_from_backend_transcript(self):
        transcript = '[00:00:00] SPEAKER_00: Budget approved.\n[00:00:05] SPEAKER_01: Ship Friday.'
        n = self.run_stage('notes', ident('notes', 3), params={'transcript': transcript})
        self.assertEqual(self.engine.calls, [])                  # no transcription or diarization ran
        self.assertEqual(self.kinds(), ['notes'])
        self.assertEqual(self.stored(n)['payload']['transcript'], transcript)
        bad = self.call('submit', kind='notes', params={'transcript': transcript, 'source_job_id': 'a' * 32})
        self.assertEqual(bad['error']['status'], 422)
        self.assertEqual(self.call('submit', kind='notes', params={})['error']['status'], 422)

    # ---- dependency validation ------------------------------------------------------------------------------
    def test_invalid_dependencies_and_cross_owner_access(self):
        art = self.upload()
        t = self.run_stage('transcription', ident('transcription'), artifact_id=art, params={'diarize': False})
        chat = self.run_stage('llm', params={'messages': [{'role': 'user', 'content': 'hi'}]})
        cases = [
            ('diarization', {'source_job_id': 'f' * 32}, 'user-a', None, 'source_not_found', 404),
            ('diarization', {'source_job_id': t}, 'user-b', None, 'source_not_found', 404),   # other owner
            ('diarization', {'source_job_id': chat}, 'user-a', None, 'source_wrong_kind', 409),
            ('diarization', {'source_job_id': t}, 'user-a', ident('diarization', 1, 'm2'), 'meeting_mismatch', 409),
            ('notes', {'source_job_id': t}, 'user-a', None, 'source_wrong_kind', 409),
        ]
        for kind, params, owner, identity, code, status in cases:
            err = self.call('submit', owner=owner, kind=kind, params=params, identity=identity)
            self.assertEqual((err['type'], err['error']['code'], err['error']['status']), ('error', code, status),
                             (kind, params, owner))
            self.assertIs(err['error']['recoverable'], False)
        # A source still running is recoverable: the same request can be sent once it completes.
        self.engine.release.clear()
        d = self.call('submit', kind='diarization', params={'source_job_id': t})['job_id']
        busy = self.call('submit', kind='merge', params={'diarization_job_id': d})
        self.assertEqual(busy['error']['code'], 'source_not_completed')
        self.assertIs(busy['error']['recoverable'], True)
        self.engine.release.set()
        self.wait_job(self.peer, 'user-a', d)
        other = self.run_stage('transcription', artifact_id=art, params={'diarize': False})
        mixed = self.call('submit', kind='merge', params={'diarization_job_id': d, 'transcription_job_id': other})
        self.assertEqual(mixed['error']['code'], 'source_mismatch')
        self.assertEqual(self.kinds('user-b'), [])

    # ---- missing / expired artifacts ------------------------------------------------------------------------
    def test_missing_or_expired_artifacts_are_structured_errors(self):
        art = self.upload()
        t = self.run_stage('transcription', ident('transcription'), artifact_id=art, params={'diarize': False})
        service = self.app.state.service
        (service.folder(t) / 'audio').unlink()
        # The committed artifact still holds the recording, so diarization can proceed from it.
        self.run_stage('diarization', params={'source_job_id': t})
        service.blobs.committed_path('user-a', art).unlink()
        calls = len(self.engine.calls)
        err = self.call('submit', kind='diarization', params={'source_job_id': t})
        self.assertEqual((err['error']['code'], err['error']['status']), ('source_audio_expired', 410))
        self.assertEqual(err['error']['source_job_id'], t)
        self.assertEqual(len(self.engine.calls), calls)
        gone = self.call('submit', kind='transcription', artifact_id='0' * 32, params={})
        self.assertEqual(gone['type'], 'error')
        self.assertIn(gone['error']['status'], (404, 410))
        self.assertTrue(gone['error']['code'])

    def test_artifact_expiring_after_admission_fails_with_code(self):
        self.remake(slots=1)
        self.engine, self.n = self.app.state.service.engine, 0
        self.peer, _ = self.connect()
        art = self.upload()
        t = self.run_stage('transcription', artifact_id=art, params={'diarize': False})
        self.engine.release.clear()   # first diarization holds the only slot; the second waits in the queue
        first = self.call('submit', kind='diarization', params={'source_job_id': t})['job_id']
        queued = self.call('submit', kind='diarization', params={'source_job_id': t, 'num_speakers': 2})['job_id']
        for _ in range(200):
            if self.stored(first)['status'] == 'running':
                break
            time.sleep(.02)
        service = self.app.state.service
        (service.folder(t) / 'audio').unlink()
        service.blobs.committed_path('user-a', art).unlink(missing_ok=True)
        self.engine.release.set()
        self.wait_job(self.peer, 'user-a', queued)
        self.assertEqual(self.stored(queued)['status'], 'failed')
        self.assertTrue(self.stored(queued)['error'].startswith('source_audio_expired:'))


# The inherited T07 tests already run in test_ai_socket; only the T08 scenarios run here.
for _name in [n for n in vars(base.AISocketTests) if n.startswith('test_')]:
    setattr(StageDispatchTests, _name, None)


if __name__ == '__main__':
    unittest.main()
