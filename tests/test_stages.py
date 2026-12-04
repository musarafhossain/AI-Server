"""T04: transcription, diarization and merge as separately callable stages (fixtures only, no models)."""
import asyncio
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from server.api import create_app
from server.jobs import stages
from test_server import HEADERS, FixtureLLM, KEY, completed, configuration

OTHER = {'X-API-Key': KEY, 'X-User-ID': 'user-b'}
WORDS = [{'word': 'Hello', 'start': 0.0, 'end': 0.5, 'probability': .9},
         {'word': 'there.', 'start': 0.5, 'end': 1.0, 'probability': .9},
         {'word': 'Hi', 'start': 1.2, 'end': 1.5, 'probability': .8}]


class StageEngine:
    """Stands in for WhisperEngine: counts every AI call and returns results shaped like the engine's."""
    supports_progress = True

    def __init__(self):
        self.calls = []
        self.release = threading.Event()
        self.release.set()

    async def transcribe(self, folder, payload, on_progress=None):
        self.calls.append(('transcribe', payload.get('diarize')))
        on_progress({'type': 'progress', 'stage': 'transcribe', 'value': 40})
        words = [dict(w) for w in WORDS]
        if payload.get('diarize', True):   # combined mode: speakers assigned in the same run
            for i, w in enumerate(words):
                w['speaker'] = 'SPEAKER_00' if i < 2 else 'SPEAKER_01'
        return {'language': 'en', 'model': 'fixture', 'device': 'cpu', 'duration': 2.0,
                'segments': [{'start': 0.0, 'end': 1.5, 'text': 'Hello there. Hi', 'words': words}]}

    async def diarize(self, folder, payload, transcript, on_progress=None):
        self.calls.append(('diarize', (folder / 'audio').read_bytes(), payload.get('num_speakers')))
        on_progress({'type': 'progress', 'stage': 'diarize', 'value': 70})
        while not self.release.is_set():
            await asyncio.sleep(.01)
        words = [dict(w, speaker='SPEAKER_00' if i < 2 else 'SPEAKER_01')
                 for i, w in enumerate(stages.words_of(transcript))]
        return {'language': transcript['language'], 'model': transcript['model'], 'device': 'cpu',
                'duration': 2.0, 'speakers': ['SPEAKER_00', 'SPEAKER_01'],
                'segments': [{'words': words}]}


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = configuration(Path(self.temp.name), max_upload_bytes=1024)
        self.engine = StageEngine()
        self.app = create_app(self.settings, self.engine, FixtureLLM())
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def post(self, path, headers=HEADERS, **kwargs):
        return self.client.post(path, headers=headers, **kwargs)

    def transcription(self, diarize='false'):
        job_id = self.post(f'/v1/transcriptions?diarize={diarize}', content=b'audio-bytes').json()['job_id']
        self.assertEqual(completed(self.client, job_id)['status'], 'completed')
        return job_id

    def diarization(self, source, **body):
        response = self.post('/v1/diarizations', json={'source_job_id': source, **body})
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()['job_id']

    def stored(self, job_id):
        return self.app.state.service.store.get(job_id, 'user-a')

    def jobs(self):
        return self.app.state.service.store.list_jobs('user-a')

    def test_transcription_stage_alone_returns_words_without_speakers(self):
        job_id = self.transcription()
        result = completed(self.client, job_id)['result']
        self.assertEqual(self.engine.calls, [('transcribe', False)])
        self.assertTrue(all('speaker' not in w for w in stages.words_of(result)))
        self.assertEqual([j['kind'] for j in self.jobs()], ['transcription'])   # nothing downstream

    def test_diarization_reuses_transcript_and_audio_without_transcribing_again(self):
        source = self.transcription()
        job = completed(self.client, self.diarization(source, num_speakers=2))
        self.assertEqual(job['status'], 'completed', job)
        self.assertEqual(self.engine.calls, [('transcribe', False), ('diarize', b'audio-bytes', 2)])
        self.assertEqual({w['speaker'] for w in stages.words_of(job['result'])}, {'SPEAKER_00', 'SPEAKER_01'})
        self.assertEqual(self.stored(job['id'])['priority'], 30)
        self.assertEqual(sorted(j['kind'] for j in self.jobs()), ['diarization', 'transcription'])  # no merge

    def test_merge_uses_engine_to_segments_and_runs_no_model(self):
        source = self.transcription()
        diarized = self.diarization(source)
        completed(self.client, diarized)
        calls = list(self.engine.calls)
        real = stages.engine_outputs().to_segments
        with mock.patch.object(stages.engine_outputs(), 'to_segments', side_effect=real) as spy:
            response = self.post('/v1/merges', json={'diarization_job_id': diarized})
            self.assertEqual(response.status_code, 202, response.text)
            job = completed(self.client, response.json()['job_id'])
        self.assertEqual(job['status'], 'completed', job)
        spy.assert_called_once()
        self.assertEqual(self.engine.calls, calls)   # merge called no AI engine
        result = job['result']
        self.assertEqual(set(result), {'language', 'model', 'device', 'duration', 'speakers', 'segments'})
        self.assertEqual(result['speakers'], ['SPEAKER_00', 'SPEAKER_01'])
        self.assertEqual([s['text'] for s in result['segments']], ['Hello there.', 'Hi'])
        self.assertEqual(self.stored(job['id'])['payload']['transcription_job_id'], source)

    def test_combined_processing_still_one_run(self):
        job = completed(self.client, self.transcription(diarize='true'))
        self.assertEqual(self.engine.calls, [('transcribe', True)])
        self.assertEqual({w['speaker'] for w in stages.words_of(job['result'])}, {'SPEAKER_00', 'SPEAKER_01'})

    def test_stage_inputs_are_owner_isolated_and_validated(self):
        source = self.transcription()
        self.assertEqual(self.post('/v1/diarizations', OTHER, json={'source_job_id': source}).status_code, 404)
        self.assertEqual(self.post('/v1/diarizations', json={'source_job_id': 'missing'}).status_code, 404)
        self.assertEqual(self.post('/v1/diarizations', json={'source_job_id': '../x'}).status_code, 422)
        self.assertEqual(self.post('/v1/merges', json={'diarization_job_id': source}).status_code, 409)
        diarized = self.diarization(source)
        completed(self.client, diarized)
        self.assertEqual(self.post('/v1/merges', OTHER, json={'diarization_job_id': diarized}).status_code, 404)
        other = self.transcription()
        mismatch = self.post('/v1/merges', json={'diarization_job_id': diarized, 'transcription_job_id': other})
        self.assertEqual(mismatch.status_code, 409)

    def test_diarization_needs_completed_source(self):
        self.engine.release.clear()
        source = self.transcription()
        running = self.diarization(source)
        self.assertEqual(self.post('/v1/merges', json={'diarization_job_id': running}).status_code, 409)
        self.engine.release.set()
        completed(self.client, running)

    def test_idempotent_stage_submission_is_deduplicated(self):
        source = self.transcription()
        headers = {**HEADERS, 'Idempotency-Key': 'diar-1'}
        first = self.post('/v1/diarizations', headers, json={'source_job_id': source}).json()
        second = self.post('/v1/diarizations', headers, json={'source_job_id': source}).json()
        self.assertEqual(first['job_id'], second['job_id'])
        self.assertTrue(second['duplicate'])
        completed(self.client, first['job_id'])
        self.assertEqual([c[0] for c in self.engine.calls].count('diarize'), 1)

    def test_diarization_progress_and_cancel(self):
        source = self.transcription()
        self.engine.release.clear()
        job_id = self.diarization(source)
        for _ in range(200):
            job = self.app.state.service.snapshot(job_id, 'user-a')
            if (job.get('progress') or {}).get('stage') == 'diarize':
                break
            time.sleep(.02)
        self.assertEqual(job['progress'], {'stage': 'diarize', 'value': 70})
        self.client.delete(f'/v1/jobs/{job_id}?wait=2', headers=HEADERS)
        self.engine.release.set()
        self.assertEqual(completed(self.client, job_id)['status'], 'cancelled')
        self.assertEqual(sorted(j['kind'] for j in self.jobs()), ['diarization', 'transcription'])

    def test_missing_source_audio_is_rejected_at_admission(self):
        source = self.transcription()
        (self.app.state.service.folder(source) / 'audio').unlink()
        response = self.post('/v1/diarizations', json={'source_job_id': source})
        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.json()['detail']['error'], 'source_audio_expired')
        self.assertEqual([j['kind'] for j in self.jobs()], ['transcription'])
        self.assertNotIn('diarize', [c[0] for c in self.engine.calls])


class MergeHelperTests(unittest.TestCase):
    def test_merge_matches_engine_build_result_grouping(self):
        words = [dict(w, speaker=s) for w, s in zip(WORDS, ('SPEAKER_00', 'SPEAKER_00', 'SPEAKER_01'))]
        diarized = {'duration': 2.0, 'device': 'cpu', 'segments': [{'words': words}]}
        merged = stages.merge({'language': 'en', 'model': 'm'}, diarized)
        out = stages.engine_outputs()
        expected = out.build_result('en', 'm', 'cpu', [0.0] * 32000, words)
        self.assertEqual(merged, expected)

    def test_engine_import_leaves_process_state_unchanged(self):
        import os
        import warnings
        stages._outputs = None
        before = (os.environ.get('HF_HUB_OFFLINE'), list(warnings.filters))
        stages.engine_outputs()
        self.assertEqual(before, (os.environ.get('HF_HUB_OFFLINE'), list(warnings.filters)))

    def test_merge_without_words_is_rejected(self):
        with self.assertRaises(ValueError):
            stages.merge({}, {'segments': []})


if __name__ == '__main__':
    unittest.main()
