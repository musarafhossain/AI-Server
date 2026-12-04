"""Job admission policy kept in one place: server-side priorities and request fingerprints.

Clients never choose a priority; it follows from the job kind. A lower number is claimed first, and only
among the kinds one worker pool serves (Whisper and the LLM have separate pools), so this orders work
inside a pool. It does not preempt running jobs or schedule across pools.
"""
import hashlib
import json

# live > final transcription > diarization > merge > LLM work. Merge runs no model and has its own pool,
# so its rank only orders it among merges. Interactive chat precedes batch meeting notes.
DEFAULT_PRIORITIES = {
    'live': 10,
    'transcription': 20,
    'diarization': 30,
    'merge': 35,
    'llm': 40,
    'notes': 45,
}
FALLBACK_PRIORITY = 50  # unknown kinds; equals store.DEFAULT_PRIORITY

IDENTITY_FIELDS = ('meeting_id', 'session_id', 'workflow_id', 'stage', 'attempt')


def priorities(overrides=None):
    """Defaults updated by settings.job_priorities."""
    return {**DEFAULT_PRIORITIES, **(overrides or {})}


def priority_for(kind, overrides=None):
    return priorities(overrides).get(kind, FALLBACK_PRIORITY)


def request_hash(kind, payload, identity, input_digest=None):
    """Fingerprint of what a request asks for. The same idempotency key with a different fingerprint is a
    conflict. input_digest covers inputs that are not in the payload, such as uploaded audio bytes."""
    material = {'kind': kind, 'payload': payload, 'input': input_digest,
                'identity': {k: identity.get(k) for k in IDENTITY_FIELDS}}
    raw = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()
