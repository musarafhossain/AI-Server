"""SQLite repository. Short transactions make admission, idempotency and fair claims atomic.

Durable job state lives here, never only in a socket: a reconnecting client asks for jobs by ID, meeting or
workflow and gets the same answer the closed socket would have given.
"""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ACTIVE = ('queued', 'running')
DEFAULT_PRIORITY = 50
# Columns added after the first release; ALTER TABLE keeps existing databases.
EXTRA_COLUMNS = {
    'meeting_id': 'TEXT', 'session_id': 'TEXT', 'workflow_id': 'TEXT', 'attempt': 'INTEGER NOT NULL DEFAULT 0',
    'stage': 'TEXT', 'idempotency_key': 'TEXT', 'priority': f'INTEGER NOT NULL DEFAULT {DEFAULT_PRIORITY}',
    'fair_key': 'TEXT', 'request_hash': 'TEXT',
}


class CapacityError(Exception):
    pass


class StaleAttemptError(Exception):
    """A newer attempt of the same meeting stage exists; the older one must not run or overwrite results."""
    def __init__(self, current_attempt):
        super().__init__(f'A newer attempt ({current_attempt}) exists for this meeting stage')
        self.current_attempt = current_attempt


class IdempotencyConflictError(Exception):
    """The idempotency key was already used by this owner for a materially different request."""
    def __init__(self, job_id):
        super().__init__('Idempotency key was already used for a different request')
        self.job_id = job_id


class JobStore:
    def __init__(self, path: Path, queue_limit=10000, per_user_limit=100, groups=()):
        self.path = path
        # Kinds that share a worker pool; queue_position is counted within a job's own pool.
        self.groups = [tuple(group) for group in groups]
        self.queue_limit = queue_limit
        self.per_user_limit = per_user_limit
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL, owner TEXT NOT NULL, kind TEXT NOT NULL,
                    status TEXT NOT NULL, payload TEXT NOT NULL, result TEXT, error TEXT,
                    created REAL NOT NULL, updated REAL NOT NULL
                );
            """)
            present = {row['name'] for row in db.execute("PRAGMA table_info(jobs)")}
            for name, decl in EXTRA_COLUMNS.items():
                if name not in present:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {decl}")
            db.executescript("""
                CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, priority, seq);
                CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, status);
                CREATE INDEX IF NOT EXISTS jobs_fair ON jobs(status, fair_key);
                CREATE INDEX IF NOT EXISTS jobs_meeting ON jobs(owner, meeting_id, stage, attempt);
                CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency ON jobs(owner, idempotency_key)
                    WHERE idempotency_key IS NOT NULL;
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def submit(self, owner, kind, payload, job_id=None):
        """Legacy HTTP submission: no identity, same priority for everyone, so claims stay FIFO."""
        return self.submit_job(owner, kind, payload, job_id=job_id)['job_id']

    def submit_job(self, owner, kind, payload, *, job_id=None, meeting_id=None, session_id=None, workflow_id=None,
                   attempt=0, stage=None, idempotency_key=None, priority=DEFAULT_PRIORITY, fair_key=None,
                   request_hash=None):
        """Admit a job atomically.

        - Same idempotency key: the existing job is returned (duplicate=True); nothing new runs.
          When both requests carry a request_hash and the hashes differ, IdempotencyConflictError is raised.
          A key whose job belongs to an attempt that a newer attempt has replaced raises StaleAttemptError,
          so a retried key cannot revive a stale attempt.
        - meeting_id + stage scope attempts: a lower attempt than the newest is rejected (StaleAttemptError);
          the same attempt with an active or completed job returns that job (duplicate prevention);
          a higher attempt cancels the active older ones (returned in `superseded`).
        """
        now = time.time()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if idempotency_key:
                row = db.execute("SELECT id,status,meeting_id,stage,attempt,request_hash FROM jobs "
                                 "WHERE owner=? AND idempotency_key=?", (owner, idempotency_key)).fetchone()
                if row:
                    # Checked inside the same IMMEDIATE transaction as the insert, so concurrent
                    # duplicates serialize here instead of racing a separate pre-lookup.
                    if request_hash and row['request_hash'] and request_hash != row['request_hash']:
                        raise IdempotencyConflictError(row['id'])
                    if row['meeting_id'] and row['stage']:
                        newest = db.execute(
                            "SELECT max(attempt) FROM jobs WHERE owner=? AND meeting_id=? AND stage=?",
                            (owner, row['meeting_id'], row['stage'])).fetchone()[0]
                        if newest > row['attempt']:
                            raise StaleAttemptError(newest)
                    return {'job_id': row['id'], 'status': row['status'], 'duplicate': True, 'superseded': []}
            superseded = []
            if meeting_id and stage:
                scope = (owner, meeting_id, stage)
                newest = db.execute("SELECT max(attempt) FROM jobs WHERE owner=? AND meeting_id=? AND stage=?",
                                    scope).fetchone()[0]
                if newest is not None and attempt < newest:
                    raise StaleAttemptError(newest)
                if newest is not None and attempt == newest:
                    row = db.execute(
                        "SELECT id,status FROM jobs WHERE owner=? AND meeting_id=? AND stage=? AND attempt=? "
                        "AND status IN ('queued','running','completed') ORDER BY seq DESC LIMIT 1",
                        (*scope, attempt)).fetchone()
                    if row:
                        return {'job_id': row['id'], 'status': row['status'], 'duplicate': True, 'superseded': []}
                superseded = [r[0] for r in db.execute(
                    "SELECT id FROM jobs WHERE owner=? AND meeting_id=? AND stage=? AND attempt<? "
                    "AND status IN ('queued','running')", (*scope, attempt))]
                db.executemany("UPDATE jobs SET status='cancelled',error='Superseded by a newer attempt',updated=? "
                               "WHERE id=?", [(now, i) for i in superseded])
            total = db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            own = db.execute("SELECT count(*) FROM jobs WHERE owner=? AND status IN ('queued','running')",
                             (owner,)).fetchone()[0]
            if total >= self.queue_limit or own >= self.per_user_limit:
                raise CapacityError("Queue admission limit reached; retry later")
            job_id = job_id or uuid.uuid4().hex
            db.execute(
                "INSERT INTO jobs(id,owner,kind,status,payload,created,updated,meeting_id,session_id,workflow_id,"
                "attempt,stage,idempotency_key,priority,fair_key,request_hash) "
                "VALUES (?,?,?,'queued',?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, owner, kind, json.dumps(payload), now, now, meeting_id, session_id, workflow_id,
                 int(attempt), stage, idempotency_key, int(priority), fair_key, request_hash))
        return {'job_id': job_id, 'status': 'queued', 'duplicate': False, 'superseded': superseded}

    @staticmethod
    def kind_filter(kinds, column='kind'):
        if not kinds:
            return '', ()
        return f" AND {column} IN ({','.join('?' * len(kinds))})", tuple(kinds)

    def claim(self, kinds=None):
        """Highest priority first; within a priority the fair key with the fewest running jobs; then FIFO."""
        clause, params = self.kind_filter(kinds, 'j.kind')
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                f"SELECT j.* FROM jobs j WHERE j.status='queued'{clause} ORDER BY j.priority, "
                "(SELECT count(*) FROM jobs r WHERE r.status='running' AND r.fair_key=j.fair_key), j.seq LIMIT 1",
                params).fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='running',updated=? WHERE id=?", (time.time(), row['id']))
            return self.decode(row)

    @staticmethod
    def decode(row):
        value = dict(row)
        for key in ("payload", "result"):
            value[key] = json.loads(value[key]) if value[key] else None
        return value

    def get(self, job_id, owner=None):
        with self.connection() as db:
            if owner is None:
                row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            else:
                row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            if row is None:
                return None
            result = self.decode(row)
            group = next((g for g in self.groups if row['kind'] in g), None)
            clause, params = self.kind_filter(group)
            result['queue_position'] = db.execute(
                f"SELECT count(*) FROM jobs WHERE status='queued' AND seq<=?{clause}", (row['seq'], *params)
            ).fetchone()[0] if row['status'] == 'queued' else None
            return result

    def list_jobs(self, owner, meeting_id=None, workflow_id=None, active_only=False, limit=200):
        sql, params = "SELECT * FROM jobs WHERE owner=?", [owner]
        for column, value in (('meeting_id', meeting_id), ('workflow_id', workflow_id)):
            if value:
                sql += f" AND {column}=?"
                params.append(value)
        if active_only:
            sql += " AND status IN ('queued','running')"
        with self.connection() as db:
            rows = db.execute(sql + " ORDER BY seq DESC LIMIT ?", (*params, int(limit))).fetchall()
        return [self.decode(r) for r in rows]

    def finish(self, job_id, status, result=None, error=None):
        """Only an active job changes; a cancelled or superseded job cannot be overwritten by a late result."""
        with self.connection() as db:
            cur = db.execute(
                "UPDATE jobs SET status=?,result=?,error=?,updated=? WHERE id=? AND status IN ('queued','running')",
                (status, json.dumps(result) if result is not None else None, error, time.time(), job_id))
            return cur.rowcount > 0

    def cancel(self, job_id, owner, reason='Cancelled by client'):
        """Returns the status before cancelling, or None when the job does not exist for this owner."""
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            if row is None:
                return None
            if row['status'] in ACTIVE:
                db.execute("UPDATE jobs SET status='cancelled',error=?,updated=? WHERE id=?",
                           (reason, time.time(), job_id))
            return row['status']

    def status(self, job_id):
        with self.connection() as db:
            row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            return row['status'] if row else None

    def recover(self, socket_kinds=('live', 'session')):
        # Called only while holding the exclusive server lock. Live sockets cannot survive a restart.
        clause, params = self.kind_filter(socket_kinds)
        with self.connection() as db:
            db.execute("UPDATE jobs SET status='failed',error='Live connection lost during restart',updated=? "
                       f"WHERE status IN ('queued','running'){clause}", (time.time(), *params))
            db.execute("UPDATE jobs SET status='queued',updated=? WHERE status='running'", (time.time(),))

    def counts(self):
        with self.connection() as db:
            return dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall())

    def active_by_kind(self):
        with self.connection() as db:
            return dict(db.execute("SELECT kind,count(*) FROM jobs WHERE status IN ('queued','running') "
                                   "GROUP BY kind").fetchall())

    def queued_since(self):
        """T12: kind -> (oldest queued created time, best queued priority), for starvation aging."""
        with self.connection() as db:
            return {k: (c, p) for k, c, p in db.execute(
                "SELECT kind,min(created),min(priority) FROM jobs WHERE status='queued' GROUP BY kind")}

    def expired(self, cutoff):
        with self.connection() as db:
            return [r[0] for r in db.execute("SELECT id FROM jobs WHERE status IN ('completed','failed','cancelled') AND updated<?", (cutoff,))]

    def delete(self, job_id):
        with self.connection() as db:
            db.execute("DELETE FROM jobs WHERE id=? AND status IN ('completed','failed','cancelled')", (job_id,))
