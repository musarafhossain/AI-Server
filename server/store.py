"""SQLite repository. Short transactions make admission and FIFO claims atomic."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class CapacityError(Exception):
    pass


class JobStore:
    def __init__(self, path: Path, queue_limit=10000, per_user_limit=100):
        self.path = path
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
                CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, seq);
                CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, status);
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
        job_id = job_id or uuid.uuid4().hex
        now = time.time()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            total = db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            own = db.execute("SELECT count(*) FROM jobs WHERE owner=? AND status IN ('queued','running')", (owner,)).fetchone()[0]
            if total >= self.queue_limit or own >= self.per_user_limit:
                raise CapacityError("Queue admission limit reached; retry later")
            db.execute("INSERT INTO jobs(id,owner,kind,status,payload,created,updated) VALUES (?,?,?,'queued',?,?,?)",
                       (job_id, owner, kind, json.dumps(payload), now, now))
        return job_id

    def claim(self):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY seq LIMIT 1").fetchone()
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

    def get(self, job_id, owner):
        with self.connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            if row is None:
                return None
            result = self.decode(row)
            result['queue_position'] = db.execute(
                "SELECT count(*) FROM jobs WHERE status='queued' AND seq<=?", (row['seq'],)
            ).fetchone()[0] if row['status'] == 'queued' else None
            return result

    def finish(self, job_id, status, result=None, error=None):
        with self.connection() as db:
            db.execute("UPDATE jobs SET status=?,result=?,error=?,updated=? WHERE id=? AND status IN ('queued','running')",
                       (status, json.dumps(result) if result is not None else None, error, time.time(), job_id))

    def recover(self):
        # Called only while holding the exclusive server lock. Live sockets cannot survive a restart.
        with self.connection() as db:
            db.execute("UPDATE jobs SET status='failed',error='Live connection lost during restart',updated=? WHERE kind='live' AND status IN ('queued','running')", (time.time(),))
            db.execute("UPDATE jobs SET status='queued',updated=? WHERE status='running'", (time.time(),))

    def counts(self):
        with self.connection() as db:
            return dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall())

    def expired(self, cutoff):
        with self.connection() as db:
            return [r[0] for r in db.execute("SELECT id FROM jobs WHERE status IN ('completed','failed','cancelled') AND updated<?", (cutoff,))]

    def delete(self, job_id):
        with self.connection() as db:
            db.execute("DELETE FROM jobs WHERE id=? AND status IN ('completed','failed','cancelled')", (job_id,))
