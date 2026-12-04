"""T06: transport-neutral temporary artifact storage (chunked, resumable, verified, owner-scoped).

Python keeps uploaded audio only while jobs need it; AdonisJS keeps the permanent originals.

Upload protocol (reused by HTTP now and the unified WebSocket in T07):
    init_upload(owner, size, sha256, meeting_id=None) -> artifact (quota reserved atomically)
    write_chunk(owner, artifact_id, offset, data)     -> {'received': n}; offset must equal received
                                                         (an identical re-sent chunk is accepted idempotently)
    status(owner, artifact_id)                        -> resume point ('received')
    commit(owner, artifact_id)                        -> verifies size + SHA-256, atomically publishes the file
    abort(owner, artifact_id)

Durability: chunk bytes are fsynced before the database records them, so after a crash the file is at least as
long as `received` and recover() truncates it back. Commit renames `<id>.part` to `<id>` before the row says
committed; recover() verifies a renamed-but-unrecorded file and publishes it, so a crash never leaves a
half-written committed artifact. Pins (artifact, job) live in the same SQLite database and survive restarts.

Storage is behind a small `Storage` interface; only `LocalStorage` exists (an S3 backend can implement it later).
"""
import hashlib
import logging
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

ARTIFACT_ID = re.compile(r'^art_[0-9a-f]{32}$')
SHA256 = re.compile(r'^[0-9a-f]{64}$')
HASH_BLOCK = 1024 * 1024
UPLOADING, COMMITTED, FAILED = 'uploading', 'committed', 'failed'


class BlobError(Exception):
    """A rejected blob operation. `code` is stable for clients; `status` maps to HTTP."""
    status = 400

    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details


class BlobNotFound(BlobError):
    status = 404


class BlobConflict(BlobError):
    status = 409


class BlobQuotaError(BlobError):
    status = 507


class BlobLimitError(BlobError):
    status = 429


class BlobTooLarge(BlobError):
    status = 413


class LocalStorage:
    """Files under one root: <root>/<owner-hash>/<artifact-id>[.part]. Refuses symlinks and paths that escape."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._real_root = Path(os.path.realpath(self.root))

    @staticmethod
    def owner_key(owner):
        # Owner IDs never become path components directly: no traversal, no case/encoding surprises.
        return hashlib.sha256(owner.encode('utf-8')).hexdigest()[:32]

    def path(self, owner, artifact_id, partial=False):
        if not ARTIFACT_ID.match(artifact_id or ''):
            raise BlobNotFound('not_found', 'Artifact not found')
        directory = self.root / self.owner_key(owner)
        path = directory / (artifact_id + ('.part' if partial else ''))
        self._check(directory)
        self._check(path)
        return path

    def _check(self, path):
        if path.is_symlink():
            raise BlobConflict('unsafe_path', 'Refusing a symlinked storage path')
        real = Path(os.path.realpath(path))
        if real != self._real_root and self._real_root not in real.parents:
            raise BlobConflict('unsafe_path', 'Storage path escapes the blob root')

    def create(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._check(path.parent)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
        os.close(os.open(path, flags, 0o600))

    def write_at(self, path, offset, data):
        self._check(path)
        flags = os.O_WRONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(path, flags)
        try:
            os.lseek(fd, offset, os.SEEK_SET)
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)

    def read_at(self, path, offset, size):
        self._check(path)
        with open(path, 'rb') as file:
            file.seek(offset)
            return file.read(size)

    def size(self, path):
        try:
            return path.stat().st_size if not path.is_symlink() else None
        except FileNotFoundError:
            return None

    def truncate(self, path, size):
        self._check(path)
        with open(path, 'r+b') as file:
            file.truncate(size)
            file.flush()
            os.fsync(file.fileno())

    def digest(self, path):
        self._check(path)
        digest = hashlib.sha256()
        with open(path, 'rb') as file:
            while block := file.read(HASH_BLOCK):
                digest.update(block)
        return digest.hexdigest()

    def publish(self, partial, final):
        self._check(partial)
        self._check(final)
        os.replace(partial, final)

    def remove(self, path):
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
        except FileNotFoundError:
            pass

    def entries(self):
        """Every regular file under the root as (owner_key, name, path); symlinks are reported for removal."""
        for directory in self.root.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                yield None, directory.name, directory
                continue
            for path in directory.iterdir():
                yield directory.name, path.name, path

    def free_bytes(self):
        return shutil.disk_usage(self.root).free


class BlobStore:
    def __init__(self, db_path, root, *, max_bytes, chunk_bytes, quota_bytes, owner_quota_bytes,
                 max_uploads, owner_max_uploads, min_free_bytes, upload_ttl, artifact_ttl, storage=None):
        self.db_path = Path(db_path)
        self.storage = storage or LocalStorage(root)
        self.max_bytes, self.chunk_bytes = max_bytes, chunk_bytes
        self.quota_bytes, self.owner_quota_bytes = quota_bytes, owner_quota_bytes
        self.max_uploads, self.owner_max_uploads = max_uploads, owner_max_uploads
        self.min_free_bytes = min_free_bytes
        self.upload_ttl, self.artifact_ttl = upload_ttl, artifact_ttl
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS blobs (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, meeting_id TEXT, status TEXT NOT NULL,
                    size INTEGER NOT NULL, sha256 TEXT NOT NULL, received INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL, updated REAL NOT NULL, last_used REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS blobs_owner ON blobs(owner, status);
                CREATE INDEX IF NOT EXISTS blobs_status ON blobs(status, updated);
                CREATE TABLE IF NOT EXISTS blob_pins (
                    artifact_id TEXT NOT NULL, job_id TEXT NOT NULL, created REAL NOT NULL,
                    PRIMARY KEY (artifact_id, job_id));
                CREATE INDEX IF NOT EXISTS blob_pins_job ON blob_pins(job_id);
                CREATE TABLE IF NOT EXISTS blob_copies (
                    job_id TEXT NOT NULL, owner TEXT NOT NULL, path TEXT NOT NULL, bytes INTEGER NOT NULL,
                    created REAL NOT NULL, PRIMARY KEY (job_id, path));
                CREATE INDEX IF NOT EXISTS blob_copies_owner ON blob_copies(owner);
            """)

    @contextmanager
    def connection(self, immediate=False):
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute('BEGIN IMMEDIATE' if immediate else 'BEGIN')
            try:
                yield db
            except BaseException:
                if db.in_transaction:
                    db.execute('ROLLBACK')
                raise
            if db.in_transaction:  # executescript commits on its own
                db.execute('COMMIT')
        finally:
            db.close()

    def _lock(self, artifact_id):
        with self._locks_guard:
            return self._locks.setdefault(artifact_id, threading.Lock())

    def _forget_lock(self, artifact_id):
        with self._locks_guard:
            self._locks.pop(artifact_id, None)

    @staticmethod
    def _public(row, pinned=None):
        result = {'artifact_id': row['id'], 'status': row['status'], 'size': row['size'],
                  'sha256': row['sha256'], 'received': row['received'], 'meeting_id': row['meeting_id']}
        if pinned is not None:
            result['pinned'] = pinned
        return result

    def _row(self, db, owner, artifact_id):
        if not ARTIFACT_ID.match(artifact_id or ''):
            raise BlobNotFound('not_found', 'Artifact not found')
        row = db.execute("SELECT * FROM blobs WHERE id=? AND owner=?", (artifact_id, owner)).fetchone()
        if row is None:   # another owner's artifact is indistinguishable from a missing one
            raise BlobNotFound('not_found', 'Artifact not found')
        return row

    # --- upload -----------------------------------------------------------------------------------------------

    def init_upload(self, owner, size, sha256, meeting_id=None):
        sha256 = (sha256 or '').lower()
        if not isinstance(size, int) or size <= 0:
            raise BlobError('invalid_size', 'Expected size must be a positive integer')
        if size > self.max_bytes:
            raise BlobTooLarge('too_large', 'Artifact exceeds the size limit', limit=self.max_bytes)
        if not SHA256.match(sha256):
            raise BlobError('invalid_sha256', 'sha256 must be 64 hex characters')
        artifact_id = 'art_' + secrets.token_hex(16)
        now = time.time()
        # BEGIN IMMEDIATE serialises every reservation, so concurrent inits can never oversubscribe a quota.
        with self.connection(immediate=True) as db:
            active = db.execute("SELECT count(*) AS n, COALESCE(sum(size - received), 0) AS pending FROM blobs "
                                "WHERE status=?", (UPLOADING,)).fetchone()
            own_uploads = db.execute("SELECT count(*) FROM blobs WHERE owner=? AND status=?",
                                     (owner, UPLOADING)).fetchone()[0]
            if active['n'] >= self.max_uploads or own_uploads >= self.owner_max_uploads:
                raise BlobLimitError('too_many_uploads', 'Too many concurrent uploads')
            total, own = self._charged(db, owner)
            if total + size > self.quota_bytes or own + size > self.owner_quota_bytes:
                raise BlobQuotaError('quota_exceeded', 'Storage quota exceeded')
            # Bytes already promised to unfinished uploads are not free, even though the disk still shows them.
            if self.storage.free_bytes() - active['pending'] - size < self.min_free_bytes:
                raise BlobQuotaError('insufficient_storage', 'Insufficient free disk space')
            self.storage.create(self.storage.path(owner, artifact_id, partial=True))
            db.execute("INSERT INTO blobs(id, owner, meeting_id, status, size, sha256, received, created, updated, "
                       "last_used) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                       (artifact_id, owner, meeting_id, UPLOADING, size, sha256, now, now, now))
            return self._public(db.execute("SELECT * FROM blobs WHERE id=?", (artifact_id,)).fetchone())

    def write_chunk(self, owner, artifact_id, offset, data):
        if not isinstance(offset, int) or offset < 0:
            raise BlobError('invalid_offset', 'Offset must be a non-negative integer')
        if not data:
            raise BlobError('empty_chunk', 'Chunk is empty')
        if len(data) > self.chunk_bytes:
            raise BlobTooLarge('chunk_too_large', 'Chunk exceeds the chunk size limit', limit=self.chunk_bytes)
        with self._lock(artifact_id):
            with self.connection() as db:
                row = self._row(db, owner, artifact_id)
            end = offset + len(data)
            if end > row['size']:
                raise BlobConflict('beyond_size', 'Chunk extends past the expected size', size=row['size'])
            if row['status'] == COMMITTED:
                path = self.storage.path(owner, artifact_id)
                if self.storage.read_at(path, offset, len(data)) != bytes(data):
                    raise BlobConflict('chunk_conflict', 'Chunk differs from the committed bytes')
                return {'received': row['received'], 'duplicate': True}
            if row['status'] != UPLOADING:
                raise BlobConflict('not_uploading', 'Upload is no longer open', status=row['status'])
            received = row['received']
            if offset > received:
                raise BlobConflict('offset_mismatch', 'Offset does not match the received size', received=received)
            path = self.storage.path(owner, artifact_id, partial=True)
            overlap = min(end, received) - offset
            if overlap > 0 and self.storage.read_at(path, offset, overlap) != bytes(data[:overlap]):
                # A retry must resend the same bytes; anything else would silently corrupt the artifact.
                raise BlobConflict('chunk_conflict', 'Chunk differs from bytes already received', received=received)
            if end <= received:
                return {'received': received, 'duplicate': True}
            self.storage.write_at(path, received, data[overlap:])
            with self.connection() as db:
                db.execute("UPDATE blobs SET received=?, updated=? WHERE id=? AND status=?",
                           (end, time.time(), artifact_id, UPLOADING))
            return {'received': end, 'duplicate': False}

    def status(self, owner, artifact_id):
        with self.connection() as db:
            row = self._row(db, owner, artifact_id)
            pinned = db.execute("SELECT count(*) FROM blob_pins WHERE artifact_id=?", (artifact_id,)).fetchone()[0]
            return self._public(row, pinned=pinned > 0)

    def commit(self, owner, artifact_id):
        with self._lock(artifact_id):
            with self.connection() as db:
                row = self._row(db, owner, artifact_id)
            if row['status'] == COMMITTED:
                return self._public(row)
            if row['status'] != UPLOADING:
                raise BlobConflict('not_uploading', 'Upload is no longer open', status=row['status'])
            if row['received'] != row['size']:
                raise BlobConflict('incomplete', 'Upload is incomplete', received=row['received'], size=row['size'])
            partial = self.storage.path(owner, artifact_id, partial=True)
            final = self.storage.path(owner, artifact_id)
            if self.storage.size(partial) != row['size'] or self.storage.digest(partial) != row['sha256']:
                self._fail(artifact_id, partial)
                raise BlobConflict('checksum_mismatch', 'Artifact size or SHA-256 does not match; upload rejected')
            self.storage.publish(partial, final)
            with self.connection() as db:
                now = time.time()
                db.execute("UPDATE blobs SET status=?, updated=?, last_used=? WHERE id=?",
                           (COMMITTED, now, now, artifact_id))
                return self._public(db.execute("SELECT * FROM blobs WHERE id=?", (artifact_id,)).fetchone())

    def abort(self, owner, artifact_id):
        with self._lock(artifact_id):
            with self.connection(immediate=True) as db:   # read-then-write, as in unpin
                row = self._row(db, owner, artifact_id)
                if db.execute("SELECT 1 FROM blob_pins WHERE artifact_id=?", (artifact_id,)).fetchone():
                    raise BlobConflict('in_use', 'Artifact is in use by a job')
                db.execute("DELETE FROM blobs WHERE id=?", (artifact_id,))
            self.storage.remove(self.storage.path(owner, artifact_id, partial=True))
            self.storage.remove(self.storage.path(owner, artifact_id))
        self._forget_lock(artifact_id)
        return {'artifact_id': row['id'], 'status': 'deleted'}

    def _fail(self, artifact_id, partial):
        # Failed rows release their quota immediately; the row stays briefly so clients see why.
        with self.connection() as db:
            db.execute("UPDATE blobs SET status=?, updated=? WHERE id=?", (FAILED, time.time(), artifact_id))
        self.storage.remove(partial)

    # --- use by jobs ------------------------------------------------------------------------------------------

    def committed_path(self, owner, artifact_id):
        """The committed file of this owner's artifact; raises BlobNotFound/BlobConflict otherwise."""
        with self.connection() as db:
            row = self._row(db, owner, artifact_id)
        if row['status'] != COMMITTED:
            raise BlobConflict('not_committed', 'Artifact is not committed')
        path = self.storage.path(owner, artifact_id)
        if self.storage.size(path) != row['size']:
            raise BlobConflict('missing', 'Artifact file is no longer available')
        return path

    def pin(self, owner, artifact_id, job_id, meeting_id=None):
        """Leases a committed artifact to a job (durable). Checked and inserted in one transaction, so it
        can never pin an artifact that cleanup is deleting."""
        with self.connection(immediate=True) as db:
            row = self._row(db, owner, artifact_id)
            if row['status'] != COMMITTED:
                raise BlobConflict('not_committed', 'Artifact is not committed')
            if meeting_id and row['meeting_id'] and meeting_id != row['meeting_id']:
                raise BlobConflict('meeting_mismatch', 'Artifact belongs to a different meeting')
            now = time.time()
            db.execute("INSERT OR IGNORE INTO blob_pins(artifact_id, job_id, created) VALUES (?, ?, ?)",
                       (artifact_id, job_id, now))
            db.execute("UPDATE blobs SET last_used=? WHERE id=?", (now, artifact_id))

    def unpin(self, job_id, artifact_id=None):
        with self.connection(immediate=True) as db:   # read-then-write: lock first so WAL cannot fail the write
            now = time.time()
            sql, params = "WHERE job_id=?", [job_id]
            if artifact_id:
                sql, params = sql + " AND artifact_id=?", params + [artifact_id]
            ids = [r[0] for r in db.execute("SELECT artifact_id FROM blob_pins " + sql, params)]
            db.execute("DELETE FROM blob_pins " + sql, params)
            db.executemany("UPDATE blobs SET last_used=? WHERE id=?", [(now, i) for i in ids])

    def pinned_jobs(self):
        with self.connection() as db:
            return sorted({r[0] for r in db.execute("SELECT job_id FROM blob_pins")})

    # --- maintenance ------------------------------------------------------------------------------------------

    def recover(self):
        """Reconciles the database with the filesystem after a restart. Must run before uploads resume."""
        repaired = 0
        with self.connection() as db:
            rows = db.execute("SELECT * FROM blobs").fetchall()
        known = {}
        for row in rows:
            owner, artifact_id = row['owner'], row['id']
            known[(self.storage.owner_key(owner), artifact_id)] = row
            try:
                partial, final = (self.storage.path(owner, artifact_id, partial=True),
                                  self.storage.path(owner, artifact_id))
            except BlobConflict:
                # A symlink replaced the file: never follow it. The entry sweep below unlinks it.
                log.warning('Artifact %s has an unsafe path; marked failed', artifact_id)
                self._set(artifact_id, status=FAILED)
                known[(self.storage.owner_key(owner), artifact_id)] = {**dict(row), 'status': FAILED}
                repaired += 1
                continue
            if row['status'] == UPLOADING:
                part_size, final_size = self.storage.size(partial), self.storage.size(final)
                if part_size is None and final_size == row['size'] and \
                        self.storage.digest(final) == row['sha256']:
                    # Crashed between the atomic rename and the database update: the file is verified.
                    self._set(artifact_id, status=COMMITTED, received=row['size'])
                elif part_size is None:
                    self._set(artifact_id, status=FAILED)
                    self.storage.remove(final)
                elif part_size != row['received']:
                    # Bytes written after the last recorded chunk are untrusted: resume from `received`.
                    received = min(part_size, row['received'])
                    self.storage.truncate(partial, received)
                    self._set(artifact_id, received=received)
                else:
                    continue
                repaired += 1
            elif row['status'] == COMMITTED:
                self.storage.remove(partial)
                if self.storage.size(final) != row['size']:
                    log.warning('Artifact %s lost its file; marked failed', artifact_id)
                    self._set(artifact_id, status=FAILED)
                    repaired += 1
            else:
                self.storage.remove(partial)
                self.storage.remove(final)
        for owner_key, name, path in list(self.storage.entries()):
            artifact_id = name[:-5] if name.endswith('.part') else name
            row = known.get((owner_key, artifact_id))
            expected = (row is not None and (row['status'] == UPLOADING) == name.endswith('.part')
                        and row['status'] != FAILED)
            if owner_key is None or path.is_symlink() or not expected:
                if path.is_dir() and not path.is_symlink():
                    continue
                self.storage.remove(path)   # orphaned, stale or unsafe entry
                repaired += 1
        return repaired + self.prune_copies()

    def _set(self, artifact_id, **fields):
        fields.setdefault('updated', time.time())
        assignments = ', '.join(f'{k}=?' for k in fields)
        with self.connection() as db:
            db.execute(f"UPDATE blobs SET {assignments} WHERE id=?", (*fields.values(), artifact_id))

    def cleanup(self, now=None):
        """Deletes abandoned uploads (no chunk for upload_ttl), failed rows, and committed artifacts unused for
        artifact_ttl. A pinned (leased) artifact is never deleted; the decision
        and the row deletion happen in one transaction, so a concurrent pin() either wins or fails cleanly."""
        now = time.time() if now is None else now
        removed = []
        expired = ("((status=? AND updated < ?) OR (status=? AND updated < ?) OR (status=? AND last_used < ?)) "
                   "AND NOT EXISTS (SELECT 1 FROM blob_pins p WHERE p.artifact_id=b.id)")
        ages = (UPLOADING, now - self.upload_ttl, FAILED, now - self.upload_ttl, COMMITTED, now - self.artifact_ttl)
        with self.connection() as db:
            candidates = db.execute("SELECT id, owner, status FROM blobs b WHERE " + expired, ages).fetchall()
        for row in candidates:
            lock = self._lock(row['id'])
            if not lock.acquire(blocking=False):
                continue   # a chunk or commit is in progress right now: it is not abandoned
            try:
                with self.connection(immediate=True) as db:
                    # Re-checked at delete time: a chunk, pin or unpin since the scan keeps the artifact.
                    gone = db.execute("DELETE FROM blobs AS b WHERE id=? AND status=? AND " + expired,
                                      (row['id'], row['status'], *ages)).rowcount
                if gone:
                    self.storage.remove(self.storage.path(row['owner'], row['id'], partial=True))
                    self.storage.remove(self.storage.path(row['owner'], row['id']))
                    removed.append(row['id'])
            finally:
                lock.release()
            if gone:
                self._forget_lock(row['id'])
        return removed

    def usage(self, owner=None):
        """Quota usage: artifact bytes plus job-folder copies made when a hardlink was not possible."""
        with self.connection() as db:
            sql = "SELECT COALESCE(sum(size), 0), count(*) FROM blobs WHERE status IN (?, ?)"
            params = [UPLOADING, COMMITTED]
            csql, cparams = "SELECT COALESCE(sum(bytes), 0), count(*) FROM blob_copies", []
            if owner is not None:
                sql, params = sql + " AND owner=?", params + [owner]
                csql, cparams = csql + " WHERE owner=?", [owner]
            used, count = db.execute(sql, params).fetchone()
            copied, copies = db.execute(csql, cparams).fetchone()
            return {'bytes': used + copied, 'artifacts': count, 'copy_bytes': copied, 'copies': copies}

    # ---- hardlink-fallback copies (T13C) ---------------------------------------------------------------------
    # A job input is hardlinked from the artifact store when the filesystem allows it (no extra bytes). When it
    # does not, the copy really occupies disk, so it is charged to the same quotas as artifacts. The reservation
    # is atomic (BEGIN IMMEDIATE, like init_upload) and is taken before the copy starts; it is released when the
    # copy fails or the job folder is deleted, and recover() drops rows whose file no longer exists.

    @staticmethod
    def _charged(db, owner, exclude=None):
        live = (UPLOADING, COMMITTED)
        total = db.execute("SELECT COALESCE(sum(size), 0) FROM blobs WHERE status IN (?, ?)", live).fetchone()[0]
        own = db.execute("SELECT COALESCE(sum(size), 0) FROM blobs WHERE owner=? AND status IN (?, ?)",
                         (owner, *live)).fetchone()[0]
        skip, args = ("", ()) if exclude is None else (" WHERE NOT (job_id=? AND path=?)", exclude)
        ctotal = db.execute("SELECT COALESCE(sum(bytes), 0) FROM blob_copies" + skip, args).fetchone()[0]
        cown = db.execute("SELECT COALESCE(sum(bytes), 0) FROM blob_copies WHERE owner=?" +
                          (" AND NOT (job_id=? AND path=?)" if exclude else ""), (owner, *(exclude or ()))
                          ).fetchone()[0]
        return total + ctotal, own + cown

    def reserve_copy(self, owner, job_id, path, size):
        """Charges a fallback copy of `size` bytes to the quotas before it is written; raises BlobQuotaError."""
        size, path = max(0, int(size)), str(path)
        with self.connection(immediate=True) as db:
            total, own = self._charged(db, owner, (job_id, path))
            if total + size > self.quota_bytes or own + size > self.owner_quota_bytes:
                raise BlobQuotaError('quota_exceeded', 'Storage quota exceeded by a job input copy')
            pending = db.execute("SELECT COALESCE(sum(size - received), 0) FROM blobs WHERE status=?",
                                 (UPLOADING,)).fetchone()[0]
            if self.storage.free_bytes() - pending - size < self.min_free_bytes:
                raise BlobQuotaError('insufficient_storage', 'Insufficient free disk space for a job input copy')
            db.execute("INSERT INTO blob_copies(job_id, owner, path, bytes, created) VALUES (?, ?, ?, ?, ?) "
                       "ON CONFLICT(job_id, path) DO UPDATE SET bytes=excluded.bytes, owner=excluded.owner",
                       (job_id, owner, path, size, time.time()))

    def release_copy(self, job_id, path):
        with self.connection() as db:
            return db.execute("DELETE FROM blob_copies WHERE job_id=? AND path=?", (job_id, str(path))).rowcount

    def release_copies(self, job_id):
        with self.connection() as db:
            return db.execute("DELETE FROM blob_copies WHERE job_id=?", (job_id,)).rowcount

    def prune_copies(self):
        """Drops copy reservations whose file is gone (job folder deleted, crash between copy and cleanup)."""
        with self.connection() as db:
            rows = db.execute("SELECT job_id, path FROM blob_copies").fetchall()
        stale = [(r['job_id'], r['path']) for r in rows if not Path(r['path']).exists()]
        if stale:
            with self.connection() as db:
                db.executemany("DELETE FROM blob_copies WHERE job_id=? AND path=?", stale)
        return len(stale)
