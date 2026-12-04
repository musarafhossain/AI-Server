"""Child process and persistent-worker socket helpers shared by the adapters."""
import asyncio
import json
from contextlib import asynccontextmanager


class CancellationUnconfirmed(RuntimeError):
    """Raised by an adapter whose cancelled work could not be confirmed stopped within its grace period.

    The job is still cancelled logically (no result is published), but the caller must not claim that the
    engine stopped computing. `wait_stopped`, when given, is a zero-argument coroutine function that returns once
    the work has really ended (e.g. the worker process exited); the service keeps the job's resource reservation
    until then (T13C) instead of treating an unconfirmed cancel as freed memory.
    """

    def __init__(self, message='', wait_stopped=None):
        super().__init__(message)
        self.wait_stopped = wait_stopped


async def stop_process(proc, grace=5):
    """Terminate a still-running child, then kill it if it ignores that for `grace` seconds."""
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), grace)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


@asynccontextmanager
async def worker_connection(port, header):
    """Opens a connection to the persistent Whisper worker and sends the JSON request line."""
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    try:
        writer.write((json.dumps(header) + '\n').encode('utf-8'))
        await writer.drain()
        yield reader, writer
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass


class _PersistentStdin:
    def __init__(self, writer: asyncio.StreamWriter):
        self._writer = writer
        self._closed = False

    def write(self, data: bytes):
        self._writer.write(data)

    async def drain(self):
        await self._writer.drain()

    def close(self):
        if not self._closed:
            self._closed = True
            if self._writer.can_write_eof():
                try:
                    self._writer.write_eof()
                except OSError:
                    self._writer.close()
            else:
                self._writer.close()

    async def wait_closed(self):
        pass


class _PersistentStdout:
    def __init__(self, reader: asyncio.StreamReader, owner):
        self._reader = reader
        self._owner = owner

    async def readline(self) -> bytes:
        line = await self._reader.readline()
        if line:
            try:
                event = json.loads(line)
                if event.get('type') == 'done':
                    self._owner.returncode = event.get('code', 0)
                elif event.get('type') == 'error':
                    self._owner.returncode = event.get('code', 1)
            except ValueError:
                pass
        elif self._owner.returncode is None:
            self._owner.returncode = 1
        return line


class PersistentLiveProcess:
    """A live session on the persistent worker's socket, shaped like an asyncio subprocess."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self.stdin = _PersistentStdin(writer)
        self.stdout = _PersistentStdout(reader, self)
        self.returncode: int | None = None

    async def wait(self) -> int:
        while self.returncode is None:
            line = await self.stdout.readline()
            if not line:
                break
        return 1 if self.returncode is None else self.returncode

    def terminate(self):
        self._writer.close()

    def kill(self):
        self._writer.close()
