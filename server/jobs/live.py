import asyncio
import json
import time


BYTES_PER_SEC = 32000        # 16 kHz mono s16le
MAX_FRAME_BYTES = 65536
MAX_BURST_SEC = 2            # how far a client may run ahead of real time
AUDIO_QUEUE_FRAMES = 8
EMIT_TIMEOUT_SEC = 15


class LiveSession:
    """Bounded PCM bridge. The client starts recording only after engine readiness."""
    def __init__(self, websocket, settings):
        self.ws = websocket
        self.settings = settings
        self.audio = asyncio.Queue(maxsize=AUDIO_QUEUE_FRAMES)
        self.ready = False
        self.started = None
        self.disconnected = asyncio.Event()
        self.finished = asyncio.Event()
        self.send_lock = asyncio.Lock()

    async def emit(self, event):
        async with self.send_lock:
            await asyncio.wait_for(self.ws.send_json(event), EMIT_TIMEOUT_SEC)

    async def receive(self):
        size = 0
        ended = False
        while True:
            message = await asyncio.wait_for(self.ws.receive(), self.settings.live_idle_seconds)
            if message['type'] == 'websocket.disconnect':
                raise ConnectionError('Client disconnected')
            if message.get('bytes') is not None:
                chunk = message['bytes']
                if not self.ready or ended:
                    raise ValueError('Send PCM only after ready and before end')
                if not chunk or len(chunk) % 2 or len(chunk) > MAX_FRAME_BYTES:
                    raise ValueError(f'PCM frames must contain 2..{MAX_FRAME_BYTES} bytes, in complete s16le samples')
                size += len(chunk)
                if size > (time.monotonic() - self.started + MAX_BURST_SEC) * BYTES_PER_SEC:
                    raise ValueError('Send PCM at real-time speed; maximum burst is two seconds')
                if size > self.settings.live_seconds * BYTES_PER_SEC or time.monotonic() - self.started > self.settings.live_seconds:
                    raise ValueError('Live duration limit reached; end the session and start another')
                await self.audio.put(chunk)
            else:
                value = json.loads(message.get('text') or '{}')
                if value == {'type': 'ping'}:
                    await self.emit({'type': 'pong'})
                elif value == {'type': 'end'} and self.ready and not ended:
                    ended = True
                    await self.audio.put(None)
                else:
                    raise ValueError('Expected ping or end control message')

    async def process(self, engine, folder, payload):
        async with engine.process(folder, payload, live=True) as proc:
            async def feed():
                while True:
                    chunk = await self.audio.get()
                    if chunk is None:
                        proc.stdin.close()
                        return
                    proc.stdin.write(chunk)
                    await proc.stdin.drain()

            async def output():
                while line := await proc.stdout.readline():
                    event = json.loads(line)
                    if event.get('type') == 'ready':
                        self.ready = True
                        self.started = time.monotonic()
                    if event.get('type') != 'done':
                        await self.emit(event)
                code = await proc.wait()
                if code:
                    raise RuntimeError(f'Engine exited with code {code}; inspect engine.log')
                return json.loads((folder / 'recording.json').read_text(encoding='utf-8'))

            tasks = [asyncio.create_task(feed()), asyncio.create_task(output()),
                     asyncio.create_task(self.disconnected.wait())]
            try:
                # EOF on input is normal; continue waiting for final transcription.
                pending = set(tasks)
                while True:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if tasks[2] in done:
                        raise ConnectionError('Client disconnected')
                    for task in done:
                        task.result()
                    if tasks[1] in done:
                        return tasks[1].result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
