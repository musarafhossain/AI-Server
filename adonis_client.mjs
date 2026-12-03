// Import from an AdonisJS service. Node 20+, npm install ws.
// Only pass the authenticated user's ID; never forward an untrusted X-User-ID header.
import { createReadStream } from 'node:fs'
import WebSocket from 'ws'

export class InferenceClient {
  constructor(baseUrl, apiKey) {
    this.baseUrl = baseUrl.replace(/\/$/, '')
    this.apiKey = apiKey
  }

  headers(userId) {
    return { 'X-API-Key': this.apiKey, 'X-User-ID': String(userId) }
  }

  async request(path, userId, options = {}) {
    const response = await fetch(`${this.baseUrl}${path}`, {
      ...options,
      headers: { ...this.headers(userId), ...options.headers },
    })
    if (!response.ok) {
      const error = new Error(`Inference API ${response.status}: ${await response.text()}`)
      error.status = response.status
      error.retryAfter = Number(response.headers.get('retry-after') || 10)
      throw error
    }
    return response.json()
  }

  transcribe(userId, filePath, { language, diarize = true } = {}) {
    const query = new URLSearchParams({ diarize: String(diarize) })
    if (language) query.set('language', language)
    return this.request(`/v1/transcriptions?${query}`, userId, {
      method: 'POST', body: createReadStream(filePath), duplex: 'half',
      headers: { 'Content-Type': 'application/octet-stream' },
    })
  }

  chat(userId, messages, maxTokens = 1024) {
    return this.request('/v1/llm/chat', userId, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages, max_tokens: maxTokens }),
    })
  }

  job(userId, jobId) {
    return this.request(`/v1/jobs/${encodeURIComponent(jobId)}`, userId)
  }

  watchJob(userId, jobId, { onEvent, onError, onClose } = {}) {
    const url = new URL(`${this.baseUrl}/v1/jobs/${encodeURIComponent(jobId)}/events`)
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
    const socket = new WebSocket(url, { headers: this.headers(userId) })
    socket.on('message', (raw) => {
      try { onEvent?.(JSON.parse(raw.toString())) }
      catch (error) { onError?.(error) }
    })
    socket.on('error', (error) => onError?.(error))
    socket.on('close', (code, reason) => onClose?.(code, reason.toString()))
    // Closing this subscription does not cancel the uploaded job.
    return { close: () => socket.close() }
  }

  notes(userId, transcript, { language = 'auto', template, maxTokens = 2048 } = {}) {
    return this.request('/v1/llm/notes', userId, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ transcript, language, template, max_tokens: maxTokens }),
    })
  }

  live(userId, { language, onEvent, onError, onClose } = {}) {
    const url = new URL(`${this.baseUrl}/v1/live`)
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
    if (language) url.searchParams.set('language', language)
    const socket = new WebSocket(url, { headers: this.headers(userId) })
    let ready = false
    let ended = false
    const heartbeat = setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping' }))
    }, 20000)
    heartbeat.unref()
    socket.on('message', (raw) => {
      try {
        const event = JSON.parse(raw.toString())
        if (event.type === 'ready') ready = true
        if (event.type === 'done' || event.type === 'error') ended = true
        onEvent?.(event)
      } catch (error) { onError?.(error) }
    })
    socket.on('error', (error) => onError?.(error))
    socket.on('close', (code, reason) => {
      clearInterval(heartbeat)
      ready = false
      onClose?.(code, reason.toString())
    })
    return {
      // Await each write. PCM s16le, mono, 16000 Hz; capture at real-time speed.
      write: (pcm) => new Promise((resolve, reject) => {
        if (!ready || ended || socket.readyState !== WebSocket.OPEN) return reject(new Error('Session is not ready'))
        if (!Buffer.isBuffer(pcm) || !pcm.length || pcm.length % 2 || pcm.length > 65536)
          return reject(new Error('Expected 2..65536 bytes of PCM s16le'))
        if (socket.bufferedAmount > 131072) return reject(new Error('Audio producer must apply backpressure'))
        socket.send(pcm, { binary: true }, (error) => error ? reject(error) : resolve())
      }),
      end: () => {
        if (!ready || ended) throw new Error('Session is not ready')
        ended = true
        socket.send(JSON.stringify({ type: 'end' }))
      },
      close: () => socket.close(),
    }
  }
}
