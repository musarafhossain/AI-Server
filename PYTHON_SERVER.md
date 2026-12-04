# Python inference server — সেটআপ ও AdonisJS integration

`examples/python_server/`-এ FastAPI server, platform setup, native WhisperX adapter, Ollama adapter,
SQLite queue, tests এবং AdonisJS client example আছে। Python **3.11+** প্রয়োজন।

## ১. Mac-এ প্রথম সেটআপ

Default provider **Ollama**। Ollama install করে application চালু করুন অথবা `ollama serve` চালান;
local API `http://127.0.0.1:11434`-এ থাকতে হবে। C++ compiler লাগে না। T13A থেকে Ollama-ই একমাত্র LLM provider।

Repository root থেকে:

```bash
python3 examples/python_server/setup.py
```

এই command:

1. Example-এর নিজস্ব `.venv` বানায় ও server dependencies install করে।
2. OS/architecture অনুযায়ী আপনার URL থেকে ZIP build download ও extract করে।
3. Mac-এ MLX এবং Linux/Windows-এ CTranslate2 Whisper models download করে।
4. Final-এর জন্য `large-v3`, live-এর জন্য `large-v3-turbo`, English ও Dutch alignment প্রস্তুত করে।
5. Build-এর bundled pyannote model যাচাই করে ও engine-এর `--list_models` চালায়।
6. Ollama-তে `gemma3:4b` pull করে; configuration এবং random service API key তৈরি করে।

সেটআপ পুনরায় চালালে cached engine ও সম্পূর্ণ model files ব্যবহার করে। Download মাঝপথে বন্ধ হলে
Hugging Face cache পুনরায় ব্যবহার হয়; engine ZIP download শুরু থেকে হয়। একই runtime-এর setup/server
একসঙ্গে পরিবর্তন ঠেকাতে file lock আছে। Setup-এর সময় server বন্ধ রাখুন।

```text
examples/python_server/runtime/
  config.json             private configuration + API key
  engine/                 extracted executable and bundled libraries
  models/                 persistent Whisper/alignment downloads
  downloads/              cached engine ZIP
  jobs.sqlite3            durable queue, payloads, status and results
  jobs/<job_id>/           uploaded audio, engine output and log
```

Ollama নিজস্ব model storage ব্যবহার করে। Model প্রতিটি request-এ download হবে না;
Whisper CLI প্রতি job/session-এ process ও model load করে। এটি persistent loaded-model inference daemon নয়।
Ollama-তে local HTTP দিয়ে request যায়; `keep_alive: 0` দিয়ে completion শেষে model unload চাওয়া হয়।
Ollama-তে automatic CPU retry নেই; `use_gpu: false` দিয়ে CPU request করা যায়। Final Whisper exit code 5-এ CPU retry আছে।
Ollama request cancel হলে HTTP connection বন্ধ হয়; external Ollama daemon-এর process lifecycle এই server নিয়ন্ত্রণ করে না।

কম RAM-এ ছোট model বেছে নিন; hardware না জেনে বড় model চলার নিশ্চয়তা দেওয়া যায় না:

```bash
python3 examples/python_server/setup.py --final-model small --live-model base --llm-model qwen2.5:1.5b
```

Ollama-র জন্য `--llm-model`-এ installed/pullable model tag দিন। `--ollama-url` দিয়ে address বদলানো যায়।
Ollama নিজস্ব device selection করে।

English/Dutch alignment default। অন্য ভাষার alignment চাইলে `--align-repo LANG=HF_REPO` ব্যবহার করুন।
বিদ্যমান Dutch repo override করার উদাহরণ:

```bash
python3 examples/python_server/setup.py --align-repo nl=jonatasgrosman/wav2vec2-large-xlsr-53-dutch
```

Alignment না থাকলেও engine নিজস্ব timestamp fallback ব্যবহার করে। Whisper language detection multilingual;
API-তে `language=bn` ইত্যাদি দেওয়া যায়। Model publisher-এর trusted hash থাকলে `--engine-sha256 HASH` দিন।
Hash না দিলে HTTPS, ZIP integrity এবং downloaded archive-এর recorded SHA-256 থাকে; independently trusted
publisher checksum verification হয় না। `.complete.json`-এ HF revision ও file sizes সংরক্ষিত হয়।

`--skip-llm` দিলে selected provider-এর provisioning বাদ যাবে; আগে থেকে provider/model প্রস্তুত থাকতে হবে।
পুরোনো `llm_provider: "llama_cpp"` config startup-এ migration message সহ প্রত্যাখ্যাত হয়; `llm_path`/`llm_gpu_layers`
warning দিয়ে উপেক্ষিত হয়। Migrate করতে server বন্ধ করে `setup.py --llm-model gemma3:4b` চালান। API key ও GGUF file অক্ষত থাকে।
`--data-dir /absolute/path` ব্যবহার করলে চালানোর সময় `SERVER_CONFIG=/absolute/path/config.json` দিন।
এটি setup-এ সমর্থিত: macOS ARM64, Linux x64, Windows x64। Intel Mac/Linux ARM-এর URL দেওয়া নেই।

## ২. Server চালানো

Mac/Linux, repository root থেকে:

```bash
examples/python_server/.venv/bin/python examples/python_server/run.py --host 127.0.0.1 --port 8765
```

Windows PowerShell:

```powershell
python examples/python_server/setup.py
examples/python_server/.venv/Scripts/python.exe examples/python_server/run.py --host 127.0.0.1 --port 8765
```

AdonisJS অন্য host-এ থাকলে `--host 0.0.0.0` দিয়ে private network-এ bind করুন। TLS reverse proxy-এর মাধ্যমে
বাইরে access দিন; firewall-এ AdonisJS host সীমিত রাখুন।
Runtime folder-এ transcripts ও prompts থাকে; account/file permissions ও backup retention সেই অনুযায়ী রাখুন।
Mac-এর sleep বন্ধ রাখুন এবং production-এ launchd/process supervisor দিয়ে server restart করান।

`runtime/config.json`-এর `api_key` AdonisJS-এর secret environment variable-এ দিন। Browser-এ দেবেন না।
AdonisJS নিজে authenticated user থেকে `X-User-ID` নির্ধারণ করবে। Python এই trusted backend identity গ্রহণ করে।
অন্য user-এর job ID দিয়ে result চাইলে `404` পাওয়া যাবে।

## ৩. API contract

Protected HTTP ও WebSocket endpoint-এ দুইটি header দিন:

```text
X-API-Key: <runtime/config.json-এর api_key>
X-User-ID: <AdonisJS-এর authenticated user ID>
```

| Endpoint | কাজ |
|---|---|
| `GET /healthz` | Process liveness; model readiness test নয় |
| `GET /v1/status` | `slots`, `llm_slots`, `live_sessions` ও aggregate job counts |
| `POST /v1/transcriptions` | Raw audio body upload; `202` + job ID |
| `POST /v1/llm/chat` | Local chat job submit; `202` + job ID |
| `POST /v1/llm/notes` | Transcript থেকে পছন্দের ভাষায় meeting notes; `202` + job ID |
| `GET /v1/models` | Active Ollama provider/model (`installed: null`); Ollama installed-model list নয় |
| `GET /v1/jobs/{job_id}` | Status, queue position, result/error |
| `WS /v1/live` | PCM input, live events, final result |

Final transcription-এ **multipart নয়**, raw binary body পাঠান। Query options:
`language=en`, `diarize=true`, `num_speakers=2`। Final result engine-এর JSON schema বজায় রাখে।

```bash
curl -X POST 'http://127.0.0.1:8765/v1/transcriptions?language=en' \
  -H "X-API-Key: $INFERENCE_API_KEY" -H 'X-User-ID: 42' \
  -H 'Content-Type: application/octet-stream' --data-binary @meeting.wav

curl -X POST 'http://127.0.0.1:8765/v1/llm/chat' \
  -H "X-API-Key: $INFERENCE_API_KEY" -H 'X-User-ID: 42' \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Summarize this meeting..."}],"max_tokens":1024}'

curl 'http://127.0.0.1:8765/v1/jobs/JOB_ID' \
  -H "X-API-Key: $INFERENCE_API_KEY" -H 'X-User-ID: 42'
```

Submit response:

```json
{"job_id":"...","status":"queued","status_url":"/v1/jobs/..."}
```

Job status: `queued → running → completed | failed`। Live disconnect হলে `cancelled`।
Completed result `result` field-এ থাকে। Chat text `result.message.content`-এ আছে।
Ollama নিজস্ব response metadata দেয়।
LLM endpoint async job API; OpenAI-compatible synchronous/SSE endpoint নয়।
Poll করার সময় ১–৫ সেকেন্ড interval ও jitter রাখুন। `queue_position` অপেক্ষমাণ job-এর অবস্থান, ETA নয়।
Submit retry করলে নতুন job হতে পারে; response পাওয়া job-এর ID AdonisJS-এ সংরক্ষণ করুন।

Notes request: `{"transcript":"[00:01] SPEAKER_00: ...", "language":"nl", "template":"## Samenvatting", "max_tokens":2048}`।
`language`-এ যেকোনো ভাষার নাম বা code দেওয়া যায়: `bn`, `বাংলা`, `Hindi`, `ar`, `ja`, `pt-BR`, `zh-Hant` ইত্যাদি।
না দিলে বা `auto` দিলে transcript-এর প্রধান ভাষায় notes লেখার নির্দেশনা যায়। নির্দিষ্ট language whitelist নেই;
বাস্তব ভাষাগত মান নির্বাচিত LLM-এর সক্ষমতার ওপর নির্ভর করে। Transcription-এর জন্য engine-supported code দিন,
যেমন `bn`; language বাদ দিলে বা `auto` দিলে engine ভাষা শনাক্ত করবে। English/Dutch শুধু default alignment packs।
`cutOff: true` হলে client তার UI language-এ warning দেখাবে; notes Markdown-এ স্থির English/Dutch warning যোগ হয় না।
`template` optional; Markdown structure অথবা instructions দেওয়া যায়। Result-এ `markdown`, `summary`, `mode`,
`calls`, `blocks`, `consolidationRounds`, `contextSize`, `gpuLayers`, `cutOff` থাকে। Short transcript single pass,
long transcript budget অনুযায়ী split → evidence reports → সর্বোচ্চ ৮ round consolidation → notes।
Speaker label, explicit decisions, owners/deadlines বজায় রাখার নির্দেশনা দেওয়া হয়; output factual কিনা review করুন।

`use_gpu: false` দিয়ে chat/notes CPU-তে চালানো যায়। `context_size` default 16384; configured `llm_context`-এর
বেশি ব্যবহার হবে না। Ilvi-ui-এর dynamic context doubling/automatic layer fitting এখানে নেই।
Ollama notes-এর জন্য conservative UTF-8 byte count ব্যবহার হয়, কারণ Ollama tokenizer endpoint দেয় না;
chat-template reserve থাকে।
`gpuLayers` field-টি null। Live PCM API আগের মতো থাকে;
Ilvi-ui-এর encoded audio/ffmpeg IPC contract-এর সরাসরি বিকল্প নয়।

## ৪. Live transcription protocol

1. AdonisJS header-সহ `/v1/live` WebSocket খুলবে। Optional query options final-এর মতো।
2. Server `{"type":"queued","job_id":"...",...}` পাঠাবে। এই পর্যায়ে audio পাঠাবেন না।
3. GPU slot ও model load সম্পূর্ণ হলে `{"type":"ready",...}` আসবে। তখন recording শুরু করুন।
4. Binary frame-এ **16 kHz, mono, signed 16-bit little-endian PCM** পাঠান। WebM/Opus/MP3 নয়।
5. Frame সর্বোচ্চ 65536 bytes; 20–100 ms audio frame সুবিধাজনক। Producer real-time speed বজায় রাখবে
   এবং প্রতিটি write await করবে। দুই সেকেন্ডের বেশি burst নিষিদ্ধ, যাতে engine-এর internal audio queue ফুলে না যায়।
6. `{"type":"live","text":"...",...}` events UI-তে দেখান।
7. Recording শেষ হলে `{"type":"end"}` পাঠান, socket খোলা রাখুন। Engine final pass ও speakers তৈরি করবে।
8. `{"type":"done","job_id":"...","result":{...}}` আসবে। Result HTTP polling দিয়েও পাওয়া যায়।

Queue-তে থাকা এবং final processing-এর সময়ও প্রতি ২০ সেকেন্ডে `{"type":"ping"}` পাঠান; server `pong` দেয়।
Default ৬০ সেকেন্ড কোনো inbound frame/control message না এলে session বন্ধ হয়। Native WebSocket protocol ping
application-level heartbeat-এর বিকল্প নয়। Queue অবস্থায় user-কে “অপেক্ষা করুন” দেখান; চলমান recording জমাতে
হলে AdonisJS/client-এ disk-এ record করে পরে final API-তে upload করুন।

Disconnect হলে live job/process cancel হয়; reconnect করে নতুন session দরকার। Live session restart-এর পর
resume হয় না। Recording-এর recovery প্রয়োজন হলে client/backend-এ original audio সংরক্ষণ করুন।
Default live maximum ৩০ মিনিট; engine পুরো recording memory-তে রাখে বলে সীমাটি ইচ্ছাকৃত।

## ৫. AdonisJS integration example

`examples/python_server/adonis_client.mjs` service layer-এ ব্যবহার করুন; Adonis project-এ `npm install ws` লাগবে।

```javascript
import { InferenceClient } from './adonis_client.mjs'

const inference = new InferenceClient(process.env.INFERENCE_URL, process.env.INFERENCE_API_KEY)
const userId = auth.user.id // Adonis authentication থেকে

const submitted = await inference.transcribe(userId, '/path/meeting.wav', { language: 'en' })
const status = await inference.job(userId, submitted.job_id)
const chat = await inference.chat(userId, [{ role: 'user', content: 'Hello' }])

const live = inference.live(userId, {
  onEvent(event) {
    // ready হলে client-কে recording শুরু করতে বলুন;
    // live/progress/done/queued events সংশ্লিষ্ট user-কে relay করুন।
    console.log(event)
  },
  onError(error) { console.error(error) },
  onClose(code) { console.log('closed', code) },
})
// ready হওয়ার পরে: await live.write(pcmBuffer)
// recording শেষে: live.end()
```

Controller response হিসেবে submit result ফেরত দিন; দীর্ঘ inference-এর জন্য Adonis HTTP request খোলা রাখার
দরকার নেই। Browser-এর identity বা service headers সরাসরি relay করবেন না।

## ৬. Capacity, persistence ও scaling

এটি **একটি inference host-এর scalable multi-user example**। External Redis prerequisite ছাড়াই SQLite WAL-এ
durable FIFO queue থাকে। API event loop inference subprocess/local HTTP request-এর জন্য asynchronous;
GPU-heavy কাজের concurrency আলাদা সীমিত। Request বেশি হলেই নতুন GPU process তৈরি হয় না।

`runtime/config.json` edit করে server restart করুন:

| Setting | Default | আচরণ |
|---|---:|---|
| `slots` | 1 | একসঙ্গে কয়টি file transcription চলবে (multiplex worker না থাকলে live session-ও এখান থেকে slot নেয়) |
| `llm_slots` | 1 | Chat + notes-এর আলাদা concurrency; `0` দিলে LLM পুরনো নিয়মে `slots` share করে |
| `live_sessions` | 4 | Persistent Whisper worker একসঙ্গে কয়টি live session round-robin-এ চালাবে |
| `llm_context` | 16384 | Chat ও notes-এর context ceiling |
| `llm_gpu_layers` | -1 on Metal/CUDA, 0 on CPU | Requested GPU offload |
| `queue_limit` | 10000 | Queued/running jobs-এর admission ceiling |
| `per_user_limit` | 100 | এক user-এর queued/running কাজ |
| `max_live_connections` | 200 | Active + অপেক্ষমাণ live sockets |
| `max_uploads` | 4 | একসঙ্গে file upload |
| `max_upload_bytes` | 536870912 | 512 MiB per file |
| `min_free_bytes` | 2147483648 | প্রায় 2 GiB disk reserve |
| `job_timeout` | 7200 | Processing শুরু থেকে সর্বোচ্চ ২ ঘণ্টা; queue wait অন্তর্ভুক্ত নয় |
| `live_seconds` | 1800 | সর্বোচ্চ live audio duration |
| `retention_hours` | 24 | Terminal job/result/audio cleanup বয়স |

**সীমাহীন request/disk/RAM সম্ভব নয়।** Processing capacity overflow হলে accepted jobs queue-তে থাকে।
Admission ceiling পূর্ণ হলে `429 + Retry-After: 10`, disk reserve শেষ হলে `507`, oversized upload-এ `413`।
Live capacity পূর্ণ হলে `retry` event আসে। AdonisJS backoff+jitter দিয়ে retry করবে এবং pending state রাখবে।
একটি model-ই RAM-এ না ধরলে বা engine error হলে সেই job failed হতে পারে; queue server পরের কাজ চালায়।

`slots=1` দিয়ে শুরু করুন। Mac-এর peak RAM/VRAM, live latency ও throughput মেপে ধাপে ধাপে বাড়ান।
স্বয়ংক্রিয়ভাবে “সর্বোচ্চ নিরাপদ concurrency” অনুমান করা হয়নি। Higher slots-এ Whisper/LLM একইসঙ্গে memory ব্যবহার করে।

**Live time-slicing:** Persistent Whisper worker live session-গুলোকে আর `slots` ধরে রাখতে দেয় না। সর্বোচ্চ
`live_sessions` (default 4) session একসঙ্গে চলে; worker তাদের partial ও utterance decode round-robin-এ ভাগ করে,
আর file transcription/final pass-এর progress hook-এ live round ঢুকতে দেয়। Model একবারই RAM-এ থাকে, তাই
memory বাড়ে না। Active session যত বেশি, প্রতিটির partial তত ধীরে আসে (মোটামুটি 0.75 s × active session)।
সীমা পূর্ণ হলে পরের live client `queued` অবস্থায় অপেক্ষা করে। Client protocol বদলায়নি।

**Apple Silicon (MLX) সীমাবদ্ধতা:** MLX decode চলাকালীন কোনো hook দেয় না; তাই একটি final/file transcription
চলার সময় live round শুধু stage-এর ফাঁকে (transcribe → align → diarize) ঢুকতে পারে। লম্বা file চলার সময়
live partial কয়েক সেকেন্ড আটকে থাকতে পারে।

**Low-VRAM mode:** এই mode-এ worker models load/unload করে, তাই time-slicing বন্ধ থাকে; live session আগের মতো
`slots` share করে এবং FIFO-তে অপেক্ষা করে।

**`uvicorn --workers N` ব্যবহার করবেন না।** File lock একই runtime-এর দ্বিতীয় process আটকে দেয়। এই design-এর
GPU budget এবং live socket registry process-local। একাধিক Mac/GPU host হলে প্রতিটিতে আলাদা runtime চালিয়ে
AdonisJS routing-এ job → host mapping ও live connection affinity রাখতে হবে। Transparent distributed queue,
Redis/PostgreSQL scheduler বা shared object storage এই example-এ implement করা হয়নি।

Clean restart-এর পর queued jobs থাকে এবং interrupted final/LLM jobs আবার queue হয় (at-least-once execution)।
Interrupted live jobs failed হয়। SQLite একই host-এর local disk-এ রাখুন, network filesystem-এ নয়।
২৪ ঘণ্টা পরে completed/failed/cancelled jobs ও data মুছে যায়; প্রয়োজনীয় results AdonisJS DB-তে আগে সংরক্ষণ করুন।
Hard power loss-এ uncommitted upload folder পড়ে থাকতে পারে; server বন্ধ করে orphan folder পরিষ্কার করা যায়।

## ৭. Code structure ও যাচাই

```text
server/
  config.py              validated configuration
  api/
    app.py               authentication, HTTP/WebSocket transport
    schemas.py           request models and validation rules
  jobs/
    service.py           shared worker pool, job-kind handler map, job lifecycle, retention
    store.py             repository: atomic admission, FIFO claim, recovery
    live.py              bounded PCM bridge and engine events
  adapters/
    processes.py         child-process stop and worker-socket helpers
    whisper/engine.py    Whisper adapter: persistent worker or one engine process per job
    whisper/worker.py    persistent model-preloading worker (time-sliced scheduler)
    llm/model.py         Ollama HTTP adapter (structured LLMError codes)
    llm/reasoning.py     streaming <think> filter; llm/errors.py LLMError
    llm/notes.py         hierarchical meeting-notes flow
setup.py             platform provisioning and download cache
run.py               single-process launcher
tests/               fake CLI integration + concurrency/recovery tests
```

Application factory দিয়ে dependencies inject করা যায়; tests-এ বাস্তব model ছাড়াই adapters বদলানো হয়।
Repository pattern queue storage আলাদা রাখে, adapter pattern external engine/LLM integration আলাদা রাখে।

```bash
cd examples/python_server
.venv/bin/python -m unittest discover -s tests -v
# Windows: .venv/Scripts/python.exe -m unittest discover -s tests -v
```

Tests authentication, user isolation, upload limit, subprocess failure recovery, live JSON-lines + final result,
disconnect cleanup, queue admission, atomic concurrent claims, restart recovery, shared concurrency এবং ZIP
path traversal যাচাই করে। Fake CLI/LLM fixtures real GPU quality/performance যাচাই করে না।

Mac-এ deploy করার পরে বাস্তব recording দিয়ে final, live এবং LLM smoke test করুন, তারপর concurrent load দিন।
`runtime/jobs/<job_id>/engine.log` ও server stderr-এ failure diagnostics পাওয়া যায়। `/healthz` শুধু process
সুস্থ থাকার signal; actual model/GPU readiness যাচাইয়ের জন্য smoke job প্রয়োজন।

