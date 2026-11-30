#!/usr/bin/env node
// Using whisperx from Node.js: final transcription of a file, and live transcription (live text while recording,
// then the final result with speakers). No npm packages needed; Node 18+. Windows, Linux, macOS.
//
//   node examples/node/whisperx.mjs file test_audio/nl_radio_interview.wav
//   node examples/node/whisperx.mjs live test_audio/nl_radio_interview.wav     # file played at real speed (ffmpeg)
//   node examples/node/whisperx.mjs mic                                        # the microphone (whisperx --mic)
//
// Program: $WHISPERX_EXE, else the build in dist/ (dist/whisperx/whisperx.exe or dist/whisperx-bin/whisperx),
// else the Python source with the .venv Python. Models: $WHISPERX_MODELS, else dist/models.
// In your own app import transcribeFile / startLive / startMic and pass `command` and `modelDir` yourself.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const WIN = process.platform === "win32";

// [program, ...first arguments] to run whisperx
export function findCommand() {
  if (process.env.WHISPERX_EXE) return [process.env.WHISPERX_EXE];
  const exe = WIN ? path.join(ROOT, "dist", "whisperx", "whisperx.exe")
                  : path.join(ROOT, "dist", "whisperx-bin", "whisperx");
  if (existsSync(exe)) return [exe];
  const py = WIN ? path.join(ROOT, ".venv", "Scripts", "python.exe") : path.join(ROOT, ".venv", "bin", "python");
  if (existsSync(py)) return [py, path.join(ROOT, "src", "whisperx_cli.py")];
  throw new Error("whisperx not found: build it (scripts/build.py), create .venv, or set WHISPERX_EXE");
}

const DEFAULTS = {
  command: null,                                        // default: findCommand()
  modelDir: process.env.WHISPERX_MODELS || path.join(ROOT, "dist", "models"),
  model: "whisper-large-v3",                            // final transcription
  language: null,                                       // e.g. "nl"; null = detect
  numSpeakers: null,
  device: "auto",                                       // "auto" | "cuda" | "mps" (macOS Apple GPU) | "cpu"
  outputDir: null,                                      // default: a new temp folder
};

function baseArgs(o) {
  const args = ["--model_dir", o.modelDir, "--model", o.model, "--device", o.device, "--output_dir", o.outputDir,
                "--output_format", "json"];
  if (o.language) args.push("--language", o.language);
  if (o.numSpeakers) args.push("--num_speakers", String(o.numSpeakers));
  return args;
}

function run(o, args, stdin) {
  const [program, ...first] = o.command || findCommand();
  const proc = spawn(program, [...first, ...args], { stdio: [stdin, "pipe", "pipe"], windowsHide: true });
  let error = "";
  readline.createInterface({ input: proc.stderr }).on("line", (line) => {
    if (line.startsWith("ERROR: ")) error = line.slice(7);
    o.onLog?.(line);                                    // messages ("Loading ...", warnings)
  });
  const exited = new Promise((resolve, reject) => {
    proc.on("error", reject);                           // program could not start
    proc.on("close", (code) => code === 0 ? resolve()
      : reject(Object.assign(new Error(error || `whisperx exited with code ${code}`), { exitCode: code })));
  });
  return { proc, exited };
}

const options = (opts) => {
  const o = { ...DEFAULTS, ...opts };
  o.outputDir ??= mkdtempSync(path.join(tmpdir(), "whisperx-"));
  return o;
};
const readJson = (file) => JSON.parse(readFileSync(file, "utf-8"));

// ---------- final transcription of a file ----------
// Resolves to the result: {language, duration, speakers, segments: [{speaker, start, end, text, words}]}
export async function transcribeFile(audio, opts = {}) {
  const o = options(opts);
  const { proc, exited } = run(o, [audio, ...baseArgs(o)], "ignore");
  readline.createInterface({ input: proc.stdout }).on("line", (line) => {
    const m = /^PROGRESS (\d+)/.exec(line);
    if (m) o.onProgress?.(Number(m[1]));
  });
  try {
    await exited;
  } catch (e) {
    if (e.exitCode === 5 && o.device !== "cpu") return transcribeFile(audio, { ...opts, device: "cpu" }); // GPU failed
    throw e;                                            // 3 = missing model, 4 = bad audio (see README "Exit codes")
  }
  return readJson(path.join(o.outputDir, path.parse(audio).name + ".json"));
}

// ---------- live transcription ----------
// Events (callbacks in opts):
//   onReady()                     models loaded: start sending audio now
//   onLive({start, end, text})    live text of one utterance (no speakers)
//   onProgress(stage, value)      final pass after the recording: "final" | "align" | "speakers", 0-100
// Returns {write(pcm), end(), result}: write raw 16 kHz mono 16-bit PCM (Buffer), end() when the recording stops;
// `result` resolves to the final result with speakers (same as transcribeFile).
function live(o, args, stdin) {
  const { proc, exited } = run(o, [...args, ...baseArgs(o), "--name", o.name || "recording"], stdin);
  let done = null;
  readline.createInterface({ input: proc.stdout }).on("line", (line) => {
    let ev;
    try { ev = JSON.parse(line); } catch { return; }    // stdout is JSON lines only
    if (ev.type === "ready") o.onReady?.(ev);
    else if (ev.type === "live") o.onLive?.(ev);
    else if (ev.type === "progress") o.onProgress?.(ev.stage, ev.value);
    else if (ev.type === "done") done = ev;
  });
  const result = exited.then(() => readJson(done.files.find((f) => f.endsWith(".json"))));
  return { proc, result };
}

export function startLive(opts = {}) {
  const o = options(opts);
  const args = ["--stream", "--stream_rate", String(o.sampleRate || 16000), "--stream_format", "s16le"];
  if (o.liveModel) args.push("--live_model", o.liveModel);   // smaller model = less delay, e.g. whisper-large-v3-turbo
  const { proc, result } = live(o, args, "pipe");
  proc.stdin.on("error", () => {});                     // process ended early: the error comes from `result`
  return { write: (pcm) => proc.stdin.write(pcm), end: () => proc.stdin.end(), stdin: proc.stdin, result };
}

// whisperx records the default microphone itself; Ctrl+C in the terminal ends the recording. stop() does the same
// on Linux/macOS; Windows cannot send Ctrl+C to a child process, so an app there records the audio itself
// (e.g. ffmpeg -f dshow) and uses startLive.
export function startMic(opts = {}) {
  const o = options(opts);
  const args = ["--mic"];
  if (o.liveModel) args.push("--live_model", o.liveModel);
  const { proc, result } = live(o, args, "ignore");
  return { stop: () => { if (!WIN) proc.kill("SIGINT"); }, result };
}

// ---------- demo ----------
const printResult = (r) => {
  console.log(`\nFinal (${r.language}, ${r.duration} s, speakers: ${r.speakers.join(", ") || "-"}):`);
  for (const s of r.segments) console.log(`[${s.start.toFixed(1)}-${s.end.toFixed(1)}] ${s.speaker ?? ""}: ${s.text}`);
};
const common = {
  onLog: (line) => console.error(`  ${line}`),
  onLive: (ev) => console.log(`live [${ev.start.toFixed(1)}-${ev.end.toFixed(1)}] ${ev.text}`),
  onProgress: (stage, value) => typeof stage === "number" ? console.log(`progress ${stage}%`)
                                                         : console.log(`${stage} ${value}%`),
};

async function main() {
  const [mode, audio] = process.argv.slice(2);
  if (mode === "file" && audio) {
    printResult(await transcribeFile(audio, common));
  } else if (mode === "live" && audio) {
    // stand-in for a real audio source: ffmpeg decodes the file to 16 kHz mono PCM at real speed (-re)
    const session = startLive({
      ...common,
      onReady: () => {
        console.log("ready: sending audio");
        const ffmpeg = spawn("ffmpeg", ["-v", "error", "-re", "-i", audio, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                             { stdio: ["ignore", "pipe", "inherit"] });
        ffmpeg.on("error", () => { console.error("ffmpeg not found"); session.end(); });
        ffmpeg.stdout.pipe(session.stdin);              // ends stdin (= stops the recording) when the file is done
        // own audio source instead: session.write(pcmBuffer) for every chunk, then session.end()
      },
    });
    printResult(await session.result);
  } else if (mode === "mic") {
    const session = startMic({ ...common, onReady: () => console.log("ready: speak, Ctrl+C to stop") });
    process.on("SIGINT", () => {});                     // Ctrl+C reaches whisperx too: it stops and finishes
    printResult(await session.result);
  } else {
    console.log("usage: node examples/node/whisperx.mjs file <audio> | live <audio> | mic");
    process.exit(2);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((e) => { console.error(`ERROR: ${e.message}`); process.exit(1); });
}
