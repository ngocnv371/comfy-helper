#!/usr/bin/env node
/**
 * comfy-subtitle — transcribe the speech in an audio or video file into an SRT or WebVTT subtitle
 * file, for agents: same io contract as the other comfy-* tools. Never touches ComfyUI.
 *
 * Speech recognition runs on a local whisper.cpp server (ROCm build, on the AMD GPU) through
 * comfy-subtitle.py, a stdlib-only worker that POSTs the file to the server's /inference endpoint.
 * The server is launched on first use if it is not answering, and stays off the CPU so the CPU
 * stays free. subtitle-cues.mjs turns the timed words into readable cues.
 *
 * Usage: node comfy-subtitle.mjs --audio talk.mp3 [--out talk.srt]
 * Run with --help for every option.
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs'
import { availableParallelism } from 'node:os'
import { dirname, extname, join, parse, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { CliError, EXIT, configureLog, finish, intOption, log, runCli } from './comfy-common.mjs'
import { FORMATS, buildCues } from './subtitle-cues.mjs'

const here = dirname(fileURLToPath(import.meta.url))
const WORKER = join(here, 'comfy-subtitle.py')
const DEFAULT_MODEL = 'large-v3'
const WHISPER_URL = process.env.COMFY_WHISPER_URL || 'http://127.0.0.1:8080'
const WHISPER_BIN =
  process.env.COMFY_WHISPER_BIN ||
  'D:/installed/Unsloth/studio/whisper.cpp/build/bin/Release/whisper-server.exe'
const WHISPER_MODEL =
  process.env.COMFY_WHISPER_MODEL || 'D:/dev/vi-en-lang-channel/models/ggml-large-v3-q5_0.bin'
const SERVER_START_SECONDS = 30

const HELP = `comfy-subtitle — transcribe speech in an audio or video file into a subtitle file (Whisper, on the GPU).

Usage:
  node comfy-subtitle.mjs --audio talk.mp3                      # writes talk.srt next to it
  node comfy-subtitle.mjs --audio clip.mp4 --out subs/clip.vtt --language en

Options:
  --audio <path>      Audio or video file, any format ffmpeg reads. Required.
  --out <path>        Subtitle file to write. Default: the input's name with .srt (or .vtt).
  --format <f>        srt or vtt. Default: the extension of --out, else srt.
  --force             Replace the subtitle file if it exists.
  --language <code>   Spoken language, e.g. en, vi, ja. Default: auto-detected by the server.
  --max-chars <n>     Longest line, default 42. Chinese, Japanese and Korean characters count as 2.
  --max-lines <n>     Most lines per subtitle, default 2.
  --no-vad            Skip the silence-based word-timing cleanup.
  --quiet             No progress logs on stderr.
  --help              Show this message.

Output (stdout, one JSON line):
  success: {\"ok\":true,\"path\":\"<file>\",\"format\":\"srt\",\"cues\":42,\"language\":\"en\",
            \"languageProbability\":0.99,\"duration\":183.2,\"model\":\"${DEFAULT_MODEL}\",\"seconds\":61.3}
  failure: {\"ok\":false,\"error\":\"<message>\",\"code\":<exit code>}

Speech recognition runs on a whisper.cpp server (ROCm build, on the AMD GPU), launched on first
use if it is not answering. Point it elsewhere with COMFY_WHISPER_URL; set COMFY_WHISPER_BIN and
COMFY_WHISPER_MODEL to the server binary and a ggml model. The model lives on the server, so it is
chosen at launch, not per call. Needs python and ffmpeg on PATH.

Exit codes: 0 ok, 1 transcription failed or no speech found, 2 bad arguments, 3 python or the
whisper server could not be started.`

function parseCli() {
  try {
    return parseArgs({
      options: {
        audio: { type: 'string' },
        out: { type: 'string' },
        format: { type: 'string' },
        force: { type: 'boolean', default: false },
        language: { type: 'string' },
        'max-chars': { type: 'string', default: '42' },
        'max-lines': { type: 'string', default: '2' },
        'no-vad': { type: 'boolean', default: false },
        quiet: { type: 'boolean', default: false },
        help: { type: 'boolean', default: false },
      },
    }).values
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

function outputFor(audio, values) {
  const extension = values.out ? extname(values.out).slice(1).toLowerCase() : ''
  const format = (values.format ?? (extension || 'srt')).toLowerCase()
  if (!Object.hasOwn(FORMATS, format)) throw new CliError(`the subtitle format must be srt or vtt, got ${format}`, EXIT.usage)
  const { dir, name } = parse(audio)
  const path = values.out ? resolve(values.out) : join(dir, `${name}.${format}`)
  if (path === audio) throw new CliError('--out is the input file', EXIT.usage)
  if (existsSync(path) && !values.force) throw new CliError(`${path} exists; pass --force to replace it`, EXIT.usage)
  return { path, format }
}

async function serverUp() {
  try {
    const response = await fetch(`${WHISPER_URL}/health`)
    return response.ok
  } catch {
    return false
  }
}

/** Launches the whisper.cpp server when it is not answering, then waits for /health. */
async function ensureServer() {
  if (await serverUp()) return
  const port = new URL(WHISPER_URL).port || '8080'
  const threads = String(Math.max(1, Math.floor(availableParallelism() / 2)))
  log(`starting the whisper server (${WHISPER_MODEL}) ...`)
  const child = spawn(
    WHISPER_BIN,
    ['-m', WHISPER_MODEL, '-l', 'auto', '--port', port, '--convert', '-t', threads],
    { detached: true, stdio: 'ignore', windowsHide: true },
  )
  child.unref()
  const deadline = Date.now() + SERVER_START_SECONDS * 1000
  while (Date.now() < deadline) {
    if (await serverUp()) {
      log('whisper server is up')
      return
    }
    await new Promise((resolvePromise) => setTimeout(resolvePromise, 500))
  }
  throw new CliError(`the whisper server did not start at ${WHISPER_URL} (${WHISPER_BIN})`, EXIT.unavailable)
}

/** Runs comfy-subtitle.py with these options and returns its JSON result. */
function transcribe(options) {
  const python = process.env.COMFY_SUBTITLE_PYTHON || 'python'
  return new Promise((resolvePromise, reject) => {
    const child = spawn(python, [WORKER], { windowsHide: true, env: { ...process.env, PYTHONUTF8: '1' } })
    const stdout = []
    let pending = ''
    let lastLine = ''
    const report = (line) => {
      if (!line.trim()) return
      lastLine = line.trim()
      if (!lastLine.startsWith('error: ')) log(lastLine)
    }
    child.stdout.on('data', (chunk) => stdout.push(chunk))
    child.stderr.setEncoding('utf8').on('data', (chunk) => {
      const lines = (pending + chunk).split(/[\r\n]+/)
      pending = lines.pop()
      lines.forEach(report)
    })
    child.on('error', (error) => {
      const missing = python === 'python'
        ? 'python is needed on PATH'
        : `COMFY_SUBTITLE_PYTHON (${python}) could not be started`
      reject(new CliError(`${missing}: ${error.message}`, EXIT.unavailable))
    })
    child.on('close', (code) => {
      report(pending)
      if (code !== 0) return reject(new CliError(`transcription failed: ${lastLine.replace(/^error: /, '') || `exit code ${code}`}`, EXIT.failed))
      try {
        resolvePromise(JSON.parse(Buffer.concat(stdout).toString('utf8')))
      } catch (error) {
        reject(new CliError(`transcription gave no usable result: ${error.message}`, EXIT.failed))
      }
    })
    child.stdin.on('error', () => {}) // the process died first: 'close' reports why
    child.stdin.end(JSON.stringify(options))
  })
}

async function main() {
  const values = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-subtitle', values.quiet)
  if (!values.audio) throw new CliError('--audio is required (see --help)', EXIT.usage)
  const audio = resolve(values.audio)
  if (!existsSync(audio) || !statSync(audio).isFile()) throw new CliError(`no such file: ${audio}`, EXIT.usage)
  const maxChars = intOption('--max-chars', values['max-chars'], 10)
  const maxLines = intOption('--max-lines', values['max-lines'], 1)
  const { path, format } = outputFor(audio, values)

  await ensureServer()

  const startedAt = Date.now()
  const result = await transcribe({
    audio,
    url: WHISPER_URL,
    language: values.language ?? null,
    vad: !values['no-vad'],
  })
  const cues = buildCues(result.words, { maxChars, maxLines })
  if (!cues.length) throw new CliError(`no speech found in ${audio}${values['no-vad'] ? '' : ' (try --no-vad)'}`, EXIT.failed)

  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, FORMATS[format](cues))
  const seconds = Number(((Date.now() - startedAt) / 1000).toFixed(1))
  log(`saved ${path} (${cues.length} cues) in ${seconds}s`)
  finish(
    {
      ok: true,
      path,
      format,
      cues: cues.length,
      language: result.language,
      languageProbability: result.languageProbability,
      duration: result.duration,
      model: DEFAULT_MODEL,
      seconds,
    },
    EXIT.ok,
  )
}

runCli(main)
