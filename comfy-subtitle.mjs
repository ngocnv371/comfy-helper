#!/usr/bin/env node
/**
 * comfy-subtitle — transcribe the speech in an audio or video file into an SRT or WebVTT subtitle
 * file, for agents: same io contract as the other comfy-* tools. Never touches ComfyUI.
 *
 * Whisper runs on the CPU through faster-whisper (comfy-subtitle.py, started with uv, which sets up
 * its Python packages on first use). faster-whisper has no AMD GPU support, and staying off the GPU
 * leaves the VRAM to ComfyUI. subtitle-cues.mjs turns the timed words into readable cues.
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

const HELP = `comfy-subtitle — transcribe speech in an audio or video file into a subtitle file (Whisper, on the CPU).

Usage:
  node comfy-subtitle.mjs --audio talk.mp3                      # writes talk.srt next to it
  node comfy-subtitle.mjs --audio clip.mp4 --out subs/clip.vtt --language en

Options:
  --audio <path>      Audio or video file, any format ffmpeg reads. Required.
  --out <path>        Subtitle file to write. Default: the input's name with .srt (or .vtt).
  --format <f>        srt or vtt. Default: the extension of --out, else srt.
  --force             Replace the subtitle file if it exists.
  --language <code>   Spoken language, e.g. en, vi, ja. Default: detected from the start of the file.
  --hint <text>       Names and terms that occur, spelled as they should appear, including words of
                      a second language.
  --model <name>      Whisper model: tiny, base, small, medium, large-v3, large-v3-turbo,
                      distil-medium.en, ..., or a folder with a faster-whisper model.
                      Default ${DEFAULT_MODEL}.
  --max-chars <n>     Longest line, default 42. Chinese, Japanese and Korean characters count as 2.
  --max-lines <n>     Most lines per subtitle, default 2.
  --no-vad            Do not skip parts without speech first. Try it if singing or quiet speech is missed.
  --quiet             No progress logs on stderr.
  --help              Show this message.

Output (stdout, one JSON line):
  success: {"ok":true,"path":"<file>","format":"srt","cues":42,"language":"en",
            "languageProbability":0.99,"duration":183.2,"model":"${DEFAULT_MODEL}","seconds":61.3}
  failure: {"ok":false,"error":"<message>","code":<exit code>}

Needs uv on PATH. The first run downloads the Python packages, and each model on its first use
(large-v3 is about 3 GB) into the Hugging Face cache (HF_HOME).
Set COMFY_SUBTITLE_PYTHON to a python.exe that has faster-whisper to use that instead of uv.

Exit codes: 0 ok, 1 transcription failed or no speech found, 2 bad arguments, 3 uv or Python not found.`

function parseCli() {
  try {
    return parseArgs({
      options: {
        audio: { type: 'string' },
        out: { type: 'string' },
        format: { type: 'string' },
        force: { type: 'boolean', default: false },
        language: { type: 'string' },
        hint: { type: 'string' },
        model: { type: 'string', default: DEFAULT_MODEL },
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

/** Runs comfy-subtitle.py with these options and returns its JSON result. */
function transcribe(options) {
  const python = process.env.COMFY_SUBTITLE_PYTHON
  const [command, args] = python ? [python, [WORKER]] : ['uv', ['run', '--quiet', '--script', WORKER]]
  return new Promise((resolvePromise, reject) => {
    const child = spawn(command, args, { windowsHide: true, env: { ...process.env, PYTHONUTF8: '1' } })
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
      const missing = python ? `COMFY_SUBTITLE_PYTHON (${python}) could not be started` : 'uv is needed on PATH (https://docs.astral.sh/uv/)'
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

  const startedAt = Date.now()
  const result = await transcribe({
    audio,
    model: values.model,
    language: values.language ?? null,
    hint: values.hint ?? null,
    vad: !values['no-vad'],
    // Physical cores: Whisper gains nothing from the second thread of each.
    threads: Math.max(1, Math.floor(availableParallelism() / 2)),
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
      model: values.model,
      seconds,
    },
    EXIT.ok,
  )
}

runCli(main)
