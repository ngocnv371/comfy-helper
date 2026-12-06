#!/usr/bin/env node
/**
 * comfy-voice-import — find recorded voices in the RPGForgeAI/librivox-character-voices dataset on
 * Hugging Face and save them in voices/ for comfy-tts. Never touches ComfyUI.
 *
 * The dataset holds 3,713 single-speaker clips (5-30 s, mono 24 kHz) with exact transcripts, most
 * cut from LibriVox full-cast dramatic readings (CC0), plus LibriTTS-R and VCTK readers (CC BY 4.0).
 * The clips are volunteer home recordings, so each one is cleaned with ffmpeg on import (rumble
 * high-pass, FFT denoise, light de-essing, loudness to -20 LUFS) and saved as flac. The voice
 * folder gets text.txt (the transcript) and source.json (character, book, reader, license, the
 * dataset's description and tags), and no description.txt, which marks designed voices.
 *
 * Usage: node comfy-voice-import.mjs --search [--gender female --age young --style haughty ...]
 *        node comfy-voice-import.mjs <id> [<id> ...] [--name <voice>]
 * Run with --help for every option.
 */
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { CliError, EXIT, configureLog, finish, intOption, log, runCli } from './comfy-common.mjs'

const here = dirname(fileURLToPath(import.meta.url))

const VOICES_DIR = join(here, 'voices')
const CACHE_DIR = join(here, 'work', 'librivox-character-voices')
const DATASET = 'RPGForgeAI/librivox-character-voices'
const DATASET_URL = `https://huggingface.co/datasets/${DATASET}`
const fileUrl = (path) => `${DATASET_URL}/resolve/main/${path}`
/** Clips listened to and turned down ([{ id, voice, character, book, reason }]): never offered again. */
const REJECTED_FILE = join(here, 'comfy-voice-import-rejected.json')
const loadRejected = () => new Map((existsSync(REJECTED_FILE) ? JSON.parse(readFileSync(REJECTED_FILE, 'utf8')) : []).map((entry) => [entry.id, entry]))
const NAME_PATTERN = /^[a-z0-9][a-z0-9_-]*$/
const NAME_PREFIX = 'lv_'
/** Rumble high-pass, FFT denoise, light de-essing, loudness to -20 LUFS (about where designed voices sit). */
const CLEANUP_FILTER = 'highpass=f=70,afftdn=nr=12:nf=-45:tn=1,deesser=i=0.3,loudnorm=I=-20:TP=-2'
const ATTRIBUTION = {
  'LibriVox drama': 'LibriVox volunteer recording, public domain; clip released under CC0 by RPGForgeAI. Please credit the reader.',
  'LibriTTS-R': 'From LibriTTS-R (Koizumi et al., 2023), CC BY 4.0: credit LibriTTS-R.',
  VCTK: 'From the CSTR VCTK Corpus (Yamagishi, Veaux and MacDonald, University of Edinburgh, 2019), CC BY 4.0: credit VCTK.',
}

const HELP = `comfy-voice-import — find recorded voices in the ${DATASET} dataset
(Hugging Face) and save them in voices/ for comfy-tts, cleaned up with ffmpeg.

Usage:
  node comfy-voice-import.mjs --search --gender female --age young --delivery acted --style haughty
  node comfy-voice-import.mjs --name lv_anne_shirley -- -Ta14lPTpCnIHVvsRzf0K
  node comfy-voice-import.mjs -- <id> <id> ...   # names come from the character: lv_<character>

The dataset: 3,713 single-speaker clips (5-30 s) with exact transcripts. 3,300 are cut from
LibriVox full-cast dramatic readings (actors performing a character; CC0), 413 are plain readers
from LibriTTS-R and VCTK (CC BY 4.0, credit them). Labels are machine-made and sometimes wrong.

Search (prints matches, saves nothing):
  --search            List matching clips with their id, character, tags and description.
  --gender <g>        female or male.
  --age <a>           child, young, adult or old.
  --delivery <d>      acted (performing a character) or read.
  --style <tag>       A style tag, e.g. haughty, breathy, british, raspy, gentle. Repeatable: all must match.
  --query <text>      Text in the character, description or book (case ignored).
  --license <l>       cc0-1.0 (default) or cc-by-4.0, or any.
  --min-seconds <n>   Shortest clip, default 8. --max-seconds <n>: longest, default 30.
  --limit <n>         At most this many matches, default 50.

Import:
  <id> ...            Dataset clip ids (from --search) to save as voices/<name>/. Put them after
                      -- (some ids start with -), and the options before it.
  --name <voice>      The voice's folder name (lower case, digits, - and _); one id only.
                      Default ${NAME_PREFIX}<character>, with the id appended if that is taken.
  --raw               Save the clip as it is, without the ffmpeg cleanup.
  --force             Replace an existing voice of that name, or import a clip listed in
                      comfy-voice-import-rejected.json (which --search never shows).
  --refresh           Download the dataset's metadata again (it is cached in work/).
  --quiet             No progress logs on stderr.
  --help              Show this message.

Output (stdout, one JSON line):
  search: {"ok":true,"count":2,"matches":[{"id":"...","character":"Anne Shirley","gender":"female",
           "age":"young","delivery":"acted","style":[...],"description":"...","duration":19.36,
           "book":"...","reader":"...","license":"cc0-1.0"}, ...]}
  import: {"ok":true,"voices":[{"name":"lv_anne_shirley","id":"...","dir":"<voices/<name>>",
           "clip":"<flac>","transcriptFile":"<text.txt>","cleaned":true}, ...]}
  failure: {"ok":false,"error":"<message>","code":<exit code>}
ffmpeg must be on PATH. Each voice folder also gets source.json with the clip's metadata and the
attribution its license asks for; comfy-voices lists it.

Exit codes: 0 ok, 1 download or ffmpeg failed, 2 bad arguments or unknown id.`

function parseCli() {
  try {
    return parseArgs({
      allowPositionals: true,
      options: {
        search: { type: 'boolean', default: false },
        gender: { type: 'string' },
        age: { type: 'string' },
        delivery: { type: 'string' },
        style: { type: 'string', multiple: true },
        query: { type: 'string' },
        license: { type: 'string', default: 'cc0-1.0' },
        'min-seconds': { type: 'string', default: '8' },
        'max-seconds': { type: 'string', default: '30' },
        limit: { type: 'string', default: '50' },
        name: { type: 'string' },
        raw: { type: 'boolean', default: false },
        force: { type: 'boolean', default: false },
        refresh: { type: 'boolean', default: false },
        quiet: { type: 'boolean', default: false },
        help: { type: 'boolean', default: false },
      },
    })
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

async function download(url) {
  let response
  try {
    response = await fetch(url, { redirect: 'follow' })
  } catch (error) {
    throw new CliError(`could not download ${url}: ${error.message}`, EXIT.failed)
  }
  if (!response.ok) throw new CliError(`could not download ${url}: HTTP ${response.status}`, EXIT.failed)
  return Buffer.from(await response.arrayBuffer())
}

async function loadMetadata(refresh) {
  const path = join(CACHE_DIR, 'metadata.jsonl')
  if (refresh || !existsSync(path)) {
    log(`downloading the ${DATASET} metadata`)
    const bytes = await download(fileUrl('metadata.jsonl'))
    mkdirSync(CACHE_DIR, { recursive: true })
    writeFileSync(path, bytes)
  }
  return readFileSync(path, 'utf8')
    .split('\n')
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line))
}

const summary = (row) => ({
  id: row.id,
  character: row.character,
  gender: row.gender,
  age: row.age,
  delivery: row.delivery,
  style: row.style,
  description: row.description,
  duration: row.duration_s,
  book: row.book,
  reader: row.reader,
  license: row.license,
})

function search(rows, values) {
  const minSeconds = Number(values['min-seconds'])
  const maxSeconds = Number(values['max-seconds'])
  if (!Number.isFinite(minSeconds) || !Number.isFinite(maxSeconds)) throw new CliError('--min-seconds and --max-seconds take numbers', EXIT.usage)
  const limit = intOption('--limit', values.limit, 1)
  const query = values.query?.toLowerCase()
  const styles = values.style ?? []
  const rejected = loadRejected()
  const matches = rows.filter(
    (row) =>
      !rejected.has(row.id) &&
      (values.license === 'any' || row.license === values.license) &&
      (values.gender === undefined || row.gender === values.gender) &&
      (values.age === undefined || row.age === values.age) &&
      (values.delivery === undefined || row.delivery === values.delivery) &&
      styles.every((style) => row.style?.includes(style)) &&
      row.duration_s >= minSeconds &&
      row.duration_s <= maxSeconds &&
      (query === undefined || [row.character, row.description, row.book].some((field) => field?.toLowerCase().includes(query))),
  )
  return matches.slice(0, limit).map(summary)
}

const slug = (text) =>
  text
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/\(.*?\)/g, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 40)
    .replace(/_+$/, '')

/** voices/<name> for this row: --name, else lv_<character> (or the id) made unique among `taken`. */
function voiceName(row, requested, taken, force) {
  if (requested !== undefined) return requested
  const base = `${NAME_PREFIX}${slug(row.character ?? '') || slug(row.speaker ?? '') || slug(row.id)}`
  if (force || (!taken.has(base) && !existsSync(join(VOICES_DIR, base)))) return base
  return `${base}_${slug(row.id).slice(0, 6)}`
}

function cleanup(inPath, outPath, raw) {
  const filter = raw ? [] : ['-af', CLEANUP_FILTER]
  try {
    execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-i', inPath, ...filter, '-ac', '1', '-ar', '24000', '-sample_fmt', 's16', outPath], {
      stdio: ['ignore', 'ignore', 'pipe'],
      windowsHide: true,
    })
  } catch (error) {
    throw new CliError(`ffmpeg could not convert ${inPath}: ${String(error.stderr ?? error.message).trim()}`, EXIT.failed)
  }
}

async function importVoice(row, name, values) {
  const dir = join(VOICES_DIR, name)
  if (existsSync(dir)) {
    if (!values.force) throw new CliError(`voice ${name} exists (${dir}); pass --force to replace it`, EXIT.usage)
    rmSync(dir, { recursive: true, force: true })
  }
  log(`importing ${row.id} (${row.character ?? row.speaker ?? 'unnamed'}) as ${name}`)
  const wav = await download(fileUrl(row.file_name))
  mkdirSync(CACHE_DIR, { recursive: true })
  const wavPath = join(CACHE_DIR, `${row.id}.wav`)
  writeFileSync(wavPath, wav)
  mkdirSync(dir, { recursive: true })
  const clip = join(dir, `${name}.flac`)
  try {
    cleanup(wavPath, clip, values.raw)
  } catch (error) {
    rmSync(dir, { recursive: true, force: true })
    throw error
  } finally {
    rmSync(wavPath, { force: true })
  }
  const transcriptFile = join(dir, 'text.txt')
  writeFileSync(transcriptFile, `${row.transcript.trim()}\n`)
  const source = {
    dataset: DATASET_URL,
    id: row.id,
    file: row.file_name,
    ...summary(row),
    pitchHz: row.pitch_hz,
    source: row.source,
    speaker: row.speaker,
    attribution: ATTRIBUTION[row.source] ?? null,
    cleaned: !values.raw,
    cleanupFilter: values.raw ? null : CLEANUP_FILTER,
  }
  writeFileSync(join(dir, 'source.json'), `${JSON.stringify(source, null, 2)}\n`)
  return { name, id: row.id, dir, clip, transcriptFile, cleaned: !values.raw }
}

async function main() {
  const { values, positionals } = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-voice-import', values.quiet)
  if (values.search && positionals.length) throw new CliError('give either --search or clip ids, not both', EXIT.usage)
  if (!values.search && !positionals.length) throw new CliError('give --search or one or more clip ids (see --help)', EXIT.usage)
  const rows = await loadMetadata(values.refresh)

  if (values.search) {
    const matches = search(rows, values)
    finish({ ok: true, count: matches.length, matches }, EXIT.ok)
  }

  if (values.name !== undefined) {
    if (positionals.length !== 1) throw new CliError('--name names one voice; give one id with it', EXIT.usage)
    if (!NAME_PATTERN.test(values.name)) throw new CliError(`--name takes lower case letters, digits, - and _; got ${values.name}`, EXIT.usage)
  }
  try {
    execFileSync('ffmpeg', ['-hide_banner', '-version'], { stdio: 'ignore', windowsHide: true })
  } catch {
    throw new CliError('ffmpeg is needed on PATH', EXIT.usage)
  }
  const byId = new Map(rows.map((row) => [row.id, row]))
  const unknown = positionals.filter((id) => !byId.has(id))
  if (unknown.length) throw new CliError(`not in the dataset: ${unknown.join(', ')}`, EXIT.usage)
  const rejected = loadRejected()
  const turnedDown = positionals.filter((id) => rejected.has(id))
  if (turnedDown.length && !values.force) {
    const list = turnedDown.map((id) => `${id} (${rejected.get(id).voice}: ${rejected.get(id).reason})`).join(', ')
    throw new CliError(`rejected in comfy-voice-import-rejected.json: ${list}; pass --force to import anyway`, EXIT.usage)
  }

  const taken = new Set()
  const voices = []
  for (const id of positionals) {
    const row = byId.get(id)
    const name = voiceName(row, values.name, taken, values.force)
    taken.add(name)
    voices.push(await importVoice(row, name, values))
  }
  finish({ ok: true, voices }, EXIT.ok)
}

runCli(main)
