#!/usr/bin/env node
/**
 * comfy-voices — list the reference voices in voices/ as one JSON line, so other services and
 * agents can discover what comfy-tts can speak with. Never touches ComfyUI.
 *
 * A voice is a folder voices/<name>/ holding one audio clip (preferably <name>.<ext>), text.txt
 * (the clip's exact transcript) and, for voices made with comfy-voice-design, description.txt;
 * voices imported with comfy-voice-import have source.json (dataset metadata and license) instead.
 * Folders missing a clip or a transcript are reported under "skipped", not as voices.
 *
 * Usage: node comfy-voices.mjs [--name <voice>] [--designed | --recorded] [--dir <voices dir>]
 * Run with --help for every option.
 */
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, extname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { CliError, EXIT, configureLog, finish, flacSeconds, runCli } from './comfy-common.mjs'

const here = dirname(fileURLToPath(import.meta.url))

const DEFAULT_VOICES_DIR = join(here, 'voices')
const AUDIO_EXTENSIONS = new Set(['.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a', '.aac', '.webm'])

const HELP = `comfy-voices — list the reference voices that comfy-tts can clone, as one JSON line.

Usage:
  node comfy-voices.mjs                   # every voice
  node comfy-voices.mjs --designed        # only voices made with comfy-voice-design
  node comfy-voices.mjs --recorded        # only recorded voices (comfy-voice-import)
  node comfy-voices.mjs --name princess_shy

Options:
  --name <voice>      Only this voice (its folder name). Exit 2 if there is no such voice.
  --designed          Only designed voices (those with a description.txt).
  --recorded          Only recorded voices (imported with comfy-voice-import, or any without
                      a description.txt).
  --dir <path>        The voices folder. Default voices/ next to this script.
  --help              Show this message.

Output (stdout, one JSON line):
  {"ok":true,"dir":"<voices dir>","count":2,"voices":[
    {"name":"princess_shy","designed":true,"clip":"<absolute path>","duration":14.14,
     "transcript":"Oh... um, hello. ...","transcriptFile":"<absolute path>",
     "description":"A timid sixteen-year-old princess. ...","descriptionFile":"<absolute path>",
     "source":null,"cloneArgs":["--voice","<clip>","--voice-text-file","<transcriptFile>"]}, ...],
   "skipped":[{"name":"<folder>","reason":"no text.txt"}]}
  A recorded (not designed) voice has "designed":false. If it was imported with
  comfy-voice-import, "source" holds its source.json (character, gender, age, style tags, book,
  reader, license, attribution) and "description" the dataset's one-line description; otherwise
  both are null. duration is null for clips that are not flac. Pass cloneArgs to comfy-tts along
  with --text.
  failure: {"ok":false,"error":"<message>","code":<exit code>}

Exit codes: 0 ok, 2 bad arguments or no such voice.`

function parseCli() {
  try {
    return parseArgs({
      allowPositionals: false,
      options: {
        name: { type: 'string' },
        designed: { type: 'boolean', default: false },
        recorded: { type: 'boolean', default: false },
        dir: { type: 'string' },
        help: { type: 'boolean', default: false },
      },
    }).values
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

const readText = (path) => (existsSync(path) ? readFileSync(path, 'utf8').trim() : '')

/** source.json of an imported voice, or null when there is none or it does not parse. */
function readSource(path) {
  if (!existsSync(path)) return null
  try {
    return JSON.parse(readFileSync(path, 'utf8'))
  } catch {
    return null
  }
}

/** The voice in `folder`, or { skipped: reason } when it is not usable. */
function readVoice(dir, name) {
  const folder = join(dir, name)
  const clips = readdirSync(folder)
    .filter((file) => AUDIO_EXTENSIONS.has(extname(file).toLowerCase()))
    .sort()
  if (!clips.length) return { skipped: 'no audio clip' }
  // <name>.<ext> is the voice's clip; otherwise the folder must hold exactly one clip.
  const clip = clips.find((file) => file.slice(0, -extname(file).length) === name) ?? (clips.length === 1 ? clips[0] : null)
  if (!clip) return { skipped: `several clips and none named ${name}.<ext>: ${clips.join(', ')}` }
  const transcriptFile = join(folder, 'text.txt')
  const transcript = readText(transcriptFile)
  if (!transcript) return { skipped: 'no text.txt (the clip transcript)' }
  const descriptionFile = join(folder, 'description.txt')
  const designedDescription = readText(descriptionFile) || null
  const source = readSource(join(folder, 'source.json'))
  const clipPath = join(folder, clip)
  return {
    name,
    designed: designedDescription !== null,
    clip: clipPath,
    duration: flacSeconds(clipPath),
    transcript,
    transcriptFile,
    description: designedDescription ?? source?.description ?? null,
    descriptionFile: designedDescription === null ? null : descriptionFile,
    source,
    cloneArgs: ['--voice', clipPath, '--voice-text-file', transcriptFile],
  }
}

async function main() {
  const values = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-voices', false)
  if (values.designed && values.recorded) throw new CliError('give --designed or --recorded, not both', EXIT.usage)
  const dir = values.dir ? resolve(values.dir) : DEFAULT_VOICES_DIR
  if (!existsSync(dir) || !statSync(dir).isDirectory()) throw new CliError(`voices folder not found: ${dir}`, EXIT.usage)

  const names = readdirSync(dir)
    .filter((entry) => statSync(join(dir, entry)).isDirectory())
    .filter((entry) => values.name === undefined || entry === values.name)
    .sort()
  const voices = []
  const skipped = []
  for (const name of names) {
    const voice = readVoice(dir, name)
    if (voice.skipped) skipped.push({ name, reason: voice.skipped })
    else if ((!values.designed || voice.designed) && (!values.recorded || !voice.designed)) voices.push(voice)
  }
  if (values.name !== undefined && !voices.length) {
    const reason = skipped[0]?.reason ?? (names.length ? `not a ${values.designed ? 'designed' : 'recorded'} voice` : 'no such folder')
    throw new CliError(`no voice ${values.name} in ${dir}: ${reason}`, EXIT.usage)
  }
  finish({ ok: true, dir, count: voices.length, voices, skipped }, EXIT.ok)
}

runCli(main)
