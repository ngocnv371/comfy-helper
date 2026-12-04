#!/usr/bin/env node
/**
 * comfy-voice-design — invent a voice from a written description with the local ComfyUI
 * (Qwen3-TTS 1.7B VoiceDesign, through the flybirdxx/ComfyUI-Qwen-TTS node pack), for agents:
 * same io contract and auto-launch as comfy-image.
 *
 * VoiceDesign draws a new speaker from the description on every take, so it is the first step
 * only: render a few seeded takes of a sample line, pick one, and --save that seed into
 * voices/<name>/ (the clip, its transcript text.txt and description.txt). comfy-tts then clones
 * that clip for every further line, which keeps the speaker the same from line to line.
 *
 * Setup in ComfyUI: as comfy-tts, plus models/qwen-tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign.
 *
 * Usage: node comfy-voice-design.mjs --description "<voice>" [--text "<sample line>"] [--takes 4]
 *        node comfy-voice-design.mjs --description-file d.txt --seed 2 --save princess
 * Run with --help for every option.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import {
  COMMON_OPTIONS,
  COMMON_OPTIONS_HELP,
  CliError,
  EXIT,
  configureLog,
  connect,
  finish,
  intOption,
  log,
  numberOption,
  readPrompt,
  render,
  runCli,
} from './comfy-common.mjs'

const here = dirname(fileURLToPath(import.meta.url))

const DEFAULT_OUTPUT_DIR = join(here, 'output')
const VOICES_DIR = join(here, 'voices')
const LANGUAGES = ['Auto', 'English', 'Chinese', 'Japanese', 'Korean', 'French', 'German', 'Spanish', 'Portuguese', 'Russian', 'Italian']
const MAX_TAKES = 8
/**
 * The default sample line: about 10 seconds (a good reference length for comfy-tts) with a
 * question, a pause and an emphatic word, so the take shows the voice's range.
 */
const DEFAULT_TEXT =
  "Well, well. Look who finally decided to show up. Do you have any idea how long I've been waiting? Never mind. Sit down, and tell me everything."
const MAX_TEXT_CHARS = 600
/** 12 codec tokens per second of audio, ~15 characters a second; twice the expected length. */
const maxTokensFor = (text) => Math.min(4096, Math.max(512, Math.ceil(((2 * text.length) / 15) * 12)))
/** Per take, measured warm on gfx1100: a 146-character line (~12s of audio) ~55s. */
const RENDER_BASE_SECONDS = 60
const RENDER_SECONDS_PER_CHAR = 0.6
const NAME_PATTERN = /^[a-z0-9][a-z0-9_-]*$/

const HELP = `comfy-voice-design — invent a voice from a written description with the local ComfyUI
(Qwen3-TTS 1.7B VoiceDesign, Apache 2.0), then save the take you like as a reference for comfy-tts.

Usage:
  node comfy-voice-design.mjs --description "<voice>" [--text "<sample line>"] [--takes 4]
  node comfy-voice-design.mjs --description "<voice>" --seed <n> --save <name>
  node comfy-voice-design.mjs --check     # is ComfyUI up? never launches
  node comfy-voice-design.mjs --start     # make sure ComfyUI is up, then exit

Every take is a different speaker that fits the description. Render a few, listen, then re-run
with the seed you liked and --save <name>: that writes voices/<name>/<name>.flac with text.txt
(its transcript) and description.txt. Clone it for every further line:
  node comfy-tts.mjs --voice voices/<name>/<name>.flac --voice-text-file voices/<name>/text.txt --text "..."

Describing a voice: age and gender, pitch and timbre, accent, pace, attitude, and how the
character feels in the sample line, e.g. "A woman in her sixties, low and husky, slow Scottish
accent, warm but tired". Write the sample line in the character's usual mood: the clone copies
the delivery of the reference along with the voice.

Options:
  --description <t>   The voice to design. "-" reads it from stdin. Required.
  --description-file <p>  Read the description from a UTF-8 text file.
  --text <text>       The sample line the voice speaks. Default a ~10s line with some range:
                      "${DEFAULT_TEXT}"
  --text-file <p>     Read the sample line from a UTF-8 text file. At most ${MAX_TEXT_CHARS} characters;
                      5-15 seconds of speech makes the best reference.
  --takes <n>         How many takes (speakers) to render, 1-${MAX_TAKES}. Default 4; 1 with --save.
  --seed <n>          Seed of the first take; take i uses seed + i. Default random.
  --save <name>       Save the take as voices/<name>/ (lower case, digits, - and _). Needs --seed
                      and one take. Refuses to overwrite an existing voice unless --force.
  --force             With --save, replace an existing voice of that name.
  --out-dir <path>    Where the takes go without --save. Default output/comfy-voice-design-<timestamp>/.
  --language <name>   ${LANGUAGES.join(', ')}. Default Auto.
  --temperature <t>   Sampling temperature, 0.1-2. Default 0.9.
  --timeout <s>       Render budget per take. Default ${RENDER_BASE_SECONDS}s + ${RENDER_SECONDS_PER_CHAR}s per character, doubled right
                      after a launch.
${COMMON_OPTIONS_HELP}

Output (stdout, one JSON line):
  success: {"ok":true,"takes":[{"seed":123,"path":"<absolute flac path>","duration":11.8,
            "seconds":55.2}],"voice":"<voices/<name> dir, with --save>","transcript":"<path>",
            "description":"...","text":"...","launched":false}
  failure: {"ok":false,"error":"<message>","code":<exit code>}

Exit codes: 0 ok, 1 render failed, 2 bad arguments, 3 ComfyUI unreachable.`

// --- workflow -----------------------------------------------------------------

function buildWorkflow({ description, text, language, seed, temperature }) {
  return {
    tts: {
      class_type: 'FB_Qwen3TTSVoiceDesign',
      inputs: {
        text,
        instruct: description,
        model_choice: '1.7B', // the only VoiceDesign size
        device: 'auto',
        precision: 'bf16',
        language,
        seed,
        max_new_tokens: maxTokensFor(text),
        top_p: 1.0,
        top_k: 50,
        temperature,
        repetition_penalty: 1.05,
        // sdpa: flash_attn does not build for Windows ROCm, and eager is slower.
        attention: 'sdpa',
        unload_model_after_generate: false,
      },
    },
    save: { class_type: 'SaveAudio', inputs: { filename_prefix: 'audio/comfy-voice-design', audio: ['tts', 0] } },
  }
}

const isFlac = (bytes) => bytes.subarray(0, 4).toString('latin1') === 'fLaC'

/** Seconds of audio in a flac, from its STREAMINFO block (sample rate and total samples). */
function flacSeconds(path) {
  const info = readFileSync(path).subarray(8, 8 + 34)
  const sampleRate = (info[10] << 12) | (info[11] << 4) | (info[12] >> 4)
  const samples = (info[13] & 0x0f) * 2 ** 32 + info.readUInt32BE(14)
  return sampleRate ? Number((samples / sampleRate).toFixed(2)) : null
}

// --- main ---------------------------------------------------------------------

function parseCli() {
  try {
    return parseArgs({
      allowPositionals: false,
      options: {
        ...COMMON_OPTIONS,
        description: { type: 'string' },
        'description-file': { type: 'string' },
        text: { type: 'string' },
        'text-file': { type: 'string' },
        takes: { type: 'string' },
        seed: { type: 'string' },
        save: { type: 'string' },
        force: { type: 'boolean', default: false },
        'out-dir': { type: 'string' },
        language: { type: 'string', default: 'Auto' },
        temperature: { type: 'string', default: '0.9' },
      },
    }).values
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

function choice(flag, raw, allowed) {
  const match = allowed.find((value) => value.toLowerCase() === raw.trim().toLowerCase())
  if (match === undefined) throw new CliError(`${flag} must be one of ${allowed.join(', ')}; got ${raw}`, EXIT.usage)
  return match
}

async function readDescription(values) {
  try {
    return await readPrompt({ prompt: values.description, 'prompt-file': values['description-file'] })
  } catch (error) {
    if (!(error instanceof CliError)) throw error
    throw new CliError('a description is required: --description "<voice>", --description -, or --description-file <path>', EXIT.usage)
  }
}

function readText(values) {
  if (values.text !== undefined && values['text-file'] !== undefined) throw new CliError('give --text or --text-file, not both', EXIT.usage)
  const text = (values['text-file'] ? readFileSync(resolve(values['text-file']), 'utf8') : (values.text ?? DEFAULT_TEXT)).trim()
  if (!text) throw new CliError('--text is empty', EXIT.usage)
  if (text.length > MAX_TEXT_CHARS) {
    throw new CliError(`--text is ${text.length} characters; a reference line should be at most ${MAX_TEXT_CHARS}`, EXIT.usage)
  }
  return text
}

async function main() {
  const values = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-voice-design', values.quiet)
  const session = await connect(values)

  // Validate everything before possibly spending minutes launching ComfyUI.
  const description = await readDescription(values)
  const text = readText(values)
  const language = choice('--language', values.language, LANGUAGES)
  const temperature = numberOption('--temperature', values.temperature, 0.1)
  if (temperature > 2) throw new CliError(`--temperature must be at most 2, got ${values.temperature}`, EXIT.usage)
  const save = values.save
  let voiceDir = null
  if (save !== undefined) {
    if (!NAME_PATTERN.test(save)) throw new CliError(`--save takes a name of lower case letters, digits, - and _; got ${save}`, EXIT.usage)
    if (values.seed === undefined) throw new CliError('--save needs --seed: the seed of the take you picked', EXIT.usage)
    if (values.takes !== undefined && values.takes !== '1') throw new CliError('--save saves one take; drop --takes', EXIT.usage)
    if (values['out-dir'] !== undefined) throw new CliError('--save writes to voices/<name>/; drop --out-dir', EXIT.usage)
    voiceDir = join(VOICES_DIR, save)
    if (existsSync(voiceDir) && !values.force) throw new CliError(`voice ${save} exists (${voiceDir}); pass --force to replace it`, EXIT.usage)
  }
  const takes = save !== undefined ? 1 : values.takes === undefined ? 4 : intOption('--takes', values.takes, 1)
  if (takes > MAX_TAKES) throw new CliError(`--takes must be at most ${MAX_TAKES}, got ${values.takes}`, EXIT.usage)
  const firstSeed = values.seed === undefined ? Math.floor(Math.random() * 2 ** 32) : intOption('--seed', values.seed, 0)
  const outDir = voiceDir ?? (values['out-dir'] ? resolve(values['out-dir']) : join(DEFAULT_OUTPUT_DIR, `comfy-voice-design-${new Date().toISOString().replace(/[:.]/g, '-')}`))

  const budgetMs =
    values.timeout === undefined
      ? Math.ceil(RENDER_BASE_SECONDS + RENDER_SECONDS_PER_CHAR * text.length) * 1000
      : intOption('--timeout', values.timeout, 1) * 1000
  const timeoutFor = (launchedNow) => (launchedNow && values.timeout === undefined ? 2 * budgetMs : budgetMs)

  const results = []
  let launched = false
  for (let i = 0; i < takes; i += 1) {
    const seed = firstSeed + i
    const outPath = join(outDir, save !== undefined ? `${save}.flac` : `take-${seed}.flac`)
    const result = await render(session, {
      prepare: async () => buildWorkflow({ description, text, language, seed, temperature }),
      timeoutFor,
      describe: `take ${i + 1}/${takes}, seed ${seed}`,
      outPath,
      output: { key: 'audio', kind: 'audio', isValid: isFlac, format: 'flac audio' },
    })
    launched ||= result.launched
    results.push({ seed, path: result.path, duration: flacSeconds(result.path), seconds: result.seconds })
  }

  const extra = {}
  if (voiceDir) {
    // Exactly what the clip says: comfy-tts clones far better with its transcript.
    writeFileSync(join(voiceDir, 'text.txt'), `${text}\n`)
    writeFileSync(join(voiceDir, 'description.txt'), `${description}\n`)
    extra.voice = voiceDir
    extra.transcript = join(voiceDir, 'text.txt')
    log(`saved voice ${save}: clone it with --voice ${results[0].path} --voice-text-file ${extra.transcript}`)
  } else {
    mkdirSync(outDir, { recursive: true })
    writeFileSync(join(outDir, 'text.txt'), `${text}\n`)
    writeFileSync(join(outDir, 'description.txt'), `${description}\n`)
  }
  finish({ ok: true, takes: results, ...extra, description, text, launched }, EXIT.ok)
}

runCli(main)
