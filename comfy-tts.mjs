#!/usr/bin/env node
/**
 * comfy-tts — speak a text in a cloned voice with the local ComfyUI (Qwen3-TTS 1.7B Base, through
 * the flybirdxx/ComfyUI-Qwen-TTS node pack), for agents: same io contract and auto-launch as
 * comfy-image.
 *
 * The graph is LoadAudio (the reference voice, uploaded under input/comfy-tts/ by content hash)
 * -> FB_Qwen3TTSVoiceClone -> a save node. With the reference clip's transcript the model clones
 * in-context (ICL), which copies the voice far better; without it only a speaker embedding of the
 * clip is used (x_vector_only), which keeps the timbre loosely and loses the delivery.
 *
 * Setup in ComfyUI: custom_nodes/ComfyUI-Qwen-TTS; models/qwen-tts/Qwen3-TTS-Tokenizer-12Hz and
 * Qwen3-TTS-12Hz-1.7B-Base (the 0.6B Base is fetched by the node on first use); Python packages
 * librosa, soundfile, accelerate, tiktoken and sox. Do not pip install the pack's requirements.txt:
 * it would replace the ROCm torch/torchaudio.
 *
 * Usage: node comfy-tts.mjs --voice ref.wav --voice-text "what ref.wav says" --text "new line" [options]
 * Run with --help for every option.
 */
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, statSync, unlinkSync } from 'node:fs'
import { dirname, extname, join, resolve } from 'node:path'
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
  timestampedFile,
} from './comfy-common.mjs'

const here = dirname(fileURLToPath(import.meta.url))

const DEFAULT_OUTPUT_DIR = join(here, 'output')
const UPLOAD_SUBFOLDER = 'comfy-tts'
const AUDIO_EXTENSIONS = new Set(['.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a', '.aac', '.webm'])
const MODELS = ['1.7B', '0.6B']
/** The node's language choices; `auto` lets the model guess from the text. */
const LANGUAGES = ['Auto', 'English', 'Chinese', 'Japanese', 'Korean', 'French', 'German', 'Spanish', 'Portuguese', 'Russian', 'Italian']

const startsWith = (bytes, text) => bytes.subarray(0, text.length).toString('latin1') === text
/**
 * Save node, its quality choices, and how to recognise the file it writes (as in comfy-music).
 * ComfyUI has no Ogg Vorbis save node (its opus is Ogg Opus, which Godot does not play), so ogg
 * renders flac and ffmpeg encodes that; its qualities are libvorbis -q:a levels.
 */
const FORMATS = {
  ogg: {
    node: 'SaveAudio',
    qualities: ['3', '4', '5', '6', '7', '8'],
    quality: '5',
    isValid: (bytes) => startsWith(bytes, 'fLaC'),
    vorbis: true,
  },
  flac:{ node: 'SaveAudio', qualities: [], quality: null, isValid: (bytes) => startsWith(bytes, 'fLaC') },
  mp3: {
    node: 'SaveAudioMP3',
    qualities: ['V0', '128k', '320k'],
    quality: 'V0',
    isValid: (bytes) => startsWith(bytes, 'ID3') || (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0),
  },
  opus: {
    node: 'SaveAudioOpus',
    qualities: ['64k', '96k', '128k', '192k', '320k'],
    quality: '128k',
    isValid: (bytes) => startsWith(bytes, 'OggS'),
  },
}

/**
 * The codec runs at 12 tokens per second of audio and speech runs ~15 characters a second, so the
 * token cap allows twice the expected length (a runaway generation stops there instead of
 * rambling for minutes). The node allows at most 4096 tokens, ~5.5 minutes of audio.
 */
const TOKENS_PER_SECOND = 12
const CHARS_PER_SECOND = 15
const MIN_TOKENS = 512
const MAX_TOKENS = 4096
const MAX_TEXT_CHARS = 3000
const maxTokensFor = (text) =>
  Math.min(MAX_TOKENS, Math.max(MIN_TOKENS, Math.ceil(((2 * text.length) / CHARS_PER_SECOND) * TOKENS_PER_SECOND)))

/**
 * Render budget: generation runs ~4.7x slower than real time on an RX 7900 (gfx1100), measured
 * warm: a 150-character line (9s of audio) ~42s. Doubled right after a launch while the model loads.
 */
const RENDER_BASE_SECONDS = 60
const RENDER_SECONDS_PER_CHAR = 0.6

const HELP = `comfy-tts — speak a text in a voice cloned from a short reference clip, with the local
ComfyUI (Qwen3-TTS 1.7B Base, Apache 2.0).

Usage:
  node comfy-tts.mjs --voice <clip> --voice-text "<what the clip says>" --text "<line>" [options]
  node comfy-tts.mjs --check     # is ComfyUI up? never launches
  node comfy-tts.mjs --start     # make sure ComfyUI is up, then exit

The reference clip: one speaker, 5-15 seconds, clean (no music, no room echo), delivered the way
the new line should sound. Give its exact transcript with --voice-text: the clone is much closer
with it. Generation runs ~5x slower than real time; split long texts into paragraphs.

Options:
  --text <text>       What to say. "-" reads it from stdin. At most ${MAX_TEXT_CHARS} characters.
  --text-file <p>     Read the text from a UTF-8 text file.
  --voice <path>      Reference clip to clone (wav, flac, mp3, ogg, opus, m4a, ...). Required.
  --voice-text <t>    Exact transcript of the reference clip. Strongly recommended; without it only
                      the timbre is kept, loosely.
  --voice-text-file <p>  Read the transcript from a UTF-8 text file.
  --language <name>   ${LANGUAGES.join(', ')}. Default Auto.
  --format <f>        ogg (Ogg Vorbis, default; what Godot plays), flac, mp3 or opus (Ogg Opus).
                      ogg needs ffmpeg on PATH.
  --quality <q>       ogg: Vorbis -q:a ${FORMATS.ogg.qualities.join(', ')} (default ${FORMATS.ogg.quality}); mp3: ${FORMATS.mp3.qualities.join(', ')}
                      (default ${FORMATS.mp3.quality}); opus: ${FORMATS.opus.qualities.join(', ')} (default ${FORMATS.opus.quality});
                      flac is lossless and takes none.
  --out <path>        Where to write the file. Default output/comfy-tts-<timestamp>.<format>
                      next to this script.
  --seed <n>          Fixed seed for a reproducible take. Default random; try a few for the best.
  --temperature <t>   Sampling temperature, 0.1-2. Default 0.9; lower is steadier, higher livelier.
  --model <size>      ${MODELS.join(' or ')}. Default ${MODELS[0]}; 0.6B is faster and plainer.
  --timeout <s>       Render budget per attempt. Default ${RENDER_BASE_SECONDS}s + ${RENDER_SECONDS_PER_CHAR}s per character, doubled right
                      after a launch.
${COMMON_OPTIONS_HELP}

Output (stdout, one JSON line):
  success: {"ok":true,"path":"<absolute audio path>","format":"ogg","voice":"<clip>",
            "cloning":"transcript","language":"Auto","model":"1.7B","seed":123,"text":"...",
            "promptId":"...","seconds":42.1,"launched":false,"attempts":1}
  failure: {"ok":false,"error":"<message>","code":<exit code>}

Exit codes: 0 ok, 1 render failed, 2 bad arguments, 3 ComfyUI unreachable.`

// --- workflow -----------------------------------------------------------------

function buildWorkflow({ voiceFile, voiceText, text, language, model, seed, temperature, format, quality }) {
  const save = { filename_prefix: 'audio/comfy-tts', audio: ['tts', 0] }
  if (quality !== null && !FORMATS[format].vorbis) save.quality = quality
  return {
    voice: { class_type: 'LoadAudio', inputs: { audio: voiceFile } },
    tts: {
      class_type: 'FB_Qwen3TTSVoiceClone',
      inputs: {
        target_text: text,
        model_choice: model,
        device: 'auto',
        precision: 'bf16',
        language,
        ref_audio: ['voice', 0],
        ref_text: voiceText,
        seed,
        max_new_tokens: maxTokensFor(text),
        top_p: 1.0,
        top_k: 50,
        temperature,
        repetition_penalty: 1.05,
        x_vector_only: !voiceText,
        instruct: '',
        // sdpa: flash_attn does not build for Windows ROCm, and eager is slower.
        attention: 'sdpa',
        unload_model_after_generate: false,
        custom_model_path: '',
      },
    },
    save: { class_type: FORMATS[format].node, inputs: save },
  }
}

// --- main ---------------------------------------------------------------------

function parseCli() {
  try {
    return parseArgs({
      allowPositionals: false,
      options: {
        ...COMMON_OPTIONS,
        text: { type: 'string' },
        'text-file': { type: 'string' },
        voice: { type: 'string' },
        'voice-text': { type: 'string' },
        'voice-text-file': { type: 'string' },
        language: { type: 'string', default: 'Auto' },
        format: { type: 'string', default: 'ogg' },
        quality: { type: 'string' },
        out: { type: 'string' },
        seed: { type: 'string' },
        temperature: { type: 'string', default: '0.9' },
        model: { type: 'string', default: MODELS[0] },
      },
    }).values
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

/** The allowed value matching `raw` case-insensitively. */
function choice(flag, raw, allowed) {
  const match = allowed.find((value) => value.toLowerCase() === raw.trim().toLowerCase())
  if (match === undefined) throw new CliError(`${flag} must be one of ${allowed.join(', ')}; got ${raw}`, EXIT.usage)
  return match
}

function requireFfmpeg() {
  try {
    execFileSync('ffmpeg', ['-hide_banner', '-version'], { stdio: 'ignore', windowsHide: true })
  } catch {
    throw new CliError('--format ogg needs ffmpeg on PATH (or pick flac, mp3 or opus)', EXIT.usage)
  }
}

/** Encodes the rendered flac to Ogg Vorbis at `outPath` and removes the flac. */
function encodeVorbis(flacPath, outPath, quality) {
  try {
    execFileSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-i', flacPath, '-c:a', 'libvorbis', '-q:a', quality, outPath], {
      stdio: ['ignore', 'ignore', 'pipe'],
      windowsHide: true,
    })
  } catch (error) {
    throw new CliError(`ffmpeg could not encode ${flacPath} to ogg: ${String(error.stderr ?? error.message).trim()}`, EXIT.failed)
  }
  if (!startsWith(readFileSync(outPath), 'OggS')) throw new CliError(`${outPath} is not ogg audio`, EXIT.failed)
  unlinkSync(flacPath)
  log(`encoded ${outPath} (Vorbis q${quality})`)
}

/** The text to speak, from --text, --text - (stdin) or --text-file. */
async function readText(values) {
  try {
    return await readPrompt({ prompt: values.text, 'prompt-file': values['text-file'] })
  } catch (error) {
    if (!(error instanceof CliError)) throw error
    throw new CliError('a text is required: --text "<line>", --text -, or --text-file <path>', EXIT.usage)
  }
}

async function main() {
  const values = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-tts', values.quiet)
  const session = await connect(values)

  // Validate everything before possibly spending minutes launching ComfyUI.
  const text = await readText(values)
  if (text.length > MAX_TEXT_CHARS) {
    throw new CliError(`--text is ${text.length} characters; at most ${MAX_TEXT_CHARS} per take — split it`, EXIT.usage)
  }
  if (!values.voice) throw new CliError('--voice <clip> is required: the reference voice to clone', EXIT.usage)
  const voicePath = resolve(values.voice)
  if (!existsSync(voicePath) || !statSync(voicePath).isFile()) throw new CliError(`voice clip not found: ${voicePath}`, EXIT.usage)
  const extension = extname(voicePath).toLowerCase()
  if (!AUDIO_EXTENSIONS.has(extension)) {
    throw new CliError(`voice clip must be ${[...AUDIO_EXTENSIONS].join('/')}: ${voicePath}`, EXIT.usage)
  }
  if (values['voice-text'] !== undefined && values['voice-text-file'] !== undefined) {
    throw new CliError('give --voice-text or --voice-text-file, not both', EXIT.usage)
  }
  const voiceText = (
    values['voice-text-file'] ? readFileSync(resolve(values['voice-text-file']), 'utf8') : (values['voice-text'] ?? '')
  ).trim()
  const language = choice('--language', values.language, LANGUAGES)
  const model = choice('--model', values.model, MODELS)
  const format = choice('--format', values.format, Object.keys(FORMATS))
  const { qualities, quality: defaultQuality, isValid } = FORMATS[format]
  if (values.quality !== undefined && !qualities.length) throw new CliError(`--quality does not apply to ${format}`, EXIT.usage)
  const quality = values.quality === undefined ? defaultQuality : choice('--quality', values.quality, qualities)
  const seed = values.seed === undefined ? Math.floor(Math.random() * 2 ** 32) : intOption('--seed', values.seed, 0)
  const temperature = numberOption('--temperature', values.temperature, 0.1)
  if (temperature > 2) throw new CliError(`--temperature must be at most 2, got ${values.temperature}`, EXIT.usage)
  const outPath = values.out ? resolve(values.out) : timestampedFile(DEFAULT_OUTPUT_DIR, 'comfy-tts', format)
  const { vorbis } = FORMATS[format]
  if (vorbis) requireFfmpeg()
  // An ogg take is saved as flac first, then encoded next to it.
  const renderPath = vorbis ? `${outPath}.flac` : outPath
  if (!voiceText) log('no --voice-text: cloning from the speaker embedding only, expect a looser match')

  const budgetMs =
    values.timeout === undefined
      ? Math.ceil(RENDER_BASE_SECONDS + RENDER_SECONDS_PER_CHAR * text.length) * 1000
      : intOption('--timeout', values.timeout, 1) * 1000
  const timeoutFor = (launchedNow) => (launchedNow && values.timeout === undefined ? 2 * budgetMs : budgetMs)

  // Named by content, so the same clip uploads to the same file however often it is sent.
  const hash = createHash('sha256').update(readFileSync(voicePath)).digest('hex').slice(0, 16)
  const result = await render(session, {
    // Uploaded on every attempt; the content-hash name makes a repeat upload harmless.
    prepare: async (client) => {
      const voiceFile = await client.uploadImage(voicePath, { subfolder: UPLOAD_SUBFOLDER, name: `${hash}${extension}` })
      return buildWorkflow({ voiceFile, voiceText, text, language, model, seed, temperature, format, quality })
    },
    timeoutFor,
    describe: `${text.length} chars, ${model}, ${voiceText ? 'with transcript' : 'embedding only'}, seed ${seed}`,
    outPath: renderPath,
    output: { key: 'audio', kind: 'audio', isValid, format: vorbis ? 'flac audio' : `${format} audio` },
  })
  if (vorbis) encodeVorbis(renderPath, outPath, quality)
  finish(
    {
      ok: true,
      format,
      voice: voicePath,
      cloning: voiceText ? 'transcript' : 'embedding',
      language,
      model,
      seed,
      text,
      ...result,
      path: outPath, // after the spread: result.path is the intermediate flac of an ogg take
    },
    EXIT.ok,
  )
}

runCli(main)
