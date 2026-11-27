#!/usr/bin/env node
/**
 * comfy-cutout — remove the background from an existing image with the local ComfyUI (BiRefNet)
 * and write an RGBA PNG, for agents: same io contract and auto-launch as comfy-image.
 *
 * It is the --transparent branch of comfy-image run on its own. The background-removal nodes are
 * lifted out of comfy-zimage.json rather than written again here, with a LoadImage standing in
 * for the freshly rendered image, so a change to that workflow's cutout changes this tool too.
 * That makes it the way to cut out a comfy-edit result, or to redo a cutout without re-rendering.
 *
 * Usage: node comfy-cutout.mjs --image pose.png --out pose-cutout.png
 * Run with --help for every option.
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, statSync } from 'node:fs'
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
  render,
  renderTimeout,
  runCli,
  timestampedPng,
} from './comfy-common.mjs'

const here = dirname(fileURLToPath(import.meta.url))

const DEFAULT_WORKFLOW = join(here, 'comfy-zimage.json')
const DEFAULT_OUTPUT_DIR = join(here, 'output')
const UPLOAD_SUBFOLDER = 'comfy-helper'
const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp'])
/** Where the cutout branch ends, and the node whose image it cuts out in the source workflow. */
const CUTOUT_END = 'JoinImageWithAlpha'
const RENDERED_IMAGE = 'VAEDecode'
/** BiRefNet works at a fixed internal size, so the budget does not grow with the image. */
const CUTOUT_SECONDS = 60

const HELP = `comfy-cutout — remove the background from an image with the local ComfyUI (BiRefNet)
and write an RGBA PNG with a transparent background.

Usage:
  node comfy-cutout.mjs --image <file> [--out <file.png>] [options]
  node comfy-cutout.mjs --check     # is ComfyUI up? never launches
  node comfy-cutout.mjs --start     # make sure ComfyUI is up, then exit

Works best on one subject against a plain, contrasting background. The output has the input's
size. Any transparency the input already has is ignored.

Options:
  --image <path>      The image to cut out (png/jpg/webp/bmp).
  --out <path>        Where to write the PNG. Default output/comfy-cutout-<timestamp>.png
                      next to this script. It may be the input path, to cut out in place.
  --workflow <p>      API-format workflow JSON to take the background-removal nodes from.
                      Default comfy-zimage.json next to this script.
  --timeout <s>       Budget per attempt. Default ${CUTOUT_SECONDS}s, doubled right after a launch.
${COMMON_OPTIONS_HELP}

Output (stdout, one JSON line):
  success: {"ok":true,"path":"<absolute png path>","image":"<absolute input path>",
            "promptId":"...","seconds":3.2,"launched":false,"attempts":1}
  failure: {"ok":false,"error":"<message>","code":<exit code>}

Exit codes: 0 ok, 1 cutout failed, 2 bad arguments, 3 ComfyUI unreachable.`

// --- workflow -----------------------------------------------------------------

/**
 * The cutout branch of `source` (everything JoinImageWithAlpha depends on, up to but not including
 * the rendered image), fed by a LoadImage of `imageName` and saved.
 */
function buildWorkflow(source, imageName) {
  const idOf = (classType) => Object.keys(source).find((id) => source[id]?.class_type === classType)
  const end = idOf(CUTOUT_END)
  const rendered = idOf(RENDERED_IMAGE)
  if (!end || !rendered) {
    throw new CliError(`workflow has no ${end ? RENDERED_IMAGE : CUTOUT_END} node — no background-removal branch to reuse`, EXIT.usage)
  }

  const graph = { load: { class_type: 'LoadImage', inputs: { image: imageName } } }
  const visit = (id) => {
    if (graph[id] || id === rendered || !source[id]) return
    const inputs = {}
    for (const [name, value] of Object.entries(source[id].inputs ?? {})) {
      const isLink = Array.isArray(value) && typeof value[0] === 'string'
      if (isLink && value[0] === rendered) inputs[name] = ['load', 0]
      else inputs[name] = value
      if (isLink) visit(value[0])
    }
    graph[id] = { class_type: source[id].class_type, inputs }
  }
  visit(end)
  graph.save = { class_type: 'SaveImage', inputs: { filename_prefix: 'comfy-cutout', images: [end, 0] } }
  return graph
}

// --- main ---------------------------------------------------------------------

function parseCli() {
  try {
    return parseArgs({
      allowPositionals: false,
      options: {
        ...COMMON_OPTIONS,
        image: { type: 'string' },
        out: { type: 'string' },
        workflow: { type: 'string' },
      },
    }).values
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

async function main() {
  const values = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-cutout', values.quiet)
  const session = await connect(values)

  // Validate everything before possibly spending minutes launching ComfyUI.
  if (!values.image) throw new CliError('--image <file> is required', EXIT.usage)
  const imagePath = resolve(values.image)
  if (!existsSync(imagePath) || !statSync(imagePath).isFile()) throw new CliError(`image not found: ${imagePath}`, EXIT.usage)
  const extension = extname(imagePath).toLowerCase()
  if (!IMAGE_EXTENSIONS.has(extension)) throw new CliError(`image must be png/jpg/webp/bmp: ${imagePath}`, EXIT.usage)
  const workflowPath = values.workflow ? resolve(values.workflow) : DEFAULT_WORKFLOW
  if (!existsSync(workflowPath)) throw new CliError(`workflow not found: ${workflowPath}`, EXIT.usage)
  const source = JSON.parse(readFileSync(workflowPath, 'utf8'))
  buildWorkflow(source, 'check') // fail on a workflow without the branch before uploading
  const outPath = values.out ? resolve(values.out) : timestampedPng(DEFAULT_OUTPUT_DIR, 'comfy-cutout')

  // Named by content, so the same image uploads to the same file however often it is sent.
  const hash = createHash('sha256').update(readFileSync(imagePath)).digest('hex').slice(0, 16)
  const result = await render(session, {
    // Uploaded on every attempt; the content-hash name makes a repeat upload harmless.
    prepare: async (client) =>
      buildWorkflow(source, await client.uploadImage(imagePath, { subfolder: UPLOAD_SUBFOLDER, name: `${hash}${extension}` })),
    timeoutFor: renderTimeout(values.timeout, CUTOUT_SECONDS, 0),
    describe: imagePath,
    outPath,
  })
  finish({ ok: true, path: result.path, image: imagePath, ...result }, EXIT.ok)
}

runCli(main)
