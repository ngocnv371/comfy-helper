#!/usr/bin/env node
/**
 * comfy-decimate — cut a GLB down to a target triangle count with the local ComfyUI, for agents:
 * same io contract and auto-launch as the other comfy-* tools.
 *
 * ComfyUI's Decimate Mesh keeps only positions and faces, so the textures cannot simply ride
 * along. The low-poly is UV-unwrapped afresh and its textures re-baked from the original:
 *   - base colour, metallic and roughness: the original is rendered (unlit) from 20 cameras
 *     around it and the renders projected onto the new UV layout (Bake Texture From Views).
 *     Texels no camera sees take colour grown from the seen surface.
 *   - normal map: baked from the original's geometry, so detail lost to decimation still shades.
 *   - ambient occlusion: baked from the original's geometry (skip with --no-ao).
 * A model with no base colour texture (or vertex colours) keeps only its decimated geometry,
 * with smooth normals and no UVs.
 *
 * ComfyUI's glTF loader refuses meshopt compression and mesh quantization (what Tripo and
 * gltfpack write), so such GLBs are unpacked here first (glb-unpack.mjs). Draco is not handled.
 * ComfyUI merges every mesh into one and keeps only the first material, so a model with several
 * materials (Tripo splits models into dozens of parts) has them merged into one atlas first
 * (glb-atlas.mjs, using ImageMagick).
 *
 * Usage: node comfy-decimate.mjs --model robot.glb [--faces 12000] [--texture 1024] [options]
 * Run with --help for every option.
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { basename, dirname, extname, join, resolve } from 'node:path'
import { tmpdir } from 'node:os'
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
  render,
  runCli,
  timestampedFile,
} from './comfy-common.mjs'
import { atlasGlb } from './glb-atlas.mjs'
import { parseGlb, unpackGlb } from './glb-unpack.mjs'

const here = dirname(fileURLToPath(import.meta.url))

const DEFAULT_OUTPUT_DIR = join(here, 'output')
const UPLOAD_SUBFOLDER = 'comfy-helper'
const DEFAULT_FACES = 12000
const DEFAULT_TEXTURE = 1024
const TEXTURE_SIZES = [512, 1024, 2048, 4096]
/** Size of the renders projected into the base colour; metallic / roughness use half. */
const VIEW_SIZE = 1024
/** Ambient occlusion is low-frequency; baking it above this only costs time. */
const MAX_AO_SIZE = 1024
const AO_SAMPLES = 32
/**
 * Render budget per attempt, doubled right after a launch. Measured on a 1.9M-triangle model
 * with 1024² textures: ~335s, most of it rendering views of the original (~5s per 1024² view).
 */
const RENDER_SECONDS = 1200

const HELP = `comfy-decimate — reduce a GLB to a target triangle count with the local ComfyUI, then
re-bake its textures (base colour, metallic / roughness, normal, ambient occlusion) onto the new
low-poly UV layout.

Usage:
  node comfy-decimate.mjs --model <file.glb> [--out <file.glb>] [options]
  node comfy-decimate.mjs --check     # is ComfyUI up? never launches
  node comfy-decimate.mjs --start     # make sure ComfyUI is up, then exit

Options:
  --model <path>      The source GLB. Required. Meshopt-compressed / quantized GLBs (Tripo,
                      gltfpack) are unpacked first; Draco-compressed ones are refused.
                      Several materials are merged into one texture atlas first (needs
                      ImageMagick's magick on PATH).
  --out <path>        Where to write the GLB. Default output/<name>-<faces>-<timestamp>.glb next
                      to this script.
  --faces <n>         Target triangle count. Default ${DEFAULT_FACES}. A model already at or below it is
                      still unwrapped and re-baked.
  --texture <px>      Texture bake size: ${TEXTURE_SIZES.join(', ')}. Default ${DEFAULT_TEXTURE}. Ambient occlusion
                      is capped at ${MAX_AO_SIZE}.
  --no-ao             Skip the ambient occlusion bake (saves about half a minute on a
                      2M-triangle model).
  --timeout <s>       Render budget per attempt. Default ${RENDER_SECONDS}, doubled right after a launch.
${COMMON_OPTIONS_HELP}

Output (stdout, one JSON line):
  success: {"ok":true,"path":"<absolute glb path>","bytes":1234567,"triangles":11986,
            "sourceTriangles":1897668,"textures":[{"mimeType":"image/png","bytes":123456}],
            "faces":12000,"texture":1024,"ao":true,"baked":true,"unpacked":true,
            "mergedMaterials":32,
            "model":"<abs path>","promptId":"...","seconds":240.1,"launched":false,"attempts":1}
  "baked" is false when the source had no colour to carry over (geometry only).
  failure: {"ok":false,"error":"<message>","code":<exit code>}

Exit codes: 0 ok, 1 render failed, 2 bad arguments, 3 ComfyUI unreachable.`

// --- GLB --------------------------------------------------------------------------

/** Triangles, embedded images and what the first material carries; null if unreadable. */
function describeGlb(bytes) {
  try {
    const { json } = parseGlb(bytes)
    let triangles = 0
    let vertexColors = false
    for (const mesh of json.meshes ?? []) {
      for (const primitive of mesh.primitives ?? []) {
        if ((primitive.mode ?? 4) !== 4) continue
        triangles += Math.floor(json.accessors[primitive.indices ?? primitive.attributes.POSITION].count / 3)
        vertexColors ||= primitive.attributes.COLOR_0 !== undefined
      }
    }
    const material = json.materials?.[0]
    const textures = (json.images ?? []).map((image) => ({
      mimeType: image.mimeType ?? null,
      bytes: json.bufferViews?.[image.bufferView]?.byteLength ?? null,
    }))
    return {
      triangles,
      textures,
      materials: json.materials?.length ?? 0,
      baseColor: material?.pbrMetallicRoughness?.baseColorTexture !== undefined,
      metallicRoughness: material?.pbrMetallicRoughness?.metallicRoughnessTexture !== undefined,
      vertexColors,
      draco: (json.extensionsUsed ?? []).includes('KHR_draco_mesh_compression'),
    }
  } catch {
    return null
  }
}

/**
 * The GLB to upload, named by content so repeats reuse the upload: unpacked when compressed, and
 * with its materials merged into one atlas when it has several.
 */
function readModel(raw) {
  if (!raw) throw new CliError('a model is required: --model <file.glb>', EXIT.usage)
  const path = resolve(raw)
  if (!existsSync(path) || !statSync(path).isFile()) throw new CliError(`model not found: ${path}`, EXIT.usage)
  if (extname(path).toLowerCase() !== '.glb') throw new CliError(`model must be a .glb: ${path}`, EXIT.usage)
  const original = readFileSync(path)
  if (original.subarray(0, 18).toString('latin1') === 'Kaydara FBX Binary') {
    throw new CliError(`${path} is an FBX file named .glb; convert it to GLB first (e.g. Blender)`, EXIT.usage)
  }
  const info = describeGlb(original)
  if (!info) throw new CliError(`not a readable GLB: ${path}`, EXIT.usage)
  if (info.draco) throw new CliError(`Draco-compressed GLBs are not supported: ${path}`, EXIT.usage)
  if (!info.triangles) throw new CliError(`the GLB has no triangle meshes: ${path}`, EXIT.usage)
  let bytes = original
  let unpacked = false
  try {
    const result = unpackGlb(original)
    if (result) {
      bytes = result
      unpacked = true
    }
  } catch (error) {
    throw new CliError(`cannot unpack ${path}: ${error.message}`, EXIT.usage)
  }
  let atlas = null
  try {
    atlas = atlasGlb(bytes)
  } catch (error) {
    throw new CliError(`cannot merge the materials of ${path}: ${error.message}`, EXIT.failed)
  }
  if (atlas) bytes = atlas.bytes
  const merged = atlas !== null || unpacked
  const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 16)
  // Upload from a file: the client posts files, and a rewritten model exists only in memory.
  const uploadPath = merged ? join(tmpdir(), `comfy-decimate-${hash}.glb`) : path
  if (merged) writeFileSync(uploadPath, bytes)
  return {
    path,
    uploadPath,
    temporary: merged,
    uploadName: `${hash}.glb`,
    info: atlas ? describeGlb(bytes) : info,
    unpacked,
    atlas,
  }
}

// --- workflow -------------------------------------------------------------------------

/**
 * The API-format graph. With `bake` the low-poly is unwrapped and every map re-baked; without,
 * only the decimated geometry (smooth normals) is saved.
 */
function buildWorkflow({ modelName, faces, texture, ao, bake, metallicRoughness }) {
  const graph = {
    load: { class_type: 'Load3DAdvanced', inputs: { model_file: modelName, viewport_state: {}, width: 64, height: 64 } },
    high: { class_type: 'Get3DComponents', inputs: { model_3d: ['load', 0] } },
    decimated: { class_type: 'DecimateMesh', inputs: { mesh: ['high', 0], target_face_count: faces, placement_mode: 'midpoint' } },
    smooth: { class_type: 'MeshSmoothNormals', inputs: { mesh: ['decimated', 0], crease_angle: 180 } },
  }
  if (!bake) {
    graph.save = { class_type: 'SaveGLB', inputs: { mesh: ['smooth', 0], filename_prefix: '3d/comfy-decimate' } }
    return graph
  }

  graph.low = {
    class_type: 'UnwrapMesh',
    inputs: { mesh: ['smooth', 0], segmenter: 'pec', resolution: texture, padding: 1, weld_distance: 0.0002 },
  }
  // Three rings of six (30° below, level, 30° above) plus straight down and up: 20 views. The
  // distance is in bounding-sphere diameters, enough for the whole model in a 35° view.
  graph.firstCamera = {
    class_type: 'CreateCameraInfo',
    inputs: {
      mode: 'orbit',
      'mode.yaw': 0,
      'mode.pitch': -30,
      'mode.distance': 1.8,
      target_x: 0,
      target_y: 0,
      target_z: 0,
      roll: 0,
      fov: 35,
      zoom: 1,
      camera_type: 'perspective',
      mesh: ['high', 0],
    },
  }
  graph.column = { class_type: 'CreateCameraOrbit', inputs: { camera_info: ['firstCamera', 0], count: 3, yaw: 0, pitch: 60, poles: 'none' } }
  graph.cameras = { class_type: 'CreateCameraOrbit', inputs: { camera_info: ['column', 0], count: 6, yaw: 360, pitch: 0, poles: 'top and bottom' } }

  /** Renders the original (its own texture, or `override`) and projects it onto the low-poly. */
  const project = (name, size, override) => {
    graph[`${name}Views`] = {
      class_type: 'RenderMesh',
      inputs: {
        mesh: ['high', 0],
        mode: override ? 'texture' : 'auto',
        width: size,
        height: size,
        background: '#000000',
        camera_info: ['cameras', 0],
        ...(override ? { texture: override } : {}),
      },
    }
    graph[name] = {
      class_type: 'BakeTextureFromViews',
      inputs: { mesh: ['low', 0], images: [`${name}Views`, 0], resolution: texture, blend_exponent: 4, fill_unseen: true, camera_info: ['cameras', 0] },
    }
    return [name, 0]
  }

  const maps = { base_color: project('baseColor', VIEW_SIZE) }
  if (metallicRoughness) {
    graph.sourceMaps = { class_type: 'MeshTextureToImage', inputs: { mesh: ['high', 0] } }
    maps.metallic = project('metallic', VIEW_SIZE / 2, ['sourceMaps', 1])
    maps.roughness = project('roughness', VIEW_SIZE / 2, ['sourceMaps', 2])
  }
  graph.normal = {
    class_type: 'BakeNormalMapFromMesh',
    inputs: { low_poly: ['low', 0], high_poly: ['high', 0], resolution: texture, cage_distance: 0.05, ignore_backfaces: true },
  }
  maps.normal_map = ['normal', 0]
  if (ao) {
    graph.occlusion = {
      class_type: 'BakeAmbientOcclusion',
      inputs: {
        low_poly: ['low', 0],
        high_poly: ['high', 0],
        resolution: Math.min(texture, MAX_AO_SIZE),
        samples: AO_SAMPLES,
        max_distance: 0.71,
        strength: 1,
        bias: 0.01,
      },
    }
    maps.occlusion = ['occlusion', 0]
  }
  graph.textured = { class_type: 'ApplyTextureToMesh', inputs: { mesh: ['low', 0], ...maps } }
  graph.final = { class_type: 'MeshSmoothNormals', inputs: { mesh: ['textured', 0], crease_angle: 180 } }
  graph.save = { class_type: 'SaveGLB', inputs: { mesh: ['final', 0], filename_prefix: '3d/comfy-decimate' } }
  return graph
}

// --- main ---------------------------------------------------------------------

function parseCli() {
  try {
    return parseArgs({
      allowPositionals: false,
      options: {
        ...COMMON_OPTIONS,
        model: { type: 'string' },
        out: { type: 'string' },
        faces: { type: 'string' },
        texture: { type: 'string' },
        'no-ao': { type: 'boolean', default: false },
      },
    }).values
  } catch (error) {
    throw new CliError(`${error.message} (see --help)`, EXIT.usage)
  }
}

const isGlb = (bytes) => bytes.length >= 20 && bytes.subarray(0, 4).toString('latin1') === 'glTF'

async function main() {
  const values = parseCli()
  if (values.help) {
    process.stdout.write(`${HELP}\n`)
    process.exit(EXIT.ok)
  }
  configureLog('comfy-decimate', values.quiet)
  const session = await connect(values)

  // Validate everything before possibly spending minutes launching ComfyUI.
  const faces = values.faces === undefined ? DEFAULT_FACES : intOption('--faces', values.faces, 100)
  const texture = values.texture === undefined ? DEFAULT_TEXTURE : intOption('--texture', values.texture, 1)
  if (!TEXTURE_SIZES.includes(texture)) throw new CliError(`--texture must be one of ${TEXTURE_SIZES.join(', ')}, got ${texture}`, EXIT.usage)
  const ao = !values['no-ao']
  const model = readModel(values.model)
  const { info } = model
  if (model.unpacked) log(`unpacked meshopt / quantized data (${info.triangles} triangles)`)
  if (model.atlas) log(`merged ${model.atlas.materials} materials into one ${model.atlas.columns}x${model.atlas.rows} atlas (${model.atlas.cell}px cells)`)
  const bake = info.baseColor || info.vertexColors
  if (!bake) log('no base colour texture or vertex colours: saving geometry only')
  const metallicRoughness = bake && info.metallicRoughness
  const outPath = values.out
    ? resolve(values.out)
    : timestampedFile(DEFAULT_OUTPUT_DIR, `${basename(model.path, extname(model.path)).replace(/[^\w-]+/g, '_')}-${faces}`, 'glb')

  const budgetMs = (values.timeout === undefined ? RENDER_SECONDS : intOption('--timeout', values.timeout, 1)) * 1000
  const timeoutFor = (launchedNow) => (launchedNow && values.timeout === undefined ? 2 * budgetMs : budgetMs)

  let result
  try {
    result = await render(session, {
      prepare: async (client) => {
        const modelName = await client.uploadImage(model.uploadPath, { subfolder: UPLOAD_SUBFOLDER, name: model.uploadName })
        return buildWorkflow({ modelName, faces, texture, ao, bake, metallicRoughness })
      },
      timeoutFor,
      describe: `${info.triangles} -> ${faces} triangles${bake ? `, ${texture}px textures${ao ? ' + AO' : ''}` : ', geometry only'}`,
      outPath,
      output: { key: '3d', kind: '3D model', isValid: isGlb, format: 'a GLB' },
    })
  } finally {
    if (model.temporary) rmSync(model.uploadPath, { force: true })
  }
  const glb = describeGlb(readFileSync(result.path))
  finish(
    {
      ok: true,
      path: result.path,
      bytes: statSync(result.path).size,
      triangles: glb?.triangles ?? null,
      sourceTriangles: info.triangles,
      textures: glb?.textures ?? null,
      faces,
      texture,
      ao: bake && ao,
      baked: bake,
      unpacked: model.unpacked,
      mergedMaterials: model.atlas?.materials ?? 0,
      model: model.path,
      ...result,
    },
    EXIT.ok,
  )
}

runCli(main)
