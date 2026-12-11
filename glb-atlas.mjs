/**
 * glb-atlas — merge a GLB's materials into one, so tools that read only the first material
 * (ComfyUI's Get 3D Components) see every part's colours. Tripo splits models into dozens of
 * parts, each with its own textures.
 *
 * Every material gets one cell of a grid atlas: its base colour texture (or its flat colour),
 * and its metallic / roughness texture (or its flat factors), resized to the cell. Each
 * primitive's UVs are squeezed into its material's cell, one texel in from the edge so bilinear
 * sampling does not bleed from the neighbours. UVs outside 0..1 (tiling) are wrapped first.
 * Normal maps, emissive and other material extensions are dropped: the atlas is meant as a
 * source to re-bake from, and the normal map is re-baked from geometry anyway.
 *
 * Image work is done by ImageMagick 7 (`magick` on PATH). Atlases are JPEG, quality 92.
 */
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { parseGlb, rebuildGlb } from './glb-unpack.mjs'

const FLOAT = 5126
const UV_READERS = {
  5126: [4, (v, o) => v.getFloat32(o, true)],
  5121: [1, (v, o) => v.getUint8(o) / 255],
  5123: [2, (v, o) => v.getUint16(o, true) / 65535],
}
const IMAGE_EXTENSIONS = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp' }
/** Extensions that only describe materials or textures; they go with the old materials. */
const MATERIAL_EXTENSION = /^(KHR_materials_|KHR_texture_|EXT_texture_|MSFT_texture_)/

const toSrgb = (linear) => Math.round(255 * Math.min(1, Math.max(0, linear)) ** (1 / 2.2))
const toByte = (value) => Math.round(255 * Math.min(1, Math.max(0, value)))
const isWhite = (rgb) => rgb.every((c) => c >= 254)

/** Distinct material slots used by triangle primitives, in first-use order (-1: no material). */
function usedMaterials(json) {
  const used = []
  for (const mesh of json.meshes ?? []) {
    for (const primitive of mesh.primitives ?? []) {
      if ((primitive.mode ?? 4) !== 4) continue
      const material = primitive.material ?? -1
      if (!used.includes(material)) used.push(material)
    }
  }
  return used
}

/** How many distinct materials the triangle meshes use. */
export function materialCount(bytes) {
  return usedMaterials(parseGlb(bytes).json).length
}

/**
 * The GLB with all materials merged into one atlas material, or null when it uses one or none.
 * `cell` is the largest cell size in pixels; the atlas stays within `maxAtlas` on a side.
 */
export function atlasGlb(bytes, { cell: maxCell = 1024, maxAtlas = 8192 } = {}) {
  const { json, bin } = parseGlb(bytes)
  const materials = usedMaterials(json)
  if (materials.length <= 1) return null

  const columns = Math.ceil(Math.sqrt(materials.length))
  const rows = Math.ceil(materials.length / columns)
  const cell = Math.min(maxCell, Math.floor(maxAtlas / Math.max(columns, rows)))
  const work = mkdtempSync(join(tmpdir(), 'glb-atlas-'))
  try {
    const viewBytes = (index) => {
      const view = json.bufferViews[index]
      const start = view.byteOffset ?? 0
      if (view.buffer !== 0 || json.buffers[0].uri !== undefined || !bin) throw new Error('only GLBs with embedded data are supported')
      return bin.subarray(start, start + view.byteLength)
    }
    const views = json.bufferViews.map((_, index) => viewBytes(index))

    // Each texture written out once, for ImageMagick to read.
    const files = new Map()
    const textureFile = (textureIndex) => {
      if (files.has(textureIndex)) return files.get(textureIndex)
      const texture = json.textures[textureIndex]
      const image = json.images[texture.source]
      let data
      let mimeType = image.mimeType
      if (image.bufferView !== undefined) data = views[image.bufferView]
      else if (image.uri?.startsWith('data:')) {
        mimeType = image.uri.slice(5, image.uri.indexOf(';'))
        data = Buffer.from(image.uri.slice(image.uri.indexOf(',') + 1), 'base64')
      } else throw new Error(`texture ${textureIndex} is an external file; only embedded images are supported`)
      const extension = IMAGE_EXTENSIONS[mimeType]
      if (!extension) throw new Error(`texture ${textureIndex} is ${mimeType}; only png, jpeg and webp can be atlased`)
      const path = join(work, `texture-${textureIndex}.${extension}`)
      writeFileSync(path, data)
      files.set(textureIndex, path)
      return path
    }

    /** One atlas: per material slot, a texture (tinted by `tint`) or a flat colour. */
    const buildAtlas = (name, cellOf) => {
      const args = ['-size', `${columns * cell}x${rows * cell}`, 'xc:black']
      materials.forEach((_, slot) => {
        const { texture, color } = cellOf(slot)
        const x = (slot % columns) * cell
        const y = Math.floor(slot / columns) * cell
        const rgb = `rgb(${color.join(',')})`
        if (texture === undefined) args.push('(', '-size', `${cell}x${cell}`, `xc:${rgb}`, ')')
        else if (isWhite(color)) args.push('(', textureFile(texture), '-alpha', 'off', '-resize', `${cell}x${cell}!`, ')')
        else {
          args.push('(', textureFile(texture), '-alpha', 'off', '-resize', `${cell}x${cell}!`)
          args.push('(', '+clone', '-fill', rgb, '-colorize', '100', ')', '-compose', 'Multiply', '-composite', ')')
        }
        args.push('-compose', 'Over', '-geometry', `+${x}+${y}`, '-composite')
      })
      const out = join(work, `${name}.jpg`)
      args.push('-quality', '92', out)
      try {
        execFileSync('magick', args, { stdio: ['ignore', 'ignore', 'pipe'] })
      } catch (error) {
        if (error.code === 'ENOENT') throw new Error('ImageMagick 7 (magick) is needed to merge materials and is not on PATH')
        throw new Error(`ImageMagick failed building the ${name} atlas: ${String(error.stderr ?? error.message).trim().slice(0, 300)}`)
      }
      return readFileSync(out)
    }

    const material = (slot) => (materials[slot] >= 0 ? json.materials[materials[slot]] : {})
    const baseColor = buildAtlas('base-color', (slot) => {
      const pbr = material(slot).pbrMetallicRoughness ?? {}
      const factor = pbr.baseColorFactor ?? [1, 1, 1, 1]
      return { texture: pbr.baseColorTexture?.index, color: factor.slice(0, 3).map(toSrgb) }
    })
    // glTF packs roughness in green and metallic in blue; both are linear data.
    const metallicRoughness = buildAtlas('metallic-roughness', (slot) => {
      const pbr = material(slot).pbrMetallicRoughness ?? {}
      const color = [255, toByte(pbr.roughnessFactor ?? 1), toByte(pbr.metallicFactor ?? 1)]
      return { texture: pbr.metallicRoughnessTexture?.index, color: pbr.metallicRoughnessTexture ? color : [0, color[1], color[2]] }
    })

    // Squeeze each primitive's UVs into its material's cell.
    const inset = 1 / cell
    for (const mesh of json.meshes ?? []) {
      for (const primitive of mesh.primitives ?? []) {
        if ((primitive.mode ?? 4) !== 4) {
          primitive.material = 0
          continue
        }
        const slot = materials.indexOf(primitive.material ?? -1)
        const pbr = material(slot).pbrMetallicRoughness ?? {}
        const set = pbr.baseColorTexture?.texCoord ?? 0
        const column = slot % columns
        const row = Math.floor(slot / columns)
        const count = json.accessors[primitive.attributes.POSITION].count
        const uvs = new Float32Array(count * 2)
        const source = primitive.attributes[`TEXCOORD_${set}`]
        if (source !== undefined) {
          const accessor = json.accessors[source]
          const reader = UV_READERS[accessor.componentType]
          if (!reader || accessor.sparse) throw new Error(`unsupported UV accessor ${source}`)
          const [size, read] = reader
          const viewJson = json.bufferViews[accessor.bufferView]
          const stride = viewJson.byteStride || size * 2
          const data = views[accessor.bufferView]
          const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
          for (let i = 0; i < count; i++) {
            for (let c = 0; c < 2; c++) {
              let value = read(view, (accessor.byteOffset ?? 0) + i * stride + c * size)
              if (value < 0 || value > 1) value -= Math.floor(value)
              uvs[i * 2 + c] = value
            }
          }
        } else uvs.fill(0.5) // flat colour: any point in the cell will do
        for (let i = 0; i < count; i++) {
          uvs[i * 2] = (column + inset + uvs[i * 2] * (1 - 2 * inset)) / columns
          uvs[i * 2 + 1] = (row + inset + uvs[i * 2 + 1] * (1 - 2 * inset)) / rows
        }
        views.push(new Uint8Array(uvs.buffer))
        json.bufferViews.push({ buffer: 0, byteLength: uvs.byteLength })
        json.accessors.push({ bufferView: json.bufferViews.length - 1, componentType: FLOAT, count, type: 'VEC2' })
        for (const name of Object.keys(primitive.attributes)) if (name.startsWith('TEXCOORD_')) delete primitive.attributes[name]
        primitive.attributes.TEXCOORD_0 = json.accessors.length - 1
        primitive.material = 0
      }
    }

    // One material, two images.
    const addImage = (data) => {
      views.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
      json.bufferViews.push({ buffer: 0, byteLength: data.length })
      return { bufferView: json.bufferViews.length - 1, mimeType: 'image/jpeg' }
    }
    json.images = [addImage(baseColor), addImage(metallicRoughness)]
    json.textures = [{ source: 0 }, { source: 1 }]
    delete json.samplers
    json.materials = [
      {
        name: 'atlas',
        pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicRoughnessTexture: { index: 1 } },
        doubleSided: materials.some((slot) => slot >= 0 && json.materials[slot].doubleSided),
      },
    ]
    for (const key of ['extensionsUsed', 'extensionsRequired']) {
      if (!json[key]) continue
      json[key] = json[key].filter((name) => !MATERIAL_EXTENSION.test(name))
      if (!json[key].length) delete json[key]
    }
    return { bytes: rebuildGlb(json, views), materials: materials.length, cell, columns, rows }
  } finally {
    rmSync(work, { recursive: true, force: true })
  }
}
