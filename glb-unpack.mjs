/**
 * glb-unpack — undo EXT_meshopt_compression and KHR_mesh_quantization in a GLB, without any
 * dependencies, so ComfyUI's glTF loader (which refuses both) can read it. Tripo, gltfpack and
 * other exporters write these by default.
 *
 * Decodes every meshopt-compressed bufferView (vertex codec version 0, index codec versions 0
 * and 1, index sequences, and the octahedral, quaternion and exponential filters) into plain
 * bytes, then turns quantized mesh attributes (int8/int16, normalized or not) into float32. The
 * result is one uncompressed GLB with a single BIN buffer. Draco is not handled.
 *
 * Follows the EXT_meshopt_compression spec (KhronosGroup/glTF, Vendor extensions) and
 * meshoptimizer's reference decoder.
 */

const GLB_MAGIC = 0x46546c67 // 'glTF'
const CHUNK_JSON = 0x4e4f534a
const CHUNK_BIN = 0x004e4942
const MESHOPT = 'EXT_meshopt_compression'
const QUANTIZATION = 'KHR_mesh_quantization'
const FLOAT = 5126

// --- GLB container --------------------------------------------------------------

export function parseGlb(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length < 20 || view.getUint32(0, true) !== GLB_MAGIC) throw new Error('not a GLB file')
  let json = null
  let bin = null
  for (let offset = 12; offset + 8 <= bytes.length; ) {
    const length = view.getUint32(offset, true)
    const type = view.getUint32(offset + 4, true)
    const data = bytes.subarray(offset + 8, offset + 8 + length)
    if (type === CHUNK_JSON && !json) json = JSON.parse(Buffer.from(data).toString('utf8'))
    else if (type === CHUNK_BIN && !bin) bin = data
    offset += 8 + length
  }
  if (!json) throw new Error('GLB has no JSON chunk')
  return { json, bin }
}

function writeGlb(json, bin) {
  const pad = (buffer, fill) => {
    const extra = (4 - (buffer.length % 4)) % 4
    return extra ? Buffer.concat([buffer, Buffer.alloc(extra, fill)]) : buffer
  }
  const jsonChunk = pad(Buffer.from(JSON.stringify(json), 'utf8'), 0x20)
  const binChunk = pad(Buffer.from(bin.buffer, bin.byteOffset, bin.byteLength), 0)
  const header = Buffer.alloc(12)
  header.writeUInt32LE(GLB_MAGIC, 0)
  header.writeUInt32LE(2, 4)
  header.writeUInt32LE(12 + 8 + jsonChunk.length + 8 + binChunk.length, 8)
  const chunkHeader = (length, type) => {
    const h = Buffer.alloc(8)
    h.writeUInt32LE(length, 0)
    h.writeUInt32LE(type, 4)
    return h
  }
  return Buffer.concat([header, chunkHeader(jsonChunk.length, CHUNK_JSON), jsonChunk, chunkHeader(binChunk.length, CHUNK_BIN), binChunk])
}

// --- vertex codec (mode ATTRIBUTES) -------------------------------------------------

/** One byte group of 16 values packed at `bits` per value; returns the new read position. */
function decodeBytesGroup(src, pos, out, outPos, bits) {
  if (bits === 0) {
    out.fill(0, outPos, outPos + 16)
    return pos
  }
  if (bits === 8) {
    out.set(src.subarray(pos, pos + 16), outPos)
    return pos + 16
  }
  const packedBytes = bits * 2 // 16 values * bits / 8
  const sentinel = (1 << bits) - 1
  const perByte = 8 / bits
  let escape = pos + packedBytes
  for (let i = 0; i < 16; i++) {
    const byte = src[pos + Math.floor(i / perByte)]
    // Most significant field first.
    const shift = 8 - bits * ((i % perByte) + 1)
    const value = (byte >> shift) & sentinel
    out[outPos + i] = value === sentinel ? src[escape++] : value
  }
  return escape
}

export function decodeVertexBuffer(src, count, stride) {
  if (src[0] !== 0xa0) {
    throw new Error(`unsupported meshopt vertex codec header 0x${src[0].toString(16)} (only version 0, 0xa0, is decoded)`)
  }
  const tailSize = Math.max(32, stride)
  if (src.length < 1 + tailSize) throw new Error('meshopt vertex stream is truncated')
  const out = new Uint8Array(count * stride)
  const last = Uint8Array.from(src.subarray(src.length - stride))
  const end = src.length - tailSize
  const maxBlock = Math.min(Math.floor(8192 / stride) & ~15, 256)
  const lane = new Uint8Array(256)
  let pos = 1
  for (let start = 0; start < count; start += maxBlock) {
    const n = Math.min(maxBlock, count - start)
    const groups = Math.ceil(n / 16)
    const headerBytes = Math.ceil(groups / 4)
    for (let k = 0; k < stride; k++) {
      const header = pos
      pos += headerBytes
      for (let g = 0; g < groups; g++) {
        const mode = (src[header + (g >> 2)] >> ((g & 3) * 2)) & 3
        pos = decodeBytesGroup(src, pos, lane, g * 16, [0, 2, 4, 8][mode])
      }
      if (pos > end) throw new Error('meshopt vertex stream overruns its tail')
      let previous = last[k]
      for (let i = 0; i < n; i++) {
        const delta = lane[i]
        const value = (((delta & 1) ? ~(delta >> 1) : delta >> 1) + previous) & 0xff
        out[(start + i) * stride + k] = value
        previous = value
      }
    }
    last.set(out.subarray((start + n - 1) * stride, (start + n) * stride))
  }
  if (pos !== end) throw new Error('meshopt vertex stream has trailing data')
  return out
}

// --- index codecs (modes TRIANGLES and INDICES) --------------------------------------

function makeReader(src, end) {
  let pos = 0
  return {
    get pos() {
      return pos
    },
    set pos(value) {
      pos = value
    },
    byte() {
      if (pos >= end) throw new Error('meshopt index stream is truncated')
      return src[pos++]
    },
    varint() {
      let value = 0
      for (let shift = 0; shift < 35; shift += 7) {
        const byte = this.byte()
        value = (value | ((byte & 127) << shift)) >>> 0
        if (byte < 128) break
      }
      return value
    },
  }
}

const unzigzag32 = (v) => ((v >>> 1) ^ -(v & 1)) >>> 0

export function decodeIndexBuffer(src, count, indexSize) {
  if ((src[0] & 0xf0) !== 0xe0 || (src[0] & 0x0f) > 1) throw new Error(`unsupported meshopt index codec header 0x${src[0].toString(16)}`)
  if (count % 3) throw new Error('meshopt triangle stream count is not a multiple of 3')
  const version = src[0] & 0x0f
  const fecMax = version >= 1 ? 13 : 15
  const triangles = count / 3
  if (src.length < 1 + triangles + 16) throw new Error('meshopt index stream is truncated')
  const out = indexSize === 2 ? new Uint16Array(count) : new Uint32Array(count)
  const codeaux = src.subarray(src.length - 16)
  const dataEnd = src.length - 16
  const data = makeReader(src, dataEnd)
  data.pos = 1 + triangles

  const edgeA = new Uint32Array(16).fill(0xffffffff)
  const edgeB = new Uint32Array(16).fill(0xffffffff)
  const vertices = new Uint32Array(16).fill(0xffffffff)
  let edgeOffset = 0
  let vertexOffset = 0
  let next = 0
  let last = 0
  const pushEdge = (a, b) => {
    edgeA[edgeOffset] = a
    edgeB[edgeOffset] = b
    edgeOffset = (edgeOffset + 1) & 15
  }
  const pushVertex = (v, cond = true) => {
    vertices[vertexOffset] = v
    vertexOffset = (vertexOffset + (cond ? 1 : 0)) & 15
  }
  const explicitIndex = () => {
    last = (last + unzigzag32(data.varint())) >>> 0
    return last
  }

  for (let t = 0; t < triangles; t++) {
    const code = src[1 + t]
    let a
    let b
    let c
    if (code < 0xf0) {
      const fe = code >> 4
      const fec = code & 15
      const edge = (edgeOffset - 1 - fe) & 15
      a = edgeA[edge]
      b = edgeB[edge]
      if (fec < fecMax) {
        if (fec === 0) {
          c = next++
          pushVertex(c)
        } else {
          c = vertices[(vertexOffset - 1 - fec) & 15]
          pushVertex(c, false)
        }
      } else {
        if (fec === 15) c = explicitIndex()
        else c = last = (last + fec * 2 - 27) >>> 0 // 13: last - 1, 14: last + 1
        pushVertex(c)
      }
      pushEdge(c, b)
      pushEdge(a, c)
    } else {
      let fea
      let feb
      let fec
      if (code < 0xfe) {
        const aux = codeaux[code & 15]
        fea = 0
        feb = aux >> 4
        fec = aux & 15
      } else {
        const aux = data.byte()
        if (aux === 0) next = 0
        fea = code === 0xfe ? 0 : 15
        feb = aux >> 4
        fec = aux & 15
      }
      a = fea === 0 ? next++ : 0
      b = feb === 0 ? next++ : vertices[(vertexOffset - feb) & 15]
      c = fec === 0 ? next++ : vertices[(vertexOffset - fec) & 15]
      if (fea === 15) a = explicitIndex()
      if (feb === 15) b = explicitIndex()
      if (fec === 15) c = explicitIndex()
      pushVertex(a)
      pushVertex(b, feb === 0 || feb === 15)
      pushVertex(c, fec === 0 || fec === 15)
      pushEdge(b, a)
      pushEdge(c, b)
      pushEdge(a, c)
    }
    out[t * 3] = a
    out[t * 3 + 1] = b
    out[t * 3 + 2] = c
  }
  if (data.pos !== dataEnd) throw new Error('meshopt index stream has trailing data')
  return new Uint8Array(out.buffer)
}

export function decodeIndexSequence(src, count, indexSize) {
  if ((src[0] & 0xf0) !== 0xd0 || (src[0] & 0x0f) > 1) throw new Error(`unsupported meshopt index sequence header 0x${src[0].toString(16)}`)
  const out = indexSize === 2 ? new Uint16Array(count) : new Uint32Array(count)
  const dataEnd = src.length - 4
  const data = makeReader(src, dataEnd)
  data.pos = 1
  const last = [0, 0]
  for (let i = 0; i < count; i++) {
    const v = data.varint()
    const which = v & 1
    last[which] = (last[which] + unzigzag32(v >>> 1)) >>> 0
    out[i] = last[which]
  }
  if (data.pos !== dataEnd) throw new Error('meshopt index sequence has trailing data')
  return new Uint8Array(out.buffer)
}

// --- filters -------------------------------------------------------------------

const roundAway = (v) => Math.sign(v) * Math.floor(Math.abs(v) + 0.5)

function applyFilter(bytes, filter, stride, count) {
  if (!filter || filter === 'NONE') return
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (filter === 'EXPONENTIAL') {
    for (let off = 0; off + 4 <= count * stride; off += 4) {
      const v = view.getUint32(off, true)
      const exponent = v >> 24 // signed: >> keeps the sign of bit 31
      const mantissa = (v << 8) >> 8
      view.setFloat32(off, mantissa * 2 ** exponent, true)
    }
  } else if (filter === 'OCTAHEDRAL') {
    const wide = stride === 8
    const max = wide ? 32767 : 127
    const get = (o) => (wide ? view.getInt16(o, true) : view.getInt8(o))
    const set = (o, v) => (wide ? view.setInt16(o, v, true) : view.setInt8(o, v))
    const size = wide ? 2 : 1
    for (let i = 0; i < count; i++) {
      const o = i * stride
      const one = get(o + 2 * size) || 1
      let x = get(o) / one
      let y = get(o + size) / one
      const z = 1 - Math.abs(x) - Math.abs(y)
      const t = Math.min(z, 0)
      x -= x >= 0 ? t : -t
      y -= y >= 0 ? t : -t
      const length = Math.hypot(x, y, z) || 1
      set(o, roundAway((x / length) * max))
      set(o + size, roundAway((y / length) * max))
      set(o + 2 * size, roundAway((z / length) * max))
    }
  } else if (filter === 'QUATERNION') {
    const range = Math.SQRT1_2
    for (let i = 0; i < count; i++) {
      const o = i * stride
      const raw = [0, 1, 2, 3].map((k) => view.getInt16(o + 2 * k, true))
      const one = raw[3] | 3
      const x = (raw[0] / one) * range
      const y = (raw[1] / one) * range
      const z = (raw[2] / one) * range
      const w = Math.sqrt(Math.max(0, 1 - x * x - y * y - z * z))
      const largest = raw[3] & 3
      view.setInt16(o + 2 * ((largest + 1) % 4), roundAway(x * 32767), true)
      view.setInt16(o + 2 * ((largest + 2) % 4), roundAway(y * 32767), true)
      view.setInt16(o + 2 * ((largest + 3) % 4), roundAway(z * 32767), true)
      view.setInt16(o + 2 * largest, Math.floor(w * 32767 + 0.5), true)
    }
  } else {
    throw new Error(`unknown meshopt filter ${filter}`)
  }
}

function decodeMeshoptView(ext, source) {
  const src = source.subarray(ext.byteOffset ?? 0, (ext.byteOffset ?? 0) + ext.byteLength)
  let out
  if (ext.mode === 'ATTRIBUTES') out = decodeVertexBuffer(src, ext.count, ext.byteStride)
  else if (ext.mode === 'TRIANGLES') out = decodeIndexBuffer(src, ext.count, ext.byteStride)
  else if (ext.mode === 'INDICES') out = decodeIndexSequence(src, ext.count, ext.byteStride)
  else throw new Error(`unknown meshopt mode ${ext.mode}`)
  applyFilter(out, ext.filter, ext.byteStride, ext.count)
  return out
}

// --- dequantization ------------------------------------------------------------

const COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 }
const READERS = {
  5120: [1, (v, o) => v.getInt8(o), 127],
  5121: [1, (v, o) => v.getUint8(o), 255],
  5122: [2, (v, o) => v.getInt16(o, true), 32767],
  5123: [2, (v, o) => v.getUint16(o, true), 65535],
}

/** Float32 copy of a quantized accessor's values (normalized ones mapped as glTF says). */
function dequantizeAccessor(accessor, viewBytes, viewStride) {
  const [size, read, max] = READERS[accessor.componentType]
  const components = COMPONENTS[accessor.type]
  const stride = viewStride || size * components
  const view = new DataView(viewBytes.buffer, viewBytes.byteOffset, viewBytes.byteLength)
  const out = new Float32Array(accessor.count * components)
  const base = accessor.byteOffset ?? 0
  for (let i = 0; i < accessor.count; i++) {
    for (let c = 0; c < components; c++) {
      const value = read(view, base + i * stride + c * size)
      out[i * components + c] = accessor.normalized ? Math.max(value / max, -1) : value
    }
  }
  return out
}

/** Accessor ids of mesh vertex attributes (and morph targets) stored as integers. */
function quantizedAttributes(json) {
  const ids = new Set()
  for (const mesh of json.meshes ?? []) {
    for (const primitive of mesh.primitives ?? []) {
      const sets = [primitive.attributes ?? {}, ...(primitive.targets ?? [])]
      for (const attributes of sets) {
        for (const [name, id] of Object.entries(attributes)) {
          // Joint indices are integers by definition; colours may stay normalized ints.
          if (name.startsWith('JOINTS_') || name.startsWith('COLOR_')) continue
          const accessor = json.accessors[id]
          if (accessor.componentType !== FLOAT && accessor.bufferView !== undefined) ids.add(id)
        }
      }
    }
  }
  return ids
}

// --- entry point ------------------------------------------------------------------

/** Extensions this module removes; a GLB using none of them is left as it is. */
export const UNPACKED_EXTENSIONS = [MESHOPT, QUANTIZATION]

/**
 * The GLB with meshopt compression and mesh quantization undone, or null when it uses neither.
 * Throws on anything it cannot decode.
 */
export function unpackGlb(bytes) {
  const { json, bin } = parseGlb(bytes)
  const used = new Set([...(json.extensionsUsed ?? []), ...(json.extensionsRequired ?? [])])
  if (!UNPACKED_EXTENSIONS.some((name) => used.has(name))) return null

  const bufferBytes = (index) => {
    const buffer = json.buffers[index]
    if (buffer.uri !== undefined) throw new Error('GLB references an external buffer; only embedded data is supported')
    if (index !== 0 || !bin) throw new Error(`buffer ${index} has no data in the GLB`)
    return bin
  }

  // Every view's bytes, decoded where compressed, then laid out again in one BIN.
  const views = json.bufferViews.map((view) => {
    const ext = view.extensions?.[MESHOPT]
    if (ext) {
      const decoded = decodeMeshoptView(ext, bufferBytes(ext.buffer))
      if (decoded.length !== view.byteLength) throw new Error(`decoded bufferView is ${decoded.length} bytes, expected ${view.byteLength}`)
      return decoded
    }
    const start = view.byteOffset ?? 0
    return bufferBytes(view.buffer).subarray(start, start + view.byteLength)
  })

  // Quantized attributes become new float views.
  for (const id of quantizedAttributes(json)) {
    const accessor = json.accessors[id]
    if (accessor.sparse) throw new Error(`accessor ${id} is sparse and quantized; not supported`)
    const floats = dequantizeAccessor(accessor, views[accessor.bufferView], json.bufferViews[accessor.bufferView].byteStride)
    views.push(new Uint8Array(floats.buffer))
    json.bufferViews.push({ buffer: 0, byteLength: floats.byteLength })
    accessor.bufferView = json.bufferViews.length - 1
    accessor.byteOffset = 0
    accessor.componentType = FLOAT
    delete accessor.normalized
    // Bounds were in the integer units; POSITION needs them, so recompute rather than drop.
    const components = COMPONENTS[accessor.type]
    const min = new Array(components).fill(Infinity)
    const max = new Array(components).fill(-Infinity)
    floats.forEach((value, i) => {
      const c = i % components
      if (value < min[c]) min[c] = value
      if (value > max[c]) max[c] = value
    })
    accessor.min = min
    accessor.max = max
  }

  for (const key of ['extensionsUsed', 'extensionsRequired']) {
    if (!json[key]) continue
    json[key] = json[key].filter((name) => !UNPACKED_EXTENSIONS.includes(name))
    if (!json[key].length) delete json[key]
  }
  return rebuildGlb(json, views)
}

/**
 * A GLB from `json` and `views` (the bytes of each json.bufferViews entry, by index): views
 * nothing points at are dropped, the rest packed 4-byte aligned into one BIN buffer. Meshopt
 * extension data on the views is removed; their bytes must already be decoded. Mutates `json`.
 */
export function rebuildGlb(json, views) {
  // Keep only views something still points at, packed 4-byte aligned into buffer 0.
  const referenced = new Set()
  const mark = (index) => index !== undefined && referenced.add(index)
  for (const accessor of json.accessors ?? []) {
    mark(accessor.bufferView)
    mark(accessor.sparse?.indices?.bufferView)
    mark(accessor.sparse?.values?.bufferView)
  }
  for (const image of json.images ?? []) mark(image.bufferView)
  const remap = new Map()
  const newViews = []
  const parts = []
  let offset = 0
  json.bufferViews.forEach((view, index) => {
    if (!referenced.has(index)) return
    const data = views[index]
    const padding = (4 - (offset % 4)) % 4
    if (padding) parts.push(new Uint8Array(padding))
    offset += padding
    const { extensions, ...rest } = view
    const copy = { ...rest, buffer: 0, byteOffset: offset, byteLength: data.length }
    const otherExtensions = Object.fromEntries(Object.entries(extensions ?? {}).filter(([name]) => name !== MESHOPT))
    if (Object.keys(otherExtensions).length) copy.extensions = otherExtensions
    remap.set(index, newViews.length)
    newViews.push(copy)
    parts.push(data)
    offset += data.length
  })
  const remapIndex = (index) => (index === undefined ? undefined : remap.get(index))
  for (const accessor of json.accessors ?? []) {
    if (accessor.bufferView !== undefined) accessor.bufferView = remapIndex(accessor.bufferView)
    if (accessor.sparse) {
      accessor.sparse.indices.bufferView = remapIndex(accessor.sparse.indices.bufferView)
      accessor.sparse.values.bufferView = remapIndex(accessor.sparse.values.bufferView)
    }
  }
  for (const image of json.images ?? []) {
    if (image.bufferView !== undefined) image.bufferView = remapIndex(image.bufferView)
  }
  json.bufferViews = newViews
  json.buffers = [{ byteLength: offset }]
  return writeGlb(json, Buffer.concat(parts.map((part) => Buffer.from(part.buffer, part.byteOffset, part.byteLength))))
}
