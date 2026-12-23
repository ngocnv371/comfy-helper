/**
 * Turns timed words from speech recognition into subtitle cues, and cues into SRT or WebVTT.
 *
 * Words are first cut into sentences (also at pauses), then a sentence too long for one cue is
 * split near its middle, preferring commas and small pauses. Very short neighbours are joined, so
 * nothing flashes by. A word is { text, start, end } in seconds, with its leading space if it has one.
 */

const PAUSE = 0.8
const MAX_CUE_SECONDS = 7
const MIN_CUE_SECONDS = 1
/** A cue stays this long after its last word, when the next cue leaves room. */
const LINGER = 0.25
const SENTENCE_END = /[.!?…。！？]["'”’»)\]]*$/
const CLAUSE_END = /[,;:—–、，；：]["'”’»)\]]*$/
const ABBREVIATION = /^["'“‘(]*(mr|mrs|ms|dr|st|prof|jr|sr|vs|[a-z])\.$/i
/** English words that read badly at the end of a cue. */
const LEADS_ON = /^(a|an|the|and|or|but|of|to|in|on|at|for|with|from|by|my|your|his|her|its|our|their)$/i
const WIDE = /[\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe6f\uff00-\uff60\uffe0-\uffe6]/

/** Display width: Chinese, Japanese and Korean characters count as two. */
const width = (text) => [...text].reduce((sum, char) => sum + (WIDE.test(char) ? 2 : 1), 0)
const textOf = (words) => words.map((word) => word.text).join('').trim()
const last = (list) => list[list.length - 1]
const gapAfter = (words, index) => words[index + 1].start - words[index].end

/** Glues pieces written without a space ("well" + "-known") back into one word. */
function wholeWords(words) {
  const whole = []
  for (const word of words) {
    if (!word.text.trim()) continue
    const previous = last(whole)
    const attached = previous && !/^\s/.test(word.text) && !WIDE.test(word.text) && !WIDE.test(previous.text)
    if (attached) {
      previous.text += word.text
      previous.end = word.end
    } else whole.push({ ...word })
  }
  return whole
}

function greedyLines(words, limit) {
  const lines = []
  let line = []
  for (const word of words) {
    if (line.length && width(textOf([...line, word])) > limit) {
      lines.push(line)
      line = []
    }
    line.push(word)
  }
  if (line.length) lines.push(line)
  return lines.map(textOf)
}

/** As few lines as maxChars allows, of about equal length. */
function wrap(words, maxChars) {
  let lines = greedyLines(words, maxChars)
  for (let limit = maxChars - 1; limit > 0; limit -= 1) {
    const tighter = greedyLines(words, limit)
    if (tighter.length > lines.length || tighter.some((line) => width(line) > limit)) break
    lines = tighter
  }
  return lines
}

export function buildCues(rawWords, { maxChars, maxLines }) {
  const words = wholeWords(rawWords)
  const fits = (chunk) => last(chunk).end - chunk[0].start <= MAX_CUE_SECONDS && greedyLines(chunk, maxChars).length <= maxLines

  const sentences = []
  let current = []
  words.forEach((word, index) => {
    current.push(word)
    const text = word.text.trim()
    const ends = SENTENCE_END.test(text) && !ABBREVIATION.test(text)
    if (index === words.length - 1 || ends || gapAfter(words, index) >= PAUSE) {
      sentences.push(current)
      current = []
    }
  })

  const split = (chunk) => {
    if (chunk.length === 1 || fits(chunk)) return [chunk]
    const total = width(textOf(chunk))
    let best = 1
    let bestScore = Infinity
    for (let at = 1; at < chunk.length; at += 1) {
      const imbalance = Math.abs(2 * width(textOf(chunk.slice(0, at))) - total) / total
      const clause = CLAUSE_END.test(chunk[at - 1].text.trim()) ? 0.4 : 0
      const dangling = LEADS_ON.test(chunk[at - 1].text.trim()) ? 0.3 : 0
      const score = imbalance + dangling - clause - Math.min(Math.max(gapAfter(chunk, at - 1), 0), 0.5)
      if (score < bestScore) {
        best = at
        bestScore = score
      }
    }
    return [...split(chunk.slice(0, best)), ...split(chunk.slice(best))]
  }

  const chunks = []
  for (const chunk of sentences.flatMap(split)) {
    const previous = last(chunks)
    const isShort = (part) => last(part).end - part[0].start < MIN_CUE_SECONDS
    const joins = previous && chunk[0].start - last(previous).end < PAUSE / 2 && (isShort(previous) || isShort(chunk))
    if (joins && fits([...previous, ...chunk])) previous.push(...chunk)
    else chunks.push([...chunk])
  }

  const cues = []
  chunks.forEach((chunk, index) => {
    const start = Math.max(chunk[0].start, last(cues)?.end ?? 0)
    const wanted = Math.max(last(chunk).end + LINGER, start + MIN_CUE_SECONDS)
    const next = chunks[index + 1]?.[0].start ?? Infinity
    // Overlapping word times must not leave a cue with no duration.
    const end = Math.max(Math.min(wanted, next), start + 0.1)
    cues.push({ start, end, lines: wrap(chunk, maxChars) })
  })
  return cues
}

function timestamp(seconds, separator) {
  const ms = Math.round(seconds * 1000)
  const pad = (value, size = 2) => String(value).padStart(size, '0')
  return `${pad(Math.floor(ms / 3_600_000))}:${pad(Math.floor(ms / 60_000) % 60)}:${pad(Math.floor(ms / 1000) % 60)}${separator}${pad(ms % 1000, 3)}`
}

const escapeVtt = (text) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

export const FORMATS = {
  srt: (cues) =>
    cues.map((cue, i) => `${i + 1}\n${timestamp(cue.start, ',')} --> ${timestamp(cue.end, ',')}\n${cue.lines.join('\n')}\n`).join('\n'),
  vtt: (cues) =>
    `WEBVTT\n\n${cues.map((cue) => `${timestamp(cue.start, '.')} --> ${timestamp(cue.end, '.')}\n${escapeVtt(cue.lines.join('\n'))}\n`).join('\n')}`,
}
