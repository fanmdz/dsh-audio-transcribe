import { promises as fsp } from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import { MPEGDecoder } from 'mpg123-decoder'

export const name = 'audio-transcribe'
export const inject = ['tools']

const AUDIO_EXT = new Set(['.mp3', '.wav', '.m4a', '.aac', '.ogg', '.opus', '.flac'])
const TARGET_RATE = 16000
const MAX_ASR_SECONDS = 110 // 官方上限 120s，留 10s 余量
const MAX_ASR_BYTES = 7 * 1024 * 1024 // 官方上限 8MiB

/* ------------------------------------------------------------------ *
 * 路径定位
 * ------------------------------------------------------------------ */

function dshHome() {
  return process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
}

async function walkAudio(root, depth = 0, out = []) {
  if (depth > 5) return out
  let entries
  try {
    entries = await fsp.readdir(root, { withFileTypes: true })
  } catch {
    return out
  }
  for (const entry of entries) {
    const full = path.join(root, entry.name)
    if (entry.isDirectory()) {
      await walkAudio(full, depth + 1, out)
    } else if (AUDIO_EXT.has(path.extname(entry.name).toLowerCase())) {
      try {
        const stat = await fsp.stat(full)
        out.push({ path: full, mtime: stat.mtimeMs, size: stat.size })
      } catch {
        /* 忽略无法 stat 的条目 */
      }
    }
  }
  return out
}

async function locate(source, cwd) {
  if (source) {
    const candidates = path.isAbsolute(source) ? [source] : [path.resolve(cwd, source), source]
    for (const candidate of candidates) {
      try {
        const stat = await fsp.stat(candidate)
        if (stat.isFile()) return candidate
      } catch {
        /* 继续尝试下一个候选 */
      }
    }
    // 只给了文件名：在附件库里按文件名反查
    const hits = (await walkAudio(path.join(dshHome(), 'attachments'))).filter(
      (item) => path.basename(item.path) === path.basename(source),
    )
    if (hits.length) return hits.sort((a, b) => b.mtime - a.mtime)[0].path
    throw new Error(`找不到音频文件：${source}`)
  }

  // 未给参数：取附件库里最新的音频
  const hits = await walkAudio(path.join(dshHome(), 'attachments'))
  if (!hits.length) {
    throw new Error(
      `没有找到音频文件。请在消息里附上一个音频文件，或显式传入 source 路径。附件目录：${path.join(dshHome(), 'attachments')}`,
    )
  }
  return hits.sort((a, b) => b.mtime - a.mtime)[0].path
}

/* ------------------------------------------------------------------ *
 * 解码与重采样
 * ------------------------------------------------------------------ */

async function decodeAudio(file) {
  const ext = path.extname(file).toLowerCase()
  const buf = await fsp.readFile(file)

  if (ext === '.wav') {
    return readWav(buf)
  }
  if (ext !== '.mp3') {
    throw new Error(`暂不支持 ${ext} 格式；目前只支持 mp3 与 wav。`)
  }

  const decoder = new MPEGDecoder()
  await decoder.ready
  const parts = []
  let sampleRate = 0
  try {
    let result = decoder.decode(new Uint8Array(buf))
    if (result && result.samplesDecoded > 0) {
      sampleRate = result.sampleRate
      parts.push(result.channelData[0])
    }
    for (let i = 0; i < 64; i++) {
      let more
      try {
        more = decoder.decode(new Uint8Array(0))
      } catch {
        break
      }
      if (!more || !more.samplesDecoded) break
      parts.push(more.channelData[0])
    }
  } finally {
    await decoder.free()
  }

  if (!parts.length) throw new Error('未能从该文件解码出音频，可能不是有效的 mp3。')
  const total = parts.reduce((sum, part) => sum + part.length, 0)
  const merged = new Float32Array(total)
  let offset = 0
  for (const part of parts) {
    merged.set(part, offset)
    offset += part.length
  }
  return { samples: merged, sampleRate }
}

function readWav(buf) {
  if (buf.length < 44 || buf.toString('ascii', 0, 4) !== 'RIFF') {
    throw new Error('不是有效的 WAV 文件。')
  }
  const channels = buf.readUInt16LE(22)
  const sampleRate = buf.readUInt32LE(24)
  const bits = buf.readUInt16LE(34)
  if (bits !== 16) throw new Error(`只支持 16 位 PCM WAV，当前是 ${bits} 位。`)
  const dataOffset = buf.indexOf(Buffer.from('data', 'ascii'))
  const start = dataOffset >= 0 ? dataOffset + 8 : 44
  const frames = Math.floor((buf.length - start) / (2 * channels))
  const samples = new Float32Array(frames)
  for (let i = 0; i < frames; i++) {
    samples[i] = buf.readInt16LE(start + i * 2 * channels) / 32768
  }
  return { samples, sampleRate }
}

function resample(samples, from, to) {
  if (from === to) return samples
  const ratio = from / to
  const length = Math.max(1, Math.floor(samples.length / ratio))
  const out = new Float32Array(length)
  for (let i = 0; i < length; i++) {
    const pos = i * ratio
    const left = Math.floor(pos)
    const right = Math.min(left + 1, samples.length - 1)
    const weight = pos - left
    out[i] = samples[left] * (1 - weight) + samples[right] * weight
  }
  return out
}

/* ------------------------------------------------------------------ *
 * VAD：能量 + 自适应噪声底
 * ------------------------------------------------------------------ */

function detectSegments(samples, sampleRate) {
  const frameLen = Math.round(sampleRate * 0.02) // 20ms
  const frames = Math.floor(samples.length / frameLen)
  if (!frames) return []

  const rms = new Float64Array(frames)
  for (let f = 0; f < frames; f++) {
    let sum = 0
    const start = f * frameLen
    for (let i = 0; i < frameLen; i++) {
      const v = samples[start + i]
      sum += v * v
    }
    rms[f] = Math.sqrt(sum / frameLen)
  }

  const sorted = Array.from(rms).sort((a, b) => a - b)
  const floor = sorted[Math.floor(sorted.length * 0.2)] || 0
  const threshold = Math.max(floor * 2.6, 0.0045)

  const active = (f) => rms[f] > threshold
  const runs = []
  let start = -1
  for (let f = 0; f < frames; f++) {
    if (active(f) && start < 0) start = f
    if (!active(f) && start >= 0) {
      runs.push([start, f])
      start = -1
    }
  }
  if (start >= 0) runs.push([start, frames])

  const frameMs = 20
  const merged = []
  const gapFrames = Math.round(300 / frameMs)
  for (const run of runs) {
    const last = merged[merged.length - 1]
    if (last && run[0] - last[1] <= gapFrames) last[1] = run[1]
    else merged.push([run[0], run[1]])
  }

  const minFrames = Math.round(250 / frameMs)
  return merged
    .filter(([a, b]) => b - a >= minFrames)
    .map(([a, b]) => ({
      startMs: Math.max(0, a * frameMs - 100),
      endMs: b * frameMs + 100,
    }))
}

function groupSegments(segments, maxSeconds) {
  const groups = []
  let current = null
  for (const seg of segments) {
    if (!current) {
      current = { startMs: seg.startMs, endMs: seg.endMs, parts: [seg] }
      continue
    }
    if (seg.endMs - current.startMs <= maxSeconds * 1000) {
      current.endMs = seg.endMs
      current.parts.push(seg)
    } else {
      groups.push(current)
      current = { startMs: seg.startMs, endMs: seg.endMs, parts: [seg] }
    }
  }
  if (current) groups.push(current)
  return groups
}

/* ------------------------------------------------------------------ *
 * WAV 编码与 ASR
 * ------------------------------------------------------------------ */

function toWav(samples, sampleRate) {
  const pcm = Buffer.alloc(samples.length * 2)
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]))
    pcm.writeInt16LE(Math.round(v * 32767), i * 2)
  }
  const header = Buffer.alloc(44)
  header.write('RIFF', 0, 'ascii')
  header.writeUInt32LE(36 + pcm.length, 4)
  header.write('WAVE', 8, 'ascii')
  header.write('fmt ', 12, 'ascii')
  header.writeUInt32LE(16, 16)
  header.writeUInt16LE(1, 20)
  header.writeUInt16LE(1, 22)
  header.writeUInt32LE(sampleRate, 24)
  header.writeUInt32LE(sampleRate * 2, 28)
  header.writeUInt16LE(2, 32)
  header.writeUInt16LE(16, 34)
  header.write('data', 36, 'ascii')
  header.writeUInt32LE(pcm.length, 40)
  return Buffer.concat([header, pcm])
}

async function transcribeChunk(apiKey, baseUrl, wav, attempt = 0) {
  const form = new FormData()
  form.append('file', new Blob([wav], { type: 'audio/wav' }), 'chunk.wav')
  const res = await fetch(`${baseUrl.replace(/\/+$/, '')}/v1/tools/asr`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${apiKey}` },
    body: form,
  })
  if (!res.ok) {
    const detail = (await res.text().catch(() => '')).slice(0, 300)
    if ((res.status === 429 || res.status === 503) && attempt < 2) {
      await new Promise((resolve) => setTimeout(resolve, 1500 * (attempt + 1)))
      return transcribeChunk(apiKey, baseUrl, wav, attempt + 1)
    }
    throw new Error(`ASR 返回 HTTP ${res.status}：${detail}`)
  }
  const json = await res.json()
  return String(json.text || '').trim()
}

async function mapLimit(items, limit, worker) {
  const results = new Array(items.length)
  let next = 0
  const runners = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
    for (;;) {
      const i = next++
      if (i >= items.length) return
      results[i] = await worker(items[i], i)
    }
  })
  await Promise.all(runners)
  return results
}

/* ------------------------------------------------------------------ *
 * 输出
 * ------------------------------------------------------------------ */

function stamp(ms) {
  const total = Math.max(0, Math.floor(ms / 1000))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  const mm = String(m).padStart(2, '0')
  const ss = String(s).padStart(2, '0')
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`
}

/** 把一段文字按标点切句，并按字数比例在段内分配时间。 */
function splitSentences(text, startMs, endMs) {
  const parts = String(text)
    .split(/(?<=[。！？!?；;])|(?<=\.)\s+/)
    .map((s) => s.trim())
    .filter(Boolean)
  if (parts.length <= 1) return [{ at: startMs, text: text }]
  const totalChars = parts.reduce((n, s) => n + s.length, 0) || 1
  let cursor = startMs
  const span = Math.max(0, endMs - startMs)
  return parts.map((s) => {
    const at = cursor
    cursor += (s.length / totalChars) * span
    return { at, text: s }
  })
}

/* ------------------------------------------------------------------ *
 * 插件
 * ------------------------------------------------------------------ */

export const __test = {
  locate,
  decodeAudio,
  readWav,
  resample,
  detectSegments,
  groupSegments,
  toWav,
  splitSentences,
  stamp,
}

export function apply(ctx, config = {}) {
  const baseUrl = config.baseUrl || 'https://api.deepseek.com'
  const chunkSeconds = Number(config.chunkSeconds) || 30
  const concurrency = Number(config.concurrency) || 4

  // 每次操作现取：凭据可能在上一次调用之后才被配置，缓存会拿到过期值
  async function resolveApiKey() {
    if (config.apiKey) return String(config.apiKey)
    if (process.env.DEEPSEEK_API_KEY) return process.env.DEEPSEEK_API_KEY
    const credentials = ctx.get('credentials')
    if (credentials) {
      const resolved = await credentials.resolve('DEEPSEEK_API_KEY')
      if (resolved && resolved.value) return resolved.value
    }
    return ''
  }

  ctx.effect(() =>
    ctx.tools.register({
      name: 'transcribe_audio',
      description:
        '把音频文件转成带时间戳的文字稿。输入是 mp3/wav 的路径或文件名；省略 source 时使用本次会话附件里最新的音频。' +
        '输出写入工作区的 .transcript.md 文件，工具只返回摘要与路径。',
      parameters: {
        type: 'object',
        properties: {
          source: {
            type: 'string',
            description: '音频文件的绝对路径或文件名。省略时取附件库中最新的音频文件。',
          },
          chunkSeconds: {
            type: 'integer',
            description: '每段送 ASR 的时长上限（秒），默认 30。',
            minimum: 10,
            maximum: 110,
          },
        },
        required: [],
      },
      output: {
        schema: {
          type: 'object',
          properties: {
            ok: { type: 'boolean' },
            transcriptPath: { type: 'string' },
            durationSeconds: { type: 'number' },
            segments: { type: 'number' },
            chars: { type: 'number' },
            preview: { type: 'string' },
          },
        },
        render(_args, value) {
          if (!value || value.ok !== true) {
            return [{ type: 'text', text: `转写失败：${(value && value.error) || '未知原因'}` }]
          }
          return [
            {
              type: 'text',
              text:
                `转写完成：${value.segments} 段 / ${value.durationSeconds}s / ${value.chars} 字\n` +
                `文件：${value.transcriptPath}\n\n前几行：\n${value.preview}`,
            },
          ]
        },
      },
      async execute(args) {
        const apiKey = await resolveApiKey()
        if (!apiKey) {
          throw new Error(
            '缺少 DeepSeek API Key：请在插件配置里设置 apiKey，或让 DSH 凭据库里有 DEEPSEEK_API_KEY。',
          )
        }
        const cwd = process.cwd()
        const file = await locate(args && args.source ? String(args.source) : '', cwd)
        const limitSeconds = Math.min(
          110,
          Math.max(10, Number(args && args.chunkSeconds) || chunkSeconds),
        )

        const { samples, sampleRate } = await decodeAudio(file)
        const mono = resample(samples, sampleRate, TARGET_RATE)
        const durationSeconds = mono.length / TARGET_RATE
        if (durationSeconds > 2 * 3600) {
          throw new Error(`音频时长 ${Math.round(durationSeconds)}s 超过 2 小时上限。`)
        }

        const segments = detectSegments(mono, TARGET_RATE)
        if (!segments.length) {
          throw new Error('检测不到人声（可能整段静音，或音量过低）。')
        }
        const units = groupSegments(segments, limitSeconds).map((g) => ({
          startMs: g.startMs,
          endMs: g.endMs,
        }))

        // 对一组单元跑 ASR；空块自动放宽窗口重试一次
        const runOn = async (list) => {
          const done = await mapLimit(list, concurrency, async (unit) => {
            const sliceFor = (padMs) => {
              const from = Math.max(0, Math.floor(((unit.startMs - padMs) / 1000) * TARGET_RATE))
              const to = Math.min(
                mono.length,
                Math.ceil(((unit.endMs + padMs) / 1000) * TARGET_RATE),
              )
              const slice = mono.subarray(from, Math.max(from + 1, to))
              let wav = toWav(slice, TARGET_RATE)
              if (wav.length > MAX_ASR_BYTES) wav = wav.subarray(0, MAX_ASR_BYTES)
              return wav
            }
            let text = await transcribeChunk(apiKey, baseUrl, sliceFor(0))
            if (!text) {
              // 空结果：窗口前后各放宽 1.5 秒再试（常见于切在字中间或极短块）
              text = await transcribeChunk(apiKey, baseUrl, sliceFor(1500))
            }
            return { unit, text }
          })

          const out = []
          let n = 0
          for (const { unit, text } of done) {
            if (!text) continue
            n += text.length
            for (const sentence of splitSentences(text, unit.startMs, unit.endMs)) {
              out.push(`[${stamp(sentence.at)}] ${sentence.text}`)
            }
          }
          return { lines: out, chars: n }
        }

        let { lines, chars } = await runOn(units)

        if (!lines.length) {
          // 所有分块都返回空：退回「整段按 110 秒窗口」重来一次，避免交出空文稿
          const windows = []
          const stepMs = MAX_ASR_SECONDS * 1000
          const totalMs = durationSeconds * 1000
          for (let start = 0; start < totalMs; start += stepMs) {
            windows.push({ startMs: start, endMs: Math.min(totalMs, start + stepMs) })
          }
          const retry = await runOn(windows)
          lines = retry.lines
          chars = retry.chars
          if (!lines.length) {
            throw new Error('ASR 对所有分块都返回了空结果：音频可能整段静音、码率过低，或接口异常。')
          }
        }

        const base = path.basename(file, path.extname(file))
        const outPath = path.join(cwd, `${base}.transcript.md`)
        const header =
          `---\n` +
          `source: "${path.basename(file)}"\n` +
          `duration: ${Math.round(durationSeconds)}s\n` +
          `segments: ${lines.length}\n` +
          `created: "${new Date().toISOString()}"\n` +
          `---\n\n` +
          `> 由 DeepSeek ASR 转写，时间戳按语音活动切分推算；电话录音的姓名与数字建议人工复核。\n\n`
        await fsp.writeFile(outPath, header + lines.join('\n') + '\n', 'utf8')

        return {
          ok: true,
          transcriptPath: outPath,
          durationSeconds: Math.round(durationSeconds),
          segments: lines.length,
          chars,
          preview: lines.slice(0, 8).join('\n'),
        }
      },
    }),
  )
}
