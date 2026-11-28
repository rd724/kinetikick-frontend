import { JOINTS, LM, type LivePhase, type Point, type Side, type VitalMark } from './analysis'

export type Mapper = (p: { x: number; y: number }) => { x: number; y: number }

/** Maps normalized video coordinates onto a canvas that shows the video with `object-fit: cover`. */
export function makeMapper(videoW: number, videoH: number, canvasW: number, canvasH: number, mirrored: boolean): Mapper {
  const scale = Math.max(canvasW / videoW, canvasH / videoH)
  const dw = videoW * scale
  const dh = videoH * scale
  const ox = (canvasW - dw) / 2
  const oy = (canvasH - dh) / 2
  return p => {
    const x = ox + p.x * dw
    return { x: mirrored ? canvasW - x : x, y: oy + p.y * dh }
  }
}

const BODY: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [29, 31], [27, 31],
  [24, 26], [26, 28], [28, 30], [30, 32], [28, 32],
]
const LEG: Record<Side, Set<string>> = {
  left: new Set(['23-25', '25-27', '27-29', '29-31', '27-31']),
  right: new Set(['24-26', '26-28', '28-30', '30-32', '28-32']),
}

const BRAND = '#d6ff3f'
const HOT = '#ff8a5c'
const INK = '#17191b'
const VITAL_COLOR: Record<VitalMark['kind'], string> = { kick: HOT, support: '#7fd0ff', body: '#bca0ff' }
const MONO = "700 10px 'Space Mono', monospace"

export type DrawOptions = {
  kickSide: Side | null
  phase: LivePhase
  kneeAngles: Record<Side, number> | null
  mirrored: boolean
  /** Joints that decide the selected technique in the current phase; drawn with a target ring. */
  vital?: VitalMark[]
  /** True while a kick is being recorded: the rings are drawn solid instead of faint. */
  live?: boolean
}

function visible(p: Point) {
  return (p.visibility ?? 1) > 0.35
}

function label(ctx: CanvasRenderingContext2D, x: number, y: number, text: string, bg = BRAND, fg = INK) {
  ctx.font = MONO
  const w = ctx.measureText(text).width + 14
  const h = 20
  ctx.fillStyle = bg
  ctx.beginPath()
  ctx.roundRect(x, y - h / 2, w, h, 6)
  ctx.fill()
  ctx.fillStyle = fg
  ctx.textBaseline = 'middle'
  ctx.fillText(text, x + 7, y + 1)
}

export function drawPose(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  lm: Point[],
  map: Mapper,
  opts: DrawOptions,
) {
  ctx.clearRect(0, 0, width, height)
  if (lm.length < 33) return

  // Tracking box around visible landmarks
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
  for (const p of lm) {
    if (!visible(p)) continue
    const q = map(p)
    minX = Math.min(minX, q.x); maxX = Math.max(maxX, q.x)
    minY = Math.min(minY, q.y); maxY = Math.max(maxY, q.y)
  }
  if (Number.isFinite(minX)) {
    const pad = 26, c = 18
    const x0 = minX - pad, y0 = minY - pad, x1 = maxX + pad, y1 = maxY + pad
    ctx.strokeStyle = 'rgba(214,255,63,.45)'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(x0 + c, y0); ctx.lineTo(x0, y0); ctx.lineTo(x0, y0 + c)
    ctx.moveTo(x1 - c, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + c)
    ctx.moveTo(x0 + c, y1); ctx.lineTo(x0, y1); ctx.lineTo(x0, y1 - c)
    ctx.moveTo(x1 - c, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - c)
    ctx.stroke()
  }

  // Bones
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.shadowColor = 'rgba(214,255,63,.4)'
  ctx.shadowBlur = 6
  for (const [a, b] of BODY) {
    if (!visible(lm[a]) || !visible(lm[b])) continue
    const key = `${a}-${b}`
    const hot = opts.kickSide !== null && LEG[opts.kickSide].has(key)
    ctx.strokeStyle = hot ? HOT : BRAND
    ctx.lineWidth = hot ? 5 : 3.5
    ctx.globalAlpha = hot ? 1 : 0.85
    const p = map(lm[a]), q = map(lm[b])
    ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke()
  }
  ctx.shadowBlur = 0
  ctx.globalAlpha = 1

  // Head
  if (visible(lm[LM.lEar]) && visible(lm[LM.rEar])) {
    const l = map(lm[LM.lEar]), r = map(lm[LM.rEar])
    const cx = (l.x + r.x) / 2, cy = (l.y + r.y) / 2
    const radius = Math.max(10, Math.hypot(r.x - l.x, r.y - l.y) * 0.75)
    ctx.strokeStyle = BRAND
    ctx.lineWidth = 3
    ctx.fillStyle = 'rgba(23,25,27,.55)'
    ctx.beginPath(); ctx.arc(cx, cy, radius, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
  }

  // Joints
  const jointIdx = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
  for (const i of jointIdx) {
    if (!visible(lm[i])) continue
    const q = map(lm[i])
    const isKnee = i === 25 || i === 26
    ctx.fillStyle = INK
    ctx.strokeStyle = opts.kickSide && isLeg(i, opts.kickSide) ? HOT : BRAND
    ctx.lineWidth = 2.5
    ctx.beginPath(); ctx.arc(q.x, q.y, isKnee ? 7 : 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
  }

  // Target rings on the joints this technique is being judged on right now
  for (const mark of opts.vital ?? []) {
    const p = lm[mark.index]
    if (!visible(p)) continue
    const q = map(p)
    const r = 12
    ctx.strokeStyle = VITAL_COLOR[mark.kind]
    ctx.globalAlpha = opts.live ? 1 : 0.55
    ctx.lineWidth = opts.live ? 2 : 1.5
    ctx.beginPath(); ctx.arc(q.x, q.y, r, 0, Math.PI * 2); ctx.stroke()
    ctx.beginPath()
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      ctx.moveTo(q.x + dx * r, q.y + dy * r)
      ctx.lineTo(q.x + dx * (r + 5), q.y + dy * (r + 5))
    }
    ctx.stroke()
  }
  ctx.globalAlpha = 1

  // Knee angle labels
  if (opts.kneeAngles) {
    const sides: Side[] = opts.kickSide ? [opts.kickSide] : ['left', 'right']
    for (const s of sides) {
      const k = lm[JOINTS[s].knee]
      if (!visible(k)) continue
      const q = map(k)
      const hot = opts.kickSide === s
      label(ctx, q.x + 14, q.y - 14, `${s === 'left' ? 'L' : 'R'} KNEE ${Math.round(opts.kneeAngles[s])}°`, hot ? HOT : BRAND)
    }
  }

  // Phase tag near the hips
  if (opts.phase !== 'IDLE' && visible(lm[LM.lHip]) && visible(lm[LM.rHip])) {
    const l = map(lm[LM.lHip]), r = map(lm[LM.rHip])
    label(ctx, (l.x + r.x) / 2 + 24, (l.y + r.y) / 2, opts.phase, 'rgba(23,25,27,.85)', BRAND)
  }
}

function isLeg(i: number, side: Side) {
  const j = JOINTS[side]
  return i === j.hip || i === j.knee || i === j.ankle || i === j.heel || i === j.foot
}
