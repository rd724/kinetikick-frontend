// Kick detection and segmentation. Pure logic (no DOM or MediaPipe imports) so it can be unit tested in Node.
//
// Two stages. While the kick is in the air the tracker only decides "a foot has left the floor" and
// "that foot is back down", and records every frame in between. Once the foot lands, the whole recorded
// movement is examined at once to find the chamber, the strike and the recovery. Looking at the complete
// kick is what lets a bag kick count: a leg stopped by a bag never straightens the way a kick in the air
// does, so the strike is found from where the foot was highest and where it stopped or turned back, not
// from the knee reaching a fixed angle.

import {
  CONFIDENCE_MIN, DEFAULT_CONTEXT, clamp, kickSpec, other, scoreKick, wrap180,
  type AnalysisContext, type Features, type KickResult, type KickStats, type KickType, type LivePhase, type Side, type Snapshot,
} from './analysis.ts'

// Heights are fractions of the user's calibrated leg length; speeds are leg lengths per second.
/** A foot this far above where it was last planted has left the floor. */
const LIFT_START = 0.2
/** A foot back within this height of where it started has landed. */
const LIFT_END = 0.1
/** Low kicks barely leave the floor, so they use smaller versions of both. */
const LOW_LIFT_START = 0.12
const LOW_LIFT_END = 0.06
/** A foot moving slower than this, under a near-vertical thigh and a mostly straight knee, is planted. */
const PLANT_SPEED = 0.8
const PLANT_THIGH = 40
const PLANT_KNEE = 110
/** How long the kicking foot must sit planted before the kick is closed, when it lands somewhere new. */
const SETTLE_MS = 90
const MAX_KICK_MS = 3500
/** Lower foot this far above the floor line (in leg lengths) counts as airborne. */
const AIR_MIN = 0.08
/** How long the kicking leg may stay hidden mid-kick (a bag in front of it, say) before the kick is abandoned. */
const LEG_LOST_MS = 900
/** How far back before the trigger to look for the true moment the foot left the floor. */
const PREROLL_MS = 700
/** A lift that never reaches LIFT_START within this time was a weight shift, not a kick. */
const NEVER_ROSE_MS = 450
const PRE_FRAMES = 40
/** After the foot passes back through its starting height, wait at most this long for it to actually stop. */
const LANDING_WAIT_MS = 200
/** A leg hidden for longer than this is assumed to be standing still (the far leg when side-on to the camera). */
const HIDDEN_IS_STILL_MS = 1000
/** A first recorded frame with the foot already this high means the lift-off was never seen. */
const TAIL_ONLY_LIFT = 0.3

export type AnalyzerEvent =
  | { type: 'phase'; phase: LivePhase; side: Side | null }
  | { type: 'kick'; result: KickResult }
  | { type: 'discard'; reason: string; quiet?: boolean }

/** Speed of one ankle across the image between two frames, or null when the frames are too far apart to trust. */
function footSpeed(a: Features, b: Features, s: Side): number | null {
  const dt = b.t - a.t
  if (dt < 4 || dt > 160) return null
  return Math.hypot(b.ankle[s].x - a.ankle[s].x, b.ankle[s].y - a.ankle[s].y) / b.legUnit / (dt / 1000)
}

/** Speeds are measured across at least this long, so landmark jitter at high frame rates is not read as movement. */
const SPEED_SPAN_MS = 28

/**
 * Speed of one ankle at frame `i` of `frames`, measured back to the nearest earlier frame at least
 * SPEED_SPAN_MS old in which that leg was tracked.
 */
function speedAt(frames: Features[], i: number, s: Side): number | null {
  for (let j = i - 1; j >= 0; j--) {
    if (!frames[j].legOk[s]) continue
    if (frames[i].t - frames[j].t >= SPEED_SPAN_MS || j === 0) return footSpeed(frames[j], frames[i], s)
  }
  return null
}

/** Where a foot rests: its ankle's image height and its 3D height relative to the other ankle, both while planted. */
export type Ground = { y: number; lift3d: number }

/**
 * How far a foot is above where it rested, in leg lengths. The image reading is precise but perspective
 * fools it when the foot moves toward the camera as it rises; the 3D reading is coarse but immune to that.
 * The larger of the two is used, so each covers the other's blind spot.
 */
function heightAbove(ground: Ground, f: Features, s: Side): number {
  return Math.max((ground.y - f.ankle[s].y) / f.legUnit, f.lift3d[s] - ground.lift3d)
}

/** Everything recorded between a foot leaving the floor and coming back down. */
export type KickTrace = {
  /** Frames in which the kicking leg was tracked; the first is the last frame with the foot still planted. */
  frames: Features[]
  side: Side
  /** Where the kicking foot rested before the kick. */
  ground: Ground
  baselineHipYaw: number
  /** Direction the support foot pointed in stance. */
  baselineFootDir: number
  jumpPeak: number
  /** Frames that arrived mid-kick with the kicking leg hidden, and the time spans they covered. */
  lostFrames: number
  lostSpans: [number, number][]
}

export type Segmentation =
  | { ok: true; snapshot: Snapshot; stats: KickStats; cautions: string[] }
  | { ok: false; reason: string; quiet: boolean }

/**
 * Turn a recorded movement into the key frames a coach looks at, or explain why it was not a kick.
 * `legCm` converts foot travel into metres per second.
 */
export function segmentKick(trace: KickTrace, kickType: KickType, legCm: number): Segmentation {
  const F = trace.frames
  const side = trace.side
  const n = F.length
  const spec = kickSpec(kickType)
  const axe = spec.shape === 'axe'
  const fail = (reason: string, quiet = false): Segmentation => ({ ok: false, reason, quiet })
  if (n < 4) return fail('Movement was too short to read', true)

  // Height of the kicking foot above where it stood, the knee angle and the foot speed, frame by frame.
  const rel = F.map(f => heightAbove(trace.ground, f, side))
  const knee = F.map(f => f.knee[side])
  const speed: (number | null)[] = F.map((_, i) => (i === 0 ? 0 : speedAt(F, i, side)))
  let top = 1
  let maxThigh = 0
  for (let i = 1; i < n; i++) {
    if (rel[i] > rel[top]) top = i
    maxThigh = Math.max(maxThigh, F[i].thighElev[side])
  }
  const relMax = rel[top]

  if (rel[0] > TAIL_ONLY_LIFT) {
    return fail('Only the end of that kick was seen: the leg was hidden on its way to the target. Make sure the bag is not between the camera and your kicking leg')
  }

  const minThigh = spec.low ? 28 : axe ? 90 : 40
  const minLift = spec.low ? LOW_LIFT_START : LIFT_START
  if (maxThigh < minThigh || relMax < minLift) {
    // Footwork happens constantly at a bag, so a leg that stayed close to vertical is dropped without comment.
    const plainStep = maxThigh < 30 || spec.setup === true
    return fail(axe
      ? `Leg did not rise high enough to count as an axe kick (thigh reached ${Math.round(maxThigh)}°)`
      : `Read as a step, not a kick: the thigh only lifted ${Math.round(maxThigh)}°`, plainStep)
  }

  // The strike is looked for only while the foot is near the top of its travel, i.e. at target height.
  const high: number[] = []
  for (let i = 1; i < n; i++) if (rel[i] >= 0.8 * relMax) high.push(i)

  let impact = top
  if (!axe) {
    // Frames about as extended as the leg ever got at that height. On a bag the knee may never straighten,
    // so "as straight as it got" is used, not a fixed angle.
    const kTop = Math.max(...high.map(i => knee[i]))
    const extended = high.filter(i => knee[i] >= kTop - 10)
    // Within those, prefer the frame where the foot stopped dead (bag contact, or a held kick) or turned
    // back (a snap kick). A kick that swings straight through has neither, so its highest point is used.
    const stopped = extended.find(i => {
      if (i >= n - 1) return false
      const s1 = speed[i]
      const s2 = speed[i + 1]
      if (s1 === null || s2 === null) return false
      let peak = 0
      for (let k = 1; k <= i; k++) peak = Math.max(peak, speed[k] ?? 0)
      if (peak >= 2 && s2 <= 0.5 * peak) return true
      if (s1 < 1.5 || s2 < 1.5) return false
      const ax = F[i].ankle[side].x - F[i - 1].ankle[side].x
      const ay = F[i].ankle[side].y - F[i - 1].ankle[side].y
      const bx = F[i + 1].ankle[side].x - F[i].ankle[side].x
      const by = F[i + 1].ankle[side].y - F[i].ankle[side].y
      return (ax * bx + ay * by) / ((Math.hypot(ax, ay) || 1) * (Math.hypot(bx, by) || 1)) < -0.17
    })
    if (stopped !== undefined) impact = stopped
    else impact = extended.reduce((best, i) => (rel[i] > rel[best] ? i : best), extended[0])
  }

  // Chamber: the tightest knee fold between the foot leaving the floor and the strike.
  let chamber = impact
  for (let i = 1; i <= impact; i++) if (rel[i] >= 0.08 && knee[i] < knee[chamber]) chamber = i
  let extStart = chamber
  for (let i = chamber; i <= impact; i++) if (knee[i] <= knee[chamber] + 12) extStart = i

  let strikeSpeed = 0
  for (let i = 1; i <= impact; i++) strikeSpeed = Math.max(strikeSpeed, speed[i] ?? 0)

  const kImpact = knee[impact]
  const opened = kImpact - knee[chamber]
  if (axe) {
    if (kImpact < 120) return fail(`Leg was too bent at the top (${Math.round(kImpact)}°) to count as an axe kick`)
  } else if (kImpact < 100) {
    return fail(`Knee came up but the leg stayed folded (${Math.round(kImpact)}° at the top), so it read as a knee lift, not a kick`)
  } else if (opened < 15 && kImpact < 140 && strikeSpeed < 3.5) {
    return fail('Leg lifted but never drove out at the target, so it was not counted as a kick')
  }
  if (F[n - 1].t - F[0].t < 150) return fail('Movement was too short to read', true)

  // Recovery: everything after the strike until the foot is back down.
  let recoveryMinKnee = Infinity
  let hookKnee = Infinity
  let recoveryMinElbow = Infinity
  const recoveryMinHand = { left: Infinity, right: Infinity }
  for (let i = impact + 1; i < n; i++) {
    recoveryMinKnee = Math.min(recoveryMinKnee, knee[i])
    if (rel[i] > rel[impact] * 0.6) hookKnee = Math.min(hookKnee, knee[i])
    const f = F[i]
    if (f.armOk.left && f.armOk.right) {
      recoveryMinElbow = Math.min(recoveryMinElbow, f.elbow.left, f.elbow.right)
      recoveryMinHand.left = Math.min(recoveryMinHand.left, f.handHeight.left)
      recoveryMinHand.right = Math.min(recoveryMinHand.right, f.handHeight.right)
    }
  }
  if (!Number.isFinite(recoveryMinKnee)) recoveryMinKnee = knee[n - 1]
  if (!Number.isFinite(hookKnee)) hookKnee = recoveryMinKnee

  // Body turn from stance to the strike, unwrapped so a spin can exceed 180°.
  let turn = wrap180(F[0].hipYaw - trace.baselineHipYaw)
  for (let i = 1; i <= impact; i++) turn += wrap180(F[i].hipYaw - F[i - 1].hipYaw)

  // Direction readings depend on the model's depth estimate, its noisiest output, so each key frame takes
  // them as the average of itself and its immediate neighbours instead of trusting a single frame.
  const steady = (i: number): Features => {
    const f = F[i]
    const near = [i - 1, i, i + 1].filter(k => k >= 0 && k < n && Math.abs(F[k].t - f.t) <= 50)
    const avg = (get: (g: Features) => number) => get(f) + near.reduce((sum, k) => sum + wrap180(get(F[k]) - get(f)), 0) / near.length
    return { ...f, hipYaw: avg(g => g.hipYaw), footDir: { left: avg(g => g.footDir.left), right: avg(g => g.footDir.right) } }
  }

  const snapshot: Snapshot = {
    start: F[0],
    chamber: steady(chamber),
    chamberT: F[chamber].t,
    extensionStartT: F[extStart].t,
    impact: steady(impact),
    turnAtImpact: turn,
    recoveryMinKnee,
    hookKnee,
    // NaN marks "arms were never tracked during recovery" so the guard is left out instead of guessed.
    recoveryMinElbow: Number.isFinite(recoveryMinElbow) ? recoveryMinElbow : NaN,
    recoveryMinHand: Number.isFinite(recoveryMinHand.left) ? recoveryMinHand : { left: NaN, right: NaN },
    jumpPeak: trace.jumpPeak,
    landing: steady(n - 1),
    baselineHipYaw: trace.baselineHipYaw,
    baselineFootDir: trace.baselineFootDir,
  }

  const duration = F[n - 1].t - F[0].t
  const fps = duration > 0 ? ((n - 1) / duration) * 1000 : 0
  const seenAvg = F.reduce((sum, f) => sum + clamp(f.seen.leg[side], 0, 1), 0) / n
  const before = F[impact - 1].t
  const after = F[Math.min(n - 1, impact + 1)].t
  const contactHidden =
    trace.lostSpans.some(([a, b]) => b >= before && a <= after) ||
    F[impact].t - before > 150 || after - F[impact].t > 150
  const stats: KickStats = {
    footSpeed: strikeSpeed > 0 ? Math.round(strikeSpeed * legCm) / 100 : null,
    tracking: Math.round(100 * (n / (n + trace.lostFrames)) * seenAvg),
    frames: n,
    fps: Math.round(fps),
    contactHidden,
  }

  const cautions: string[] = []
  if (contactHidden) cautions.push('Your kicking leg was hidden at the moment of contact (usually the bag is between it and the camera). Impact readings come from the nearest clear frame. Move the camera so it sees the side of the bag you kick.')
  if (fps < 15) cautions.push(`Only ${n} frames of this kick were captured (${Math.round(fps)} per second), so the readings are rough. More light and closing other tabs both help.`)
  if (F[impact].seen.leg[side] < CONFIDENCE_MIN) cautions.push('The kicking leg was only faintly visible at contact, so the impact readings are greyed out.')

  return { ok: true, snapshot, stats, cautions }
}

export class KickAnalyzer {
  kickType: KickType
  context: AnalysisContext = DEFAULT_CONTEXT
  phase: LivePhase = 'IDLE'
  side: Side | null = null
  /**
   * Leg that has started to move but has not yet been confirmed as a kick. The caller passes this to the
   * stabiliser so the leg is not dropped in the few frames between the first movement and the trigger.
   */
  armed: Side | null = null
  /** Recent frames, kept so the real lift-off can be found after the trigger fires. */
  private pre: Features[] = []
  private frames: Features[] = []
  /** Where each foot was the last time it was planted. Each foot is judged against its own resting level, so a staggered stance or a foot landing in a new spot is not mistaken for a raised leg. */
  private plant: Record<Side, Ground | null> = { left: null, right: null }
  private plantFrames = { left: 0, right: 0 }
  private liftFrames = { left: 0, right: 0 }
  private baselineHipYaw: number | null = null
  private baselineFootDir: Record<Side, number | null> = { left: null, right: null }
  /** Image-space y of the floor under the feet, learned while standing. */
  private floorY: number | null = null
  private ground: Ground = { y: 0, lift3d: 0 }
  private kickBaseline = { hipYaw: 0, footDir: 0 }
  private minKnee = 999
  private peakKnee = -1
  private peakRel = 0
  private jumpPeak = 0
  private lastTrackedT = 0
  private triggerT = 0
  private lastEndT = -Infinity
  private slowSince: number | null = null
  private returnedAt: number | null = null
  /** When each leg was last tracked, to tell "hidden for a moment mid-movement" from "never in view". */
  private lastSeenT: Record<Side, number> = { left: -Infinity, right: -Infinity }
  private lostFrames = 0
  private lostSpans: [number, number][] = []
  private kickCount = 0

  constructor(kickType: KickType) {
    this.kickType = kickType
  }

  /** Forget everything in progress (analysis paused, camera stopped). */
  reset() {
    this.phase = 'IDLE'
    this.side = null
    this.armed = null
    this.frames = []
    this.pre = []
    this.plantFrames = { left: 0, right: 0 }
    this.liftFrames = { left: 0, right: 0 }
  }

  /** Give up on a kick in progress and say why (e.g. the person left the frame). */
  abort(reason: string): AnalyzerEvent[] {
    const events: AnalyzerEvent[] = []
    if (this.phase !== 'IDLE') this.discard(events, reason)
    this.pre = []
    return events
  }

  update(f: Features): AnalyzerEvent[] {
    const events: AnalyzerEvent[] = []
    const prev = this.pre.length > 0 ? this.pre[this.pre.length - 1] : null
    if (prev && f.t - prev.t > 400) {
      // Tracking dropped out: nothing before the gap says anything about where the feet are now.
      this.pre = []
      this.plantFrames = { left: 0, right: 0 }
      this.liftFrames = { left: 0, right: 0 }
    }
    this.pre.push(f)
    if (this.pre.length > PRE_FRAMES) this.pre.shift()

    if (this.phase === 'IDLE') this.idle(f, prev, events)
    else this.track(f, events)
    return events
  }

  private idle(f: Features, prev: Features | null, events: AnalyzerEvent[]) {
    const sides: Side[] = ['left', 'right']
    const liftStart = kickSpec(this.kickType).low ? LOW_LIFT_START : LIFT_START
    const rise = { left: 0, right: 0 }
    const stirring = { left: false, right: false }
    for (const s of sides) {
      const v = prev ? speedAt(this.pre, this.pre.length - 1, s) : null
      const planted = f.legOk[s] && v !== null && v < PLANT_SPEED && f.thighElev[s] < PLANT_THIGH && f.knee[s] > PLANT_KNEE
      this.plantFrames[s] = planted ? this.plantFrames[s] + 1 : 0
      if (this.plantFrames[s] >= 2) {
        const known = this.plant[s]
        this.plant[s] = known === null
          ? { y: f.ankle[s].y, lift3d: f.lift3d[s] }
          : { y: known.y + 0.4 * (f.ankle[s].y - known.y), lift3d: known.lift3d + 0.4 * (f.lift3d[s] - known.lift3d) }
      }
      stirring[s] = f.legOk[s] && v !== null && v > 1.5 && f.thighElev[s] > 30
      if (f.legOk[s]) this.lastSeenT[s] = f.t
      const ground = this.plant[s]
      rise[s] = ground === null ? 0 : heightAbove(ground, f, s)
      // Never start a kick from a leg the tracker is guessing at: that is how an arm gets read as a leg.
      // Three ways to start: the foot is clearly off the floor; the thigh is clearly raised (covers a foot
      // whose resting level is stale); or the leg is swinging fast with the thigh already out, which is how
      // a low or straight-leg kick begins before the foot has gained any height.
      const lifted = f.legOk[s] && ground !== null && this.plantFrames[s] < 2 && (
        rise[s] > liftStart ||
        (f.thighElev[s] > 50 && rise[s] > 0.08) ||
        (f.thighElev[s] > 35 && rise[s] > 0.06 && v !== null && v > 2.5)
      )
      this.liftFrames[s] = lifted ? this.liftFrames[s] + 1 : 0
    }

    const armed = sides.filter(s => this.liftFrames[s] >= 1 || stirring[s])
    this.armed = armed.length === 0 ? null : armed.length === 2 && rise.right > rise.left ? 'right' : armed[0]

    const still = sides.filter(s => this.plantFrames[s] >= 2)
    // A leg that dropped out of view a moment ago may be mid-kick behind the bag, so it blocks the baseline
    // until it has been gone long enough to be simply out of sight.
    const quiet = still.length > 0 && sides.every(s => (f.legOk[s] ? this.plantFrames[s] >= 2 : f.t - this.lastSeenT[s] > HIDDEN_IS_STILL_MS))
    if (quiet) {
      // Stance baseline: where the hips and feet point while every visible foot is planted. It must stop
      // updating the moment a foot starts to move, or the wind-up of the kick would be absorbed into
      // "stance" and the hip turn and pivot would read too small. One planted foot is enough, so it still
      // works side-on to the camera with the far leg hidden.
      const yaw = this.baselineHipYaw
      this.baselineHipYaw = yaw === null ? f.hipYaw : yaw + 0.2 * wrap180(f.hipYaw - yaw)
      for (const s of still) {
        const dir = this.baselineFootDir[s]
        this.baselineFootDir[s] = dir === null ? f.footDir[s] : dir + 0.2 * wrap180(f.footDir[s] - dir)
      }
      // The floor line follows the feet down at once but up only slowly, so a jump does not drag it along.
      const y = Math.max(...still.map(s => f.ankle[s].y))
      this.floorY = this.floorY === null ? y : this.floorY + (y > this.floorY ? 0.3 : 0.03) * (y - this.floorY)
    }

    const ready = sides.filter(s => this.liftFrames[s] >= 2)
    if (ready.length === 0) return
    const s = ready.length === 2 && rise.right > rise.left ? 'right' : ready[0]
    this.begin(s, f, events)
  }

  private begin(s: Side, f: Features, events: AnalyzerEvent[]) {
    // Walk back from the trigger to the last frame where this foot was still standing, so timing starts at
    // lift-off and not a few frames into the kick.
    // Frames where the leg was hidden are stepped over, so a leg that vanished behind the bag before the
    // trigger and reappeared in the air is still traced back to the floor.
    let k = this.pre.length - 1
    for (let j = k - 1; j >= 0; j--) {
      const a = this.pre[j]
      if (f.t - a.t > PREROLL_MS || a.t <= this.lastEndT) break
      if (!a.legOk[s]) continue
      const b = this.pre[k]
      const dt = (b.t - a.t) / 1000
      const v = dt > 0 ? Math.hypot(b.ankle[s].x - a.ankle[s].x, b.ankle[s].y - a.ankle[s].y) / b.legUnit / dt : 0
      // Stop at the last moment the foot was both still and on the floor. A pause in the air (a held
      // chamber, a foot hovering before the kick) is not the start.
      if (v < PLANT_SPEED && heightAbove(this.plant[s] as Ground, b, s) < LIFT_END) break
      k = j
    }
    const taken = this.pre.slice(k)
    this.frames = taken.filter(g => g.legOk[s])
    this.lostFrames = 0
    this.lostSpans = []
    for (const g of taken) if (!g.legOk[s]) this.noteLost(g.t)
    this.side = s
    this.armed = null
    this.phase = 'CHAMBER'
    this.ground = this.plant[s] as Ground
    this.kickBaseline = {
      hipYaw: this.baselineHipYaw ?? this.frames[0].hipYaw,
      footDir: this.baselineFootDir[other(s)] ?? this.frames[0].footDir[other(s)],
    }
    this.minKnee = 999
    this.peakKnee = -1
    this.peakRel = 0
    this.jumpPeak = 0
    this.lastTrackedT = f.t
    this.triggerT = f.t
    this.slowSince = null
    this.returnedAt = null
    this.liftFrames = { left: 0, right: 0 }
    for (const g of this.frames) {
      this.minKnee = Math.min(this.minKnee, g.knee[s])
      this.peakRel = Math.max(this.peakRel, heightAbove(this.ground, g, s))
    }
    events.push({ type: 'phase', phase: 'CHAMBER', side: s })
  }

  private track(f: Features, events: AnalyzerEvent[]) {
    const side = this.side as Side
    const spec = kickSpec(this.kickType)
    const elapsed = f.t - this.frames[0].t

    if (f.t - this.lastTrackedT > LEG_LOST_MS) {
      this.discard(events, 'Lost sight of the kicking leg for too long. If the bag is hiding it, move the camera to the side you kick from.')
      return
    }
    if (!f.legOk[side]) {
      // Hidden for a moment (bag, own body, edge of frame): keep the kick open and note the gap.
      this.noteLost(f.t)
      if (elapsed > MAX_KICK_MS) this.discard(events, 'Lost sight of the kicking leg. Keep your whole body in frame.')
      return
    }

    this.lastTrackedT = f.t
    this.frames.push(f)

    const knee = f.knee[side]
    const thigh = f.thighElev[side]
    const rel = heightAbove(this.ground, f, side)
    const v = speedAt(this.frames, this.frames.length - 1, side)
    this.peakRel = Math.max(this.peakRel, rel)
    const clearance = this.floorY === null ? 0 : (this.floorY - Math.max(f.ankle.left.y, f.ankle.right.y)) / f.legUnit
    this.jumpPeak = Math.max(this.jumpPeak, clearance)
    const airborne = spec.jump === true && clearance > AIR_MIN

    // The foot is down when it is back at the height it left from, when it has come to rest under a
    // near-vertical leg (it landed somewhere new), or when the other foot has left the floor instead.
    const planted = v !== null && v < PLANT_SPEED && thigh < PLANT_THIGH && knee > PLANT_KNEE
    if (!planted) this.slowSince = null
    else if (this.slowSince === null) this.slowSince = f.t
    const settled = this.slowSince !== null && f.t - this.slowSince >= SETTLE_MS
    // Passing back through the starting height is not yet the landing: the foot is still travelling and the
    // hips are still unwinding. Wait for it to stop (briefly) so the landing readings describe the landing.
    const liftStart = spec.low ? LOW_LIFT_START : LIFT_START
    if (this.returnedAt === null && this.peakRel >= liftStart && rel < (spec.low ? LOW_LIFT_END : LIFT_END)) this.returnedAt = f.t
    const returned = this.returnedAt !== null && (planted || f.t - this.returnedAt >= LANDING_WAIT_MS)
    const o = other(side)
    const otherGround = this.plant[o]
    // Image height only here: the 3D reading is relative to the other ankle, which is the foot now landing.
    const otherRise = otherGround === null || !f.legOk[o] ? 0 : (otherGround.y - f.ankle[o].y) / f.legUnit
    const handover = spec.jump !== true && otherRise > LIFT_START + 0.1 && rel < 0.5 * this.peakRel && thigh < 45
    const neverRose = this.peakRel < liftStart && f.t - this.triggerT > NEVER_ROSE_MS
    if (((returned || settled || handover) && !airborne) || neverRose || elapsed > MAX_KICK_MS) {
      if (settled && !returned && this.slowSince !== null) {
        // The foot came to rest SETTLE_MS ago; the frames since then are standing, not kick.
        while (this.frames.length > 4 && this.frames[this.frames.length - 1].t > this.slowSince) this.frames.pop()
      }
      this.conclude(f, events)
      return
    }

    // Live phase label only. The scored key frames are chosen afterwards from the whole recording.
    const axe = spec.shape === 'axe'
    if (this.phase === 'CHAMBER') {
      this.minKnee = Math.min(this.minKnee, knee)
      const extending = axe
        ? thigh > 70 && rel > 0.45
        : (knee > this.minKnee + 22 && knee > 110) || (rel > 0.35 && knee > 125 && v !== null && v > 4)
      if (extending) {
        this.phase = 'IMPACT'
        this.peakKnee = knee
        events.push({ type: 'phase', phase: 'IMPACT', side })
      }
    } else if (this.phase === 'IMPACT') {
      this.peakKnee = Math.max(this.peakKnee, knee)
      const past = rel < this.peakRel - 0.25 || (!axe && knee < this.peakKnee - 15)
      if (past) {
        this.phase = 'RECOVERY'
        events.push({ type: 'phase', phase: 'RECOVERY', side })
      }
    }
  }

  private noteLost(t: number) {
    this.lostFrames += 1
    const last = this.lostSpans[this.lostSpans.length - 1]
    if (last && t - last[1] < 160) last[1] = t
    else this.lostSpans.push([t, t])
  }

  private conclude(f: Features, events: AnalyzerEvent[]) {
    const side = this.side as Side
    const seg = segmentKick({
      frames: this.frames,
      side,
      ground: this.ground,
      baselineHipYaw: this.kickBaseline.hipYaw,
      baselineFootDir: this.kickBaseline.footDir,
      jumpPeak: this.jumpPeak,
      lostFrames: this.lostFrames,
      lostSpans: this.lostSpans,
    }, this.kickType, this.context.legCm)
    // Wherever the foot is now is its new resting level, so the same lift is not picked up twice.
    this.plant[side] = { y: f.ankle[side].y, lift3d: f.lift3d[side] }
    this.lastEndT = f.t
    if (!seg.ok) {
      this.discard(events, seg.reason, seg.quiet)
      return
    }
    const result = scoreKick(seg.snapshot, side, this.kickType, ++this.kickCount, this.context, seg.stats, seg.cautions)
    this.phase = 'IDLE'
    this.side = null
    this.frames = []
    events.push({ type: 'kick', result })
    events.push({ type: 'phase', phase: 'IDLE', side: null })
  }

  private discard(events: AnalyzerEvent[], reason: string, quiet = false) {
    this.phase = 'IDLE'
    this.side = null
    this.frames = []
    this.liftFrames = { left: 0, right: 0 }
    events.push({ type: 'discard', reason, quiet })
    events.push({ type: 'phase', phase: 'IDLE', side: null })
  }
}
