// Pure kick-analysis logic. No DOM or MediaPipe imports so it can be unit tested in Node.

import { REFERENCE, type AgeBand, type Stance } from './reference.ts'

export type Point = { x: number; y: number; z: number; visibility?: number }
export type Side = 'left' | 'right'
export type Phase = 'CHAMBER' | 'IMPACT' | 'RECOVERY'
export type KickType =
  | 'Rear roundhouse' | 'Lead roundhouse' | 'Switch kick' | 'Body kick' | 'Low kick'
  | 'Front kick' | 'Side kick' | 'Back kick'
  | 'Hook kick' | 'Axe kick'
  | 'Spinning hook kick' | 'Jump back kick' | 'Tornado kick'
export const PHASES: Phase[] = ['CHAMBER', 'IMPACT', 'RECOVERY']

/**
 * The path the leg takes decides which metrics make sense and how the phases are detected:
 * round = arc with hip turnover, front/side/back = straight thrust, hook = extend then fold at height,
 * axe = swing up and chop down (the apex stands in for "impact").
 */
export type KickShape = 'round' | 'front' | 'side' | 'back' | 'hook' | 'axe'

export type KickSpec = {
  id: KickType
  group: 'Roundhouse' | 'Straight' | 'Hook & axe' | 'Spinning & jumping'
  shape: KickShape
  /** Name each coach uses for the technique. */
  korean: string
  mma: string
  /** Body turns its back to the target: total turn is measured instead of hip turnover. */
  spin?: boolean
  /** Both feet leave the floor. */
  jump?: boolean
  /** A step, hop or knee drive precedes the kick, so an early foot touch-down is expected and not reported. */
  setup?: boolean
  /** Thigh-height target: relaxes the "is this a kick or a step" thresholds. */
  low?: boolean
}

export const KICK_SPECS: KickSpec[] = [
  { id: 'Rear roundhouse', group: 'Roundhouse', shape: 'round', korean: 'Dollyeo chagi', mma: 'Rear round kick' },
  { id: 'Lead roundhouse', group: 'Roundhouse', shape: 'round', korean: 'Ap bal dollyeo chagi', mma: 'Lead round kick' },
  { id: 'Switch kick', group: 'Roundhouse', shape: 'round', korean: 'Bal bakkwo dollyeo chagi', mma: 'Switch kick', setup: true },
  { id: 'Body kick', group: 'Roundhouse', shape: 'round', korean: 'Momtong dollyeo chagi', mma: 'Body kick' },
  { id: 'Low kick', group: 'Roundhouse', shape: 'round', korean: 'Arae dollyeo chagi', mma: 'Low kick', low: true },
  { id: 'Front kick', group: 'Straight', shape: 'front', korean: 'Ap chagi', mma: 'Front kick / teep' },
  { id: 'Side kick', group: 'Straight', shape: 'side', korean: 'Yeop chagi', mma: 'Side kick' },
  { id: 'Back kick', group: 'Straight', shape: 'back', korean: 'Dwi chagi', mma: 'Spinning back kick', spin: true },
  { id: 'Hook kick', group: 'Hook & axe', shape: 'hook', korean: 'Huryeo chagi', mma: 'Hook kick' },
  { id: 'Axe kick', group: 'Hook & axe', shape: 'axe', korean: 'Naeryeo chagi', mma: 'Axe kick' },
  { id: 'Spinning hook kick', group: 'Spinning & jumping', shape: 'hook', korean: 'Dwi huryeo chagi', mma: 'Spinning hook / wheel kick', spin: true },
  { id: 'Jump back kick', group: 'Spinning & jumping', shape: 'back', korean: 'Ttwieo dwi chagi', mma: 'Jumping spinning back kick', spin: true, jump: true, setup: true },
  { id: 'Tornado kick', group: 'Spinning & jumping', shape: 'round', korean: 'Dolgae chagi', mma: 'Tornado / 360 round kick', jump: true, setup: true },
]
export const KICK_TYPES: KickType[] = KICK_SPECS.map(s => s.id)
export const KICK_GROUPS: KickSpec['group'][] = ['Roundhouse', 'Straight', 'Hook & axe', 'Spinning & jumping']
export function kickSpec(id: KickType): KickSpec {
  return KICK_SPECS.find(s => s.id === id) ?? KICK_SPECS[0]
}

export type CoachMode = 'mma' | 'taekwondo'
export const COACH_MODES: { id: CoachMode; short: string; name: string; feedbackTitle: string; voice: string }[] = [
  { id: 'mma', short: 'MMA', name: 'MMA coach', feedbackTitle: 'Corner notes', voice: 'Fight-first: hip turnover, shin through the target, hands home, never get caught on one leg.' },
  { id: 'taekwondo', short: 'TKD', name: 'Taekwondo grand master', feedbackTitle: "Grand Master's corrections", voice: 'Form-first: tight chamber, knee to the target, full snap, retract before you step down.' },
]

// MediaPipe Pose landmark indices
export const LM = {
  nose: 0, lEar: 7, rEar: 8,
  lShoulder: 11, rShoulder: 12, lElbow: 13, rElbow: 14, lWrist: 15, rWrist: 16,
  lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnkle: 27, rAnkle: 28,
  lHeel: 29, rHeel: 30, lFoot: 31, rFoot: 32,
} as const

export const JOINTS = {
  left: { shoulder: 11, elbow: 13, wrist: 15, hip: 23, knee: 25, ankle: 27, heel: 29, foot: 31 },
  right: { shoulder: 12, elbow: 14, wrist: 16, hip: 24, knee: 26, ankle: 28, heel: 30, foot: 32 },
} as const

export const other = (s: Side): Side => (s === 'left' ? 'right' : 'left')
const deg = (r: number) => (r * 180) / Math.PI
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** Feet whose ankles sit within this many leg lengths of the same height count as "both down" for calibration. */
const GROUNDED_LIFT = 0.15
/** A metric read from joints less visible than this is shown but neither scored nor coached on. */
export const CONFIDENCE_MIN = 0.5

function angle3(a: Point, b: Point, c: Point): number {
  const v1 = { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }
  const v2 = { x: c.x - b.x, y: c.y - b.y, z: c.z - b.z }
  const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z
  const m = Math.hypot(v1.x, v1.y, v1.z) * Math.hypot(v2.x, v2.y, v2.z)
  if (m === 0) return 180
  return deg(Math.acos(clamp(dot / m, -1, 1)))
}

export function wrap180(a: number) {
  let r = a % 360
  if (r > 180) r -= 360
  if (r < -180) r += 360
  return r
}

export type Features = {
  t: number
  torso: number
  /** Mean hip→knee→ankle length of both legs in image units (foreshortened when a leg is raised). */
  legLen: number
  /** Ankle height above the other ankle as a fraction of calibrated leg length. Only used to tell "both feet down". */
  lift: Record<Side, number>
  knee: Record<Side, number>
  /** Thigh angle from hanging straight down, in 3D, so a knee lifted toward the camera still reads correctly. */
  thighElev: Record<Side, number>
  elbow: Record<Side, number>
  handHeight: Record<Side, number>
  lean: number
  hipYaw: number
  footDir: Record<Side, number>
  grounded: boolean
  /** Image-space ankle height (0 = top of frame) and the leg length it is compared against, for jump detection. */
  ankleY: Record<Side, number>
  legUnit: number
  /** False when the tracker is guessing that limb (hidden, out of frame, or mistaken for another limb). */
  legOk: Record<Side, boolean>
  armOk: Record<Side, boolean>
  /**
   * Ankle height above the other ankle from the model's 3D estimate, as a fraction of leg length. Coarser than
   * the image reading but blind to perspective, so it still sees a foot that rises while moving toward the camera.
   */
  lift3d: Record<Side, number>
  /** Ankle position in the image (x scaled by the aspect ratio so distances are isotropic, y down). */
  ankle: Record<Side, { x: number; y: number }>
  /** Knee→ankle→toe angle: about 115° standing relaxed, larger = foot pointed, smaller = toes pulled back. */
  footAngle: Record<Side, number>
  /** How clearly each joint group was seen this frame (lowest landmark visibility in the group, 0..1). */
  seen: Seen
}

export type Seen = { leg: Record<Side, number>; foot: Record<Side, number>; arm: Record<Side, number>; torso: number }

export type LimbTrust = { leftLeg: boolean; rightLeg: boolean; leftArm: boolean; rightArm: boolean }

/**
 * Convert one frame of landmarks into scalar features.
 * `image` are normalized image landmarks (0..1, y down), `world` are metric 3D landmarks.
 * `aspect` is the video width / height so image-plane angles are not distorted.
 * `legRef` is the calibrated standing leg length in image units; before calibration the torso length
 * times the reference leg/torso ratio is used instead.
 */
export function extractFeatures(image: Point[], world: Point[], aspect: number, t: number, legRef: number | null = null, trust: LimbTrust | null = null): Features | null {
  if (image.length < 33 || world.length < 33) return null
  const P = (i: number) => ({ x: image[i].x * aspect, y: image[i].y })
  const mid = (a: { x: number; y: number }, b: { x: number; y: number }) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })
  const dist = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(a.x - b.x, a.y - b.y)

  const hipMid = mid(P(LM.lHip), P(LM.rHip))
  const shoulderMid = mid(P(LM.lShoulder), P(LM.rShoulder))
  const torso = dist(shoulderMid, hipMid)
  if (torso < 0.02) return null

  const sides: Side[] = ['left', 'right']
  const lift = { left: 0, right: 0 }
  const knee = { left: 0, right: 0 }
  const thighElev = { left: 0, right: 0 }
  const elbow = { left: 0, right: 0 }
  const handHeight = { left: 0, right: 0 }
  const footDir = { left: 0, right: 0 }
  const footAngle = { left: 0, right: 0 }
  const lift3d = { left: 0, right: 0 }
  const len3 = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)
  const leg3d = (['left', 'right'] as Side[]).reduce((sum, s) => sum + len3(world[JOINTS[s].hip], world[JOINTS[s].knee]) + len3(world[JOINTS[s].knee], world[JOINTS[s].ankle]), 0) / 2 || 1
  const ankle = { left: { x: 0, y: 0 }, right: { x: 0, y: 0 } }
  const seen: Seen = { leg: { left: 0, right: 0 }, foot: { left: 0, right: 0 }, arm: { left: 0, right: 0 }, torso: 0 }
  const vis = (i: number) => image[i].visibility ?? 1
  let legSum = 0

  for (const s of sides) {
    const j = JOINTS[s]
    legSum += dist(P(j.hip), P(j.knee)) + dist(P(j.knee), P(j.ankle))
  }
  const legLen = legSum / 2
  const legUnit = legRef && legRef > 0 ? legRef : torso * REFERENCE.legTorsoRatio

  for (const s of sides) {
    const j = JOINTS[s]
    const o = JOINTS[other(s)]
    lift[s] = (image[o.ankle].y - image[j.ankle].y) / legUnit
    lift3d[s] = (world[o.ankle].y - world[j.ankle].y) / leg3d
    knee[s] = angle3(world[j.hip], world[j.knee], world[j.ankle])
    // World y points down, so a hanging thigh is 0° and a horizontal one 90° whichever way it points.
    const wh = world[j.hip]
    const wk = world[j.knee]
    const v = { x: wk.x - wh.x, y: wk.y - wh.y, z: wk.z - wh.z }
    thighElev[s] = deg(Math.acos(clamp(v.y / (Math.hypot(v.x, v.y, v.z) || 1), -1, 1)))
    elbow[s] = angle3(world[j.shoulder], world[j.elbow], world[j.wrist])
    handHeight[s] = (image[j.shoulder].y - image[j.wrist].y) / torso
    const heel = world[j.heel]
    const toe = world[j.foot]
    footDir[s] = deg(Math.atan2(toe.z - heel.z, toe.x - heel.x))
    footAngle[s] = angle3(world[j.knee], world[j.ankle], toe)
    ankle[s] = P(j.ankle)
    seen.leg[s] = Math.min(vis(j.hip), vis(j.knee), vis(j.ankle))
    seen.foot[s] = Math.min(vis(j.ankle), vis(j.heel), vis(j.foot))
    seen.arm[s] = Math.min(vis(j.shoulder), vis(j.elbow), vis(j.wrist))
  }
  seen.torso = Math.min(vis(LM.lShoulder), vis(LM.rShoulder), vis(LM.lHip), vis(LM.rHip))

  const tv = { x: shoulderMid.x - hipMid.x, y: shoulderMid.y - hipMid.y }
  const lean = deg(Math.acos(clamp(-tv.y / (Math.hypot(tv.x, tv.y) || 1), -1, 1)))
  const lh = world[LM.lHip]
  const rh = world[LM.rHip]
  const hipYaw = deg(Math.atan2(rh.z - lh.z, rh.x - lh.x))
  const grounded = Math.abs(lift.left) < GROUNDED_LIFT

  const ankleY = { left: image[LM.lAnkle].y, right: image[LM.rAnkle].y }
  const legOk = { left: trust?.leftLeg ?? true, right: trust?.rightLeg ?? true }
  const armOk = { left: trust?.leftArm ?? true, right: trust?.rightArm ?? true }

  return { t, torso, legLen, lift, knee, thighElev, elbow, handHeight, lean, hipYaw, footDir, grounded, ankleY, legUnit, legOk, armOk, lift3d, ankle, footAngle, seen }
}

// ---------- Body calibration ----------

/**
 * Learns the user's standing leg length and leg/torso ratio from frames where they are upright with
 * both feet down and both knees nearly straight. Leg length in image units drives the kick-detection
 * thresholds; the ratio corrects the leg-length estimate used for timing targets.
 */
export class Calibration {
  legLen: number | null = null
  torso: number | null = null
  samples = 0
  private sumLeg = 0
  private sumTorso = 0

  static readonly REQUIRED = 15

  get ready() {
    return this.samples >= Calibration.REQUIRED
  }

  get ratio(): number | null {
    return this.legLen && this.torso ? this.legLen / this.torso : null
  }

  /** Feed a frame; returns true when the frame was accepted as a standing sample. */
  update(f: Features): boolean {
    const standing = f.legOk.left && f.legOk.right && f.grounded && f.knee.left > 160 && f.knee.right > 160 && f.lean < 20
    if (!standing) return false
    this.samples += 1
    // First samples average, later ones drift slowly so a changed camera distance re-settles.
    if (this.samples <= Calibration.REQUIRED) {
      this.sumLeg += f.legLen
      this.sumTorso += f.torso
      this.legLen = this.sumLeg / this.samples
      this.torso = this.sumTorso / this.samples
    } else {
      const a = 0.05
      this.legLen = (this.legLen as number) * (1 - a) + f.legLen * a
      this.torso = (this.torso as number) * (1 - a) + f.torso * a
    }
    return true
  }

  reset() {
    this.legLen = null
    this.torso = null
    this.samples = 0
    this.sumLeg = 0
    this.sumTorso = 0
  }
}

/** Per-user context that shapes targets: timing scale from limb length, age band, and stance. */
export type AnalysisContext = {
  timeScale: number
  ageBand: AgeBand
  stance: Stance
  /** Estimated hip-to-floor length, used to turn foot travel in leg lengths into metres per second. */
  legCm: number
}

export const DEFAULT_CONTEXT: AnalysisContext = { timeScale: 1, ageBand: 'adult', stance: 'orthodox', legCm: REFERENCE.heightCm * REFERENCE.legFraction }

// ---------- Metrics, targets and scoring ----------

export type MetricState = 'optimal' | 'close' | 'adjust'
export type MetricKey =
  | 'kneeChamber' | 'kneeLift' | 'chamberTime'
  | 'kneeExt' | 'hipRot' | 'spin' | 'footPivot' | 'supportKnee' | 'footAngle' | 'kickHeight' | 'jumpHeight' | 'timeToImpact'
  | 'reChamber' | 'hookSnap' | 'returnTime' | 'landingLean' | 'hipsReset'
  | 'guardElbow' | 'handHeight' | 'lean'

export type Metric = {
  key: MetricKey
  label: string
  value: number
  unit: '°' | 'ms' | '%'
  target: [number, number]
  targetLabel: string
  tol: number
  weight: number
  state: MetricState
  score: number
  note?: string
  /** Visibility (0..1) of the joints this value was read from, at the frame it was read. */
  confidence: number
  /** True when those joints were not seen clearly: the value is shown but left out of the score and the coaching. */
  lowConfidence: boolean
}

type MetricDef = Omit<Metric, 'value' | 'state' | 'score' | 'note' | 'confidence' | 'lowConfidence'>
type Range = [number, number]

function def(key: MetricKey, label: string, unit: Metric['unit'], target: Range, tol: number, weight: number): MetricDef {
  const targetLabel = `${Math.round(target[0])}–${Math.round(target[1])}${unit === 'ms' ? ' ms' : unit}`
  return { key, label, unit, target, targetLabel, tol, weight }
}

/** Torso lean is scored separately at the chamber and at impact, with different targets. */
type TargetKey = Exclude<MetricKey, 'lean'> | 'leanChamber' | 'leanImpact'
/** A missing entry means the metric does not apply to that technique and is neither shown nor scored. */
type Targets = Partial<Record<TargetKey, MetricDef>>

/**
 * Timing targets are multiples of the reference athlete's running swing time (320 ms for a 154 cm
 * 13-year-old) scaled by the user's leg length and age band, so a taller or longer-legged person is
 * allowed proportionally more time for the same quality of movement.
 */
function timeDef(key: MetricKey, label: string, lo: number, hi: number, tol: number, weight: number, ctx: AnalysisContext): MetricDef {
  const s = REFERENCE.runSwingMs * ctx.timeScale
  return def(key, label, 'ms', [Math.round(lo * s), Math.round(hi * s)], Math.round(tol * s), weight)
}

/**
 * Every target range and weight lives here. Angles: knee 180° = straight leg; thigh/kick height is the
 * thigh's angle from hanging straight down (90° = thigh horizontal); lean is the torso's angle from vertical.
 * Sources for the ranges are listed in TECHNIQUE_SOURCES.md.
 */
function targetsFor(mode: CoachMode, kickType: KickType, ctx: AnalysisContext): Targets {
  const spec = kickSpec(kickType)
  const tkd = mode === 'taekwondo'
  const pick = <T,>(forTkd: T, forMma: T): T => (tkd ? forTkd : forMma)
  const youth = ctx.ageBand === 'youth'
  const masters = ctx.ageBand === 'masters'
  // Masters are not expected to reach the same height; youth must not lock the knee at contact.
  const heightDrop = masters ? 10 : 0
  const lower = (r: Range): Range => [r[0] - heightDrop, r[1]]
  const lockMax = youth ? pick(177, 175) : pick(180, 178)
  const leanTol = masters ? 30 : 25
  const airborne = spec.jump === true
  // Spinning and jumping techniques are allowed more time and a looser guard: the arms drive the turn.
  const pace = (spec.spin ? 1.3 : 1) * (airborne ? 1.1 : 1) * (spec.shape === 'hook' ? 1.15 : 1) * (spec.shape === 'axe' ? 1.25 : 1)
  const guardWeight = spec.spin || airborne ? 0.5 : 1
  const time = (key: MetricKey, label: string, lo: number, hi: number, tol: number, weight: number) =>
    timeDef(key, label, lo, hi * pace, tol * pace, weight, ctx)

  const T: Targets = tkd
    ? {
        chamberTime: time('chamberTime', 'Chamber time', 0.125, 0.69, 0.69, 0.6),
        timeToImpact: time('timeToImpact', 'Time to impact', 0.31, 1.19, 0.94, 0.8),
        returnTime: time('returnTime', 'Return time', 0.25, 2.2, 1.4, 1.0),
        landingLean: def('landingLean', 'Landing posture', '°', [0, 12], 20, 0.7),
        hipsReset: def('hipsReset', 'Hips reset', '°', [0, 25], 35, 0.6),
        guardElbow: def('guardElbow', 'Arm control', '°', [30, 120], 50, 0.3 * guardWeight),
        handHeight: def('handHeight', 'Hand height', '%', [-45, 70], 40, 0.3 * guardWeight),
      }
    : {
        chamberTime: time('chamberTime', 'Chamber time', 0.19, 1.0, 0.94, 0.4),
        timeToImpact: time('timeToImpact', 'Time to impact', 0.375, 1.5, 1.09, 0.5),
        returnTime: time('returnTime', 'Return time', 0.375, 2.5, 1.41, 0.7),
        landingLean: def('landingLean', 'Landing lean', '°', [0, 15], 25, 0.6),
        hipsReset: def('hipsReset', 'Hips reset', '°', [0, 30], 40, 0.5),
        guardElbow: def('guardElbow', 'Guard elbow', '°', [35, 95], 40, 0.7 * guardWeight),
        handHeight: def('handHeight', 'Hand height', '%', [-10, 70], 35, 0.6 * guardWeight),
      }
  // After a spin or a jump the fighter usually lands in a new stance, so "hips back to where they started" is not a fault.
  if (spec.spin || airborne) delete T.hipsReset
  if (airborne) T.jumpHeight = def('jumpHeight', 'Jump height', '%', [10, 60], 12, 0.8)
  // The standing leg is the base of every grounded kick: a soft bend, never a squat. Low kicks and spins sit a little deeper.
  if (!airborne) T.supportKnee = def('supportKnee', pick('Standing leg', 'Support knee'), '°', [spec.low || spec.spin ? 130 : 142, 180], 30, pick(0.5, 0.6))
  // Striking surface. Taekwondo round kicks land with the instep (foot pointed); side and back kicks land with the heel (toes pulled back).
  if (tkd && spec.shape === 'round' && !spec.low && !airborne) T.footAngle = def('footAngle', 'Instep point', '°', [128, 180], 35, 0.4)
  if (spec.shape === 'side' || (spec.shape === 'back' && !airborne)) T.footAngle = def('footAngle', 'Heel lead (foot flex)', '°', [55, 118], 30, spec.shape === 'side' ? 0.5 : 0.4)

  switch (spec.shape) {
    case 'round': {
      const lead = kickType === 'Lead roundhouse'
      const body = kickType === 'Body kick'
      const height = spec.low ? pick<Range>([30, 65], [25, 60]) : lower(body ? pick<Range>([65, 100], [55, 95]) : pick<Range>([85, 130], [70, 115]))
      if (spec.low) {
        // Thigh-height kick: little chamber, the leg swings through slightly bent and chops down into the target.
        T.kneeChamber = def('kneeChamber', pick('Chamber fold', 'Knee chamber'), '°', pick([60, 125], [85, 140]), 40, 0.6)
        T.kneeExt = def('kneeExt', pick('Snap extension', 'Knee extension'), '°', [140, lockMax - 5], 30, 1.0)
        T.leanImpact = def('lean', 'Torso lean', '°', pick([0, 20], [0, 25]), leanTol, 0.7)
        T.footPivot = def('footPivot', pick('Pivot foot turn', 'Support foot pivot'), '°', pick([45, 150], [35, 140]), 45, 0.9)
        T.reChamber = def('reChamber', pick('Snap-back', 'Re-chamber'), '°', [50, 140], 45, 0.5)
      } else {
        T.kneeChamber = tkd ? def('kneeChamber', 'Chamber fold', '°', [40, 95], 35, 1.1) : def('kneeChamber', 'Knee chamber', '°', [50, 105], 40, 1.0)
        // Thai-style kicks land with the knee still ~45° bent and drive through; karate/TKD-style kicks snap to ~15°. Both are valid in MMA.
        T.kneeExt = tkd ? def('kneeExt', 'Snap extension', '°', [155, lockMax], 25, 1.2) : def('kneeExt', 'Knee extension', '°', [130, 172], 30, 1.0)
        T.leanImpact = tkd ? def('lean', 'Torso lean', '°', [0, 25], leanTol, 0.6) : def('lean', 'Torso lean', '°', [0, 35], leanTol, 0.7)
        T.footPivot = tkd ? def('footPivot', 'Pivot foot turn', '°', [30, 180], 45, 0.7) : def('footPivot', 'Support foot pivot', '°', [45, 160], 45, 0.8)
        T.reChamber = tkd ? def('reChamber', 'Snap-back', '°', [30, 90], 40, 1.4) : def('reChamber', 'Re-chamber', '°', [40, 115], 45, 1.0)
      }
      T.kneeLift = def('kneeLift', 'Knee lift', '°', height, pick(25, 30), pick(1.1, 1.0))
      T.leanChamber = def('lean', 'Torso lean', '°', pick([0, 15], [0, 25]), pick(20, 25), 0.4)
      T.hipRot = tkd
        ? def('hipRot', 'Hip rotation', '°', lead ? [35, 120] : [60, 150], 40, 0.9)
        : def('hipRot', 'Hip rotation', '°', lead ? [40, 115] : [55, 135], 40, 1.2)
      T.kickHeight = def('kickHeight', 'Kick height', '°', height, pick(25, 30), pick(1.0, 0.8))
      if (airborne) {
        // Tornado kick: the body has already turned and left the floor, so stance-relative turn and pivot cannot be read.
        delete T.hipRot
        delete T.footPivot
      }
      break
    }
    case 'front': {
      // Ap chagi snaps and retracts; the teep is a knee lift followed by a hip thrust. Hips stay near square.
      T.kneeChamber = def('kneeChamber', pick('Chamber fold', 'Knee chamber'), '°', pick([35, 85], [50, 110]), 40, 1.0)
      T.kneeLift = def('kneeLift', 'Knee lift', '°', lower(pick([80, 125], [70, 115])), 25, 1.2)
      T.leanChamber = def('lean', 'Torso lean', '°', pick([0, 15], [0, 20]), 20, 0.4)
      T.kneeExt = def('kneeExt', pick('Snap extension', 'Leg extension'), '°', pick([160, lockMax], [150, lockMax]), 28, 1.2)
      T.hipRot = def('hipRot', 'Hip square-up', '°', pick([0, 50], [0, 60]), 30, 0.5)
      T.leanImpact = def('lean', 'Torso lean', '°', pick([0, 20], [0, 30]), leanTol, 0.7)
      T.footPivot = def('footPivot', 'Support foot turn', '°', pick([0, 45], [0, 60]), 40, 0.5)
      T.kickHeight = def('kickHeight', 'Kick height', '°', lower(pick([75, 125], [65, 115])), 28, 0.9)
      T.reChamber = def('reChamber', pick('Snap-back', 'Re-chamber'), '°', pick([35, 95], [50, 125]), 40, pick(1.4, 0.8))
      break
    }
    case 'side': {
      // Knee chambers across the body, support heel turns to the target, hip-shoulder-heel finish in one line.
      T.kneeChamber = def('kneeChamber', pick('Chamber fold', 'Knee chamber'), '°', pick([35, 85], [40, 95]), 38, 1.1)
      T.kneeLift = def('kneeLift', 'Knee lift', '°', lower(pick([75, 125], [65, 120])), 28, 1.0)
      T.leanChamber = def('lean', 'Torso lean', '°', pick([0, 25], [0, 30]), 25, 0.3)
      T.kneeExt = def('kneeExt', 'Thrust extension', '°', pick([165, lockMax], [158, lockMax]), 25, 1.3)
      T.hipRot = def('hipRot', 'Hip turn (side-on)', '°', pick([45, 125], [40, 125]), 40, 1.0)
      T.leanImpact = def('lean', 'Torso lean', '°', pick([15, 50], [15, 55]), leanTol, 0.7)
      T.footPivot = def('footPivot', pick('Pivot foot turn', 'Support foot pivot'), '°', pick([100, 180], [80, 180]), 50, 1.1)
      T.kickHeight = def('kickHeight', 'Kick height', '°', lower(pick([75, 120], [65, 115])), 28, 0.9)
      T.reChamber = def('reChamber', pick('Snap-back', 'Re-chamber'), '°', pick([35, 95], [45, 115]), 40, pick(1.2, 0.9))
      break
    }
    case 'back': {
      // Turn, spot the target over the shoulder, tuck the knee past the support knee, thrust the heel straight back.
      T.kneeChamber = def('kneeChamber', pick('Chamber tuck', 'Knee tuck'), '°', [40, 110], 40, 1.0)
      T.leanChamber = def('lean', 'Torso lean', '°', pick([0, 40], [0, 45]), 25, 0.3)
      T.kneeExt = def('kneeExt', 'Thrust extension', '°', pick([160, lockMax], [155, lockMax]), 28, 1.3)
      T.spin = def('spin', 'Body turn', '°', [70, 180], 50, 1.2)
      T.leanImpact = def('lean', 'Torso lean', '°', [0, 55], leanTol, 0.4)
      if (!airborne) T.footPivot = def('footPivot', pick('Pivot foot turn', 'Support foot pivot'), '°', pick([90, 180], [80, 180]), 60, 0.6)
      T.kickHeight = def('kickHeight', 'Kick height', '°', lower([60, 105]), 28, 0.9)
      T.reChamber = def('reChamber', pick('Retraction', 'Re-chamber'), '°', pick([40, 105], [50, 125]), 45, 0.8)
      break
    }
    case 'hook': {
      // Extend like a side kick just past the target, then pull the heel back through it by folding the knee.
      if (spec.spin) {
        T.kneeChamber = def('kneeChamber', pick('Chamber fold', 'Knee chamber'), '°', [50, 150], 40, 0.4)
        T.leanChamber = def('lean', 'Torso lean', '°', [0, 45], 25, 0.3)
        T.spin = def('spin', 'Body turn', '°', [120, 270], 60, 1.2)
        T.leanImpact = def('lean', 'Torso lean', '°', [20, 60], leanTol, 0.7)
        // The MMA wheel kick is often thrown with a nearly straight leg, so the fold is optional there.
        T.hookSnap = def('hookSnap', 'Hook snap', '°', [50, 165], 40, 0.5)
      } else {
        T.kneeChamber = def('kneeChamber', pick('Chamber fold', 'Knee chamber'), '°', pick([35, 90], [40, 100]), 38, 1.0)
        T.kneeLift = def('kneeLift', 'Knee lift', '°', lower(pick([80, 130], [70, 125])), 28, 1.0)
        T.leanChamber = def('lean', 'Torso lean', '°', [0, 30], 25, 0.3)
        T.hipRot = def('hipRot', 'Hip turn (side-on)', '°', pick([45, 130], [40, 130]), 40, 0.9)
        T.leanImpact = def('lean', 'Torso lean', '°', pick([15, 50], [15, 55]), leanTol, 0.7)
        T.footPivot = def('footPivot', pick('Pivot foot turn', 'Support foot pivot'), '°', pick([100, 180], [80, 180]), 50, 1.0)
        T.hookSnap = def('hookSnap', 'Hook snap', '°', [50, 150], 40, 0.7)
      }
      T.kneeExt = def('kneeExt', 'Extension before hook', '°', pick([155, lockMax], [150, lockMax]), 28, 1.1)
      T.kickHeight = def('kickHeight', 'Kick height', '°', lower(pick([90, 140], [80, 135])), 28, 1.0)
      break
    }
    case 'axe': {
      // The leg swings up above the target and the heel is driven down. "Impact" metrics are read at the apex.
      T.leanChamber = def('lean', 'Torso lean', '°', [0, 20], 20, 0.4)
      T.kneeExt = def('kneeExt', 'Leg at the top', '°', pick([150, lockMax], [145, lockMax]), 30, 1.1)
      T.kickHeight = def('kickHeight', 'Apex height', '°', lower(pick([125, 175], [110, 170])), 30, 1.4)
      T.leanImpact = def('lean', 'Torso lean', '°', [0, 35], leanTol, 0.4)
      T.timeToImpact = { ...(T.timeToImpact as MetricDef), label: 'Time to apex' }
      T.returnTime = { ...(T.returnTime as MetricDef), label: 'Downswing time' }
      break
    }
  }
  return T
}

/**
 * Rear/lead techniques depend on which leg actually kicked. If the user threw the other leg,
 * score it as the matching technique and say so, rather than penalising a correct lead kick
 * against rear-leg targets.
 */
export function resolveKickType(requested: KickType, side: Side, stance: Stance): { kickType: KickType; note: string | null } {
  const rearLeg: Side = stance === 'orthodox' ? 'right' : 'left'
  const threwRear = side === rearLeg
  if (requested === 'Rear roundhouse' && !threwRear) {
    return { kickType: 'Lead roundhouse', note: `Thrown with the ${side} (lead) leg, so it was scored as a Lead roundhouse.` }
  }
  if (requested === 'Lead roundhouse' && threwRear) {
    return { kickType: 'Rear roundhouse', note: `Thrown with the ${side} (rear) leg, so it was scored as a Rear roundhouse.` }
  }
  if (requested === 'Switch kick' && threwRear) {
    return { kickType: 'Rear roundhouse', note: `Thrown with the rear leg without a switch, so it was scored as a Rear roundhouse.` }
  }
  return { kickType: requested, note: null }
}

function build(d: MetricDef, value: number, note?: string, confidence = 1): Metric {
  const [lo, hi] = d.target
  const dist = value < lo ? lo - value : value > hi ? value - hi : 0
  const score = clamp(1 - dist / d.tol, 0, 1)
  const state: MetricState = dist === 0 ? 'optimal' : dist < d.tol * 0.5 ? 'close' : 'adjust'
  return { ...d, value: Math.round(value), state, score, note, confidence, lowConfidence: confidence < CONFIDENCE_MIN }
}

/** How far a value sits outside its target range (0 = inside), in the metric's own unit. */
export function metricGap(m: Metric): number {
  return m.value < m.target[0] ? m.target[0] - m.value : m.value > m.target[1] ? m.value - m.target[1] : 0
}

export type FeedbackTone = 'orange' | 'violet' | 'blue' | 'green'
export type Feedback = {
  title: string
  body: string
  tag: string
  tone: FeedbackTone
  key: MetricKey
  phase: Phase
  /** What was measured on this kick and what it was compared with, e.g. "128°" against "155–178°". */
  measured: string
  targetLabel: string
  /** How far outside the target the reading was, in the metric's own unit (0 for praise). */
  gap: number
}

export type ScoreBand = { title: string; body: string }

/** One coach's reading of a kick. */
export type ModeAnalysis = {
  mode: CoachMode
  phases: Record<Phase, Metric[]>
  score: number
  band: ScoreBand
  verdict: string
  feedback: Feedback[]
  /** Share (0..1) of this coach's scoring weight that came from joints seen clearly enough to score. */
  coverage: number
}

/** Facts about how the kick was captured. Shown to the user, never scored. */
export type KickStats = {
  /**
   * Fastest the kicking foot moved before contact, in metres per second across the camera's view.
   * Movement toward or away from the camera is not seen, so this is a floor, not a radar reading.
   */
  footSpeed: number | null
  /** 0..100: share of the kick during which the kicking leg was tracked, weighted by how clearly it was seen. */
  tracking: number
  frames: number
  fps: number
  /** The kicking leg was hidden (usually by the bag) around the moment of contact. */
  contactHidden: boolean
}

export const NO_STATS: KickStats = { footSpeed: null, tracking: 100, frames: 0, fps: 0, contactHidden: false }

export type KickResult = {
  id: number
  side: Side
  /** Technique selected in the UI when the kick was thrown. */
  requestedKickType: KickType
  /** Technique the kick was actually scored as (see resolveKickType). */
  kickType: KickType
  note: string | null
  completedAt: number
  durationMs: number
  analysis: Record<CoachMode, ModeAnalysis>
  stats: KickStats
  /** Plain-language warnings about how far to trust this reading. */
  cautions: string[]
}

export type Snapshot = {
  start: Features
  chamber: Features
  chamberT: number
  extensionStartT: number
  impact: Features
  /** Total body turn (degrees, signed) from stance to the impact frame, unwrapped past 180°. */
  turnAtImpact: number
  recoveryMinKnee: number
  /** Tightest knee fold after full extension while the foot is still near kicking height (hook kicks). */
  hookKnee: number
  recoveryMinElbow: number
  recoveryMinHand: Record<Side, number>
  /** Highest the lower foot got off the floor, as a fraction of leg length. */
  jumpPeak: number
  landing: Features
  baselineHipYaw: number
  baselineFootDir: number
}

function guardMetrics(T: Targets, f: Features): Metric[] {
  // If the tracker lost an arm in this frame, say nothing about the guard rather than score a guess.
  if (!f.armOk.left || !f.armOk.right) return []
  const out: Metric[] = []
  const lowHand: Side = f.handHeight.left < f.handHeight.right ? 'left' : 'right'
  const tightElbow: Side = f.elbow.left < f.elbow.right ? 'left' : 'right'
  const conf = Math.min(f.seen.arm.left, f.seen.arm.right)
  if (T.guardElbow) out.push(build(T.guardElbow, Math.min(f.elbow.left, f.elbow.right), tightElbow, conf))
  if (T.handHeight) out.push(build(T.handHeight, Math.min(f.handHeight.left, f.handHeight.right) * 100, lowHand, conf))
  return out
}

/** Panel order: the MMA coach reads power then defence; the Taekwondo master reads form then speed. */
const ORDER: Record<CoachMode, Record<Phase, MetricKey[]>> = {
  mma: {
    CHAMBER: ['kneeChamber', 'kneeLift', 'guardElbow', 'handHeight', 'lean', 'chamberTime'],
    IMPACT: ['kneeExt', 'hipRot', 'spin', 'lean', 'guardElbow', 'handHeight', 'footPivot', 'supportKnee', 'kickHeight', 'footAngle', 'jumpHeight', 'timeToImpact'],
    RECOVERY: ['hookSnap', 'reChamber', 'returnTime', 'guardElbow', 'handHeight', 'landingLean', 'hipsReset'],
  },
  taekwondo: {
    CHAMBER: ['kneeChamber', 'kneeLift', 'chamberTime', 'lean', 'guardElbow', 'handHeight'],
    IMPACT: ['kneeExt', 'footPivot', 'kickHeight', 'hipRot', 'spin', 'footAngle', 'supportKnee', 'jumpHeight', 'timeToImpact', 'lean', 'guardElbow', 'handHeight'],
    RECOVERY: ['hookSnap', 'reChamber', 'returnTime', 'guardElbow', 'handHeight', 'landingLean', 'hipsReset'],
  },
}

export function analyzeForMode(snap: Snapshot, side: Side, kickType: KickType, mode: CoachMode, ctx: AnalysisContext = DEFAULT_CONTEXT): ModeAnalysis {
  const T = targetsFor(mode, kickType, ctx)
  const c = snap.chamber
  const i = snap.impact
  const l = snap.landing
  const support = other(side)
  const pivot = Math.abs(wrap180(i.footDir[support] - snap.baselineFootDir))
  const hipRot = Math.abs(wrap180(i.hipYaw - snap.baselineHipYaw))
  const hipsReset = Math.abs(wrap180(l.hipYaw - snap.baselineHipYaw))
  const lowHandRec: Side = snap.recoveryMinHand.left < snap.recoveryMinHand.right ? 'left' : 'right'

  const phases: Record<Phase, Metric[]> = { CHAMBER: [], IMPACT: [], RECOVERY: [] }
  // `seen` is how clearly the joints behind a value were visible at the frame it was read from.
  const add = (phase: Phase, d: MetricDef | undefined, value: number, seen = 1, note?: string) => {
    if (d && Number.isFinite(value)) phases[phase].push(build(d, value, note, seen))
  }

  add('CHAMBER', T.kneeChamber, c.knee[side], c.seen.leg[side])
  add('CHAMBER', T.kneeLift, c.thighElev[side], c.seen.leg[side])
  phases.CHAMBER.push(...guardMetrics(T, c))
  add('CHAMBER', T.leanChamber, c.lean, c.seen.torso)
  add('CHAMBER', T.chamberTime, snap.extensionStartT - snap.start.t)

  add('IMPACT', T.kneeExt, i.knee[side], i.seen.leg[side])
  add('IMPACT', T.hipRot, hipRot, i.seen.torso)
  add('IMPACT', T.spin, Math.abs(snap.turnAtImpact), i.seen.torso)
  add('IMPACT', T.leanImpact, i.lean, i.seen.torso)
  phases.IMPACT.push(...guardMetrics(T, i))
  // The standing leg and foot are judged only when the tracker actually sees them, never from a held guess.
  add('IMPACT', T.footPivot, pivot, i.legOk[support] ? i.seen.foot[support] : 0)
  add('IMPACT', T.supportKnee, i.knee[support], i.legOk[support] ? i.seen.leg[support] : 0)
  add('IMPACT', T.kickHeight, i.thighElev[side], i.seen.leg[side])
  add('IMPACT', T.footAngle, i.footAngle[side], i.seen.foot[side])
  add('IMPACT', T.jumpHeight, snap.jumpPeak * 100)
  add('IMPACT', T.timeToImpact, i.t - snap.start.t)

  add('RECOVERY', T.hookSnap, snap.hookKnee)
  add('RECOVERY', T.reChamber, snap.recoveryMinKnee)
  add('RECOVERY', T.returnTime, l.t - i.t)
  add('RECOVERY', T.guardElbow, snap.recoveryMinElbow)
  add('RECOVERY', T.handHeight, Math.min(snap.recoveryMinHand.left, snap.recoveryMinHand.right) * 100, 1, lowHandRec)
  add('RECOVERY', T.landingLean, l.lean, l.seen.torso)
  add('RECOVERY', T.hipsReset, hipsReset, l.seen.torso)

  for (const p of PHASES) {
    const order = ORDER[mode][p]
    phases[p].sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key))
  }

  let wall = 0
  let wsum = 0
  let ssum = 0
  for (const p of PHASES) {
    for (const m of phases[p]) {
      wall += m.weight
      if (m.lowConfidence) continue
      wsum += m.weight
      ssum += m.weight * m.score
    }
  }
  const score = Math.round((ssum / (wsum || 1)) * 100)
  const feedback = buildFeedback(mode, phases, kickType)
  const band = scoreBand(mode, score, kickType)
  return { mode, phases, score, band, verdict: verdict(mode, feedback), feedback, coverage: wall > 0 ? wsum / wall : 0 }
}

/**
 * Says so when the movement plainly belongs to a different family of kick than the one selected, so the
 * user is not coached on a roundhouse after throwing a front kick. Deliberately conservative: body turn is
 * the pose model's noisiest reading, so only large mismatches are reported.
 */
function shapeCaution(snap: Snapshot, kickType: KickType): string | null {
  const spec = kickSpec(kickType)
  if (spec.jump || spec.shape === 'axe' || snap.impact.seen.torso < CONFIDENCE_MIN) return null
  const hipRot = Math.round(Math.abs(wrap180(snap.impact.hipYaw - snap.baselineHipYaw)))
  const turn = Math.round(Math.abs(snap.turnAtImpact))
  if (spec.spin) {
    return turn < 45 ? `Almost no spin was seen (${turn}° of body turn), so this may not have been a ${kickType}. If you threw a different kick, change TECHNIQUE to match.` : null
  }
  if (turn > 200) return `Your body turned ${turn}° before contact, which reads as a spinning kick. If that was the plan, pick it under TECHNIQUE so the advice fits.`
  if (spec.shape === 'front') {
    return hipRot > 80 ? `Your hips turned ${hipRot}° side-on, which reads more like a round or side kick than a front kick. If you threw a different kick, change TECHNIQUE to match.` : null
  }
  return hipRot < 20 ? `Your hips stayed square (${hipRot}° of turn), which reads more like a front kick than a ${kickType}. If you threw a different kick, change TECHNIQUE to match.` : null
}

export function scoreKick(
  snap: Snapshot, side: Side, requested: KickType, id: number, ctx: AnalysisContext = DEFAULT_CONTEXT,
  stats: KickStats = NO_STATS, captureCautions: string[] = [],
): KickResult {
  const { kickType, note } = resolveKickType(requested, side, ctx.stance)
  const analysis = {
    mma: analyzeForMode(snap, side, kickType, 'mma', ctx),
    taekwondo: analyzeForMode(snap, side, kickType, 'taekwondo', ctx),
  }
  const cautions = [...captureCautions]
  if (Math.min(analysis.mma.coverage, analysis.taekwondo.coverage) < 0.6) {
    cautions.push('Several joints were not seen clearly, so part of this kick could not be scored. Greyed-out readings were left out.')
  }
  const shape = shapeCaution(snap, kickType)
  if (shape) cautions.push(shape)
  return {
    id, side, requestedKickType: requested, kickType, note,
    completedAt: snap.landing.t, durationMs: snap.landing.t - snap.start.t,
    analysis, stats, cautions,
  }
}

// ---------- Coach voices ----------

export function scoreBand(mode: CoachMode, score: number, kickType: KickType = 'Rear roundhouse'): ScoreBand {
  if (mode === 'taekwondo') {
    const name = kickSpec(kickType).korean.toLowerCase()
    if (score >= 85) return { title: 'Black belt form', body: 'The technique is clean from chamber to retraction. Now repeat it a thousand times so it is the same under fatigue.' }
    if (score >= 70) return { title: 'Advanced form', body: `The shape of ${name} is correct. Refine the details below and the kick will become effortless.` }
    if (score >= 50) return { title: 'Intermediate form', body: 'The kick is recognisable but the sequence is not yet disciplined. Slow down and perfect each phase in order.' }
    return { title: 'Return to fundamentals', body: 'Practise the chamber and retraction against the wall with no power until the shape is correct.' }
  }
  if (score >= 85) return { title: 'Fight-ready kick', body: 'Kinetic chain is fully connected and you get back to stance safely. Keep drilling it on both legs.' }
  if (score >= 70) return { title: 'Strong foundation', body: 'Power mechanics are mostly there. Clean up the corner notes below before you add speed.' }
  if (score >= 50) return { title: 'Developing', body: 'The core shape is there. Fix the first note and the rest tends to follow.' }
  return { title: 'Back to basics', body: 'Slow it down on the bag. Rebuild the kick one piece at a time: setup, strike, recovery.' }
}

function verdict(mode: CoachMode, feedback: Feedback[]): string {
  const first = feedback.find(f => f.tone !== 'green')
  if (!first) return mode === 'taekwondo' ? 'Nothing to correct on this kick. Again.' : 'Nothing to fix on that one. Run it back.'
  return mode === 'taekwondo'
    ? `First correction: ${first.title.toLowerCase()}.`
    : `Fix this first: ${first.title.toLowerCase()}.`
}

type Text = [title: string, body: string]
type Copy = { low?: Text; high?: Text; good: Text; tag: string; tone: FeedbackTone }
type CopyBook = Record<MetricKey, Copy>
/** Per-technique wording that replaces the general text where the general text would be wrong for that kick. */
type CopyPatch = Partial<Record<MetricKey, Partial<Pick<Copy, 'low' | 'high' | 'good'>>>>
const handName = (s?: string) => (s === 'left' ? 'left' : s === 'right' ? 'right' : 'rear')

const MMA_COPY: CopyBook = {
  kneeChamber: {
    low: ['Open the chamber a touch', 'Heel is pinned to the glute. Keep the shin loaded so it can whip out from the knee.'],
    high: ['Chamber the knee tighter', 'Fold the heel toward the glute before you extend. A tight chamber hides the kick and stores whip.'],
    good: ['Strong chamber', 'Knee fold at the chamber is right where it needs to be for this kick.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  kneeLift: {
    low: ['Lift the knee higher', 'Drive the knee up to the target line before extending. A low knee gives the kick away and it lands under the target.'],
    high: ['Aim the knee at the target', 'The knee is lifting past the target line. Point it where the kick will land.'],
    good: ['Knee on the target line', 'Thigh height at the chamber matches the target for this kick.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  chamberTime: {
    high: ['Stop pausing at the knee', 'You are hanging at the knee lift. Blend lift and extension into one motion or you telegraph it.'],
    good: ['No telegraph', 'Lift-off to extension is quick and hard to read.'],
    tag: 'SPEED', tone: 'blue',
  },
  kneeExt: {
    low: ['Finish the extension', 'The leg is still folded at contact. Let it open through the target so the weight of the leg arrives, not just the foot.'],
    high: ['Do not lock the knee', 'Keep a few degrees of bend at contact. Whip through a missed kick with a locked knee and you blow it out.'],
    good: ['Leg arrives loaded', 'Knee angle at contact is in the power range.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  hipRot: {
    low: ['Turn the hip over', 'Rotate the kicking hip over the support leg so the shin lands flat. Power comes from the hips, not the leg.'],
    high: ['Hips over-rotating', 'You are spinning past the target and showing your back. Stop the hips as the shin lands.'],
    good: ['Hips fully committed', 'Hip turnover at contact is in the power range.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  spin: {
    low: ['Finish the turn', 'You are kicking before the hips have come round, so the leg swings wide. Turn until the heel and hips point at the target, then fire.'],
    high: ['Stop the spin at the target', 'You have over-pivoted, so the hips open and the kick swings off line. Turn only until heel and hips point at the target, then fire straight.'],
    good: ['Turn lines up with the target', 'Your body has turned the right amount when the leg arrives.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  footPivot: {
    low: ['Pivot the support foot', 'Turn the planted heel toward the target to unlock the hip and protect the knee.'],
    high: ['Support foot over-rotating', 'The heel is turning past the target. Pivot only as far as the hips need.'],
    good: ['Clean support-foot pivot', 'The planted foot turns enough to free the hips.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  supportKnee: {
    low: ['Stand tall on the support leg', 'Your standing knee buckles as the kick lands, so the hips sink and the power leaks into the floor. Keep a soft bend, not a squat.'],
    good: ['Solid base', 'The support leg stays long and stable under the kick.'],
    tag: 'BALANCE', tone: 'blue',
  },
  footAngle: {
    low: ['Point the foot', 'The ankle is loose at contact. Point the toes so the foot and shin arrive as one solid line.'],
    high: ['Pull the toes back, lead with the heel', 'The foot is pointed, so the toes arrive first. Flex the ankle and drive the heel into the target.'],
    good: ['Foot set for the strike', 'The ankle is shaped for the striking surface this kick uses.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  kickHeight: {
    low: ['Kick landing low', 'The thigh drops before contact. Keep the knee up through the extension.'],
    high: ['Kick above target line', 'You are kicking higher than the technique needs. Keep the knee on the target line.'],
    good: ['Height on target', 'Impact height matches the technique.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  jumpHeight: {
    low: ['Get off the floor', 'The support foot barely leaves the ground. Drive up off it as you turn so the kick lands while you are still rising.'],
    high: ['Jump less, kick sooner', 'You are spending the jump on height. A lower, faster jump gets the kick there before they move.'],
    good: ['Good lift', 'You clear the floor enough to free the hips for the kick.'],
    tag: 'EXPLOSIVENESS', tone: 'blue',
  },
  timeToImpact: {
    high: ['Faster to contact', 'Floor to contact is slow and easy to read. Commit the hips the moment the foot leaves the ground.'],
    good: ['Quick to contact', 'Lift-off to impact timing is sharp.'],
    tag: 'SPEED', tone: 'blue',
  },
  reChamber: {
    high: ['Re-chamber after contact', 'Snap the foot back to the knee before you plant. A dangling leg gets caught and you end up on your back.'],
    good: ['Clean re-chamber', 'The foot returns to the knee before you plant.'],
    tag: 'RECOVERY', tone: 'blue',
  },
  hookSnap: {
    low: ['Hook, do not collapse', 'The knee folds so far the heel passes behind you. Hook through the target and stop.'],
    high: ['Snap the heel back', 'The leg sweeps through locked straight. Let the knee fold as the heel reaches the target so it whips across instead of pushing.'],
    good: ['Sharp hook', 'The heel snaps back through the target line.'],
    tag: 'HIGH IMPACT', tone: 'orange',
  },
  returnTime: {
    high: ['Get back to stance faster', 'Too long on one leg. That is the easiest counter window in the sport.'],
    good: ['Fast recovery', 'Contact to replant is quick.'],
    tag: 'RECOVERY', tone: 'blue',
  },
  landingLean: {
    high: ['Land upright', 'The torso is still leaning when the foot plants. Bring the shoulders over the hips as you land.'],
    good: ['Balanced landing', 'Torso is upright when the foot plants.'],
    tag: 'BALANCE', tone: 'blue',
  },
  hipsReset: {
    high: ['Square the hips on landing', 'The hips are still turned when you plant. Snap them back to stance as the foot lands.'],
    good: ['Hips reset to stance', 'Hips are square again when the foot plants.'],
    tag: 'BALANCE', tone: 'blue',
  },
  guardElbow: {
    low: ['Elbows folded too tight', 'Open the forearms to vertical so they cover the ribs and jaw.'],
    high: ['Elbows flaring', 'Keep the elbows tucked. Flared elbows open the body to counters.'],
    good: ['Tight guard', 'Elbow angles stay within guard range.'],
    tag: 'DEFENSE', tone: 'violet',
  },
  handHeight: {
    low: ['Keep your {hand} hand home', 'Your {hand} hand drops during the kick. Keep it at the jaw through contact or you eat the counter.'],
    high: ['Hands too high', 'Hands are reaching above the head. Keep them at jaw level.'],
    good: ['Hands stay home', 'Both hands stay at jaw level through the kick.'],
    tag: 'DEFENSE', tone: 'violet',
  },
  lean: {
    low: ['Lean away slightly', 'A small counter-lean away from the kick adds reach and keeps the head off the centre line.'],
    high: ['Too much lean', 'You are falling away from the kick and bleeding power. Keep the shoulders closer to the hips.'],
    good: ['Balanced posture', 'Torso lean is within range.'],
    tag: 'BALANCE', tone: 'blue',
  },
}

const TKD_COPY: CopyBook = {
  kneeChamber: {
    low: ['Chamber folded too deep', 'The heel is pinned behind you. Fold to the hip, not past it, so the snap releases freely.'],
    high: ['Fold the chamber tighter', 'The heel comes to the hip before the leg opens. A loose fold is a slow, visible kick.'],
    good: ['Correct chamber', 'The fold is tight and the knee leads. This is the foundation of every kick.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  kneeLift: {
    low: ['Raise the knee to the target', 'The knee points where the kick lands. Lift it to the target height before the leg opens.'],
    high: ['Knee past the target line', 'Lifting the knee beyond the target wastes time. Aim the knee, then release.'],
    good: ['Knee leads to the target', 'Knee height is correct for this technique.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  chamberTime: {
    high: ['No pause in the chamber', 'Lift and release must be one breath. A pause at the knee shows the opponent your intention.'],
    good: ['Fluid chamber', 'Lift and release flow as one motion.'],
    tag: 'SPEED', tone: 'blue',
  },
  kneeExt: {
    low: ['Complete the snap', 'The leg must open fully at the moment of contact. Power in Taekwondo comes from the whip of the knee, not from pushing.'],
    high: ['Snap, do not lock', 'Open the knee fully but do not drive through it. Lock the knee and you injure yourself.'],
    good: ['Full snap at contact', 'The leg opens completely at the moment of impact.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  hipRot: {
    low: ['Turn the hip over', 'Rotate the hip over the pivot foot so the instep arrives flat on the target.'],
    high: ['Hip turned too far', 'Rotating past the target carries you off balance. Turn only until the kicking hip faces the target.'],
    good: ['Hip rotation correct', 'The hip turns through with the pivot.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  spin: {
    low: ['Complete the turn', 'The head turns first and finds the target; the body follows. You are releasing the kick before the hips have turned to it.'],
    high: ['Turned beyond the target', 'The body has passed the target before the leg arrives. Turn the head, see, then kick along that line.'],
    good: ['Turn is correct', 'The body has turned exactly as far as the kick requires.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  footPivot: {
    low: ['Pivot on the ball of the foot', 'The standing foot must turn with the hip. Without the pivot the hip cannot open and the knee suffers.'],
    high: ['Over-pivoting', 'The standing foot has turned beyond the target. Pivot to the target, no further.'],
    good: ['Clean pivot', 'The standing foot turns with the hip.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  supportKnee: {
    low: ['Standing leg too bent', 'The standing knee collapses at contact. Keep the standing leg long, with only a slight bend, so the hip stays high.'],
    good: ['Stable standing leg', 'The standing leg is long and steady beneath the kick.'],
    tag: 'BALANCE', tone: 'blue',
  },
  footAngle: {
    low: ['Point the instep', 'This kick strikes with the instep. Stretch the ankle until the foot is a straight continuation of the shin.'],
    high: ['Heel leads, toes pulled back', 'This kick strikes with the heel and the blade of the foot. Pull the toes back toward the shin.'],
    good: ['Striking surface correct', 'The foot is shaped correctly for this technique.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  kickHeight: {
    low: ['Hold the height', 'The leg drops before contact. Keep the knee up and the hip open until the snap finishes.'],
    high: ['Above the target', 'Kicking higher than the technique requires. Discipline the height to the target.'],
    good: ['Height disciplined', 'Impact height matches the technique.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  jumpHeight: {
    low: ['Leave the floor', 'A jumping kick is delivered in the air. Spring from the standing leg as you turn.'],
    high: ['Jump for speed, not for show', 'Too much height delays the kick. Jump only as high as the kick requires.'],
    good: ['Correct jump', 'The body is light and the kick is delivered in the air.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  timeToImpact: {
    high: ['Faster from the floor', 'Speed is the essence of Taekwondo. Lift-off to contact must be quicker than the eye can follow.'],
    good: ['Fast kick', 'Lift-off to contact is quick.'],
    tag: 'SPEED', tone: 'blue',
  },
  reChamber: {
    high: ['Snap the leg back', 'After contact the foot returns to the chamber before it touches the floor. The kick is not finished until it is retracted.'],
    good: ['Correct retraction', 'The foot returns to the chamber before you step down.'],
    tag: 'RETRACTION', tone: 'blue',
  },
  hookSnap: {
    low: ['Hook through, then stop', 'The knee collapses past the target. Hook across the target and hold the knee high.'],
    high: ['Let the heel whip across', 'The leg passes through rigid. A straight-leg whip is permitted, but the knee must release at the target so the heel pulls through.'],
    good: ['Correct hook', 'The heel whips across the target.'],
    tag: 'TECHNIQUE', tone: 'orange',
  },
  returnTime: {
    high: ['Return to stance quickly', 'The kick ends in stance, ready for the next technique. Do not linger on one leg.'],
    good: ['Quick return', 'You return to stance promptly.'],
    tag: 'RETRACTION', tone: 'blue',
  },
  landingLean: {
    high: ['Finish upright', 'Land with the spine tall and the eyes on the opponent.'],
    good: ['Upright finish', 'Posture is tall when the foot lands.'],
    tag: 'BALANCE', tone: 'blue',
  },
  hipsReset: {
    high: ['Square the body', 'Return the hips to fighting stance as the foot lands.'],
    good: ['Stance recovered', 'The hips are square again on landing.'],
    tag: 'BALANCE', tone: 'blue',
  },
  guardElbow: {
    low: ['Relax the arms', 'The elbows are folded too tight to the body. Let the arms breathe so they balance the kick.'],
    high: ['Arms flying wide', 'The arms are swinging away from the body. Keep them controlled to balance the rotation.'],
    good: ['Arms controlled', 'The arms support the balance of the kick.'],
    tag: 'FORM', tone: 'violet',
  },
  handHeight: {
    low: ['Control the {hand} arm', 'The {hand} arm swings low. In sport Taekwondo the hands may drop, but they must never swing wild.'],
    high: ['Hands too high', 'Hands raised above the head unbalance the kick.'],
    good: ['Hands controlled', 'The arms stay controlled through the kick.'],
    tag: 'FORM', tone: 'violet',
  },
  lean: {
    low: ['A small lean is permitted', 'A slight lean adds reach, but the spine stays long. Do not collapse.'],
    high: ['Keep the spine tall', 'You are leaning away from the kick. Upright posture keeps you balanced and ready for the next technique.'],
    good: ['Posture correct', 'The spine stays tall through the kick.'],
    tag: 'BALANCE', tone: 'blue',
  },
}

const MMA_PATCH: Partial<Record<KickShape | 'low', CopyPatch>> = {
  low: {
    kneeChamber: {
      low: ['Do not wind up the low kick', 'You are folding the leg like a head kick. Let it swing from the hip with a soft knee; a big chamber is easy to see and check.'],
      high: ['Keep a bend in the swing', 'The leg is swinging in stiff. A slightly bent knee lets the shin whip through the thigh.'],
    },
    kneeExt: {
      low: ['Kick through the leg', 'The knee is still folded at contact, so only the foot arrives. Let the shin extend through their thigh.'],
    },
    kickHeight: {
      low: ['Aim above the knee', 'The kick is landing below the thigh. Bring the shin to the thigh muscle; a shin-on-knee clash hurts you more.'],
      high: ['Chop down into the thigh', 'This is rising like a body kick. Step out, turn the hip over and let the shin come down into the leg.'],
    },
    lean: {
      high: ['Stay over the kick', 'You are leaning back from a low kick. Keep the shoulders over the hips so your weight goes down through the shin.'],
    },
  },
  front: {
    kneeChamber: {
      low: ['Do not over-fold the teep', 'The heel is tucked under you. Lift the knee with the shin hanging, then drive the foot out.'],
      high: ['Knee up before the foot goes out', 'The foot is swinging up from the floor. Lift the knee first, then thrust; a rising swing skids off the target.'],
    },
    kneeLift: {
      low: ['Lift the knee to the target', 'The knee stays low so the kick scoops upward. Bring the knee to target height and push straight through.'],
    },
    kneeExt: {
      low: ['Push the hips through', 'The leg is still bent at contact. Drive the hip forward behind the foot so the teep moves them back.'],
    },
    hipRot: {
      high: ['Keep it a straight line', 'The hips are turning side-on and the kick is becoming a side kick. Keep them facing the target and thrust forward.'],
      good: ['Straight-line thrust', 'Hips stay behind the kick so the force goes straight through the target.'],
    },
    footPivot: {
      high: ['Too much pivot for a front kick', 'The support foot is spinning out. A small turn is enough; more than that takes the hips off line.'],
      good: ['Stable base', 'The support foot stays planted behind the kick.'],
    },
    lean: {
      high: ['Do not fall back off the teep', 'You are leaning so far back the push goes nowhere. Slight lean, hips forward.'],
    },
  },
  side: {
    kneeChamber: {
      high: ['Chamber the knee across your body', 'Bring the knee up tight to the chest with the heel pointing at the target. No chamber, no thrust.'],
    },
    kneeExt: {
      low: ['Thrust all the way through', 'The side kick is a stomp sideways. Extend through the target and land the heel.'],
    },
    hipRot: {
      low: ['Turn side-on', 'Your hips are still facing the target, so this is half a front kick. Roll the hip over until the heel leads.'],
      high: ['Do not turn your back', 'The hips have turned past side-on. Stop when hip, knee and heel are in one line with the target.'],
      good: ['Hip behind the heel', 'Hips are turned side-on so the thrust lines up through the heel.'],
    },
    footPivot: {
      low: ['Turn the support heel to the target', 'The planted foot has to pivot until the heel points at them. Without it the hip cannot get behind the kick.'],
    },
    lean: {
      low: ['Let the shoulders counterbalance', 'You are too upright to get the hip through. Lean away just enough to line shoulder, hip and heel.'],
    },
  },
  back: {
    kneeChamber: {
      low: ['Tuck is too tight', 'The heel is jammed into the glute and the kick stalls. Tuck, brush the knees past each other, and fire.'],
      high: ['Tuck the knee before you thrust', 'The leg is swinging around instead of firing straight. Pull the heel up under you, knees close together, then thrust back like a mule.'],
    },
    kneeExt: {
      low: ['Thrust straight through', 'The leg is still bent at contact. Drive the heel back through the target in a straight line.'],
    },
    lean: {
      low: ['Let the chest tip slightly', 'You are bolt upright at full extension, which shortens the kick. Stay tall through the turn, then let the chest tip a little as the heel goes back.'],
      high: ['Do not dive forward', 'The chest is dropping to the floor and you cannot see the target. Stay tall through the turn and look over the shoulder, never under it.'],
    },
    footPivot: {
      low: ['Turn the lead foot first', 'The spin starts with the front foot turning in so the heel points at the target. That is what lets the hips come round.'],
    },
    kickHeight: {
      high: ['Kick back, not up', 'The leg is rising above the target. The back kick travels straight back at belt-to-ribs height.'],
    },
  },
  hook: {
    kneeChamber: {
      high: ['Chamber like a side kick', 'Bring the knee up across the body first. A hook kick with no chamber is a slow straight-leg swing.'],
    },
    kneeExt: {
      low: ['Reach past the target first', 'Extend the leg just beyond the target, then hook back. Without the reach the heel has nothing to pull through.'],
    },
    hipRot: {
      low: ['Turn side-on', 'The hips are too square for the heel to come across. Turn side-on the same way you would for a side kick.'],
      high: ['Do not over-turn', 'You have turned your back before the hook. Stay side-on so you can see the target and recover.'],
      good: ['Hips side-on', 'Hips are lined up so the heel can travel across the target.'],
    },
    kickHeight: {
      low: ['Keep the knee up through the hook', 'The knee drops as you hook and the heel passes under the target. Hold the thigh at kicking height.'],
    },
  },
  axe: {
    kneeExt: {
      low: ['Straighten the leg at the top', 'The knee is bent at the apex, so the heel has no length to fall from. Reach the heel up, then drop it.'],
    },
    kickHeight: {
      low: ['Get the heel above the target', 'The leg is not rising high enough to come down on anything. Swing it up past head height before you chop.'],
      high: ['Enough height', 'You are swinging higher than you need and it costs time. Clear the target, then come down.'],
      good: ['Heel clears the target', 'The leg rises high enough to drop the heel onto the target.'],
    },
    lean: {
      high: ['Stay tall as the leg rises', 'You are tipping back to get the leg up. Keep the hips under you so the downswing has your weight behind it.'],
    },
    timeToImpact: {
      high: ['Faster to the top', 'The upswing is slow. Swing the leg up in one motion; the axe kick only works if they do not see it rise.'],
    },
    returnTime: {
      high: ['Drive the heel down', 'The leg is drifting down. Pull the heel down hard with the hamstring; the downswing is the strike.'],
      good: ['Hard downswing', 'The heel comes down fast from the top.'],
    },
  },
}

const TKD_PATCH: Partial<Record<KickShape | 'low', CopyPatch>> = {
  low: {
    kneeExt: {
      low: ['Open the leg at contact', 'Even a low dollyeo chagi finishes with the leg opening. Do not push with a bent knee.'],
    },
    kickHeight: {
      high: ['This is the low section', 'The kick has risen to the trunk. Keep the knee on the low target line.'],
    },
  },
  front: {
    kneeChamber: {
      high: ['Fold before you snap', 'In ap chagi the knee rises folded and the foot is hidden under it. Swinging the foot up from the floor is not a kick.'],
    },
    kneeLift: {
      low: ['Knee higher than the target', 'The knee rises first and points at the target. From there the foot snaps straight out with the ball of the foot.'],
    },
    hipRot: {
      high: ['Keep the hips square', 'Ap chagi travels straight forward. Your hips are turning to the side.'],
      good: ['Hips square', 'The hips face the target and the kick travels straight.'],
    },
    footPivot: {
      high: ['Standing foot stays quiet', 'The standing foot turns too far for ap chagi. A small turn only.'],
      good: ['Standing foot steady', 'The base is quiet beneath the kick.'],
    },
    lean: {
      high: ['Do not lean back', 'The body falls away from the kick. Keep the spine tall and send the hip forward.'],
    },
  },
  side: {
    kneeChamber: {
      high: ['Bring the knee to the chest', 'Yeop chagi begins with the knee folded tight across the body and the foot blade aimed at the target.'],
    },
    kneeExt: {
      low: ['Thrust to full length', 'Yeop chagi is a thrust, not a flick. The leg drives out straight and the foot blade and heel strike.'],
    },
    hipRot: {
      low: ['Turn the hip over', 'The hip is not turned over, so the toes point up and this becomes a front kick. Turn until the heel leads and the toes point across or down.'],
      high: ['Turned past side-on', 'The back is showing. Stop when shoulder, hip and heel form one line to the target.'],
      good: ['One line to the target', 'Shoulder, hip and heel are aligned behind the kick.'],
    },
    footPivot: {
      low: ['Heel of the standing foot to the target', 'Pivot on the ball of the foot until the standing heel points at the target. This is what puts the hip behind the kick.'],
    },
    lean: {
      low: ['Allow the body to counterbalance', 'Standing fully upright blocks the hip. Incline the body along the line of the kick.'],
      high: ['Do not fall away', 'The head has dropped too far. Shoulder, hip and heel stay in one line and the eyes stay on the target.'],
    },
  },
  back: {
    kneeChamber: {
      low: ['Do not stall in the tuck', 'The heel is held too long against the body. Tuck and release in one motion.'],
      high: ['Knees brush, then thrust', 'In dwi chagi the kicking knee passes close to the standing knee and the foot travels straight back. Your leg is swinging wide.'],
    },
    kneeExt: {
      low: ['Thrust to full length', 'Drive the heel straight back until the leg is long. The power is in the straight line.'],
    },
    lean: {
      low: ['Incline the body a little', 'As the heel goes back the chest may incline slightly away from the target. Fully upright, the kick is short.'],
      high: ['Eyes on the target', 'The body has dropped too far. Look over the shoulder and keep the target in sight through the kick.'],
    },
    footPivot: {
      low: ['Turn the front foot first', 'The turn begins from the front foot: the heel turns toward the target, then the head, then the kick.'],
    },
    kickHeight: {
      high: ['Straight back to the trunk', 'Dwi chagi is aimed at the trunk protector. The leg is rising above it.'],
    },
  },
  hook: {
    kneeChamber: {
      high: ['Chamber as for yeop chagi', 'Huryeo chagi begins from the same folded knee as the side kick. Without it the opponent reads the swing.'],
    },
    kneeExt: {
      low: ['Extend beside the target', 'The leg first opens just past the target. Only then does the heel hook back across it.'],
    },
    hipRot: {
      low: ['Turn the hip side-on', 'The hip is too square. Turn it over as in yeop chagi so the heel can travel across.'],
      high: ['Do not over-turn', 'The back is to the target before the hook. Stay side-on.'],
      good: ['Hip side-on', 'The hip is turned correctly for the heel to cross the target.'],
    },
    kickHeight: {
      low: ['Hold the knee high', 'The knee falls as the leg hooks. The thigh stays at the height of the target until the foot has passed through.'],
    },
  },
  axe: {
    kneeExt: {
      low: ['Lengthen the leg at the top', 'At the highest point the leg is long. From there the heel falls.'],
    },
    kickHeight: {
      low: ['Raise the foot above the head', 'Naeryeo chagi comes down onto the target. The foot must first rise above it.'],
      high: ['Sufficient height', 'The leg rises further than the target requires. Height beyond the target is time lost.'],
      good: ['Foot above the target', 'The leg rises above the target before it descends.'],
    },
    lean: {
      high: ['Do not lean back', 'The body tips backward to raise the leg. Keep the hips beneath you and the spine tall.'],
    },
    timeToImpact: {
      high: ['Raise the leg in one motion', 'The lift is slow and visible. The leg rises in a single motion.'],
    },
    returnTime: {
      high: ['Bring the heel down sharply', 'The leg is lowered, not struck downward. Pull the heel down through the target.'],
      good: ['Sharp descent', 'The heel is driven down from the top.'],
    },
  },
}

const COPY: Record<CoachMode, CopyBook> = { mma: MMA_COPY, taekwondo: TKD_COPY }
const PATCH: Record<CoachMode, Partial<Record<KickShape | 'low', CopyPatch>>> = { mma: MMA_PATCH, taekwondo: TKD_PATCH }
const PRAISE_TAG: Record<CoachMode, string> = { mma: 'ON TARGET', taekwondo: 'WELL DONE' }

function copyFor(mode: CoachMode, kickType: KickType, key: MetricKey): Copy {
  const spec = kickSpec(kickType)
  const base = COPY[mode][key]
  const patch = PATCH[mode][spec.low ? 'low' : spec.shape]?.[key]
  return patch ? { ...base, ...patch } : base
}

function fill(text: string, m: Metric) {
  return text.replace(/\{hand\}/g, handName(m.note))
}

export function buildFeedback(mode: CoachMode, phases: Record<Phase, Metric[]>, kickType: KickType = 'Rear roundhouse'): Feedback[] {
  const all: { m: Metric; phase: Phase; priority: number }[] = []
  // A reading taken from joints that were not clearly visible is never turned into advice.
  for (const p of PHASES) for (const m of phases[p]) if (!m.lowConfidence) all.push({ m, phase: p, priority: m.weight * (1 - m.score) })
  all.sort((a, b) => b.priority - a.priority)
  const measured = (m: Metric) => `${m.value}${m.unit === 'ms' ? ' ms' : m.unit}`

  const out: Feedback[] = []
  const used = new Set<string>()
  for (const { m, phase } of all) {
    if (m.state === 'optimal' || out.length >= 3) break
    const copy = copyFor(mode, kickType, m.key)
    const dir = m.value < m.target[0] ? 'low' : 'high'
    const text = copy[dir]
    if (!text || used.has(m.key)) continue
    used.add(m.key)
    out.push({ title: fill(text[0], m), body: fill(text[1], m), tag: copy.tag, tone: copy.tone, key: m.key, phase, measured: measured(m), targetLabel: m.targetLabel, gap: metricGap(m) })
  }

  const goods = all.filter(x => x.m.state === 'optimal').sort((a, b) => b.m.weight - a.m.weight)
  for (const { m, phase } of goods) {
    if (out.length >= 3) break
    if (used.has(m.key)) continue
    used.add(m.key)
    const copy = copyFor(mode, kickType, m.key)
    out.push({ title: copy.good[0], body: copy.good[1], tag: PRAISE_TAG[mode], tone: 'green', key: m.key, phase, measured: measured(m), targetLabel: m.targetLabel, gap: metricGap(m) })
  }
  return out
}

/**
 * How one piece of advice compares with the same reading on an earlier kick of the same technique,
 * so the notes visibly move from kick to kick instead of repeating word for word.
 */
export function feedbackTrend(item: Feedback, earlier: ModeAnalysis | null, earlierId: number): string | null {
  if (!earlier) return null
  const now = item.gap
  const before = earlier.phases[item.phase].find(m => m.key === item.key && !m.lowConfidence)
  if (!before) return null
  const was = metricGap(before)
  const unit = before.unit === 'ms' ? ' ms' : before.unit
  if (item.tone === 'green') return was > 0 ? `Fixed since kick ${earlierId}` : `Held from kick ${earlierId}`
  if (was === 0) return `New on this kick (fine on kick ${earlierId})`
  const change = Math.round(Math.abs(now - was))
  if (change < 3) return `Same as kick ${earlierId}`
  return now < was ? `${change}${unit} closer than kick ${earlierId}` : `${change}${unit} further off than kick ${earlierId}`
}

// ---------- Vital joints per technique ----------

export type LivePhase = 'IDLE' | Phase

export type JointRole =
  | 'kickHip' | 'kickKnee' | 'kickAnkle' | 'kickFoot'
  | 'supportKnee' | 'supportFoot'
  | 'hips' | 'shoulders' | 'hands'

export const ROLE_LABEL: Record<JointRole, string> = {
  kickHip: 'KICK HIP', kickKnee: 'KICK KNEE', kickAnkle: 'KICK ANKLE', kickFoot: 'KICK FOOT',
  supportKnee: 'SUPPORT KNEE', supportFoot: 'SUPPORT FOOT',
  hips: 'HIPS', shoulders: 'SHOULDERS', hands: 'HANDS',
}

/**
 * The joints that decide each technique in each phase. They are what the on-screen overlay highlights,
 * what the scored readings for that phase are taken from, and what tracking quality is judged on.
 */
const VITAL: Record<KickShape, Record<Phase, JointRole[]>> = {
  round: {
    CHAMBER: ['kickKnee', 'kickHip', 'supportFoot', 'hands'],
    IMPACT: ['kickHip', 'kickKnee', 'kickAnkle', 'supportFoot', 'supportKnee', 'hands'],
    RECOVERY: ['kickKnee', 'kickAnkle', 'supportKnee', 'hands'],
  },
  front: {
    CHAMBER: ['kickKnee', 'kickHip', 'hands'],
    IMPACT: ['kickKnee', 'kickAnkle', 'hips', 'supportKnee', 'shoulders'],
    RECOVERY: ['kickKnee', 'kickAnkle', 'hands'],
  },
  side: {
    CHAMBER: ['kickKnee', 'kickHip', 'supportFoot'],
    IMPACT: ['kickHip', 'kickKnee', 'kickFoot', 'supportFoot', 'shoulders'],
    RECOVERY: ['kickKnee', 'supportKnee', 'hands'],
  },
  back: {
    CHAMBER: ['kickKnee', 'hips', 'shoulders', 'supportFoot'],
    IMPACT: ['kickKnee', 'kickFoot', 'hips', 'supportFoot'],
    RECOVERY: ['kickKnee', 'supportKnee', 'shoulders'],
  },
  hook: {
    CHAMBER: ['kickKnee', 'kickHip', 'supportFoot'],
    IMPACT: ['kickKnee', 'kickAnkle', 'kickHip', 'supportFoot'],
    RECOVERY: ['kickKnee', 'kickAnkle', 'hands'],
  },
  axe: {
    CHAMBER: ['kickHip', 'kickKnee', 'shoulders'],
    IMPACT: ['kickAnkle', 'kickKnee', 'kickHip', 'supportKnee'],
    RECOVERY: ['kickAnkle', 'supportKnee', 'shoulders'],
  },
}

/** Between kicks the chamber set is shown, since that is what the next kick is judged on first. */
export function vitalRoles(kickType: KickType, phase: LivePhase): JointRole[] {
  return VITAL[kickSpec(kickType).shape][phase === 'IDLE' ? 'CHAMBER' : phase]
}

export type VitalMark = { index: number; kind: 'kick' | 'support' | 'body' }

export function vitalMarks(kickType: KickType, phase: LivePhase, kickSide: Side): VitalMark[] {
  const k = JOINTS[kickSide]
  const s = JOINTS[other(kickSide)]
  const out: VitalMark[] = []
  const put = (kind: VitalMark['kind'], ...indices: number[]) => { for (const index of indices) out.push({ index, kind }) }
  for (const role of vitalRoles(kickType, phase)) {
    if (role === 'kickHip') put('kick', k.hip)
    else if (role === 'kickKnee') put('kick', k.knee)
    else if (role === 'kickAnkle') put('kick', k.ankle)
    else if (role === 'kickFoot') put('kick', k.heel, k.foot)
    else if (role === 'supportKnee') put('support', s.knee)
    else if (role === 'supportFoot') put('support', s.heel, s.foot)
    else if (role === 'hips') put('body', LM.lHip, LM.rHip)
    else if (role === 'shoulders') put('body', LM.lShoulder, LM.rShoulder)
    else put('body', LM.lWrist, LM.rWrist)
  }
  return out
}

/** Which leg a technique is normally thrown with, used to aim the overlay before the kick starts. */
export function expectedKickSide(kickType: KickType, stance: Stance): Side {
  const rear: Side = stance === 'orthodox' ? 'right' : 'left'
  return kickType === 'Lead roundhouse' || kickType === 'Switch kick' ? other(rear) : rear
}

