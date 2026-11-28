// Landmark stabiliser. Pure logic (no DOM or MediaPipe imports) so it can be unit tested in Node.
//
// The pose model always returns 33 landmarks, even for limbs it cannot see. When the legs are cut off
// by the frame, hidden behind the body, or a hand passes in front of a raised foot, it guesses, and
// the guess often lands on an arm. This module decides per limb whether the model's answer can be
// trusted, holds the last trusted position when it cannot, and removes jitter from the rest.

export type Point = { x: number; y: number; z: number; visibility?: number }
export type Limb = 'leftLeg' | 'rightLeg' | 'leftArm' | 'rightArm'
export const LIMBS: Limb[] = ['leftLeg', 'rightLeg', 'leftArm', 'rightArm']

type LimbDef = {
  /** Proximal → distal chain used for visibility and bone-length checks. */
  chain: [number, number, number]
  /** Landmarks frozen while the limb is untrusted (the root joint belongs to the torso). */
  owned: number[]
}

const LIMB_DEFS: Record<Limb, LimbDef> = {
  leftLeg: { chain: [23, 25, 27], owned: [25, 27, 29, 31] },
  rightLeg: { chain: [24, 26, 28], owned: [26, 28, 30, 32] },
  leftArm: { chain: [11, 13, 15], owned: [13, 15, 17, 19, 21] },
  rightArm: { chain: [12, 14, 16], owned: [14, 16, 18, 20, 22] },
}

/** A limb becomes trusted above TRUST_ON and stays trusted until it falls below TRUST_OFF. */
const TRUST_ON = 0.6
const TRUST_OFF = 0.35
/**
 * The leg that is mid-kick is held to a looser standard: at contact the shin and foot are often blurred or
 * half hidden by the bag, and dropping the leg there would throw the whole kick away. Its hip and knee must
 * still be seen, its bones must still be a believable length, and it must still be inside the frame.
 */
const FOCUS_ON = 0.35
const FOCUS_OFF = 0.2
const FOCUS_ANKLE_BONUS = 0.15
/** Landmarks this far outside the image are extrapolated by the model, not seen. */
const FRAME_MARGIN = 0.06
/** World-space bone length may differ from the learned length by this factor before it is rejected. */
const BONE_MIN = 0.6
const BONE_MAX = 1.5
const BONE_SAMPLES = 12
/** An ankle and a wrist closer than this (in torso lengths) are treated as one blob claimed twice. */
const OVERLAP_TORSO = 0.16

/** One Euro filter: heavy smoothing when still, almost none when moving fast, so kick peaks are not delayed. */
class OneEuro {
  private x: number | null = null
  private raw = 0
  private dx = 0
  private t = 0
  private minCutoff: number
  private beta: number

  constructor(minCutoff: number, beta: number) {
    this.minCutoff = minCutoff
    this.beta = beta
  }

  private static alpha(cutoff: number, dt: number) {
    const tau = 1 / (2 * Math.PI * cutoff)
    return 1 / (1 + tau / dt)
  }

  filter(value: number, tSec: number): number {
    if (this.x === null) {
      this.x = value
      this.raw = value
      this.t = tSec
      this.dx = 0
      return value
    }
    const dt = Math.max(1e-3, tSec - this.t)
    this.t = tSec
    // Speed comes from the raw signal with a fast filter, so the cutoff opens within a frame of a kick starting.
    const rawDx = (value - this.raw) / dt
    this.raw = value
    this.dx += OneEuro.alpha(8, dt) * (rawDx - this.dx)
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx)
    this.x += OneEuro.alpha(cutoff, dt) * (value - this.x)
    return this.x
  }

  reset() {
    this.x = null
  }
}

type Filters = { ix: OneEuro; iy: OneEuro; wx: OneEuro; wy: OneEuro; wz: OneEuro }

export type StableFrame = {
  /** Smoothed image landmarks. Landmarks of untrusted limbs keep their last trusted position and get visibility 0. */
  image: Point[]
  world: Point[]
  trusted: Record<Limb, boolean>
  /** Milliseconds each limb has gone without a trusted reading (0 when trusted). */
  staleMs: Record<Limb, number>
  /** Why a limb is untrusted, for on-screen guidance. */
  reason: Record<Limb, 'ok' | 'hidden' | 'out-of-frame' | 'implausible' | 'overlap'>
}

const dist3 = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)

export class PoseStabilizer {
  private filters: Filters[] = []
  /** Limb currently throwing a kick, if any. Set by the caller each frame from the kick tracker. */
  focus: Limb | null = null
  private trusted: Record<Limb, boolean> = { leftLeg: false, rightLeg: false, leftArm: false, rightArm: false }
  private lastTrustedAt: Record<Limb, number> = { leftLeg: -1, rightLeg: -1, leftArm: -1, rightArm: -1 }
  private heldImage: (Point | null)[] = []
  private heldWorld: (Point | null)[] = []
  /** Learned world-space bone lengths [proximal, distal] per limb. */
  private bones: Record<Limb, { a: number; b: number; n: number }> = {
    leftLeg: { a: 0, b: 0, n: 0 }, rightLeg: { a: 0, b: 0, n: 0 },
    leftArm: { a: 0, b: 0, n: 0 }, rightArm: { a: 0, b: 0, n: 0 },
  }

  constructor() {
    for (let i = 0; i < 33; i++) {
      // Image coordinates are 0..1, world coordinates are metres; the speed gains differ accordingly.
      this.filters.push({
        ix: new OneEuro(2, 20), iy: new OneEuro(2, 20),
        wx: new OneEuro(2, 8), wy: new OneEuro(2, 8), wz: new OneEuro(1.5, 8),
      })
      this.heldImage.push(null)
      this.heldWorld.push(null)
    }
  }

  reset() {
    for (const f of this.filters) { f.ix.reset(); f.iy.reset(); f.wx.reset(); f.wy.reset(); f.wz.reset() }
    for (const l of LIMBS) {
      this.trusted[l] = false
      this.lastTrustedAt[l] = -1
      this.bones[l] = { a: 0, b: 0, n: 0 }
    }
    this.focus = null
    this.heldImage.fill(null)
    this.heldWorld.fill(null)
  }

  update(image: Point[], world: Point[], tMs: number): StableFrame | null {
    if (image.length < 33 || world.length < 33) return null
    const tSec = tMs / 1000
    const reason = {} as StableFrame['reason']
    const torso = Math.hypot(
      (image[11].x + image[12].x - image[23].x - image[24].x) / 2,
      (image[11].y + image[12].y - image[23].y - image[24].y) / 2,
    )

    // 1. Judge every limb on the raw model output.
    for (const limb of LIMBS) {
      const [p, m, d] = LIMB_DEFS[limb].chain
      const focused = this.focus === limb
      const vis = Math.min(image[p].visibility ?? 1, image[m].visibility ?? 1, (image[d].visibility ?? 1) + (focused ? FOCUS_ANKLE_BONUS : 0))
      const inFrame = [m, d].every(i => {
        const q = image[i]
        return q.x > -FRAME_MARGIN && q.x < 1 + FRAME_MARGIN && q.y > -FRAME_MARGIN && q.y < 1 + FRAME_MARGIN
      })
      const a = dist3(world[p], world[m])
      const b = dist3(world[m], world[d])
      const ref = this.bones[limb]
      const boneOk = ref.n < BONE_SAMPLES || (
        a > ref.a * BONE_MIN && a < ref.a * BONE_MAX && b > ref.b * BONE_MIN && b < ref.b * BONE_MAX
      )
      const threshold = focused ? (this.trusted[limb] ? FOCUS_OFF : FOCUS_ON) : this.trusted[limb] ? TRUST_OFF : TRUST_ON
      reason[limb] = !inFrame ? 'out-of-frame' : vis < threshold ? 'hidden' : !boneOk ? 'implausible' : 'ok'

      // Learn bone lengths only from clearly seen frames so a bad guess never becomes the reference.
      if (inFrame && vis > 0.8 && boneOk) {
        ref.n += 1
        const k = ref.n <= BONE_SAMPLES ? 1 / ref.n : 0.02
        ref.a += k * (a - ref.a)
        ref.b += k * (b - ref.b)
      }
    }

    // 2. A wrist and an ankle reported at the same spot means one of them was guessed from the other.
    //    Keep the more visible one and distrust the other limb.
    if (torso > 0.02) {
      const legs: [Limb, number][] = [['leftLeg', 27], ['rightLeg', 28]]
      const arms: [Limb, number][] = [['leftArm', 15], ['rightArm', 16]]
      for (const [leg, ankle] of legs) {
        for (const [arm, wrist] of arms) {
          const gap = Math.hypot(image[ankle].x - image[wrist].x, image[ankle].y - image[wrist].y) / torso
          if (gap > OVERLAP_TORSO) continue
          const av = image[ankle].visibility ?? 1
          const wv = image[wrist].visibility ?? 1
          if (av < 0.85 && av <= wv) { if (reason[leg] === 'ok') reason[leg] = 'overlap' }
          else if (wv < 0.85 && wv < av) { if (reason[arm] === 'ok') reason[arm] = 'overlap' }
        }
      }
    }

    // 3. Smooth trusted landmarks, freeze untrusted ones.
    const frozen = new Set<number>()
    const trusted = {} as Record<Limb, boolean>
    const staleMs = {} as Record<Limb, number>
    for (const limb of LIMBS) {
      const ok = reason[limb] === 'ok'
      if (ok && !this.trusted[limb]) {
        // Coming back from a guess: restart the filters so the limb does not slide in from the stale spot.
        for (const i of LIMB_DEFS[limb].owned) {
          const f = this.filters[i]
          f.ix.reset(); f.iy.reset(); f.wx.reset(); f.wy.reset(); f.wz.reset()
        }
      }
      this.trusted[limb] = ok
      trusted[limb] = ok
      if (ok) this.lastTrustedAt[limb] = tMs
      staleMs[limb] = ok ? 0 : this.lastTrustedAt[limb] < 0 ? Infinity : tMs - this.lastTrustedAt[limb]
      if (!ok) for (const i of LIMB_DEFS[limb].owned) frozen.add(i)
    }

    const outImage: Point[] = new Array(33)
    const outWorld: Point[] = new Array(33)
    for (let i = 0; i < 33; i++) {
      if (frozen.has(i)) {
        const hi = this.heldImage[i]
        const hw = this.heldWorld[i]
        outImage[i] = { ...(hi ?? image[i]), visibility: 0 }
        outWorld[i] = { ...(hw ?? world[i]), visibility: 0 }
        continue
      }
      const f = this.filters[i]
      const im = { x: f.ix.filter(image[i].x, tSec), y: f.iy.filter(image[i].y, tSec), z: image[i].z, visibility: image[i].visibility }
      const wo = { x: f.wx.filter(world[i].x, tSec), y: f.wy.filter(world[i].y, tSec), z: f.wz.filter(world[i].z, tSec), visibility: world[i].visibility }
      outImage[i] = im
      outWorld[i] = wo
      this.heldImage[i] = im
      this.heldWorld[i] = wo
    }

    return { image: outImage, world: outWorld, trusted, staleMs, reason }
  }
}
