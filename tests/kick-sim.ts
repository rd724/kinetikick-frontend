// Kick-tracker regression check. Run with:  node tests/kick-sim.ts
//
// A synthetic athlete: builds the 33 pose landmarks from joint angles, projects them through a pinhole
// camera, and runs them through the real stabiliser → feature extraction → kick tracker. It covers kicks in
// the air, kicks stopped by a bag, a leg hidden by the bag, footwork that must not count, and so on.
// It checks the logic only. The landmarks are clean geometry plus jitter, not the pose model's output on
// real video, so a pass here does not prove the app reads a real kick correctly.
import * as A from '../src/pose/analysis.ts'
import * as T from '../src/pose/tracker.ts'
import * as S from '../src/pose/stabilize.ts'

type V = { x: number; y: number; z: number }
const add = (a: V, b: V): V => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z })
const mul = (a: V, k: number): V => ({ x: a.x * k, y: a.y * k, z: a.z * k })
const rad = (d: number) => (d * Math.PI) / 180
const DOWN: V = { x: 0, y: 1, z: 0 }

/** One leg: thigh elevation from hanging (deg), azimuth of the lift (0 = +x, 90 = away from camera), knee angle, foot point 0..1. */
type Leg = { elev: number; az: number; knee: number; point: number }
type Pose = {
  left: Leg; right: Leg
  yaw: number     // hips + shoulders turn about vertical
  lean: number    // torso lean toward -x, degrees
  px: number; pz: number; py: number // pelvis position in the room (m); py < 0 = off the floor
  vis: Partial<Record<'leftLeg' | 'rightLeg', number>>
}

const THIGH = 0.42, SHIN = 0.42, HIPW = 0.1, SHW = 0.18, TORSO = 0.5
const ASPECT = 16 / 9
const CAM = { dist: 3.2, y: -0.2, f: 1.24 } // camera 3.2 m in front, 20 cm above hip height

function leg(hip: V, l: Leg) {
  const h: V = { x: Math.cos(rad(l.az)), y: 0, z: Math.sin(rad(l.az)) }
  const dir = (e: number): V => add(mul(h, Math.sin(rad(e))), mul(DOWN, Math.cos(rad(e))))
  const knee = add(hip, mul(dir(l.elev), THIGH))
  const shinDir = dir(l.elev - (180 - l.knee))
  const ankle = add(knee, mul(shinDir, SHIN))
  // Standing foot points toward the camera and slightly down; a pointed foot continues the shin.
  const flat: V = { x: 0, y: 0.35, z: -0.94 }
  const fd = add(mul(flat, 1 - l.point), mul(shinDir, l.point))
  const n = Math.hypot(fd.x, fd.y, fd.z) || 1
  const toe = add(ankle, mul(fd, 0.18 / n))
  const heel = add(ankle, { x: 0, y: 0.05, z: 0.04 })
  return { knee, ankle, heel, toe }
}

function landmarks(p: Pose) {
  const c = Math.cos(rad(p.yaw)), s = Math.sin(rad(p.yaw))
  const side = (w: number): V => ({ x: w * c, y: 0, z: w * s })
  const lHip = side(HIPW), rHip = side(-HIPW)
  const up: V = { x: -Math.sin(rad(p.lean)), y: -Math.cos(rad(p.lean)), z: 0 }
  const chest = mul(up, TORSO)
  const lSh = add(chest, side(SHW)), rSh = add(chest, side(-SHW))
  const L = leg(lHip, p.left), R = leg(rHip, p.right)
  const arm = (sh: V, sgn: number) => {
    const elbow = add(sh, { x: sgn * 0.06, y: 0.24, z: -0.06 })
    const wrist = add(elbow, { x: -sgn * 0.04, y: -0.2, z: -0.14 })
    return { elbow, wrist }
  }
  const la = arm(lSh, 1), ra = arm(rSh, -1)
  const head = add(chest, mul(up, 0.2))
  const pts: V[] = new Array(33).fill(null).map(() => head)
  pts[0] = add(head, { x: 0, y: 0, z: -0.1 })
  pts[7] = add(head, { x: 0.08, y: 0, z: 0 }); pts[8] = add(head, { x: -0.08, y: 0, z: 0 })
  pts[11] = lSh; pts[12] = rSh; pts[13] = la.elbow; pts[14] = ra.elbow; pts[15] = la.wrist; pts[16] = ra.wrist
  for (const i of [17, 19, 21]) pts[i] = la.wrist
  for (const i of [18, 20, 22]) pts[i] = ra.wrist
  pts[23] = lHip; pts[24] = rHip; pts[25] = L.knee; pts[26] = R.knee; pts[27] = L.ankle; pts[28] = R.ankle
  pts[29] = L.heel; pts[30] = R.heel; pts[31] = L.toe; pts[32] = R.toe
  const legIdx = { leftLeg: [25, 27, 29, 31], rightLeg: [26, 28, 30, 32] }
  const visOf = (i: number) => {
    for (const k of ['leftLeg', 'rightLeg'] as const) if (legIdx[k].includes(i) && p.vis[k] !== undefined) return p.vis[k] as number
    return 0.97
  }
  const world = pts.map((q, i) => ({ ...q, visibility: visOf(i) }))
  const image = pts.map((q, i) => {
    const X = q.x + p.px, Y = q.y + p.py, Z = q.z + p.pz
    const depth = CAM.dist + Z
    return { x: 0.5 + (CAM.f * X) / depth / ASPECT, y: 0.5 + (CAM.f * (Y - CAM.y)) / depth, z: 0, visibility: visOf(i) }
  })
  return { image, world }
}

// ---- motion scripts ----
type Key = { t: number } & Partial<{ kick: Partial<Leg>; support: Partial<Leg>; yaw: number; lean: number; px: number; pz: number; py: number }>
const lerp = (a: number, b: number, u: number) => a + (b - a) * u
const ease = (u: number) => u * u * (3 - 2 * u)

/** Staggered fighting stance facing the camera: left foot forward (toward camera), right foot back. */
const STANCE: Pose = {
  left: { elev: 16, az: -90, knee: 166, point: 0 },
  right: { elev: 16, az: 90, knee: 166, point: 0 },
  yaw: 0, lean: 0, px: 0, pz: 0, py: 0, vis: {},
}

function track(kickSide: 'left' | 'right', keys: Key[], from: Pose = STANCE) {
  const supSide = kickSide === 'left' ? 'right' : 'left'
  return (t: number): Pose => {
    let state = { kick: { ...from[kickSide] }, support: { ...from[supSide] }, yaw: from.yaw, lean: from.lean, px: from.px, pz: from.pz, py: from.py }
    let prevT = 0
    for (const k of keys) {
      const next = {
        kick: { ...state.kick, ...k.kick }, support: { ...state.support, ...k.support },
        yaw: k.yaw ?? state.yaw, lean: k.lean ?? state.lean, px: k.px ?? state.px, pz: k.pz ?? state.pz, py: k.py ?? state.py,
      }
      if (t >= k.t) { state = next; prevT = k.t; continue }
      const u = ease((t - prevT) / (k.t - prevT))
      const mix = (a: Leg, b: Leg): Leg => ({ elev: lerp(a.elev, b.elev, u), az: lerp(a.az, b.az, u), knee: lerp(a.knee, b.knee, u), point: lerp(a.point, b.point, u) })
      state = {
        kick: mix(state.kick, next.kick), support: mix(state.support, next.support),
        yaw: lerp(state.yaw, next.yaw, u), lean: lerp(state.lean, next.lean, u),
        px: lerp(state.px, next.px, u), pz: lerp(state.pz, next.pz, u), py: lerp(state.py, next.py, u),
      }
      break
    }
    const pose: Pose = { ...from, yaw: state.yaw, lean: state.lean, px: state.px, pz: state.pz, py: state.py, vis: {} }
    pose[kickSide] = state.kick
    pose[supSide] = state.support
    return pose
  }
}

const rearAz = (side: 'left' | 'right') => (side === 'right' ? 90 : -90)
// Kick direction: toward +x for a left kick's target... use the kicking side's outward lateral direction.
const outAz = (side: 'left' | 'right') => (side === 'left' ? 0 : 180)

/** TKD-style snap roundhouse in the air: tight chamber, full snap, re-chamber, back to the same spot. */
const airRound = (side: 'left' | 'right') => track(side, [
  { t: 180, kick: { elev: 85, az: outAz(side), knee: 70 }, yaw: side === 'right' ? 40 : -40, lean: 8 },
  { t: 300, kick: { elev: 100, knee: 172, point: 1 }, yaw: side === 'right' ? 95 : -95, lean: 22 },
  { t: 420, kick: { elev: 85, knee: 75 }, lean: 12 },
  { t: 640, kick: { elev: 16, az: rearAz(side), knee: 166, point: 0 }, yaw: 0, lean: 0 },
])

/** Thai-style round kick into a bag: little chamber, the bag stops the leg still bent, short dwell, lands back in the rear spot. */
const bagRound = (side: 'left' | 'right', contactKnee = 128) => track(side, [
  { t: 150, kick: { elev: 50, az: outAz(side), knee: 112 }, yaw: side === 'right' ? 45 : -45, lean: 10 },
  { t: 270, kick: { elev: 95, knee: contactKnee, point: 0.6 }, yaw: side === 'right' ? 85 : -85, lean: 25 },
  { t: 380, kick: { elev: 95, knee: contactKnee + 4 }, lean: 25 }, // foot held by the bag
  { t: 520, kick: { elev: 60, knee: 100 }, lean: 12 },
  { t: 720, kick: { elev: 16, az: rearAz(side), knee: 166, point: 0 }, yaw: 0, lean: 0 },
])

/** Straight-leg swing into the bag (low/body kick): the knee never folds or opens. */
const swingKick = (side: 'left' | 'right') => track(side, [
  { t: 260, kick: { elev: 75, az: outAz(side), knee: 150, point: 0.5 }, yaw: side === 'right' ? 80 : -80, lean: 15 },
  { t: 340, kick: { elev: 75, knee: 148 }, lean: 15 },
  { t: 600, kick: { elev: 16, az: rearAz(side), knee: 166, point: 0 }, yaw: 0, lean: 0 },
])

/** Front kick toward the camera's side (in the image plane), hips square. */
const frontKick = (side: 'left' | 'right') => track(side, [
  { t: 170, kick: { elev: 95, az: outAz(side), knee: 65 }, lean: 5 },
  { t: 290, kick: { elev: 100, knee: 170, point: 0.3 }, lean: 12 },
  { t: 400, kick: { elev: 90, knee: 80 }, lean: 6 },
  { t: 600, kick: { elev: 16, az: rearAz(side), knee: 166, point: 0 }, lean: 0 },
])

const kneeLift = (side: 'left' | 'right') => track(side, [
  { t: 250, kick: { elev: 95, az: outAz(side), knee: 75 } },
  { t: 450, kick: { elev: 95, knee: 80 } },
  { t: 700, kick: { elev: 16, az: rearAz(side), knee: 166 } },
])

const step = (side: 'left' | 'right') => track(side, [
  { t: 150, kick: { elev: 26, knee: 150 } },
  { t: 320, kick: { elev: 16, knee: 166 } },
])

type Clip = { at: number; len: number; pose: (t: number) => Pose; edit?: (p: Pose, t: number) => void }

let JITTER = 1
function run(name: string, kickType: string, clips: Clip[], totalMs: number, fps = 30, expect?: (out: any) => string | null) {
  const stabilizer = new S.PoseStabilizer()
  const analyzer = new T.KickAnalyzer(kickType as A.KickType)
  const calib = new A.Calibration()
  const out = { kicks: [] as any[], discards: [] as string[], quiet: 0, phases: [] as string[] }
  let seed = 7
  const noise = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return (seed / 4294967296 - 0.5) * 0.004 * JITTER }
  for (let t = 0; t <= totalMs; t += 1000 / fps) {
    const clip = clips.find(c => t >= c.at && t < c.at + c.len)
    const pose = clip ? clip.pose(t - clip.at) : { ...STANCE, vis: {} }
    clip?.edit?.(pose, t - clip.at)
    const always = clips.find(c => c.len === Infinity)
    if (!clip && always) always.edit?.(pose, t)
    const lm = landmarks(pose)
    for (const q of lm.image) { q.x += noise(); q.y += noise() }
    for (const q of lm.world) { q.x += noise(); q.y += noise(); q.z += noise() * 3 }
    const focus = analyzer.side ?? analyzer.armed
    stabilizer.focus = focus === null ? null : focus === 'left' ? 'leftLeg' : 'rightLeg'
    const stable = stabilizer.update(lm.image, lm.world, 1000 + t)
    if (!stable) continue
    const f = A.extractFeatures(stable.image, stable.world, ASPECT, 1000 + t, calib.legLen, stable.trusted)
    if (!f) continue
    calib.update(f)
    for (const ev of analyzer.update(f)) {
      if (ev.type === 'kick') out.kicks.push(ev.result)
      else if (ev.type === 'discard') { if (ev.quiet) out.quiet++; else out.discards.push(ev.reason) }
      else if (ev.type === 'phase') out.phases.push(ev.phase)
    }
  }
  const brief = out.kicks.map(k => {
    const m = k.analysis.mma
    const imp = Object.fromEntries(m.phases.IMPACT.map((x: any) => [x.key, x.value + (x.lowConfidence ? '?' : '')]))
    return `    kick ${k.id} ${k.side} as "${k.kickType}" score ${m.score} | kneeExt ${imp.kneeExt} hipRot ${imp.hipRot} height ${imp.kickHeight} supportKnee ${imp.supportKnee ?? '-'} t2impact ${imp.timeToImpact} | return ${m.phases.RECOVERY.find((x: any) => x.key === 'returnTime')?.value} hipsReset ${m.phases.RECOVERY.find((x: any) => x.key === 'hipsReset')?.value ?? '-'} | speed ${k.stats?.footSpeed ?? '-'} m/s track ${k.stats?.tracking ?? '-'}% frames ${k.stats?.frames ?? '-'} hidden ${k.stats?.contactHidden ?? '-'}\n      notes: ${m.feedback.map((x: any) => x.title).join(' / ')}${k.cautions?.length ? '\n      cautions: ' + k.cautions.map((c: string) => c.slice(0, 70)).join(' | ') : ''}`
  })
  const verdict = expect ? expect(out) : null
  console.log(`${verdict === null ? 'PASS' : 'FAIL'}  ${name}: ${out.kicks.length} kick(s), ${out.discards.length} discard(s)${out.quiet ? `, ${out.quiet} quiet` : ''}${verdict ? '  <-- ' + verdict : ''}`)
  for (const b of brief) console.log(b)
  for (const d of out.discards) console.log(`    discard: ${d}`)
  return verdict === null
}

const kicksN = (n: number) => (o: any) => (o.kicks.length === n ? null : `expected ${n} kick(s)`)
const results: boolean[] = []

results.push(run('1 air snap roundhouse (right)', 'Rear roundhouse', [{ at: 1500, len: 700, pose: airRound('right') }], 3000, 30, kicksN(1)))
results.push(run('2 bag roundhouse, knee stops at 128°, staggered stance', 'Rear roundhouse', [{ at: 1500, len: 800, pose: bagRound('right') }], 3000, 30, kicksN(1)))
results.push(run('3 bag roundhouse, deep contact knee 118°', 'Rear roundhouse', [{ at: 1500, len: 800, pose: bagRound('right', 118) }], 3000, 30, kicksN(1)))
results.push(run('4 straight-leg swing into bag', 'Body kick', [{ at: 1500, len: 700, pose: swingKick('right') }], 3000, 30, kicksN(1)))
results.push(run('5 two kicks back to back: right bag round, then left front kick', 'Rear roundhouse', [
  { at: 1500, len: 800, pose: bagRound('right') },
  { at: 2500, len: 700, pose: frontKick('left') },
], 4000, 30, o => (o.kicks.length !== 2 ? 'expected 2 kicks' : o.kicks[0].side === o.kicks[1].side ? 'sides should differ' : null)))
results.push(run('6 three bag kicks, 300 ms apart', 'Rear roundhouse', [
  { at: 1500, len: 750, pose: bagRound('right') },
  { at: 2550, len: 750, pose: bagRound('right', 135) },
  { at: 3600, len: 750, pose: bagRound('right', 122) },
], 5000, 30, kicksN(3)))
results.push(run('7 bag hides the kicking leg for 200 ms around contact', 'Rear roundhouse', [{
  at: 1500, len: 800, pose: bagRound('right'),
  edit: (p, t) => { if (t > 230 && t < 430) p.vis.rightLeg = 0.02 },
}], 3000, 30, o => (o.kicks.length !== 1 ? 'expected 1 kick' : null)))
results.push(run('8 kicking foot only faintly visible at contact (vis 0.25)', 'Rear roundhouse', [{
  at: 1500, len: 800, pose: bagRound('right'),
  edit: (p, t) => { if (t > 200 && t < 450) p.vis.rightLeg = 0.25 },
}], 3000, 30, kicksN(1)))
results.push(run('9 far (support) leg hidden the whole time', 'Rear roundhouse', [
  { at: 0, len: 1500, pose: () => ({ ...STANCE, vis: { leftLeg: 0.2 } }) },
  { at: 1500, len: 800, pose: bagRound('right'), edit: p => { p.vis.leftLeg = 0.2 } },
  { at: 2300, len: 1000, pose: () => ({ ...STANCE, vis: { leftLeg: 0.2 } }) },
], 3300, 30, kicksN(1)))
results.push(run('10 standing still in staggered stance for 5 s', 'Rear roundhouse', [], 5000, 30, o => (o.kicks.length || o.discards.length ? 'expected silence' : null)))
results.push(run('11 a step in stance', 'Rear roundhouse', [{ at: 1500, len: 400, pose: step('right') }], 3000, 30, o => (o.kicks.length || o.discards.length ? 'expected silence' : null)))
results.push(run('12 knee lift (not a kick)', 'Rear roundhouse', [{ at: 1500, len: 800, pose: kneeLift('right') }], 3000, 30, o => (o.kicks.length ? 'should not count' : o.discards.length !== 1 ? 'expected an explanation' : null)))
results.push(run('13 air roundhouse at 15 fps', 'Rear roundhouse', [{ at: 1500, len: 700, pose: airRound('right') }], 3000, 15, kicksN(1)))
results.push(run('14 bag roundhouse at 60 fps', 'Rear roundhouse', [{ at: 1500, len: 800, pose: bagRound('right') }], 3000, 60, kicksN(1)))
results.push(run('15 front kick while Rear roundhouse is selected', 'Rear roundhouse', [{ at: 1500, len: 700, pose: frontKick('right') }], 3000, 30,
  o => (o.kicks.length !== 1 ? 'expected 1 kick' : !o.kicks[0].cautions.some((c: string) => c.includes('front kick')) ? 'expected a wrong-technique hint' : null)))
results.push(run('16 kick lands forward (toward camera) in a new stance', 'Rear roundhouse', [{
  at: 1500, len: 800, pose: track('right', [
    { t: 150, kick: { elev: 50, az: 180, knee: 112 }, yaw: 45, lean: 10 },
    { t: 270, kick: { elev: 95, knee: 128, point: 0.6 }, yaw: 85, lean: 25 },
    { t: 380, kick: { elev: 95, knee: 132 } },
    { t: 520, kick: { elev: 60, knee: 100 }, lean: 12 },
    { t: 720, kick: { elev: 22, az: -90, knee: 160, point: 0 }, yaw: 20, lean: 0 },
  ]),
}, { at: 2300, len: Infinity, pose: () => ({ ...STANCE, right: { elev: 22, az: -90, knee: 160, point: 0 }, yaw: 20, vis: {} }) }], 4000, 30, kicksN(1)))


// ---- extra scenarios ----
const silent = (o: any) => (o.kicks.length || o.discards.length ? 'expected silence' : null)
const noKick = (o: any) => (o.kicks.length ? 'should not count a kick' : null)

/** Walking: stance foot stays put on the floor while the pelvis travels; swing foot lifts a few cm. */
const walk = (dir: 1 | -1, startZ: number) => (t: number): Pose => {
  const V = (2 * 0.84 * Math.sin(rad(20))) / 0.5
  const legAt = (phase: number): Leg => {
    const ph = ((phase % 1) + 1) % 1
    const stance = ph < 0.5
    const u = stance ? ph / 0.5 : (ph - 0.5) / 0.5
    const e = stance ? 20 - 40 * u : -20 + 40 * u
    return { elev: Math.abs(e), az: (e >= 0 ? -90 : 90) * dir, knee: stance ? 170 : 170 - 35 * Math.sin(Math.PI * u), point: 0 }
  }
  return { left: legAt(t / 1000), right: legAt(t / 1000 + 0.5), yaw: 0, lean: 0, px: 0, pz: startZ - dir * V * (t / 1000), py: 0, vis: {} }
}
const standAt = (pz: number) => () => ({ ...STANCE, left: { elev: 4, az: -90, knee: 172, point: 0 }, right: { elev: 4, az: 90, knee: 172, point: 0 }, pz, vis: {} })

results.push(run('17 walking toward the camera', 'Rear roundhouse', [
  { at: 0, len: 1000, pose: standAt(1.0) }, { at: 1000, len: 1400, pose: walk(1, 1.0) }, { at: 2400, len: Infinity, pose: standAt(1.0 - 1.4 * 1.149) },
], 4000, 30, silent))
results.push(run('18 walking away from the camera', 'Rear roundhouse', [
  { at: 0, len: 1000, pose: standAt(-0.6) }, { at: 1000, len: 1400, pose: walk(-1, -0.6) }, { at: 2400, len: Infinity, pose: standAt(-0.6 + 1.4 * 1.149) },
], 4000, 30, silent))

JITTER = 3
results.push(run('19 heavy landmark jitter, standing 6 s', 'Rear roundhouse', [], 6000, 30, silent))
results.push(run('20 heavy landmark jitter, bag roundhouse', 'Rear roundhouse', [{ at: 1500, len: 800, pose: bagRound('right') }], 3200, 30, kicksN(1)))
results.push(run('21 heavy jitter at 60 fps, standing 6 s then bag kick', 'Rear roundhouse', [{ at: 6000, len: 800, pose: bagRound('right') }], 7800, 60, kicksN(1)))
JITTER = 1

results.push(run('22 front kick straight at the camera', 'Front kick', [{
  at: 1500, len: 700, pose: track('right', [
    { t: 170, kick: { elev: 95, az: -90, knee: 65 }, lean: 0 },
    { t: 290, kick: { elev: 100, knee: 170, point: 0.3 } },
    { t: 400, kick: { elev: 90, knee: 80 } },
    { t: 600, kick: { elev: 16, az: 90, knee: 166, point: 0 } },
  ]),
}], 3000, 30, kicksN(1)))
results.push(run('23 side kick held out for half a second', 'Side kick', [{
  at: 1500, len: 1300, pose: track('right', [
    { t: 220, kick: { elev: 95, az: 180, knee: 60 }, yaw: 70, lean: 20 },
    { t: 360, kick: { elev: 95, knee: 174 }, yaw: 90, lean: 35 },
    { t: 860, kick: { elev: 95, knee: 174 } },
    { t: 1000, kick: { elev: 90, knee: 70 }, lean: 20 },
    { t: 1250, kick: { elev: 16, az: 90, knee: 166 }, yaw: 0, lean: 0 },
  ]),
}], 3600, 30, kicksN(1)))
results.push(run('24 low kick (thigh 45°, foot barely knee height)', 'Low kick', [{
  at: 1500, len: 600, pose: track('right', [
    { t: 240, kick: { elev: 48, az: 180, knee: 150, point: 0.4 }, yaw: 60, lean: 5 },
    { t: 320, kick: { elev: 48, knee: 148 } },
    { t: 560, kick: { elev: 16, az: 90, knee: 166, point: 0 }, yaw: 0, lean: 0 },
  ]),
}], 3000, 30, kicksN(1)))
results.push(run('25 hop on both feet (no kick)', 'Rear roundhouse', [{
  at: 1500, len: 500, pose: track('right', [{ t: 200, py: -0.2 }, { t: 420, py: 0 }]),
}], 3000, 30, noKick))
results.push(run('26 switch kick: feet swap, then the lead leg kicks', 'Switch kick', [
  { at: 1500, len: 260, pose: track('right', [
    { t: 120, kick: { elev: 10, az: -90, knee: 150 }, support: { elev: 10, az: 90, knee: 150 }, py: -0.05 },
    { t: 240, kick: { elev: 16, az: -90, knee: 166 }, support: { elev: 16, az: 90, knee: 166 }, py: 0 },
  ]) },
  { at: 1760, len: 800, pose: bagRound('left'), edit: p => { p.right = { elev: 16, az: -90, knee: 166, point: 0 } } },
  { at: 2560, len: Infinity, pose: () => ({ ...STANCE, vis: {} }), edit: p => { p.right = { elev: 16, az: -90, knee: 166, point: 0 }; p.left = { elev: 16, az: 90, knee: 166, point: 0 } } },
], 4200, 30, o => (o.kicks.length !== 1 ? 'expected 1 kick' : o.kicks[0].side !== 'left' ? 'expected the left leg' : null)))

// Every technique must cope with every motion without throwing.
let crashes = 0
for (const spec of A.KICK_SPECS) {
  for (const motion of [airRound('right'), bagRound('left'), frontKick('right'), swingKick('left')]) {
    try {
      const log = console.log
      console.log = () => {}
      try { run('x', spec.id, [{ at: 1500, len: 800, pose: motion }], 3000, 30) } finally { console.log = log }
    } catch (e) { crashes++; console.log('CRASH', spec.id, (e as Error).message) }
  }
}
console.log(crashes === 0 ? 'PASS  27 all 13 techniques × 4 motions run without errors' : `FAIL  27 ${crashes} crashes`)
results.push(crashes === 0)

console.log(`\nKick tracker: ${results.filter(Boolean).length}/${results.length} scenarios passed`)
process.exit(results.every(Boolean) ? 0 : 1)
