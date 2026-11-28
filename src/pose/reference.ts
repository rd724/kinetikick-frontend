/**
 * Reference athlete and body-scaling helpers.
 *
 * The reference values come from a lower-body gait study (walking and running protocols,
 * inertial sensors) of a healthy, sport-active 13-year-old, 154 cm. They anchor the timing
 * targets and sanity-check the joint ranges used by the kick analyser. Every other user is
 * scaled relative to this athlete using entered height, optional age, and a camera-measured
 * leg-to-torso ratio, so a 6'7" fighter or someone with unusually long legs is judged against
 * timings that fit their own limbs rather than the reference body.
 */

export const REFERENCE = {
  heightCm: 154,
  ageYears: 13,
  /** Hip-to-floor length as a fraction of height (anthropometric norm; the study did not measure limb length). */
  legFraction: 0.47,
  /** Typical (hip→ankle) / (hip-mid→shoulder-mid) ratio for a standing adolescent. */
  legTorsoRatio: 1.62,
  /** Running trial: 0.8 s stride × 39.8 % swing at 1.59 m/s, cadence 145 steps/min. */
  runSwingMs: 320,
  runStrideM: 1.97,
  /** Knee: full extension in stance (no hyperextension), peak swing flexion 52–58°. */
  kneeExtMinDeg: 0,
  kneeFlexMaxDeg: 58,
  /** Ankle range seen in both trials. */
  ankleDorsiMaxDeg: 23,
  anklePlantarMaxDeg: 22,
  /** Both hips sit in slight external rotation through the whole cycle. */
  hipExtRotRestDeg: -7,
  hipFlexMaxRunDeg: 48,
  /** Running single-support share: the left leg is this athlete's preferred support leg. */
  singleSupportPct: { left: 19.1, right: 13.9 },
} as const

export const REFERENCE_LEG_CM = REFERENCE.heightCm * REFERENCE.legFraction

export type Stance = 'orthodox' | 'southpaw'
export type AgeBand = 'youth' | 'adult' | 'masters'

export type Profile = {
  heightCm: number
  age: number | null
  stance: Stance
}

export const DEFAULT_PROFILE: Profile = { heightCm: 170, age: null, stance: 'orthodox' }

export function ageBand(age: number | null | undefined): AgeBand {
  if (age === null || age === undefined || Number.isNaN(age)) return 'adult'
  if (age < 16) return 'youth'
  if (age >= 40) return 'masters'
  return 'adult'
}

export type BodyScale = {
  /** Estimated hip-to-floor length in cm. */
  legCm: number
  /** Multiplier applied to every timing target (sqrt of leg-length ratio × age factor). */
  timeScale: number
  /** Camera-measured leg/torso ratio, or null before calibration. */
  legTorsoRatio: number | null
  ageBand: AgeBand
}

const AGE_TIME_FACTOR: Record<AgeBand, number> = { youth: 1.0, adult: 1.0, masters: 1.15 }

/**
 * Estimate leg length and timing scale for a user. `measuredRatio` is the leg/torso ratio seen by the
 * camera while standing; when present it corrects the anthropometric leg fraction for unusual proportions.
 */
export function bodyScale(profile: Profile, measuredRatio: number | null): BodyScale {
  const height = clamp(profile.heightCm || DEFAULT_PROFILE.heightCm, 100, 250)
  let legFraction: number = REFERENCE.legFraction
  if (measuredRatio !== null && Number.isFinite(measuredRatio) && measuredRatio > 0) {
    legFraction = clamp(REFERENCE.legFraction * (measuredRatio / REFERENCE.legTorsoRatio), 0.4, 0.56)
  }
  const legCm = height * legFraction
  const band = ageBand(profile.age)
  const timeScale = Math.sqrt(legCm / REFERENCE_LEG_CM) * AGE_TIME_FACTOR[band]
  return { legCm: Math.round(legCm), timeScale, legTorsoRatio: measuredRatio, ageBand: band }
}

function clamp(v: number, lo: number, hi: number) {
  return Math.min(hi, Math.max(lo, v))
}

const STORAGE_KEY = 'kinetiq.profile.v1'

export function loadProfile(): Profile {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return DEFAULT_PROFILE
    const p = JSON.parse(raw) as Partial<Profile>
    return {
      heightCm: typeof p.heightCm === 'number' && p.heightCm > 0 ? p.heightCm : DEFAULT_PROFILE.heightCm,
      age: typeof p.age === 'number' && p.age > 0 ? p.age : null,
      stance: p.stance === 'southpaw' ? 'southpaw' : 'orthodox',
    }
  } catch {
    return DEFAULT_PROFILE
  }
}

export function saveProfile(p: Profile) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(p))
  } catch {
    // Private mode or storage disabled: the profile simply lives for this session.
  }
}
