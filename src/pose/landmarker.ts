import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'

const VERSION = '0.10.21'
const BASE = import.meta.env.BASE_URL.replace(/\/?$/, '/')

const WASM_SOURCES = [
  `${BASE}mediapipe/wasm`,
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/wasm`,
]
const MODEL_SOURCES = [
  `${BASE}mediapipe/pose_landmarker_full.task`,
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task',
]

export type LoadStatus = { stage: 'wasm' | 'model' | 'ready' | 'error'; detail?: string }

let cached: Promise<PoseLandmarker> | null = null

/**
 * Create (once) a video-mode PoseLandmarker. Tries the locally bundled runtime and model first so the
 * app works offline and keeps all processing on-device, then falls back to the public CDNs.
 */
export function loadPoseLandmarker(onStatus?: (s: LoadStatus) => void): Promise<PoseLandmarker> {
  if (cached) return cached
  cached = (async () => {
    let lastError: unknown = null
    for (const wasm of WASM_SOURCES) {
      let vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>
      try {
        onStatus?.({ stage: 'wasm', detail: wasm.startsWith('http') ? 'cdn' : 'local' })
        vision = await FilesetResolver.forVisionTasks(wasm)
      } catch (e) {
        lastError = e
        continue
      }
      for (const model of MODEL_SOURCES) {
        for (const delegate of ['GPU', 'CPU'] as const) {
          try {
            onStatus?.({ stage: 'model', detail: `${model.startsWith('http') ? 'cdn' : 'local'} · ${delegate}` })
            const lm = await PoseLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: model, delegate },
              runningMode: 'VIDEO',
              numPoses: 1,
              // Detection stays above the 0.5 default so a new track only starts on a clear view of the body.
              // Presence and tracking are at the default: a fast kick blurs the body and a bag covers part of
              // it, and a stricter setting dropped the whole pose mid-kick. Wrong-limb guesses are caught
              // per limb by the stabiliser instead.
              minPoseDetectionConfidence: 0.6,
              minPosePresenceConfidence: 0.5,
              minTrackingConfidence: 0.5,
              outputSegmentationMasks: false,
            })
            onStatus?.({ stage: 'ready', detail: delegate })
            return lm
          } catch (e) {
            lastError = e
          }
        }
      }
    }
    const message = lastError instanceof Error ? lastError.message : String(lastError)
    onStatus?.({ stage: 'error', detail: message })
    throw new Error(`Could not initialise the pose model: ${message}`)
  })()
  cached.catch(() => { cached = null })
  return cached
}

export type { PoseLandmarker }
