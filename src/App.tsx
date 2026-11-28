import { useEffect, useMemo, useRef, useState } from 'react'
import {
  COACH_MODES,
  Calibration,
  KICK_GROUPS,
  KICK_SPECS,
  PHASES,
  ROLE_LABEL,
  expectedKickSide,
  extractFeatures,
  feedbackTrend,
  kickSpec,
  vitalMarks,
  vitalRoles,
  type CoachMode,
  type KickResult,
  type KickType,
  type LivePhase,
  type Phase,
  type Side,
} from './pose/analysis'
import { KickAnalyzer, type AnalyzerEvent } from './pose/tracker'
import { bodyScale, loadProfile, saveProfile, type Profile, type Stance } from './pose/reference'
import { loadPoseLandmarker, type LoadStatus, type PoseLandmarker } from './pose/landmarker'
import { drawPose, makeMapper } from './pose/draw'
import { PoseStabilizer } from './pose/stabilize'

type IconName =
  | 'activity'
  | 'camera'
  | 'chevron'
  | 'info'
  | 'maximize'
  | 'pause'
  | 'play'
  | 'record'
  | 'settings'
  | 'shield'
  | 'target'

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const paths: Record<IconName, React.ReactNode> = {
    activity: <><path d="M3 12h4l2.2-7 4.1 14 2.2-7H21" /></>,
    camera: <><path d="M14.5 5 13 3h-2L9.5 5H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2Z" /><circle cx="12" cy="12" r="4" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></>,
    maximize: <><path d="M8 3H3v5M16 3h5v5M8 21H3v-5M16 21h5v-5" /></>,
    pause: <><path d="M9 5v14M15 5v14" /></>,
    play: <path d="m8 5 11 7-11 7Z" />,
    record: <circle cx="12" cy="12" r="7" fill="currentColor" stroke="none" />,
    settings: <><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06-2.83 2.83-.06-.06A1.7 1.7 0 0 0 15 19.4a1.7 1.7 0 0 0-1 .6 1.7 1.7 0 0 0-.4 1v.1h-4V21a1.7 1.7 0 0 0-1.1-1.6 1.7 1.7 0 0 0-1.88.34l-.06.06-2.83-2.83.06-.06A1.7 1.7 0 0 0 4.1 15a1.7 1.7 0 0 0-.6-1 1.7 1.7 0 0 0-1-.4h-.1v-4h.1a1.7 1.7 0 0 0 1.6-1.1 1.7 1.7 0 0 0-.34-1.88l-.06-.06 2.83-2.83.06.06A1.7 1.7 0 0 0 8.5 4.1a1.7 1.7 0 0 0 1-.6 1.7 1.7 0 0 0 .4-1v-.1h4v.1A1.7 1.7 0 0 0 15 4.1a1.7 1.7 0 0 0 1.88-.34l.06-.06 2.83 2.83-.06.06A1.7 1.7 0 0 0 19.4 8.5a1.7 1.7 0 0 0 .6 1 1.7 1.7 0 0 0 1 .4h.1v4H21a1.7 1.7 0 0 0-1.6 1.1Z" /></>,
    shield: <path d="M12 3 4.5 6v5.2c0 4.5 3 8.1 7.5 9.8 4.5-1.7 7.5-5.3 7.5-9.8V6Z" />,
    target: <><circle cx="12" cy="12" r="9" /><circle cx="12" cy="12" r="4" /><path d="M12 3V1M12 23v-2M3 12H1M23 12h-2" /></>,
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
}

type Live = {
  fps: number
  detected: boolean
  phase: LivePhase
  side: Side | null
  knee: Record<Side, number> | null
  lean: number | null
  /** False when the tracker cannot see both legs well enough to judge a kick. */
  legsTracked: boolean
}

const IDLE_LIVE: Live = { fps: 0, detected: false, phase: 'IDLE', side: null, knee: null, lean: null, legsTracked: true }
/** Legs must be untracked this long before the on-screen prompt appears, so brief occlusions do not flash it. */
const LEGS_LOST_PROMPT_MS = 900
const NO_BODY_GRACE_MS = 800
/** A kick in progress survives the whole body going untracked for this long (motion blur, a swinging bag). */
const BODY_LOST_ABORT_MS = 900
/** Below this frame rate a fast kick is only a handful of frames long and is easily missed. */
const LOW_FPS = 15

/** Which clock the per-frame timestamps come from. Camera capture time is steadier than "when the browser got round to it". */
type FrameClock = { kind: 'capture' | 'media' | 'perf' | null; last: number; lastNow: number }

type CalibState = { samples: number; ratio: number | null }

function sideStats(kicks: KickResult[], mode: CoachMode, side: Side) {
  const own = kicks.filter(k => k.side === side)
  if (own.length === 0) return null
  const avg = own.reduce((sum, k) => sum + k.analysis[mode].score, 0) / own.length
  return { count: own.length, avg: Math.round(avg) }
}

/** One reading in the strip under the camera. The tone colours the dot beside it; no tone means no dot. */
type Status = { text: string; tone?: 'ok' | 'busy' | 'warn' | 'bad' }

function StatusCell({ label, status }: { label: string; status: Status }) {
  return (
    <div className="status-cell">
      <small>{label}</small>
      <span title={status.text}>{status.tone && <i className={status.tone} />}{status.text}</span>
    </div>
  )
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const landmarkerRef = useRef<PoseLandmarker | null>(null)
  const analyzerRef = useRef(new KickAnalyzer('Rear roundhouse'))
  const calibrationRef = useRef(new Calibration())
  const stabilizerRef = useRef(new PoseStabilizer())
  const legsSeenAtRef = useRef(0)
  const analyzingRef = useRef(false)
  const rafRef = useRef(0)
  const vfcRef = useRef(0)
  const clockRef = useRef<FrameClock>({ kind: null, last: 0, lastNow: 0 })
  const lastVideoTimeRef = useRef(-1)
  const lastFrameAtRef = useRef(0)
  const lastDetectedAtRef = useRef(0)
  const lastLivePushRef = useRef(0)
  const fpsRef = useRef(0)
  const noticeTimerRef = useRef(0)

  const [cameraOn, setCameraOn] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [kickType, setKickType] = useState<KickType>('Rear roundhouse')
  const [mode, setMode] = useState<CoachMode>('mma')
  const [selectedPhase, setSelectedPhase] = useState<Phase>('IMPACT')
  const [showAll, setShowAll] = useState(false)
  const [kicks, setKicks] = useState<KickResult[]>([])
  const [live, setLive] = useState<Live>(IDLE_LIVE)
  const [model, setModel] = useState<LoadStatus | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [profile, setProfile] = useState<Profile>(() => loadProfile())
  const [draft, setDraft] = useState<Profile>(profile)
  const [showSettings, setShowSettings] = useState(false)
  const [calib, setCalib] = useState<CalibState>({ samples: 0, ratio: null })
  /** Why the most recent attempt was not counted; cleared by the next kick that is. */
  const [miss, setMiss] = useState('')

  const scale = useMemo(() => bodyScale(profile, calib.ratio), [profile, calib.ratio])

  useEffect(() => {
    analyzerRef.current.kickType = kickType
    setMiss('')
  }, [kickType])

  useEffect(() => {
    analyzerRef.current.context = { timeScale: scale.timeScale, ageBand: scale.ageBand, stance: profile.stance, legCm: scale.legCm }
  }, [scale, profile.stance])

  useEffect(() => {
    analyzingRef.current = analyzing
    if (!analyzing) {
      analyzerRef.current.reset()
      setMiss('')
    }
  }, [analyzing])

  useEffect(() => () => stopEverything(), [])

  function flashNotice(text: string) {
    setNotice(text)
    window.clearTimeout(noticeTimerRef.current)
    noticeTimerRef.current = window.setTimeout(() => setNotice(''), 3200)
  }

  function cancelFrame() {
    cancelAnimationFrame(rafRef.current)
    const video = videoRef.current
    if (video && 'cancelVideoFrameCallback' in video) video.cancelVideoFrameCallback(vfcRef.current)
  }

  /** Run `frame` once per camera frame where the browser can tell us, otherwise once per screen refresh. */
  function scheduleFrame() {
    const video = videoRef.current
    if (video && 'requestVideoFrameCallback' in video) {
      vfcRef.current = video.requestVideoFrameCallback((_now, meta) => frame(meta))
    } else {
      rafRef.current = requestAnimationFrame(() => frame(null))
    }
  }

  /** Timestamp for a camera frame in ms. Always increasing; falls back to the page clock when the camera gives none. */
  function frameTime(meta: VideoFrameCallbackMetadata | null, now: number): number {
    const c = clockRef.current
    if (c.kind === null) c.kind = !meta ? 'perf' : typeof meta.captureTime === 'number' ? 'capture' : meta.mediaTime > 0 ? 'media' : 'perf'
    let t: number | undefined = c.kind === 'capture' ? meta?.captureTime : c.kind === 'media' && meta ? meta.mediaTime * 1000 : c.kind === 'perf' ? now : undefined
    if (t === undefined || (c.lastNow > 0 && t <= c.last)) t = c.last + Math.max(1, now - c.lastNow)
    c.last = t
    c.lastNow = now
    return t
  }

  function handleEvents(events: AnalyzerEvent[]) {
    for (const ev of events) {
      if (ev.type === 'kick') {
        setKicks(prev => [...prev, ev.result])
        setMiss('')
        if (ev.result.note) flashNotice(ev.result.note)
        else setNotice('')
      } else if (ev.type === 'discard' && !ev.quiet) {
        flashNotice(ev.reason)
        setMiss(ev.reason.replace(/\.$/, ''))
      }
    }
  }

  function stopEverything() {
    cancelFrame()
    clockRef.current = { kind: null, last: 0, lastNow: 0 }
    streamRef.current?.getTracks().forEach(track => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    const canvas = canvasRef.current
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
    analyzerRef.current.reset()
    calibrationRef.current.reset()
    stabilizerRef.current.reset()
    setCalib({ samples: 0, ratio: null })
    lastVideoTimeRef.current = -1
    fpsRef.current = 0
  }

  function openSettings() {
    setDraft(profile)
    setShowSettings(true)
  }

  function commitSettings() {
    const next: Profile = {
      heightCm: Math.min(250, Math.max(100, Math.round(draft.heightCm) || 170)),
      age: draft.age && draft.age > 0 ? Math.round(draft.age) : null,
      stance: draft.stance,
    }
    setProfile(next)
    saveProfile(next)
    setShowSettings(false)
  }

  function ensureModel() {
    if (landmarkerRef.current) return
    loadPoseLandmarker(setModel)
      .then(lm => { landmarkerRef.current = lm })
      .catch((e: Error) => setError(e.message))
  }

  function frame(meta: VideoFrameCallbackMetadata | null) {
    scheduleFrame()
    const video = videoRef.current
    const canvas = canvasRef.current
    const stage = stageRef.current
    const lm = landmarkerRef.current
    if (!video || !canvas || !stage || !lm || video.readyState < 2 || video.videoWidth === 0) return
    if (video.currentTime === lastVideoTimeRef.current) return
    lastVideoTimeRef.current = video.currentTime

    const now = performance.now()
    const t = frameTime(meta, now)
    if (lastFrameAtRef.current) {
      const inst = 1000 / Math.max(1, now - lastFrameAtRef.current)
      fpsRef.current = fpsRef.current ? fpsRef.current * 0.85 + inst * 0.15 : inst
    }
    lastFrameAtRef.current = now

    const result = lm.detectForVideo(video, now)

    const dpr = window.devicePixelRatio || 1
    const cw = stage.clientWidth
    const ch = stage.clientHeight
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr)
      canvas.height = Math.round(ch * dpr)
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const analyzer = analyzerRef.current
    // Tell the stabiliser which leg is kicking (or has just started to move) so a blurred or bag-covered foot does not drop the whole leg.
    const focusSide = analyzer.side ?? analyzer.armed
    stabilizerRef.current.focus = focusSide === null ? null : focusSide === 'left' ? 'leftLeg' : 'rightLeg'
    const stable = result.landmarks[0] && result.worldLandmarks[0]
      ? stabilizerRef.current.update(result.landmarks[0], result.worldLandmarks[0], t)
      : null
    let knee: Record<Side, number> | null = null
    let lean: number | null = null

    if (stable) {
      const pose = stable.image
      lastDetectedAtRef.current = now
      const midKick = analyzer.phase !== 'IDLE'
      // One clearly seen leg is enough to start a kick, e.g. side-on to the camera with the far leg behind the near one.
      if (stable.trusted.leftLeg || stable.trusted.rightLeg || midKick) legsSeenAtRef.current = now
      const calibration = calibrationRef.current
      const features = extractFeatures(pose, stable.world, video.videoWidth / video.videoHeight, t, calibration.legLen, stable.trusted)
      if (features) {
        knee = features.knee
        lean = features.lean
        const before = calibration.samples
        if (calibration.update(features) && (before < Calibration.REQUIRED || calibration.samples % 30 === 0)) {
          setCalib({ samples: calibration.samples, ratio: calibration.ready ? calibration.ratio : null })
        }
        if (analyzingRef.current) handleEvents(analyzer.update(features))
      }
      const map = makeMapper(video.videoWidth, video.videoHeight, cw, ch, true)
      const kicking = analyzer.phase !== 'IDLE'
      const vital = analyzingRef.current
        ? vitalMarks(analyzer.kickType, analyzer.phase, analyzer.side ?? expectedKickSide(analyzer.kickType, analyzer.context.stance))
        : []
      drawPose(ctx, cw, ch, pose, map, { kickSide: analyzer.side, phase: analyzer.phase, kneeAngles: knee, mirrored: true, vital, live: kicking })
    } else {
      ctx.clearRect(0, 0, cw, ch)
      // A fast kick can blur the whole body out for a few frames; only give up once it has been gone a while.
      if (now - lastDetectedAtRef.current > BODY_LOST_ABORT_MS) {
        handleEvents(analyzer.abort('Lost track of your body mid-kick. Keep your whole body in frame and the room well lit'))
        stabilizerRef.current.reset()
      }
    }

    if (now - lastLivePushRef.current > 120) {
      lastLivePushRef.current = now
      setLive({
        fps: Math.round(fpsRef.current),
        detected: now - lastDetectedAtRef.current < NO_BODY_GRACE_MS,
        phase: analyzer.phase,
        side: analyzer.side,
        knee,
        lean,
        legsTracked: now - legsSeenAtRef.current < LEGS_LOST_PROMPT_MS,
      })
    }
  }

  async function startCamera(): Promise<boolean> {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        // A higher frame rate means more samples per kick and less motion blur; cameras that cannot do 60 give 30.
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
        audio: false,
      })
      streamRef.current = stream
      const video = videoRef.current
      if (video) {
        video.srcObject = stream
        await video.play().catch(() => undefined)
      }
      setCameraOn(true)
      setError('')
      ensureModel()
      cancelFrame()
      lastDetectedAtRef.current = performance.now()
      legsSeenAtRef.current = performance.now()
      scheduleFrame()
      return true
    } catch {
      setError('Camera access is blocked. Enable camera permission to begin tracking.')
      return false
    }
  }

  async function toggleCamera() {
    if (cameraOn) {
      stopEverything()
      setCameraOn(false)
      setAnalyzing(false)
      setLive(IDLE_LIVE)
      return
    }
    await startCamera()
  }

  async function toggleAnalysis() {
    if (!cameraOn) {
      const ok = await startCamera()
      if (ok) setAnalyzing(true)
      return
    }
    setAnalyzing(current => !current)
  }

  const coach = COACH_MODES.find(c => c.id === mode) ?? COACH_MODES[0]
  const last = kicks[kicks.length - 1]
  const previous = kicks[kicks.length - 2]
  const analysis = last ? last.analysis[mode] : null
  const metrics = analysis ? analysis.phases[selectedPhase] : []
  const visibleMetrics = showAll ? metrics : metrics.slice(0, 4)
  const scoredMetrics = metrics.filter(m => !m.lowConfidence)
  const optimalCount = scoredMetrics.filter(m => m.state === 'optimal').length
  // The most recent earlier kick of the same technique: what "better than last time" is measured against.
  let earlier: KickResult | null = null
  if (last) for (let k = kicks.length - 2; k >= 0 && !earlier; k--) if (kicks[k].kickType === last.kickType) earlier = kicks[k]
  const stale = last !== undefined && last.requestedKickType !== kickType
  const sameKind = last ? kicks.filter(k => k.kickType === last.kickType && k.stats.footSpeed !== null) : []
  const bestSpeed = sameKind.length > 1 ? Math.max(...sameKind.map(k => k.stats.footSpeed as number)) : null
  const lowFps = analyzing && live.detected && live.fps > 0 && live.fps < LOW_FPS
  const watching = vitalRoles(kickType, live.phase).map(role => ROLE_LABEL[role]).join(' · ')
  const band = analysis ? analysis.band : null
  const delta = analysis && previous ? analysis.score - previous.analysis[mode].score : null
  const modelReady = model?.stage === 'ready'
  const showNoBody = cameraOn && modelReady && !live.detected
  const showNoLegs = cameraOn && modelReady && live.detected && !live.legsTracked
  const spec = kickSpec(kickType)
  const techniqueName = mode === 'taekwondo' ? spec.korean : spec.mma
  const phaseLabel = selectedPhase[0] + selectedPhase.slice(1).toLowerCase()
  const calibrated = calib.samples >= Calibration.REQUIRED
  const leftStats = sideStats(kicks, mode, 'left')
  const rightStats = sideStats(kicks, mode, 'right')
  const asymmetry = leftStats && rightStats && leftStats.count >= 2 && rightStats.count >= 2 ? leftStats.avg - rightStats.avg : null
  const rearLeg: Side = profile.stance === 'orthodox' ? 'right' : 'left'

  const legRole = (side: Side) => (side === rearLeg ? 'rear' : 'lead')
  const stanceLabel = profile.stance === 'orthodox' ? 'Orthodox' : 'Southpaw'
  const showAlias = techniqueName.toLowerCase() !== kickType.toLowerCase()

  /** The one message shown in the middle of the stage; at most one applies at a time. */
  const prompt: { icon: IconName; title: string; body: string } | null = !cameraOn
    ? { icon: 'camera', title: 'Step into frame', body: 'Place your whole body in view, with 2–3 metres of open space around you.' }
    : showNoBody
      ? { icon: 'target', title: 'No body detected', body: 'Step back until your head and both feet are visible. Tracking resumes automatically.' }
      : showNoLegs
        ? { icon: 'target', title: 'Legs not in view', body: 'Step back until your hips, knees and both feet are visible. Kicks are not counted while the legs are hidden, so arm movement is never read as a kick.' }
        : null

  const cameraStatus: Status = !cameraOn
    ? { text: 'Off' }
    : { text: live.fps > 0 ? `Live · ${live.fps} fps` : 'Live', tone: lowFps ? 'warn' : 'ok' }
  const modelStatus: Status = !model
    ? { text: 'Idle' }
    : model.stage === 'wasm'
      ? { text: 'Loading runtime…', tone: 'busy' }
      : model.stage === 'model'
        ? { text: `Loading model · ${model.detail}`, tone: 'busy' }
        : model.stage === 'ready'
          ? { text: `Ready · ${model.detail}`, tone: 'ok' }
          : { text: 'Failed', tone: 'bad' }
  const calibStatus: Status = !(cameraOn && live.detected)
    ? { text: '—' }
    : calibrated
      ? { text: `Leg ${scale.legCm} cm · time ×${scale.timeScale.toFixed(2)} · ${scale.ageBand}`, tone: 'ok' }
      : { text: `${Math.min(calib.samples, Calibration.REQUIRED)}/${Calibration.REQUIRED} · stand still, feet down`, tone: 'busy' }
  const anglesStatus: Status = cameraOn && live.knee
    ? { text: `L knee ${Math.round(live.knee.left)}° · R knee ${Math.round(live.knee.right)}° · lean ${Math.round(live.lean ?? 0)}°` }
    : { text: '—' }

  return (
    <main className="app-shell">
      <header className="app-header">
        <div className="brand">
          <div className="brand-mark"><Icon name="activity" size={20} /></div>
          <div><strong>KINETIQ</strong><span>COMBAT LAB</span></div>
        </div>
        <div className="header-actions">
          <div className={`session-chip ${analyzing ? 'live' : ''}`}><span />{analyzing ? 'Live session' : 'Session paused'}</div>
          <button className="profile-button" aria-label="Athlete profile settings" title="Athlete profile" onClick={openSettings}>
            <span>{profile.heightCm} cm · {profile.age !== null ? `${profile.age} yrs · ` : ''}{stanceLabel}</span>
            <Icon name="settings" size={16} />
          </button>
        </div>
      </header>

      <div className="workspace">
        <section className="stage-column" aria-label="Camera and session controls">
          <div className="stage-card">
            <div className="toolbar">
              <label className="field technique-field">
                <span className="field-label">Technique{showAlias && <em>{techniqueName}</em>}</span>
                <span className="select">
                  <select value={kickType} onChange={event => setKickType(event.target.value as KickType)}>
                    {KICK_GROUPS.map(group => (
                      <optgroup key={group} label={group}>
                        {KICK_SPECS.filter(k => k.group === group).map(k => <option key={k.id}>{k.id}</option>)}
                      </optgroup>
                    ))}
                  </select>
                  <Icon name="chevron" size={15} />
                </span>
              </label>
              <div className="field">
                <span className="field-label">Coach</span>
                <div className="segmented" role="radiogroup" aria-label="Coach mode">
                  {COACH_MODES.map(c => (
                    <button
                      key={c.id}
                      role="radio"
                      aria-checked={mode === c.id}
                      className={mode === c.id ? `active ${c.id}` : ''}
                      title={c.name}
                      onClick={() => setMode(c.id)}
                    >
                      {c.short}
                    </button>
                  ))}
                </div>
              </div>
              <div className="toolbar-actions">
                <button className="btn" onClick={toggleCamera}><Icon name="camera" size={16} />{cameraOn ? 'Stop camera' : 'Enable camera'}</button>
                <button className={`btn primary ${analyzing ? 'recording' : ''}`} onClick={toggleAnalysis}>
                  <span className="record-icon"><Icon name={analyzing ? 'pause' : 'record'} size={14} /></span>
                  {analyzing ? 'Pause analysis' : 'Analyze kick'}
                </button>
              </div>
            </div>

            <div className="camera-stage" ref={stageRef}>
              <video ref={videoRef} autoPlay muted playsInline className={cameraOn ? 'visible' : ''} />
              {!cameraOn && <div className="ambient-figure" />}
              <div className="scan-grid" />
              <div className="floor-line"><span>STANCE PLANE</span></div>
              <canvas ref={canvasRef} className="pose-canvas" aria-label="Whole-body tracking skeleton" />
              <div className="stage-hud">
                <div className="hud-row">
                  {cameraOn ? (
                    <div className={`chip ${analyzing ? 'active' : ''} ${lowFps ? 'warn' : ''}`}>
                      <span className="chip-dot" />
                      {analyzing ? `Tracking${live.phase !== 'IDLE' ? ` · ${live.phase}` : ''}` : 'Preview'}
                      {lowFps && ' · too slow, fast kicks may be missed'}
                    </div>
                  ) : <span />}
                  {analysis && last && (
                    <div className="chip solid">Kick {last.id} · {last.side} ({legRole(last.side)}) · {coach.short} {analysis.score}</div>
                  )}
                </div>
                {(error || notice) && (
                  <div className="hud-alerts">
                    {error && <div className="banner error" role="alert">{error}</div>}
                    {notice && <div className="banner" role="status">{notice}</div>}
                  </div>
                )}
                <div className="hud-centre">
                  {prompt && (
                    <div className="stage-prompt">
                      <div className="prompt-icon"><Icon name={prompt.icon} size={24} /></div>
                      <strong>{prompt.title}</strong>
                      <p>{prompt.body}</p>
                    </div>
                  )}
                </div>
                <div className="hud-row">
                  {cameraOn && analyzing && live.detected && <div className="chip hot">Watching · {watching}</div>}
                </div>
              </div>
            </div>

            <div className="status-strip">
              <StatusCell label="Camera" status={cameraStatus} />
              <StatusCell label="Pose model" status={modelStatus} />
              <StatusCell label="Calibration" status={calibStatus} />
              <StatusCell label="Live angles" status={anglesStatus} />
            </div>
          </div>

          <p className="privacy-note"><Icon name="shield" size={15} /> Pose data is processed on-device in your browser. Video is not saved or uploaded.</p>
        </section>

        <aside className="insights">
          <section className="panel score-panel">
            <div className="panel-heading">
              <div><small>Technique score · {coach.short}</small><h2>{mode === 'taekwondo' ? 'Form assessment' : 'Whole-body efficiency'}</h2></div>
              <button className="icon-button" aria-label="Score information" title={`Weighted average of every joint metric across chamber, impact and recovery, using the ${coach.name}'s targets and priorities.`}><Icon name="info" size={17} /></button>
            </div>
            <div className="score-row">
              <div className={`score-ring ${mode}`} style={{ ['--score' as string]: `${analysis?.score ?? 0}%` }}>
                <span><strong>{analysis ? analysis.score : '--'}</strong><small>/100</small></span>
              </div>
              <div className="score-copy">
                <strong>{band ? band.title : 'Awaiting first kick'}</strong>
                <p>{band ? band.body : analyzing ? 'Throw the selected kick with your whole body in frame, side-on to the camera for straight and spinning kicks. The score appears when the foot lands.' : 'Enable the camera and press Analyze kick. Each completed kick is scored automatically.'}</p>
                {analysis && <p className="verdict">{analysis.verdict}</p>}
                {analysis && (
                  <span className={`delta ${delta !== null && delta < 0 ? 'down' : ''}`}>
                    {delta === null ? 'First kick' : `${delta >= 0 ? '+' : ''}${delta}`} <small>{delta === null ? 'recorded' : 'from previous kick'}</small>
                  </span>
                )}
              </div>
            </div>
            {last && (
              <div className="panel-section">
                <div className="section-label">Kick {last.id} · {last.kickType} · {last.side} ({legRole(last.side)}) leg</div>
                <dl className="stat-grid">
                  <div className="stat">
                    <dt>Duration</dt>
                    <dd>{Math.round(last.durationMs)} ms</dd>
                  </div>
                  <div className="stat" title="Fastest the foot moved across the camera's view before contact. Movement toward or away from the camera is not seen, so treat it as a floor and compare your own kicks.">
                    <dt>Foot speed</dt>
                    <dd>
                      {last.stats.footSpeed !== null ? `${last.stats.footSpeed.toFixed(1)} m/s` : '—'}
                      {bestSpeed !== null && last.stats.footSpeed !== null && <small>{last.stats.footSpeed >= bestSpeed ? 'best yet' : `best ${bestSpeed.toFixed(1)}`}</small>}
                    </dd>
                  </div>
                  <div className="stat" title="Share of the kick during which the kicking leg was tracked, weighted by how clearly it was seen.">
                    <dt>Tracking</dt>
                    <dd>{last.stats.tracking}%</dd>
                  </div>
                  <div className="stat">
                    <dt>Frames</dt>
                    <dd>{last.stats.frames}</dd>
                  </div>
                </dl>
                {stale && <p className="caution">Showing kick {last.id}, a {last.requestedKickType}. Throw a {kickType} to replace this reading.</p>}
                {last.cautions.map(text => <p className="caution" key={text}>{text}</p>)}
              </div>
            )}
            {(leftStats || rightStats) && (
              <div className="panel-section">
                <div className="section-label">Leg symmetry</div>
                <dl className="stat-grid pair">
                  <div className="stat">
                    <dt>Left leg</dt>
                    <dd>{leftStats ? <>{leftStats.avg}<small>avg · {leftStats.count}×</small></> : '—'}</dd>
                  </div>
                  <div className="stat">
                    <dt>Right leg</dt>
                    <dd>{rightStats ? <>{rightStats.avg}<small>avg · {rightStats.count}×</small></> : '—'}</dd>
                  </div>
                </dl>
                {asymmetry !== null && Math.abs(asymmetry) >= 10 && (
                  <p className="caution">{asymmetry > 0 ? 'Right' : 'Left'}-leg kicks score {Math.abs(asymmetry)} lower. Check {asymmetry > 0 ? 'left' : 'right'}-leg balance and support-foot pivot, and drill the weaker side.</p>
                )}
              </div>
            )}
          </section>

          <section className="panel angles-panel">
            <div className="panel-heading">
              <div><small>Joint angles</small><h2>{phaseLabel} phase</h2></div>
              <span className={`phase-count ${last ? '' : 'empty'}`}>{last ? `${optimalCount} / ${scoredMetrics.length} optimal` : '— / —'}</span>
            </div>
            <div className="phase-tabs" role="group" aria-label="Kick phase">
              {PHASES.map(item => (
                <button
                  key={item}
                  aria-pressed={selectedPhase === item}
                  className={`${selectedPhase === item ? 'active' : ''} ${live.phase === item ? 'live' : ''}`}
                  onClick={() => setSelectedPhase(item)}
                >
                  {item}
                </button>
              ))}
            </div>
            <div className="angle-list">
              {visibleMetrics.map(metric => (
                <div className={`angle-row ${metric.lowConfidence ? 'unsure' : ''}`} key={metric.key}>
                  <span className={`status-dot ${metric.lowConfidence ? 'unsure' : metric.state}`} />
                  <div><strong>{metric.label}</strong><small>{metric.lowConfidence ? 'Joint not clearly seen · not scored' : `Target ${metric.targetLabel}`}</small></div>
                  <span className={`angle-value ${metric.lowConfidence ? 'unsure' : metric.state}`}>{metric.value}{metric.unit === 'ms' ? ' ms' : metric.unit}</span>
                </div>
              ))}
              {!last && (
                <div className="empty-state">
                  {cameraOn
                    ? 'No kick recorded yet. Press Analyze kick, then throw a full kick.'
                    : 'Joint angles for each phase appear here after your first analyzed kick.'}
                </div>
              )}
            </div>
            {metrics.length > 4 && (
              <button className="view-all" onClick={() => setShowAll(value => !value)}>
                {showAll ? 'Show key angles' : `View all ${metrics.length} ${phaseLabel.toLowerCase()} metrics`} <Icon name="chevron" size={15} />
              </button>
            )}
          </section>

          <section className="panel feedback-panel">
            <div className="panel-heading">
              <div><small>{coach.name}</small><h2>{coach.feedbackTitle}</h2></div>
              <span className="count-badge">{analysis ? analysis.feedback.length : 0}</span>
            </div>
            <p className="coach-voice">{coach.voice}</p>
            {miss && (
              <div className="miss-note">
                <strong>Last attempt not counted</strong>
                <p>{miss}.{last ? ` The notes below are still from kick ${last.id}.` : ''}</p>
              </div>
            )}
            <div className="feedback-list">
              {analysis?.feedback.map((item, index) => {
                const trend = earlier ? feedbackTrend(item, earlier.analysis[mode], earlier.id) : null
                return (
                  <article key={item.key}>
                    <span className={`feedback-index ${item.tone}`}>{index + 1}</span>
                    <div>
                      <div className="feedback-title"><strong>{item.title}</strong><small className={item.tone}>{item.tag}</small></div>
                      <p>{item.body}</p>
                      <p className="feedback-meta">{item.phase} · measured {item.measured} · target {item.targetLabel}{trend ? ` · ${trend}` : ''}</p>
                    </div>
                  </article>
                )
              })}
              {!analysis && <div className="empty-state">Notes are generated from your kick and ranked by how much each fix would raise this coach's score. Switch coach at any time to re-read the same kick.</div>}
            </div>
          </section>
        </aside>
      </div>

      {showSettings && (
        <div className="settings-backdrop" onClick={() => setShowSettings(false)}>
          <form className="settings-panel" onClick={event => event.stopPropagation()} onSubmit={event => { event.preventDefault(); commitSettings() }}>
            <div className="panel-heading"><div><small>Athlete profile</small><h2>Scale targets to your body</h2></div></div>
            <p className="settings-help">
              Height sets your estimated leg length, and the camera measures your leg-to-torso ratio while you stand still, so timing targets fit your limbs. Age is optional and only tightens the knee-lock limit for youth and relaxes timing for masters. Stance decides which leg is rear.
            </p>
            <label className="field">
              <span className="field-label">Height (cm)</span>
              <input type="number" min={100} max={250} inputMode="numeric" value={draft.heightCm} onChange={event => setDraft({ ...draft, heightCm: Number(event.target.value) })} />
            </label>
            <label className="field">
              <span className="field-label">Age (optional)</span>
              <input type="number" min={5} max={99} inputMode="numeric" placeholder="—" value={draft.age ?? ''} onChange={event => setDraft({ ...draft, age: event.target.value === '' ? null : Number(event.target.value) })} />
            </label>
            <label className="field">
              <span className="field-label">Stance</span>
              <span className="select">
                <select value={draft.stance} onChange={event => setDraft({ ...draft, stance: event.target.value as Stance })}>
                  <option value="orthodox">Orthodox (left foot forward, right leg rear)</option>
                  <option value="southpaw">Southpaw (right foot forward, left leg rear)</option>
                </select>
                <Icon name="chevron" size={15} />
              </span>
            </label>
            <div className="settings-actions">
              <button type="button" className="btn" onClick={() => setShowSettings(false)}>Cancel</button>
              <button type="submit" className="btn primary">Save profile</button>
            </div>
          </form>
        </div>
      )}
    </main>
  )
}
