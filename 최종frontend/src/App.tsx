import { FeedbackResults, type ResultSource } from "./FeedbackResults"
import SavedFeedbackPreview from "./SavedFeedbackPreview"
import { previewSession, previewResult } from "./feedbackPreview"
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type CSSProperties } from "react"
import { createInterview, uploadAnswer, answerVideoUrl, analyzeInterview, fetchFeedback, fetchSavedAnalysis, type VideoResult, type ModelScore, transcribeInterview, type InterviewTranscripts, scoreMetrics, interviewCategories, type InterviewResult, type ModelScores, type InterviewQuestion, type InterviewSession, type SubmittedAnswer } from "./interviewApi"
import { createAnswerRecorder, type Recording } from "./answerRecorder"
import { useInterviewDevices, type InterviewDevices } from "./useInterviewDevices"
import { CameraPreview, MicrophoneLevel, RecordedPreview } from "./DevicePreview"
import { createQuestionNarration, type NarrationState } from "./questionNarration"

type Screen = "home" | "guide" | "interview" | "analysis"
type AnalysisTab = "videos" | "texts" | "results"
type RecordingState = "ready" | "recording" | "processing" | "review"
type IconName = "arrow" | "camera" | "cameraOff" | "check" | "chevron" | "clock" | "exit" | "mic" | "pause" | "play" | "profile" | "refresh" | "shield" | "spark" | "volume" | "volumeOff"

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const paths: Record<IconName, ReactNode> = {
    volume: (
      <>
        <path d="M11 5 6 9H3v6h3l5 4Z" />
        <path d="M15 9a4 4 0 0 1 0 6" />
        <path d="M17.5 6.5a8 8 0 0 1 0 11" />
      </>
    ),
    volumeOff: (
      <>
        <path d="M11 5 6 9H3v6h3l5 4Z" />
        <path d="m16 10 5 5" />
        <path d="m21 10-5 5" />
      </>
    ),
    arrow: (
      <>
        <path d="M5 12h14" />
        <path d="m13 6 6 6-6 6" />
      </>
    ),
    camera: (
      <>
        <path d="M15 10 20 7v10l-5-3" />
        <rect x="3" y="5" width="12" height="14" rx="2" />
      </>
    ),
    cameraOff: <path d="m3 3 18 18M9 5h4a2 2 0 0 1 2 2v3l5-3v8M3 8v9a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2v-2" />,
    check: <path d="m5 12 4 4L19 6" />,
    chevron: <path d="m9 18 6-6-6-6" />,
    clock: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    exit: (
      <>
        <path d="M10 5H5v14h5" />
        <path d="M13 8l4 4-4 4" />
        <path d="M8 12h9" />
      </>
    ),
    mic: (
      <>
        <rect x="9" y="3" width="6" height="12" rx="3" />
        <path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
      </>
    ),
    pause: (
      <>
        <path d="M9 8v8" />
        <path d="M15 8v8" />
      </>
    ),
    play: <path d="m9 7 8 5-8 5Z" />,
    profile: <><circle cx="12" cy="8" r="3.5" /><path d="M5 20v-1a7 7 0 0 1 14 0v1" /></>,
    refresh: (
      <>
        <path d="M20 11a8 8 0 1 0-2 5" />
        <path d="M20 5v6h-6" />
      </>
    ),
    shield: (
      <>
        <path d="M12 3 5 6v5c0 5 3 8 7 10 4-2 7-5 7-10V6Z" />
        <path d="m9 12 2 2 4-4" />
      </>
    ),
    spark: (
      <>
        <path d="m12 3 1.4 4.1L17 9l-3.6 1.9L12 15l-1.4-4.1L7 9l3.6-1.9Z" />
        <path d="m19 15 .7 2.1L22 18l-2.3.9L19 21l-.7-2.1L16 18l2.3-.9Z" />
      </>
    ),
  }

  return (
    <svg
      aria-hidden="true"
      className="icon"
      fill="none"
      height={size}
      viewBox="0 0 24 24"
      width={size}
    >
      {paths[name]}
    </svg>
  )
}

function Brand({ compact = false, onHome, disabled = false }: { compact?: boolean; onHome?: () => void; disabled?: boolean }) {
  const className = `brand ${compact ? "brand--compact" : ""}`
  const content = (
    <>
      <span className="brand__mark" aria-hidden="true">
        <img src="/logo.png" alt="" />
      </span>
      <span>English Interview</span>
    </>
  )
  return onHome
    ? <button type="button" className={className} onClick={onHome} disabled={disabled} aria-label="English Interview 홈으로">{content}</button>
    : <a href="/" className={className} aria-label="English Interview 홈으로">{content}</a>
}

function Button({
  children,
  className = "",
  disabled = false,
  onClick,
  variant = "primary",
}: {
  children: ReactNode
  className?: string
  disabled?: boolean
  onClick?: () => void
  variant?: "primary" | "secondary" | "text" | "danger"
}) {
  return (
    <button
      className={`button button--${variant} ${className}`}
      disabled={disabled}
      onClick={onClick}
      type="button"
    >
      {children}
    </button>
  )
}

function SimulationBadge({
  children = "시뮬레이션",
}: {
  children?: ReactNode
}) {
  return (
    <span className="simulation-badge">
      <span aria-hidden="true" />
      {children}
    </span>
  )
}

function CameraOffTile() {
  return (
    <span className="camera-off-tile">
      <span className="camera-off-tile__avatar" aria-hidden="true"><Icon name="profile" size={32} /></span>
      <span className="camera-off-tile__status"><Icon name="cameraOff" size={14} /> 카메라 꺼짐</span>
    </span>
  )
}

function Home({ onStart }: { onStart: () => void }) {
  return (
    <main className="home">
      <header className="home__header page-shell">
        <Brand />
      </header>

      <section className="home__hero page-shell">
        <div className="home__copy">
          <h1>
            낯선 영어 면접을
            <br />
            익숙한 경험으로
          </h1>
          <p>
            실전처럼 영어로 답해 보고, 녹화 영상과 피드백으로 다음 답변을 다듬어 보세요.
          </p>
          <div className="home__actions">
            <Button className="home__cta" onClick={onStart}>
              면접 연습 시작
              <Icon name="arrow" />
            </Button>
            <span className="home__duration">
              <Icon name="clock" size={16} /> 약 7분
            </span>
          </div>
        </div>

        <figure className="home-preview">
          <figcaption className="home-preview__caption">면접 화면 미리보기</figcaption>
          <div className="home-preview__question">
            <span>질문 1</span>
            <p lang="en">Tell me about yourself.</p>
          </div>
          <div className="home-preview__body">
            <div className="home-preview__camera">
              <span className="home-preview__camera-label">
                <Icon name="camera" size={22} /> 카메라 미리보기
              </span>
              <CameraOffTile />
              <span className="home-preview__timer">
                답변 시간 <time dateTime="PT1M">01:00</time>
              </span>
            </div>
            <ol className="home-preview__questions" aria-label="예시 질문 순서">
              {interviewCategories.map(({ id, category }, index) => (
                <li key={id} aria-current={index === 0 ? "step" : undefined}>
                  <span aria-hidden="true">{String(index + 1).padStart(2, "0")}</span>
                  {category}
                </li>
              ))}
            </ol>
          </div>
        </figure>
      </section>

      <ul className="home__features page-shell" aria-label="서비스 특징">
        <li className="home__feature--desktop">
          <Icon name="mic" />
          <div><strong>실전 면접 질문</strong><span>면접에서 자주 묻는 질문에 영어로 답해요</span></div>
        </li>
        <li>
          <Icon name="refresh" />
          <div><strong>다시 답할 기회</strong><span>질문마다 두 번 녹화할 수 있어요</span></div>
        </li>
        <li>
          <Icon name="play" />
          <div><strong>영상으로 보는 피드백</strong><span>피드백에 연결된 영상 장면을 다시 볼 수 있어요</span></div>
        </li>
      </ul>
    </main>
  )
}

const guideTopicDescriptions: Record<(typeof interviewCategories)[number]["id"], string> = {
  introduction: "자신의 배경과 강점을 소개해요.",
  personal_values: "일할 때 중요하게 여기는 기준을 말해요.",
  teamwork_leadership: "팀에서 협업하거나 주도한 경험을 말해요.",
  problem_solving: "문제를 해결한 과정과 결과를 설명해요.",
  adaptability_growth: "변화에 적응하거나 새롭게 배운 경험을 말해요.",
}

function Guide({
  onBack,
  onStart,
  loading,
  error,
  devices,
}: {
  onBack: () => void
  onStart: () => void
  loading: boolean
  error: string
  devices: InterviewDevices
}) {
  const [consented, setConsented] = useState(false)
  const consentDetailsRef = useRef<HTMLDialogElement>(null)
  const [cameraFrame, setCameraFrame] = useState<{ stream: MediaStream; ratio: number } | null>(null)
  const stream = devices.stream
  const settings = stream?.getVideoTracks()[0]?.getSettings()
  const cameraRatio = cameraFrame && cameraFrame.stream === stream
    ? cameraFrame.ratio
    : settings?.width && settings?.height ? settings.width / settings.height : 16 / 9
  const connecting = devices.status === "connecting"
  const canStart = consented && devices.ready && !loading

  return (
    <main className="inner-page guide-page page-shell">
      <header className="app-header">
        <Brand compact onHome={onBack} />
      </header>

      <div className="guide-heading">
        <span className="step-label">INTERVIEW GUIDE</span>
        <h1>면접을 시작하기 전에 확인해 주세요</h1>
      </div>

      <div className="guide-layout">
        <section className="card guide-rules" aria-labelledby="guide-rules-heading">
          <h2 id="guide-rules-heading">진행 방식</h2>
          <ul className="guide-facts" aria-label="면접 요약">
            <li>약 7분</li>
            <li>영어 5문항</li>
            <li>답변 최대 60초</li>
            <li>질문당 녹화 2회</li>
          </ul>
          <ol className="guide-flow">
            <li><strong>질문 확인</strong><span>질문을 순서대로 확인하고, 읽기 버튼으로 들을 수 있어요.</span></li>
            <li><strong>5초 준비</strong><span>읽기가 끝나면 5초 뒤 녹화돼요. 취소하거나 직접 시작할 수도 있어요.</span></li>
            <li><strong>녹화와 제출</strong><span>녹화한 답변을 확인하고 제출하면 서버에 저장돼요.</span></li>
            <li><strong>분석 결과 확인</strong><span>모두 제출하면 분석이 시작돼요. 그동안 영상과 답변 텍스트를 볼 수 있어요.</span></li>
          </ol>
          <section className="guide-topics" aria-labelledby="guide-topics-heading">
            <h3 id="guide-topics-heading">질문 주제</h3>
            <ol>
              {interviewCategories.map(({ id, category }) => (
                <li key={id}><strong>{category}</strong><span>{guideTopicDescriptions[id]}</span></li>
              ))}
            </ol>
          </section>
        </section>

        <section className="card device-card" aria-labelledby="guide-devices-heading">
          <h2 id="guide-devices-heading">카메라와 마이크</h2>
          <div className="device-preview" style={{ "--device-preview-ratio": cameraRatio } as CSSProperties}>
            {stream
              ? <><CameraPreview stream={stream} onDimensions={(width, height) => {
                if (width > 0 && height > 0) setCameraFrame({ stream, ratio: width / height })
              }} /><span className="device-preview__label">실시간 미리보기</span></>
              : <CameraOffTile />}
          </div>
          {devices.ready ? (
            <MicrophoneLevel stream={devices.stream} />
          ) : (
            <Button className="device-card__connect" variant="secondary" disabled={loading || connecting} onClick={devices.connect}>
              <Icon name="camera" size={17} />
              {connecting ? "권한 확인 중…" : devices.status === "error" ? "카메라·마이크 다시 연결" : "카메라·마이크 연결"}
            </Button>
          )}
          {devices.message && <p className={`device-message${devices.status === "error" ? " device-message--error" : ""}`} role={devices.status === "error" ? "alert" : "status"}>{devices.message}</p>}

          <div className="guide-consent">
            <label className="consent">
              <input checked={consented} disabled={loading} onChange={(event) => setConsented(event.target.checked)} type="checkbox" />
              <span aria-hidden="true"><Icon name="check" size={14} /></span>
              <span className="consent__copy">
                개인정보 수집·이용 및 분석에 동의합니다.
                <small>제출한 영상·음성은 서버에 저장되며, 답변 분석에 사용됩니다.</small>
              </span>
            </label>
            <button className="guide-consent__details" type="button" aria-haspopup="dialog" aria-label="개인정보 동의 내용 전체 보기" onClick={() => consentDetailsRef.current?.showModal()}>
              전체 보기
            </button>
          </div>

          <Button className="device-card__start" disabled={!canStart} onClick={onStart}>
            {loading ? "질문 불러오는 중…" : error ? "다시 시도하기" : "면접 시작"}
            <Icon name="arrow" />
          </Button>
          {loading && <p className="disabled-help" role="status">면접 질문을 준비하고 있어요.</p>}
          {error && <p className="interview-request-error" role="alert">{error}</p>}
        </section>
      </div>

      <dialog className="consent-dialog" ref={consentDetailsRef} aria-labelledby="consent-dialog-heading">
        <h2 id="consent-dialog-heading">개인정보 수집·이용 및 분석 안내</h2>
        <dl>
          <div><dt>기기 사용과 수집 시점</dt><dd>장치를 연결하면 카메라와 마이크를 미리보기와 입력 점검에 사용해요. 면접 중 녹화를 시작하면 영상과 음성을 기록하고, 답변을 제출할 때 서버에 저장해요.</dd></div>
          <div><dt>분석에 사용하는 데이터</dt><dd>실제 분석에서는 제출한 녹화 파일을 Colab의 Gradio 분석 서버에 보내 음성을 텍스트로 변환하고 답변을 분석해요. 영상 분석에는 질문 원문과 답변 텍스트 및 구간 정보도 사용해요.</dd></div>
          <div><dt>Gemini 피드백</dt><dd>질문과 답변 텍스트, 말하기·영상 측정 데이터가 담긴 세션 분석 자료를 Gemini에 전달해 종합 및 질문별 피드백을 만들어요.</dd></div>
          <div><dt>저장과 동의 선택</dt><dd>제출한 녹화, 변환한 답변 텍스트, 분석 결과와 피드백을 서버에 저장해요. 현재 앱에는 자동 삭제 기간이나 직접 삭제 기능이 설정되어 있지 않아요. 동의해야 면접을 시작할 수 있어요.</dd></div>
        </dl>
        <form method="dialog"><button className="button button--secondary" type="submit">닫기</button></form>
      </dialog>
    </main>
  )
}


export function Interview({
  sessionId,
  questions,
  devices,
  onExit,
  onFinish,
}: {
  sessionId: string
  questions: InterviewQuestion[]
  devices: InterviewDevices
  onExit: () => void
  onFinish: (answers: SubmittedAnswer[]) => void
}) {
  const [current, setCurrent] = useState(0)
  const [recordingState, setRecordingState] = useState<RecordingState>("ready")
  const [seconds, setSeconds] = useState(0)
  const [attempts, setAttempts] = useState(0)
  const [answer, setAnswer] = useState<Recording | null>(null)
  const [cameraRatio, setCameraRatio] = useState(() => {
    const settings = devices.stream?.getVideoTracks()[0]?.getSettings()
    return settings?.width && settings?.height ? settings.width / settings.height : 16 / 9
  })
  const updateCameraRatio = (width: number, height: number) => {
    if (width > 0 && height > 0) setCameraRatio(width / height)
  }
  const [previewUrl, setPreviewUrl] = useState("")
  const [error, setError] = useState("")
  const [submitting, setSubmitting] = useState(false)
  const recorderRef = useRef<ReturnType<typeof createAnswerRecorder> | null>(null)
  const submittedRef = useRef<SubmittedAnswer[]>([])
  const uploadRef = useRef<AbortController | null>(null)
  const startedRef = useRef(0)
  const questionTitleRef = useRef<HTMLHeadingElement>(null)
  const [narration, setNarration] = useState<NarrationState>({ phase: "idle", seconds: 0 })
  const narratorRef = useRef<ReturnType<typeof createQuestionNarration> | null>(null)
  const startRecordingRef = useRef<() => void>(() => {})
  const speechSupported = typeof window !== "undefined" && "speechSynthesis" in window && "SpeechSynthesisUtterance" in window

  useEffect(() => {
    if (!speechSupported || !devices.ready) return
    const narrator = createQuestionNarration({
      synthesis: window.speechSynthesis,
      makeUtterance: text => new SpeechSynthesisUtterance(text),
      schedule: (callback, delay) => window.setTimeout(callback, delay),
      unschedule: timer => window.clearTimeout(timer),
      onState: setNarration,
      onReady: () => startRecordingRef.current(),
      onError: setError,
    })
    narratorRef.current = narrator
    const hide = () => { if (document.hidden) narrator.cancel() }
    const leave = () => narrator.cancel()
    document.addEventListener("visibilitychange", hide)
    window.addEventListener("pagehide", leave)
    return () => {
      narratorRef.current = null
      narrator.dispose()
      document.removeEventListener("visibilitychange", hide)
      window.removeEventListener("pagehide", leave)
    }
  }, [current, devices.ready, devices.stream, speechSupported])

  useEffect(() => {
    if (!answer) { setPreviewUrl(""); return }
    const url = URL.createObjectURL(answer.blob)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [answer])

  useEffect(() => {
    const leave = () => {
      recorderRef.current?.dispose()
      const request = uploadRef.current
      uploadRef.current = null
      request?.abort()
    }
    window.addEventListener("pagehide", leave)
    return () => { window.removeEventListener("pagehide", leave); leave() }
  }, [])

  useEffect(() => {
    if (!devices.ready && recordingState === "recording") {
      recorderRef.current?.dispose()
      recorderRef.current = null
      setRecordingState("ready")
      setAttempts((value) => Math.max(0, value - 1))
      setError("장치 연결이 끊겨 녹화를 중단했어요. 다시 연결해 주세요.")
    }
  }, [devices.ready, recordingState])

  useLayoutEffect(() => {
    const title = questionTitleRef.current
    if (!title) return
    const fitQuestion = () => {
      title.style.fontSize = ""
      let size = parseFloat(window.getComputedStyle(title).fontSize)
      while (size > 12 && (title.scrollHeight > title.clientHeight + 1 || title.scrollWidth > title.clientWidth + 1)) {
        size -= 0.5
        title.style.fontSize = size + "px"
      }
    }
    fitQuestion()
    const observer = new ResizeObserver(fitQuestion)
    observer.observe(title)
    return () => observer.disconnect()
  }, [current, questions])

  useEffect(() => {
    if (recordingState !== "recording") return
    const timer = window.setInterval(() => {
      setSeconds(Math.min(60, Math.floor((performance.now() - startedRef.current) / 1000)))
    }, 200)
    return () => window.clearInterval(timer)
  }, [recordingState])

  const startRecording = () => {
    if (!devices.ready || !devices.stream || recorderRef.current || attempts >= 2 || recordingState !== "ready" || submitting) return
    narratorRef.current?.cancel()
    setError("")
    try {
      const recorder = createAnswerRecorder(devices.stream, {
        complete: (recorded) => {
          recorderRef.current = null
          setAnswer(recorded)
          setSeconds(Math.round(recorded.duration))
          setRecordingState("review")
        },
        error: (message) => {
          recorderRef.current = null
          setError(message)
          setRecordingState("ready")
          setAttempts((value) => Math.max(0, value - 1))
        },
      })
      recorderRef.current = recorder
      recorder.start()
      startedRef.current = performance.now()
      setSeconds(0)
      setAttempts((value) => value + 1)
      setRecordingState("recording")
    } catch (cause) {
      recorderRef.current = null
      setError(cause instanceof Error ? cause.message : "녹화를 시작하지 못했어요.")
    }
  }

  startRecordingRef.current = startRecording

  const readQuestion = () => {
    if (narration.phase !== "idle") { narratorRef.current?.cancel(); return }
    if (recordingState !== "ready" || !devices.ready || attempts >= 2 || submitting) return
    setError("")
    narratorRef.current?.start(questions[current].question)
  }

  const stopRecording = () => {
    if (!recorderRef.current) return
    setRecordingState("processing")
    recorderRef.current.stop()
  }

  const rerecord = () => {
    if (attempts < 2) {
      setAnswer(null)
      setError("")
      setSeconds(0)
      setRecordingState("ready")
    }
  }

  const submit = async () => {
    if (!answer || uploadRef.current) return
    const request = new AbortController()
    uploadRef.current = request
    setSubmitting(true)
    setError("")
    const timeout = window.setTimeout(() => request.abort(), 120_000)
    try {
      await uploadAnswer(sessionId, questions[current].id, answer.blob, answer.duration, request.signal)
      if (uploadRef.current !== request) return
      const completed = { questionId: questions[current].id, duration: answer.duration }
      submittedRef.current = [...submittedRef.current.filter((entry) => entry.questionId !== completed.questionId), completed]
      if (current === questions.length - 1) { onFinish(submittedRef.current); return }
      setCurrent((value) => value + 1)
      setAnswer(null)
      setRecordingState("ready")
      setSeconds(0)
      setAttempts(0)
    } catch (cause) {
      if (uploadRef.current !== request) return
      setError(request.signal.aborted ? "저장 응답 시간이 초과됐어요. 영상은 유지되니 다시 제출해 주세요." : cause instanceof TypeError ? "서버에 연결할 수 없어요. 연결을 확인한 뒤 다시 제출해 주세요." : cause instanceof Error ? cause.message : "저장하지 못했어요. 다시 제출해 주세요.")
    } finally {
      window.clearTimeout(timeout)
      if (uploadRef.current === request) { uploadRef.current = null; setSubmitting(false) }
    }
  }

  const time = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`

  return (
    <main className="interview-page">
      <header className="interview-header">
        <Brand compact onHome={onExit} disabled={submitting} />
        <Button onClick={onExit} disabled={submitting} variant="text">
          <Icon name="exit" size={17} />
          나가기
        </Button>
      </header>

      <div className="interview-layout">
        <section className="interview-main">
          <div className="question-panel">
            <div className="question-panel__meta">
              <span>QUESTION {String(current + 1).padStart(2, "0")}</span>
              <small>{questions[current].category}</small>
            </div>
            <h1 ref={questionTitleRef} aria-labelledby="interview-question-text">
              <span id="interview-question-text" lang="en">{questions[current].question}</span>{" "}
              <button type="button" className="question-read-button"
                onClick={readQuestion}
                disabled={!speechSupported || !devices.ready || recordingState !== "ready" || narration.phase === "countdown" || attempts >= 2 || submitting}
                aria-describedby="interview-narration-hint"
                title={speechSupported ? "질문 듣기 · 끝나면 5초 후 자동 녹화" : "이 브라우저는 질문 읽기를 지원하지 않아요"}>
                <Icon name={narration.phase === "idle" ? "volume" : "pause"} size={17} />
                {narration.phase === "reading" ? "읽기 중지" : narration.phase === "countdown" ? "녹화 준비" : "질문 듣기"}
              </button>
            </h1>
            <p id="interview-narration-hint" aria-live="polite">{speechSupported ? "듣기가 끝나면 5초 뒤 녹화가 시작돼요." : "이 브라우저에서는 직접 녹화를 시작해 주세요."}</p>
          </div>

          <div className="video-card" style={{ "--camera-ratio": cameraRatio } as CSSProperties}>
            <div className="video-stage">
              {recordingState === "review" && previewUrl
                ? <RecordedPreview key={previewUrl} url={previewUrl} duration={answer?.duration ?? 0} onDimensions={updateCameraRatio} />
                : devices.stream && <CameraPreview stream={devices.stream} onDimensions={updateCameraRatio} />}
              {!devices.stream && recordingState !== "review" && <CameraOffTile />}
              {narration.phase === "countdown" && <div className="question-narration-overlay">
                <div className="question-narration-panel" role="status" aria-live="polite" aria-atomic="true">
                  <strong>잠시 후 녹화가 시작돼요</strong>
                  <span className="question-countdown">{narration.seconds}</span>
                </div>
                <button type="button" onClick={() => narratorRef.current?.cancel()}>
                  자동 녹화 취소
                </button>
              </div>}
            </div>

            <div className="recording-tools">
              <div className="record-status">
                {recordingState === "recording" ? (
                  <>
                    <span className="record-dot record-dot--live" />
                    <div>
                      <strong>녹화 중</strong>
                      <small>녹화 {attempts} / 2</small>
                    </div>
                  </>
                ) : recordingState === "review" ? (
                  <>
                    <span className="status-icon status-icon--complete">
                      <Icon name="check" size={15} />
                    </span>
                    <div>
                      <strong>녹화 완료</strong>
                      <small>제출 전 영상과 소리를 확인하세요</small>
                    </div>
                  </>
                ) : (
                  <>
                    <span className="status-icon">
                      <Icon name="mic" size={16} />
                    </span>
                    <div>
                      <strong>{recordingState === "processing" ? "영상 준비 중…" : "답변 준비"}</strong>
                      <small>{recordingState === "processing" ? "잠시 기다려 주세요" : `남은 녹화 ${Math.max(0, 2 - attempts)}회`}</small>
                    </div>
                  </>
                )}
              </div>

              <div className="timer" aria-label={`${seconds}초 경과`}>
                <strong>{time}</strong>
                <span>/ 01:00</span>
              </div>

              <div className="record-actions">
                {recordingState === "ready" && (
                  <Button onClick={startRecording} disabled={!devices.ready || attempts >= 2}>
                    <span className="button-record-dot" />
                    녹화 시작
                  </Button>
                )}
                {recordingState === "recording" && (
                  <Button
                    onClick={stopRecording}
                    variant="danger"
                  >
                    <Icon name="pause" size={17} />
                    녹화 마치기
                  </Button>
                )}
                {recordingState === "review" && (
                  <>
                    <Button
                      disabled={attempts >= 2 || submitting}
                      onClick={rerecord}
                      variant="secondary"
                    >
                      <Icon name="refresh" size={16} />
                      다시 녹화
                    </Button>
                    <Button onClick={submit} disabled={submitting || !answer}>
                      {submitting ? "답변 저장 중…" : "답변 제출"}
                      <Icon name="arrow" size={17} />
                    </Button>
                  </>
                )}
              </div>
            </div>
            {error && <p className="interview-feedback interview-feedback--error" role="alert">{error}</p>}
            {submitting && <p className="interview-feedback" role="status">답변 영상을 저장하고 있어요. 저장이 끝나면 자동으로 넘어갑니다.</p>}
          </div>

          <MicrophoneLevel stream={devices.stream} />
          {!devices.ready && <div className="device-reconnect">
            <p className="device-message device-message--error" role="alert">{devices.message || "카메라와 마이크를 연결해 주세요."}</p>
            <Button onClick={devices.connect} disabled={devices.status === "connecting"} variant="secondary">{devices.status === "connecting" ? "장치 연결 중…" : "카메라·마이크 다시 연결"}</Button>
          </div>}
        </section>

        <aside className="question-list-card">
          <div className="question-list-card__heading">
            <h2>질문 목록</h2>
            <span aria-label={`전체 ${questions.length}개 중 ${current + 1}번째 질문`}>{current + 1} / {questions.length}</span>
          </div>
          <div className="interview-question-list">
            {questions.map((item, index) => {
              const status =
                index < current
                  ? "done"
                  : index === current
                    ? "current"
                    : "waiting"
              return (
                <div
                  className={`interview-step interview-step--${status}`}
                  key={item.id}
                  aria-current={status === "current" ? "step" : undefined}
                >
                  <div className="interview-step__number">
                    {status === "done" ? (
                      <Icon name="check" size={15} />
                    ) : (
                      String(index + 1).padStart(2, "0")
                    )}
                  </div>
                  <div>
                    <span>{item.category}</span>
                    {status === "done" && <strong>{item.question}</strong>}
                  </div>
                  <small>
                    {status === "done"
                      ? "완료"
                      : status === "current"
                        ? "현재"
                        : "대기"}
                  </small>
                </div>
              )
            })}
          </div>
          <div className="question-list-card__footer">
            <Icon name="shield" size={18} />
            질문은 순서대로 공개됩니다. 제출을 마친 질문만 목록에서 다시 확인할
            수 있어요.
          </div>
        </aside>
      </div>
    </main>
  )
}

function ReviewQuestionList({ questions, selected, onSelect, standalone = false }: {
  questions: InterviewQuestion[]; selected: number; onSelect: (index: number) => void; standalone?: boolean
}) {
  return (
    <aside className={`review-list card${standalone ? "" : " analysis-review-list"}`} aria-label="제출한 답변 목록">
      <div className="review-list__heading"><span>제출한 답변</span></div>
      <div className="review-list__items">
        {questions.map((question, index) => (
          <button key={question.id} type="button" className={`review-list-item${selected === index ? " review-list-item--selected" : ""}`}
            aria-current={selected === index ? "true" : undefined} onClick={() => onSelect(index)}>
            <span className="review-list-item__number">{String(index + 1).padStart(2, "0")}</span>
            <span className="review-list-item__content">
              <small>{question.category}</small><strong lang="en">{question.question}</strong>
              {standalone && <span><Icon name="check" size={12} /> 제출 완료</span>}
            </span>
            <Icon name="chevron" size={16} />
          </button>
        ))}
      </div>
    </aside>
  )
}

export function AnswerReview({ session, answers, onAnalyze, embedded = false, active = true, selectedQuestion, onSelectQuestion }: {
  session: InterviewSession; answers: SubmittedAnswer[]; onAnalyze?: () => void
  embedded?: boolean; active?: boolean; selectedQuestion?: number; onSelectQuestion?: (index: number) => void
}) {
  const [localSelected, setLocalSelected] = useState(0)
  const selected = selectedQuestion ?? localSelected
  const setSelected = onSelectQuestion ?? setLocalSelected
  const [isPlaying, setIsPlaying] = useState(false)
  const [isMuted, setIsMuted] = useState(false)
  const [progress, setProgress] = useState(0)
  const [videoError, setVideoError] = useState("")
  const [loaded, setLoaded] = useState(false)
  const [ratio, setRatio] = useState(16 / 9)
  const videoRef = useRef<HTMLVideoElement>(null)
  const titleRef = useRef<HTMLHeadingElement>(null)
  const questions = session.questions
  const item = questions[selected]
  const duration = answers.find((answer) => answer.questionId === item.id)?.duration ?? 0
  const videoUrl = answerVideoUrl(session.id, item.id)
  const formatTime = (value: number) => `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(Math.floor(value % 60)).padStart(2, "0")}`
  const Container = embedded ? "section" : "main"

  useEffect(() => {
    if (!active) videoRef.current?.pause()
  }, [active])

  useEffect(() => {
    const video = videoRef.current
    setIsPlaying(false)
    setProgress(0)
    setVideoError("")
    setLoaded(false)
    return () => { video?.pause() }
  }, [selected])

  useLayoutEffect(() => {
    const title = titleRef.current
    if (!title) return
    const fit = () => {
      title.style.fontSize = ""
      let size = parseFloat(getComputedStyle(title).fontSize)
      while (size > 12 && title.scrollHeight > title.clientHeight + 1) {
        size -= 0.5
        title.style.fontSize = `${size}px`
      }
    }
    fit()
    const observer = new ResizeObserver(fit)
    observer.observe(title)
    return () => observer.disconnect()
  }, [selected])

  const selectQuestion = (index: number) => {
    if (index === selected) return
    videoRef.current?.pause()
    setSelected(index)
    setIsPlaying(false)
    setProgress(0)
    setVideoError("")
    setLoaded(false)
  }

  const togglePlayback = () => {
    const video = videoRef.current
    if (!video) return
    if (!video.paused) video.pause()
    else {
      if (video.ended) video.currentTime = 0
      void video.play().catch(() => setVideoError("영상을 재생하지 못했어요. 다시 불러오기를 눌러 주세요."))
    }
  }

  const playbackControls = (
    <div className="review-player__controls">
      <button
        aria-label={isPlaying ? "영상 일시정지" : "영상 재생"}
        onClick={togglePlayback}
        type="button"
      >
        <Icon name={isPlaying ? "pause" : "play"} size={18} />
      </button>
      <input
        aria-label="영상 재생 위치"
        max={Math.max(duration, 0.1)} step="0.01"
        min="0"
        onChange={(event) => {
          const position = Number(event.target.value)
          if (videoRef.current) videoRef.current.currentTime = position
          setProgress(position)
        }}
        style={
          {
            "--video-progress": `${duration ? Math.min(100, progress / duration * 100) : 0}%`,
          } as React.CSSProperties
        }
        type="range"
        value={Math.min(progress, Math.max(duration, 0.1))}
      />
      <span aria-label="영상 길이">
        {formatTime(progress)} / {formatTime(duration)}
      </span>
      <button
        aria-label={isMuted ? "영상 소리 켜기" : "영상 소리 끄기"}
        onClick={() => setIsMuted((value) => !value)}
        type="button"
      >
        <Icon name={isMuted ? "volumeOff" : "volume"} size={18} />
      </button>
    </div>
  )

  return (
    <Container className={embedded ? "analysis-video-review" : "review-page page-shell"}>
      {!embedded && <><header className="app-header">
        <Brand compact />
        <SimulationBadge>답변 확인</SimulationBadge>
      </header>

      <div className="review-heading">
        <span className="step-label">ANSWER REVIEW</span>
        <h1>제출한 답변을 확인해 보세요</h1>
        <p>5개 질문과 답변 영상을 확인한 뒤 분석을 시작해 주세요.</p>
      </div></>}

      <div className={embedded ? "review-layout analysis-review-layout" : "review-layout"}>
        <section className="review-viewer card">
          <div className="review-question">
            <div>
              <span>QUESTION {String(selected + 1).padStart(2, "0")}</span>
              <small>{questions[selected].category}</small>
            </div>
            <h2 ref={titleRef}>{questions[selected].question}</h2>
          </div>

          <div className="review-player" style={{ "--review-video-ratio": ratio } as CSSProperties}>
            <div className="review-player__stage" style={{ aspectRatio: ratio }}>
              <video key={item.id} ref={videoRef} src={videoUrl} className="review-saved-video"
                playsInline preload="metadata" muted={isMuted} aria-label={`${selected + 1}번 저장된 답변 영상`}
                onLoadedMetadata={(event) => {
                  const video = event.currentTarget
                  if (video.videoWidth && video.videoHeight) setRatio(video.videoWidth / video.videoHeight)
                  setLoaded(true)
                }}
                onPlay={() => { setIsPlaying(true); setVideoError("") }} onPause={() => setIsPlaying(false)} onEnded={() => setIsPlaying(false)}
                onTimeUpdate={(event) => setProgress(event.currentTarget.currentTime)}
                onError={() => { setLoaded(false); setVideoError("저장된 영상을 불러오지 못했어요. 서버 연결을 확인한 뒤 다시 불러와 주세요.") }} />
              {!loaded && !videoError && <span className="review-video-message" role="status">영상을 불러오고 있어요…</span>}
              {loaded && !isPlaying && !videoError && (
                <button
                  aria-label={`${selected + 1}번 답변 영상 재생`}
                  className="review-player__center-control"
                  onClick={togglePlayback}
                  type="button"
                >
                  <Icon name="play" size={24} />
                </button>
              )}
              {embedded && playbackControls}
            </div>

            {!embedded && playbackControls}
          </div>

          {(videoError || !embedded) && <div className="review-demo-note">
            {videoError ? <><p role="alert">{videoError}</p><button type="button" onClick={() => {
              setVideoError(""); setLoaded(false); videoRef.current?.load()
            }}>다시 불러오기</button></> : "제출한 답변 영상을 확인할 수 있어요."}
          </div>}
        </section>

        <ReviewQuestionList questions={questions} selected={selected} onSelect={selectQuestion} standalone={!embedded} />
      </div>

      {!embedded && <div className="review-footer">
        <div>
          <span className="review-footer__check">
            <Icon name="check" size={16} />
          </span>
          <p>
            <strong>답변 5개 제출 완료</strong>
            <small>모든 질문과 영상을 확인했다면 분석을 시작해 주세요.</small>
          </p>
        </div>
        <Button disabled={!onAnalyze} onClick={onAnalyze}>
          분석 시작하기
          <Icon name="arrow" />
        </Button>
      </div>}
    </Container>
  )
}

export function Analysis({ error, onRetry, session, transcripts, answers = [], result = null, feedbackLoading = false, feedbackError = "", onFeedbackRetry, onHome, initialTab = "videos", expandCorrectionExample = false }: {
  error: string; onRetry: () => void
  session: InterviewSession; transcripts: InterviewTranscripts | null; answers?: SubmittedAnswer[]
  result?: ResultSource | null; feedbackLoading?: boolean; feedbackError?: string; onFeedbackRetry?: () => void
  onHome?: () => void
  initialTab?: AnalysisTab
  expandCorrectionExample?: boolean
}) {
  const [selected, setSelected] = useState(0)
  const [tab, setTab] = useState(initialTab)
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([])
  const issue = error || feedbackError
  const retry = error ? onRetry : onFeedbackRetry
  const tabs = [
    { id: "videos", label: "영상", icon: "camera", status: "" },
    { id: "texts", label: "답변 텍스트", icon: "mic", status: transcripts ? "" : error ? "변환 실패" : "준비 중" },
    { id: "results", label: "결과", icon: "spark", status: issue ? "다시 시도" : result && !feedbackLoading ? "" : "준비 중" },
  ] as const
  const item = session.questions[selected]
  const text = transcripts?.answers.find(answer => answer.question_id === item.id)?.transcript ?? ""
  const status = feedbackLoading ? "피드백 작성 중" : result ? "분석 완료" : transcripts ? "영상 분석 중" : "텍스트 변환 중"
  return (
    <main className="analysis-page analysis-wait-page page-shell">
      <header className="app-header"><Brand compact onHome={onHome} /></header>
      <section className="analysis-wait-heading">
        <span className="step-label">INTERVIEW ANALYSIS</span>
        <h1>면접 답변 확인</h1>
      </section>
      <div className={`analysis-status${issue ? " analysis-error analysis-status--error" : ""}`}>
        {issue || status === "분석 완료" ? <Icon name={issue ? "refresh" : "check"} size={18} /> : <span className="analysis-spinner" aria-hidden="true" />}
        <p role={issue ? "alert" : "status"} aria-atomic="true">{issue || status}</p>
        {issue && retry && <div className="analysis-actions"><Button onClick={retry} variant="secondary">다시 시도</Button></div>}
      </div>
      <div className="analysis-tabs" role="tablist" aria-label="답변과 결과 확인">
        {tabs.map((item, index) => <button key={item.id} id={`analysis-tab-${item.id}`} type="button" role="tab"
          ref={element => { tabRefs.current[index] = element }}
          aria-selected={tab === item.id} aria-controls={`analysis-panel-${item.id}`} tabIndex={tab === item.id ? 0 : -1}
          onClick={() => setTab(item.id)} onKeyDown={event => {
            const target = event.key === "ArrowRight" ? (index + 1) % tabs.length
              : event.key === "ArrowLeft" ? (index + tabs.length - 1) % tabs.length
              : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : -1
            if (target < 0) return
            event.preventDefault(); setTab(tabs[target].id); tabRefs.current[target]?.focus()
          }}><Icon name={item.icon} size={18} /><span>{item.label}</span>
          {item.status && <small>{item.status}</small>}</button>)}
      </div>
      {tab !== "results" && transcripts?.is_dummy && <div className="demo-notice"><Icon name="spark" /><p>화면 확인용 테스트 답변입니다. 실제 STT 결과가 아니에요.</p></div>}
      <div id="analysis-panel-videos" role="tabpanel" aria-labelledby="analysis-tab-videos" hidden={tab !== "videos"} tabIndex={0}>
        <AnswerReview session={session} answers={answers} embedded active={tab === "videos"} selectedQuestion={selected} onSelectQuestion={setSelected} />
      </div>
      <div id="analysis-panel-texts" role="tabpanel" aria-labelledby="analysis-tab-texts" hidden={tab !== "texts"} tabIndex={0}>
        {transcripts ? <div className="review-layout analysis-review-layout">
          <section className="card analysis-transcript-viewer" aria-label="질문별 답변 텍스트">
            <span className="section-kicker">QUESTION {String(selected + 1).padStart(2, "0")} · {item.category}</span>
            <h2>{item.question}</h2>
            <section className="answer-transcript">
              <h3>내 답변 텍스트</h3>
              <p lang={text.trim() ? "en" : "ko"}>{text.trim() ? text : "인식된 답변 텍스트가 없어요."}</p>
              <small>음성을 자동으로 옮긴 텍스트로, 실제 발화와 다를 수 있어요.</small>
            </section>
          </section>
          <ReviewQuestionList questions={session.questions} selected={selected} onSelect={setSelected} />
        </div> : <section className="card analysis-stt-wait"><Icon name="mic" size={28} /><h2>{error ? "답변 텍스트를 준비하지 못했어요" : "답변 텍스트를 준비하고 있어요"}</h2><p>{error ? "분석을 다시 요청하거나 영상 확인 탭에서 제출한 답변을 확인해 주세요." : "텍스트 변환이 완료되면 이곳에서 질문별 답변을 확인할 수 있어요."}</p></section>}
      </div>
      <div id="analysis-panel-results" role="tabpanel" aria-labelledby="analysis-tab-results" hidden={tab !== "results"} tabIndex={0}>
        {result ? <Results result={result} session={session} embedded feedbackLoading={feedbackLoading}
          active={tab === "results"} expandCorrectionExample={expandCorrectionExample} />
          : <section className="card analysis-stt-wait"><Icon name="spark" size={28} /><h2>{error ? "분석 결과를 준비하지 못했어요" : "아직 분석 결과를 준비하고 있어요"}</h2><p>{error ? "저장된 답변은 유지돼요. 위의 버튼으로 분석을 다시 요청해 주세요." : "분석이 완료되면 이 탭에서 결과를 확인할 수 있어요. 기다리는 동안 영상과 텍스트를 살펴보세요."}</p></section>}
      </div>
    </main>
  )
}

export const Results = FeedbackResults

function SavedAnalysis({ sessionId, initialTab }: { sessionId: string; initialTab: AnalysisTab }) {
  const [data, setData] = useState<Awaited<ReturnType<typeof fetchSavedAnalysis>> | null>(null)
  const [error, setError] = useState("")
  const [attempt, setAttempt] = useState(0)
  const retry = () => { setError(""); setAttempt(value => value + 1) }

  useEffect(() => {
    const request = new AbortController()
    void fetchSavedAnalysis(sessionId, request.signal).then(result => {
      if (!request.signal.aborted) setData(result)
    }).catch(reason => {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : "저장된 분석을 불러오지 못했어요.")
    })
    return () => request.abort()
  }, [sessionId, attempt])

  if (data) return <Analysis {...data} initialTab={initialTab} error="" onRetry={retry} />
  return <main className="page-shell">
    <header className="app-header"><Brand compact /></header>
    <section className="card analysis-stt-wait">
      <p role={error ? "alert" : "status"}>{error || "저장된 분석을 불러오고 있어요."}</p>
      {error && <Button onClick={retry} variant="secondary">다시 불러오기</Button>}
    </section>
  </main>
}

export default function App() {
  const devices = useInterviewDevices()
  const devicesReadyRef = useRef(devices.ready)
  devicesReadyRef.current = devices.ready
  const [screen, setScreen] = useState<Screen>("home")
  const [session, setSession] = useState<InterviewSession | null>(null)
  const [submittedAnswers, setSubmittedAnswers] = useState<SubmittedAnswer[]>([])
  const [questionsLoading, setQuestionsLoading] = useState(false)
  const [questionsError, setQuestionsError] = useState("")
  const [analysisResult, setAnalysisResult] = useState<InterviewResult | null>(null)
  const [analysisError, setAnalysisError] = useState("")
  const [analysisTexts, setAnalysisTexts] = useState<InterviewTranscripts | null>(null)
  const [feedbackLoading, setFeedbackLoading] = useState(false)
  const [feedbackError, setFeedbackError] = useState("")
  const feedbackRef = useRef<AbortController | null>(null)
  useEffect(() => () => feedbackRef.current?.abort(), [])
  const requestRef = useRef<AbortController | null>(null)

  useEffect(() => () => requestRef.current?.abort(), [])

  const goHome = () => {
    feedbackRef.current?.abort()
    feedbackRef.current = null
    setFeedbackLoading(false)
    setFeedbackError("")
    devices.disconnect()
    const request = requestRef.current
    requestRef.current = null
    request?.abort()
    setQuestionsLoading(false)
    setQuestionsError("")
    setSession(null)
    setSubmittedAnswers([])
    setAnalysisTexts(null)
    setAnalysisResult(null)
    setAnalysisError("")
    setScreen("home")
  }

  const startInterview = async () => {
    if (requestRef.current || !devices.ready) return
    const request = new AbortController()
    requestRef.current = request
    setQuestionsLoading(true)
    setQuestionsError("")
    setSession(null)
    setSubmittedAnswers([])
    setAnalysisTexts(null)
    setAnalysisResult(null)
    setAnalysisError("")
    const timeout = window.setTimeout(() => request.abort(), 15000)

    try {
      const created = await createInterview(request.signal)
      if (requestRef.current !== request) return
      if (!devicesReadyRef.current) throw new Error("장치 연결이 끊겼어요. 카메라·마이크를 다시 연결한 뒤 시작해 주세요.")
      setSession(created)
      setScreen("interview")
    } catch (error) {
      if (requestRef.current !== request) return
      setQuestionsError(
        request.signal.aborted
          ? "응답 시간이 초과됐어요. 잠시 후 다시 시도해 주세요."
          : error instanceof TypeError
            ? "질문 서버에 연결할 수 없어요. 백엔드가 실행 중인지 확인해 주세요."
            : error instanceof Error ? error.message : "질문을 불러오지 못했습니다.",
      )
    } finally {
      window.clearTimeout(timeout)
      if (requestRef.current === request) {
        requestRef.current = null
        setQuestionsLoading(false)
      }
    }
  }

  const loadFeedback = async () => {
    if (!session || feedbackRef.current) return
    const request = new AbortController()
    feedbackRef.current = request
    setFeedbackLoading(true)
    setFeedbackError("")
    const timeout = window.setTimeout(() => request.abort(), 360000)
    try {
      const result = await fetchFeedback(session, request.signal)
      if (feedbackRef.current === request) setAnalysisResult(result)
    } catch {
      if (feedbackRef.current === request) setFeedbackError("AI 피드백을 완료하지 못했어요. 답변 텍스트는 계속 확인할 수 있어요.")
    } finally {
      window.clearTimeout(timeout)
      if (feedbackRef.current === request) { feedbackRef.current = null; setFeedbackLoading(false) }
    }
  }

  const startAnalysis = async () => {
    if (!session || requestRef.current) return
    const request = new AbortController()
    requestRef.current = request
    setAnalysisError("")
    setAnalysisResult(null)
    setScreen("analysis")
    let timeout = window.setTimeout(() => request.abort(), 360000)
    try {
      const texts = await transcribeInterview(session, request.signal)
      if (requestRef.current !== request) return
      setAnalysisTexts(texts)
      window.clearTimeout(timeout)
      timeout = window.setTimeout(() => request.abort(), 360000)
      const result = await analyzeInterview(session, request.signal)
      if (requestRef.current !== request) return
      setAnalysisResult(result)
      void loadFeedback()
    } catch (error) {
      if (requestRef.current !== request) return
      setAnalysisError(request.signal.aborted ? "분석 응답 시간이 초과됐어요. 잠시 후 다시 요청해 주세요."
        : error instanceof TypeError ? "분석 서버에 연결할 수 없어요. 잠시 후 다시 요청해 주세요."
        : error instanceof Error ? error.message : "답변을 분석하지 못했어요.")
    } finally {
      window.clearTimeout(timeout)
      if (requestRef.current === request) requestRef.current = null
    }
  }

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "smooth" })
  }, [screen])

  if (import.meta.env.DEV) {
    const preview = new URLSearchParams(window.location.search)
    if (preview.get("preview") === "saved-analysis") {
      const sessionId = preview.get("session") || ""
      const tab = preview.get("tab")
      return <SavedAnalysis key={sessionId} sessionId={sessionId} initialTab={tab === "videos" || tab === "texts" ? tab : "results"} />
    }
    if (preview.get("preview") === "recorded-feedback") {
      return <SavedFeedbackPreview sessionId={preview.get("session") || ""} />
    }
    if (preview.get("preview") === "feedback") {
      const tab = preview.get("tab")
      if (tab === "results" || tab === "texts") {
        const transcripts = {
          session_id: previewSession.id,
          is_dummy: true,
          answers: previewResult.videos.map(({ question_id, transcript }) => ({ question_id, transcript })),
        }
        return <Analysis session={previewSession} result={previewResult} transcripts={transcripts}
          initialTab={tab} expandCorrectionExample error="" onRetry={() => {}} />
      }
      return <FeedbackResults result={previewResult} session={previewSession} expandCorrectionExample />
    }
  }

  return (
    <>
      {screen === "home" && <Home onStart={() => setScreen("guide")} />}
      {screen === "guide" && (
        <Guide
          onBack={goHome}
          onStart={startInterview}
          loading={questionsLoading}
          error={questionsError}
          devices={devices}
        />
      )}
      {screen === "interview" && session && (
        <Interview
          key={session.id}
          sessionId={session.id}
          questions={session.questions}
          devices={devices}
          onExit={goHome}
          onFinish={(answers) => { devices.disconnect(); setSubmittedAnswers(answers); void startAnalysis() }}
        />
      )}
      {screen === "analysis" && session && (
        <Analysis key={session.id} session={session} answers={submittedAnswers} transcripts={analysisTexts} result={analysisResult}
          error={analysisError} onRetry={startAnalysis} feedbackLoading={feedbackLoading} feedbackError={feedbackError} onFeedbackRetry={loadFeedback} onHome={goHome} />
      )}
    </>
  )
}
