import { Fragment, useEffect, useId, useRef, useState } from "react"
import { answerVideoUrl } from "./interviewApi"

const labels = {
  grammar: "문법 교정",
  expression: "더 자연스러운 표현",
  review: "녹음 확인 필요",
}

type Correction = {
  kind: keyof typeof labels
  original: string
  replacement: string | null
  reason: string
  start?: number
}

function isCorrection(value: unknown): value is Correction {
  if (!value || typeof value !== "object") return false
  const entry = value as Partial<Correction>
  return (entry.kind === "grammar" || entry.kind === "expression" || entry.kind === "review")
    && typeof entry.original === "string" && !!entry.original.trim()
    && typeof entry.reason === "string" && !!entry.reason.trim()
    && (entry.kind === "review" || (typeof entry.replacement === "string" && !!entry.replacement.trim()))
}

const wordCharacter = /[\p{L}\p{N}']/u

export function AnswerTranscript({ transcript, corrections, sessionId, questionId, demo, pending, activePanel, expandExample = false }: {
  transcript: string
  corrections: unknown
  sessionId: string
  questionId: string
  demo: boolean
  pending: boolean
  activePanel: boolean
  expandExample?: boolean
}) {
  const detailId = useId()
  const videoRef = useRef<HTMLVideoElement>(null)
  const [showVideo, setShowVideo] = useState(false)
  useEffect(() => {
    if (!activePanel) videoRef.current?.pause()
  }, [activePanel])
  const available = Array.isArray(corrections)
  const matches = (available ? corrections.filter(isCorrection) : []).flatMap(entry => {
    const start = transcript.indexOf(entry.original)
    const end = start + entry.original.length
    if (start < 0 || transcript.indexOf(entry.original, start + 1) !== -1
      || (wordCharacter.test(entry.original[0]) && wordCharacter.test(transcript[start - 1] ?? ""))
      || (wordCharacter.test(entry.original.at(-1) ?? "") && wordCharacter.test(transcript[end] ?? ""))) return []
    return [{ entry, start, end }]
  }).sort((a, b) => a.start - b.start)
  let cursor = 0
  const parts = matches.flatMap(({ entry, start, end }) => {
    if (start < cursor) return []
    const preceding = transcript.slice(cursor, start)
    cursor = end
    return [{ entry, start, preceding }]
  })
  const [active, setActive] = useState<number | null>(() =>
    expandExample ? parts.find(part => part.entry.kind === "grammar")?.start ?? null : null)
  const chosen = parts.find(part => part.start === active)?.entry
  const seek = chosen?.start
  const timed = typeof seek === "number" && Number.isFinite(seek) && seek >= 0

  return <section className="answer-transcript">
    <div className="answer-transcript__heading">
      <h3>{available || pending ? "답변 첨삭" : "내 답변 텍스트"}</h3>
      {parts.length > 0 && <span>첨삭 {parts.length}개</span>}
    </div>
    <p className="answer-transcript__text" lang={transcript.trim() ? "en" : "ko"}>
      {parts.map(({ entry, start, preceding }) => <Fragment key={start}>
        {preceding}<button type="button" className="transcript-mark"
          aria-label={`${entry.original} · ${labels[entry.kind]}`}
          aria-expanded={active === start} aria-controls={active === start ? detailId : undefined}
          onClick={() => { setActive(active === start ? null : start); setShowVideo(false) }}>{entry.original}</button>
      </Fragment>)}
      {transcript.trim() ? transcript.slice(cursor) : "인식된 답변 텍스트가 없어요."}
    </p>
    {parts.length > 0 && <small>밑줄 친 부분을 누르면 첨삭을 볼 수 있어요.</small>}
    {parts.length === 0 && transcript.trim() && (pending || available) && <small>
      {pending ? "첨삭을 준비하고 있어요." : "표시할 첨삭이 없어요."}
    </small>}
    {chosen && <div className="transcript-correction" id={detailId} role="region" aria-label={labels[chosen.kind]} key={active}>
      <strong className="transcript-correction__label">{labels[chosen.kind]}</strong>
      <dl>
        <dt>원문</dt><dd lang="en">{chosen.original}</dd>
        {chosen.kind !== "review" && <><dt>교정</dt><dd lang="en"><strong>{chosen.replacement}</strong></dd></>}
        <dt>{chosen.kind === "review" ? "확인 이유" : "이유"}</dt><dd>{chosen.reason}</dd>
      </dl>
      {chosen.kind === "review" && (demo ? <small>미리보기에는 녹화 영상이 연결되어 있지 않아요.</small>
        : <button type="button" className="transcript-correction__video-button" aria-expanded={showVideo}
          onClick={() => setShowVideo(!showVideo)}>{showVideo ? "영상 접기" : timed ? "해당 구간 다시 듣기" : "답변 영상 열기"}</button>)}
      {showVideo && chosen.kind === "review" && !demo && <video ref={videoRef} controls playsInline
        src={answerVideoUrl(sessionId, questionId)} aria-label="답변 녹화 영상"
        onLoadedMetadata={({ currentTarget }) => {
          if (timed && seek < currentTarget.duration) currentTarget.currentTime = seek
        }} />}
    </div>}
    <small>음성을 자동으로 옮긴 텍스트로, 실제 발화와 다를 수 있어요.</small>
  </section>
}
