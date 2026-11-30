export const interviewCategories = [
  { id: "introduction", category: "자기소개" },
  { id: "personal_values", category: "자기이해 · 직무 가치관" },
  { id: "teamwork_leadership", category: "협업 · 소통 · 리더십" },
  { id: "problem_solving", category: "문제 해결 · 성과 · 주도성" },
  { id: "adaptability_growth", category: "적응력 · 성장 · 업무 관리" },
] as const

export type InterviewQuestion = {
  id: string
  categoryId: string
  category: string
  question: string
  order: number
}

export type InterviewSession = {
  id: string
  questions: InterviewQuestion[]
}

export type SubmittedAnswer = { questionId: string; duration: number }

export const scoreMetrics = [
  { key: "interview_score", label: "면접 평가" },
  { key: "answer_score", label: "답변 평가" },
  { key: "speaking_skills", label: "말하기 능력" },
  { key: "confidence_score", label: "자신감" },
  { key: "facial_expression", label: "표정" },
  { key: "overall_performance", label: "종합 예측" },
] as const

export type ModelScore = { band: string | null; percentile: number | null; percentile_low?: number | null; percentile_high?: number | null }
export type ModelScores = Record<typeof scoreMetrics[number]["key"], ModelScore>
export type Feedback = {
  content_rating: "적절" | "부분적" | "부적절"
  content_reason: string
  overall_band: "상" | "중" | "하"
  band_reason: string
  text: { strength: string; improvement: string }
  audio: { strength: string; improvement: string }
  video: { strength: string; improvement: string }
  summary: string
}
export type VideoResult = {
  question_id: string; transcript: string; scores: ModelScores | null
  skipped?: boolean; warning?: string
  feedback?: Feedback | null; feedback_status?: "ready" | "error" | "skipped"
  feedback_error?: string | null
}
export type InterviewResult = {
  feedback_v1?: unknown
  session_id: string
  is_dummy: boolean
  session: { scores: ModelScores | null }
  videos: VideoResult[]
}

export type InterviewTranscripts = {
  session_id: string
  is_dummy: boolean
  answers: { question_id: string; transcript: string }[]
}

export async function transcribeInterview(session: InterviewSession, signal: AbortSignal): Promise<InterviewTranscripts> {
  const response = await fetch(`/api/interviews/${encodeURIComponent(session.id)}/transcripts`, { method: "POST", signal })
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(isObject(body) && typeof body.detail === "string" ? body.detail
    : "답변 텍스트를 불러오지 못했어요. 잠시 후 다시 요청해 주세요.")
  if (!isObject(body) || body.status !== "ready" || body.session_id !== session.id
    || typeof body.is_dummy !== "boolean" || !Array.isArray(body.answers)
    || body.answers.length !== session.questions.length
    || !body.answers.every((answer: unknown, index: number) => isObject(answer)
      && answer.question_id === session.questions[index].id && typeof answer.transcript === "string")) {
    throw new Error("답변 텍스트와 제출한 질문이 맞지 않거나 누락됐어요. 다시 요청해 주세요.")
  }
  return body as InterviewTranscripts
}

function isScores(value: unknown): value is ModelScores {
  return isObject(value) && scoreMetrics.every(({ key }) => {
    const score = value[key]
    return isObject(score) && (score.band === null || typeof score.band === "string")
      && (score.percentile === null || (typeof score.percentile === "number"
        && Number.isFinite(score.percentile) && score.percentile >= 0 && score.percentile <= 100))
      && ["percentile_low", "percentile_high"].every(field => score[field] === undefined || score[field] === null
        || (typeof score[field] === "number" && Number.isFinite(score[field]) && score[field] >= 0 && score[field] <= 100))
  })
}

function isFeedback(value: unknown): value is Feedback {
  return isObject(value) && ["적절", "부분적", "부적절"].includes(String(value.content_rating))
    && ["상", "중", "하"].includes(String(value.overall_band))
    && ["content_reason", "band_reason", "summary"].every(key => typeof value[key] === "string" && String(value[key]).trim())
    && ["text", "audio", "video"].every(key => {
      const section = value[key]
      return isObject(section) && ["strength", "improvement"].every(field => typeof section[field] === "string" && String(section[field]).trim())
    })
}

function readResult(body: unknown, session: InterviewSession): InterviewResult {
  if (!isObject(body) || body.status !== "success" || body.session_id !== session.id
    || typeof body.is_dummy !== "boolean" || !isObject(body.session)
    || (body.session.scores !== null && !isScores(body.session.scores)) || !Array.isArray(body.videos)
    || body.videos.length !== session.questions.length
    || !body.videos.every((video: unknown, index: number) => isObject(video)
      && video.question_id === session.questions[index].id && typeof video.transcript === "string"
      && (isScores(video.scores) || (video.scores === null && video.skipped === true && typeof video.warning === "string"))
      && (video.feedback == null || isFeedback(video.feedback)))) {
    throw new Error("분석 결과와 제출한 질문이 맞지 않거나 결과가 누락됐어요. 다시 시도해 주세요.")
  }
  return body as InterviewResult
}

export async function fetchFeedback(session: InterviewSession, signal: AbortSignal): Promise<InterviewResult> {
  const response = await fetch(`/api/interviews/${encodeURIComponent(session.id)}/feedback`, { method: "POST", signal })
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error("피드백을 불러오지 못했어요. 답변은 유지되니 잠시 후 다시 요청해 주세요.")
  return readResult(body, session)
}

export async function fetchSavedAnalysis(sessionId: string, signal: AbortSignal) {
  if (!/^[a-f0-9]{32}$/.test(sessionId)) throw new Error("올바른 면접 세션 주소가 필요해요.")
  const response = await fetch(`/api/interviews/${sessionId}/result?include_recordings=true`, { cache: "no-store", signal })
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(isObject(body) && typeof body.detail === "string"
    ? body.detail : "저장된 분석 결과를 불러오지 못했어요.")
  if (!isObject(body) || !Array.isArray(body.videos) || body.videos.length !== interviewCategories.length
    || !Array.isArray(body.recordings) || body.recordings.length !== body.videos.length) {
    throw new Error("저장된 영상과 질문 정보를 불러오지 못했어요.")
  }
  const questions = body.videos.map((video: unknown, index): InterviewQuestion => {
    if (!isObject(video) || typeof video.question_id !== "string" || !video.question_id
      || typeof video.question !== "string" || !video.question
      || typeof video.category !== "string") throw new Error("저장된 질문 정보가 올바르지 않아요.")
    return { id: video.question_id, question: video.question, order: index + 1, categoryId: video.category,
      category: interviewCategories.find(item => item.id === video.category)?.category ?? video.category }
  })
  const session = { id: sessionId, questions }
  const result = readResult(body, session)
  const answers = body.recordings.map((recording: unknown, index): SubmittedAnswer => {
    if (!isObject(recording) || recording.question_id !== questions[index].id
      || typeof recording.duration_seconds !== "number" || !Number.isFinite(recording.duration_seconds)
      || recording.duration_seconds < 0) throw new Error("저장된 영상의 길이 정보가 올바르지 않아요.")
    return { questionId: questions[index].id, duration: recording.duration_seconds }
  })
  const transcripts: InterviewTranscripts = { session_id: sessionId, is_dummy: result.is_dummy,
    answers: result.videos.map(({ question_id, transcript }) => ({ question_id, transcript })) }
  return { session, result, answers, transcripts }
}

export async function analyzeInterview(session: InterviewSession, signal: AbortSignal): Promise<InterviewResult> {
  const response = await fetch(`/api/interviews/${encodeURIComponent(session.id)}/analyze`, {
    method: "POST", signal,
  })
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(isObject(body) && typeof body.detail === "string"
    ? body.detail : "답변을 분석하지 못했어요. 잠시 후 다시 시도해 주세요.")
  return readResult(body, session)
}

export function answerVideoUrl(sessionId: string, questionId: string) {
  return `/api/interviews/${encodeURIComponent(sessionId)}/answers/${encodeURIComponent(questionId)}/video`
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

export async function uploadAnswer(sessionId: string, questionId: string, blob: Blob, duration: number, signal: AbortSignal) {
  const form = new FormData()
  form.append("video", blob, "answer.webm")
  form.append("duration_seconds", String(duration))
  const response = await fetch(`/api/interviews/${encodeURIComponent(sessionId)}/answers/${encodeURIComponent(questionId)}`, {
    method: "POST", body: form, signal,
  })
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(isObject(body) && typeof body.detail === "string" ? body.detail : "답변 영상을 저장하지 못했어요. 다시 제출해 주세요.")
  if (!isObject(body) || body.status !== "saved" || body.session_id !== sessionId || body.question_id !== questionId) {
    throw new Error("저장 완료를 확인하지 못했어요. 영상을 유지하고 있으니 다시 제출해 주세요.")
  }
}

export async function createInterview(signal: AbortSignal): Promise<InterviewSession> {
  const response = await fetch("/api/interviews", { method: "POST", signal })
  const body: unknown = await response.json().catch(() => null)

  if (!response.ok) {
    throw new Error(
      isObject(body) && typeof body.detail === "string"
        ? body.detail
        : "질문을 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.",
    )
  }

  if (!isObject(body) || typeof body.session_id !== "string"
    || !/^[a-f0-9]{32}$/.test(body.session_id)
    || !Array.isArray(body.questions) || body.questions.length !== 5) {
    throw new Error("서버에서 받은 면접 정보가 올바르지 않습니다. 다시 시도해 주세요.")
  }

  const questions = body.questions.map((item: unknown, index: number): InterviewQuestion => {
    const category = interviewCategories[index]
    if (!isObject(item) || typeof item.id !== "string" || !item.id.trim()
      || typeof item.text !== "string" || !item.text.trim()
      || item.category !== category.id || item.order !== index + 1) {
      throw new Error("서버에서 받은 질문 정보가 올바르지 않습니다. 다시 시도해 주세요.")
    }
    return {
      id: item.id,
      categoryId: category.id,
      category: category.category,
      question: item.text,
      order: index + 1,
    }
  })

  if (new Set(questions.map((question) => question.id)).size !== questions.length) {
    throw new Error("질문 정보가 중복되었습니다. 다시 시도해 주세요.")
  }

  return { id: body.session_id, questions }
}
