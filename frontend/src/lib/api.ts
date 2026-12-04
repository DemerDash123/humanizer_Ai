export type Me = { id: string; email: string; name: string; csrf: string; training_consent: boolean; local?: boolean };

let csrf = "";
export const setCsrf = (t: string) => { csrf = t; };

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

async function request<T>(method: string, path: string, body?: unknown, isForm = false): Promise<T> {
  const headers: Record<string, string> = {};
  if (method !== "GET") headers["X-CSRF-Token"] = csrf;
  if (body !== undefined && !isForm) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method, headers, credentials: "same-origin",
      body: body === undefined ? undefined : isForm ? (body as FormData) : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "Cannot reach the server. Check that the backend is running.");
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status}).`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* ignore */ }
    throw new ApiError(res.status, msg);
  }
  const ct = res.headers.get("content-type") || "";
  return (ct.includes("application/json") ? res.json() : (res.text() as unknown)) as Promise<T>;
}

export const api = {
  get: <T,>(p: string) => request<T>("GET", p),
  post: <T,>(p: string, b?: unknown) => request<T>("POST", p, b ?? {}),
  put: <T,>(p: string, b?: unknown) => request<T>("PUT", p, b ?? {}),
  patch: <T,>(p: string, b?: unknown) => request<T>("PATCH", p, b ?? {}),
  del: <T,>(p: string) => request<T>("DELETE", p),
  upload: <T,>(p: string, fd: FormData) => request<T>("POST", p, fd, true),
};

/** Download a file from the API (keeps cookies, shows server error text on failure). */
export async function download(path: string, fallbackName: string) {
  const res = await fetch(`/api${path}`, { credentials: "same-origin" });
  if (!res.ok) {
    let msg = `Download failed (${res.status}).`;
    try { const j = await res.json(); if (j.detail) msg = j.detail; } catch { /* ignore */ }
    throw new ApiError(res.status, msg);
  }
  const blob = await res.blob();
  const cd = res.headers.get("content-disposition") || "";
  const m = /filename\*=UTF-8''([^;]+)/.exec(cd);
  const name = m ? decodeURIComponent(m[1]) : fallbackName;
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ---------- types ----------
export type Block = { id: string; text: string; kind: string; page?: number | null; ocr?: boolean };
export type AnalysisSummary = {
  id: string; document_id: string; revision_id: string | null; status: "queued" | "running" | "done" | "failed";
  error: string | null; verdict: string | null; ai_score: number | null; ai_fraction: number | null;
  model_version: string | null; created_at: string; finished_at: string | null; document_name?: string;
};
export type DocSummary = {
  id: string; name: string; filename: string; source: string; format: string; work_format: string; size: number;
  words: number; created_at: string; warnings: string[]; pages: number | null; revisions: number;
  last_analysis: AnalysisSummary | null;
};
export type SentenceResult = { block_id: string; start: number; end: number; words: number; score: number; label: "ai" | "uncertain" | "human"; evidence: string };
export type FeatureReason = { feature: string; direction: "ai" | "human"; value: number; human_typical: number; ai_typical: number };
export type ParagraphResult = {
  index: number; block_ids: string[]; words: number; score: number; label: "ai" | "uncertain" | "human";
  signals?: Record<string, unknown>; feature_reasons?: FeatureReason[]; ai_leaning_terms?: string[]; human_leaning_terms?: string[];
};
export type AnalysisResult = {
  model_version: string; verdict: string; ai_score: number; ai_fraction: number; uncertain_fraction: number; human_fraction: number;
  total_words: number; analysed_words: number;
  counts: { paragraphs: number; ai_paragraphs: number; uncertain_paragraphs: number; sentences: number; ai_sentences: number; uncertain_sentences: number };
  reliability: { level: string; note: string }; explanation: string;
  reasons: { signals?: Record<string, unknown>; feature_reasons?: FeatureReason[]; ai_leaning_terms?: string[]; human_leaning_terms?: string[] };
  warnings: string[]; paragraphs: ParagraphResult[]; sentences: SentenceResult[];
};
export type AnalysisFull = AnalysisSummary & {
  result?: AnalysisResult; blocks?: Block[];
  document?: { id: string; name: string; format: string; work_format: string; warnings: string[]; pages: number | null };
};
export type Hunk = { op: "equal" | "replace" | "insert" | "delete"; a: string; b: string };
export type RevParagraph = { id: string; kind: string; original: string; revised: string; final: string; hunks: Hunk[]; changed: boolean };
export type Check = { paragraphs: number[]; ok: boolean; missing: string[]; new_numbers: string[]; new_citations: string[]; length_ratio: number; issues: string[]; retried?: boolean };
export type Revision = {
  id: string; document_id: string; name: string; style: string; intensity: string; provider: string; model: string;
  status: "queued" | "running" | "done" | "failed"; error: string | null; created_at: string; updated_at: string | null;
  paragraphs?: RevParagraph[]; checks?: Check[]; errors?: string[]; stats?: { similarity: number; words_before: number; words_after: number };
};
export type DocDetail = DocSummary & { blocks: Block[]; analyses: AnalysisSummary[]; revision_list: Revision[] };
export type Engine = { provider: string; model: string; base_url: string | null; local: boolean; configured: boolean; reachable: boolean; status: string };
export type DetectorStatus = { active: boolean; name?: string; source?: string; reason?: string | null };
export type Provider = Engine & { engines?: { local: Engine; cloud: Engine }; cloud_editable?: boolean; detector?: DetectorStatus };
export const CLOUD_MODELS: [string, string][] = [
  ["openai/gpt-oss-120b", "GPT-OSS 120B (recommended, stable)"],
  ["qwen/qwen3.8-27b", "Qwen 3.8 27B (preview)"],
  ["minimaxai/minimax-m2.7", "MiniMax M2.7 (preview)"],
  ["openai/gpt-oss-20b", "GPT-OSS 20B (faster)"],
];
