export const VERDICTS: Record<string, { label: string; tone: string; desc: string }> = {
  likely_ai: { label: "Likely AI-generated", tone: "bg-amber-100 text-amber-900 dark:bg-amber-400/20 dark:text-amber-200", desc: "Strong AI-text indicators across most of the text" },
  likely_human: { label: "Likely human-written", tone: "bg-emerald-100 text-emerald-900 dark:bg-emerald-400/15 dark:text-emerald-200", desc: "No passage crossed the AI threshold" },
  mixed: { label: "Mixed / edited", tone: "bg-orange-100 text-orange-900 dark:bg-orange-400/20 dark:text-orange-200", desc: "Some passages look AI-generated, others human" },
  uncertain: { label: "Inconclusive", tone: "bg-slate-200 text-slate-800 dark:bg-slate-700 dark:text-slate-200", desc: "Indicators are between the human and AI patterns" },
  insufficient_text: { label: "Too little text", tone: "bg-slate-200 text-slate-800 dark:bg-slate-700 dark:text-slate-200", desc: "Not enough words for a judgement" },
  unsupported_language: { label: "Unsupported language", tone: "bg-slate-200 text-slate-800 dark:bg-slate-700 dark:text-slate-200", desc: "Detector supports English only" },
};
export const verdictLabel = (v?: string | null) => (v ? VERDICTS[v]?.label ?? v : "—");
export const fmtDate = (s: string) => new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
export const fmtBytes = (n: number) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1048576).toFixed(1)} MB`);
export const STYLES = [
  ["natural", "Natural & conversational"], ["academic", "Academic"], ["professional", "Professional"],
  ["simple", "Simple & clear"], ["formal", "Formal"], ["personal", "Keep my personal style"],
] as const;
export const INTENSITIES = [
  ["light", "Light", "Grammar and flow fixes only"],
  ["medium", "Medium", "Better structure and readability"],
  ["strong", "Strong", "Restructure awkward or repetitive writing"],
] as const;
