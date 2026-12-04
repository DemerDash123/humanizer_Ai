import { ChevronLeft, ChevronRight, Download, FileImage, FileText, Minus, Plus, RefreshCw, Sparkles } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, download, type AnalysisFull, type Block, type ParagraphResult, type SentenceResult } from "../lib/api";
import { fmtDate, verdictLabel } from "../lib/format";
import { Alert, Gauge, ShareBar, Spinner, Stat, VerdictBadge, useToast } from "../components/ui";

type Range = { key: number; blockId: string; start: number; end: number; label: "ai" | "uncertain"; score: number; sentences: SentenceResult[] };

function buildRanges(sents: SentenceResult[], blocks: Block[], showUnc: boolean): Range[] {
  const order = new Map(blocks.map((b, i) => [b.id, i]));
  const sorted = [...sents].sort((a, b) => (order.get(a.block_id)! - order.get(b.block_id)!) || a.start - b.start);
  const out: Range[] = [];
  for (const s of sorted) {
    if (s.label === "human" || (s.label === "uncertain" && !showUnc)) continue;
    const last = out[out.length - 1];
    if (last && last.blockId === s.block_id && last.label === s.label && s.start - last.end <= 2) {
      last.end = s.end; last.score = Math.max(last.score, s.score); last.sentences.push(s);
    } else out.push({ key: out.length, blockId: s.block_id, start: s.start, end: s.end, label: s.label as "ai" | "uncertain", score: s.score, sentences: [s] });
  }
  return out;
}

const READABLE: Record<string, string> = {
  sentence_length_mean: "Average sentence length (words)", sentence_length_variation: "Sentence-length variation", vocabulary_diversity: "Vocabulary diversity (MATTR)",
  contraction_rate: "Contractions per word", out_of_vocabulary_rate: "Rare / misspelled word rate", transition_sentence_starts: "Share of sentences opening with a formal transition",
};

export default function AnalysisPage() {
  const { id } = useParams();
  const nav = useNavigate();
  const toast = useToast();
  const [a, setA] = useState<AnalysisFull | null>(null);
  const [err, setErr] = useState("");
  const [showUnc, setShowUnc] = useState(true);
  const [sel, setSel] = useState<number | null>(null);
  const [zoom, setZoom] = useState(100);
  const [view, setView] = useState<"text" | "page">("text");
  const [dl, setDl] = useState("");
  const viewer = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let stop = false; let t: number;
    const poll = async () => {
      try {
        const r = await api.get<AnalysisFull>(`/analyses/${id}`);
        if (stop) return;
        setA(r);
        if (r.status === "queued" || r.status === "running") t = window.setTimeout(poll, 1200);
      } catch (e) { setErr((e as Error).message); }
    };
    poll();
    return () => { stop = true; clearTimeout(t); };
  }, [id]);

  const res = a?.result;
  const blocks = a?.blocks ?? [];
  const ranges = useMemo(() => (res ? buildRanges(res.sentences, blocks, showUnc) : []), [res, blocks, showUnc]);
  const unitOf = useMemo(() => {
    const m = new Map<string, ParagraphResult>();
    res?.paragraphs.forEach((p) => p.block_ids.forEach((b) => m.set(b, p)));
    return m;
  }, [res]);

  useEffect(() => {
    if (sel == null) return;
    const el = viewer.current?.querySelector(`[data-range="${sel}"]`);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [sel]);

  const doDownload = async (fmt: string) => {
    setDl(fmt);
    try { await download(`/analyses/${id}/export?format=${fmt}&uncertain=${showUnc}`, `annotated.${fmt}`); }
    catch (e) { toast("error", (e as Error).message); } finally { setDl(""); }
  };

  const reanalyze = async () => {
    if (!a) return;
    const n = await api.post<AnalysisFull>(`/documents/${a.document_id}/analyses`, { revision_id: a.revision_id });
    nav(`/analysis/${n.id}`);
  };

  if (err) return <Alert kind="error">{err}</Alert>;
  if (!a) return <Spinner label="Loading analysis…" />;
  if (a.status === "queued" || a.status === "running")
    return <div className="card flex flex-col items-center gap-3 p-12"><Spinner label={a.status === "queued" ? "Waiting in queue…" : "Analysing document… long documents can take a minute."} /></div>;
  if (a.status === "failed") return <Alert kind="error">{a.error ?? "Analysis failed."} <button className="ml-2 underline" onClick={reanalyze}>Try again</button></Alert>;
  if (!res) return null;

  const cur = sel != null ? ranges[sel] : null;
  const curUnit = cur ? unitOf.get(cur.blockId) : undefined;
  const go = (d: number) => { if (!ranges.length) return; setSel((s) => (s == null ? (d > 0 ? 0 : ranges.length - 1) : (s + d + ranges.length) % ranges.length)); };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="text-xs text-slate-500"><Link to="/history" className="hover:underline">History</Link> / Analysis · {fmtDate(a.created_at)}</p>
          <h1 className="truncate text-2xl font-semibold">{a.document?.name}{a.revision_id ? " — revision" : ""}</h1>
          <div className="mt-2 flex flex-wrap items-center gap-2"><VerdictBadge verdict={res.verdict} large /><span className="text-xs text-slate-500">Model v{res.model_version}</span></div>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn-outline" onClick={() => doDownload("pdf")} disabled={!!dl}>{dl === "pdf" ? <Spinner /> : <Download className="h-4 w-4" />}Annotated PDF</button>
          <button className="btn-outline" onClick={() => doDownload("docx")} disabled={!!dl}>{dl === "docx" ? <Spinner /> : <Download className="h-4 w-4" />}Annotated Word</button>
          <button className="btn-ghost" onClick={() => doDownload("json")} disabled={!!dl}>JSON report</button>
          <button className="btn-ghost" onClick={reanalyze} title="Run the detector again"><RefreshCw className="h-4 w-4" />Re-run</button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="card flex flex-col items-center justify-center gap-2 p-5">
          <Gauge value={res.ai_score} label="Document AI-indicator score" />
          <p className="text-center text-xs text-slate-500">0 = typical of human text, 100 = typical of AI text in our benchmark. Not a probability of authorship.</p>
        </div>
        <div className="card space-y-4 p-5 lg:col-span-2">
          <div><h2 className="mb-2 text-sm font-semibold">Share of analysed words</h2><ShareBar ai={res.ai_fraction} unc={res.uncertain_fraction} human={res.human_fraction} /></div>
          <p className="text-sm leading-relaxed">{res.explanation}</p>
          <p className="text-xs text-slate-500">Reliability: <b className="capitalize">{res.reliability.level.replace("_", " ")}</b> — {res.reliability.note}</p>
        </div>
      </div>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Stat label="Words analysed" value={res.analysed_words.toLocaleString()} hint={`${res.total_words.toLocaleString()} in document`} />
        <Stat label="Flagged paragraphs" value={`${res.counts.ai_paragraphs}`} hint={`${res.counts.uncertain_paragraphs} uncertain of ${res.counts.paragraphs}`} />
        <Stat label="Flagged sentences" value={`${res.counts.ai_sentences}`} hint={`${res.counts.uncertain_sentences} uncertain of ${res.counts.sentences}`} />
        <Stat label="Assessment" value={<span className="text-base">{verdictLabel(res.verdict)}</span>} />
      </div>
      {[...(a.document?.warnings ?? []), ...res.warnings].map((w, i) => <Alert key={i} kind="warn">{w}</Alert>)}

      <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
        <section className="card min-w-0" aria-label="Document viewer">
          <div className="flex flex-wrap items-center gap-2 border-b border-slate-200 px-4 py-2 dark:border-slate-800">
            <div className="inline-flex rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800" role="tablist">
              <button role="tab" aria-selected={view === "text"} onClick={() => setView("text")} className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium ${view === "text" ? "bg-white shadow-sm dark:bg-slate-900" : "text-slate-500"}`}><FileText className="h-3.5 w-3.5" />Interactive</button>
              <button role="tab" aria-selected={view === "page"} onClick={() => setView("page")} className={`flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium ${view === "page" ? "bg-white shadow-sm dark:bg-slate-900" : "text-slate-500"}`}><FileImage className="h-3.5 w-3.5" />Page view</button>
            </div>
            <div className="mx-2 h-5 w-px bg-slate-200 dark:bg-slate-700" />
            <button className="btn-ghost p-1.5" onClick={() => go(-1)} aria-label="Previous highlighted passage" disabled={!ranges.length}><ChevronLeft className="h-4 w-4" /></button>
            <span className="text-xs tabular-nums text-slate-500">{ranges.length ? `${sel == null ? "–" : sel + 1} / ${ranges.length}` : "No highlights"}</span>
            <button className="btn-ghost p-1.5" onClick={() => go(1)} aria-label="Next highlighted passage" disabled={!ranges.length}><ChevronRight className="h-4 w-4" /></button>
            <div className="mx-2 h-5 w-px bg-slate-200 dark:bg-slate-700" />
            <button className="btn-ghost p-1.5" onClick={() => setZoom((z) => Math.max(60, z - 10))} aria-label="Zoom out"><Minus className="h-4 w-4" /></button>
            <span className="w-10 text-center text-xs tabular-nums">{zoom}%</span>
            <button className="btn-ghost p-1.5" onClick={() => setZoom((z) => Math.min(220, z + 10))} aria-label="Zoom in"><Plus className="h-4 w-4" /></button>
            <label className="ml-auto flex items-center gap-2 text-xs"><input type="checkbox" checked={showUnc} onChange={(e) => { setShowUnc(e.target.checked); setSel(null); }} />Show uncertain (orange)</label>
          </div>
          {view === "text" ? (
            <div ref={viewer} className="max-h-[75vh] overflow-auto px-6 py-6 font-serif leading-relaxed sm:px-10" style={{ fontSize: `${(zoom / 100) * 16}px` }}>
              {blocks.filter((b) => b.kind !== "furniture").map((b) => (
                <BlockView key={b.id} block={b} ranges={ranges.filter((r) => r.blockId === b.id)} sel={sel} onSel={setSel} unit={unitOf.get(b.id)} />
              ))}
            </div>
          ) : <PageView id={id!} zoom={zoom} />}
        </section>

        <aside className="space-y-4">
          <div className="card p-4" aria-live="polite">
            {cur ? (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className={`chip ${cur.label === "ai" ? "bg-yellow-200 text-yellow-900" : "bg-orange-200 text-orange-900"}`}>{cur.label === "ai" ? "Elevated AI indicators" : "Uncertain — review"}</span>
                  <span className="text-sm tabular-nums">score {(cur.score * 100).toFixed(0)}/100</span>
                </div>
                <blockquote className="max-h-40 overflow-auto border-l-4 border-yellow-300 pl-3 font-serif text-sm">
                  {blocks.find((b) => b.id === cur.blockId)?.text.slice(cur.start, cur.end)}
                </blockquote>
                <p className="text-xs text-slate-500">
                  {cur.sentences.length} sentence(s). {cur.sentences.some((s) => s.evidence === "paragraph")
                    ? "Some sentences were too short to judge alone and inherit their paragraph's assessment."
                    : "Each sentence was scored with its neighbouring sentences (≥40-word window)."}
                </p>
                {curUnit && <Reasons unit={curUnit} />}
                <button className="btn-primary w-full" onClick={() => nav(`/humanizer?doc=${a.document_id}&blocks=${encodeURIComponent(cur.blockId)}`)}>
                  <Sparkles className="h-4 w-4" />Revise this paragraph in Humanizer
                </button>
              </div>
            ) : (
              <div className="space-y-3">
                <h2 className="text-sm font-semibold">Why this result?</h2>
                <p className="text-xs text-slate-500">Click a highlighted passage to see its analysis. Document-wide signals:</p>
                <SignalList signals={res.reasons.signals} />
                {!!res.reasons.feature_reasons?.length && <FeatureReasons reasons={res.reasons.feature_reasons} />}
              </div>
            )}
          </div>
          <div className="card p-4">
            <h2 className="mb-2 text-sm font-semibold">Paragraph-by-paragraph</h2>
            <ol className="max-h-[420px] space-y-1 overflow-auto text-sm">
              {res.paragraphs.map((p) => {
                const b = blocks.find((x) => x.id === p.block_ids[0]);
                return (
                  <li key={p.index}>
                    <button className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left hover:bg-slate-50 dark:hover:bg-slate-800"
                      onClick={() => { setView("text"); const i = ranges.findIndex((r) => p.block_ids.includes(r.blockId)); if (i >= 0) setSel(i); else viewer.current?.querySelector(`[data-block="${p.block_ids[0]}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" }); }}>
                      <i className={`h-2.5 w-2.5 shrink-0 rounded-full ${p.label === "ai" ? "bg-yellow-400" : p.label === "uncertain" ? "bg-orange-400" : "bg-emerald-500"}`} />
                      <span className="min-w-0 flex-1 truncate">{b?.text.slice(0, 80)}</span>
                      <span className="tabular-nums text-xs text-slate-500">{(p.score * 100).toFixed(0)}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
          </div>
        </aside>
      </div>
    </div>
  );
}

function BlockView({ block, ranges, sel, onSel, unit }: { block: Block; ranges: Range[]; sel: number | null; onSel: (n: number) => void; unit?: ParagraphResult }) {
  const parts: React.ReactNode[] = [];
  let pos = 0;
  for (const r of ranges) {
    if (r.start > pos) parts.push(block.text.slice(pos, r.start));
    parts.push(
      <mark key={r.key} data-range={r.key} tabIndex={0} role="button"
        aria-label={`${r.label === "ai" ? "Elevated AI indicators" : "Uncertain"} passage, score ${(r.score * 100).toFixed(0)}`}
        className={`${r.label === "ai" ? "hl-ai" : "hl-unc"} ${sel === r.key ? "hl-active" : ""}`}
        onClick={() => onSel(r.key)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onSel(r.key)}>
        {block.text.slice(r.start, r.end)}
      </mark>,
    );
    pos = r.end;
  }
  if (pos < block.text.length) parts.push(block.text.slice(pos));
  const cls = block.kind === "heading" ? "mt-6 mb-2 font-sans text-[1.15em] font-semibold" : block.kind === "list_item" ? "mb-2 pl-6" : block.kind === "table_cell" ? "mb-2 rounded border border-slate-200 px-3 py-1 text-[0.92em] dark:border-slate-700" : block.kind === "footnote" ? "mb-2 text-[0.85em] text-slate-500" : "mb-4";
  return (
    <div data-block={block.id} className={`group relative ${cls}`}>
      {unit && unit.block_ids[0] === block.id && block.kind !== "heading" && (
        <span className="absolute -left-5 top-1 hidden h-2 w-2 rounded-full sm:block" title={`Paragraph score ${(unit.score * 100).toFixed(0)}`}
          style={{ background: unit.label === "ai" ? "#facc15" : unit.label === "uncertain" ? "#fb923c" : "#10b981" }} />
      )}
      {block.ocr && <span className="mr-1 align-middle font-sans text-[10px] uppercase text-slate-400">OCR</span>}
      {parts}
    </div>
  );
}

function PageView({ id, zoom }: { id: string; zoom: number }) {
  const [pages, setPages] = useState<number | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.get<{ pages: number }>(`/analyses/${id}/pages`).then((r) => setPages(r.pages)).catch((e) => setErr(e.message)); }, [id]);
  if (err) return <div className="p-4"><Alert kind="error">{err}</Alert></div>;
  if (pages == null) return <div className="p-6"><Spinner label="Rendering pages…" /></div>;
  return (
    <div className="max-h-[75vh] space-y-4 overflow-auto bg-slate-100 p-4 dark:bg-slate-950">
      {Array.from({ length: pages }, (_, i) => (
        <img key={i} src={`/api/analyses/${id}/pages/${i}?zoom=1.6`} alt={`Page ${i + 1} with highlights`} loading="lazy"
          className="mx-auto bg-white shadow" style={{ width: `${zoom * 0.8}%`, maxWidth: "none" }} />
      ))}
    </div>
  );
}

function SignalList({ signals }: { signals?: Record<string, unknown> }) {
  if (!signals) return null;
  return (
    <dl className="space-y-1 text-xs">
      {Object.entries(signals).map(([k, v]) => k === "llm_associated_phrases" ? (
        <div key={k}><dt className="text-slate-500">LLM-associated phrases found</dt><dd>{(v as string[]).length ? (v as string[]).join(", ") : "none"}</dd></div>
      ) : (
        <div key={k} className="flex justify-between gap-2"><dt className="text-slate-500">{READABLE[k] ?? k}</dt><dd className="tabular-nums">{String(v)}</dd></div>
      ))}
    </dl>
  );
}

function FeatureReasons({ reasons }: { reasons: { feature: string; direction: string; value: number; human_typical: number; ai_typical: number }[] }) {
  return (
    <div>
      <h3 className="mb-1 text-xs font-semibold">Signals compared with typical texts</h3>
      <ul className="space-y-1 text-xs">
        {reasons.map((r, i) => (
          <li key={i}><span className={r.direction === "ai" ? "text-amber-600" : "text-emerald-600"}>{r.direction === "ai" ? "AI-like" : "Human-like"}:</span> {r.feature} ({r.value}; typical human {r.human_typical.toFixed(3)}, typical AI {r.ai_typical.toFixed(3)})</li>
        ))}
      </ul>
    </div>
  );
}

function Reasons({ unit }: { unit: ParagraphResult }) {
  return (
    <div className="space-y-2 border-t border-slate-200 pt-3 text-xs dark:border-slate-800">
      <p>Paragraph score <b>{(unit.score * 100).toFixed(0)}/100</b> over {unit.words} words.</p>
      {!!unit.feature_reasons?.length && <FeatureReasons reasons={unit.feature_reasons} />}
      {!!unit.ai_leaning_terms?.length && <p><span className="text-slate-500">Wording that leaned AI in training data:</span> {unit.ai_leaning_terms.join(", ")}</p>}
      {!!unit.human_leaning_terms?.length && <p><span className="text-slate-500">Wording that leaned human:</span> {unit.human_leaning_terms.join(", ")}</p>}
      <SignalList signals={unit.signals} />
    </div>
  );
}
