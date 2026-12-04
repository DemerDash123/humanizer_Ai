import { Check, Download, FileSearch, Pencil, RotateCcw, Save, Sparkles, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, download, type AnalysisSummary, type Check as CheckT, type Revision } from "../lib/api";
import { INTENSITIES, STYLES } from "../lib/format";
import { Alert, Spinner, useToast } from "../components/ui";

type PState = { accepted: boolean[]; manual: string | null };

function compose(hunks: { op: string; a: string; b: string }[], accepted: boolean[]) {
  return hunks.map((h, i) => (h.op === "equal" ? h.a : accepted[i] ? h.b : h.a)).join("");
}

export default function RevisionPage() {
  const { id } = useParams();
  const nav = useNavigate();
  const toast = useToast();
  const [rev, setRev] = useState<Revision | null>(null);
  const [err, setErr] = useState("");
  const [st, setSt] = useState<PState[]>([]);
  const [editing, setEditing] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState("");
  const [pick, setPick] = useState<Set<number>>(new Set());
  const [style, setStyle] = useState("natural");
  const [intensity, setIntensity] = useState("medium");

  useEffect(() => {
    let stop = false; let t: number;
    const poll = async () => {
      try {
        const r = await api.get<Revision>(`/revisions/${id}`);
        if (stop) return;
        setRev(r);
        setStyle(r.style); setIntensity(r.intensity);
        if (r.status === "queued" || r.status === "running") t = window.setTimeout(poll, 1500);
        else if (r.paragraphs) {
          setSt(r.paragraphs.map((p) => {
            const all = p.hunks.map(() => true);
            if (p.final === compose(p.hunks, all)) return { accepted: all, manual: null };
            if (p.final === p.original) return { accepted: p.hunks.map(() => false), manual: null };
            return { accepted: all, manual: p.final };
          }));
        }
      } catch (e) { setErr((e as Error).message); }
    };
    poll();
    return () => { stop = true; clearTimeout(t); };
  }, [id]);

  const finals = useMemo(() => rev?.paragraphs?.map((p, i) => (st[i]?.manual ?? compose(p.hunks, st[i]?.accepted ?? []))) ?? [], [rev, st]);
  const checkFor = (i: number): CheckT | undefined => rev?.checks?.slice().reverse().find((c) => c.paragraphs.includes(i));
  const changedCount = rev?.paragraphs?.filter((p) => p.changed).length ?? 0;

  const update = (i: number, f: (p: PState) => PState) => { setSt((s) => s.map((x, j) => (j === i ? f(x) : x))); setDirty(true); };
  const setAll = (v: boolean) => { setSt((s) => s.map((x) => ({ accepted: x.accepted.map(() => v), manual: null }))); setDirty(true); };

  const save = async () => {
    setBusy("Saving…");
    try { await api.put(`/revisions/${id}`, { final: finals }); setDirty(false); toast("ok", "Revision saved."); return true; }
    catch (e) { toast("error", (e as Error).message); return false; } finally { setBusy(""); }
  };
  const exportAs = async (fmt: string) => {
    if (dirty && !(await save())) return;
    setBusy(`Preparing ${fmt.toUpperCase()}…`);
    try { await download(`/revisions/${id}/export?format=${fmt}`, `revised.${fmt}`); } catch (e) { toast("error", (e as Error).message); } finally { setBusy(""); }
  };
  const analyze = async () => {
    if (dirty && !(await save())) return;
    const a = await api.post<AnalysisSummary>(`/documents/${rev!.document_id}/analyses`, { revision_id: id });
    nav(`/analysis/${a.id}`);
  };
  const rewriteSelected = async () => {
    if (dirty && !(await save())) return;
    try {
      const r = await api.post<Revision>(`/documents/${rev!.document_id}/revisions`, {
        engine: rev!.provider === "groq" ? "cloud" : "local", style, intensity, base_revision_id: id, block_ids: [...pick].map((i) => rev!.paragraphs![i].id),
      });
      nav(`/revision/${r.id}`); setPick(new Set());
    } catch (e) { toast("error", (e as Error).message); }
  };

  if (err) return <Alert kind="error">{err}</Alert>;
  if (!rev) return <Spinner label="Loading…" />;
  if (rev.status === "queued" || rev.status === "running")
    return <div className="card flex flex-col items-center gap-3 p-12"><Spinner label="Rewriting… each section is checked for preserved numbers, names and citations." /><p className="text-xs text-slate-500">Local models on CPU can take a while for long documents.</p></div>;
  if (rev.status === "failed") return <Alert kind="error">{rev.error} <Link className="underline" to="/humanizer">Back to the Humanizer</Link></Alert>;
  const paras = rev.paragraphs ?? [];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-xs text-slate-500"><Link to="/history" className="hover:underline">History</Link> / Humanizer</p>
          <h1 className="text-2xl font-semibold">{rev.name}</h1>
          <p className="text-sm text-slate-500">{STYLES.find((s) => s[0] === rev.style)?.[1]} · {INTENSITIES.find((s) => s[0] === rev.intensity)?.[1]} · {rev.model} ({rev.provider}) · {changedCount} of {paras.length} paragraphs changed{rev.stats ? ` · word similarity ${(rev.stats.similarity * 100).toFixed(0)}%` : ""}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn-primary" onClick={save} disabled={!dirty || !!busy}><Save className="h-4 w-4" />{dirty ? "Save changes" : "Saved"}</button>
          <button className="btn-outline" onClick={() => exportAs("docx")} disabled={!!busy}><Download className="h-4 w-4" />Word</button>
          <button className="btn-outline" onClick={() => exportAs("pdf")} disabled={!!busy}><Download className="h-4 w-4" />PDF</button>
          <button className="btn-outline" onClick={() => exportAs("txt")} disabled={!!busy}><Download className="h-4 w-4" />TXT</button>
          <button className="btn-ghost" onClick={analyze}><FileSearch className="h-4 w-4" />Analyze revised text</button>
        </div>
      </div>
      {rev.error && <Alert kind="warn">Some sections were not rewritten: {rev.error}</Alert>}
      {busy && <Spinner label={busy} />}
      <div className="card flex flex-wrap items-center gap-2 p-3 text-sm">
        <button className="btn-outline py-1" onClick={() => setAll(true)}><Check className="h-4 w-4" />Accept all</button>
        <button className="btn-outline py-1" onClick={() => setAll(false)}><RotateCcw className="h-4 w-4" />Restore original</button>
        <div className="mx-2 h-5 w-px bg-slate-200 dark:bg-slate-700" />
        <span className="text-slate-500">Rewrite {pick.size} selected paragraph(s) again:</span>
        <select aria-label="Style" className="input w-auto py-1" value={style} onChange={(e) => setStyle(e.target.value)}>{STYLES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
        <select aria-label="Intensity" className="input w-auto py-1" value={intensity} onChange={(e) => setIntensity(e.target.value)}>{INTENSITIES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
        <button className="btn-outline py-1" disabled={!pick.size} onClick={rewriteSelected}><Sparkles className="h-4 w-4" />Rewrite selection</button>
      </div>
      <div className="hidden grid-cols-2 gap-4 px-1 text-xs font-semibold uppercase tracking-wide text-slate-500 md:grid"><span>Original</span><span>Revised (click a change to accept / reject it)</span></div>
      <div className="space-y-3">
        {paras.map((p, i) => {
          const s = st[i];
          if (!s) return null;
          const chk = checkFor(i);
          const changedHere = finals[i] !== p.original;
          return (
            <div key={p.id} className={`card grid gap-4 p-4 md:grid-cols-2 ${p.kind === "heading" ? "opacity-80" : ""}`}>
              <div className="font-serif text-[15px] leading-relaxed">
                <label className="mb-1 flex items-center gap-2 font-sans text-xs text-slate-500">
                  {p.kind !== "heading" && <input type="checkbox" checked={pick.has(i)} onChange={() => { const n = new Set(pick); if (n.has(i)) n.delete(i); else n.add(i); setPick(n); }} aria-label={`Select paragraph ${i + 1} for rewriting`} />}
                  ¶ {i + 1}{p.kind === "heading" ? " · heading (not rewritten)" : ""}
                </label>
                <p className={p.kind === "heading" ? "font-sans font-semibold" : ""}>{p.original}</p>
              </div>
              <div className="font-serif text-[15px] leading-relaxed">
                <div className="mb-1 flex items-center gap-2 font-sans text-xs text-slate-500">
                  <span>{s.manual != null ? "Edited manually" : !p.changed ? "No changes" : changedHere ? "Revised" : "All changes rejected"}</span>
                  <span className="ml-auto flex gap-1">
                    {p.changed && s.manual == null && <>
                      <button className="btn-ghost px-2 py-0.5 text-xs" onClick={() => update(i, (x) => ({ ...x, accepted: x.accepted.map(() => true) }))}>Accept</button>
                      <button className="btn-ghost px-2 py-0.5 text-xs" onClick={() => update(i, (x) => ({ ...x, accepted: x.accepted.map(() => false) }))}>Reject</button>
                    </>}
                    {editing === i ? <button className="btn-ghost px-2 py-0.5 text-xs" onClick={() => setEditing(null)}><Check className="h-3 w-3" />Done</button>
                      : <button className="btn-ghost px-2 py-0.5 text-xs" onClick={() => { if (s.manual == null) update(i, (x) => ({ ...x, manual: finals[i] })); setEditing(i); }}><Pencil className="h-3 w-3" />Edit</button>}
                    {s.manual != null && <button className="btn-ghost px-2 py-0.5 text-xs" onClick={() => { update(i, (x) => ({ ...x, manual: null })); setEditing(null); }}><X className="h-3 w-3" />Discard edit</button>}
                  </span>
                </div>
                {editing === i ? (
                  <textarea className="input min-h-[140px] font-serif text-[15px]" value={s.manual ?? ""} autoFocus aria-label={`Edit paragraph ${i + 1}`}
                    onChange={(e) => update(i, (x) => ({ ...x, manual: e.target.value }))} />
                ) : s.manual != null ? <p>{s.manual}</p> : (
                  <p className={p.kind === "heading" ? "font-sans font-semibold" : ""}>
                    {p.hunks.map((h, k) => h.op === "equal" ? <span key={k}>{h.a}</span> : (
                      <button key={k} type="button" onClick={() => update(i, (x) => ({ ...x, accepted: x.accepted.map((v, j) => (j === k ? !v : v)) }))}
                        className="inline text-left" title={s.accepted[k] ? "Click to reject this change" : "Click to accept this change"}
                        aria-pressed={s.accepted[k]} aria-label={`Change: "${h.a.trim() || "(nothing)"}" to "${h.b.trim() || "(removed)"}". ${s.accepted[k] ? "Accepted" : "Rejected"}`}>
                        {h.a && <span className={`diff-del ${s.accepted[k] ? "" : "diff-off"}`}>{h.a}</span>}
                        {h.b && <span className={`diff-ins ${s.accepted[k] ? "" : "diff-off"}`}>{h.b}</span>}
                      </button>
                    ))}
                  </p>
                )}
                {chk && !chk.ok && (
                  <div className="mt-2"><Alert kind="warn">
                    Check: {chk.issues.join("; ")}.{chk.missing.length > 0 && <> Missing or altered: <b>{chk.missing.slice(0, 8).join(", ")}</b>.</>}
                    {chk.new_numbers.length > 0 && <> New numbers: {chk.new_numbers.join(", ")}.</>} Review before accepting.
                  </Alert></div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
