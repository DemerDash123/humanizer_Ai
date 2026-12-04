import { ArrowRight, FileSearch, Sparkles } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../App";
import { api, type AnalysisSummary } from "../lib/api";
import { fmtDate, VERDICTS } from "../lib/format";
import { Alert, Spinner, Stat, VerdictBadge } from "../components/ui";

type Stats = { documents: number; analyses: number; revisions: number; words: number; verdicts: Record<string, number>; recent: AnalysisSummary[] };

export default function Dashboard() {
  const { me } = useAuth();
  const [s, setS] = useState<Stats | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { api.get<Stats>("/stats").then(setS).catch((e) => setErr(e.message)); }, []);
  const total = s ? Object.values(s.verdicts).reduce((a, b) => a + b, 0) : 0;
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Welcome{me?.name ? `, ${me.name}` : ""}</h1>
        <p className="text-sm text-slate-500">Analyse documents for AI-writing indicators, review highlighted passages, and revise with care.</p>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <Link to="/detector" className="card group flex items-start gap-4 p-5 transition hover:border-brand-500">
          <div className="rounded-xl bg-brand-50 p-3 text-brand-600 dark:bg-brand-500/15"><FileSearch className="h-6 w-6" /></div>
          <div className="flex-1"><h2 className="font-semibold">AI Detector</h2><p className="text-sm text-slate-500">Upload PDFs, Word files or paste text. Get passage-level highlights and an annotated copy.</p></div>
          <ArrowRight className="h-5 w-5 text-slate-400 transition group-hover:translate-x-1" />
        </Link>
        <Link to="/humanizer" className="card group flex items-start gap-4 p-5 transition hover:border-brand-500">
          <div className="rounded-xl bg-violet-50 p-3 text-violet-600 dark:bg-violet-500/15"><Sparkles className="h-6 w-6" /></div>
          <div className="flex-1"><h2 className="font-semibold">Humanizer</h2><p className="text-sm text-slate-500">Improve clarity and flow while keeping your meaning, facts and voice. Review every change.</p></div>
          <ArrowRight className="h-5 w-5 text-slate-400 transition group-hover:translate-x-1" />
        </Link>
      </div>
      {err && <Alert kind="error">{err}</Alert>}
      {!s && !err && <Spinner label="Loading statistics…" />}
      {s && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat label="Documents" value={s.documents} />
            <Stat label="Analyses" value={s.analyses} />
            <Stat label="Revisions" value={s.revisions} />
            <Stat label="Words processed" value={s.words.toLocaleString()} />
          </div>
          <div className="grid gap-4 lg:grid-cols-3">
            <section className="card p-5 lg:col-span-1" aria-labelledby="dist">
              <h2 id="dist" className="font-semibold">Results overview</h2>
              {total === 0 ? <p className="mt-3 text-sm text-slate-500">No finished analyses yet.</p> : (
                <ul className="mt-4 space-y-3">
                  {Object.entries(VERDICTS).filter(([k]) => s.verdicts[k]).map(([k, v]) => (
                    <li key={k}>
                      <div className="flex justify-between text-sm"><span>{v.label}</span><span className="tabular-nums text-slate-500">{s.verdicts[k]}</span></div>
                      <div className="mt-1 h-2 rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-2 rounded-full bg-brand-500" style={{ width: `${(s.verdicts[k] / total) * 100}%` }} /></div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
            <section className="card p-5 lg:col-span-2" aria-labelledby="recent">
              <div className="flex items-center justify-between"><h2 id="recent" className="font-semibold">Recent analyses</h2><Link to="/history" className="text-sm text-brand-600 hover:underline">View history</Link></div>
              {s.recent.length === 0 ? <p className="mt-3 text-sm text-slate-500">Nothing here yet — try the detector.</p> : (
                <ul className="mt-3 divide-y divide-slate-100 dark:divide-slate-800">
                  {s.recent.map((a) => (
                    <li key={a.id}>
                      <Link to={`/analysis/${a.id}`} className="flex items-center gap-3 py-2.5 hover:text-brand-600">
                        <span className="min-w-0 flex-1 truncate text-sm font-medium">{a.document_name}{a.revision_id ? " (revision)" : ""}</span>
                        <span className="hidden text-xs text-slate-500 sm:inline">{fmtDate(a.created_at)}</span>
                        {a.status === "done" ? <VerdictBadge verdict={a.verdict} /> : <span className="chip bg-slate-100 dark:bg-slate-800">{a.status}</span>}
                        {a.ai_score != null && <span className="w-10 text-right text-sm tabular-nums">{a.ai_score.toFixed(0)}</span>}
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}
