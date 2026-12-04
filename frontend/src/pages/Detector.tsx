import { FileText, Type } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type AnalysisSummary, type DocSummary } from "../lib/api";
import { fmtBytes } from "../lib/format";
import Dropzone from "../components/Dropzone";
import { Alert, Spinner } from "../components/ui";

type UploadResult = { filename: string; ok: boolean; error?: string; document?: DocSummary };

export default function Detector() {
  const nav = useNavigate();
  const [tab, setTab] = useState<"file" | "text">("file");
  const [files, setFiles] = useState<File[]>([]);
  const [text, setText] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState("");
  const [results, setResults] = useState<{ name: string; ok: boolean; error?: string; analysis?: AnalysisSummary; doc?: DocSummary }[]>([]);
  const [err, setErr] = useState("");
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;

  const analyzeDocs = async (docs: DocSummary[]) => {
    const out = [];
    for (const d of docs) out.push({ name: d.name, ok: true, doc: d, analysis: await api.post<AnalysisSummary>(`/documents/${d.id}/analyses`) });
    return out;
  };

  const runFiles = async () => {
    setErr(""); setResults([]);
    try {
      setBusy("Uploading and extracting text…");
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      const r = await api.upload<{ results: UploadResult[] }>("/documents", fd);
      setBusy("Starting analysis…");
      const good = r.results.filter((x) => x.ok).map((x) => x.document!);
      const started = await analyzeDocs(good);
      const failed = r.results.filter((x) => !x.ok).map((x) => ({ name: x.filename, ok: false, error: x.error }));
      if (started.length === 1 && failed.length === 0) return nav(`/analysis/${started[0].analysis!.id}`);
      setResults([...started, ...failed]);
      setFiles([]);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(""); }
  };

  const runText = async () => {
    setErr("");
    try {
      setBusy("Analysing…");
      const d = await api.post<DocSummary>("/documents/text", { name: name || "Pasted text", text });
      const a = await api.post<AnalysisSummary>(`/documents/${d.id}/analyses`);
      nav(`/analysis/${a.id}`);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(""); }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">AI Detector</h1>
        <p className="text-sm text-slate-500">Estimate which passages show AI-generated-text indicators. Results are probabilistic and should be reviewed by a person.</p>
      </div>
      <div className="card p-5">
        <div role="tablist" aria-label="Input method" className="mb-4 inline-flex rounded-xl bg-slate-100 p-1 dark:bg-slate-800">
          {([["file", "Upload documents", FileText], ["text", "Paste text", Type]] as const).map(([k, l, Icon]) => (
            <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}
              className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium ${tab === k ? "bg-white shadow-sm dark:bg-slate-900" : "text-slate-500"}`}>
              <Icon className="h-4 w-4" />{l}
            </button>
          ))}
        </div>
        {tab === "file" ? (
          <div className="space-y-4">
            <Dropzone onFiles={(f) => setFiles((x) => [...x, ...f].slice(0, 10))} disabled={!!busy} />
            {files.length > 0 && (
              <ul className="divide-y divide-slate-100 rounded-xl border border-slate-200 dark:divide-slate-800 dark:border-slate-800">
                {files.map((f, i) => (
                  <li key={i} className="flex items-center gap-3 px-3 py-2 text-sm">
                    <FileText className="h-4 w-4 text-slate-400" /><span className="flex-1 truncate">{f.name}</span>
                    <span className="text-xs text-slate-500">{fmtBytes(f.size)}</span>
                    <button className="text-xs text-rose-600 hover:underline" onClick={() => setFiles(files.filter((_, j) => j !== i))}>Remove</button>
                  </li>
                ))}
              </ul>
            )}
            <button className="btn-primary" disabled={!files.length || !!busy} onClick={runFiles}>Analyze {files.length > 1 ? `${files.length} documents` : "document"}</button>
          </div>
        ) : (
          <div className="space-y-3">
            <div><label className="label" htmlFor="docname">Title (optional)</label><input id="docname" className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Essay draft" /></div>
            <div>
              <label className="label" htmlFor="text">Text</label>
              <textarea id="text" className="input min-h-[300px] font-serif text-[15px] leading-relaxed" value={text} onChange={(e) => setText(e.target.value)}
                placeholder="Paste or write the text to analyse. Separate paragraphs with a blank line for paragraph-level results." />
              <div className="mt-1 flex justify-between text-xs text-slate-500"><span>{words.toLocaleString()} words</span>{words > 0 && words < 80 && <span className="text-amber-600">At least ~80 words are needed for a document-level judgement; 250+ is better.</span>}</div>
            </div>
            <button className="btn-primary" disabled={!text.trim() || !!busy} onClick={runText}>Analyze text</button>
          </div>
        )}
        {busy && <div className="mt-4"><Spinner label={busy} /></div>}
        {err && <div className="mt-4"><Alert kind="error">{err}</Alert></div>}
      </div>
      {results.length > 0 && (
        <div className="card p-5">
          <h2 className="mb-3 font-semibold">Uploads</h2>
          <ul className="space-y-2">
            {results.map((r, i) => (
              <li key={i} className="flex items-center gap-3 text-sm">
                <span className="flex-1 truncate font-medium">{r.name}</span>
                {r.ok ? <button className="btn-outline py-1" onClick={() => nav(`/analysis/${r.analysis!.id}`)}>Open results</button>
                  : <span className="text-rose-600">{r.error}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
      <Alert kind="info">
        Detection works best on English prose of 250+ words. Results for short passages, non-native writing, heavily edited text, and text produced by AI models the
        detector has not seen are less reliable. See the evaluation report for measured accuracy.
      </Alert>
    </div>
  );
}
