import { CheckSquare, FileText, Library, Square, Type } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api, type DocDetail, type DocSummary, type Provider, type Revision } from "../lib/api";
import { INTENSITIES, STYLES } from "../lib/format";
import Dropzone from "../components/Dropzone";
import { Alert, Spinner } from "../components/ui";

export default function Humanizer() {
  const nav = useNavigate();
  const [params] = useSearchParams();
  const [tab, setTab] = useState<"text" | "file" | "doc">(params.get("doc") ? "doc" : "text");
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [docs, setDocs] = useState<DocSummary[]>([]);
  const [docId, setDocId] = useState(params.get("doc") ?? "");
  const [doc, setDoc] = useState<DocDetail | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set((params.get("blocks") ?? "").split(",").filter(Boolean)));
  const [scope, setScope] = useState<"all" | "selected">(params.get("blocks") ? "selected" : "all");
  const [style, setStyle] = useState("natural");
  const [intensity, setIntensity] = useState("medium");
  const [keep, setKeep] = useState("");
  const [instr, setInstr] = useState("");
  const [prov, setProv] = useState<Provider | null>(null);
  const [engine, setEngine] = useState<"local" | "cloud">("local");
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");

  useEffect(() => { api.get<Provider>("/settings/provider").then(setProv).catch(() => {}); }, []);
  useEffect(() => { if (tab === "doc") api.get<DocSummary[]>("/documents").then(setDocs).catch((e) => setErr(e.message)); }, [tab]);
  useEffect(() => { if (docId) api.get<DocDetail>(`/documents/${docId}`).then(setDoc).catch((e) => setErr(e.message)); else setDoc(null); }, [docId]);

  const run = async () => {
    setErr("");
    try {
      let id = docId;
      if (tab === "text") {
        setBusy("Saving text…");
        id = (await api.post<DocSummary>("/documents/text", { name: "Humanizer text", text })).id;
      } else if (tab === "file") {
        setBusy("Uploading and extracting…");
        const fd = new FormData(); fd.append("files", file!);
        const r = await api.upload<{ results: { ok: boolean; error?: string; document?: DocSummary }[] }>("/documents", fd);
        if (!r.results[0].ok) throw new Error(r.results[0].error);
        id = r.results[0].document!.id;
      }
      setBusy("Starting the Humanizer…");
      const body: Record<string, unknown> = {
        engine, style, intensity, instructions: instr,
        keep_terms: keep.split(",").map((s) => s.trim()).filter(Boolean),
      };
      if (tab === "doc" && scope === "selected") body.block_ids = [...selected];
      const rev = await api.post<Revision>(`/documents/${id}/revisions`, body);
      nav(`/revision/${rev.id}`);
    } catch (e) { setErr((e as Error).message); setBusy(""); }
  };

  const cloud = prov?.engines?.cloud;
  const active = engine === "cloud" ? cloud : prov;
  const canRun = !busy && active?.configured && (tab === "text" ? text.trim().length > 0 : tab === "file" ? !!file : !!docId && (scope === "all" || selected.size > 0));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Humanizer</h1>
        <p className="text-sm text-slate-500">Improve clarity, flow and readability while preserving meaning, facts, terminology and your voice. You review and approve every change.</p>
      </div>
      {active && !active.configured && <Alert kind="warn">No language model is configured for this engine. See <Link className="underline" to="/settings">Settings</Link> for setup (local Ollama, or a free Groq key for the cloud engine).</Alert>}
      {active?.configured && !active.reachable && <Alert kind="warn">The {active.provider} model ({active.model}) is not reachable right now: {active.status}.{engine === "local" && cloud?.configured ? " You can switch to the cloud engine." : ""}</Alert>}
      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        <div className="card p-5">
          <div role="tablist" className="mb-4 inline-flex flex-wrap rounded-xl bg-slate-100 p-1 dark:bg-slate-800">
            {([["text", "Write or paste", Type], ["file", "Upload document", FileText], ["doc", "From my documents", Library]] as const).map(([k, l, Icon]) => (
              <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}
                className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium ${tab === k ? "bg-white shadow-sm dark:bg-slate-900" : "text-slate-500"}`}><Icon className="h-4 w-4" />{l}</button>
            ))}
          </div>
          {tab === "text" && (
            <div>
              <label className="label" htmlFor="htext">Your text</label>
              <textarea id="htext" className="input min-h-[340px] font-serif text-[15px] leading-relaxed" value={text} onChange={(e) => setText(e.target.value)}
                placeholder="Paste your draft. Separate paragraphs with a blank line." />
              <p className="mt-1 text-xs text-slate-500">{text.trim() ? text.trim().split(/\s+/).length : 0} words</p>
            </div>
          )}
          {tab === "file" && (
            <div className="space-y-3">
              <Dropzone multiple={false} onFiles={(f) => setFile(f[0])} disabled={!!busy} />
              {file && <p className="text-sm">Selected: <b>{file.name}</b></p>}
              <p className="text-xs text-slate-500">Word documents keep their formatting when you download the revised version as .docx. PDFs are exported as new DOCX/PDF/TXT files (PDF layout cannot be edited reliably).</p>
            </div>
          )}
          {tab === "doc" && (
            <div className="space-y-3">
              <div>
                <label className="label" htmlFor="docsel">Document</label>
                <select id="docsel" className="input" value={docId} onChange={(e) => { setDocId(e.target.value); setSelected(new Set()); }}>
                  <option value="">Choose a document…</option>
                  {docs.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  {docId && !docs.find((d) => d.id === docId) && doc && <option value={docId}>{doc.name}</option>}
                </select>
              </div>
              {doc && (
                <>
                  <fieldset className="flex gap-4 text-sm">
                    <legend className="sr-only">Scope</legend>
                    <label className="flex items-center gap-2"><input type="radio" checked={scope === "all"} onChange={() => setScope("all")} />Humanize entire document</label>
                    <label className="flex items-center gap-2"><input type="radio" checked={scope === "selected"} onChange={() => setScope("selected")} />Selected passages only ({selected.size})</label>
                  </fieldset>
                  <ul className="max-h-[380px] space-y-1 overflow-auto rounded-xl border border-slate-200 p-2 dark:border-slate-800">
                    {doc.blocks.filter((b) => b.kind !== "furniture").map((b) => {
                      const on = selected.has(b.id);
                      const disabled = b.kind === "heading";
                      return (
                        <li key={b.id}>
                          <button disabled={disabled || scope === "all"} onClick={() => { const s = new Set(selected); if (on) s.delete(b.id); else s.add(b.id); setSelected(s); }}
                            className={`flex w-full items-start gap-2 rounded-lg px-2 py-1.5 text-left text-sm ${on && scope === "selected" ? "bg-brand-50 dark:bg-brand-500/10" : "hover:bg-slate-50 dark:hover:bg-slate-800"} disabled:cursor-default`}>
                            {scope === "selected" && !disabled ? (on ? <CheckSquare className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" /> : <Square className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />) : <span className="w-4" />}
                            <span className={`line-clamp-2 ${disabled ? "font-semibold text-slate-500" : ""}`}>{b.text}</span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </>
              )}
            </div>
          )}
        </div>
        <div className="card space-y-4 p-5">
          <fieldset>
            <legend className="label">Rewriting model</legend>
            <div className="space-y-2">
              <label className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3 text-sm ${engine === "local" ? "border-brand-500 bg-brand-50/50 dark:bg-brand-500/10" : "border-slate-200 dark:border-slate-800"}`}>
                <input type="radio" name="engine" className="mt-1" checked={engine === "local"} onChange={() => setEngine("local")} />
                <span><b>On this computer</b>{prov?.model ? ` · ${prov.model}` : ""}<br /><span className="text-xs text-slate-500">Private: text never leaves your PC. Slower on computers without a graphics card.</span></span>
              </label>
              <label className={`flex items-start gap-3 rounded-xl border p-3 text-sm ${cloud?.configured ? "cursor-pointer" : "opacity-60"} ${engine === "cloud" ? "border-brand-500 bg-brand-50/50 dark:bg-brand-500/10" : "border-slate-200 dark:border-slate-800"}`}>
                <input type="radio" name="engine" className="mt-1" disabled={!cloud?.configured} checked={engine === "cloud"} onChange={() => setEngine("cloud")} />
                <span><b>Cloud (Groq)</b>{cloud?.configured ? ` · ${cloud.model}` : ""}<br /><span className="text-xs text-slate-500">{cloud?.configured ? "Much larger model, fast. Your text is sent to Groq." : <>Add a free Groq API key in <Link className="underline" to="/settings">Settings</Link> to use a much larger model.</>}</span></span>
              </label>
            </div>
          </fieldset>
          <div>
            <label className="label" htmlFor="style">Writing style</label>
            <select id="style" className="input" value={style} onChange={(e) => setStyle(e.target.value)}>{STYLES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
          </div>
          <fieldset>
            <legend className="label">Rewriting intensity</legend>
            <div className="space-y-2">
              {INTENSITIES.map(([k, l, d]) => (
                <label key={k} className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3 text-sm ${intensity === k ? "border-brand-500 bg-brand-50/50 dark:bg-brand-500/10" : "border-slate-200 dark:border-slate-800"}`}>
                  <input type="radio" name="intensity" className="mt-1" checked={intensity === k} onChange={() => setIntensity(k)} />
                  <span><b>{l}</b><br /><span className="text-xs text-slate-500">{d}</span></span>
                </label>
              ))}
            </div>
          </fieldset>
          <div>
            <label className="label" htmlFor="keep">Terms to keep exactly (comma-separated)</label>
            <input id="keep" className="input" value={keep} onChange={(e) => setKeep(e.target.value)} placeholder="e.g. transformer, BLEU score, Smith" />
            <p className="mt-1 text-xs text-slate-500">Numbers, citations, URLs, equations and acronyms are protected automatically.</p>
          </div>
          <div>
            <label className="label" htmlFor="instr">Extra preferences (optional)</label>
            <input id="instr" className="input" maxLength={500} value={instr} onChange={(e) => setInstr(e.target.value)} placeholder="e.g. British spelling" />
          </div>
          <button className="btn-primary w-full" disabled={!canRun} onClick={run}>Humanize</button>
          {busy && <Spinner label={busy} />}
          {err && <Alert kind="error">{err}</Alert>}
          {active?.configured && <p className="text-xs text-slate-500">Model: {active.model} via {active.provider} {active.local ? "(runs locally — text stays on this machine)" : "(cloud API — text is sent to the provider)"}</p>}
          <p className="text-xs text-slate-500">The Humanizer improves writing quality. It does not guarantee any particular result from AI detectors and should not be used to misrepresent authorship.</p>
        </div>
      </div>
    </div>
  );
}
