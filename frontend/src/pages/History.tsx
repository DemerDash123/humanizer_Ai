import { ChevronDown, ChevronRight, Download, Pencil, Search, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, download, type DocDetail, type DocSummary } from "../lib/api";
import { fmtBytes, fmtDate } from "../lib/format";
import { Alert, Modal, Spinner, VerdictBadge, useToast } from "../components/ui";

export default function HistoryPage() {
  const toast = useToast();
  const [docs, setDocs] = useState<DocSummary[] | null>(null);
  const [q, setQ] = useState("");
  const [err, setErr] = useState("");
  const [open, setOpen] = useState<Record<string, DocDetail | "loading">>({});
  const [rename, setRename] = useState<DocSummary | null>(null);
  const [newName, setNewName] = useState("");
  const [del, setDel] = useState<DocSummary | null>(null);

  const load = () => api.get<DocSummary[]>(`/documents?q=${encodeURIComponent(q)}`).then(setDocs).catch((e) => setErr(e.message));
  useEffect(() => { const t = setTimeout(load, 250); return () => clearTimeout(t); }, [q]); // eslint-disable-line

  const toggle = async (d: DocSummary) => {
    if (open[d.id]) { const n = { ...open }; delete n[d.id]; setOpen(n); return; }
    setOpen({ ...open, [d.id]: "loading" });
    try { const full = await api.get<DocDetail>(`/documents/${d.id}`); setOpen((o) => ({ ...o, [d.id]: full })); }
    catch (e) { toast("error", (e as Error).message); }
  };
  const doRename = async () => {
    try { await api.patch(`/documents/${rename!.id}`, { name: newName }); setRename(null); load(); toast("ok", "Renamed."); }
    catch (e) { toast("error", (e as Error).message); }
  };
  const doDelete = async () => {
    try { await api.del(`/documents/${del!.id}`); setDel(null); load(); toast("ok", "Document and all its results were deleted."); }
    catch (e) { toast("error", (e as Error).message); }
  };
  const delItem = async (path: string, docId: string) => {
    try { await api.del(path); const full = await api.get<DocDetail>(`/documents/${docId}`); setOpen((o) => ({ ...o, [docId]: full })); load(); }
    catch (e) { toast("error", (e as Error).message); }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div><h1 className="text-2xl font-semibold">History</h1><p className="text-sm text-slate-500">Documents, detection results and Humanizer revisions. Originals are never modified.</p></div>
        <div className="relative w-full sm:w-72"><Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" /><input className="input pl-9" placeholder="Search documents" aria-label="Search documents" value={q} onChange={(e) => setQ(e.target.value)} /></div>
      </div>
      {err && <Alert kind="error">{err}</Alert>}
      {!docs ? <Spinner label="Loading…" /> : docs.length === 0 ? <div className="card p-10 text-center text-sm text-slate-500">No documents yet. <Link to="/detector" className="text-brand-600 hover:underline">Analyse one</Link>.</div> : (
        <div className="card divide-y divide-slate-100 dark:divide-slate-800">
          {docs.map((d) => {
            const o = open[d.id];
            return (
              <div key={d.id}>
                <div className="flex flex-wrap items-center gap-3 px-4 py-3">
                  <button className="btn-ghost p-1" onClick={() => toggle(d)} aria-expanded={!!o} aria-label={`Show details for ${d.name}`}>{o ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}</button>
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium">{d.name}</div>
                    <div className="text-xs text-slate-500">{d.format.toUpperCase()} · {d.words.toLocaleString()} words · {fmtBytes(d.size)} · {fmtDate(d.created_at)}{d.revisions ? ` · ${d.revisions} revision(s)` : ""}</div>
                  </div>
                  {d.last_analysis?.status === "done" ? <Link to={`/analysis/${d.last_analysis.id}`}><VerdictBadge verdict={d.last_analysis.verdict} /></Link> : d.last_analysis ? <span className="chip bg-slate-100 dark:bg-slate-800">{d.last_analysis.status}</span> : <span className="chip bg-slate-100 text-slate-500 dark:bg-slate-800">Not analysed</span>}
                  <div className="flex gap-1">
                    <button className="btn-ghost p-1.5" title="Rename" aria-label={`Rename ${d.name}`} onClick={() => { setRename(d); setNewName(d.name); }}><Pencil className="h-4 w-4" /></button>
                    <button className="btn-ghost p-1.5" title="Download original" aria-label={`Download original of ${d.name}`} onClick={() => download(`/documents/${d.id}/original`, d.filename).catch((e) => toast("error", e.message))}><Download className="h-4 w-4" /></button>
                    <button className="btn-ghost p-1.5 text-rose-600" title="Delete" aria-label={`Delete ${d.name}`} onClick={() => setDel(d)}><Trash2 className="h-4 w-4" /></button>
                  </div>
                </div>
                {o === "loading" && <div className="px-12 pb-3"><Spinner /></div>}
                {o && o !== "loading" && (
                  <div className="grid gap-4 bg-slate-50 px-12 py-3 text-sm dark:bg-slate-950/40 md:grid-cols-2">
                    <div>
                      <h3 className="mb-1 text-xs font-semibold uppercase text-slate-500">Analyses</h3>
                      {o.analyses.length === 0 ? <p className="text-slate-500">None.</p> : o.analyses.map((a) => (
                        <div key={a.id} className="flex items-center gap-2 py-1">
                          <Link to={`/analysis/${a.id}`} className="flex-1 hover:text-brand-600">{fmtDate(a.created_at)}{a.revision_id ? " · revision" : ""}</Link>
                          {a.status === "done" ? <VerdictBadge verdict={a.verdict} /> : <span className="text-xs">{a.status}</span>}
                          <button className="text-rose-600" aria-label="Delete analysis" onClick={() => delItem(`/analyses/${a.id}`, d.id)}><Trash2 className="h-3.5 w-3.5" /></button>
                        </div>
                      ))}
                      <button className="mt-1 text-xs text-brand-600 hover:underline" onClick={async () => { const a = await api.post<{ id: string }>(`/documents/${d.id}/analyses`); window.location.href = `/analysis/${a.id}`; }}>Run a new analysis</button>
                    </div>
                    <div>
                      <h3 className="mb-1 text-xs font-semibold uppercase text-slate-500">Humanizer revisions</h3>
                      {o.revision_list.length === 0 ? <p className="text-slate-500">None.</p> : o.revision_list.map((r) => (
                        <div key={r.id} className="flex items-center gap-2 py-1">
                          <Link to={`/revision/${r.id}`} className="flex-1 hover:text-brand-600">{r.name} · {r.style}/{r.intensity}</Link>
                          <span className="text-xs text-slate-500">{r.status}</span>
                          <button className="text-rose-600" aria-label="Delete revision" onClick={() => delItem(`/revisions/${r.id}`, d.id)}><Trash2 className="h-3.5 w-3.5" /></button>
                        </div>
                      ))}
                      <Link to={`/humanizer?doc=${d.id}`} className="mt-1 inline-block text-xs text-brand-600 hover:underline">Open in Humanizer</Link>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      <Modal open={!!rename} title="Rename document" onClose={() => setRename(null)}>
        <input className="input" value={newName} onChange={(e) => setNewName(e.target.value)} aria-label="New name" autoFocus onKeyDown={(e) => e.key === "Enter" && doRename()} />
        <div className="mt-4 flex justify-end gap-2"><button className="btn-ghost" onClick={() => setRename(null)}>Cancel</button><button className="btn-primary" onClick={doRename} disabled={!newName.trim()}>Save</button></div>
      </Modal>
      <Modal open={!!del} title="Delete document?" onClose={() => setDel(null)}>
        <p className="text-sm">This permanently deletes <b>{del?.name}</b>, its stored file, all analyses and all revisions. This cannot be undone.</p>
        <div className="mt-4 flex justify-end gap-2"><button className="btn-ghost" onClick={() => setDel(null)}>Cancel</button><button className="btn-danger" onClick={doDelete}>Delete</button></div>
      </Modal>
    </div>
  );
}
