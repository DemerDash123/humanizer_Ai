import { useEffect, useState } from "react";
import { useAuth } from "../App";
import { api, CLOUD_MODELS, type Engine, type Provider } from "../lib/api";
import { Alert, Modal, Spinner, useToast } from "../components/ui";

export default function SettingsPage() {
  const { me, setMe } = useAuth();
  const toast = useToast();
  const [p, setP] = useState<Provider | null>(null);
  const [confirm, setConfirm] = useState<"data" | "account" | null>(null);
  const [typed, setTyped] = useState("");
  const [key, setKey] = useState("");
  const [cmodel, setCmodel] = useState("openai/gpt-oss-120b");
  const [saving, setSaving] = useState(false);
  const load = () => api.get<Provider>("/settings/provider").then((r) => { setP(r); if (r.engines?.cloud.model) setCmodel(r.engines.cloud.model); }).catch(() => {});
  useEffect(() => { load(); }, []);

  const saveCloud = async (remove = false) => {
    setSaving(true);
    try {
      await api.put<Engine>("/settings/cloud", { api_key: remove ? null : key || null, model: cmodel, remove_key: remove });
      setKey(""); await load();
      toast("ok", remove ? "Groq key removed." : "Cloud engine saved.");
    } catch (e) { toast("error", (e as Error).message); } finally { setSaving(false); }
  };

  const doDelete = async () => {
    try {
      if (confirm === "data") { await api.del("/me/data"); toast("ok", "All documents, results and revisions were deleted."); }
      else { await api.del("/me"); setMe(null); }
      setConfirm(null); setTyped("");
    } catch (e) { toast("error", (e as Error).message); }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <h1 className="text-2xl font-semibold">Settings</h1>
      <section className="card space-y-3 p-5">
        <h2 className="font-semibold">Humanizer: model on this computer</h2>
        {!p ? <Spinner /> : <EngineInfo e={p} />}
        <p className="text-xs text-slate-500">The provider is configured by the server administrator in the <code>.env</code> file (<code>TEXTLENS_HUMANIZER_PROVIDER</code>, <code>TEXTLENS_HUMANIZER_MODEL</code>, and an API key for cloud providers). API keys are never shown or sent to the browser. See README → “Humanizer providers”.{me?.local && <> In the installed desktop app, put these settings in <code>%LOCALAPPDATA%\TextLens\settings.env</code> and restart TextLens.</>}</p>
      </section>
      <section className="card space-y-3 p-5">
        <h2 className="font-semibold">Humanizer: cloud model (optional)</h2>
        <p className="text-sm text-slate-600 dark:text-slate-300">Groq runs much larger open models for free (with per-minute limits). Text you rewrite with the cloud engine is sent to Groq; the local engine stays the default.</p>
        {p?.engines && <EngineInfo e={p.engines.cloud} />}
        {p?.cloud_editable ? (
          <div className="grid gap-3 sm:grid-cols-[1fr_220px]">
            <div>
              <label className="label" htmlFor="gkey">Groq API key {p.engines?.cloud.configured && <span className="text-xs font-normal text-slate-500">(saved; enter a new one to replace it)</span>}</label>
              <input id="gkey" type="password" autoComplete="off" className="input" value={key} onChange={(e) => setKey(e.target.value)} placeholder="gsk_…" />
              <p className="mt-1 text-xs text-slate-500">Free key: <a className="underline" href="https://console.groq.com/keys" target="_blank" rel="noreferrer">console.groq.com/keys</a>. Stored only in your local settings file, never shown again.</p>
            </div>
            <div>
              <label className="label" htmlFor="gmodel">Model</label>
              <select id="gmodel" className="input" value={cmodel} onChange={(e) => setCmodel(e.target.value)}>
                {CLOUD_MODELS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
            </div>
            <div className="flex gap-2 sm:col-span-2">
              <button className="btn-primary" disabled={saving || (!key && !p.engines?.cloud.configured)} onClick={() => saveCloud(false)}>Save</button>
              {p.engines?.cloud.configured && <button className="btn-outline text-rose-600" disabled={saving} onClick={() => saveCloud(true)}>Remove key</button>}
            </div>
          </div>
        ) : <p className="text-xs text-slate-500">Configured by the administrator with <code>TEXTLENS_HUMANIZER_CLOUD_*</code> settings in <code>.env</code>.</p>}
      </section>
      <section className="card space-y-2 p-5">
        <h2 className="font-semibold">Privacy</h2>
        <ul className="list-disc space-y-1 pl-5 text-sm text-slate-600 dark:text-slate-300">
          <li>Uploaded files, extracted text, results and revisions are encrypted at rest on this server.</li>
          <li>Your content is never used to train models. Detection runs entirely on this server.</li>
          <li>Server logs record request paths and timings only, never document text.</li>
          <li>Deleting a document removes its stored file and every derived result.</li>
        </ul>
        <div className="flex flex-wrap gap-2 pt-2">
          <button className="btn-outline text-rose-600" onClick={() => setConfirm("data")}>Delete all my documents</button>
          {!me?.local && <button className="btn-danger" onClick={() => setConfirm("account")}>Delete my account</button>}
        </div>
      </section>
      <section className="card space-y-2 p-5 text-sm">
        <h2 className="font-semibold">About the detector</h2>
        {p?.detector && <p className={p.detector.active ? "text-emerald-700 dark:text-emerald-400" : "text-amber-700 dark:text-amber-400"}>{p.detector.active ? <>Neural model active: <b>{p.detector.name}</b> (runs on this computer, combined with the classic ensemble).</> : <>Neural model not active ({p.detector.reason}); using the classic ensemble only.</>}</p>}
        <p>The detector combines a neural text classifier (when installed) with an ensemble of a character/word n-gram classifier, a stylometric model (sentence-length variation, vocabulary, function words, punctuation), and human-vs-AI n-gram language-model likelihood ratios, calibrated on held-out data. It reports an uncertain band instead of forcing a decision.</p>
        <Alert kind="warn">Scores are statistical indicators, not proof. Measured accuracy drops for text from AI models not represented in training, for paraphrased or “humanized” AI text, and for short passages. Never use a score alone to accuse someone of misconduct.</Alert>
      </section>
      <Modal open={!!confirm} title={confirm === "data" ? "Delete all documents?" : "Delete account?"} onClose={() => setConfirm(null)}>
        <p className="text-sm">{confirm === "data" ? "All documents, analyses and revisions will be permanently deleted." : "Your account and all of its data will be permanently deleted."} Type <b>DELETE</b> to confirm.</p>
        <input className="input mt-3" value={typed} onChange={(e) => setTyped(e.target.value)} aria-label="Type DELETE to confirm" />
        <div className="mt-4 flex justify-end gap-2"><button className="btn-ghost" onClick={() => setConfirm(null)}>Cancel</button><button className="btn-danger" disabled={typed !== "DELETE"} onClick={doDelete}>Delete permanently</button></div>
      </Modal>
    </div>
  );
}

function EngineInfo({ e }: { e: Engine }) {
  return (
    <dl className="grid grid-cols-[160px_1fr] gap-y-1 text-sm">
      <dt className="text-slate-500">Provider</dt><dd>{e.provider}</dd>
      <dt className="text-slate-500">Model</dt><dd>{e.model || "—"}</dd>
      <dt className="text-slate-500">Endpoint</dt><dd className="break-all">{e.base_url ?? (e.provider === "anthropic" ? "Anthropic API" : "—")}</dd>
      <dt className="text-slate-500">Data location</dt><dd>{e.local ? "Local — text does not leave this machine" : "Cloud API — text is sent to the provider"}</dd>
      <dt className="text-slate-500">Status</dt><dd className={e.reachable ? "text-emerald-600" : "text-amber-600"}>{e.configured ? (e.reachable ? "Reachable" : `Not reachable (${e.status})`) : "Not configured"}</dd>
    </dl>
  );
}
