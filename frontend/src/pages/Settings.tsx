import { useEffect, useState } from "react";
import { useAuth } from "../App";
import { api, type Provider } from "../lib/api";
import { Alert, Modal, Spinner, useToast } from "../components/ui";

export default function SettingsPage() {
  const { me, setMe } = useAuth();
  const toast = useToast();
  const [p, setP] = useState<Provider | null>(null);
  const [confirm, setConfirm] = useState<"data" | "account" | null>(null);
  const [typed, setTyped] = useState("");
  useEffect(() => { api.get<Provider>("/settings/provider").then(setP).catch(() => {}); }, []);
  const [mode, setMode] = useState<"offline" | "claude">("offline");
  const [cmodel, setCmodel] = useState("claude-opus-5-5");
  const [key, setKey] = useState("");
  const [saving, setSaving] = useState(false);
  useEffect(() => { if (p) { setMode(p.mode ?? "offline"); setCmodel(p.claude_model ?? "claude-opus-5-5"); } }, [p]);
  const saveChoice = async () => {
    setSaving(true);
    try {
      const r = await api.put<Provider>("/settings/provider", { mode, claude_model: cmodel, api_key: key || null });
      setP(r); setKey("");
      toast(r.reachable ? "ok" : "error", r.reachable ? "Saved. The humanizer is ready." : `Saved, but the model is not reachable: ${r.status}`);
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
        <h2 className="font-semibold">Humanizer language model</h2>
        {!p ? <Spinner /> : (
          <dl className="grid grid-cols-[160px_1fr] gap-y-1 text-sm">
            <dt className="text-slate-500">Provider</dt><dd>{p.provider}</dd>
            <dt className="text-slate-500">Model</dt><dd>{p.model || "—"}</dd>
            <dt className="text-slate-500">Endpoint</dt><dd className="break-all">{p.base_url ?? (p.provider === "anthropic" ? "Anthropic API" : "—")}</dd>
            <dt className="text-slate-500">Data location</dt><dd>{p.local ? "Local — text does not leave this machine" : "Cloud API — text is sent to the provider"}</dd>
            <dt className="text-slate-500">Status</dt><dd className={p.reachable ? "text-emerald-600" : "text-amber-600"}>{p.configured ? (p.reachable ? "Reachable" : `Not reachable (${p.status})`) : "Not configured"}</dd>
          </dl>
        )}
        <p className="text-xs text-slate-500">The provider is configured by the server administrator in the <code>.env</code> file (<code>TEXTLENS_HUMANIZER_PROVIDER</code>, <code>TEXTLENS_HUMANIZER_MODEL</code>, and an API key for cloud providers). API keys are never shown or sent to the browser. See README → “Humanizer providers”.{me?.local && <> In the installed desktop app, put these settings in <code>%LOCALAPPDATA%\TextLens\settings.env</code> and restart TextLens.</>}</p>
      </section>
      {p?.can_choose && (
        <section className="card space-y-3 p-5">
          <h2 className="font-semibold">Choose the humanizer model</h2>
          <label className="flex items-start gap-2 text-sm">
            <input type="radio" name="mode" className="mt-1" checked={mode === "offline"} onChange={() => setMode("offline")} />
            <span><b>Offline (free, private)</b>: uses the Ollama model on this computer. Text never leaves your PC. Quality is limited by your hardware.</span>
          </label>
          <label className="flex items-start gap-2 text-sm">
            <input type="radio" name="mode" className="mt-1" checked={mode === "claude"} onChange={() => setMode("claude")} />
            <span><b>Claude (best quality, paid, needs internet)</b>: the passages you rewrite are sent to Anthropic. You pay Anthropic per use; a page usually costs a few cents with Opus and much less with Haiku.</span>
          </label>
          {mode === "claude" && (
            <div className="space-y-2 pl-6">
              <select className="input" value={cmodel} onChange={(e) => setCmodel(e.target.value)} aria-label="Claude model">
                {Object.entries(p.claude_models ?? {}).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
              <input className="input" type="password" autoComplete="off" placeholder={p.has_key ? "API key saved (paste a new one to replace it)" : "Paste your Anthropic API key (sk-ant-...)"}
                     value={key} onChange={(e) => setKey(e.target.value)} aria-label="Anthropic API key" />
              <p className="text-xs text-slate-500">Get a key at <a className="underline" href="https://platform.claude.com/settings/keys" target="_blank" rel="noreferrer">platform.claude.com/settings/keys</a> (needs a payment method). The key is stored encrypted on this computer and is never shown again.</p>
            </div>
          )}
          <button className="btn-primary" disabled={saving} onClick={saveChoice}>{saving ? "Checking..." : "Save"}</button>
        </section>
      )}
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
        <p>The detector is an ensemble of a character/word n-gram classifier, a stylometric model (sentence-length variation, vocabulary, function words, punctuation), and human-vs-AI n-gram language-model likelihood ratios, calibrated on held-out data. It reports an uncertain band instead of forcing a decision.</p>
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
