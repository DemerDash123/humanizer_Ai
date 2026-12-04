import { Moon, ShieldCheck, Sun } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useAuth } from "../App";
import { api, type Me } from "../lib/api";
import { Alert } from "../components/ui";

export default function AuthPage({ dark, toggleDark }: { dark: boolean; toggleDark: () => void }) {
  const { setMe } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErr(""); setBusy(true);
    try {
      const me = await api.post<Me>(`/auth/${mode}`, mode === "login" ? { email, password } : { email, password, name });
      setMe(me);
    } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };

  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      <div className="hidden flex-col justify-between bg-gradient-to-br from-brand-700 via-brand-600 to-indigo-500 p-12 text-white lg:flex">
        <div className="flex items-center gap-2"><img src="/favicon.svg" alt="" className="h-9 w-9" /><span className="text-xl font-semibold">TextLens</span></div>
        <div>
          <h1 className="text-4xl font-semibold leading-tight">Transparent AI-writing analysis<br />and careful revision.</h1>
          <p className="mt-4 max-w-md text-indigo-100">Passage-level detection with highlighted documents, honest uncertainty, and a meaning-preserving writing assistant. Your documents stay private and are never used for training.</p>
        </div>
        <p className="flex items-center gap-2 text-sm text-indigo-100"><ShieldCheck className="h-4 w-4" />Files are encrypted at rest. Delete everything at any time.</p>
      </div>
      <div className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <div className="mb-6 flex justify-end"><button className="btn-ghost" onClick={toggleDark} aria-label="Toggle theme">{dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}</button></div>
          <h2 className="text-2xl font-semibold">{mode === "login" ? "Sign in" : "Create your account"}</h2>
          <p className="mt-1 text-sm text-slate-500">{mode === "login" ? "Welcome back." : "Accounts are stored only on this server."}</p>
          <form onSubmit={submit} className="mt-6 space-y-4">
            {mode === "register" && (
              <div><label className="label" htmlFor="name">Name</label><input id="name" className="input" value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" /></div>
            )}
            <div><label className="label" htmlFor="email">Email</label><input id="email" type="email" required className="input" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" /></div>
            <div>
              <label className="label" htmlFor="password">Password</label>
              <input id="password" type="password" required minLength={mode === "register" ? 10 : 1} className="input" value={password}
                onChange={(e) => setPassword(e.target.value)} autoComplete={mode === "login" ? "current-password" : "new-password"} />
              {mode === "register" && <p className="mt-1 text-xs text-slate-500">At least 10 characters.</p>}
            </div>
            {err && <Alert kind="error">{err}</Alert>}
            <button className="btn-primary w-full" disabled={busy}>{busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}</button>
          </form>
          <p className="mt-4 text-center text-sm text-slate-500">
            {mode === "login" ? "No account yet? " : "Already registered? "}
            <button className="font-medium text-brand-600 hover:underline" onClick={() => { setMode(mode === "login" ? "register" : "login"); setErr(""); }}>
              {mode === "login" ? "Create one" : "Sign in"}
            </button>
          </p>
        </div>
      </div>
    </div>
  );
}
