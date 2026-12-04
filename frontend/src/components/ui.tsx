import { AlertTriangle, CheckCircle2, Info, Loader2, X } from "lucide-react";
import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { VERDICTS } from "../lib/format";

export function Spinner({ label, className = "" }: { label?: string; className?: string }) {
  return (
    <span role="status" className={`inline-flex items-center gap-2 text-sm text-slate-500 ${className}`}>
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
      {label ?? <span className="sr-only">Loading</span>}
    </span>
  );
}

export function VerdictBadge({ verdict, large = false }: { verdict?: string | null; large?: boolean }) {
  if (!verdict) return <span className="chip bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300">Pending</span>;
  const v = VERDICTS[verdict];
  return <span className={`chip ${v?.tone ?? ""} ${large ? "px-3 py-1 text-sm" : ""}`}>{v?.label ?? verdict}</span>;
}

export function Alert({ kind = "info", children }: { kind?: "info" | "warn" | "error" | "ok"; children: ReactNode }) {
  const styles = {
    info: "border-sky-200 bg-sky-50 text-sky-900 dark:border-sky-900 dark:bg-sky-950/50 dark:text-sky-100",
    warn: "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-100",
    error: "border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-100",
    ok: "border-emerald-200 bg-emerald-50 text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-100",
  }[kind];
  const Icon = kind === "ok" ? CheckCircle2 : kind === "info" ? Info : AlertTriangle;
  return (
    <div role={kind === "error" ? "alert" : "note"} className={`flex gap-2 rounded-xl border px-3 py-2 text-sm ${styles}`}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

/** Semi-circular gauge for the AI-indicator score (0-100). */
export function Gauge({ value, label }: { value: number; label: string }) {
  const v = Math.max(0, Math.min(100, value));
  const angle = Math.PI * (1 - v / 100);
  const x = 60 + 48 * Math.cos(angle), y = 60 - 48 * Math.sin(angle);
  const color = v >= 70 ? "#eab308" : v >= 40 ? "#f97316" : "#10b981";
  return (
    <figure className="flex flex-col items-center" aria-label={`${label}: ${v.toFixed(0)} out of 100`}>
      <svg viewBox="0 0 120 70" className="w-40" role="img" aria-hidden>
        <path d="M12 60 A48 48 0 0 1 108 60" fill="none" stroke="currentColor" strokeWidth="10" className="text-slate-200 dark:text-slate-800" strokeLinecap="round" />
        <path d={`M12 60 A48 48 0 0 1 ${x.toFixed(2)} ${y.toFixed(2)}`} fill="none" stroke={color} strokeWidth="10" strokeLinecap="round" />
        <text x="60" y="56" textAnchor="middle" className="fill-current text-[20px] font-bold">{v.toFixed(0)}</text>
      </svg>
      <figcaption className="-mt-1 text-xs text-slate-500">{label}</figcaption>
    </figure>
  );
}

export function ShareBar({ ai, unc, human }: { ai: number; unc: number; human: number }) {
  const rest = Math.max(0, 100 - ai - unc - human);
  return (
    <div>
      <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800" role="img"
        aria-label={`AI-indicated ${ai}%, uncertain ${unc}%, human-indicated ${human}%`}>
        <div style={{ width: `${ai}%` }} className="bg-yellow-400" />
        <div style={{ width: `${unc}%` }} className="bg-orange-400" />
        <div style={{ width: `${human}%` }} className="bg-emerald-500" />
        <div style={{ width: `${rest}%` }} />
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
        <span className="inline-flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm bg-yellow-400" />AI indicators {ai.toFixed(0)}%</span>
        <span className="inline-flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm bg-orange-400" />Uncertain {unc.toFixed(0)}%</span>
        <span className="inline-flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm bg-emerald-500" />Human indicators {human.toFixed(0)}%</span>
      </div>
    </div>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="card p-4">
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

// ---------- toasts ----------
type Toast = { id: number; kind: "ok" | "error" | "info"; text: string };
const ToastCtx = createContext<(kind: Toast["kind"], text: string) => void>(() => {});
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const push = useCallback((kind: Toast["kind"], text: string) => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t, { id, kind, text }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 6000);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`pointer-events-auto flex items-start gap-2 rounded-xl border px-3 py-2 text-sm shadow-lg ${
            t.kind === "error" ? "border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-900 dark:bg-rose-950 dark:text-rose-100"
              : t.kind === "ok" ? "border-emerald-200 bg-emerald-50 text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-100"
                : "border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900"}`}>
            <span className="flex-1">{t.text}</span>
            <button aria-label="Dismiss" onClick={() => setToasts((x) => x.filter((y) => y.id !== t.id))}><X className="h-4 w-4" /></button>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}

export function Modal({ open, title, children, onClose }: { open: boolean; title: string; children: ReactNode; onClose: () => void }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-slate-950/50 p-4" role="dialog" aria-modal="true" aria-label={title}
      onKeyDown={(e) => e.key === "Escape" && onClose()}>
      <div className="card w-full max-w-md p-5">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-lg font-semibold">{title}</h2>
          <button className="btn-ghost p-1" aria-label="Close" onClick={onClose}><X className="h-4 w-4" /></button>
        </div>
        {children}
      </div>
    </div>
  );
}
