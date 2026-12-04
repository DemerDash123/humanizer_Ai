import { BarChart3, FileSearch, History as HistoryIcon, LogOut, Menu, Moon, Settings as Cog, Sparkles, Sun, X } from "lucide-react";
import { createContext, useContext, useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api, setCsrf, type Me } from "./lib/api";
import { Spinner } from "./components/ui";
import AuthPage from "./pages/Auth";
import Dashboard from "./pages/Dashboard";
import Detector from "./pages/Detector";
import AnalysisPage from "./pages/Analysis";
import Humanizer from "./pages/Humanizer";
import RevisionPage from "./pages/Revision";
import HistoryPage from "./pages/History";
import SettingsPage from "./pages/Settings";

const AuthCtx = createContext<{ me: Me | null; setMe: (m: Me | null) => void }>({ me: null, setMe: () => {} });
export const useAuth = () => useContext(AuthCtx);

function useTheme() {
  const [dark, setDark] = useState(() => {
    const s = localStorage.getItem("tl-theme");
    return s ? s === "dark" : window.matchMedia?.("(prefers-color-scheme: dark)").matches;
  });
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("tl-theme", dark ? "dark" : "light");
  }, [dark]);
  return [dark, setDark] as const;
}

const NAV = [
  { to: "/", label: "Dashboard", icon: BarChart3 },
  { to: "/detector", label: "AI Detector", icon: FileSearch },
  { to: "/humanizer", label: "Humanizer", icon: Sparkles },
  { to: "/history", label: "History", icon: HistoryIcon },
  { to: "/settings", label: "Settings", icon: Cog },
];

export default function App() {
  const [me, setMeState] = useState<Me | null>(null);
  const [loading, setLoading] = useState(true);
  const [dark, setDark] = useTheme();
  const [menu, setMenu] = useState(false);
  const loc = useLocation();
  const setMe = (m: Me | null) => { setMeState(m); setCsrf(m?.csrf ?? ""); };

  useEffect(() => { api.get<Me>("/auth/me").then(setMe).catch(() => setMe(null)).finally(() => setLoading(false)); }, []);
  useEffect(() => setMenu(false), [loc.pathname]);

  if (loading) return <div className="flex h-screen items-center justify-center"><Spinner label="Loading…" /></div>;
  if (!me) return <AuthCtx.Provider value={{ me, setMe }}><AuthPage dark={dark} toggleDark={() => setDark(!dark)} /></AuthCtx.Provider>;

  const logout = async () => { try { await api.post("/auth/logout"); } finally { setMe(null); } };

  const nav = (
    <nav aria-label="Main" className="flex flex-col gap-1">
      {NAV.map(({ to, label, icon: Icon }) => (
        <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) =>
          `flex items-center gap-3 rounded-xl px-3 py-2 text-sm font-medium transition ${isActive
            ? "bg-brand-600 text-white shadow-sm" : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"}`}>
          <Icon className="h-4 w-4" aria-hidden />{label}
        </NavLink>
      ))}
    </nav>
  );

  return (
    <AuthCtx.Provider value={{ me, setMe }}>
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2">Skip to content</a>
      <div className="flex min-h-screen">
        <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-slate-200 bg-white px-4 py-5 dark:border-slate-800 dark:bg-slate-900 lg:flex">
          <Logo />
          <div className="mt-6 flex-1">{nav}</div>
          <UserBox me={me} dark={dark} setDark={setDark} logout={logout} />
        </aside>
        {menu && (
          <div className="fixed inset-0 z-30 bg-slate-950/40 lg:hidden" onClick={() => setMenu(false)}>
            <aside className="h-full w-64 bg-white p-4 dark:bg-slate-900" onClick={(e) => e.stopPropagation()}>
              <div className="flex items-center justify-between"><Logo /><button className="btn-ghost p-1" aria-label="Close menu" onClick={() => setMenu(false)}><X className="h-5 w-5" /></button></div>
              <div className="mt-6">{nav}</div>
              <div className="mt-6"><UserBox me={me} dark={dark} setDark={setDark} logout={logout} /></div>
            </aside>
          </div>
        )}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-slate-200 bg-white/80 px-4 py-3 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80 lg:hidden">
            <button className="btn-ghost p-1" aria-label="Open menu" onClick={() => setMenu(true)}><Menu className="h-5 w-5" /></button>
            <Logo />
          </header>
          <main id="main" className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/detector" element={<Detector />} />
              <Route path="/analysis/:id" element={<AnalysisPage />} />
              <Route path="/humanizer" element={<Humanizer />} />
              <Route path="/revision/:id" element={<RevisionPage />} />
              <Route path="/history" element={<HistoryPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
          <footer className="border-t border-slate-200 px-6 py-3 text-center text-xs text-slate-500 dark:border-slate-800">
            AI-writing scores are statistical indicators, not proof of authorship.
          </footer>
        </div>
      </div>
    </AuthCtx.Provider>
  );
}

function Logo() {
  return (
    <div className="flex items-center gap-2">
      <img src="/favicon.svg" alt="" className="h-8 w-8" />
      <div className="leading-tight"><div className="font-semibold">TextLens</div><div className="text-[11px] text-slate-500">Detect · Review · Revise</div></div>
    </div>
  );
}

function UserBox({ me, dark, setDark, logout }: { me: Me; dark: boolean; setDark: (b: boolean) => void; logout: () => void }) {
  return (
    <div className="space-y-2 border-t border-slate-200 pt-4 dark:border-slate-800">
      {!me.local && <div className="truncate text-sm font-medium" title={me.email}>{me.name || me.email}</div>}
      <div className="flex gap-2">
        <button className="btn-outline flex-1 px-2" onClick={() => setDark(!dark)} aria-label={`Switch to ${dark ? "light" : "dark"} theme`}>
          {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}{dark ? "Light" : "Dark"}
        </button>
        {!me.local && <button className="btn-outline px-2" onClick={logout} aria-label="Sign out"><LogOut className="h-4 w-4" /></button>}
      </div>
    </div>
  );
}
