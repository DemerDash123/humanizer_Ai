"""TextLens desktop app: runs the local server in the background and shows TextLens in its own window.

Start it with pythonw.exe (no console window):  .venv\\Scripts\\pythonw.exe desktop\\textlens_app.py
Everything stays on this computer. Closing the window stops TextLens.
"""
import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"
LOG_DIR = BACKEND / "var"

# Installed app (setup.exe): keep data and settings in %LOCALAPPDATA%\TextLens so updates never touch them.
INSTALLED = (ROOT / ".installed-app").exists()
if INSTALLED:
    USER_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "TextLens"
    USER_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TEXTLENS_DATA_DIR", str(USER_DIR / "data"))
    env_file = USER_DIR / "settings.env"
    if not env_file.exists():
        env_file.write_text("# TextLens settings (same names as .env.example). Restart TextLens after editing.\n"
                            "# Local rewriting model (Ollama), e.g.: TEXTLENS_HUMANIZER_MODEL=qwen3.5:4b\n"
                            "# The Groq cloud engine can be set up from the Settings page.\n", encoding="utf-8")
    os.environ.setdefault("TEXTLENS_SETTINGS_FILE", str(env_file))
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    LOG_DIR = USER_DIR

# Desktop app: one local profile, no sign-in (the server only listens on 127.0.0.1).
os.environ.setdefault("TEXTLENS_SINGLE_USER", "true")

# pythonw has no console: send output to a log file (it records request paths and status codes only, never document text).
LOG_DIR.mkdir(parents=True, exist_ok=True)
if sys.stdout is None or sys.stderr is None or "pythonw" in Path(sys.executable).name.lower():
    _log = open(LOG_DIR / "desktop.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log

os.chdir(BACKEND)
sys.path.insert(0, str(BACKEND))

import webview  # noqa: E402

LOADING = """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;height:100vh;display:flex;align-items:center;justify-content:center;font-family:Segoe UI,system-ui,sans-serif;background:#0f172a;color:#e2e8f0}
.c{text-align:center}.s{width:42px;height:42px;border:4px solid #334155;border-top-color:#818cf8;border-radius:50%;margin:0 auto 18px;animation:r 1s linear infinite}
@keyframes r{to{transform:rotate(360deg)}}h1{font-size:22px;margin:0 0 6px}p{margin:0;color:#94a3b8;font-size:14px}</style></head>
<body><div class="c"><div class="s"></div><h1>TextLens</h1><p id="m">Starting, please wait...</p></div></body></html>"""


def healthy() -> bool:
    try:
        with urllib.request.urlopen(URL + "/api/health", timeout=2) as r:
            return r.status == 200 and b"ok" in r.read()
    except Exception:
        return False


def port_busy() -> bool:
    with socket.socket() as s:
        return s.connect_ex((HOST, PORT)) == 0


def show_error(window, msg: str) -> None:
    safe = msg.replace("\\", "\\\\").replace("'", "\\'")
    window.evaluate_js(f"document.getElementById('m').textContent='{safe}';document.querySelector('.s').style.display='none'")


def pick_ollama_model() -> None:
    """If the humanizer uses Ollama and the configured model is not installed, use one that is."""
    try:
        from app.config import settings
        if settings.humanizer_provider != "ollama":
            return
        import json
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
        names = [n for n in names if "embed" not in n.lower()]
        want = settings.humanizer_model
        if not names or want in names or f"{want}:latest" in names:
            return
        ranked = ("qwen3.5:4b", "qwen3.5:2b", "phi4-mini", "qwen2.5:3b")   # best first for 6-8 GB PCs
        pref = [n for r in ranked for n in names if n.startswith(r)] or \
               [n for n in names if "instruct" in n.lower()] or names
        settings.humanizer_model = pref[0]
        print(f"humanizer: model {want!r} not installed in Ollama, using {pref[0]!r}")
    except Exception as e:  # Ollama not running: the app shows the status on its Settings page
        print(f"humanizer: could not query Ollama ({e.__class__.__name__})")


def main() -> None:
    server = None
    if not healthy():
        if port_busy():
            server = "busy"
        else:
            import uvicorn
            pick_ollama_model()
            from app.main import app
            server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=PORT, log_config=None, access_log=False))
            threading.Thread(target=server.run, daemon=True).start()

    window = webview.create_window("TextLens", html=LOADING, width=1320, height=880, min_size=(900, 620),
                                   background_color="#0f172a", text_select=True, zoomable=True)

    def wait_then_load():
        if server == "busy":
            show_error(window, "Port 8000 is used by another program. Close it (or an open TextLens server window) and start TextLens again.")
            return
        for _ in range(240):  # up to 2 minutes for the first start
            if healthy():
                window.load_url(URL)
                return
            time.sleep(0.5)
        show_error(window, "TextLens did not start. See backend\\var\\desktop.log for details.")

    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    icon = ROOT / "scripts" / "windows" / "textlens.ico"
    webview.start(wait_then_load, icon=str(icon), private_mode=False,
                  storage_path=str(LOG_DIR / "webview"))
    if server not in (None, "busy"):
        server.should_exit = True
        time.sleep(1)


if __name__ == "__main__":
    main()
