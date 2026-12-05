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
                            "# Local rewriting model (Ollama). Leave unset to let TextLens pick the best installed one\n"
                            "# for this PC's memory, or fix it, e.g.: TEXTLENS_HUMANIZER_MODEL=qwen3.5:4b\n"
                            "# The Groq cloud engine can be set up from the Settings page.\n"
                            "# Fewer false alarms on essays (catches less AI): TEXTLENS_DETECTOR_CAUTIOUS=true\n", encoding="utf-8")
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


def healthy(url: str | None = None) -> bool:
    """True if a TextLens server answers at url (not just any program on that port)."""
    try:
        with urllib.request.urlopen((url or URL) + "/api/health", timeout=2) as r:
            body = r.read()
            return r.status == 200 and b'"detector"' in body and b'"status"' in body
    except Exception:
        return False


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex((HOST, port)) == 0


def free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def show_error(window, msg: str) -> None:
    safe = msg.replace("\\", "\\\\").replace("'", "\\'")
    window.evaluate_js(f"document.getElementById('m').textContent='{safe}';document.querySelector('.s').style.display='none'")


def pick_ollama_model() -> None:
    """Use the best installed Ollama model for this computer's memory (a model set in settings.env is kept)."""
    try:
        from app.config import settings
        if settings.humanizer_provider != "ollama":
            return
        import json
        from app.humanizer.local_models import choose_model, total_ram_gb
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
        ram = total_ram_gb()
        pick = choose_model(names, settings.humanizer_model, "TEXTLENS_HUMANIZER_MODEL" in os.environ, ram)
        if pick:
            print(f"humanizer: using {pick!r} instead of {settings.humanizer_model!r} "
                  f"(installed models: {names}; RAM: {'unknown' if ram is None else f'{ram:.1f} GB'})")
            settings.humanizer_model = pick
    except Exception as e:  # Ollama not running: the app shows the status on its Settings page
        print(f"humanizer: could not query Ollama ({e.__class__.__name__})")


def main() -> None:
    global URL
    server = None
    if not healthy():                      # no TextLens running yet: start one
        port = PORT if not port_busy(PORT) else free_port()   # another program uses 8000 -> any free port
        URL = f"http://{HOST}:{port}"
        import uvicorn
        pick_ollama_model()
        from app.main import app
        server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, log_config=None, access_log=False))
        threading.Thread(target=server.run, daemon=True).start()

    window = webview.create_window("TextLens", html=LOADING, width=1320, height=880, min_size=(900, 620),
                                   background_color="#0f172a", text_select=True, zoomable=True)

    def wait_then_load():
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
    if server is not None:
        server.should_exit = True
        time.sleep(1)


if __name__ == "__main__":
    main()
