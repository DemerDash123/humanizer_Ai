"""Application settings, loaded from environment variables / .env (never hard-coded secrets)."""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(BASE_DIR.parent / ".env", BASE_DIR / ".env"), env_prefix="TEXTLENS_", extra="ignore")

    env: str = "development"                 # development | production | test
    data_dir: Path = BASE_DIR / "var"
    database_url: str | None = None          # default: sqlite in data_dir
    secret_key: str | None = None            # signs session cookies; generated & stored if unset
    storage_encryption_key: str | None = None  # Fernet key; generated & stored if unset
    cookie_secure: bool = False              # set true behind HTTPS
    session_hours: int = 24 * 7
    allow_registration: bool = True
    # Single-user desktop mode: no sign-in; one local profile is created automatically.
    # Only for a server bound to 127.0.0.1 (requests with any other Host header are refused).
    single_user: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])

    # limits
    max_upload_bytes: int = 25 * 1024 * 1024
    max_uncompressed_bytes: int = 250 * 1024 * 1024
    max_pages: int = 400
    max_words: int = 120_000
    max_paste_chars: int = 600_000
    max_files_per_upload: int = 10
    convert_timeout_s: int = 120
    ocr_enabled: bool = True
    tesseract_cmd: str | None = None         # full path to tesseract(.exe) if it is not on PATH
    soffice_path: str | None = None          # full path to LibreOffice soffice(.exe) if it is not on PATH
    ocr_dpi: int = 300
    analysis_workers: int = 2
    # neural (transformer) detector, run with ONNX Runtime on the CPU; false = classic ensemble only
    neural_detector: bool = True
    neural_threads: int = 0                  # 0 = automatic (up to 4 CPU threads)
    detector_cautious: bool = False          # stricter 'likely AI' bar: no kind of human writing in validation (e.g. essays)
                                             # above 3% false alarms; catches clearly less AI (docs/EVALUATION.md section 8)

    # rate limits (requests per minute per user / ip)
    rate_auth_per_min: int = 10
    rate_analyze_per_min: int = 20
    rate_humanize_per_min: int = 30

    # humanizer provider
    humanizer_provider: str = "ollama"       # ollama | openai | openai_compatible | anthropic | disabled
    humanizer_model: str = "qwen3.5:4b"
    humanizer_base_url: str | None = None    # e.g. http://localhost:11434/v1 for Ollama
    humanizer_api_key: str | None = None     # read from env only, never returned by the API
    humanizer_timeout_s: int = 300
    humanizer_max_chunk_words: int = 350
    humanizer_temperature: float = 0.4
    humanizer_num_ctx: int = 4096            # Ollama context window: small enough for 6-8 GB PCs

    # optional second ("cloud") engine the user can pick per rewrite, e.g. Groq's free tier
    humanizer_cloud_provider: str = "groq"   # groq | openai_compatible | openai | anthropic | disabled
    humanizer_cloud_model: str = "openai/gpt-oss-120b"
    humanizer_cloud_base_url: str | None = None   # default for groq: https://api.groq.com/openai/v1
    humanizer_cloud_api_key: str | None = None    # read from env/settings file only, never returned by the API

    # desktop app: the settings file the Settings page may update (set by the desktop launcher)
    settings_file: Path | None = None

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'textlens.db'}"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)


def _persisted_secret(name: str, factory) -> str:
    p = settings.data_dir / f".{name}"
    if p.exists():
        return p.read_text().strip()
    val = factory()
    p.write_text(val)
    try:
        p.chmod(0o600)
    except OSError:
        pass
    return val


def secret_key() -> str:
    if settings.secret_key:
        return settings.secret_key
    import secrets
    return _persisted_secret("secret_key", lambda: secrets.token_urlsafe(48))


def storage_key() -> str:
    if settings.storage_encryption_key:
        return settings.storage_encryption_key
    from cryptography.fernet import Fernet
    return _persisted_secret("storage_key", lambda: Fernet.generate_key().decode())
