"""Application configuration persistence for ViNu."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import tempfile

from vinu.models import DEFAULT_LOCAL_TIER, clamp_local_tier


def get_resource_root() -> Path:
    """Return root directory containing bundled read-only assets (works in source and PyInstaller)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_app_data_root() -> Path:
    """Return writable base directory: portable (next to exe/source) or per-user appdata when installed."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "portable.flag").is_file():
            return exe_dir
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            return Path(base) / "ProGen"
        xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        return Path(xdg) / "ProGen"
    src_root = Path(__file__).resolve().parent.parent
    if (src_root / "installed_deb.flag").is_file() or not os.access(src_root, os.W_OK):
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            return Path(base) / "ProGen"
        xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        return Path(xdg) / "ProGen"
    return src_root


RESOURCE_ROOT = get_resource_root()
PROJECT_ROOT = get_app_data_root()
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_LOCAL_DIR = PROJECT_ROOT / "local_comfy"
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_FILE = DATA_DIR / "config.json"

VALID_ACCENTS = ("emerald", "cobalt", "coral")
VALID_ASPECTS = ("3:4", "1:1", "16:9", "Исх.")
VALID_QUALITIES = ("Быстро", "Среднее", "Макс")
VALID_BACKEND_MODES = ("server", "local")


@dataclass
class AppConfig:
    """Persisted user settings for ViNu."""

    server_url: str = ""
    results_dir: str = str(DEFAULT_RESULTS_DIR)
    local_dir: str = str(DEFAULT_LOCAL_DIR)
    backend_mode: str = "server"
    autosave: bool = True
    accent: str = "emerald"
    default_aspect: str = "3:4"
    default_quality: str = "Макс"
    local_tier: int = DEFAULT_LOCAL_TIER
    smart_web_refs: bool = True


def load_config() -> AppConfig:
    """Load configuration from disk, falling back to defaults."""
    if not CONFIG_FILE.exists():
        return AppConfig()
    try:
        raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig()
        accent = raw.get("accent", "emerald")
        if accent not in VALID_ACCENTS:
            accent = "emerald"
        default_aspect = str(raw.get("default_aspect", "3:4"))
        if default_aspect not in VALID_ASPECTS:
            default_aspect = "3:4"
        default_quality = str(raw.get("default_quality", "Макс"))
        if default_quality not in VALID_QUALITIES:
            default_quality = "Макс"
        backend_mode = str(raw.get("backend_mode", "server"))
        if backend_mode not in VALID_BACKEND_MODES:
            backend_mode = "server"
        local_tier = clamp_local_tier(raw.get("local_tier", DEFAULT_LOCAL_TIER))
        return AppConfig(
            server_url=str(raw.get("server_url", "")),
            results_dir=str(raw.get("results_dir") or DEFAULT_RESULTS_DIR),
            local_dir=str(raw.get("local_dir") or DEFAULT_LOCAL_DIR),
            backend_mode=backend_mode,
            autosave=bool(raw.get("autosave", True)),
            accent=accent,
            default_aspect=default_aspect,
            default_quality=default_quality,
            local_tier=local_tier,
            smart_web_refs=bool(raw.get("smart_web_refs", True)),
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return AppConfig()


def save_config(cfg: AppConfig) -> None:
    """Persist configuration to disk atomically."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(cfg), ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=DATA_DIR, prefix="config_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, CONFIG_FILE)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
