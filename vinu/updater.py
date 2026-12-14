"""Cross-platform GitHub Releases auto-updater for ProGen (Windows & Linux, Portable & Installer)."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

from vinu.client import _http_request
from vinu.config import DATA_DIR
from vinu.local_manager import _open_stream
from vinu.version import APP_VERSION, GITHUB_REPO, GITHUB_URL

UPDATES_DIR = DATA_DIR / "updates"


def parse_version(tag: str) -> tuple[int, ...]:
    """Parse a semantic version string like 'v1.2.3' into a comparable tuple (1, 2, 3)."""
    cleaned = tag.strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str = APP_VERSION) -> bool:
    """Return True if latest semantic version is strictly greater than current."""
    a = parse_version(latest)
    b = parse_version(current)
    max_len = max(len(a), len(b))
    a_pad = a + (0,) * (max_len - len(a))
    b_pad = b + (0,) * (max_len - len(b))
    return a_pad > b_pad


def detect_install_mode() -> tuple[str, str]:
    """Return (os_name, mode) where os_name is 'windows'|'linux'|'macos' and mode is 'portable'|'installed'|'source'."""
    if sys.platform == "win32":
        os_name = "windows"
    elif sys.platform == "darwin":
        os_name = "macos"
    else:
        os_name = "linux"

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        mode = "portable" if (exe_dir / "portable.flag").is_file() else "installed"
    else:
        src_root = Path(__file__).resolve().parent.parent
        mode = "installed" if (src_root / "installed_deb.flag").is_file() else "source"
    return os_name, mode


def pick_release_asset(
    assets: list[dict[str, Any]],
    os_name: str | None = None,
    mode: str | None = None,
) -> dict[str, Any] | None:
    """Select the best matching GitHub Release asset for the current OS and install mode."""
    if os_name is None or mode is None:
        os_name, mode = detect_install_mode()

    preferred: list[str] = []
    if os_name == "windows":
        if mode == "installed":
            preferred = ["setup-windows", ".exe", "portable-windows", ".zip"]
        else:
            preferred = ["portable-windows", ".zip", "setup-windows", ".exe"]
    else:
        if mode == "installed":
            preferred = ["installer-linux", ".deb", "portable-linux", ".tar.gz"]
        else:
            preferred = ["portable-linux", ".tar.gz", "installer-linux", ".deb"]

    valid = [
        a for a in assets
        if isinstance(a, dict) and a.get("name") and a.get("browser_download_url")
    ]
    for pattern in preferred:
        for asset in valid:
            if pattern in str(asset["name"]).lower():
                return asset
    return valid[0] if valid else None


class UpdateManager:
    """Checks GitHub Releases, downloads updates with progress, and applies + restarts ProGen."""

    def __init__(self, on_exit_request: Callable[[], None] | None = None) -> None:
        self._lock = threading.RLock()
        self._on_exit_request = on_exit_request
        self._state: str = "idle"  # idle | checking | up_to_date | available | downloading | ready | error
        self._error: str = ""
        self._latest_version: str = APP_VERSION
        self._release_url: str = f"{GITHUB_URL}/releases"
        self._release_notes: str = ""
        self._asset_name: str = ""
        self._asset_url: str = ""
        self._downloaded_path: Path | None = None
        self._downloaded_bytes: int = 0
        self._total_bytes: int = 0
        self._speed_bps: float = 0.0
        self._worker: threading.Thread | None = None

    def set_exit_handler(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._on_exit_request = fn

    def get_status(self) -> dict[str, Any]:
        os_name, mode = detect_install_mode()
        with self._lock:
            pct = (
                int(round((self._downloaded_bytes / self._total_bytes) * 100))
                if self._total_bytes > 0
                else (100 if self._state == "ready" else 0)
            )
            return {
                "state": self._state,
                "current_version": APP_VERSION,
                "latest_version": self._latest_version,
                "update_available": is_newer_version(self._latest_version, APP_VERSION),
                "release_url": self._release_url,
                "release_notes": self._release_notes,
                "asset_name": self._asset_name,
                "downloaded_bytes": self._downloaded_bytes,
                "total_bytes": self._total_bytes,
                "percent": min(100, max(0, pct)),
                "speed_bps": int(self._speed_bps) if self._state == "downloading" else 0,
                "error": self._error,
                "repo": GITHUB_REPO,
                "github_url": GITHUB_URL,
                "os": os_name,
                "install_mode": mode,
            }

    def check_for_updates(self, auto_download: bool = False) -> dict[str, Any]:
        """Query GitHub Releases latest endpoint; optionally start downloading automatically."""
        with self._lock:
            if self._state in ("checking", "downloading"):
                return self.get_status()
            if self._state == "ready" and self._downloaded_path and self._downloaded_path.is_file():
                return self.get_status()
            self._state = "checking"
            self._error = ""

        api_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
        try:
            status_code, raw = _http_request(
                api_url,
                method="GET",
                headers={"Accept": "application/vnd.github+json"},
                timeout=10.0,
                retries=1,
            )
            if status_code == 404:
                with self._lock:
                    self._state = "up_to_date"
                    self._latest_version = APP_VERSION
                    self._error = ""
                return self.get_status()
            if status_code >= 400 or not raw:
                raise OSError(f"GitHub API вернул HTTP {status_code}")

            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise OSError("Некорректный ответ GitHub Releases")

            tag = str(data.get("tag_name") or data.get("name") or APP_VERSION).strip()
            clean_ver = tag.lstrip("vV") or APP_VERSION
            html_url = str(data.get("html_url") or f"{GITHUB_URL}/releases")
            notes = str(data.get("body") or "").strip()[:1200]
            assets = data.get("assets") if isinstance(data.get("assets"), list) else []
            chosen = pick_release_asset(assets)

            with self._lock:
                self._latest_version = clean_ver
                self._release_url = html_url
                self._release_notes = notes
                if is_newer_version(clean_ver, APP_VERSION) and chosen:
                    self._asset_name = str(chosen["name"])
                    self._asset_url = str(chosen["browser_download_url"])
                    self._total_bytes = int(chosen.get("size") or 0)
                    safe_ver = re.sub(r"[^0-9A-Za-z._-]", "_", clean_ver)
                    target_file = UPDATES_DIR / f"{safe_ver}_{self._asset_name}"
                    if (
                        target_file.is_file()
                        and self._total_bytes > 0
                        and target_file.stat().st_size == self._total_bytes
                    ):
                        self._downloaded_path = target_file
                        self._downloaded_bytes = self._total_bytes
                        self._state = "ready"
                    else:
                        self._downloaded_bytes = 0
                        self._state = "available"
                else:
                    self._state = "up_to_date"
        except Exception as exc:
            with self._lock:
                self._state = "error"
                self._error = str(exc)
            return self.get_status()

        if auto_download and self._state == "available":
            return self.start_download()
        return self.get_status()

    def start_download(self) -> dict[str, Any]:
        """Start downloading the matched release asset in a background thread."""
        with self._lock:
            if self._state == "downloading":
                return self.get_status()
            if self._state == "ready" and self._downloaded_path and self._downloaded_path.is_file():
                return self.get_status()
            if not self._asset_url or not self._asset_name:
                self._state = "error"
                self._error = "Нет доступного файла обновления"
                return self.get_status()
            self._state = "downloading"
            self._error = ""
            self._speed_bps = 0.0
            self._worker = threading.Thread(target=self._download_worker, daemon=True)
            self._worker.start()
        return self.get_status()

    def _download_worker(self) -> None:
        UPDATES_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            url = self._asset_url
            name = self._asset_name
            ver = re.sub(r"[^0-9A-Za-z._-]", "_", self._latest_version or "latest")
        versioned_name = f"{ver}_{name}"
        final_path = UPDATES_DIR / versioned_name
        part_path = UPDATES_DIR / f"{versioned_name}.part"

        try:
            offset = part_path.stat().st_size if part_path.is_file() else 0
            conn, resp = _open_stream(url, offset=offset, timeout=30.0)
            try:
                if resp.status == 416:
                    pass
                elif resp.status == 206:
                    cr = resp.getheader("Content-Range") or ""
                    if "/" in cr and cr.rsplit("/", 1)[-1].strip().isdigit():
                        with self._lock:
                            self._total_bytes = int(cr.rsplit("/", 1)[-1].strip())
                    self._stream_download(resp, part_path, mode="ab", initial_bytes=offset)
                elif resp.status == 200:
                    cl = resp.getheader("Content-Length") or ""
                    if cl.isdigit():
                        with self._lock:
                            self._total_bytes = int(cl)
                    self._stream_download(resp, part_path, mode="wb", initial_bytes=0)
                else:
                    raise OSError(f"HTTP {resp.status} при скачивании обновления")
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

            os.replace(part_path, final_path)
            size = final_path.stat().st_size
            with self._lock:
                self._downloaded_path = final_path
                self._downloaded_bytes = size
                self._total_bytes = max(self._total_bytes, size)
                self._speed_bps = 0.0
                self._state = "ready"
        except Exception as exc:
            with self._lock:
                self._speed_bps = 0.0
                self._state = "error"
                self._error = f"Ошибка загрузки обновления: {exc}"

    def _stream_download(
        self, resp: Any, part_path: Path, mode: str, initial_bytes: int
    ) -> None:
        chunk_size = 256 * 1024
        downloaded = initial_bytes
        win_bytes = 0
        win_t0 = time.monotonic()
        with open(part_path, mode) as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                win_bytes += len(chunk)
                now = time.monotonic()
                dt = now - win_t0
                if dt >= 0.3:
                    with self._lock:
                        self._downloaded_bytes = downloaded
                        self._speed_bps = win_bytes / dt
                    win_bytes = 0
                    win_t0 = now
        with self._lock:
            self._downloaded_bytes = downloaded

    def apply_and_restart(self) -> tuple[bool, str]:
        """Install the downloaded update and relaunch ProGen."""
        with self._lock:
            pkg = self._downloaded_path
            exit_fn = self._on_exit_request
        if not pkg or not pkg.is_file():
            return False, "Файл обновления не найден на диске"

        os_name, mode = detect_install_mode()
        pid = os.getpid()

        try:
            if os_name == "windows":
                if pkg.suffix.lower() == ".exe":
                    subprocess.Popen(
                        [str(pkg), "/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"],
                        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
                    )
                elif pkg.suffix.lower() == ".zip":
                    app_dir = (
                        Path(sys.executable).resolve().parent
                        if getattr(sys, "frozen", False)
                        else Path(__file__).resolve().parent.parent
                    )
                    exe_path = app_dir / "ProGen.exe"
                    ps_script = Path(tempfile.gettempdir()) / "progen_apply_update.ps1"
                    ps_script.write_text(
                        f"""$ErrorActionPreference = 'SilentlyContinue'
Wait-Process -Id {pid} -Timeout 15
Start-Sleep -Milliseconds 600
$tmp = Join-Path $env:TEMP 'progen_update_unpack'
if (Test-Path $tmp) {{ Remove-Item -Recurse -Force $tmp }}
Expand-Archive -Path '{str(pkg).replace("'", "''")}' -DestinationPath $tmp -Force
$src = $tmp
$nested = Get-ChildItem -Path $tmp -Directory | Select-Object -First 1
if ($nested -and (Test-Path (Join-Path $nested.FullName 'ProGen.exe'))) {{ $src = $nested.FullName }}
Copy-Item -Path (Join-Path $src '*') -Destination '{str(app_dir).replace("'", "''")}' -Recurse -Force
Remove-Item -Recurse -Force $tmp
if (Test-Path '{str(exe_path).replace("'", "''")}') {{ Start-Process -FilePath '{str(exe_path).replace("'", "''")}' }}
""",
                        encoding="utf-8",
                    )
                    subprocess.Popen(
                        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
                        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
                        | getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
            else:
                if pkg.suffix.lower() == ".deb":
                    sh_script = Path(tempfile.gettempdir()) / "progen_apply_update.sh"
                    sh_script.write_text(
                        f"""#!/usr/bin/env bash
while kill -0 {pid} 2>/dev/null; do sleep 0.2; done
if command -v pkexec >/dev/null 2>&1; then
  pkexec dpkg -i "{pkg}" && nohup /usr/bin/progen >/dev/null 2>&1 &
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "{pkg}" >/dev/null 2>&1 &
fi
""",
                        encoding="utf-8",
                    )
                    os.chmod(sh_script, 0o755)
                    subprocess.Popen(
                        ["bash", str(sh_script)],
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    # Linux portable .tar.gz
                    app_dir = (
                        Path(sys.executable).resolve().parent
                        if getattr(sys, "frozen", False)
                        else Path(__file__).resolve().parent.parent
                    )
                    relaunch = (
                        f'"{app_dir / "ProGen"}"'
                        if getattr(sys, "frozen", False)
                        else f'"{sys.executable}" "{app_dir / "main.py"}"'
                    )
                    sh_script = Path(tempfile.gettempdir()) / "progen_apply_update.sh"
                    sh_script.write_text(
                        f"""#!/usr/bin/env bash
while kill -0 {pid} 2>/dev/null; do sleep 0.2; done
TMPD="$(mktemp -d)"
tar -xzf "{pkg}" -C "$TMPD"
SRC="$TMPD"
FIRST="$(find "$TMPD" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
if [ -n "$FIRST" ] && [ -f "$FIRST/ProGen" ]; then SRC="$FIRST"; fi
cp -a "$SRC/." "{app_dir}/"
rm -rf "$TMPD"
nohup {relaunch} >/dev/null 2>&1 &
""",
                        encoding="utf-8",
                    )
                    os.chmod(sh_script, 0o755)
                    subprocess.Popen(
                        ["bash", str(sh_script)],
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
        except Exception as exc:
            return False, f"Не удалось запустить установку обновления: {exc}"

        if exit_fn is not None:
            threading.Timer(0.35, exit_fn).start()
        return True, ""
