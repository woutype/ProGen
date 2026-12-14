"""Resumable tier-aware local model pack downloader and local ComfyUI helper for ViNu."""

import http.client
import json
import os
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import zipfile

from vinu.client import _build_ssl_context
from vinu.config import AppConfig, DATA_DIR
from vinu.version import APP_VERSION
from vinu.models import (
    DEFAULT_LOCAL_TIER,
    MODEL_ASSETS,
    ModelAsset,
    QUALITY_TIERS,
    assets_for_tier,
    clamp_local_tier,
    extra_assets_above_tier,
    serialize_tiers,
)

LOCAL_COMFY_URL = "http://127.0.0.1:8188"
DOWNLOAD_STATE_FILE = DATA_DIR / "local_download.json"

_NODE_REPO_MAP: dict[str, str] = {
    "ComfyUI_PuLID": "https://github.com/cubiq/PuLID_ComfyUI.git",
    "ComfyUI_IPAdapter_plus": "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git",
    "ComfyUI_InstantID": "https://github.com/cubiq/ComfyUI_InstantID.git",
    "ComfyUI-Impact-Pack": "https://github.com/ltdrdata/ComfyUI-Impact-Pack.git",
    "ComfyUI-Impact-Subpack": "https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git",
}


def build_local_setup_script(
    local_dir: str,
    tier: int = DEFAULT_LOCAL_TIER,
    target_platform: str | None = None,
) -> str:
    """Return a ready-to-run setup script (PowerShell on Windows, Bash on Linux) for the chosen tier."""
    level = clamp_local_tier(tier)
    tier_cfg = QUALITY_TIERS[level]
    plat = target_platform or sys.platform

    extra_pkgs_common: list[str] = []
    if level >= 2:
        extra_pkgs_common.extend(["insightface", "facexlib", "timm", "einops", "ftfy"])
    if level >= 3:
        extra_pkgs_common.extend(["ultralytics", "scikit-image", "piexif", "segment-anything"])

    if plat == "win32":
        safe_ps = local_dir.replace("'", "''")
        ps_nodes: list[str] = []
        for node_dir in tier_cfg.custom_nodes:
            repo = _NODE_REPO_MAP.get(node_dir)
            if repo:
                ps_nodes.append(
                    f"if (!(Test-Path 'custom_nodes\\{node_dir}')) {{ git clone --depth 1 --single-branch {repo} custom_nodes\\{node_dir} }}"
                )
        ps_nodes_block = (
            "\n".join(ps_nodes)
            if ps_nodes
            else "# Уровень 1 (Минимум): дополнительные custom_nodes не требуются"
        )
        ps_extra = " ".join(extra_pkgs_common)
        need_ort_ps = "$true" if level >= 2 else "$false"
        return f'''# ProGen Local Setup (Windows PowerShell) — Уровень {level} ({tier_cfg.title})
# Автоопределение VRAM и ОЗУ: работает на любом ПК (NVIDIA 2–24+ GB или CPU)
$ErrorActionPreference = "Stop"
$WORKDIR = '{safe_ps}'
New-Item -ItemType Directory -Force -Path $WORKDIR | Out-Null

if (!(Test-Path "$WORKDIR\\main.py")) {{
  $tmp = Join-Path $env:TEMP "progen_comfy_tmp"
  if (Test-Path $tmp) {{ Remove-Item -Recurse -Force $tmp }}
  git clone --depth 1 --single-branch https://github.com/comfyanonymous/ComfyUI.git $tmp
  Copy-Item -Path "$tmp\\*" -Destination $WORKDIR -Recurse -Force
  Remove-Item -Recurse -Force $tmp
}}

Set-Location $WORKDIR
{ps_nodes_block}

if (!(Test-Path ".venv\\Scripts\\python.exe")) {{
  python -m venv .venv
}}
& ".venv\\Scripts\\python.exe" -m pip install -U pip

$hasCuda = $false
$vramMb = 0
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {{
  $raw = (nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  if ($raw -match '(\\d+)') {{
    $vramMb = [int]$Matches[1]
    if ($vramMb -gt 0) {{ $hasCuda = $true }}
  }}
}}

$pipArgs = @("install", "-r", "requirements.txt")
if ("{ps_extra}" -ne "") {{ $pipArgs += "{ps_extra}".Split(" ") }}
if ({need_ort_ps}) {{
  $pipArgs += $(if ($hasCuda) {{ "onnxruntime-gpu" }} else {{ "onnxruntime" }})
}}
& ".venv\\Scripts\\python.exe" -m pip @pipArgs

$memFlags = @("--cpu")
if ($hasCuda) {{
  if ($vramMb -ge 20000) {{ $memFlags = @("--highvram", "--fp16-vae") }}
  elseif ($vramMb -ge 11000 -and {level} -lt 5) {{ $memFlags = @("--normalvram", "--fp16-vae") }}
  elseif ($vramMb -ge 14000) {{ $memFlags = @("--normalvram", "--fp16-vae") }}
  elseif ($vramMb -ge 5000) {{ $memFlags = @("--lowvram", "--fp16-vae") }}
  else {{ $memFlags = @("--novram", "--fp16-vae") }}
}}

Write-Host ">>> Запуск ComfyUI (VRAM: $vramMb MB, режим: $($memFlags -join ' '))"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
& ".venv\\Scripts\\python.exe" main.py --listen 127.0.0.1 --port 8188 @memFlags --preview-method latent2rgb --disable-auto-launch
'''

    safe_dir = local_dir.replace('"', '\\"')

    node_lines: list[str] = []
    for node_dir in tier_cfg.custom_nodes:
        repo = _NODE_REPO_MAP.get(node_dir)
        if repo:
            node_lines.append(
                f'[ ! -d custom_nodes/{node_dir} ] && git clone --depth 1 --single-branch {repo} custom_nodes/{node_dir}'
            )
    nodes_block = "\n".join(node_lines) if node_lines else "# Уровень 1 (Минимум): дополнительные custom_nodes не требуются"

    pip_common = (" " + " ".join(extra_pkgs_common)) if extra_pkgs_common else ""
    need_ort = "1" if level >= 2 else "0"

    return f'''#!/usr/bin/env bash
set -e
WORKDIR="{safe_dir}"
mkdir -p "$WORKDIR"

# ProGen Local Setup — Уровень {level} ({tier_cfg.title})
# Автоопределение VRAM и ОЗУ: рационально использует ресурсы любого ПК (CPU / 2–24+ GB VRAM)
if [ ! -f "$WORKDIR/main.py" ]; then
  git clone --depth 1 --single-branch https://github.com/comfyanonymous/ComfyUI.git /tmp/vinu_comfy_tmp
  cp -rn /tmp/vinu_comfy_tmp/. "$WORKDIR/"
  rm -rf /tmp/vinu_comfy_tmp
fi

cd "$WORKDIR"
{nodes_block}

# 2. Виртуальное окружение и зависимости
[ ! -d .venv ] && python3 -m venv .venv
source .venv/bin/activate
pip install -U pip

HAS_CUDA=0
VRAM_MB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || echo 0)
  [ -n "$VRAM_MB" ] && [ "$VRAM_MB" -gt 0 ] && HAS_CUDA=1
fi
RAM_MB=$(free -m 2>/dev/null | awk '/^Mem:/{{print $2}}' || echo 8192)

ORT_PKG=""
if [ "{need_ort}" = "1" ]; then
  if [ "$HAS_CUDA" = "1" ]; then
    ORT_PKG=" onnxruntime-gpu"
  else
    ORT_PKG=" onnxruntime"
  fi
fi

pip install -r requirements.txt{pip_common}$ORT_PKG

# 3. Рациональный автоподбор флагов памяти под GPU/VRAM и ОЗУ
MEM_FLAGS="--cpu"
if [ "$HAS_CUDA" = "1" ]; then
  if [ "$VRAM_MB" -ge 20000 ]; then
    MEM_FLAGS="--highvram --fp16-vae"
  elif [ "$VRAM_MB" -ge 11000 ] && [ "{level}" -lt 5 ]; then
    MEM_FLAGS="--normalvram --fp16-vae"
  elif [ "$VRAM_MB" -ge 14000 ]; then
    MEM_FLAGS="--normalvram --fp16-vae"
  elif [ "$VRAM_MB" -ge 5000 ]; then
    MEM_FLAGS="--lowvram --fp16-vae"
  else
    MEM_FLAGS="--novram --fp16-vae"
  fi
fi

echo ">>> Запуск ComfyUI (VRAM: ${{VRAM_MB}} MB, RAM: ${{RAM_MB}} MB, режим: $MEM_FLAGS)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python main.py --listen 127.0.0.1 --port 8188 $MEM_FLAGS --preview-method latent2rgb --disable-auto-launch
'''


def _open_stream(
    url: str,
    offset: int = 0,
    timeout: float = 25.0,
    max_redirects: int = 6,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    """Open an HTTP/HTTPS stream with Range support, compact TLS, and redirect following."""
    cur_url = url
    for _ in range(max_redirects + 1):
        parsed = urllib.parse.urlsplit(cur_url)
        scheme = (parsed.scheme or "https").lower()
        host = parsed.hostname
        if not host:
            raise OSError("Некорректный URL загрузки")
        port = parsed.port or (443 if scheme == "https" else 80)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        headers = {
            "User-Agent": f"ProGen/{APP_VERSION}",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        profiles = ("x25519", "tls12", "default") if scheme == "https" else ("plain",)
        last_exc: Exception | None = None
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None

        for prof in profiles:
            try:
                if scheme == "https":
                    conn = http.client.HTTPSConnection(
                        host, port, timeout=timeout, context=_build_ssl_context(prof)
                    )
                else:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout)
                conn.request("GET", target, headers=headers)
                resp = conn.getresponse()
                break
            except (ssl.SSLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                last_exc = exc
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                resp = None

        if resp is None or conn is None:
            raise OSError(str(last_exc or "Ошибка соединения"))

        if resp.status in (301, 302, 303, 307, 308):
            location = resp.getheader("Location")
            try:
                resp.read(0)
            except Exception:
                pass
            conn.close()
            if not location:
                raise OSError(f"HTTP {resp.status} без Location")
            cur_url = urllib.parse.urljoin(cur_url, location)
            continue

        return conn, resp

    raise OSError("Слишком много перенаправлений при скачивании")


class LocalManager:
    """Manages resumable model downloads, pause/stop/delete, and local directory inspection."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._state: str = "idle"  # idle | downloading | paused | stopped | done | error
        self._error: str = ""
        self._current_file_id: str | None = None
        self._speed_bps: float = 0.0
        self._known_totals: dict[str, int] = {}
        self._stop_mode: str = ""  # "" | "pause" | "stop" | "delete"
        self._stop_event = threading.Event()
        self._active_conn: http.client.HTTPConnection | None = None
        self._worker: threading.Thread | None = None
        self._load_persisted_state()

    def _abort_active_connection(self) -> None:
        """Immediately close the active HTTP socket so blocked reads unblock in milliseconds."""
        with self._lock:
            conn = self._active_conn
            self._active_conn = None
        if conn is not None:
            try:
                if conn.sock is not None:
                    try:
                        conn.sock.shutdown(2)
                    except OSError:
                        pass
                conn.close()
            except Exception:
                pass

    def _root(self) -> Path:
        return Path(self.config.local_dir)

    def _active_tier(self) -> int:
        return clamp_local_tier(getattr(self.config, "local_tier", DEFAULT_LOCAL_TIER))

    def _active_assets(self) -> tuple[ModelAsset, ...]:
        return assets_for_tier(self._active_tier())

    def set_tier(self, tier: int) -> dict[str, Any]:
        """Switch active local quality tier; pauses if current download is above the new tier."""
        new_tier = clamp_local_tier(tier)
        with self._lock:
            self.config.local_tier = new_tier
            if self._worker and self._worker.is_alive() and self._current_file_id:
                active_ids = {a.id for a in assets_for_tier(new_tier)}
                if self._current_file_id not in active_ids:
                    self._stop_mode = "pause"
                    self._stop_event.set()
            self._reconcile_state_from_disk()
            self._save_persisted_state()
        return self.get_status()

    def _asset_paths(self, asset: ModelAsset) -> tuple[Path, Path, Path | None]:
        root = self._root()
        final_path = root / asset.rel_path
        part_path = Path(f"{final_path}.part")
        extract_path = (root / asset.extract_dir) if asset.extract_dir else None
        return final_path, part_path, extract_path

    def _is_asset_done(self, asset: ModelAsset) -> bool:
        final_path, part_path, extract_path = self._asset_paths(asset)
        if extract_path is not None:
            return extract_path.is_dir() and any(extract_path.iterdir()) and not part_path.exists()
        return final_path.is_file() and final_path.stat().st_size > 0 and not part_path.exists()

    def _asset_downloaded_bytes(self, asset: ModelAsset) -> tuple[int, int, str]:
        """Return (downloaded_bytes, total_bytes, status_str) for one asset."""
        final_path, part_path, extract_path = self._asset_paths(asset)
        total = self._known_totals.get(asset.id) or asset.approx_bytes

        if self._is_asset_done(asset):
            if extract_path is not None:
                size = sum(
                    f.stat().st_size for f in extract_path.rglob("*") if f.is_file()
                )
                actual_total = max(total, size)
                return actual_total, actual_total, "done"
            size = final_path.stat().st_size
            return size, size, "done"

        if part_path.is_file():
            part_size = part_path.stat().st_size
            total = max(total, part_size)
            if self._state == "downloading" and self._current_file_id == asset.id:
                st = "downloading"
            elif self._state == "paused":
                st = "paused"
            elif self._state == "stopped":
                st = "stopped"
            else:
                st = "paused"
            return part_size, total, st

        if self._state == "downloading" and self._current_file_id == asset.id:
            return 0, total, "downloading"
        return 0, total, "pending"

    def _load_persisted_state(self) -> None:
        if DOWNLOAD_STATE_FILE.exists():
            try:
                raw = json.loads(DOWNLOAD_STATE_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    totals = raw.get("known_totals")
                    if isinstance(totals, dict):
                        self._known_totals = {
                            str(k): int(v) for k, v in totals.items() if int(v) > 0
                        }
                    saved_state = str(raw.get("state", "idle"))
                    if saved_state in ("downloading", "paused", "stopped"):
                        # After restart, an interrupted download resumes cleanly from paused state
                        self._state = "paused"
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        self._reconcile_state_from_disk()

    def _reconcile_state_from_disk(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            active = self._active_assets()
            all_done = all(self._is_asset_done(a) for a in active)
            any_part = any(self._asset_paths(a)[1].is_file() for a in active)
            any_done = any(self._is_asset_done(a) for a in active)
            if all_done:
                self._state = "done"
            elif any_part or (any_done and self._state in ("paused", "stopped")):
                if self._state not in ("paused", "stopped", "error"):
                    self._state = "paused"
            else:
                if self._state != "error":
                    self._state = "idle"

    def _save_persisted_state(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = json.dumps(
                {
                    "state": self._state,
                    "known_totals": self._known_totals,
                },
                ensure_ascii=False,
                indent=2,
            )
        fd, tmp_name = tempfile.mkstemp(dir=DATA_DIR, prefix="local_dl_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, DOWNLOAD_STATE_FILE)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self._reconcile_state_from_disk()
            tier = self._active_tier()
            active = assets_for_tier(tier)
            extras = extra_assets_above_tier(tier)

            files_info: list[dict[str, Any]] = []
            total_dl = 0
            total_all = 0
            for asset in active:
                dl, tot, st = self._asset_downloaded_bytes(asset)
                total_dl += dl
                total_all += tot
                pct = int(round((dl / tot) * 100)) if tot > 0 else 0
                files_info.append(
                    {
                        "id": asset.id,
                        "name": asset.name,
                        "role": asset.role,
                        "min_tier": asset.min_tier,
                        "rel_path": asset.rel_path,
                        "downloaded_bytes": dl,
                        "total_bytes": tot,
                        "percent": min(100, max(0, pct)),
                        "status": st,
                    }
                )

            extra_bytes = 0
            extra_count = 0
            for asset in extras:
                dl, _, _ = self._asset_downloaded_bytes(asset)
                if dl > 0:
                    extra_bytes += dl
                    extra_count += 1

            overall_pct = int(round((total_dl / total_all) * 100)) if total_all > 0 else 0
            if self._state == "done":
                overall_pct = 100
            current_name = ""
            if self._current_file_id:
                for a in MODEL_ASSETS:
                    if a.id == self._current_file_id:
                        current_name = a.name
                        break
            root = self._root()
            tiers_list = serialize_tiers()
            tier_info = next((t for t in tiers_list if t["level"] == tier), tiers_list[0])
            return {
                "state": self._state,
                "tier": tier,
                "tier_info": tier_info,
                "tiers": tiers_list,
                "percent": min(100, max(0, overall_pct)),
                "downloaded_bytes": total_dl,
                "total_bytes": total_all,
                "extra_bytes": extra_bytes,
                "extra_files_count": extra_count,
                "speed_bps": int(self._speed_bps) if self._state == "downloading" else 0,
                "current_file": current_name,
                "error": self._error,
                "local_dir": str(root),
                "local_url": LOCAL_COMFY_URL,
                "comfy_installed": (root / "main.py").is_file(),
                "setup_script": build_local_setup_script(str(root), tier=tier),
                "files": files_info,
            }

    def start_or_resume(self) -> dict[str, Any]:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return self.get_status()
            self._error = ""
            self._stop_mode = ""
            self._stop_event.clear()
            self._state = "downloading"
            self._speed_bps = 0.0
            self._save_persisted_state()
            self._worker = threading.Thread(target=self._download_loop, daemon=True)
            self._worker.start()
        return self.get_status()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self._worker and self._worker.is_alive():
                self._stop_mode = "pause"
                self._stop_event.set()
            elif self._state == "downloading":
                self._state = "paused"
            self._speed_bps = 0.0
            self._save_persisted_state()
        self._abort_active_connection()
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        worker: threading.Thread | None = None
        with self._lock:
            if self._worker and self._worker.is_alive():
                self._stop_mode = "stop"
                self._stop_event.set()
                worker = self._worker
            elif self._state in ("downloading", "paused"):
                self._state = "stopped"
            self._speed_bps = 0.0
        self._abort_active_connection()
        if worker is not None:
            worker.join(timeout=2.0)
        with self._lock:
            if self._state == "downloading":
                self._state = "stopped"
            self._save_persisted_state()
        return self.get_status()

    def _remove_path_with_retry(self, path: Path) -> None:
        for _ in range(5):
            if not path.exists():
                return
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                return
            except OSError:
                time.sleep(0.12)

    def cancel_and_delete(self, file_id: str | None = None) -> dict[str, Any]:
        """Stop active download immediately and delete all downloaded/partial files (all or one asset)."""
        worker: threading.Thread | None = None
        with self._lock:
            if self._worker and self._worker.is_alive():
                self._stop_mode = "delete"
                self._stop_event.set()
                worker = self._worker
        self._abort_active_connection()
        if worker is not None:
            worker.join(timeout=5.0)

        with self._lock:
            targets = (
                [a for a in MODEL_ASSETS if a.id == file_id]
                if file_id
                else list(MODEL_ASSETS)
            )
            for asset in targets:
                final_path, part_path, extract_path = self._asset_paths(asset)
                for p in (part_path, final_path):
                    if p.exists():
                        self._remove_path_with_retry(p)
                if extract_path is not None and extract_path.exists():
                    self._remove_path_with_retry(extract_path)
                self._known_totals.pop(asset.id, None)

            if file_id is None:
                models_root = self._root() / "models"
                if models_root.is_dir():
                    for part in models_root.rglob("*.part"):
                        self._remove_path_with_retry(part)
                    # Clean up empty model subdirectories bottom-up
                    for sub in sorted(models_root.rglob("*"), reverse=True):
                        if sub.is_dir():
                            try:
                                sub.rmdir()
                            except OSError:
                                pass
                    try:
                        models_root.rmdir()
                    except OSError:
                        pass

            self._error = ""
            self._speed_bps = 0.0
            self._current_file_id = None
            if file_id is None:
                self._state = "idle"
            else:
                self._reconcile_state_from_disk()
            self._save_persisted_state()
        return self.get_status()

    def delete_unused_assets(self) -> dict[str, Any]:
        """Delete downloaded models that belong only to tiers higher than the currently selected tier."""
        with self._lock:
            extras = extra_assets_above_tier(self._active_tier())
            for asset in extras:
                if self._worker and self._worker.is_alive() and self._current_file_id == asset.id:
                    continue
                final_path, part_path, extract_path = self._asset_paths(asset)
                for p in (part_path, final_path):
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
                if extract_path is not None and extract_path.exists():
                    shutil.rmtree(extract_path, ignore_errors=True)
                self._known_totals.pop(asset.id, None)
            self._reconcile_state_from_disk()
            self._save_persisted_state()
        return self.get_status()

    def _download_loop(self) -> None:
        try:
            active_assets = self._active_assets()
            for asset in active_assets:
                if self._stop_event.is_set():
                    break
                if self._active_tier() not in asset.tiers:
                    continue
                if self._is_asset_done(asset):
                    continue
                with self._lock:
                    self._current_file_id = asset.id
                self._download_asset(asset)

            with self._lock:
                self._current_file_id = None
                self._speed_bps = 0.0
                if self._stop_event.is_set():
                    if self._stop_mode == "pause":
                        self._state = "paused"
                    elif self._stop_mode == "delete":
                        self._state = "idle"
                    else:
                        self._state = "stopped"
                elif all(self._is_asset_done(a) for a in self._active_assets()):
                    self._state = "done"
                else:
                    self._state = "paused"
                self._save_persisted_state()
        except Exception as exc:
            with self._lock:
                self._current_file_id = None
                self._speed_bps = 0.0
                if self._stop_event.is_set():
                    self._state = "paused" if self._stop_mode == "pause" else "stopped"
                else:
                    self._state = "error"
                    self._error = str(exc)
                self._save_persisted_state()

    def _download_asset(self, asset: ModelAsset) -> None:
        if self._stop_event.is_set():
            return
        final_path, part_path, extract_path = self._asset_paths(asset)
        final_path.parent.mkdir(parents=True, exist_ok=True)

        offset = part_path.stat().st_size if part_path.is_file() else 0
        conn, resp = _open_stream(asset.url, offset=offset)
        with self._lock:
            self._active_conn = conn
        try:
            if self._stop_event.is_set():
                return
            if resp.status == 416:
                # Already fully downloaded on disk
                pass
            elif resp.status == 206:
                content_range = resp.getheader("Content-Range") or ""
                if "/" in content_range:
                    total_str = content_range.rsplit("/", 1)[-1].strip()
                    if total_str.isdigit():
                        with self._lock:
                            self._known_totals[asset.id] = int(total_str)
                            self._save_persisted_state()
                self._stream_to_file(resp, part_path, mode="ab")
            elif resp.status == 200:
                cl = resp.getheader("Content-Length") or ""
                if cl.isdigit():
                    with self._lock:
                        self._known_totals[asset.id] = int(cl)
                        self._save_persisted_state()
                self._stream_to_file(resp, part_path, mode="wb")
            else:
                raise OSError(f"HTTP {resp.status} при скачивании {asset.name}")
        finally:
            with self._lock:
                if self._active_conn is conn:
                    self._active_conn = None
            try:
                conn.close()
            except Exception:
                pass

        if self._stop_event.is_set():
            return

        if extract_path is not None:
            extract_path.parent.mkdir(parents=True, exist_ok=True)
            base_dir = extract_path.parent.resolve()
            with zipfile.ZipFile(part_path, "r") as zf:
                for member in zf.infolist():
                    target = (base_dir / member.filename).resolve()
                    target.relative_to(base_dir)
                zf.extractall(base_dir)
            nested = extract_path / extract_path.name
            if nested.is_dir():
                for item in nested.iterdir():
                    shutil.move(str(item), str(extract_path / item.name))
                shutil.rmtree(nested, ignore_errors=True)
            try:
                part_path.unlink()
            except OSError:
                pass
        else:
            os.replace(part_path, final_path)

    def _stream_to_file(
        self, resp: http.client.HTTPResponse, part_path: Path, mode: str
    ) -> None:
        if self._stop_event.is_set():
            return
        chunk_size = 256 * 1024
        window_bytes = 0
        window_t0 = time.monotonic()
        with open(part_path, mode) as fh:
            while not self._stop_event.is_set():
                try:
                    chunk = resp.read(chunk_size)
                except OSError:
                    if self._stop_event.is_set():
                        return
                    raise
                if not chunk:
                    break
                fh.write(chunk)
                window_bytes += len(chunk)
                now = time.monotonic()
                dt = now - window_t0
                if dt >= 0.4:
                    with self._lock:
                        self._speed_bps = window_bytes / dt
                    window_bytes = 0
                    window_t0 = now
