"""Local HTTP server + JSON API bridging ViNu's WebKit UI with Python backend."""

import base64
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse
import uuid

from PIL import Image, UnidentifiedImageError

from vinu.client import (
    ACCENT_HEX_MAP,
    ComfyClient,
    ComfyError,
    GenerationCancelled,
    KAGGLE_SCRIPT_PLACEHOLDER,
    ServerStatus,
)
from vinu.config import (
    AppConfig,
    DATA_DIR,
    RESOURCE_ROOT,
    VALID_ACCENTS,
    VALID_ASPECTS,
    VALID_BACKEND_MODES,
    VALID_QUALITIES,
    save_config,
)
from vinu.local_manager import LOCAL_COMFY_URL, LocalManager, build_local_setup_script
from vinu.models import QUALITY_TIERS, clamp_local_tier
from vinu.storage import ChatManager
from vinu.updater import UpdateManager

WEB_DIR = RESOURCE_ROOT / "vinu" / "web"


def _open_folder_in_os(root: Path) -> tuple[bool, str]:
    """Open a directory in the native OS file manager (Windows Explorer / macOS Finder / Linux xdg-open)."""
    try:
        root.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(root))  # type: ignore[attr-defined]
            return True, ""
        if sys.platform == "darwin":
            subprocess.Popen(
                ["open", str(root)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True, ""
        opener = shutil.which("xdg-open")
        if not opener:
            return False, "xdg-open не найден"
        subprocess.Popen(
            [opener, str(root)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True, ""
    except OSError as exc:
        return False, str(exc)
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
TEXT_MIME_PREFIXES = ("text/", "application/javascript", "application/json", "image/svg+xml")
_EDIT_INTENT_RE = re.compile(
    r"(^|\b)("
    r"измени|поменяй|добавь|убери|удали|исправь|поправь|перекрась|доработай|улучши|"
    r"теперь|здесь|тут|оставь|смени|чуть|более|менее|на этом|на этой|"
    r"change|add|remove|fix|replace|adjust|keep|instead|edit|refine"
    r")",
    re.IGNORECASE,
)


def _resolve_chat_context(
    messages: list[Any], prompt: str, ref_images: list[str]
) -> tuple[str, list[str], str | None, bool]:
    """Detect follow-up edit instructions in chat history and link the previous generated image."""
    if ref_images or not messages:
        return prompt, ref_images, None, False

    last_gen_path: str | None = None
    for m in reversed(messages):
        if m.role == "assistant" and m.image_path and not m.is_demo:
            if Path(m.image_path).is_file():
                last_gen_path = m.image_path
            break
    if not last_gen_path:
        return prompt, ref_images, None, False

    if not _EDIT_INTENT_RE.search(prompt):
        return prompt, ref_images, None, False

    prev_prompt = ""
    prev_refs: list[str] = []
    for m in reversed(messages):
        if m.role == "user":
            if not prev_prompt and m.text:
                prev_prompt = m.text
            if not prev_refs and m.ref_images:
                prev_refs = [p for p in m.ref_images if p and Path(p).is_file()]
            if prev_prompt and prev_refs:
                break

    merged_prompt = f"{prev_prompt}. {prompt}" if prev_prompt else prompt
    return merged_prompt, prev_refs, last_gen_path, True


class ViNuAppState:
    """Thread-safe container for config, chat manager, and native GTK hooks."""

    def __init__(self, config: AppConfig, chat_manager: ChatManager) -> None:
        self.config = config
        self.chat_manager = chat_manager
        self.local_manager = LocalManager(config)
        self.update_manager = UpdateManager(
            on_exit_request=lambda: self.call_native("window_close")
        )
        self.server_status = ServerStatus(online=False)
        self.lock = threading.RLock()
        self.native_callbacks: dict[str, Callable[..., Any]] = {}
        self.frameless: bool = False
        self.gen_active: bool = False
        self.gen_chat_id: str | None = None
        self.gen_stage: str = ""
        self.gen_percent: int = 0
        self.gen_eta_seconds: int | None = None
        self.gen_step: int = 0
        self.gen_max_steps: int = 0
        self.gen_preview_bytes: bytes = b""
        self.gen_preview_mime: str = "image/jpeg"
        self.gen_preview_seq: int = 0
        self.gen_prompt_id: str | None = None
        self.gen_cancel_event = threading.Event()

    def active_comfy_url(self) -> str:
        with self.lock:
            if self.config.backend_mode == "local":
                return LOCAL_COMFY_URL
            return self.config.server_url

    def set_gen_stage(self, stage: str) -> None:
        with self.lock:
            self.gen_stage = stage

    def set_gen_progress(self, info: dict[str, Any]) -> None:
        with self.lock:
            if "stage" in info and info["stage"]:
                self.gen_stage = str(info["stage"])
            if "percent" in info and info["percent"] is not None:
                self.gen_percent = max(0, min(100, int(info["percent"])))
            if "eta_seconds" in info:
                val = info["eta_seconds"]
                self.gen_eta_seconds = int(val) if val is not None else None
            if "step" in info and info["step"] is not None:
                self.gen_step = int(info["step"])
            if "max_steps" in info and info["max_steps"] is not None:
                self.gen_max_steps = int(info["max_steps"])

    def set_gen_preview(self, img_bytes: bytes, mime: str = "image/jpeg") -> None:
        with self.lock:
            self.gen_preview_bytes = img_bytes
            self.gen_preview_mime = mime or "image/jpeg"
            self.gen_preview_seq += 1

    def get_gen_preview(self) -> tuple[bytes, str]:
        with self.lock:
            return self.gen_preview_bytes, self.gen_preview_mime

    def set_gen_prompt_id(self, prompt_id: str | None) -> None:
        with self.lock:
            self.gen_prompt_id = prompt_id

    def get_gen_status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "active": self.gen_active,
                "chat_id": self.gen_chat_id,
                "stage": self.gen_stage,
                "percent": self.gen_percent,
                "eta_seconds": self.gen_eta_seconds,
                "step": self.gen_step,
                "max_steps": self.gen_max_steps,
                "preview_seq": self.gen_preview_seq,
            }

    def register_native(self, name: str, fn: Callable[..., Any]) -> None:
        self.native_callbacks[name] = fn

    def call_native(self, name: str, *args: Any) -> Any:
        fn = self.native_callbacks.get(name)
        if fn is None:
            return None
        return fn(*args)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            self.chat_manager.sync_with_disk()
            return {
                "config": asdict(self.config),
                "chats": [asdict(c) for c in self.chat_manager.chats],
                "history_size_bytes": self.chat_manager.get_history_size_bytes(),
                "server_status": asdict(self.server_status),
                "local_status": self.local_manager.get_status(),
                "updater": self.update_manager.get_status(),
                "kaggle_script": KAGGLE_SCRIPT_PLACEHOLDER,
                "frameless": self.frameless,
            }


def _make_handler(state: ViNuAppState) -> type[BaseHTTPRequestHandler]:
    class ViNuHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            data: bytes,
            cache_control: str = "no-store",
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache_control)
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                return {}
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                file_path = WEB_DIR / "index.html"
                if file_path.exists():
                    self._send_bytes(
                        200, "text/html; charset=utf-8", file_path.read_bytes()
                    )
                    return

            if path.startswith("/assets/"):
                rel = path.removeprefix("/assets/")
                if "/" not in rel and "\\" not in rel and ".." not in rel:
                    asset_path = WEB_DIR / rel
                    if asset_path.exists() and asset_path.is_file():
                        mime, _ = mimetypes.guess_type(str(asset_path))
                        mime = mime or "application/octet-stream"
                        if mime.startswith(TEXT_MIME_PREFIXES):
                            mime = f"{mime}; charset=utf-8"
                        self._send_bytes(200, mime, asset_path.read_bytes())
                        return

            if path == "/api/state":
                self._send_json(200, state.snapshot())
                return

            if path == "/api/generate/status":
                self._send_json(200, state.get_gen_status())
                return

            if path == "/api/generate/preview":
                raw_preview, mime = state.get_gen_preview()
                if raw_preview:
                    self._send_bytes(200, mime, raw_preview)
                else:
                    self._send_json(404, {"error": "No preview"})
                return

            if path == "/api/local/status":
                self._send_json(200, state.local_manager.get_status())
                return

            if path == "/api/updater/status":
                self._send_json(200, state.update_manager.get_status())
                return

            if path == "/api/chats/sync":
                with state.lock:
                    changed = state.chat_manager.sync_with_disk()
                    payload = {
                        "changed": changed,
                        "chats": [asdict(c) for c in state.chat_manager.chats],
                        "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                    }
                self._send_json(200, payload)
                return

            if path == "/api/image":
                qs = urllib.parse.parse_qs(parsed.query)
                raw_img_path = (qs.get("path") or [""])[0]
                img_path = Path(raw_img_path)
                if (
                    raw_img_path
                    and img_path.suffix.lower() in ALLOWED_IMAGE_EXTS
                    and img_path.exists()
                    and img_path.is_file()
                ):
                    try:
                        img_data = img_path.read_bytes()
                    except OSError:
                        self._send_json(404, {"error": "Image unreadable"})
                        return
                    mime, _ = mimetypes.guess_type(str(img_path))
                    self._send_bytes(
                        200,
                        mime or "image/png",
                        img_data,
                        cache_control="private, max-age=3600",
                    )
                    return
                self._send_json(404, {"error": "Image not found"})
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            data = self._read_json()

            if path == "/api/chats":
                title = data.get("title")
                with state.lock:
                    chat = state.chat_manager.create_chat(title=title)
                    chat_dict = asdict(chat)
                    history_size = state.chat_manager.get_history_size_bytes()
                self._send_json(
                    200, {"chat": chat_dict, "history_size_bytes": history_size}
                )
                return

            if path.startswith("/api/chats/") and path.endswith("/rename"):
                chat_id = urllib.parse.unquote(
                    path.removeprefix("/api/chats/").removesuffix("/rename")
                )
                new_title = str(data.get("title", "")).strip()
                with state.lock:
                    chat = state.chat_manager.rename_chat(chat_id, new_title)
                if not chat:
                    self._send_json(404, {"error": "Chat not found"})
                    return
                self._send_json(200, {"chat": asdict(chat)})
                return

            if path == "/api/generate/cancel":
                state.gen_cancel_event.set()
                with state.lock:
                    url = state.active_comfy_url()
                    pid = state.gen_prompt_id
                if url:
                    threading.Thread(
                        target=ComfyClient.interrupt,
                        kwargs={"base_url": url, "prompt_id": pid},
                        daemon=True,
                    ).start()
                self._send_json(200, {"ok": True})
                return

            if path == "/api/generate":
                chat_id = str(data.get("chat_id", ""))
                prompt = str(data.get("prompt", "")).strip()
                ref_images = [
                    str(p) for p in (data.get("ref_images") or []) if str(p)
                ]
                aspect = str(data.get("aspect", state.config.default_aspect))
                if aspect not in VALID_ASPECTS:
                    aspect = state.config.default_aspect
                quality = str(data.get("quality", state.config.default_quality))
                if quality not in VALID_QUALITIES:
                    quality = state.config.default_quality

                if not prompt and not ref_images:
                    self._send_json(400, {"error": "Empty prompt"})
                    return
                if not prompt:
                    prompt = "Портрет по референсу"

                with state.lock:
                    if state.gen_active:
                        self._send_json(409, {"error": "Генерация уже выполняется"})
                        return
                    chat = state.chat_manager.get_chat(chat_id)
                    if not chat:
                        self._send_json(404, {"error": "Chat not found"})
                        return
                    prior_messages = list(chat.messages)
                    ctx_prompt, ctx_refs, base_img_path, is_edit = _resolve_chat_context(
                        prior_messages, prompt, ref_images
                    )
                    state.gen_active = True
                    state.gen_chat_id = chat.id
                    state.gen_prompt_id = None
                    state.gen_stage = "Подготовка..."
                    state.gen_percent = 1
                    state.gen_eta_seconds = None
                    state.gen_step = 0
                    state.gen_max_steps = 0
                    state.gen_preview_bytes = b""
                    state.gen_preview_seq = 0
                    state.gen_cancel_event.clear()
                    state.chat_manager.add_message(
                        chat_id=chat.id,
                        role="user",
                        text=prompt,
                        ref_images=ref_images,
                        aspect=aspect,
                        quality=quality,
                    )
                    accent_hex = ACCENT_HEX_MAP.get(
                        state.config.accent, "#10B981"
                    )
                    autosave = state.config.autosave
                    server_url = state.active_comfy_url()
                    backend_mode = state.config.backend_mode
                    local_tier = state.config.local_tier if backend_mode == "local" else None
                    smart_web_refs = bool(getattr(state.config, "smart_web_refs", True))
                    cached_status = state.server_status

                remote_cleanup_info: dict[str, Any] | None = None
                resolved_people: list[str] = []

                def _capture_remote_files(info: dict[str, Any]) -> None:
                    nonlocal remote_cleanup_info
                    remote_cleanup_info = info

                def _capture_people(names: list[str]) -> None:
                    nonlocal resolved_people
                    resolved_people = list(names)

                try:
                    use_remote = False
                    active_status = cached_status
                    if server_url:
                        if cached_status.online:
                            use_remote = True
                        else:
                            state.set_gen_stage(
                                "Проверка локального ComfyUI..."
                                if backend_mode == "local"
                                else "Проверка сервера Kaggle..."
                            )
                            active_status = ComfyClient.check_server(
                                server_url, timeout=5.0
                            )
                            with state.lock:
                                state.server_status = active_status
                            use_remote = active_status.online

                    if use_remote:
                        def _update_active_status(new_st: ServerStatus) -> None:
                            nonlocal active_status
                            active_status = new_st
                            with state.lock:
                                state.server_status = new_st

                        pil_img = ComfyClient.generate(
                            base_url=server_url,
                            prompt=ctx_prompt,
                            aspect=aspect,
                            quality=quality,
                            ref_images=ctx_refs,
                            server_status=active_status,
                            cancel_event=state.gen_cancel_event,
                            on_stage=state.set_gen_stage,
                            on_prompt_id=state.set_gen_prompt_id,
                            on_progress=state.set_gen_progress,
                            on_preview=state.set_gen_preview,
                            on_remote_files=_capture_remote_files,
                            on_resolved_people=_capture_people,
                            on_server_status=_update_active_status,
                            base_image_path=base_img_path,
                            local_tier=local_tier,
                            smart_web_refs=smart_web_refs,
                        )
                        is_demo = False
                        prefix_lbl = "Доработка • " if is_edit else ""
                        tier_lbl = (
                            f"Локально ({QUALITY_TIERS[clamp_local_tier(local_tier)].title}) • "
                            if local_tier is not None
                            else ""
                        )
                        refs_lbl = (
                            f" • Авто-реф: {', '.join(resolved_people)}"
                            if resolved_people
                            else ""
                        )
                        assistant_text = (
                            f"{prefix_lbl}{tier_lbl}{aspect} • {quality} • {active_status.model_name}{refs_lbl}"
                        )
                    else:
                        state.set_gen_stage("Локальный предпросмотр...")
                        time.sleep(0.35)
                        if state.gen_cancel_event.is_set():
                            raise GenerationCancelled("Генерация отменена")
                        pil_img = ComfyClient.generate_demo_image(
                            prompt=prompt,
                            aspect=aspect,
                            quality=quality,
                            ref_images=ref_images,
                            accent_hex=accent_hex,
                            backend_mode=backend_mode,
                        )
                        is_demo = True
                        assistant_text = (
                            "Локальный предпросмотр (локальный ComfyUI не запущен)"
                            if backend_mode == "local"
                            else "Локальный предпросмотр (сервер Kaggle не подключён)"
                        )
                except GenerationCancelled:
                    with state.lock:
                        chat = state.chat_manager.get_chat(chat_id)
                        payload = {
                            "cancelled": True,
                            "chat": asdict(chat) if chat else None,
                            "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                            "server_status": asdict(state.server_status),
                        }
                    self._send_json(200, payload)
                    return
                except ComfyError as exc:
                    err_text = f"Ошибка генерации: {exc}"
                    with state.lock:
                        if exc.is_connection_error:
                            state.server_status = ServerStatus(
                                online=False, error=str(exc)
                            )
                        chat = state.chat_manager.get_chat(chat_id)
                        if chat:
                            state.chat_manager.add_message(
                                chat_id=chat.id,
                                role="assistant",
                                text=err_text,
                                aspect=aspect,
                                quality=quality,
                                is_demo=False,
                            )
                        payload = {
                            "error": str(exc),
                            "chat": asdict(chat) if chat else None,
                            "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                            "server_status": asdict(state.server_status),
                        }
                    self._send_json(502, payload)
                    return
                except Exception as exc:
                    err_text = f"Ошибка генерации: {exc}"
                    with state.lock:
                        chat = state.chat_manager.get_chat(chat_id)
                        if chat:
                            state.chat_manager.add_message(
                                chat_id=chat.id,
                                role="assistant",
                                text=err_text,
                                aspect=aspect,
                                quality=quality,
                                is_demo=False,
                            )
                        payload = {
                            "error": str(exc),
                            "chat": asdict(chat) if chat else None,
                            "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                            "server_status": asdict(state.server_status),
                        }
                    self._send_json(500, payload)
                    return
                finally:
                    with state.lock:
                        state.gen_active = False
                        state.gen_chat_id = None
                        state.gen_prompt_id = None
                        state.gen_stage = ""
                        state.gen_percent = 0
                        state.gen_eta_seconds = None
                        state.gen_step = 0
                        state.gen_max_steps = 0
                        state.gen_preview_bytes = b""
                        state.gen_preview_seq = 0
                        state.gen_cancel_event.clear()

                with state.lock:
                    chat = state.chat_manager.get_chat(chat_id)
                    if not chat:
                        self._send_json(404, {"error": "Chat deleted"})
                        return
                    try:
                        if autosave:
                            saved_path = state.chat_manager.save_generated_image(
                                chat, pil_img
                            )
                        else:
                            tmp_dir = DATA_DIR / "tmp"
                            tmp_dir.mkdir(parents=True, exist_ok=True)
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                            saved_path = (
                                tmp_dir / f"{stamp}_{uuid.uuid4().hex[:6]}_preview.png"
                            )
                            pil_img.save(saved_path, format="PNG")
                    except OSError as exc:
                        err_text = f"Ошибка сохранения результата: {exc}"
                        state.chat_manager.add_message(
                            chat_id=chat.id,
                            role="assistant",
                            text=err_text,
                            aspect=aspect,
                            quality=quality,
                            is_demo=False,
                        )
                        self._send_json(
                            500,
                            {
                                "error": str(exc),
                                "chat": asdict(chat),
                                "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                                "server_status": asdict(state.server_status),
                            },
                        )
                        return

                    state.chat_manager.add_message(
                        chat_id=chat.id,
                        role="assistant",
                        text=assistant_text,
                        image_path=str(saved_path),
                        aspect=aspect,
                        quality=quality,
                        is_demo=is_demo,
                    )
                    result = {
                        "chat": asdict(chat),
                        "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                        "server_status": asdict(state.server_status),
                    }

                # Image is now safely persisted on local PC -> delete generated & ref files from remote server
                if remote_cleanup_info:
                    threading.Thread(
                        target=ComfyClient.cleanup_server_files,
                        kwargs=remote_cleanup_info,
                        daemon=True,
                    ).start()

                self._send_json(200, result)
                return

            if path == "/api/server/check":
                mode = str(data.get("mode", "")).strip()
                if mode == "local":
                    url = LOCAL_COMFY_URL
                else:
                    url = str(data.get("url", state.config.server_url)).strip()
                    with state.lock:
                        state.config.server_url = url
                        save_config(state.config)
                status = ComfyClient.check_server(url)
                with state.lock:
                    if (
                        (mode == "local" and state.config.backend_mode == "local")
                        or (mode != "local" and state.config.backend_mode == "server")
                    ):
                        state.server_status = status
                self._send_json(200, asdict(status))
                return

            if path == "/api/local/download/start":
                self._send_json(200, state.local_manager.start_or_resume())
                return

            if path == "/api/local/download/pause":
                self._send_json(200, state.local_manager.pause())
                return

            if path == "/api/local/download/stop":
                self._send_json(200, state.local_manager.stop())
                return

            if path == "/api/local/download/delete":
                file_id = data.get("file_id")
                self._send_json(
                    200,
                    state.local_manager.cancel_and_delete(
                        file_id=str(file_id) if file_id else None
                    ),
                )
                return

            if path == "/api/local/download/prune":
                self._send_json(200, state.local_manager.delete_unused_assets())
                return

            if path == "/api/local/tier":
                new_tier = clamp_local_tier(data.get("tier", state.config.local_tier))
                with state.lock:
                    local_st = state.local_manager.set_tier(new_tier)
                    save_config(state.config)
                    cfg_dict = asdict(state.config)
                self._send_json(200, {"config": cfg_dict, "local_status": local_st})
                return

            if path == "/api/local/pick-folder":
                folder = state.call_native("pick_folder", state.config.local_dir)
                if folder:
                    with state.lock:
                        state.local_manager.pause()
                        state.config.local_dir = folder
                        save_config(state.config)
                self._send_json(200, state.local_manager.get_status())
                return

            if path == "/api/local/set-folder":
                raw_folder = str(data.get("path", "")).strip()
                if not raw_folder:
                    self._send_json(400, {"error": "Путь к папке не указан"})
                    return
                try:
                    resolved = str(Path(raw_folder).expanduser())
                except Exception as exc:
                    self._send_json(400, {"error": f"Некорректный путь: {exc}"})
                    return
                with state.lock:
                    state.local_manager.pause()
                    state.config.local_dir = resolved
                    save_config(state.config)
                self._send_json(200, state.local_manager.get_status())
                return

            if path == "/api/local/open-folder":
                with state.lock:
                    root = Path(state.config.local_dir)
                ok, err = _open_folder_in_os(root)
                self._send_json(200, {"ok": ok, **({"error": err} if err else {})})
                return

            if path == "/api/updater/check":
                auto_dl = bool(data.get("auto_download", False))
                st = state.update_manager.check_for_updates(auto_download=auto_dl)
                self._send_json(200, st)
                return

            if path == "/api/updater/download":
                self._send_json(200, state.update_manager.start_download())
                return

            if path == "/api/updater/apply":
                ok, err = state.update_manager.apply_and_restart()
                if ok:
                    self._send_json(200, {"ok": True})
                else:
                    self._send_json(400, {"ok": False, "error": err})
                return

            if path == "/api/local/copy-script":
                with state.lock:
                    script = build_local_setup_script(
                        state.config.local_dir, tier=state.config.local_tier
                    )
                ok = bool(state.call_native("copy_script", script))
                self._send_json(200, {"ok": ok})
                return

            if path == "/api/settings":
                with state.lock:
                    if "autosave" in data:
                        state.config.autosave = bool(data["autosave"])
                    if "smart_web_refs" in data:
                        state.config.smart_web_refs = bool(data["smart_web_refs"])
                    if "accent" in data and data["accent"] in VALID_ACCENTS:
                        state.config.accent = str(data["accent"])
                    if (
                        "default_aspect" in data
                        and str(data["default_aspect"]) in VALID_ASPECTS
                    ):
                        state.config.default_aspect = str(data["default_aspect"])
                    if (
                        "default_quality" in data
                        and str(data["default_quality"]) in VALID_QUALITIES
                    ):
                        state.config.default_quality = str(data["default_quality"])
                    if "server_url" in data:
                        new_url = str(data["server_url"]).strip()
                        if new_url != state.config.server_url:
                            state.config.server_url = new_url
                            if state.config.backend_mode == "server":
                                state.server_status = ServerStatus(online=False)
                    if (
                        "backend_mode" in data
                        and str(data["backend_mode"]) in VALID_BACKEND_MODES
                    ):
                        new_mode = str(data["backend_mode"])
                        if new_mode != state.config.backend_mode:
                            state.config.backend_mode = new_mode
                            state.server_status = ServerStatus(online=False)
                    if "local_tier" in data:
                        state.local_manager.set_tier(clamp_local_tier(data["local_tier"]))
                    save_config(state.config)
                    cfg_dict = asdict(state.config)
                self._send_json(200, {"config": cfg_dict})
                return

            if path == "/api/history/clear":
                with state.lock:
                    if state.gen_active:
                        state.gen_cancel_event.set()
                    state.chat_manager.clear_history()
                self._send_json(200, state.snapshot())
                return

            if path == "/api/native/pick-photos":
                paths = state.call_native("pick_photos") or []
                self._send_json(200, {"paths": paths})
                return

            if path == "/api/native/pick-folder":
                folder = state.call_native("pick_folder", state.config.results_dir)
                if folder:
                    with state.lock:
                        state.config.results_dir = folder
                        save_config(state.config)
                self._send_json(200, {"path": state.config.results_dir})
                return

            if path == "/api/native/open-folder":
                with state.lock:
                    root = state.chat_manager.get_results_root()
                ok, err = _open_folder_in_os(root)
                self._send_json(200, {"ok": ok, **({"error": err} if err else {})})
                return

            if path == "/api/native/download-image":
                src = str(data.get("path", ""))
                saved = bool(state.call_native("download_image", src))
                self._send_json(200, {"saved": saved})
                return

            if path == "/api/native/copy-script":
                ok = bool(state.call_native("copy_script", KAGGLE_SCRIPT_PLACEHOLDER))
                self._send_json(200, {"ok": ok})
                return

            if path == "/api/native/copy-text":
                text = str(data.get("text", ""))
                ok = bool(state.call_native("copy_script", text))
                self._send_json(200, {"ok": ok})
                return

            if path == "/api/native/copy-image":
                src = str(data.get("path", ""))
                ok = bool(state.call_native("copy_image", src))
                self._send_json(200, {"ok": ok})
                return

            if path == "/api/native/paste-image":
                data_url = str(data.get("data_url", ""))
                if "," in data_url:
                    _, b64 = data_url.split(",", 1)
                else:
                    b64 = data_url
                if not b64:
                    self._send_json(400, {"error": "Empty image data"})
                    return
                try:
                    raw = base64.b64decode(b64, validate=False)
                    with Image.open(BytesIO(raw)) as img:
                        rgb = img.convert("RGB")
                        pasted_dir = DATA_DIR / "pasted"
                        pasted_dir.mkdir(parents=True, exist_ok=True)
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
                        out_path = pasted_dir / f"paste_{stamp}_{uuid.uuid4().hex[:6]}.png"
                        rgb.save(out_path, format="PNG")
                    self._send_json(200, {"path": str(out_path)})
                except (ValueError, UnidentifiedImageError, OSError) as exc:
                    self._send_json(400, {"error": f"Некорректное изображение: {exc}"})
                return

            if path == "/api/native/paste-clipboard-image":
                paths = state.call_native("paste_clipboard_image") or []
                self._send_json(200, {"paths": paths})
                return

            if path.startswith("/api/window/"):
                action = path.removeprefix("/api/window/")
                state.call_native(f"window_{action}")
                self._send_json(200, {"ok": True})
                return

            self._send_json(404, {"error": "Not found"})

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path.startswith("/api/chats/") and "/messages/" in path:
                rest = path.removeprefix("/api/chats/")
                chat_id, _, msg_id = rest.partition("/messages/")
                chat_id = urllib.parse.unquote(chat_id)
                msg_id = urllib.parse.unquote(msg_id)
                with state.lock:
                    chat = state.chat_manager.delete_message(chat_id, msg_id)
                    if not chat:
                        self._send_json(404, {"error": "Chat not found"})
                        return
                    payload = {
                        "chat": asdict(chat),
                        "history_size_bytes": state.chat_manager.get_history_size_bytes(),
                    }
                self._send_json(200, payload)
                return
            if path.startswith("/api/chats/"):
                chat_id = urllib.parse.unquote(path.removeprefix("/api/chats/"))
                with state.lock:
                    if state.gen_active and state.gen_chat_id == chat_id:
                        state.gen_cancel_event.set()
                    active = state.chat_manager.delete_chat(chat_id)
                snap = state.snapshot()
                snap["active_chat_id"] = active.id
                self._send_json(200, snap)
                return
            self._send_json(404, {"error": "Not found"})

    return ViNuHandler


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ViNuAPIServer:
    """Runs the local HTTP server in a daemon thread."""

    def __init__(self, state: ViNuAppState) -> None:
        self.state = state
        self._httpd = _DaemonThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        self.port: int = self._httpd.server_address[1]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.state.gen_cancel_event.set()
        self.state.local_manager.pause()
        self._httpd.shutdown()
        self._httpd.server_close()
