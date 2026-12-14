"""Frameless GTK3 + WebKit2 desktop window for ViNu."""

from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any, Callable
import urllib.parse
import uuid

os.environ.setdefault("GTK_USE_PORTAL", "1")

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
gi.require_version("WebKit2", "4.1")

from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, WebKit2  # noqa: E402
from PIL import Image

from vinu.api import ALLOWED_IMAGE_EXTS, ViNuAppState
from vinu.config import DATA_DIR, RESOURCE_ROOT


def _save_image_to(src: Path, dest_str: str) -> bool:
    """Copy or convert image to the chosen destination path."""
    dest = Path(dest_str)
    try:
        if src.resolve() == dest.resolve():
            return True
    except OSError:
        pass
    ext = dest.suffix.lower()
    if ext in {".jpg", ".jpeg", ".webp"} and ext != src.suffix.lower():
        try:
            with Image.open(src) as img:
                rgb = img.convert("RGB")
                fmt = "WEBP" if ext == ".webp" else "JPEG"
                rgb.save(dest, format=fmt, quality=95)
            return True
        except OSError:
            return False
    try:
        shutil.copy2(src, dest)
        return True
    except shutil.SameFileError:
        return True
    except OSError:
        return False


class ViNuWindow(Gtk.Window):
    """Native frameless RGBA window hosting the modern WebKit2 UI."""

    DEFAULT_WIDTH = 1220
    DEFAULT_HEIGHT = 780
    MIN_WIDTH = 680
    MIN_HEIGHT = 500
    RESIZE_EDGE = 6
    RESIZE_CORNER = 14

    def __init__(self, url: str, state: ViNuAppState) -> None:
        super().__init__(title="ProGen")
        self.state = state
        self.state.frameless = True
        self._closed = False

        icon_dir = RESOURCE_ROOT / "vinu" / "web"
        for icon_name in ("icon.png", "icon.svg"):
            icon_path = icon_dir / icon_name
            if icon_path.is_file():
                try:
                    self.set_icon_from_file(str(icon_path))
                    break
                except Exception:
                    continue

        empty_tb = Gtk.Box()
        empty_tb.set_size_request(0, 0)
        self.set_titlebar(empty_tb)
        self.set_decorated(False)
        self.set_resizable(True)

        geom = Gdk.Geometry()
        geom.min_width = self.MIN_WIDTH
        geom.min_height = self.MIN_HEIGHT
        self.set_geometry_hints(None, geom, Gdk.WindowHints.MIN_SIZE)
        self.set_size_request(self.MIN_WIDTH, self.MIN_HEIGHT)

        default_w, default_h = self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT
        display = Gdk.Display.get_default()
        if display is not None:
            monitor = display.get_primary_monitor() or display.get_monitor(0)
            if monitor is not None:
                work = monitor.get_workarea()
                default_w = max(self.MIN_WIDTH, min(default_w, work.width - 40))
                default_h = max(self.MIN_HEIGHT, min(default_h, work.height - 40))
        self.set_default_size(default_w, default_h)
        self.set_position(Gtk.WindowPosition.CENTER)

        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual is not None and screen.is_composited():
            self.set_visual(visual)
            self.set_app_paintable(True)

        self.webview = WebKit2.WebView()
        self.webview.set_background_color(Gdk.RGBA(0, 0, 0, 0))
        settings = self.webview.get_settings()
        settings.set_enable_developer_extras(False)
        settings.set_enable_smooth_scrolling(True)

        # Keep native right-click menu on editable inputs/textareas, disable elsewhere
        self.webview.connect("context-menu", self._on_context_menu)
        self.webview.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
        self.webview.connect("button-press-event", self._on_webview_button_press)

        self.add(self.webview)
        self._register_native_callbacks()

        self.connect("window-state-event", self._on_window_state_event)
        self.connect("destroy", self._on_destroy)
        self.webview.load_uri(url)
        self.show_all()
        empty_tb.hide()

    def _detect_resize_edge(self, x: float, y: float) -> Gdk.WindowEdge | None:
        if self.is_maximized():
            return None
        alloc = self.webview.get_allocation()
        w, h = alloc.width, alloc.height
        if w <= 0 or h <= 0:
            return None

        e = self.RESIZE_EDGE
        c = self.RESIZE_CORNER

        if x < c and y < c:
            return Gdk.WindowEdge.NORTH_WEST
        if x >= w - c and y < c:
            return Gdk.WindowEdge.NORTH_EAST
        if x < c and y >= h - c:
            return Gdk.WindowEdge.SOUTH_WEST
        if x >= w - c and y >= h - c:
            return Gdk.WindowEdge.SOUTH_EAST
        if y < e:
            return Gdk.WindowEdge.NORTH
        if y >= h - e:
            return Gdk.WindowEdge.SOUTH
        if x < e:
            return Gdk.WindowEdge.WEST
        if x >= w - e:
            return Gdk.WindowEdge.EAST
        return None

    def _on_webview_button_press(
        self, _widget: Gtk.Widget, event: Gdk.EventButton
    ) -> bool:
        if event.type == Gdk.EventType.BUTTON_PRESS and event.button == 1:
            edge = self._detect_resize_edge(event.x, event.y)
            if edge is not None:
                self.begin_resize_drag(
                    edge,
                    event.button,
                    int(event.x_root),
                    int(event.y_root),
                    event.time,
                )
                return True
        return False

    def _on_context_menu(
        self,
        _webview: Any,
        _context_menu: Any,
        _event: Any,
        hit_test_result: Any,
    ) -> bool:
        try:
            if hit_test_result is not None and hit_test_result.context_is_editable():
                return False
        except Exception:
            pass
        return True

    def _on_destroy(self, *_args: Any) -> None:
        self._closed = True
        self.state.gen_cancel_event.set()
        Gtk.main_quit()

    def _on_window_state_event(self, _widget: Gtk.Widget, event: Gdk.EventWindowState) -> bool:
        is_max = bool(event.new_window_state & Gdk.WindowState.MAXIMIZED)
        js = f"window.__setWindowMaximized && window.__setWindowMaximized({'true' if is_max else 'false'});"
        self.webview.evaluate_javascript(js, -1, None, None, None, None, None)
        return False

    def _run_on_main(self, fn: Callable[[], Any]) -> Any:
        if self._closed:
            return None
        if threading.current_thread() is threading.main_thread():
            return fn()

        done = threading.Event()
        box: dict[str, Any] = {"value": None}

        def wrapper() -> bool:
            try:
                if not self._closed:
                    box["value"] = fn()
            finally:
                done.set()
            return False

        GLib.idle_add(wrapper)
        while not done.wait(timeout=0.25):
            if self._closed:
                return None
        return box["value"]

    def _register_native_callbacks(self) -> None:
        self.state.register_native("pick_photos", self._pick_photos)
        self.state.register_native("pick_folder", self._pick_folder)
        self.state.register_native("download_image", self._download_image)
        self.state.register_native(
            "copy_script",
            lambda txt: self._run_on_main(lambda: self._copy_text(txt)),
        )
        self.state.register_native(
            "copy_image",
            lambda src: bool(self._run_on_main(lambda: self._copy_image(src))),
        )
        self.state.register_native(
            "paste_clipboard_image",
            lambda: self._run_on_main(self._paste_clipboard_image) or [],
        )
        self.state.register_native(
            "window_minimize", lambda: GLib.idle_add(self.iconify)
        )
        self.state.register_native(
            "window_maximize", lambda: GLib.idle_add(self._toggle_maximize)
        )
        self.state.register_native(
            "window_close", lambda: GLib.idle_add(self.close)
        )
        self.state.register_native(
            "window_drag", lambda: GLib.idle_add(self._start_drag)
        )

    def _toggle_maximize(self) -> bool:
        if self.is_maximized():
            self.unmaximize()
        else:
            self.maximize()
        return False

    def _start_drag(self) -> bool:
        display = Gdk.Display.get_default()
        if display:
            seat = display.get_default_seat()
            if seat:
                pointer = seat.get_pointer()
                if pointer:
                    _, x, y = pointer.get_position()
                    self.begin_move_drag(1, int(x), int(y), Gdk.CURRENT_TIME)
        return False

    def _pick_photos(self) -> list[str]:
        if shutil.which("kdialog"):
            start_dir = str(Path.home() / "Pictures")
            if not Path(start_dir).exists():
                start_dir = str(Path.home())
            res = subprocess.run(
                [
                    "kdialog",
                    "--getopenfilename",
                    start_dir,
                    "Изображения (*.png *.jpg *.jpeg *.webp)",
                    "--multiple",
                    "--separate-output",
                    "--title",
                    "Выбрать фото-референсы",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return [
                    line.strip()
                    for line in res.stdout.splitlines()
                    if line.strip()
                ]
            return []

        return self._run_on_main(self._pick_photos_gtk)

    def _pick_photos_gtk(self) -> list[str]:
        dialog = Gtk.FileChooserNative.new(
            "Выбрать фото-референсы",
            self,
            Gtk.FileChooserAction.OPEN,
            "Выбрать",
            "Отмена",
        )
        dialog.set_select_multiple(True)

        flt = Gtk.FileFilter()
        flt.set_name("Изображения (PNG, JPG, WEBP)")
        for pattern in (
            "*.png",
            "*.jpg",
            "*.jpeg",
            "*.webp",
            "*.PNG",
            "*.JPG",
            "*.JPEG",
            "*.WEBP",
        ):
            flt.add_pattern(pattern)
        dialog.add_filter(flt)

        paths: list[str] = []
        if dialog.run() == Gtk.ResponseType.ACCEPT:
            paths = list(dialog.get_filenames())
        dialog.destroy()
        return paths

    def _pick_folder(self, current_dir: str) -> str | None:
        if shutil.which("kdialog"):
            start_dir = (
                current_dir
                if current_dir and Path(current_dir).exists()
                else str(Path.home())
            )
            res = subprocess.run(
                [
                    "kdialog",
                    "--getexistingdirectory",
                    start_dir,
                    "--title",
                    "Выбрать папку сохранения",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
            return None

        return self._run_on_main(lambda: self._pick_folder_gtk(current_dir))

    def _pick_folder_gtk(self, current_dir: str) -> str | None:
        dialog = Gtk.FileChooserNative.new(
            "Выбрать папку сохранения",
            self,
            Gtk.FileChooserAction.SELECT_FOLDER,
            "Выбрать",
            "Отмена",
        )
        if current_dir and Path(current_dir).exists():
            dialog.set_current_folder(current_dir)

        selected: str | None = None
        if dialog.run() == Gtk.ResponseType.ACCEPT:
            selected = dialog.get_filename()
        dialog.destroy()
        return selected

    def _download_image(self, src_path: str) -> bool:
        src = Path(src_path)
        if not src_path or not src.exists():
            return False

        if shutil.which("kdialog"):
            pics_dir = Path.home() / "Pictures"
            base_dir = pics_dir if pics_dir.exists() else Path.home()
            default_dest = str(base_dir / src.name)
            res = subprocess.run(
                [
                    "kdialog",
                    "--getsavefilename",
                    default_dest,
                    "Изображения (*.png *.jpg *.jpeg)",
                    "--title",
                    "Сохранить изображение",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return _save_image_to(src, res.stdout.strip())
            return False

        return bool(self._run_on_main(lambda: self._download_image_gtk(src)))

    def _download_image_gtk(self, src: Path) -> bool:
        dialog = Gtk.FileChooserNative.new(
            "Сохранить изображение",
            self,
            Gtk.FileChooserAction.SAVE,
            "Сохранить",
            "Отмена",
        )
        dialog.set_do_overwrite_confirmation(True)
        dialog.set_current_name(src.name)

        saved = False
        if dialog.run() == Gtk.ResponseType.ACCEPT:
            dest = dialog.get_filename()
            if dest:
                saved = _save_image_to(src, dest)
        dialog.destroy()
        return saved

    def _copy_text(self, text: str) -> bool:
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clipboard.set_text(text, -1)
        clipboard.store()
        return True

    def _copy_image(self, src_path: str) -> bool:
        src = Path(src_path)
        if not src_path or not src.is_file():
            return False
        try:
            pixbuf = GdkPixbuf.Pixbuf.new_from_file(str(src))
            clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
            clipboard.set_image(pixbuf)
            clipboard.store()
            return True
        except Exception:
            return False

    def _paste_clipboard_image(self) -> list[str]:
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)

        # 1. Check copied image file URIs (e.g. Ctrl+C on a file in Dolphin/Nautilus)
        try:
            uris = clipboard.wait_for_uris() or []
        except Exception:
            uris = []
        file_paths: list[str] = []
        for uri in uris:
            parsed = urllib.parse.urlparse(uri)
            if parsed.scheme == "file":
                local_path = Path(urllib.parse.unquote(parsed.path))
                if (
                    local_path.is_file()
                    and local_path.suffix.lower() in ALLOWED_IMAGE_EXTS
                ):
                    file_paths.append(str(local_path))
        if file_paths:
            return file_paths[:4]

        # 2. Check raw image pixels in clipboard (e.g. screenshot or "Copy image" in browser)
        try:
            pixbuf = clipboard.wait_for_image()
        except Exception:
            pixbuf = None
        if pixbuf is not None:
            pasted_dir = DATA_DIR / "pasted"
            pasted_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            out_path = pasted_dir / f"paste_{stamp}_{uuid.uuid4().hex[:6]}.png"
            try:
                pixbuf.savev(str(out_path), "png", [], [])
                return [str(out_path)]
            except Exception:
                return []
        return []
