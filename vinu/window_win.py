"""Cross-platform pywebview desktop window for ProGen (primary Windows WebView2 backend)."""

from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from PIL import Image

from vinu.api import ALLOWED_IMAGE_EXTS, ViNuAppState
from vinu.config import DATA_DIR, RESOURCE_ROOT


def _save_image_to(src: Path, dest_str: str) -> bool:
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


def _copy_text_os(text: str) -> bool:
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                input=text,
                text=True,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return True
        except Exception:
            return False
    return False


def _copy_image_os(src_path: str) -> bool:
    src = Path(src_path)
    if not src_path or not src.is_file():
        return False
    if sys.platform == "win32":
        escaped = str(src).replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "Add-Type -AssemblyName System.Drawing; "
            f"$img = [System.Drawing.Image]::FromFile('{escaped}'); "
            "[System.Windows.Forms.Clipboard]::SetImage($img); "
            "$img.Dispose()"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps],
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return res.returncode == 0
        except Exception:
            return False
    return False


def _paste_clipboard_image_os() -> list[str]:
    try:
        from PIL import ImageGrab

        data = ImageGrab.grabclipboard()
        if isinstance(data, list):
            return [
                str(p)
                for p in data
                if Path(p).is_file() and Path(p).suffix.lower() in ALLOWED_IMAGE_EXTS
            ][:4]
        if isinstance(data, Image.Image):
            pasted_dir = DATA_DIR / "pasted"
            pasted_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            out_path = pasted_dir / f"paste_{stamp}_{uuid.uuid4().hex[:6]}.png"
            data.convert("RGB").save(out_path, format="PNG")
            return [str(out_path)]
    except Exception:
        pass
    return []


def run_webview_window(url: str, state: ViNuAppState) -> None:
    """Launch ProGen inside a native pywebview window (Edge WebView2 on Windows)."""
    import webview  # type: ignore[import-not-found]

    win_box: dict[str, object] = {"window": None, "maximized": False}

    def pick_photos() -> list[str]:
        win = win_box.get("window")
        if win is not None:
            try:
                res = win.create_file_dialog(  # type: ignore[attr-defined]
                    webview.OPEN_DIALOG,
                    allow_multiple=True,
                    file_types=("Изображения (*.png;*.jpg;*.jpeg;*.webp)",),
                )
                return list(res) if res else []
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            paths = filedialog.askopenfilenames(
                title="Выбрать фото-референсы",
                filetypes=[("Изображения", "*.png *.jpg *.jpeg *.webp")],
            )
            root.destroy()
            return list(paths) if paths else []
        except Exception:
            return []

    def pick_folder(current_dir: str = "") -> str | None:
        win = win_box.get("window")
        init_dir = current_dir if current_dir and Path(current_dir).exists() else str(Path.home())
        if win is not None:
            try:
                res = win.create_file_dialog(  # type: ignore[attr-defined]
                    webview.FOLDER_DIALOG,
                    directory=init_dir,
                )
                if res and len(res) > 0:
                    return str(res[0])
                return None
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            folder = filedialog.askdirectory(
                title="Выбрать папку",
                initialdir=init_dir,
            )
            root.destroy()
            return str(folder) if folder else None
        except Exception:
            return None

    def download_image(src_path: str) -> bool:
        src = Path(src_path)
        if not src_path or not src.is_file():
            return False
        win = win_box.get("window")
        if win is not None:
            try:
                res = win.create_file_dialog(  # type: ignore[attr-defined]
                    webview.SAVE_DIALOG,
                    save_filename=src.name,
                    file_types=("PNG (*.png)", "JPEG (*.jpg;*.jpeg)", "WebP (*.webp)"),
                )
                dest = res[0] if isinstance(res, (list, tuple)) and res else res
                if dest:
                    return _save_image_to(src, str(dest))
                return False
            except Exception:
                pass
        return False

    def win_minimize() -> None:
        win = win_box.get("window")
        if win is not None:
            win.minimize()  # type: ignore[attr-defined]

    def win_maximize() -> None:
        win = win_box.get("window")
        if win is None:
            return
        if win_box["maximized"]:
            win.restore()  # type: ignore[attr-defined]
            win_box["maximized"] = False
        else:
            win.maximize()  # type: ignore[attr-defined]
            win_box["maximized"] = True
        try:
            flag = "true" if win_box["maximized"] else "false"
            win.evaluate_js(f"window.__setWindowMaximized && window.__setWindowMaximized({flag});")  # type: ignore[attr-defined]
        except Exception:
            pass

    def win_close() -> None:
        win = win_box.get("window")
        if win is not None:
            win.destroy()  # type: ignore[attr-defined]

    state.register_native("pick_photos", pick_photos)
    state.register_native("pick_folder", pick_folder)
    state.register_native("download_image", download_image)
    state.register_native("copy_script", _copy_text_os)
    state.register_native("copy_image", _copy_image_os)
    state.register_native("paste_clipboard_image", _paste_clipboard_image_os)
    state.register_native("window_minimize", win_minimize)
    state.register_native("window_maximize", win_maximize)
    state.register_native("window_close", win_close)

    icon_path = RESOURCE_ROOT / "vinu" / "web" / "icon.ico"
    win_kwargs: dict[str, object] = {
        "title": "ProGen",
        "url": url,
        "width": 1220,
        "height": 780,
        "min_size": (680, 500),
        "resizable": True,
        "background_color": "#0d1117",
    }
    window = webview.create_window(**win_kwargs)
    win_box["window"] = window

    start_kwargs: dict[str, object] = {}
    if icon_path.is_file():
        start_kwargs["icon"] = str(icon_path)
    webview.start(**start_kwargs)
