# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for ProGen (Windows WebView2 + Linux GTK3/WebKit2)."""

from pathlib import Path
import sys

ROOT = Path(SPECPATH).resolve().parent
WEB_DIR = ROOT / "vinu" / "web"

datas = [
    (str(WEB_DIR), "vinu/web"),
]

hiddenimports = [
    "vinu",
    "vinu.api",
    "vinu.client",
    "vinu.config",
    "vinu.local_manager",
    "vinu.models",
    "vinu.smart_refs",
    "vinu.storage",
    "vinu.updater",
    "vinu.version",
]

if sys.platform == "win32":
    hiddenimports.extend(["vinu.window_win", "webview", "PIL.ImageGrab"])
    icon_file = str(WEB_DIR / "icon.ico")
else:
    hiddenimports.extend(["vinu.window", "gi", "gi.repository.Gtk", "gi.repository.Gdk", "gi.repository.GdkPixbuf", "gi.repository.GLib", "gi.repository.WebKit2"])
    icon_file = str(WEB_DIR / "icon.png")

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "unittest", "matplotlib", "scipy", "numpy"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ProGen",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ProGen",
)
