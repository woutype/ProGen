"""Cross-platform entrypoint for the ProGen desktop application (Linux GTK3 + Windows WebView2)."""

import sys
import time
import webbrowser

from vinu.api import ViNuAPIServer, ViNuAppState
from vinu.config import load_config
from vinu.storage import ChatManager


def _run_gtk(url: str, state: ViNuAppState) -> bool:
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk  # noqa: E402
        from vinu.window import ViNuWindow
    except Exception:
        return False

    _window = ViNuWindow(url, state)
    Gtk.main()
    return True


def _run_webview(url: str, state: ViNuAppState) -> bool:
    try:
        import webview  # noqa: F401
        from vinu.window_win import run_webview_window
    except Exception:
        return False

    run_webview_window(url, state)
    return True


def main() -> int:
    config = load_config()
    chat_manager = ChatManager(config)
    state = ViNuAppState(config, chat_manager)

    server = ViNuAPIServer(state)
    server.start()

    try:
        launched = False
        if sys.platform == "win32":
            launched = _run_webview(server.base_url, state)
        else:
            launched = _run_gtk(server.base_url, state) or _run_webview(server.base_url, state)

        if not launched:
            print(f"ProGen UI запущен в браузере: {server.base_url}")
            webbrowser.open(server.base_url)
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
