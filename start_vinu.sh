#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

mkdir -p "$APP_DIR/data"
LOG_FILE="$APP_DIR/data/launch.log"

show_error() {
    local msg="$1"
    if command -v kdialog >/dev/null 2>&1; then
        kdialog --title "ProGen — Ошибка запуска" --error "$msg"
    elif command -v zenity >/dev/null 2>&1; then
        zenity --error --title="ProGen — Ошибка запуска" --text="$msg"
    elif command -v notify-send >/dev/null 2>&1; then
        notify-send "ProGen — Ошибка запуска" "$msg"
    else
        printf '%s\n' "$msg" >&2
    fi
}

PYTHON_BIN=""
for candidate in "$APP_DIR/.venv/bin/python" "$APP_DIR/venv/bin/python" "$(command -v python3 || true)" "$(command -v python || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
        PYTHON_BIN="$candidate"
        break
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    show_error "Python 3 не найден. Установи python3 и попробуй снова."
    exit 1
fi

{
    echo "=== ProGen launch: $(date -Iseconds) ==="
    echo "Python: $PYTHON_BIN"
} > "$LOG_FILE"

if ! "$PYTHON_BIN" "$APP_DIR/main.py" >> "$LOG_FILE" 2>&1; then
    ERR_TAIL="$(tail -n 15 "$LOG_FILE" 2>/dev/null || true)"
    show_error "ProGen завершился с ошибкой. Подробности в data/launch.log:\n\n$ERR_TAIL"
    exit 1
fi
