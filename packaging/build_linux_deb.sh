#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-1.1.1}"
ARCH="all"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/release"
STAGE_DIR="$ROOT_DIR/build/deb_stage"

rm -rf "$STAGE_DIR"
mkdir -p \
  "$OUT_DIR" \
  "$STAGE_DIR/DEBIAN" \
  "$STAGE_DIR/opt/progen" \
  "$STAGE_DIR/usr/bin" \
  "$STAGE_DIR/usr/share/applications" \
  "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps" \
  "$STAGE_DIR/usr/share/icons/hicolor/512x512/apps"

# Ship pure Python app + web assets so .deb uses native system Python, PyGObject,
# GTK3 and WebKit2GTK on every Ubuntu/Debian version (no GLib/GLIBCXX ABI clashes).
cp "$ROOT_DIR/main.py" "$STAGE_DIR/opt/progen/main.py"
cp -a "$ROOT_DIR/vinu" "$STAGE_DIR/opt/progen/vinu"
find "$STAGE_DIR/opt/progen" -type d -name "__pycache__" -exec rm -rf {} +
find "$STAGE_DIR/opt/progen" -type f -name "*.pyc" -delete
touch "$STAGE_DIR/opt/progen/installed_deb.flag"

cp "$ROOT_DIR/vinu/web/icon.svg" "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/progen.svg"
cp "$ROOT_DIR/vinu/web/icon.png" "$STAGE_DIR/usr/share/icons/hicolor/512x512/apps/progen.png"

cat > "$STAGE_DIR/usr/bin/progen" << 'EOF'
#!/usr/bin/env bash
exec python3 /opt/progen/main.py "$@"
EOF
chmod 755 "$STAGE_DIR/usr/bin/progen"

cat > "$STAGE_DIR/usr/share/applications/progen.desktop" << 'EOF'
[Desktop Entry]
Type=Application
Version=1.0
Name=ProGen
Comment=Generation Pro — AI Image Generation Studio (ComfyUI)
Exec=/usr/bin/progen
Icon=progen
Terminal=false
Categories=Graphics;
StartupNotify=true
EOF

cat > "$STAGE_DIR/DEBIAN/control" << EOF
Package: progen
Version: ${VERSION}
Section: graphics
Priority: optional
Architecture: ${ARCH}
Maintainer: ProGen Maintainers <progen@users.noreply.github.com>
Depends: python3, python3-gi, python3-gi-cairo, python3-pil, libgtk-3-0, libwebkit2gtk-4.1-0, gir1.2-gtk-3.0, gir1.2-webkit2-4.1
Description: ProGen (Generation Pro) AI image generation desktop client
 Cross-platform desktop client for ComfyUI supporting Kaggle GPU (<=19GB)
 and 5-tier local generation (SD 1.5, SDXL, FLUX.1-dev) with live progress.
EOF

chmod 755 "$STAGE_DIR/DEBIAN"
dpkg-deb --build --root-owner-group "$STAGE_DIR" "$OUT_DIR/ProGen-Installer-Linux-x64.deb"
echo "Built: $OUT_DIR/ProGen-Installer-Linux-x64.deb"
