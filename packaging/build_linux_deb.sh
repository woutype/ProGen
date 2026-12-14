#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-1.0.0}"
ARCH="amd64"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist/ProGen"
OUT_DIR="$ROOT_DIR/release"
STAGE_DIR="$ROOT_DIR/build/deb_stage"

if [ ! -d "$DIST_DIR" ]; then
  echo "Error: $DIST_DIR not found. Run PyInstaller first." >&2
  exit 1
fi

rm -rf "$STAGE_DIR"
mkdir -p \
  "$OUT_DIR" \
  "$STAGE_DIR/DEBIAN" \
  "$STAGE_DIR/opt/progen" \
  "$STAGE_DIR/usr/bin" \
  "$STAGE_DIR/usr/share/applications" \
  "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps" \
  "$STAGE_DIR/usr/share/icons/hicolor/512x512/apps"

cp -a "$DIST_DIR/." "$STAGE_DIR/opt/progen/"
cp "$ROOT_DIR/vinu/web/icon.svg" "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/progen.svg"
cp "$ROOT_DIR/vinu/web/icon.png" "$STAGE_DIR/usr/share/icons/hicolor/512x512/apps/progen.png"

cat > "$STAGE_DIR/usr/bin/progen" << 'EOF'
#!/usr/bin/env bash
exec /opt/progen/ProGen "$@"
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
Depends: libgtk-3-0, libwebkit2gtk-4.1-0, gir1.2-gtk-3.0, gir1.2-webkit2-4.1
Description: ProGen (Generation Pro) AI image generation desktop client
 Cross-platform desktop client for ComfyUI supporting Kaggle GPU (<=19GB)
 and 5-tier local generation (SD 1.5, SDXL, FLUX.1-dev) with live progress.
EOF

dpkg-deb --build --root-owner-group "$STAGE_DIR" "$OUT_DIR/ProGen-Installer-Linux-x64.deb"
echo "Built: $OUT_DIR/ProGen-Installer-Linux-x64.deb"
