#!/usr/bin/env bash
set -euo pipefail

BLENDER_VERSION="5.0.1"
BLENDER_DIR="${HOME}/blender-${BLENDER_VERSION}-linux-x64"
BLENDER_TAR="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
BLENDER_URL="https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/${BLENDER_TAR}"

if [[ -x "${BLENDER_DIR}/blender" ]]; then
  echo "[ok] Blender ${BLENDER_VERSION} already installed at: ${BLENDER_DIR}"
  "${BLENDER_DIR}/blender" --version
  exit 0
fi

echo "Downloading Blender ${BLENDER_VERSION}..."
curl -fSL -o "/tmp/${BLENDER_TAR}" "${BLENDER_URL}"

echo "Extracting to ${BLENDER_DIR}..."
tar -xJf "/tmp/${BLENDER_TAR}" -C "${HOME}"
rm -f "/tmp/${BLENDER_TAR}"

echo "[ok] Blender ${BLENDER_VERSION} installed at: ${BLENDER_DIR}"
"${BLENDER_DIR}/blender" --version
