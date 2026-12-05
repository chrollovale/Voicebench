#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_PROJECT="${PROJECT_ROOT}/app"
APP_BUNDLE="${VOICEBENCH_APP_BUNDLE:-${PROJECT_ROOT}/dist/Voicebench.app}"

PATH="${HOME}/.cargo/bin:${PATH}"
export PATH

cargo build --release --manifest-path "${APP_PROJECT}/Cargo.toml"
mkdir -p "${APP_BUNDLE}/Contents/MacOS"
cp "${APP_PROJECT}/target/release/voicebench-macos" "${APP_BUNDLE}/Contents/MacOS/Voicebench"
cp "${APP_PROJECT}/Info.plist" "${APP_BUNDLE}/Contents/Info.plist"
chmod 755 "${APP_BUNDLE}/Contents/MacOS/Voicebench"
codesign --force --deep --sign - "${APP_BUNDLE}"

printf 'Packaged %s\n' "${APP_BUNDLE}"
