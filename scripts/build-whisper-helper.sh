#!/usr/bin/env bash
#
# build-whisper-helper.sh — A5 (#29) one-command build + sign for the
# YoozEngineWhisper helper variant.
#
# Produces:   dist/YoozEngineWhisper.app   (== `Yooz Engine (Whisper).app`)
# Scheme:     YoozEngineWhisper           (defined in project.yml)
# Config:     Debug by default (see #38); override with YOOZ_HELPER_CONFIG

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_TAG="build-whisper-helper"
SCHEME="YoozEngineWhisper"
CONFIG_VAR="YOOZ_HELPER_CONFIG"
APP_NAME="Yooz Engine (Whisper).app"
BIN_NAME="Yooz Engine (Whisper)"
DIST_APP_NAME="YoozEngineWhisper.app"
DERIVED_DATA_NAME="DerivedData-WhisperHelper"
BUILD_LOG_NAME="whisper-helper-build.log"
VARIANT_ENTITLEMENTS="YoozEngine/YoozEngineWhisper.entitlements"
CHECK_RELOCATABLE_RPATH=1
NEXT_STEPS="$(cat <<EOF
Next steps:
  - Verify anytime with:  scripts/verify-whisper-helper.sh
  - Smoke-launch:         "$ROOT/dist/YoozEngineWhisper.app/Contents/MacOS/Yooz Engine (Whisper)" &
                          curl http://127.0.0.1:19920/v1/health
  - Embed into Whisper:   cp -R "$ROOT/dist/YoozEngineWhisper.app" Yooz\\ Whisper.app/Contents/Helpers/
EOF
)"

# shellcheck source=scripts/lib/build-variant.sh
source "$(dirname "$0")/lib/build-variant.sh"
run_variant_build
