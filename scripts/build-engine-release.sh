#!/usr/bin/env bash
#
# build-engine-release.sh — A6 (#30) one-command build + sign for the
# full YoozEngine.app variant (STT + LLM + VAD + Grammar + AppleSTT).
#
# Produces:   dist/YoozEngine.app   (== `Yooz Engine.app`)
# Scheme:     YoozEngine            (defined in project.yml)
# Config:     Debug by default (see #38); override with YOOZ_ENGINE_CONFIG

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_TAG="build-engine-release"
SCHEME="YoozEngine"
CONFIG_VAR="YOOZ_ENGINE_CONFIG"
APP_NAME="Yooz Engine.app"
BIN_NAME="Yooz Engine"
DIST_APP_NAME="YoozEngine.app"
DERIVED_DATA_NAME="DerivedData-Engine"
BUILD_LOG_NAME="engine-release-build.log"
VARIANT_ENTITLEMENTS="YoozEngine/YoozEngine.entitlements"
NEXT_STEPS="$(cat <<EOF
Next steps:
  - Smoke-launch:   "$ROOT/dist/YoozEngine.app/Contents/MacOS/Yooz Engine" &
                    curl http://127.0.0.1:19920/v1/health
  - Zip:            ditto -c -k --keepParent "$ROOT/dist/YoozEngine.app" dist/YoozEngine.app.zip
EOF
)"

# shellcheck source=scripts/lib/build-variant.sh
source "$(dirname "$0")/lib/build-variant.sh"
run_variant_build
