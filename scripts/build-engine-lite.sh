#!/usr/bin/env bash
#
# build-engine-lite.sh — A6 (#30) one-command build + sign for the
# YoozEngineLite variant (Apple STT only, no MLX runtime).
#
# Produces:   dist/YoozEngineLite.app   (== `Yooz Engine (Lite).app`)
# Scheme:     YoozEngineLite            (defined in project.yml)
# Config:     Debug by default (see #38); override with YOOZ_ENGINE_CONFIG

set -euo pipefail

LOG_TAG="build-engine-lite"
SCHEME="YoozEngineLite"
CONFIG_VAR="YOOZ_ENGINE_CONFIG"
APP_NAME="Yooz Engine (Lite).app"
BIN_NAME="Yooz Engine (Lite)"
DIST_APP_NAME="YoozEngineLite.app"
DERIVED_DATA_NAME="DerivedData-EngineLite"
BUILD_LOG_NAME="engine-lite-build.log"
VARIANT_ENTITLEMENTS="YoozEngine/YoozEngineLite.entitlements"

# shellcheck source=scripts/lib/build-variant.sh
source "$(dirname "$0")/lib/build-variant.sh"
run_variant_build
