#!/usr/bin/env bash
#
# build-engine-llm.sh — one-command build + sign for the YoozEngineLLM
# variant (LLM generation/classification only, no speech stack).
#
# Produces:   dist/YoozEngineLLM.app   (== `Yooz Engine (LLM).app`)
# Scheme:     YoozEngineLLM            (defined in project.yml)
# Config:     Debug by default (see #38); override with YOOZ_ENGINE_CONFIG

set -euo pipefail

LOG_TAG="build-engine-llm"
SCHEME="YoozEngineLLM"
CONFIG_VAR="YOOZ_ENGINE_CONFIG"
APP_NAME="Yooz Engine (LLM).app"
BIN_NAME="Yooz Engine (LLM)"
DIST_APP_NAME="YoozEngineLLM.app"
DERIVED_DATA_NAME="DerivedData-EngineLLM"
BUILD_LOG_NAME="engine-llm-build.log"
VARIANT_ENTITLEMENTS="YoozEngine/YoozEngineLLM.entitlements"

# shellcheck source=scripts/lib/build-variant.sh
source "$(dirname "$0")/lib/build-variant.sh"
run_variant_build
