#!/usr/bin/env bash
#
# scripts/lib/build-variant.sh — Shared build, stage, codesign, and verify
# pipeline sourced by the four thin variant wrapper scripts:
#   - scripts/build-engine-release.sh
#   - scripts/build-engine-lite.sh
#   - scripts/build-engine-llm.sh
#   - scripts/build-whisper-helper.sh
#
# Expected caller variables (set before calling `run_variant_build`):
#   LOG_TAG               e.g. "build-engine-lite"
#   SCHEME                Xcode scheme name (defined in project.yml)
#   CONFIG_VAR            Env var name for Debug/Release override
#   APP_NAME              Built .app bundle name in DerivedData
#   BIN_NAME              Executable name inside Contents/MacOS/
#   DIST_APP_NAME         Output .app name inside dist/
#   DERIVED_DATA_NAME     Subdir name inside .build/
#   BUILD_LOG_NAME        Log filename inside .build/
#   VARIANT_ENTITLEMENTS  Preferred entitlements path relative to repo root
# Optional:
#   CHECK_RELOCATABLE_RPATH  "1" to warn on absolute LC_RPATH entries (default "0")
#   NEXT_STEPS               Optional multiline summary footer

run_variant_build() {
    set -euo pipefail

    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    cd "$root"

    local project="YoozEngine.xcodeproj"
    local config="${!CONFIG_VAR:-Debug}"
    local dist_dir="$root/dist"
    local dist_app="$dist_dir/$DIST_APP_NAME"
    local derived_data="$root/.build/$DERIVED_DATA_NAME"
    local build_log="$root/.build/$BUILD_LOG_NAME"
    local identity="${YOOZ_SIGNING_IDENTITY:-}"
    local entitlements="$root/$VARIANT_ENTITLEMENTS"
    [[ -f "$entitlements" ]] || entitlements="$root/YoozEngine/YoozEngine.entitlements"

    log() { printf "[%s] %s\n" "$LOG_TAG" "$*"; }
    fail() { printf "[%s] ERROR: %s\n" "$LOG_TAG" "$*" >&2; exit 1; }

    # -------------------------------------------------------------------------
    # 0. Config warning
    # -------------------------------------------------------------------------
    if [[ "$config" == "Debug" ]]; then
        log "WARNING: building with CONFIG=Debug (see #38 workaround)."
        log "         Debug binaries carry -Onone, debug symbols, and -enable-testing."
        log "         Do NOT ship this to users; override once #38 lands with:"
        log "         export $CONFIG_VAR=Release"
    fi

    # -------------------------------------------------------------------------
    # 1. Preflight
    # -------------------------------------------------------------------------
    command -v xcodegen >/dev/null 2>&1 || fail "xcodegen not on PATH (brew install xcodegen)"
    command -v xcodebuild >/dev/null 2>&1 || fail "xcodebuild not found; install Xcode CLTs"
    command -v codesign >/dev/null 2>&1 || fail "codesign missing from system"

    mkdir -p "$root/.build" "$dist_dir"

    [[ -f "$entitlements" ]] || fail "entitlements file missing: $entitlements"

    if [[ -z "$identity" ]]; then
        local identity_line
        identity_line="$(security find-identity -v -p codesigning 2>/dev/null \
            | grep 'Developer ID Application' \
            | head -1 || true)"
        if [[ -n "$identity_line" ]]; then
            identity="$(printf '%s\n' "$identity_line" \
                | sed -E 's/^[[:space:]]*[0-9]+\)[[:space:]]+([A-F0-9]+).*/\1/')"
            log "Using Developer ID Application identity: $identity"
        else
            identity="-"
            log "WARNING: no Developer ID Application cert in keychain; ad-hoc signing."
            log "         Install a Developer ID cert to produce distributable artifacts."
        fi
    else
        log "Using pinned signing identity from \$YOOZ_SIGNING_IDENTITY: $identity"
    fi

    # -------------------------------------------------------------------------
    # 2. Clean slate (scoped; never rm outside dist/ or .build/)
    # -------------------------------------------------------------------------
    log "cleaning stale outputs"
    rm -rf "$dist_app" "$derived_data"
    : > "$build_log"

    # -------------------------------------------------------------------------
    # 3. Regenerate Xcode project (project.yml is the source of truth)
    # -------------------------------------------------------------------------
    log "xcodegen generate"
    xcodegen generate >>"$build_log" 2>&1 || { tail -40 "$build_log" >&2; fail "xcodegen failed"; }

    # -------------------------------------------------------------------------
    # 4. Build unsigned; re-sign explicitly below
    # -------------------------------------------------------------------------
    log "xcodebuild -scheme $SCHEME -configuration $config"
    xcodebuild \
        -project "$project" \
        -scheme "$SCHEME" \
        -configuration "$config" \
        -derivedDataPath "$derived_data" \
        -skipMacroValidation \
        CODE_SIGN_IDENTITY="" \
        CODE_SIGNING_REQUIRED=NO \
        CODE_SIGNING_ALLOWED=NO \
        build \
        >>"$build_log" 2>&1 || {
            tail -80 "$build_log" >&2
            fail "build failed; full log at $build_log"
        }

    local built_app="$derived_data/Build/Products/$config/$APP_NAME"
    [[ -d "$built_app" ]] || fail "built app not found at: $built_app"

    # -------------------------------------------------------------------------
    # 5. Stage + copy SPM PackageFrameworks that xcodebuild linked but did not embed
    # -------------------------------------------------------------------------
    log "staging -> $dist_app"
    rm -rf "$dist_app"
    cp -R "$built_app" "$dist_app"

    local pkg_frameworks_src="$derived_data/Build/Products/$config/PackageFrameworks"
    local dist_frameworks="$dist_app/Contents/Frameworks"
    if [[ -d "$pkg_frameworks_src" ]]; then
        log "copying PackageFrameworks -> Contents/Frameworks"
        mkdir -p "$dist_frameworks"
        local fw name
        for fw in "$pkg_frameworks_src"/*.framework; do
            [[ -d "$fw" ]] || continue
            name="$(basename "$fw")"
            [[ -d "$dist_frameworks/$name" ]] && continue
            log "  copy: $name"
            cp -R "$fw" "$dist_frameworks/"
        done
    fi

    # -------------------------------------------------------------------------
    # 6. Sign nested dylibs + frameworks (deepest-first), then outer .app
    # -------------------------------------------------------------------------
    log "entitlements: $entitlements"

    local sign_opts=(--force --timestamp --options runtime --sign "$identity")
    if [[ "$identity" == "-" ]]; then
        sign_opts=(--force --sign "$identity")
    fi

    log "signing nested frameworks + dylibs"
    local artifact
    while IFS= read -r -d '' artifact; do
        log "  sign: ${artifact#"$dist_app"/}"
        codesign "${sign_opts[@]}" "$artifact" \
            >>"$build_log" 2>&1 || {
                tail -40 "$build_log" >&2
                fail "codesign failed on $artifact"
            }
    done < <(find "$dist_app/Contents" \
        \( -name '*.dylib' -o -name '*.framework' -o -name '*.bundle' -o -name '*.xpc' \) \
        -print0 | sort -rz)

    log "signing outer .app with entitlements"
    codesign "${sign_opts[@]}" --entitlements "$entitlements" "$dist_app" \
        >>"$build_log" 2>&1 || {
            tail -40 "$build_log" >&2
            fail "codesign of outer bundle failed"
        }

    # -------------------------------------------------------------------------
    # 7. Verify
    # -------------------------------------------------------------------------
    log "codesign --verify --deep --strict"
    codesign --verify --deep --strict --verbose=2 "$dist_app" \
        >>"$build_log" 2>&1 || {
            tail -40 "$build_log" >&2
            fail "codesign verify failed"
        }
    codesign --display --verbose=2 "$dist_app" 2>&1 | tee -a "$build_log" \
        | grep -E '^(Identifier|Authority|TeamIdentifier|Signature|Sealed)' || true

    local bin="$dist_app/Contents/MacOS/$BIN_NAME"
    [[ -x "$bin" ]] || fail "main executable missing at $bin"

    if [[ "${CHECK_RELOCATABLE_RPATH:-0}" == "1" ]]; then
        if otool -l "$bin" 2>/dev/null | grep -A2 LC_RPATH | grep -E ' path (/|/Users/)' >/dev/null; then
            log "WARNING: executable contains absolute LC_RPATH entries — may break when embedded"
            otool -l "$bin" | grep -A2 LC_RPATH | grep -E ' path ' >&2 || true
        fi
    fi

    local hash
    hash="$(shasum -a 256 "$bin" | awk '{print $1}')"

    # -------------------------------------------------------------------------
    # 8. Summary
    # -------------------------------------------------------------------------
    cat <<EOF

[$LOG_TAG] DONE
  bundle:      $dist_app
  identity:    $identity
  config:      $config
  binary sha:  $hash
  log:         $build_log
EOF

    if [[ -n "${NEXT_STEPS:-}" ]]; then
        printf '\n%s\n' "$NEXT_STEPS"
    fi
}
