#!/bin/bash
# Prepare a headless grammar client around a built YoozEngineXPCHarness.app.
# Usage: bash Tests/GrammarXPCProbe/prepare.sh <built harness.app> <scratch directory>
# Run swift test --filter GrammarModuleTests with YOOZ_GRAMMAR_XPC_PROBE set
# to the printed executable path and the Metal GPU lock held. The packaged
# service can warm up Parakeet on launch even for grammar-only requests.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <built YoozEngineXPCHarness.app> <scratch directory>" >&2
    exit 1
fi

source_dir=$(cd "$(dirname "$0")" && pwd)
harness=$(cd "$1" && pwd)
products=$(dirname "$harness")
scratch=$(cd "$2" && pwd)
probe_dir=$(mktemp -d "$scratch/g1-xpc.XXXXXX")
app="$probe_dir/GrammarXPCProbe.app"
executable="$app/Contents/MacOS/GrammarXPCProbe"

# Retain the built service and its signature, along with the SDK frameworks.
ditto "$harness" "$app"
rm "$app/Contents/MacOS/YoozEngineXPCHarness"
/usr/libexec/PlistBuddy -c 'Set :CFBundleExecutable GrammarXPCProbe' "$app/Contents/Info.plist"
/usr/libexec/PlistBuddy -c 'Set :CFBundleIdentifier live.yooz.engine.grammar-parity' "$app/Contents/Info.plist"
xcrun swiftc -parse-as-library -F "$products" -framework YoozEngineClient -framework YoozEngineWire \
    -Xlinker -rpath -Xlinker @executable_path/../Frameworks "$source_dir/main.swift" -o "$executable"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
printf '%s\n' "$executable"
