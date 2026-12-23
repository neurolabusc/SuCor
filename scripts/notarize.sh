#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CODE_SIGN_SIGNATURE:?Set the Developer ID Application identity}"
: "${NOTARY_PROFILE:?Set the notarytool keychain profile}"
make release
mkdir -p dist
stage=$(mktemp -d)
trap 'rm -r "$stage"' EXIT
cp build/release/sucor LICENSE NOTICE.md "$stage/"
dmg=dist/sucor-macos-universal.dmg
codesign --force --timestamp --options runtime --sign "$CODE_SIGN_SIGNATURE" "$stage/sucor"
codesign --verify --strict "$stage/sucor"
hdiutil create -ov -volname SuCor -srcfolder "$stage" -format UDZO "$dmg"
codesign --timestamp --sign "$CODE_SIGN_SIGNATURE" "$dmg"
xcrun notarytool submit "$dmg" --keychain-profile "$NOTARY_PROFILE" --wait --output-format plist > build/notary.plist
plutil -p build/notary.plist
test "$(plutil -extract status raw build/notary.plist)" = Accepted
xcrun stapler staple "$dmg"
xcrun stapler validate "$dmg"
