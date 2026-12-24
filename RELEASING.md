# Releases

Keep `SUCOR_VERSION` in `src/sucor.h` and the version in `package.json` identical. The workflow assumes `neurolabusc/SuCor`. Update the package repository URL and npm publisher if the destination changes.

1. Run **Build and release** manually to test the three native builds and both WASM modules. Download the artifacts for inspection. This run publishes nothing.
2. Publish a GitHub release tagged `v<version>`, for example `v0.2.0`. CI attaches Linux x86-64, Windows x86-64 and universal macOS builds, the npm tarball and SHA-256 checksums.
3. Stable releases also publish the tested tarball to npm. If that step fails, correct the credentials and rerun just the failed job.

## npm

The npm package is public. CI enables [provenance](https://docs.npmjs.com/trusted-publishers/) only when the GitHub repository is public.

Use the GitHub environment `npm`. Until trusted publishing is configured for `@dipy/sucor`, set its `NPM_TOKEN` secret to a short-lived granular token authorized to publish the package with bypass 2FA. Remove it afterwards.

Configure [npm trusted publishing](https://docs.npmjs.com/trusted-publishers/) for GitHub Actions, owner `neurolabusc`, repository `SuCor`, workflow `release.yml`, environment `npm`. Allow direct `npm publish`. Set this up within two days of the first OIDC release.

Locally, `npm pack` builds both modules with Emscripten. Use Node 24 for the package test.

## macOS

The script [staples the notarization ticket](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow) to `dist/sucor-macos-universal.dmg`. The image contains the Developer ID signed command-line executable and license notices.

For local distribution with a Developer ID Application certificate in Keychain, store credentials once, then run the script. It submits the DMG to Apple and validates the stapled ticket.

```sh
xcrun notarytool store-credentials sucor
CODE_SIGN_SIGNATURE="Developer ID Application: Your Name (TEAMID)" NOTARY_PROFILE=sucor scripts/notarize.sh
```

For CI, set repository variable `MACOS_SIGNING=true` and these Actions secrets before publishing a release.

| Secret | Value |
|---|---|
| `MACOS_CERTIFICATE` | Base64 of the Developer ID Application .p12 including the private key |
| `MACOS_CERTIFICATE_PASSWORD` | .p12 export password |
| `APPLE_ID`, `APPLE_TEAM_ID`, `APPLE_PASSWORD` | Apple ID, team ID and app-specific password |

With signing enabled, notarization must succeed. Otherwise CI provides a tarball without notarization.

## Cloudflare R2

Only mirror the public [DiffusionBench](https://github.com/neurolabusc/DiffusionBench) files listed in the checksum manifest. Set `R2_BUCKET` to the rclone remote and bucket serving `data.niivue.com` (for example `remote:bucket`). Review the dry run before removing `--dry-run`.

```sh
test/fetch.sh quick && test/fetch.sh dwi
(cd benchmark/data && shasum -a 256 -c ../../test/benchmark.sha256)
awk '{print $2}' test/benchmark.sha256 | rclone copy benchmark/data "${R2_BUCKET:?}/sucor/v1" --files-from - --immutable --dry-run
```
