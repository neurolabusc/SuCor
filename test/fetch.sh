#!/bin/bash
# Only the public DiffusionBench pairs. Keep local cohorts out of the mirror.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-quick} in
  quick|dwi) pair=${1:-quick} ;;
  *) echo "usage: $0 [quick|dwi]" >&2; exit 1 ;;
esac
mkdir -p benchmark/data
stage=$(mktemp -d benchmark/data/.fetch.XXXXXX)
trap 'rm -r "$stage"' EXIT
mkdir "$stage/$pair"
base=${SUCOR_DATA_URL:-https://data.niivue.com/sucor/v1}
upstream=https://raw.githubusercontent.com/neurolabusc/DiffusionBench/2ec91caa37b3bf8a800865f447f6f5592c6b5851
grep -E "  (LICENSE|$pair/)" test/benchmark.sha256 > "$stage/files"
while read -r _ file; do
  if ! curl -fsL "$base/$file" -o "$stage/$file"; then
    base=$upstream
    curl -fsSL --retry 2 "$base/$file" -o "$stage/$file"
  fi
done < "$stage/files"
(cd "$stage" && shasum -a 256 -c files)
mkdir -p "benchmark/data/$pair"
mv "$stage/LICENSE" benchmark/data/
mv "$stage/$pair/"* "benchmark/data/$pair/"
