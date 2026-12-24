#!/bin/bash
# Builds the pinned DIPY reference in benchmark/ref (git-ignored).
# usage: test/reference.sh DIPY_CLONE VENV   (VENV: a Python with DIPY's build dependencies)
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 DIPY_CLONE VENV" >&2
    exit 2
fi
D=$(cd "$1" && pwd); V=$(cd "$2" && pwd)
"$V/bin/python" -m pip --version >/dev/null
R=$(cd "$(dirname "$0")/.." && pwd)/benchmark/ref
mkdir -p "$R"; cd "$R"
git init -q src
git -C src fetch -q --depth=1 "$D" 93ce41b625124f2f2379695b0bd3b6f9ae8700ea
git -C src checkout -q --detach FETCH_HEAD
PATH=$V/bin:$PATH "$V/bin/python" -m pip install -q --upgrade --no-build-isolation --no-deps --target "$R/lib" "$R/src"
"$V/bin/python" -m venv --without-pip env
S=$(echo env/lib/python*/site-packages)
echo "$V/${S#env/}" > "$S/deps.pth"
echo "import sys; sys.path.insert(0,'$R/lib')" > "$S/aaa.pth"
