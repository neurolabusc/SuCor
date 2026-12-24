#!/bin/bash
# zlib-ng.sh FOLDER: static, zlib-compatible zlib-ng for arm64 and x86_64 macOS, with its headers
set -euo pipefail
commit=36f1c6299900b4268d95c62cd764e68f1d1b7810 # 2.4.0-rc1: 2.3.3 inflates 30% slower than the system zlib on Apple silicon
command -v cmake > /dev/null || { echo "zlib-ng needs CMake (brew install cmake), or use the system zlib: make ZLIB=-lz" >&2; exit 1; }
mkdir -p "$1/src"
cd "$1"
git -C src init -q
git -C src fetch -q --depth 1 https://github.com/zlib-ng/zlib-ng.git "$commit"
git -C src checkout -q --detach FETCH_HEAD
for arch in aarch64 x86_64; do
	# Targets, not CMAKE_OSX_ARCHITECTURES: given arm64 there, 2.3.3 silently left NEON out
	cmake -S src -B $arch -DCMAKE_SYSTEM_NAME=Darwin -DCMAKE_C_COMPILER_TARGET=$arch-apple-macos11 -DCMAKE_BUILD_TYPE=Release \
		-DZLIB_COMPAT=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF > $arch.log
	cmake --build $arch >> $arch.log
	kernel=$([ $arch = x86_64 ] && echo avx2 || echo neon)
	nm $arch/libz.a 2> /dev/null | grep "T _inflate_fast_$kernel$" > /dev/null || { echo "zlib-ng lacks its $kernel kernels" >&2; exit 1; }
done
cp aarch64/zlib.h aarch64/zconf.h aarch64/zlib_name_mangling.h .
lipo -create aarch64/libz.a x86_64/libz.a -output libz.a
