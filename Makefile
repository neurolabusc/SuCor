# make            build bin/sucor
# make test       unit tests; ubsan-test, asan-test, tsan-test: the same, instrumented
# make parity     compare every stage with DIPY (see README.md)
CC      ?= cc
OPT     ?= -O3
CFLAGS  ?= -Wall -Wextra -Wshadow
# Without fused multiply-adds, decisions that hang on the last bit fall as in DIPY:
# ties in Stage 2, voxels on the border of the grid in the rigid fit. Costs up to 4%.
override CFLAGS += -std=gnu99 $(OPT) -ffp-contract=off
B       ?= build
HOST_OS := $(shell uname -s)
# macOS links zlib-ng, fetched and built once (needs git and CMake); elsewhere the system zlib.
# ZLIB=-lz: the system zlib on macOS too. ZLIBNG=<build folder of zlib-ng, configured with
# -DZLIB_COMPAT=ON>: its libz.a and headers.
ifeq ($(HOST_OS)$(origin ZLIB),Darwinundefined)
ZLIBNG  ?= build/zlib-ng-universal
endif
ZLIB    ?= -lz
ifdef ZLIBNG
ZLIB    = $(ZLIBNG)/libz.a
$(B)/nifti_io.o $(B)/sc_nii.o: override CFLAGS += -I$(ZLIBNG)
endif
LDLIBS  = -lm -lpthread
EXE      = $(if $(filter Windows_NT,$(OS)),.exe)
CLI     ?= bin/sucor$(EXE)

LIB = sc_thread sc_filt sc_linalg fft sc_ot sc_charb sc_fluid sc_field sc_apply sc_eddy sc_webgpu
APP = sucor sc_nii nifti_io
HDR = $(wildcard src/*.h src/*.inc)
LIBOBJ = $(LIB:%=$(B)/%.o)
SHARED = $(B)/libsucor.so

all: $(CLI)

$(CLI): $(LIBOBJ) $(APP:%=$(B)/%.o)
	mkdir -p $(@D)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(ZLIB) $(LDLIBS)

# Keep the numerical kernels at -O3. Only the CLI and NIfTI I/O favor size.
build/release/sucor.o build/release/nifti_io.o: override CFLAGS += -Os
ifeq ($(HOST_OS),Darwin)
RELEASE_FLAGS = -arch arm64 -arch x86_64 -mmacosx-version-min=11.0
RELEASE_LINK = -Wl,-dead_strip
else
RELEASE_FLAGS = -ffunction-sections -fdata-sections
RELEASE_LINK = -Wl,--gc-sections $(if $(EXE),-static)
endif
release:
	$(MAKE) B=build/release CLI=build/release/sucor$(EXE) OPT="-O3 -flto $(RELEASE_FLAGS)" LDFLAGS="$(RELEASE_LINK)" all test
	strip build/release/sucor$(EXE)
ifeq ($(HOST_OS),Darwin)
	codesign --force --sign - build/release/sucor
endif
	build/release/sucor$(EXE) --version

$(SHARED): $(LIBOBJ)
	$(CC) $(CFLAGS) $(LDFLAGS) -shared -o $@ $^ $(LDLIBS)

$(B)/%.o: src/%.c $(HDR) | $(B)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(B)/nifti_io.o: override CFLAGS += -w -DHAVE_ZLIB

build/zlib-ng-universal/libz.a: scripts/zlib-ng.sh
	scripts/zlib-ng.sh $(@D)

# make WEBGPU=1 WGPU=<folder with wgpu.h, webgpu.h and libwgpu_native>
ifdef WEBGPU
WGPULIB = $(firstword $(wildcard $(WGPU)/libwgpu_native*.dylib $(WGPU)/libwgpu_native*.so $(WGPU)/libwgpu_native*.a))
$(B)/sc_webgpu.o: override CFLAGS += -DSC_WEBGPU -I$(WGPU) -I$(B)
$(B)/sc_webgpu.o: $(B)/sucor_kernels.h
override LDLIBS += $(WGPULIB) -Wl,-rpath,$(WGPU)
endif
# Rebuild and relink when the setting changes. make 3.81 compares whole seconds, hence the pause.
$(B)/sc_webgpu.o: $(B)/webgpu.cfg
$(B)/nifti_io.o $(B)/sc_nii.o: $(B)/zlib.cfg $(filter %/libz.a,$(ZLIB))
$(B)/webgpu.cfg: SETTING = $(WEBGPU) $(WGPU)
$(B)/zlib.cfg: SETTING = $(ZLIB)
$(B)/webgpu.cfg $(B)/zlib.cfg: FORCE | $(B)
	@echo '$(SETTING)' | cmp -s - $@ || { [ ! -f $@ ] || sleep 1; echo '$(SETTING)' > $@; }
$(B)/sucor_kernels.h: src/sucor_kernels.wgsl | $(B)
	sed 's/\\/\\\\/g; s/"/\\"/g; s/.*/"&\\n"/' $< > $@

$(B):
	mkdir -p $@

$(B)/test_sucor$(EXE): test/test_sucor.c $(LIBOBJ)
	$(CC) $(CFLAGS) $(LDFLAGS) -Isrc -o $@ $^ $(LDLIBS)

test: $(B)/test_sucor$(EXE)
	$<

REFPY ?= benchmark/ref/env/bin/python
parity: $(SHARED)
	$(REFPY) test/parity.py $(PARITY)

# Each builds into its own folder, so instrumented objects never mix with others.
UBSAN = -O1 -g -fsanitize=undefined -fno-sanitize-recover=all
ubsan-test:
	$(MAKE) B=build/ubsan OPT="$(UBSAN)" test
asan-test:
	$(MAKE) B=build/asan OPT="$(UBSAN) -fsanitize=address" test
tsan-test:
	$(MAKE) B=build/tsan OPT="-O1 -g -fsanitize=thread" test

# Browser library: build/wasm holds sucor.js, worker.js and the module. THREADS=1
# needs a cross-origin isolated page.
EMCC   ?= emcc
WASM_DIR ?= build/wasm
WFLAGS  = -O3 -std=gnu99 -msimd128 -ffp-contract=off -Wall -Wextra
WTHREAD = $(if $(THREADS),-pthread)
WLINK   = -sMODULARIZE -sEXPORT_ES6 -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sENVIRONMENT=web,worker,node \
          -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=wasmMemory \
          $(if $(THREADS),-sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency -Wno-pthreads-mem-growth)
wasm:
	mkdir -p $(WASM_DIR)
	$(EMCC) $(WFLAGS) $(WTHREAD) $(WLINK) -o $(WASM_DIR)/sucor_core.mjs wasm/sucor_wasm.c $(LIB:%=src/%.c)
	cp wasm/sucor.js wasm/worker.js $(WASM_DIR)/

# The unit tests under Node.
wasm-test: wasm
	$(EMCC) $(WFLAGS) $(WTHREAD) -sALLOW_MEMORY_GROWTH -sEXIT_RUNTIME -Isrc -o $(WASM_DIR)/test.cjs test/test_sucor.c $(LIB:%=src/%.c)
	node $(WASM_DIR)/test.cjs

clean:
	rm -rf build bin

.PHONY: FORCE all release test wasm wasm-test parity ubsan-test asan-test tsan-test clean
