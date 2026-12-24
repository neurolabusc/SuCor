// sc_apply.inc -- volumes in and out of the PE-last order, compiled for float and double (REAL, NAME).

// n samples from `at`, `stride` apart.
static void NAME(load_run)(const sc_series *s, size_t at, size_t stride, int n, REAL *out) {
	const double m = s->slope, b = s->inter;
#define RUN(code, T) case code: { const T *v = (const T *)s->data + at; \
	for (int k = 0; k < n; k++) { out[k] = (REAL)((double)v[(size_t)k * stride] * m + b); } break; }
	switch (s->datatype) {
		RUN(2, uint8_t) RUN(256, int8_t) RUN(4, int16_t) RUN(512, uint16_t) RUN(8, int32_t) RUN(768, uint32_t)
		RUN(16, float) RUN(64, double) RUN(1024, int64_t) RUN(1280, uint64_t)
		default: break;
	}
#undef RUN
}

void NAME(sc_load)(const sc_series *s, int vol, const sc_geom *g, REAL *out) {
	const size_t base = (size_t)vol * g->nv, s0 = g->fs[0], s1 = g->fs[1], s2 = g->fs[2];
	const int d0 = g->d[0], d1 = g->d[1], d2 = g->d[2];
	const double m = s->slope, b = s->inter;
	// Common PE=j layout: fs[0] == 1, fs[2] == d0; tile 8x8 along (i, k) so reads hit consecutive cache lines.
	if (s0 == 1 && s2 > 1) {
#ifdef SC_AVX2
		if (sizeof(REAL) == sizeof(float) && s2 == (size_t)d0 &&
		    (s->datatype == 4 || s->datatype == 512) && sc_avx2()) {
			load16(s, base, g, (float *)out);
			return;
		}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
		if (sizeof(REAL) == sizeof(float) && s2 == (size_t)d0) {
			if (s->datatype == 4 || s->datatype == 512) { load16_neon(s, base, g, (float *)out); return; }
			if (s->datatype == 16) { load32_neon(s, base, g, (float *)out); return; }
		}
#endif
#define TILED(code, T) case code: { \
		const T *data = (const T *)s->data + base; \
		for (int j = 0; j < d1; j++) { \
			const T *slice = data + (size_t)j * s1; \
			for (int i0 = 0; i0 < d0; i0 += 8) { \
				const int ie = i0 + 8 < d0 ? i0 + 8 : d0; \
				for (int k0 = 0; k0 < d2; k0 += 8) { \
					const int ke = k0 + 8 < d2 ? k0 + 8 : d2; \
					for (int k = k0; k < ke; k++) { \
						const T *src = slice + (size_t)k * s2; \
						for (int i = i0; i < ie; i++) \
							out[((size_t)i * (size_t)d1 + (size_t)j) * (size_t)d2 + (size_t)k] = (REAL)((double)src[i] * m + b); \
					} \
				} \
			} \
		} return; }
		switch (s->datatype) {
			TILED(2, uint8_t) TILED(256, int8_t) TILED(4, int16_t) TILED(512, uint16_t) TILED(8, int32_t) TILED(768, uint32_t)
			TILED(16, float) TILED(64, double) TILED(1024, int64_t) TILED(1280, uint64_t)
			default: return;
		}
#undef TILED
	}
	for (size_t i = 0; i < g->nline; i++)
		NAME(load_run)(s, base + line_start(g, i), s2, d2, out + i * (size_t)d2);
}

void NAME(sc_store)(const sc_geom *g, const REAL *v, float *out) {
	const int d0 = g->d[0], d1 = g->d[1], d2 = g->d[2];
	const size_t s0 = g->fs[0], s1 = g->fs[1], s2 = g->fs[2];
	if (s0 == 1 && s2 > 1) {
#ifdef SC_AVX2
		if (sizeof(REAL) == sizeof(float) && s2 == (size_t)d0 && sc_avx2()) {
			store_f_avx2(g, (const float *)v, out);
			return;
		}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
		if (sizeof(REAL) == sizeof(float) && s2 == (size_t)d0) {
			store_f_neon(g, (const float *)v, out);
			return;
		}
#endif
		for (int j = 0; j < d1; j++) {
			float *slice = out + (size_t)j * s1;
			for (int i0 = 0; i0 < d0; i0 += 8) {
				const int ie = i0 + 8 < d0 ? i0 + 8 : d0;
				for (int k0 = 0; k0 < d2; k0 += 8) {
					const int ke = k0 + 8 < d2 ? k0 + 8 : d2;
					for (int k = k0; k < ke; k++) {
						float *dst = slice + (size_t)k * s2;
						for (int i = i0; i < ie; i++)
							dst[i] = (float)v[((size_t)i * (size_t)d1 + (size_t)j) * (size_t)d2 + (size_t)k];
					}
				}
			}
		}
		return;
	}
	for (size_t i = 0; i < g->nline; i++) {
		float *o = out + line_start(g, i);
		for (int k = 0; k < d2; k++) o[(size_t)k * s2] = (float)*v++;
	}
}
