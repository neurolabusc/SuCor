// sc_simd.h -- four floats at a time: compiler vectors, so SSE2, Neon and WebAssembly share one source.
#ifndef SC_SIMD_H
#define SC_SIMD_H

#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#include <arm_neon.h>
#elif defined(__SSE2__) && !defined(__EMSCRIPTEN__)
#include <emmintrin.h>
#endif

// x86: functions marked SC_AVX2_FN are compiled for AVX2 and FMA as well as the
// SSE2 of every x86-64 processor, and run only where sc_avx2() says so.
#if (defined(__x86_64__) || defined(__i386__)) && !defined(__EMSCRIPTEN__)
#include <immintrin.h>
#define SC_AVX2 1
#define SC_AVX2_FN __attribute__((target("avx2,fma")))
int sc_avx2(void);
#else
static inline int sc_avx2(void) { return 0; }
#endif

typedef float v4f __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16))); // as a mask: -1 or 0

static inline v4f v4_load(const float *p) { v4f v; memcpy(&v, p, sizeof(v)); return v; }
static inline void v4_store(float *p, v4f v) { memcpy(p, &v, sizeof(v)); }
static inline v4f v4_set(float x) { return (v4f){ x, x, x, x }; }
static inline v4f v4_pairs(const float *p, const float *q) { // p[0], p[1], q[0], q[1]
#if defined(__SSE2__) && !defined(__EMSCRIPTEN__)
	// movlps, movhps: GCC builds the vector on the stack otherwise, and the 16-byte load waits for both stores
	return (v4f)_mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)p), (const __m64 *)q);
#else
	v4f v;
	memcpy(&v, p, 8);
	memcpy((char *)&v + 8, q, 8);
	return v;
#endif
}
// a + b c, fused on ARM, including double-precision Gaussian sums.
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static inline double sc_madd(double a, double b, double c) { return __builtin_fma(b, c, a); }
#define v4_fma(a, ...) _Generic((a), v4f: vfmaq_f32, float64x2_t: vfmaq_n_f64, double: sc_madd)((a), __VA_ARGS__)
#else
#define v4_fma(a, b, ...) ((a) + (b) * (__VA_ARGS__))
#endif
static inline v4f v4_lerp(v4f a, v4f b, v4f t) { return v4_fma(a, b - a, t); }
static inline v4f v4_and(v4i m, v4f v) { return (v4f)(m & (v4i)v); }
static inline v4f v4_pick(v4i m, v4f a, v4f b) { return (v4f)((m & (v4i)a) | (~m & (v4i)b)); }
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static inline v4f v4_clamp(v4f x, v4f lo, v4f hi) { return vminnmq_f32(vmaxnmq_f32(x, lo), hi); } // NaN: lo, as below
#else
static inline v4f v4_clamp(v4f x, v4f lo, v4f hi) { x = v4_pick(x > lo, x, lo); return v4_pick(x < hi, x, hi); }
#endif
static inline v4f v4_abs(v4f v) { return (v4f)((v4i)v & 0x7fffffff); }
static inline v4f v4_float(v4i v) { return __builtin_convertvector(v, v4f); }
static inline v4i v4_floor(v4f v) { // small values
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	return (v4i)vcvtmq_s32_f32((float32x4_t)v);
#else
	const v4i t = __builtin_convertvector(v, v4i);
	return t + (v4i)(v < v4_float(t));
#endif
}
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 12
#define V4_SHUFFLE(a, b, i, j, k, l) __builtin_shuffle(a, b, (v4i){ i, j, k, l })
#else
#define V4_SHUFFLE(a, b, i, j, k, l) __builtin_shufflevector(a, b, i, j, k, l)
#endif
static inline double v4_sum(v4f v) { return ((double)v[0] + (double)v[1]) + ((double)v[2] + (double)v[3]); }
// s[h] += v4_sum(x[h]) for four vectors at once, with the same bits
typedef float v2f __attribute__((vector_size(8)));
typedef double v2d __attribute__((vector_size(16)));
static inline v2d v4_wide(const float *p) { v2f v; memcpy(&v, p, sizeof(v)); return __builtin_convertvector(v, v2d); }
static inline void v4_sum4(const v4f x[4], double *s) {
	const v4f t0 = V4_SHUFFLE(x[0], x[1], 0, 4, 1, 5), t1 = V4_SHUFFLE(x[0], x[1], 2, 6, 3, 7);
	const v4f t2 = V4_SHUFFLE(x[2], x[3], 0, 4, 1, 5), t3 = V4_SHUFFLE(x[2], x[3], 2, 6, 3, 7);
	float c[4][4]; // c[l][h] = x[h][l]
	v4_store(c[0], V4_SHUFFLE(t0, t2, 0, 1, 4, 5));
	v4_store(c[1], V4_SHUFFLE(t0, t2, 2, 3, 6, 7));
	v4_store(c[2], V4_SHUFFLE(t1, t3, 0, 1, 4, 5));
	v4_store(c[3], V4_SHUFFLE(t1, t3, 2, 3, 6, 7));
	for (int h = 0; h < 4; h += 2) {
		v2d a;
		memcpy(&a, s + h, sizeof(a));
		a += (v4_wide(c[0] + h) + v4_wide(c[1] + h)) + (v4_wide(c[2] + h) + v4_wide(c[3] + h));
		memcpy(s + h, &a, sizeof(a));
	}
}

#endif
