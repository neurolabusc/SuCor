// sc_simd.h -- four floats at a time: compiler vectors, so SSE2, Neon and WebAssembly share one source.
#ifndef SC_SIMD_H
#define SC_SIMD_H

#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#include <arm_neon.h>
#endif

typedef float v4f __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16))); // as a mask: -1 or 0

static inline v4f v4_load(const float *p) { v4f v; memcpy(&v, p, sizeof(v)); return v; }
static inline void v4_store(float *p, v4f v) { memcpy(p, &v, sizeof(v)); }
static inline v4f v4_set(float x) { return (v4f){ x, x, x, x }; }
static inline v4f v4_pairs(const float *p, const float *q) { // p[0], p[1], q[0], q[1]
	v4f v;
	memcpy(&v, p, 8);
	memcpy((char *)&v + 8, q, 8);
	return v;
}
static inline v4f v4_fma(v4f a, v4f b, v4f c) { // a + b c, fused where that is free
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	return (v4f)vfmaq_f32((float32x4_t)a, (float32x4_t)b, (float32x4_t)c);
#else
	return a + b * c;
#endif
}
static inline v4f v4_lerp(v4f a, v4f b, v4f t) { return v4_fma(a, b - a, t); }
static inline v4f v4_and(v4i m, v4f v) { return (v4f)(m & (v4i)v); }
static inline v4f v4_pick(v4i m, v4f a, v4f b) { return (v4f)((m & (v4i)a) | (~m & (v4i)b)); }
static inline v4f v4_clamp(v4f x, v4f lo, v4f hi) { x = v4_pick(x > lo, x, lo); return v4_pick(x < hi, x, hi); }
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

#endif
