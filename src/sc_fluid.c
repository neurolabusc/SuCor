// sc_fluid.c -- fluid refinement of the field on the squared differences of
// the two corrected images (Stage 4), and with a rigid motion of the PE- image
// among the unknowns (Stage 0). Single precision, as DIPY.
#include "sc_core.h"
#include "sc_simd.h"

#define TOL 1e-3
#define DENOISE_EVERY 10
#define DENOISE_ITERS 4
#define FOLD_BOUND 0.99

const sc_level sc_schedule[4] = {
	{ 2, 4.0, 60, 3.0, 1.0, 0.4 }, { 2, 2.0, 60, 2.0, 0.8, 0.3 },
	{ 1, 1.0, 100, 1.5, 0.5, 0.2 }, { 1, 0.0, 120, 1.0, 0.3, 0.15 },
};

// ---------------------------------------------------------------- one line

static void cdf_line_f(const float *v, int n, float *cdf) {
	double acc = 0;
	cdf[0] = 0;
	for (int k = 0; k < n; k++) {
		if (v[k] > 0) acc += (double)v[k];
		cdf[k + 1] = (float)acc;
	}
}

// cm: the CDF at the mapped edges e - 0.5 + sign * ue. sm: its slope, 0 where
// the edge left the image. w, il: weight and index of the interpolation.
// Four edges at a time without branches: rounding to the nearest edge is a coin toss.
static inline __attribute__((always_inline)) void sample_arm(const float *restrict cdf, const float *restrict ue, float sign, int n,
                       float *restrict cm, float *restrict sm, float *restrict w, int *restrict il) {
	const float hi = (float)n - 0.5f, top = (float)(n - 1);
	const v4f vhi = v4_set(hi), vtop = v4_set(top), half = v4_set(0.5f), lo = v4_set(-0.5f), zero = v4_set(0);
	int e = 0;
	for (; e + 4 <= n + 1; e += 4) {
		const v4f raw = (v4_float((v4i){ e, e + 1, e + 2, e + 3 }) - half) + v4_set(sign) * v4_load(ue + e);
		const v4f me = v4_clamp(raw, lo, vhi);
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
		v4f f = vrndpq_f32(me - half); // exact, unlike me + half: the nearest edge, ties down
#else
		// floor(me + 0.5) rounds to the wrong side at edges on the grid.
		v4f f = v4_float(v4_floor(me));
		f = v4_pick(me > f + half, f + v4_set(1), f);
#endif
		f = v4_clamp(f, zero, vtop);
		const v4f we = me - (f - half);
		const v4i i = __builtin_convertvector(f, v4i);
		const v4f p = v4_pairs(cdf + i[0], cdf + i[1]), q = v4_pairs(cdf + i[2], cdf + i[3]);
		const v4f c = V4_SHUFFLE(p, q, 0, 2, 4, 6), slope = V4_SHUFFLE(p, q, 1, 3, 5, 7) - c;
		if (w) { v4_store(w + e, we); memcpy(il + e, &i, sizeof(i)); }
		v4_store(cm + e, we * slope + c);
		v4_store(sm + e, v4_and(raw == me, slope));
	}
	for (; e <= n; e++) {
		const float raw = ((float)e - 0.5f) + sign * ue[e];
		float me = raw < -0.5f ? -0.5f : raw;
		me = me > hi ? hi : me;
		float f = floorf(me);
		f = me > f + 0.5f ? f + 1 : f;
		f = f < 0 ? 0 : f;
		f = f > top ? top : f;
		const float we = me - (f - 0.5f);
		const int i = (int)f;
		if (w) { w[e] = we; il[e] = i; }
		const float c = cdf[i], slope = cdf[i + 1] - c;
		cm[e] = we * slope + c;
		sm[e] = (raw == me ? 1.0f : 0.0f) * slope;
	}
}

#define LINE_WS 8 // floats per edge

// Squared differences of the two corrected lines; g: g0 times the gradient in
// u. On return ws[2m..] holds minus the gradient in the PE- CDF at the mapped
// edges, ws[5m..] and il their place.
static inline __attribute__((always_inline)) double line_ssd(const float *ca, const float *cb, const float *u, float *restrict g, int n, float g0, float *restrict ws, int *restrict il) {
	const int m = n + 1;
	float *restrict ue = ws, *restrict cma = ws + m, *restrict cmb = ws + 2 * m, *restrict sa = ws + 3 * m;
	float *restrict sb = ws + 4 * m, *restrict w = il ? ws + 5 * m : NULL;
	float *restrict ga = ws + 6 * m, *restrict gb = ws + 7 * m; // ga, gb: from the edge before
	v2d sum0 = { 0, 0 }, sum1 = { 0, 0 };
	for (int e = 1; e < n; e++) ue[e] = (u[e - 1] + u[e]) * 0.5f;
	ue[0] = n > 2 ? ue[1] : u[0];
	ue[n] = n > 2 ? ue[n - 1] : u[n - 1];
	sample_arm(ca, ue, 1, n, cma, sa, NULL, NULL);
	sample_arm(cb, ue, -1, n, cmb, sb, w, il);
	// the gradient in each voxel's difference of the two CDFs
	const v4f vg0 = v4_set(g0), zero = v4_set(0);
	ga[0] = gb[0] = 0;
	int e = 0;
	for (; e + 4 <= n; e += 4) {
		const v4f da = v4_load(cma + e + 1) - v4_load(cma + e), db = v4_load(cmb + e + 1) - v4_load(cmb + e);
		const v4f r = v4_abs(da) - v4_abs(db), per = r * v4_set(2) * vg0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
		const float64x2_t lo = vcvt_f64_f32(vget_low_f32((float32x4_t)r));
		const float64x2_t hi = vcvt_f64_f32(vget_high_f32((float32x4_t)r));
		sum0 = (v2d)vfmaq_f64((float64x2_t)sum0, lo, lo);
		sum1 = (v2d)vfmaq_f64((float64x2_t)sum1, hi, hi);
#else
		const v2d lo = { r[0], r[1] }, hi = { r[2], r[3] };
		sum0 += lo * lo;
		sum1 += hi * hi;
#endif
		v4_store(ga + e + 1, v4_pick(da > zero, per, v4_pick(da < zero, -per, zero)));
		v4_store(gb + e + 1, v4_pick(db > zero, per, v4_pick(db < zero, -per, zero)));
	}
	double ssd = (sum0[0] + sum0[1]) + (sum1[0] + sum1[1]);
	for (; e < n; e++) {
		const float da = cma[e + 1] - cma[e], db = cmb[e + 1] - cmb[e];
		const float r = fabsf(da) - fabsf(db), per = r * 2 * g0;
		ssd += (double)r * r;
		ga[e + 1] = da > 0 ? per : da < 0 ? -per : 0;
		gb[e + 1] = db > 0 ? per : db < 0 ? -per : 0;
	}
	// from here ue holds the gradient in the edge displacements
	for (e = 0; e + 4 <= n; e += 4) {
		const v4f c = v4_load(gb + e) - v4_load(gb + e + 1);
		if (il) v4_store(cmb + e, c);
		v4_store(ue + e, (v4_load(ga + e) - v4_load(ga + e + 1)) * v4_load(sa + e) + c * v4_load(sb + e));
	}
	for (; e < n; e++) {
		const float c = gb[e] - gb[e + 1];
		if (il) cmb[e] = c;
		ue[e] = (ga[e] - ga[e + 1]) * sa[e] + c * sb[e];
	}
	if (il) cmb[n] = gb[n];
	ue[n] = ga[n] * sa[n] + gb[n] * sb[n];
	if (n > 2) { ue[1] += ue[0]; ue[n - 1] += ue[n]; ue[0] = ue[n] = 0; }
	for (int k = 0; k < n; k++) g[k] = ue[k + 1] * 0.5f + ue[k] * 0.5f;
	if (n <= 2) { // the end edges follow their voxel alone
		g[0] += ue[0] * 0.5f;
		g[n - 1] += ue[n] * 0.5f;
	}
	return ssd;
}

#ifdef SC_AVX2
SC_AVX2_FN static inline void load_pairs8_f(const float *v, const int32_t idx[8], __m256 *a_out, __m256 *b_out) {
	const __m128 x01 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[0])), (const __m64 *)(v + idx[1]));
	const __m128 x23 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[2])), (const __m64 *)(v + idx[3]));
	const __m128 x45 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[4])), (const __m64 *)(v + idx[5]));
	const __m128 x67 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[6])), (const __m64 *)(v + idx[7]));
	const __m128 alo = _mm_shuffle_ps(x01, x23, 0x88), blo = _mm_shuffle_ps(x01, x23, 0xDD);
	const __m128 ahi = _mm_shuffle_ps(x45, x67, 0x88), bhi = _mm_shuffle_ps(x45, x67, 0xDD);
	*a_out = _mm256_insertf128_ps(_mm256_castps128_ps256(alo), ahi, 1);
	*b_out = _mm256_insertf128_ps(_mm256_castps128_ps256(blo), bhi, 1);
}

SC_AVX2_FN static inline __attribute__((always_inline)) void sample_arm_avx2(const float *restrict cdf, const float *restrict ue, float sign, int n,
                                              float *restrict cm, float *restrict sm, float *restrict w, int *restrict il, int need_wi) {
	const float hi = (float)n - 0.5f, top = (float)(n - 1);
	const __m256 vhi = _mm256_set1_ps(hi), vtop = _mm256_set1_ps(top), vsign = _mm256_set1_ps(sign);
	const __m256 half = _mm256_set1_ps(0.5f), lo = _mm256_set1_ps(-0.5f), zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
	const __m256 ramp_f = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
	const __m256i ramp_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
	const __m256i winmask = _mm256_set1_epi32(~7), winmask16 = _mm256_set1_epi32(~15);
	int e = 0;
	for (; e + 8 <= n + 1; e += 8) {
		const __m256 ve = _mm256_add_ps(_mm256_set1_ps((float)e), ramp_f);
		const __m256 raw = _mm256_add_ps(_mm256_sub_ps(ve, half), _mm256_mul_ps(vsign, _mm256_loadu_ps(ue + e)));
		const __m256 me = _mm256_min_ps(_mm256_max_ps(raw, lo), vhi);
		__m256 f = _mm256_floor_ps(me);
		f = _mm256_blendv_ps(f, _mm256_add_ps(f, one), _mm256_cmp_ps(me, _mm256_add_ps(f, half), _CMP_GT_OQ));
		f = _mm256_min_ps(_mm256_max_ps(f, zero), vtop);
		const __m256 we = _mm256_sub_ps(me, _mm256_sub_ps(f, half));
		const __m256i vi = _mm256_cvttps_epi32(f);
		const int i0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(vi));
		const __m256i exp_i = _mm256_add_epi32(_mm256_set1_epi32(i0), ramp_i);
		__m256 c, c1;
		if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vi, exp_i)) == -1) {
			c = _mm256_loadu_ps(cdf + i0);
			c1 = _mm256_loadu_ps(cdf + i0 + 1);
		} else {
			const __m256i delta = _mm256_sub_epi32(vi, _mm256_set1_epi32(i0));
			if (_mm256_testz_si256(delta, winmask) && i0 + 8 <= n) {
				c = _mm256_permutevar8x32_ps(_mm256_loadu_ps(cdf + i0), delta);
				c1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(cdf + i0 + 1), delta);
			} else if (_mm256_testz_si256(delta, winmask16) && i0 + 16 <= n) {
				const __m256 hi_sel = _mm256_castsi256_ps(_mm256_slli_epi32(delta, 28));
				c = _mm256_blendv_ps(_mm256_permutevar8x32_ps(_mm256_loadu_ps(cdf + i0), delta),
				                     _mm256_permutevar8x32_ps(_mm256_loadu_ps(cdf + i0 + 8), delta), hi_sel);
				c1 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(_mm256_loadu_ps(cdf + i0 + 1), delta),
				                      _mm256_permutevar8x32_ps(_mm256_loadu_ps(cdf + i0 + 9), delta), hi_sel);
			} else {
				int32_t idx[8]; _mm256_storeu_si256((__m256i *)idx, vi);
				load_pairs8_f(cdf, idx, &c, &c1);
			}
		}
		const __m256 slope = _mm256_sub_ps(c1, c);
		if (need_wi) {
			_mm256_storeu_ps(w + e, we);
			_mm256_storeu_si256((__m256i *)(il + e), vi);
		}
		_mm256_storeu_ps(cm + e, _mm256_add_ps(_mm256_mul_ps(we, slope), c));
		_mm256_storeu_ps(sm + e, _mm256_and_ps(_mm256_cmp_ps(raw, me, _CMP_EQ_OQ), slope));
	}
	for (; e <= n; e++) {
		const float raw = ((float)e - 0.5f) + sign * ue[e];
		float me = raw < -0.5f ? -0.5f : raw;
		me = me > hi ? hi : me;
		float f = floorf(me);
		f = me > f + 0.5f ? f + 1 : f;
		f = f < 0 ? 0 : f;
		f = f > top ? top : f;
		const float we = me - (f - 0.5f);
		const int idx = (int)f;
		if (need_wi) { w[e] = we; il[e] = idx; }
		const float c = cdf[idx], slope = cdf[idx + 1] - c;
		cm[e] = we * slope + c;
		sm[e] = (raw == me ? 1.0f : 0.0f) * slope;
	}
}

SC_AVX2_FN static inline __attribute__((always_inline)) double line_ssd_avx2_core(const float *ca, const float *cb, const float *u, float *restrict g, int n, float g0,
                                                   float *restrict ws, int *restrict il, int need_wi) {
	const int m = n + 1;
	float *restrict ue = ws, *restrict cma = ws + m, *restrict cmb = ws + 2 * m, *restrict sa = ws + 3 * m;
	float *restrict sb = ws + 4 * m, *restrict w = ws + 5 * m;
	float *restrict ga = ws + 6 * m, *restrict gb = ws + 7 * m;
	const __m256 half = _mm256_set1_ps(0.5f), zero = _mm256_setzero_ps(), absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256 vg0_2 = _mm256_set1_ps(2.0f * g0);
	int e = 1;
	for (; e + 8 <= n; e += 8) _mm256_storeu_ps(ue + e, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(u + e - 1), _mm256_loadu_ps(u + e)), half));
	for (; e < n; e++) ue[e] = (u[e - 1] + u[e]) * 0.5f;
	ue[0] = n > 2 ? ue[1] : u[0];
	ue[n] = n > 2 ? ue[n - 1] : u[n - 1];
	sample_arm_avx2(ca, ue, 1, n, cma, sa, NULL, NULL, 0);
	sample_arm_avx2(cb, ue, -1, n, cmb, sb, w, il, need_wi);
	ga[0] = gb[0] = 0;
	__m256d ssd_lo = _mm256_setzero_pd(), ssd_hi = _mm256_setzero_pd();
	for (e = 0; e + 8 <= n; e += 8) {
		const __m256 da = _mm256_sub_ps(_mm256_loadu_ps(cma + e + 1), _mm256_loadu_ps(cma + e));
		const __m256 db = _mm256_sub_ps(_mm256_loadu_ps(cmb + e + 1), _mm256_loadu_ps(cmb + e));
		const __m256 r = _mm256_sub_ps(_mm256_and_ps(da, absmask), _mm256_and_ps(db, absmask));
		const __m256 per = _mm256_mul_ps(r, vg0_2);
		const __m256 neg = _mm256_sub_ps(zero, per);
		_mm256_storeu_ps(ga + e + 1, _mm256_blendv_ps(_mm256_blendv_ps(zero, neg, _mm256_cmp_ps(da, zero, _CMP_LT_OQ)), per, _mm256_cmp_ps(da, zero, _CMP_GT_OQ)));
		_mm256_storeu_ps(gb + e + 1, _mm256_blendv_ps(_mm256_blendv_ps(zero, neg, _mm256_cmp_ps(db, zero, _CMP_LT_OQ)), per, _mm256_cmp_ps(db, zero, _CMP_GT_OQ)));
		const __m256d r0 = _mm256_cvtps_pd(_mm256_castps256_ps128(r));
		const __m256d r1 = _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1));
		ssd_lo = _mm256_fmadd_pd(r0, r0, ssd_lo);
		ssd_hi = _mm256_fmadd_pd(r1, r1, ssd_hi);
	}
	const __m256d s4 = _mm256_add_pd(ssd_lo, ssd_hi);
	double stmp[2]; _mm_storeu_pd(stmp, _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1)));
	double ssd = stmp[0] + stmp[1];
	for (; e < n; e++) {
		const float da = cma[e + 1] - cma[e], db = cmb[e + 1] - cmb[e];
		const float r = fabsf(da) - fabsf(db), per = r * 2 * g0;
		ssd += (double)r * (double)r;
		ga[e + 1] = da > 0 ? per : da < 0 ? -per : 0;
		gb[e + 1] = db > 0 ? per : db < 0 ? -per : 0;
	}
	for (e = 0; e + 8 <= n; e += 8) {
		const __m256 c = _mm256_sub_ps(_mm256_loadu_ps(gb + e), _mm256_loadu_ps(gb + e + 1));
		const __m256 a = _mm256_sub_ps(_mm256_loadu_ps(ga + e), _mm256_loadu_ps(ga + e + 1));
		if (need_wi) _mm256_storeu_ps(cmb + e, c);
		_mm256_storeu_ps(ue + e, _mm256_add_ps(_mm256_mul_ps(a, _mm256_loadu_ps(sa + e)), _mm256_mul_ps(c, _mm256_loadu_ps(sb + e))));
	}
	for (; e < n; e++) {
		const float c = gb[e] - gb[e + 1];
		if (need_wi) cmb[e] = c;
		ue[e] = (ga[e] - ga[e + 1]) * sa[e] + c * sb[e];
	}
	if (need_wi) cmb[n] = gb[n];
	ue[n] = ga[n] * sa[n] + gb[n] * sb[n];
	if (n > 2) { ue[1] += ue[0]; ue[n - 1] += ue[n]; ue[0] = ue[n] = 0; }
	int k = 0;
	for (; k + 8 <= n; k += 8)
		_mm256_storeu_ps(g + k, _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(ue + k + 1), half), _mm256_mul_ps(_mm256_loadu_ps(ue + k), half)));
	for (; k < n; k++) g[k] = ue[k + 1] * 0.5f + ue[k] * 0.5f;
	if (n <= 2) {
		g[0] += ue[0] * 0.5f;
		g[n - 1] += ue[n] * 0.5f;
	}
	return ssd;
}
SC_AVX2_FN static double line_ssd_avx2(const float *ca, const float *cb, const float *u, float *restrict g, int n, float g0, float *restrict ws, int *restrict il) {
	return line_ssd_avx2_core(ca, cb, u, g, n, g0, ws, il, 0);
}
#endif

void sc_ssd_grad(const float *ca, const float *cb, const float *u, int nline, int n, double den, float *g, double *ssd) {
	const size_t m = (size_t)n + 1;
	float *ws = SC_NEW(float, LINE_WS * m);
#ifdef SC_AVX2
	if (sc_avx2()) {
		for (size_t i = 0; ws && i < (size_t)nline; i++)
			ssd[i] = line_ssd_avx2(ca + i * m, cb + i * m, u + i * (size_t)n, g + i * (size_t)n, n, (float)(1.0 / den), ws, NULL);
		free(ws);
		return;
	}
#endif
	for (size_t i = 0; ws && i < (size_t)nline; i++)
		ssd[i] = line_ssd(ca + i * m, cb + i * m, u + i * (size_t)n, g + i * (size_t)n, n, (float)(1.0 / den), ws, NULL);
	free(ws);
}

// ---------------------------------------------------------------- one step

typedef struct {
	int d[3];
	float *u, *acc, *step, *ca, *cb;
	double *ssd;
	float g0, momentum, scale, delta;
	int pending; // u -= scale step is still to be done, by the next gradient pass
	const float *in; // cdf, denoise
	float *out;
	// Stage 0: M maps PE-last coordinates to image axes.
	const float *vol;
	int vd[3], pe;
	size_t stride[3];
	double M[12], origin[3], spacing[3], lstep[3], *motion;
} level;

static void cdf_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const size_t n = (size_t)l->d[2];
	(void)ws;
	for (size_t i = i0; i < i1; i++) cdf_line_f(l->in + i * n, (int)n, l->out + i * (n + 1));
}

// DIPY accumulates corners in image order. At the initial half-voxel
// positions many interpolated values lie on a float32 rounding boundary.
static inline void sample_motion(const float *v, const size_t stride[3], const int d[3],
                                 const int a[3], const double t[3], float *b, double *dj, int border) {
	v2d value_z = { 0, 0 }, grad_xy = { 0, 0 };
	for (int i = 0; i < 2; i++) {
		if (border && (unsigned)(a[0] + i) >= (unsigned)d[0]) continue;
		const double x = i ? t[0] : 1 - t[0];
		for (int j = 0; j < 2; j++) {
			if (border && (unsigned)(a[1] + j) >= (unsigned)d[1]) continue;
			const double y = j ? t[1] : 1 - t[1];
			const size_t off = (a[0] + i) * stride[0] + (a[1] + j) * stride[1];
			for (int k = 0; k < 2; k++) {
				if (border && (unsigned)(a[2] + k) >= (unsigned)d[2]) continue;
				const double z = k ? t[2] : 1 - t[2];
				const double w = v[off + (a[2] + k) * stride[2]];
				value_z += (x * y) * (v2d){ z, k ? 1 : -1 } * w;
				grad_xy += (v2d){ i ? y : -y, j ? x : -x } * z * w;
			}
		}
	}
	*b = (float)value_z[0];
	dj[0] = grad_xy[0]; dj[1] = grad_xy[1]; dj[2] = value_z[1];
}

// The moved PE- volume (trilinear, 0 outside) along one line, with its
// derivatives in the voxel position.
static void moved_line(const level *l, size_t line, float *restrict b, double *restrict dj) {
	const double x0 = (double)(line / (size_t)l->d[1]) * l->lstep[0] + l->origin[0];
	const double x1 = (double)(line % (size_t)l->d[1]) * l->lstep[1] + l->origin[1];
	const double z0 = l->origin[2], dz = l->lstep[2];
	double before[3], after[3];
	const int *d = l->vd;
	for (int i = 0; i < 3; i++) {
		before[i] = l->M[4 * i] * x0;
		after[i] = l->M[4 * i + 1] * x1;
		if (l->pe == 2) { before[i] += after[i]; after[i] = 0; }
	}
	for (int k = 0; k < l->d[2]; k++) {
		const double x2 = k * dz + z0;
		int a[3];
		double t[3];
		for (int i = 0; i < 3; i++) {
			const double x = (before[i] + l->M[4 * i + 2] * x2 + after[i] + l->M[4 * i + 3]) / l->spacing[i];
			const double f = floor(x);
			a[i] = (int)f;
			t[i] = x - f;
		}
		if ((unsigned)a[0] < (unsigned)(d[0] - 1) && (unsigned)a[1] < (unsigned)(d[1] - 1) && (unsigned)a[2] < (unsigned)(d[2] - 1))
			sample_motion(l->vol, l->stride, d, a, t, b + k, dj + 3 * k, 0);
		else
			sample_motion(l->vol, l->stride, d, a, t, b + k, dj + 3 * k, 1);
	}
}

// Back through the PE- line: mapped edges, cumulative sum, interpolation, map.
static void motion_grad(const level *l, size_t line, const float *b, const double *dj, const float *gcm, const float *w,
                        const int *il, double *restrict gc, double *restrict gm) {
	const int n = l->d[2];
	const double x0 = (double)(line / (size_t)l->d[1]) * l->lstep[0] + l->origin[0];
	const double x1 = (double)(line % (size_t)l->d[1]) * l->lstep[1] + l->origin[1];
	const double z0 = l->origin[2], dz = l->lstep[2];
	memset(gc, 0, sizeof(double) * (size_t)(n + 1));
	for (int e = 0; e <= n; e++) {
		gc[il[e]] -= (double)gcm[e] * (1 - (double)w[e]);
		gc[il[e] + 1] -= (double)gcm[e] * (double)w[e];
	}
	double acc = 0;
	v2d G[6] = { 0 };
	for (int k = n - 1; k >= 0; k--) {
		acc += gc[k + 1];
		if (b[k] < 0) continue;
		const double x2 = k * dz + z0;
		for (int i = 0; i < 3; i++) {
			const double v = acc * dj[3 * k + i] / l->spacing[i];
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
			G[2 * i] = (v2d)vfmaq_n_f64((float64x2_t)G[2 * i], (float64x2_t){ x0, x1 }, v);
			G[2 * i + 1] = (v2d)vfmaq_n_f64((float64x2_t)G[2 * i + 1], (float64x2_t){ x2, 1 }, v);
#else
			G[2 * i] += v * (v2d){ x0, x1 };
			G[2 * i + 1] += v * (v2d){ x2, 1 };
#endif
		}
	}
	memcpy(gm, G, sizeof(G));
}

static size_t grad_ws(int n) {
	const size_t m = (size_t)n + 1;
	return m * (4 * sizeof(double) + (LINE_WS + 3) * sizeof(float) + sizeof(int));
}
static void grad_task(size_t i0, size_t i1, void *arg, void *wsv) {
	const level *l = (const level *)arg;
	const int n = l->d[2];
	const size_t N = (size_t)n, m = N + 1;
	double *dj = (double *)wsv, *gc = dj + 3 * m;
	float *ws = (float *)(gc + m), *g = ws + LINE_WS * m, *b = g + m, *cdf = b + m;
	int *il = (int *)(cdf + m);
	for (size_t i = i0; i < i1; i++) {
		if (l->pending) {
			float *restrict u = l->u + i * N;
			const float *step = l->step + i * N;
			for (int k = 0; k < n; k++) u[k] -= step[k] * l->scale;
		}
		const float *cb = l->cb ? l->cb + i * m : cdf;
		if (!l->cb) {
			moved_line(l, i, b, dj);
			cdf_line_f(b, n, cdf);
		}
		l->ssd[i] = line_ssd(l->ca + i * m, cb, l->u + i * N, g, n, l->g0, ws, l->cb ? NULL : il);
		if (!l->cb) motion_grad(l, i, b, dj, ws + 2 * m, ws + 5 * m, il, gc, l->motion + 12 * i);
		float *restrict acc = l->acc + i * N;
		const float mom = l->momentum;
		for (int k = 0; k < n; k++) acc[k] = mom * acc[k] + g[k];
	}
}
#ifdef SC_AVX2
SC_AVX2_FN static inline void moved_line_avx2(const level *l, size_t line, float *restrict b, double *restrict dj0, double *restrict dj1, double *restrict dj2) {
	const int *vd = l->vd, vd0 = vd[0], vd1 = vd[1], vd2 = vd[2], n = l->d[2];
	const size_t s0 = l->stride[0], s1 = l->stride[1], s2 = l->stride[2];
	const double x0 = (double)(line / (size_t)l->d[1]) * l->lstep[0] + l->origin[0];
	const double x1 = (double)(line % (size_t)l->d[1]) * l->lstep[1] + l->origin[1];
	const double z0 = l->origin[2], dz = l->lstep[2];
	double before[3], after[3];
	for (int i = 0; i < 3; i++) {
		before[i] = l->M[4 * i] * x0;
		after[i] = l->M[4 * i + 1] * x1;
		if (l->pe == 2) { before[i] += after[i]; after[i] = 0; }
	}
	const float *vol = l->vol;
	const __m256d vz0 = _mm256_set1_pd(z0), vdz = _mm256_set1_pd(dz), vone = _mm256_set1_pd(1.0), vramp = _mm256_setr_pd(0, 1, 2, 3);
	const __m256d vb0 = _mm256_set1_pd(before[0]), vb1 = _mm256_set1_pd(before[1]), vb2 = _mm256_set1_pd(before[2]);
	const __m256d va0_ = _mm256_set1_pd(after[0]), va1_ = _mm256_set1_pd(after[1]), va2_ = _mm256_set1_pd(after[2]);
	const __m256d vm02 = _mm256_set1_pd(l->M[2]), vm12 = _mm256_set1_pd(l->M[6]), vm22 = _mm256_set1_pd(l->M[10]);
	const __m256d vm03 = _mm256_set1_pd(l->M[3]), vm13 = _mm256_set1_pd(l->M[7]), vm23 = _mm256_set1_pd(l->M[11]);
	const __m256d vsp0 = _mm256_set1_pd(l->spacing[0]), vsp1 = _mm256_set1_pd(l->spacing[1]), vsp2 = _mm256_set1_pd(l->spacing[2]);
	const __m128i m1 = _mm_set1_epi32(-1);
	const __m128i lim0 = _mm_set1_epi32(vd0 - 1), lim1 = _mm_set1_epi32(vd1 - 1), lim2 = _mm_set1_epi32(vd2 - 1);
	const __m128i vs0 = _mm_set1_epi32((int)s0), vs1 = _mm_set1_epi32((int)s1), vs2 = _mm_set1_epi32((int)s2);
	int k = 0;
	for (; k + 4 <= n; k += 4) {
		const __m256d vx2 = _mm256_add_pd(_mm256_mul_pd(_mm256_add_pd(_mm256_set1_pd((double)k), vramp), vdz), vz0);
		const __m256d p0 = _mm256_div_pd(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vb0, _mm256_mul_pd(vm02, vx2)), va0_), vm03), vsp0);
		const __m256d p1 = _mm256_div_pd(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vb1, _mm256_mul_pd(vm12, vx2)), va1_), vm13), vsp1);
		const __m256d p2 = _mm256_div_pd(_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vb2, _mm256_mul_pd(vm22, vx2)), va2_), vm23), vsp2);
		const __m256d f0 = _mm256_floor_pd(p0), f1 = _mm256_floor_pd(p1), f2 = _mm256_floor_pd(p2);
		const __m128i a0 = _mm256_cvttpd_epi32(f0), a1 = _mm256_cvttpd_epi32(f1), a2 = _mm256_cvttpd_epi32(f2);
		const __m128i in0 = _mm_and_si128(_mm_cmpgt_epi32(a0, m1), _mm_cmpgt_epi32(lim0, a0));
		const __m128i in1 = _mm_and_si128(_mm_cmpgt_epi32(a1, m1), _mm_cmpgt_epi32(lim1, a1));
		const __m128i in2 = _mm_and_si128(_mm_cmpgt_epi32(a2, m1), _mm_cmpgt_epi32(lim2, a2));
		if (_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(in0, in1), in2)) == 0xFFFF) {
			const __m256d t0 = _mm256_sub_pd(p0, f0), t1 = _mm256_sub_pd(p1, f1), t2 = _mm256_sub_pd(p2, f2);
			const __m256d u0 = _mm256_sub_pd(vone, t0), u1 = _mm256_sub_pd(vone, t1), u2 = _mm256_sub_pd(vone, t2);
			const __m128i offv = _mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(a0, vs0), _mm_mullo_epi32(a1, vs1)), _mm_mullo_epi32(a2, vs2));
			uint32_t offsets[4];
			_mm_storeu_si128((__m128i *)offsets, offv);
			const float *q0 = vol + offsets[0], *q1 = vol + offsets[1];
			const float *q2 = vol + offsets[2], *q3 = vol + offsets[3];
			__m256d val = _mm256_setzero_pd(), gz = _mm256_setzero_pd(), gx = _mm256_setzero_pd(), gy = _mm256_setzero_pd();
			const __m256d xs[2] = { u0, t0 }, ys[2] = { u1, t1 }, zs[2] = { u2, t2 };
			const __m256d neg0 = _mm256_setzero_pd();
			for (int ci = 0; ci < 2; ci++) {
				const __m256d x = xs[ci], dx = ci ? vone : _mm256_sub_pd(neg0, vone);
				for (int cj = 0; cj < 2; cj++) {
					const __m256d y = ys[cj], xy = _mm256_mul_pd(x, y);
					const __m256d dy_ = ci ? y : _mm256_sub_pd(neg0, y);
					const __m256d dx_ = cj ? x : _mm256_sub_pd(neg0, x);
					const size_t base = (size_t)ci * s0 + (size_t)cj * s1;
					(void)dx;
					for (int ck = 0; ck < 2; ck++) {
						const size_t co = base + (size_t)ck * s2;
						const __m256d w = _mm256_cvtps_pd(_mm_set_ps(q3[co], q2[co], q1[co], q0[co]));
						const __m256d z = zs[ck];
						const __m256d zw = _mm256_mul_pd(z, w);
						val = _mm256_add_pd(val, _mm256_mul_pd(_mm256_mul_pd(xy, z), w));
						gz = _mm256_add_pd(gz, _mm256_mul_pd(ck ? xy : _mm256_sub_pd(neg0, xy), w));
						gx = _mm256_add_pd(gx, _mm256_mul_pd(_mm256_mul_pd(dy_, z), w));
						gy = _mm256_add_pd(gy, _mm256_mul_pd(_mm256_mul_pd(dx_, z), w));
						(void)zw;
					}
				}
			}
			_mm_storeu_ps(b + k, _mm256_cvtpd_ps(val));
			_mm256_storeu_pd(dj0 + k, gx);
			_mm256_storeu_pd(dj1 + k, gy);
			_mm256_storeu_pd(dj2 + k, gz);
		} else {
			for (int q = k; q < k + 4; q++) {
				const double x2 = q * dz + z0;
				int a[3]; double t[3], dj_t[3];
				for (int i = 0; i < 3; i++) {
					const double x = (before[i] + l->M[4 * i + 2] * x2 + after[i] + l->M[4 * i + 3]) / l->spacing[i];
					const double f = floor(x);
					a[i] = (int)f; t[i] = x - f;
				}
				sample_motion(vol, l->stride, vd, a, t, b + q, dj_t, 1);
				dj0[q] = dj_t[0]; dj1[q] = dj_t[1]; dj2[q] = dj_t[2];
			}
		}
	}
	for (; k < n; k++) {
		const double x2 = k * dz + z0;
		int a[3]; double t[3], dj_t[3];
		for (int i = 0; i < 3; i++) {
			const double x = (before[i] + l->M[4 * i + 2] * x2 + after[i] + l->M[4 * i + 3]) / l->spacing[i];
			const double f = floor(x);
			a[i] = (int)f; t[i] = x - f;
		}
		sample_motion(vol, l->stride, vd, a, t, b + k, dj_t, 1);
		dj0[k] = dj_t[0]; dj1[k] = dj_t[1]; dj2[k] = dj_t[2];
	}
}

SC_AVX2_FN static inline double hsum256_pd(__m256d v) {
	const __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
	double tmp[2]; _mm_storeu_pd(tmp, s2);
	return tmp[0] + tmp[1];
}

SC_AVX2_FN static inline void motion_grad_avx2(const level *l, size_t line, const float *b,
                                               const double *dj0, const double *dj1, const double *dj2,
                                               const float *gcm, const float *w, const int *il,
                                               double *restrict gc, double *restrict gm) {
	const int n = l->d[2];
	const double x0 = (double)(line / (size_t)l->d[1]) * l->lstep[0] + l->origin[0];
	const double x1 = (double)(line % (size_t)l->d[1]) * l->lstep[1] + l->origin[1];
	const double z0 = l->origin[2], dz = l->lstep[2];
	const double inv0 = 1.0 / l->spacing[0], inv1 = 1.0 / l->spacing[1], inv2 = 1.0 / l->spacing[2];
	memset(gc, 0, sizeof(double) * (size_t)(n + 1));
	for (int e = 0; e <= n; e++) {
		const double g = (double)gcm[e], we = (double)w[e];
		gc[il[e]] -= g * (1.0 - we);
		gc[il[e] + 1] -= g * we;
	}
	double acc = 0;
	for (int k = n - 1; k >= 0; k--) { acc += gc[k + 1]; gc[k + 1] = acc; }
	__m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd(), vs2 = _mm256_setzero_pd();
	__m256d vz0 = _mm256_setzero_pd(), vz1 = _mm256_setzero_pd(), vz2 = _mm256_setzero_pd();
	const __m256d vzero = _mm256_setzero_pd(), vramp = _mm256_setr_pd(0, 1, 2, 3);
	const __m256d vdz = _mm256_set1_pd(dz), vz0s = _mm256_set1_pd(z0);
	const __m256d vi0 = _mm256_set1_pd(inv0), vi1 = _mm256_set1_pd(inv1), vi2 = _mm256_set1_pd(inv2);
	int k = 0;
	for (; k + 4 <= n; k += 4) {
		const __m256d vb = _mm256_cvtps_pd(_mm_loadu_ps(b + k));
		const __m256d mask = _mm256_cmp_pd(vb, vzero, _CMP_GE_OQ);
		const __m256d va = _mm256_and_pd(mask, _mm256_loadu_pd(gc + k + 1));
		const __m256d vx2 = _mm256_add_pd(_mm256_mul_pd(_mm256_add_pd(_mm256_set1_pd((double)k), vramp), vdz), vz0s);
		const __m256d gb0 = _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(dj0 + k)), vi0);
		const __m256d gb1 = _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(dj1 + k)), vi1);
		const __m256d gb2 = _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(dj2 + k)), vi2);
		vs0 = _mm256_add_pd(vs0, gb0); vz0 = _mm256_add_pd(vz0, _mm256_mul_pd(gb0, vx2));
		vs1 = _mm256_add_pd(vs1, gb1); vz1 = _mm256_add_pd(vz1, _mm256_mul_pd(gb1, vx2));
		vs2 = _mm256_add_pd(vs2, gb2); vz2 = _mm256_add_pd(vz2, _mm256_mul_pd(gb2, vx2));
	}
	double s0 = hsum256_pd(vs0), s1 = hsum256_pd(vs1), s2 = hsum256_pd(vs2);
	double sz0 = hsum256_pd(vz0), sz1 = hsum256_pd(vz1), sz2 = hsum256_pd(vz2);
	for (; k < n; k++) {
		if (b[k] < 0) continue;
		const double x2 = k * dz + z0, a = gc[k + 1];
		const double gb0 = a * dj0[k] * inv0, gb1 = a * dj1[k] * inv1, gb2 = a * dj2[k] * inv2;
		s0 += gb0; sz0 += gb0 * x2;
		s1 += gb1; sz1 += gb1 * x2;
		s2 += gb2; sz2 += gb2 * x2;
	}
	gm[0] = s0 * x0; gm[1] = s0 * x1; gm[2] = sz0; gm[3] = s0;
	gm[4] = s1 * x0; gm[5] = s1 * x1; gm[6] = sz1; gm[7] = s1;
	gm[8] = s2 * x0; gm[9] = s2 * x1; gm[10] = sz2; gm[11] = s2;
}

SC_AVX2_FN static inline void step_line_avx2(float *restrict u, const float *step, float sc, int n) {
	const __m256 vsc = _mm256_set1_ps(sc);
	int k = 0;
	for (; k + 8 <= n; k += 8)
		_mm256_storeu_ps(u + k, _mm256_sub_ps(_mm256_loadu_ps(u + k), _mm256_mul_ps(_mm256_loadu_ps(step + k), vsc)));
	for (; k < n; k++) u[k] -= step[k] * sc;
}
SC_AVX2_FN static void grad_task_avx2(size_t i0, size_t i1, void *arg, void *wsv) {
	const level *l = (const level *)arg;
	const int n = l->d[2];
	const size_t N = (size_t)n, m = N + 1;
	double *dj0 = (double *)wsv, *dj1 = dj0 + m, *dj2 = dj1 + m, *gc = dj2 + m;
	float *ws = (float *)(gc + m), *g = ws + LINE_WS * m, *b = g + m, *cdf = b + m;
	int *il = (int *)(cdf + m);
	const float mom = l->momentum;
	const __m256 vmom = _mm256_set1_ps(mom);
	if (l->cb) {
		for (size_t i = i0; i < i1; i++) {
			if (l->pending) step_line_avx2(l->u + i * N, l->step + i * N, l->scale, n);
			l->ssd[i] = line_ssd_avx2_core(l->ca + i * m, l->cb + i * m, l->u + i * N, g, n, l->g0, ws, il, 0);
			float *restrict acc = l->acc + i * N;
			int k = 0;
			for (; k + 8 <= n; k += 8)
				_mm256_storeu_ps(acc + k, _mm256_add_ps(_mm256_mul_ps(vmom, _mm256_loadu_ps(acc + k)), _mm256_loadu_ps(g + k)));
			for (; k < n; k++) acc[k] = mom * acc[k] + g[k];
		}
		return;
	}
	for (size_t i = i0; i < i1; i++) {
		if (l->pending) step_line_avx2(l->u + i * N, l->step + i * N, l->scale, n);
		moved_line_avx2(l, i, b, dj0, dj1, dj2);
		cdf_line_f(b, n, cdf);
		l->ssd[i] = line_ssd_avx2_core(l->ca + i * m, cdf, l->u + i * N, g, n, l->g0, ws, il, 1);
		motion_grad_avx2(l, i, b, dj0, dj1, dj2, ws + 2 * m, ws + 5 * m, il, gc, l->motion + 12 * i);
		float *restrict acc = l->acc + i * N;
		int k = 0;
		for (; k + 8 <= n; k += 8)
			_mm256_storeu_ps(acc + k, _mm256_add_ps(_mm256_mul_ps(vmom, _mm256_loadu_ps(acc + k)), _mm256_loadu_ps(g + k)));
		for (; k < n; k++) acc[k] = mom * acc[k] + g[k];
	}
}
#endif

static void update_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const size_t n = (size_t)l->d[2];
	(void)ws;
	for (size_t k = i0 * n; k < i1 * n; k++) l->u[k] -= l->step[k] * l->scale;
}
#ifdef SC_AVX2
SC_AVX2_FN static void update_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const size_t n = (size_t)l->d[2], end = i1 * n;
	const float sc = l->scale;
	const __m256 vsc = _mm256_set1_ps(sc);
	float *restrict u = l->u;
	const float *step = l->step;
	(void)ws;
	size_t k = i0 * n;
	for (; k + 8 <= end; k += 8)
		_mm256_storeu_ps(u + k, _mm256_sub_ps(_mm256_loadu_ps(u + k), _mm256_mul_ps(_mm256_loadu_ps(step + k), vsc)));
	for (; k < end; k++) u[k] -= step[k] * sc;
}
#endif

static inline float flux(float d, float delta) {
	const float t = d / delta;
	return (1.0f / sqrtf(1.0f + t * t)) * d;
}
// One Perona-Malik step across PE.
static void denoise_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const int n = l->d[2], d0 = l->d[0], d1 = l->d[1];
	const float delta = l->delta;
	(void)ws;
	// The completed update leaves step free to hold the preceding row's flux.
	float *restrict left = l->step + i0 * (size_t)n;
	for (size_t q = i0; q < i1; q++) {
		const int i = (int)(q / (size_t)d1), j = (int)(q % (size_t)d1);
		const float *u = l->in + q * (size_t)n;
		// a neighbor outside is the voxel itself: no flux
		const float *up = i < d0 - 1 ? u + (size_t)d1 * (size_t)n : u, *dn = i ? u - (size_t)d1 * (size_t)n : u;
		const float *rt = j < d1 - 1 ? u + n : u;
		if (q == i0) {
			const float *lf = j ? u - n : u;
			for (int k = 0; k < n; k++) left[k] = flux(u[k] - lf[k], delta);
		}
		float *restrict o = l->out + q * (size_t)n;
		for (int k = 0; k < n; k++) {
			const float right = flux(rt[k] - u[k], delta);
			o[k] = u[k] + 0.2f * (flux(up[k] - u[k], delta) - flux(u[k] - dn[k], delta) + right - left[k]);
			left[k] = right;
		}
	}
}
#ifdef SC_AVX2
SC_AVX2_FN static inline __m256 flux_avx2(__m256 d, __m256 delta, __m256 one) {
	const __m256 t = _mm256_div_ps(d, delta);
	return _mm256_mul_ps(_mm256_div_ps(one, _mm256_sqrt_ps(_mm256_add_ps(one, _mm256_mul_ps(t, t)))), d);
}
SC_AVX2_FN static void denoise_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const int n = l->d[2], d0 = l->d[0], d1 = l->d[1];
	const float delta = l->delta;
	const __m256 vdelta = _mm256_set1_ps(delta), v02 = _mm256_set1_ps(0.2f), one = _mm256_set1_ps(1.0f);
	(void)ws;
	float *restrict left = l->step + i0 * (size_t)n;
	for (size_t q = i0; q < i1; q++) {
		const int i = (int)(q / (size_t)d1), j = (int)(q % (size_t)d1);
		const float *u = l->in + q * (size_t)n;
		const float *up = i < d0 - 1 ? u + (size_t)d1 * (size_t)n : u, *dn = i ? u - (size_t)d1 * (size_t)n : u;
		const float *rt = j < d1 - 1 ? u + n : u;
		if (q == i0) {
			const float *lf = j ? u - n : u;
			for (int k = 0; k < n; k++) left[k] = flux(u[k] - lf[k], delta);
		}
		float *restrict o = l->out + q * (size_t)n;
		int k = 0;
		for (; k + 8 <= n; k += 8) {
			const __m256 vu = _mm256_loadu_ps(u + k);
			const __m256 f0 = flux_avx2(_mm256_sub_ps(_mm256_loadu_ps(up + k), vu), vdelta, one);
			const __m256 f1 = flux_avx2(_mm256_sub_ps(vu, _mm256_loadu_ps(dn + k)), vdelta, one);
			const __m256 f2 = flux_avx2(_mm256_sub_ps(_mm256_loadu_ps(rt + k), vu), vdelta, one);
			const __m256 f3 = _mm256_loadu_ps(left + k);
			_mm256_storeu_ps(left + k, f2);
			const __m256 div = _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(f0, f1), f2), f3);
			_mm256_storeu_ps(o + k, _mm256_add_ps(vu, _mm256_mul_ps(v02, div)));
		}
		for (; k < n; k++) {
			const float right = flux(rt[k] - u[k], delta);
			o[k] = u[k] + 0.2f * (flux(up[k] - u[k], delta) - flux(u[k] - dn[k], delta) + right - left[k]);
			left[k] = right;
		}
	}
}
#endif

// ---------------------------------------------------------------- rigid motion

typedef struct { double x[5], m[5], v[5], lr[5]; int t; const double *center; } rigid; // rotation, translation across PE

static void rigid_matrix(const sc_geom *g, const rigid *r, double A[16], double dR[3][9]) {
	double R[9], t[3] = { 0, 0, 0 };
	sc_rotation(r->x, R, dR);
	t[g->ax[0]] = r->x[3];
	t[g->ax[1]] = r->x[4];
	memset(A, 0, 16 * sizeof(double));
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) A[4 * i + j] = R[3 * i + j];
		A[4 * i + 3] = t[i] + r->center[i] - (R[3 * i] * r->center[0] + R[3 * i + 1] * r->center[1] + R[3 * i + 2] * r->center[2]);
	}
	A[15] = 1;
}

// Adam. G: 3 x 4 gradient in M, with PE-last columns.
static void rigid_step(const sc_geom *g, rigid *r, const double G[12], double dR[3][9]) {
	double gr[5];
	for (int k = 0; k < 3; k++) {
		double v[9];
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++) v[3 * i + j] = (G[4 * i + g->pos[j]] - G[4 * i + 3] * r->center[j]) * dR[k][3 * i + j];
		// NumPy's pairwise sum over the nine entries of the rotation gradient.
		gr[k] = (((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))) + v[8];
	}
	gr[3] = G[4 * g->ax[0] + 3];
	gr[4] = G[4 * g->ax[1] + 3];
	r->t++;
	const double c1 = 1 - pow(0.9, r->t), c2 = sqrt(1 - pow(0.999, r->t));
	for (int k = 0; k < 5; k++) {
		r->m[k] += (1 - 0.9) * (gr[k] - r->m[k]);
		r->v[k] = 0.999 * r->v[k] + (1 - 0.999) * gr[k] * gr[k];
		r->x[k] -= r->lr[k] / c1 * r->m[k] / (sqrt(r->v[k]) / c2 + 1e-8);
	}
}

// ---------------------------------------------------------------- levels

static int run_level(const sc_geom *g, level *l, const sc_level *s, const sc_fluid_opts *o, rigid *rg, float *tmp,
                     sc_pool *p, int *nit) {
	const size_t nl = (size_t)l->d[0] * (size_t)l->d[1], nv = nl * (size_t)l->d[2];
	const double den = 4.0 * (double)nv, sig[3] = { s->sig_cross, s->sig_cross, sc_max(s->sig_pe, o->pe_sigma_min) };
	l->g0 = (float)(1.0 / den);
	l->momentum = (float)o->momentum;
	memset(l->acc, 0, nv * sizeof(float));
	double best = INFINITY, ssd = 0;
	int since = 0, it = 0;
	const sc_task grad_fn =
#ifdef SC_AVX2
		sc_avx2() ? grad_task_avx2 : grad_task;
#else
		grad_task;
#endif
	const sc_task upd_fn =
#ifdef SC_AVX2
		sc_avx2() ? update_task_avx2 : update_task;
#else
		update_task;
#endif
	const sc_task den_fn =
#ifdef SC_AVX2
		sc_avx2() ? denoise_task_avx2 : denoise_task;
#else
		denoise_task;
#endif
	while (it < s->steps * o->max_scale) {
		double A[16], dR[3][9];
		if (rg) {
			rigid_matrix(g, rg, A, dR);
			for (int i = 0; i < 3; i++) {
				for (int j = 0; j < 3; j++) l->M[4 * i + j] = A[4 * i + g->ax[j]];
				l->M[4 * i + 3] = A[4 * i + 3];
			}
		}
		if (!sc_parallel(p, nl, grad_fn, l, grad_ws(l->d[2]))) return 0;
		ssd = 0;
		for (size_t i = 0; i < nl; i++) ssd += l->ssd[i];
		ssd /= den;
		if (rg) {
			double G[12] = { 0 };
			for (size_t i = 0; i < nl; i++)
				for (int q = 0; q < 12; q++)
					G[q] += l->motion[12 * i + (size_t)q];
			rigid_step(g, rg, G, dR);
		}
		double top = 0;
		if (!sc_gauss_into_max_f(l->acc, l->step, tmp, l->d, sig, g->pos, SC_NEAREST, p, &top)) return 0;
		l->scale = top > 1e-12 ? (float)s->max_step / (float)top : 1.0f;
		l->pending = 1;
		it++;
		if (it % DENOISE_EVERY == 0) {
			sc_parallel(p, nl, upd_fn, l, 0);
			l->pending = 0;
			for (int k = 0; k < DENOISE_ITERS; k++) { // an even count, so u ends where it began
				l->in = k % 2 ? tmp : l->u;
				l->out = k % 2 ? l->u : tmp;
				sc_parallel(p, nl, den_fn, l, 0);
			}
		}
		if (ssd < best * (1.0 - TOL)) { best = ssd; since = 0; }
		else if (++since >= o->patience) break;
	}
	if (l->pending) sc_parallel(p, nl, upd_fn, l, 0);
	l->pending = 0;
	*nit = it;
	return 1;
}

// Line sums, then float copies of the scaled images and the field; and back, and scaling by a level's factor.
typedef struct { const double *a, *b; double *sums, sf; float *as, *bs, *u; double *field; int n; float k; } fprep;
static void line_sum_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fprep *c = (const fprep *)arg;
	(void)ws;
	for (size_t l = i0; l < i1; l++) {
		const double *a = c->a + l * (size_t)c->n, *b = c->b + l * (size_t)c->n;
		double sa = 0, sb = 0;
		for (int j = 0; j < c->n; j++) { sa += a[j]; sb += b[j]; }
		c->sums[2 * l] = sa;
		c->sums[2 * l + 1] = sb;
	}
}
static void to_float_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fprep *c = (const fprep *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) { c->as[i] = (float)(c->a[i] * c->sf); c->bs[i] = (float)(c->b[i] * c->sf); c->u[i] = (float)c->field[i]; }
}
static void to_double_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fprep *c = (const fprep *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) c->field[i] = (double)c->u[i];
}
static void times_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fprep *c = (const fprep *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) c->u[i] *= c->k;
}
static void divide_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fprep *c = (const fprep *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) c->u[i] /= c->k;
}

sc_status sc_fluid(const sc_geom *g, const double *a, const double *b, double *field, const sc_fluid_opts *o,
                   sc_pool *p, double A[16], int *nit) {
	const size_t nv = g->nv, nl = g->nline;
	const int joint = o->center != NULL;
	float *f = SC_NEW(float, (joint ? 10 : 9) * nv + 2 * nl);
	double *t = SC_NEW(double, 2 * nv + (joint ? 13 : 1) * nl);
	sc_status st = SC_ERR_MEM;
	if (!f || !t) goto done;
	double mean = 0, mb = 0;
	// Bound summation error before rounding the normalized signal to float32.
	fprep fp = { a, b, t, 0, NULL, NULL, NULL, field, g->d[2], 1 };
	sc_parallel(p, nl, line_sum_task, &fp, 0);
	for (size_t i = 0; i < nl; i++) { mean += t[2 * i]; mb += t[2 * i + 1]; }
	mean = 0.5 * (mean / (double)nv + mb / (double)nv);
	st = SC_ERR_DATA;
	if (!(mean > 0)) goto done;
	st = SC_ERR_MEM;
	const double sf = 100.0 / mean;
	float *as = f, *bs = as + nv, *u = bs + nv, *lu = u + nv, *acc = lu + nv, *step = acc + nv, *tmp = step + nv;
	float *ca = tmp + nv, *vol = ca + 2 * (nv + nl);
	fp.sf = sf; fp.as = as; fp.bs = bs; fp.u = u;
	sc_parallel(p, nv, to_float_task, &fp, 0);
	rigid rg = { .center = o->center };

	for (int v = 0; v < o->nlv; v++) {
		const sc_level *s = &o->lv[v];
		level l = { .u = lu, .acc = acc, .step = step, .ca = ca, .ssd = t + 2 * nv,
		            .vol = vol, .pe = g->ax[2], .motion = t + 2 * nv + nl };
		l.stride[g->ax[0]] = (size_t)g->d[1] * g->d[2];
		l.stride[g->ax[1]] = g->d[2];
		l.stride[g->ax[2]] = 1;
		double sig[3], full[3];
		for (int q = 0; q < 3; q++) {
			full[q] = sc_fwhm_sigma(s->fwhm) / g->vox[q];
			sig[q] = full[q] / s->ss;
			l.spacing[g->ax[q]] = g->vox[q];
			l.vd[g->ax[q]] = g->d[q];
			l.lstep[q] = g->vox[q] * s->ss;
			l.origin[q] = (s->ss - 1) / 2.0 * g->vox[q];
		}
		sc_block_dims(g->d, s->ss, l.d);
		const size_t ln = (size_t)l.d[0] * (size_t)l.d[1];
		const size_t lv = ln * (size_t)l.d[2];
		if (!joint) l.cb = ca + lv + ln;
		const float *src[3] = { as, bs, u };
		int ok = 1;
		for (int q = 0; ok && q < 3; q++) {
			if (joint && q == 1) { // moved from the full grid: on a level's own grid zero motion is a false optimum
				memcpy(vol, bs, nv * sizeof(float));
				ok = sc_gauss_f(vol, tmp, g->d, full, g->pos, SC_NEAREST, p);
				continue;
			}
			sc_block_mean_f(src[q], g, s->ss, q < o->nifti_inputs, lu, p);
			ok = sc_gauss_f(lu, tmp, l.d, sig, g->pos, SC_NEAREST, p);
			if (q == 2) break;
			l.in = lu;
			l.out = q ? ca + lv + ln : ca;
			sc_parallel(p, ln, cdf_task, &l, 0);
		}
		if (!ok) goto done;
		fprep fl = { .u = lu, .k = (float)s->ss };
		sc_parallel(p, lv, divide_task, &fl, 0);
		l.delta = (float)sc_max(1.5 * sc_cross_grad_sd_f(lu, l.d, t, p), 0.05);
		if (joint) {
			memset(rg.m, 0, sizeof(rg.m));
			memset(rg.v, 0, sizeof(rg.v));
			rg.t = 0;
			for (int q = 0; q < 5; q++) rg.lr[q] = (q < 3 ? 3e-4 : 0.05) * s->ss;
		}
		int n1;
		if (o->gpu && !joint) {
			const double ss[3] = { s->sig_cross, s->sig_cross, sc_max(s->sig_pe, o->pe_sigma_min) };
			const sc_gpu_params gp = { ss, g->pos, l.delta, (float)o->momentum, (float)s->max_step, s->steps * o->max_scale, o->patience, DENOISE_EVERY, DENOISE_ITERS, TOL };
			if (!sc_gpu_level(l.d, ca, lu, &gp, &n1)) { st = SC_ERR_GPU; goto done; }
		} else if (!run_level(g, &l, s, o, joint ? &rg : NULL, tmp, p, &n1)) goto done;
		if (nit) nit[v] = n1;
		if (s->ss > 1) {
			sc_upsample_f(lu, l.d, s->ss, u, g, p);
			fprep fu = { .u = u, .k = (float)s->ss };
			sc_parallel(p, nv, times_task, &fu, 0);
		} else memcpy(u, lu, nv * sizeof(float));
	}
	sc_parallel(p, nv, to_double_task, &fp, 0);
	if (o->project && sc_project_bound(g, field, 1) < 0) goto done;
	if (joint) { double dR[3][9]; rigid_matrix(g, &rg, A, dR); }
	st = SC_OK;
done:
	free(f);
	free(t);
	return st;
}

// ---------------------------------------------------------------- invertibility

// Least-squares non-decreasing fit (pool adjacent violators) of
// s * y + ramp, written back in the coordinates of y. ws: 2n.
static void isotonic(double *y, double s, double c, int n, double *ws) {
	double *val = ws, *wt = ws + n;
	int m = 0;
	for (int i = 0; i < n; i++) {
		double sum = s * y[i] + c * i, count = 1;
		if (m && val[m - 1] >= sum) {
			// Pool forward before backtracking, as in SciPy's isotonic regression.
			m--;
			sum = v4_fma(sum, val[m], wt[m]);
			count += wt[m];
			while (i + 1 < n && s * y[i + 1] + c * (i + 1) <= sum / count) {
				i++;
				sum += s * y[i] + c * i;
				count++;
			}
			while (m && val[m - 1] >= sum / count) {
				m--;
				sum = v4_fma(sum, val[m], wt[m]);
				count += wt[m];
			}
		}
		val[m] = sum / count;
		wt[m++] = count;
	}
	for (int k = 0, i = 0; k < m; k++)
		for (int e = i + (int)wt[k]; i < e; i++) y[i] = s * (val[k] - c * i);
}

static double worst_diff(const double *y, int n) {
	double w = 0;
	for (int i = 1; i < n; i++) w = sc_max(w, fabs(y[i] - y[i - 1]));
	return w;
}
static void shrink(double *y, int n, double f) {
	double m = 0;
	for (int i = 0; i < n; i++) m += y[i];
	m /= n;
	for (int i = 0; i < n; i++) y[i] = m + (y[i] - m) * f;
}

// Projection of a line onto |y[i + 1] - y[i]| <= FOLD_BOUND. Returns 1 if changed. ws: 6n.
static int sc_project_line(double *y, int n, int float32, double *ws) {
	const double c = FOLD_BOUND;
	int bad = 0, lo = 0, hi = 0;
	for (int i = 1; i < n; i++) {
		const double d = y[i] - y[i - 1];
		bad |= float32 ? fabsf((float)y[i] - (float)y[i - 1]) > (float)(c + 1e-5) : fabs(d) > c + 1e-5;
		lo |= d < -c;
		hi |= d > c;
	}
	if (!bad) return 0;
	if (lo && !hi) isotonic(y, 1, c, n, ws);
	else if (hi && !lo) isotonic(y, -1, c, n, ws);
	else { // both bounds active: Dykstra's alternation
		double *p = ws + 2 * n, *q = p + n, *a = q + n, *next = a + n;
		memset(p, 0, 2 * sizeof(double) * (size_t)n);
		for (int it = 0; it < 500; it++) {
			double moved = 0;
			for (int i = 0; i < n; i++) a[i] = y[i] + p[i];
			isotonic(a, 1, c, n, ws);
			for (int i = 0; i < n; i++) { p[i] = y[i] + p[i] - a[i]; next[i] = a[i] + q[i]; }
			isotonic(next, -1, c, n, ws);
			for (int i = 0; i < n; i++) {
				q[i] = a[i] + q[i] - next[i];
				moved = sc_max(moved, fabs(next[i] - y[i]));
				y[i] = next[i];
			}
			if (moved < 1e-7 && worst_diff(y, n) <= c + 1e-9) break;
		}
	}
	const double w = worst_diff(y, n);
	if (w > c + 1e-9) shrink(y, n, c / w); // not converged
	if (float32) for (int i = 0; i < n; i++) y[i] = (double)(float)y[i];
	return 1;
}

int sc_project_bound(const sc_geom *g, double *field, int float32) {
	double *ws = SC_NEW(double, 6 * (size_t)g->d[2]);
	int changed = 0;
	if (!ws) return -1;
	for (size_t i = 0; i < g->nline; i++) changed += sc_project_line(field + i * (size_t)g->d[2], g->d[2], float32, ws);
	free(ws);
	return changed;
}
