// sc_charb.c -- Stage 3, Charbonnier regularization of the transport field:
// half-quadratic IRLS, each step solved by conjugate gradients with the
// constant-weight operator, inverted by FFT, as preconditioner.
#include "sc_core.h"
#include "sc_simd.h"

typedef double pair __attribute__((vector_size(16))); // two lanes, as Neon and SSE2 hold them

#define NEDGE 9 // 3 axial and 6 diagonal differences; each joins voxel x + lo to x + hi
static const signed char edge_lo[NEDGE][3] = { {0,0,0}, {0,0,0}, {0,0,0}, {0,0,0}, {0,1,0}, {0,0,0}, {0,0,1}, {0,0,0}, {0,0,1} };
static const signed char edge_hi[NEDGE][3] = { {1,0,0}, {0,1,0}, {0,0,1}, {1,1,0}, {1,0,0}, {1,0,1}, {1,0,0}, {0,1,1}, {0,1,0} };

// Count the same differences that fill emits, including when subtraction yields NaN.
#define CROSS_GRAD_SD(NAME, REAL, MAD) \
typedef struct { const REAL *u; const int *d; size_t s0, s1; size_t *off0, *off1; double *tmp; } NAME##_ctx; \
static void NAME##_count(size_t i0, size_t i1, void *arg, void *ws) { \
	const NAME##_ctx *c = (const NAME##_ctx *)arg; \
	const size_t s0 = c->s0, s1 = c->s1; \
	(void)ws; \
	for (size_t i = i0; i < i1; i++) { \
		const REAL *r = c->u + i * s0; \
		size_t m0 = 0, m1 = 0; \
		if ((int)i + 1 < c->d[0]) \
			for (size_t q = 0; q < s0; q++) m0 += (r[q + s0] - r[q]) != 0; \
		for (size_t q = 0; q + s1 < s0; q++) m1 += (r[q + s1] - r[q]) != 0; \
		c->off0[i] = m0; c->off1[i] = m1; \
	} \
} \
static void NAME##_fill(size_t i0, size_t i1, void *arg, void *ws) { \
	const NAME##_ctx *c = (const NAME##_ctx *)arg; \
	const size_t s0 = c->s0, s1 = c->s1; \
	(void)ws; \
	for (size_t i = i0; i < i1; i++) { \
		const REAL *r = c->u + i * s0; \
		if ((int)i + 1 < c->d[0]) { \
			double *o = c->tmp + c->off0[i]; \
			for (size_t q = 0; q < s0; q++) { const REAL v = r[q + s0] - r[q]; if (v != 0) *o++ = (double)v; } \
		} \
		double *o = c->tmp + c->off1[i]; \
		for (size_t q = 0; q + s1 < s0; q++) { const REAL v = r[q + s1] - r[q]; if (v != 0) *o++ = (double)v; } \
	} \
} \
double NAME(const REAL *u, const int d[3], double *tmp, sc_pool *p) { \
	const size_t s0 = (size_t)d[1] * (size_t)d[2], s1 = (size_t)d[2], nv = (size_t)d[0] * s0; \
	size_t *offs = p && nv >= 32768 ? SC_NEW(size_t, 2 * (size_t)d[0]) : NULL; \
	if (offs) { \
		NAME##_ctx c = { u, d, s0, s1, offs, offs + d[0], tmp }; \
		sc_parallel(p, (size_t)d[0], NAME##_count, &c, 0); \
		size_t m = 0; \
		for (int i = 0; i < d[0]; i++) { const size_t k = c.off0[i]; c.off0[i] = m; m += k; } \
		for (int i = 0; i < d[0]; i++) { const size_t k = c.off1[i]; c.off1[i] = m; m += k; } \
		sc_parallel(p, (size_t)d[0], NAME##_fill, &c, 0); \
		free(offs); \
		return m < 10 ? 0.0 : MAD(tmp, m, p); \
	} \
	size_t m = 0; \
	for (size_t q = 0; q + s0 < nv; q++) { tmp[m] = (double)(u[q + s0] - u[q]); m += tmp[m] != 0; } \
	for (int i = 0; i < d[0]; i++) { \
		const REAL *r = u + (size_t)i * s0; \
		for (size_t q = 0; q + s1 < s0; q++) { tmp[m] = (double)(r[q + s1] - r[q]); m += tmp[m] != 0; } \
	} \
	return m < 10 ? 0.0 : MAD(tmp, m, p); \
}
#ifdef SC_AVX2
typedef struct { const double *u; const int *d; size_t s0, s1; size_t *off0, *off1; double *tmp; } cgsd_d_ctx;
SC_AVX2_FN static void cgsd_d_count_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const cgsd_d_ctx *c = (const cgsd_d_ctx *)arg;
	const size_t s0 = c->s0, s1 = c->s1;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const double *r = c->u + i * s0;
		size_t m0 = 0, m1 = 0;
		if ((int)i + 1 < c->d[0]) {
			size_t q = 0;
			for (; q + 4 <= s0; q += 4)
				m0 += (size_t)__builtin_popcount((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_sub_pd(_mm256_loadu_pd(r + q + s0), _mm256_loadu_pd(r + q)), _mm256_setzero_pd(), _CMP_NEQ_UQ)));
			for (; q < s0; q++) m0 += (r[q + s0] - r[q]) != 0;
		}
		{
			size_t q = 0;
			for (; q + 4 + s1 <= s0; q += 4)
				m1 += (size_t)__builtin_popcount((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_mm256_sub_pd(_mm256_loadu_pd(r + q + s1), _mm256_loadu_pd(r + q)), _mm256_setzero_pd(), _CMP_NEQ_UQ)));
			for (; q + s1 < s0; q++) m1 += (r[q + s1] - r[q]) != 0;
		}
		c->off0[i] = m0; c->off1[i] = m1;
	}
}
SC_AVX2_FN static void cgsd_d_fill_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const cgsd_d_ctx *c = (const cgsd_d_ctx *)arg;
	const size_t s0 = c->s0, s1 = c->s1;
	const __m256d z = _mm256_setzero_pd();
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const double *r = c->u + i * s0;
		if ((int)i + 1 < c->d[0]) {
			double *o = c->tmp + c->off0[i];
			size_t q = 0;
			for (; q + 4 <= s0; q += 4) {
				const __m256d d = _mm256_sub_pd(_mm256_loadu_pd(r + q + s0), _mm256_loadu_pd(r + q));
				const int mask = _mm256_movemask_pd(_mm256_cmp_pd(d, z, _CMP_NEQ_UQ));
				if (mask == 0xF) { _mm256_storeu_pd(o, d); o += 4; }
				else if (mask) {
					double t[4]; _mm256_storeu_pd(t, d);
					if (mask & 1) *o++ = t[0];
					if (mask & 2) *o++ = t[1];
					if (mask & 4) *o++ = t[2];
					if (mask & 8) *o++ = t[3];
				}
			}
			for (; q < s0; q++) { const double v = r[q + s0] - r[q]; if (v != 0) *o++ = v; }
		}
		{
			double *o = c->tmp + c->off1[i];
			size_t q = 0;
			for (; q + 4 + s1 <= s0; q += 4) {
				const __m256d d = _mm256_sub_pd(_mm256_loadu_pd(r + q + s1), _mm256_loadu_pd(r + q));
				const int mask = _mm256_movemask_pd(_mm256_cmp_pd(d, z, _CMP_NEQ_UQ));
				if (mask == 0xF) { _mm256_storeu_pd(o, d); o += 4; }
				else if (mask) {
					double t[4]; _mm256_storeu_pd(t, d);
					if (mask & 1) *o++ = t[0];
					if (mask & 2) *o++ = t[1];
					if (mask & 4) *o++ = t[2];
					if (mask & 8) *o++ = t[3];
				}
			}
			for (; q + s1 < s0; q++) { const double v = r[q + s1] - r[q]; if (v != 0) *o++ = v; }
		}
	}
}
#endif

CROSS_GRAD_SD(sc_cross_grad_sd_f, float, sc_mad_sd_f)
CROSS_GRAD_SD(sc_cross_grad_sd_d_base, double, sc_mad_sd)

double sc_cross_grad_sd_d(const double *u, const int d[3], double *tmp, sc_pool *p) {
#ifdef SC_AVX2
	const size_t s0 = (size_t)d[1] * (size_t)d[2], s1 = (size_t)d[2], nv = (size_t)d[0] * s0;
	if (p && nv >= 32768 && sc_avx2()) {
		size_t *offs = SC_NEW(size_t, 2 * (size_t)d[0]);
		if (offs) {
			cgsd_d_ctx c = { u, d, s0, s1, offs, offs + d[0], tmp };
			sc_parallel(p, (size_t)d[0], cgsd_d_count_avx2, &c, 0);
			size_t m = 0;
			for (int i = 0; i < d[0]; i++) { const size_t k = c.off0[i]; c.off0[i] = m; m += k; }
			for (int i = 0; i < d[0]; i++) { const size_t k = c.off1[i]; c.off1[i] = m; m += k; }
			sc_parallel(p, (size_t)d[0], cgsd_d_fill_avx2, &c, 0);
			free(offs);
			return m < 10 ? 0.0 : sc_mad_sd(tmp, m, p);
		}
	}
#endif
	return sc_cross_grad_sd_d_base(u, d, tmp, p);
}

// First differences along one axis that end on a valid line.
typedef struct { const double *f; const unsigned char *valid; const int *d; size_t s[3]; int ax; size_t *offs; double *t; } vdiff_ctx;
static void vdiff_fill_task(size_t i0, size_t i1, void *arg, void *ws) {
	const vdiff_ctx *c = (const vdiff_ctx *)arg;
	const int *d = c->d, ax = c->ax, j0 = ax == 1, k0 = ax == 2;
	const ptrdiff_t back = (ptrdiff_t)c->s[ax];
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		if (ax == 0 && i == 0) continue;
		double *o = c->t + c->offs[i];
		for (int j = j0; j < d[1]; j++) {
			if (!c->valid[i * (size_t)d[1] + (size_t)j]) continue;
			const double *r = c->f + i * c->s[0] + (size_t)j * c->s[1];
			for (int k = k0; k < d[2]; k++) *o++ = r[k] - r[(ptrdiff_t)k - back];
		}
	}
}
static size_t valid_diffs(const double *f, const unsigned char *valid, const int d[3], int ax, double *t, sc_pool *p) {
	const size_t s[3] = { (size_t)d[1] * (size_t)d[2], (size_t)d[2], 1 };
	if (p && (size_t)d[0] * s[0] >= 32768) {
		size_t *offs = SC_NEW(size_t, (size_t)d[0]);
		if (offs) {
			size_t m = 0;
			const size_t len = (size_t)(d[2] - (ax == 2));
			for (int i = 0; i < d[0]; i++) {
				offs[i] = m;
				if (ax == 0 && i == 0) continue;
				for (int j = ax == 1; j < d[1]; j++)
					if (valid[(size_t)i * (size_t)d[1] + (size_t)j]) m += len;
			}
			vdiff_ctx c = { f, valid, d, { s[0], s[1], s[2] }, ax, offs, t };
			sc_parallel(p, (size_t)d[0], vdiff_fill_task, &c, 0);
			free(offs);
			return m;
		}
	}
	size_t m = 0;
	for (int i = ax == 0; i < d[0]; i++)
		for (int j = ax == 1; j < d[1]; j++) {
			if (!valid[(size_t)i * (size_t)d[1] + (size_t)j]) continue;
			const double *r = f + (size_t)i * s[0] + (size_t)j * s[1];
			for (int k = ax == 2; k < d[2]; k++) t[m++] = r[k] - r[(ptrdiff_t)k - (ptrdiff_t)s[ax]];
		}
	return m;
}

static double diff_noise(double *t, size_t m, sc_pool *p) { return sc_max(sc_mad_sd(t, m, p) / sqrt(2.0), 1e-3); }

// Noise of the field along each axis. t: 3 nv.
static void field_noise(const double *f, const unsigned char *valid, const int d[3], double *t, double sd[3], sc_pool *p) {
	size_t m = 0;
	int missing = 0;
	for (int ax = 0; ax < 3; ax++) {
		const size_t k = valid_diffs(f, valid, d, ax, t, p);
		sd[ax] = k < 10 ? -1 : diff_noise(t, k, p);
		missing += k < 10;
	}
	if (!missing) return;
	double all;
	if (missing < 3) {
		for (int ax = 0; ax < 3; ax++) if (sd[ax] > 0) m += valid_diffs(f, valid, d, ax, t + m, p);
		all = diff_noise(t, m, p);
	} else {
		const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2];
		double s = 0, ss = 0;
		for (size_t q = 0; q < nv; q++) if (f[q] != 0) { s += f[q]; ss += f[q] * f[q]; m++; }
		all = m ? sc_max(0.1 * sqrt(sc_max(ss / (double)m - s / (double)m * (s / (double)m), 0)), 1e-3) : 0.1;
	}
	for (int ax = 0; ax < 3; ax++) if (sd[ax] < 0) sd[ax] = all;
}

typedef struct {
	const int *d;
	size_t s[3], nv;
	const unsigned char *valid;
	const sc_fft *fft;
	double *re, *im;           // spectrum
	double *w[NEDGE];          // weight of each difference, at its lower corner
	double mean[NEDGE], lam[3], sym[NEDGE]; // sym: weights of the symbol
	double *cs_c[3], *cs_s[3]; // cos, sin of the frequencies of each axis
	double delta;
	double *plane;             // d[0] x NEDGE partial sums
	double floor;              // smallest symbol value
	const double *src;
	double *dst;
	int dots;                  // operator: also the planes of src . dst
	int fly;                   // weights computed where used, from iter, not stored (AVX2: less memory traffic)
	const double *iter;        // the field the weights belong to
} charb;

// Sums in two lanes, as Neon does: the same bits on every platform.
static double dot_line(const double *a, const double *b, size_t m) {
	pair acc = { 0, 0 };
	size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	pair acc1 = { 0, 0 };
	for (; k + 4 <= m; k += 4) {
		acc = vfmaq_f64(acc, vld1q_f64(a + k), vld1q_f64(b + k));
		acc1 = vfmaq_f64(acc1, vld1q_f64(a + k + 2), vld1q_f64(b + k + 2));
	}
	acc = vaddq_f64(acc, acc1);
	for (; k + 2 <= m; k += 2) acc = vfmaq_f64(acc, vld1q_f64(a + k), vld1q_f64(b + k));
#else
	for (; k + 2 <= m; k += 2) {
		pair x, y;
		memcpy(&x, a + k, sizeof(x));
		memcpy(&y, b + k, sizeof(y));
		acc += x * y;
	}
#endif
	double s = acc[0] + acc[1];
	for (; k < m; k++) s += a[k] * b[k];
	return s;
}
static double diff2_line(const double *a, const double *b, size_t m) {
	pair acc = { 0, 0 };
	size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	pair acc1 = { 0, 0 };
	for (; k + 4 <= m; k += 4) {
		const pair d0 = vsubq_f64(vld1q_f64(a + k), vld1q_f64(b + k));
		const pair d1 = vsubq_f64(vld1q_f64(a + k + 2), vld1q_f64(b + k + 2));
		acc = vfmaq_f64(acc, d0, d0);
		acc1 = vfmaq_f64(acc1, d1, d1);
	}
	acc = vaddq_f64(acc, acc1);
	for (; k + 2 <= m; k += 2) {
		const pair d = vsubq_f64(vld1q_f64(a + k), vld1q_f64(b + k));
		acc = vfmaq_f64(acc, d, d);
	}
#else
	for (; k + 2 <= m; k += 2) {
		pair x, y;
		memcpy(&x, a + k, sizeof(x));
		memcpy(&y, b + k, sizeof(y));
		const pair d = x - y;
		acc += d * d;
	}
#endif
	double s = acc[0] + acc[1];
	for (; k < m; k++) s += (a[k] - b[k]) * (a[k] - b[k]);
	return s;
}

static int inside(const charb *c, int e, int ax, int i) {
	return i >= 0 && i + (edge_lo[e][ax] | edge_hi[e][ax]) < c->d[ax];
}
static double edge_lambda(const charb *c, int e) {
	double l = 1;
	int na = 0;
	for (int a = 0; a < 3; a++) if (edge_lo[e][a] | edge_hi[e][a]) { l *= c->lam[a]; na++; }
	return na == 1 ? l : 0.25 * sqrt(l);
}

#ifdef SC_AVX2
SC_AVX2_FN static double weight_fly_line_avx2(const double *a, const double *b, int m, double dl, double dd, double len2) {
	const __m256d vdd = _mm256_set1_pd(dd), vlen = _mm256_set1_pd(len2), vinv = _mm256_set1_pd(1.0 / dl);
	const __m256d vhalf = _mm256_set1_pd(0.5), v3h = _mm256_set1_pd(1.5);
	__m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd();
	int k = 0;
	for (; k + 8 <= m; k += 8) {
		const __m256d t0 = _mm256_sub_pd(_mm256_loadu_pd(a + k),     _mm256_loadu_pd(b + k));
		const __m256d t1 = _mm256_sub_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4));
		const __m256d s0 = _mm256_fmadd_pd(_mm256_mul_pd(t0, t0), vlen, vdd);
		const __m256d s1 = _mm256_fmadd_pd(_mm256_mul_pd(t1, t1), vlen, vdd);
		const __m256 sf = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(s0)), _mm256_cvtpd_ps(s1), 1);
		__m256 rf = _mm256_rsqrt_ps(sf);
		rf = _mm256_mul_ps(rf, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), sf), _mm256_mul_ps(rf, rf), _mm256_set1_ps(1.5f)));
		__m256d r0 = _mm256_cvtps_pd(_mm256_castps256_ps128(rf));
		__m256d r1 = _mm256_cvtps_pd(_mm256_extractf128_ps(rf, 1));
		r0 = _mm256_mul_pd(r0, _mm256_fnmadd_pd(_mm256_mul_pd(vhalf, s0), _mm256_mul_pd(r0, r0), v3h));
		r1 = _mm256_mul_pd(r1, _mm256_fnmadd_pd(_mm256_mul_pd(vhalf, s1), _mm256_mul_pd(r1, r1), v3h));
		vs0 = _mm256_fmadd_pd(vinv, r0, vs0);
		vs1 = _mm256_fmadd_pd(vinv, r1, vs1);
	}
	const __m256d vs = _mm256_add_pd(vs0, vs1);
	double tmp[2]; _mm_storeu_pd(tmp, _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd(vs, 1)));
	double sum = tmp[0] + tmp[1];
	for (; k < m; k++) {
		const double t = a[k] - b[k];
		sum += 1.0 / (dl * sqrt(dd + t * t * len2));
	}
	return sum;
}
#endif

static void weight_task(size_t i0, size_t i1, void *arg, void *ws) {
	const charb *c = (const charb *)arg;
	const double dl = c->delta, dd = dl * dl;
	(void)ws;
	for (size_t i = i0; i < i1; i++)
		for (int e = 0; e < NEDGE; e++) {
			const size_t lo = (size_t)edge_lo[e][0] * c->s[0] + (size_t)edge_lo[e][1] * c->s[1] + (size_t)edge_lo[e][2];
			const size_t hi = (size_t)edge_hi[e][0] * c->s[0] + (size_t)edge_hi[e][1] * c->s[1] + (size_t)edge_hi[e][2];
			const double lam = edge_lambda(c, e), len2 = e < 3 ? 1.0 : 0.5;
			double sum = 0;
			if (inside(c, e, 0, (int)i))
				for (int j = 0; inside(c, e, 1, j); j++) {
					const size_t q = i * c->s[0] + (size_t)j * c->s[1];
					const double *restrict a = c->src + q + hi, *restrict b = c->src + q + lo;
					const int m = c->d[2] - (edge_lo[e][2] | edge_hi[e][2]);
					if (c->fly) {
#ifdef SC_AVX2
						if (sc_avx2() && dd >= 1e-20 && dd <= 1e20) {
							sum += weight_fly_line_avx2(a, b, m, dl, dd, len2);
							continue;
						}
#endif
						for (int k = 0; k < m; k++) {
							const double t = a[k] - b[k];
							sum += 1.0 / (dl * sqrt(dd + t * t * len2));
						}
						continue;
					}
					double *restrict w = c->w[e] + q;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					const float64x2_t vdd = vdupq_n_f64(dd), vlen = vdupq_n_f64(len2), vinv = vdupq_n_f64(1.0 / dl), vlam = vdupq_n_f64(lam);
					float64x2_t vsum = vdupq_n_f64(0);
					int k = 0;
					for (; k + 2 <= m; k += 2) {
						const float64x2_t t = vsubq_f64(vld1q_f64(a + k), vld1q_f64(b + k));
						const float64x2_t s = vfmaq_f64(vdd, vmulq_f64(t, t), vlen);
						float64x2_t r = vrsqrteq_f64(s);
						r = vmulq_f64(r, vrsqrtsq_f64(vmulq_f64(s, r), r));
						r = vmulq_f64(r, vrsqrtsq_f64(vmulq_f64(s, r), r));
						r = vmulq_f64(r, vrsqrtsq_f64(vmulq_f64(s, r), r));
						const float64x2_t wi = vmulq_f64(vinv, r);
						vsum = vaddq_f64(vsum, wi);
						vst1q_f64(w + k, vmulq_f64(wi, vlam));
					}
					sum += vaddvq_f64(vsum);
					for (; k < m; k++) {
						const double t = a[k] - b[k], wi = 1.0 / (dl * sqrt(dd + t * t * len2));
						sum += wi;
						w[k] = wi * lam;
					}
#else
					for (int k = 0; k < m; k++) {
						const double t = a[k] - b[k];
						w[k] = 1.0 / (dl * sqrt(dd + t * t * len2));
					}
					for (int k = 0; k < m; k++) { sum += w[k]; w[k] *= lam; }
#endif
				}
			c->plane[i * NEDGE + (size_t)e] = sum;
		}
}

// out(x) = valid(x) u(x) + sum over the 18 neighbors y of w(x, y) (u(x) - u(y))
static void operator_task(size_t i0, size_t i1, void *arg, void *ws) {
	const charb *c = (const charb *)arg;
	const int n = c->d[2];
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		for (int j = 0; j < c->d[1]; j++) {
			const size_t q = i * c->s[0] + (size_t)j * c->s[1];
			const double *u = c->src + q;
			double *restrict o = c->dst + q;
			if (c->valid[i * (size_t)c->d[1] + (size_t)j]) memcpy(o, u, sizeof(double) * (size_t)n);
			else memset(o, 0, sizeof(double) * (size_t)n);
			struct { const double *w, *v; int k0, k1; } t[2 * NEDGE];
			int nt = 0;
			for (int e = 0; e < NEDGE; e++)
				for (int side = 0; side < 2; side++) {
					const signed char *me = side ? edge_hi[e] : edge_lo[e], *nb = side ? edge_lo[e] : edge_hi[e];
					const int ci = (int)i - me[0], cj = j - me[1];
					if (!inside(c, e, 0, ci) || !inside(c, e, 1, cj)) continue;
					t[nt].w = c->w[e] + (size_t)ci * c->s[0] + (size_t)cj * c->s[1];
					t[nt].v = c->src + (size_t)(ci + nb[0]) * c->s[0] + (size_t)(cj + nb[1]) * c->s[1] + nb[2];
					t[nt].k0 = me[2];
					t[nt++].k1 = n - nb[2];
				}
			enum { B = 4 }; // samples kept in registers over all neighbors
			for (int k = 0; k < n;) {
				if (k == 0 || k + B > n - 1) { // the ends lack some neighbors
					for (int h = 0; h < nt; h++) if (k >= t[h].k0 && k < t[h].k1) o[k] += t[h].w[k - t[h].k0] * (u[k] - t[h].v[k - t[h].k0]);
					k++;
					continue;
				}
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
				float64x2_t x0 = vld1q_f64(o + k), x1 = vld1q_f64(o + k + 2);
				const float64x2_t y0 = vld1q_f64(u + k), y1 = vld1q_f64(u + k + 2);
				for (int h = 0; h < nt; h++) {
					const double *w = t[h].w + (k - t[h].k0), *v = t[h].v + (k - t[h].k0);
					x0 = vfmaq_f64(x0, vld1q_f64(w), vsubq_f64(y0, vld1q_f64(v)));
					x1 = vfmaq_f64(x1, vld1q_f64(w + 2), vsubq_f64(y1, vld1q_f64(v + 2)));
				}
				vst1q_f64(o + k, x0);
				vst1q_f64(o + k + 2, x1);
#else
				double x[B], y[B];
				memcpy(x, o + k, sizeof(x));
				memcpy(y, u + k, sizeof(y));
				for (int h = 0; h < nt; h++) {
					const double *w = t[h].w + (k - t[h].k0), *v = t[h].v + (k - t[h].k0);
					for (int l = 0; l < B; l++) x[l] += w[l] * (y[l] - v[l]);
				}
				memcpy(o + k, x, sizeof(x));
#endif
				k += B;
			}
		}
		if (c->dots) c->plane[i] = dot_line(c->src + i * c->s[0], c->dst + i * c->s[0], c->s[0]);
	}
}

#ifdef SC_AVX2

SC_AVX2_FN static inline __m256d rsqrt_pd_nr2(__m256d s, __m256d half, __m256d three_half) {
	// 12-bit rsqrtps + 1 float NR step (22+ bits) + 1 double NR step (< 6e-14 rel err vs 1e-9 parity limit)
	const __m128 sf = _mm256_cvtpd_ps(s);
	__m128 rf = _mm_rsqrt_ps(sf);
	rf = _mm_mul_ps(rf, _mm_fnmadd_ps(_mm_mul_ps(_mm_set1_ps(0.5f), sf), _mm_mul_ps(rf, rf), _mm_set1_ps(1.5f)));
	__m256d r = _mm256_cvtps_pd(rf);
	const __m256d hs = _mm256_mul_pd(half, s);
	return _mm256_mul_pd(r, _mm256_fnmadd_pd(hs, _mm256_mul_pd(r, r), three_half));
}

SC_AVX2_FN static inline void rsqrt8_pd_nr2(__m256d s0, __m256d s1, __m256d half, __m256d three_half, __m256d *r0_out, __m256d *r1_out) {
	// 8-wide float rsqrtps + 1 8-wide float NR step (22+ bits), then 1 double NR step each (< 6e-14 rel err)
	const __m256 sf = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(s0)), _mm256_cvtpd_ps(s1), 1);
	__m256 rf = _mm256_rsqrt_ps(sf);
	rf = _mm256_mul_ps(rf, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), sf), _mm256_mul_ps(rf, rf), _mm256_set1_ps(1.5f)));
	__m256d r0 = _mm256_cvtps_pd(_mm256_castps256_ps128(rf));
	__m256d r1 = _mm256_cvtps_pd(_mm256_extractf128_ps(rf, 1));
	*r0_out = _mm256_mul_pd(r0, _mm256_fnmadd_pd(_mm256_mul_pd(half, s0), _mm256_mul_pd(r0, r0), three_half));
	*r1_out = _mm256_mul_pd(r1, _mm256_fnmadd_pd(_mm256_mul_pd(half, s1), _mm256_mul_pd(r1, r1), three_half));
}

// Cold scalar fallback for extreme delta (keeps hot AVX2 functions tiny and L1i-resident).
static __attribute__((noinline)) void add_sym_edge_scalar(const double *ia, const double *ib, const double *ua, const double *ub,
                                                          double *oa, double *ob, int m, double lam_dl, double len2, double dd) {
	for (int k = 0; k < m; k++) {
		const double d = ia[k] - ib[k], f = lam_dl / sqrt(dd + d * d * len2) * (ua[k] - ub[k]);
		if (oa) oa[k] += f;
		if (ob) ob[k] -= f;
	}
}

// Single symmetric edge flux w * (u_a - u_b): compact noinline AVX2 kernels to avoid L1i overflow.
SC_AVX2_FN static __attribute__((noinline)) void add_sym_edge_both_avx2(const double *ia, const double *ib, const double *ua, const double *ub,
                                                                        double *oa, double *ob, int m, double lam_dl, double len2, double dd) {
	const __m256d vdd = _mm256_set1_pd(dd), vhalf = _mm256_set1_pd(0.5), v3h = _mm256_set1_pd(1.5);
	const __m256d vlen = _mm256_set1_pd(len2), vlam = _mm256_set1_pd(lam_dl);
	int k = 0;
	for (; k + 8 <= m; k += 8) {
		const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k),     _mm256_loadu_pd(ib + k));
		const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 4), _mm256_loadu_pd(ib + k + 4));
		__m256d r0, r1;
		rsqrt8_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(d0, d0), vlen, vdd),
		              _mm256_fmadd_pd(_mm256_mul_pd(d1, d1), vlen, vdd), vhalf, v3h, &r0, &r1);
		const __m256d f0 = _mm256_mul_pd(_mm256_mul_pd(vlam, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k),     _mm256_loadu_pd(ub + k)));
		const __m256d f1 = _mm256_mul_pd(_mm256_mul_pd(vlam, r1), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 4), _mm256_loadu_pd(ub + k + 4)));
		_mm256_storeu_pd(oa + k,     _mm256_add_pd(_mm256_loadu_pd(oa + k),     f0));
		_mm256_storeu_pd(oa + k + 4, _mm256_add_pd(_mm256_loadu_pd(oa + k + 4), f1));
		_mm256_storeu_pd(ob + k,     _mm256_sub_pd(_mm256_loadu_pd(ob + k),     f0));
		_mm256_storeu_pd(ob + k + 4, _mm256_sub_pd(_mm256_loadu_pd(ob + k + 4), f1));
	}
	for (; k + 4 <= m; k += 4) {
		const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k), _mm256_loadu_pd(ib + k));
		const __m256d r0 = rsqrt_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(d0, d0), vlen, vdd), vhalf, v3h);
		const __m256d f0 = _mm256_mul_pd(_mm256_mul_pd(vlam, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k), _mm256_loadu_pd(ub + k)));
		_mm256_storeu_pd(oa + k, _mm256_add_pd(_mm256_loadu_pd(oa + k), f0));
		_mm256_storeu_pd(ob + k, _mm256_sub_pd(_mm256_loadu_pd(ob + k), f0));
	}
	for (; k < m; k++) {
		const double d = ia[k] - ib[k], f = lam_dl / sqrt(dd + d * d * len2) * (ua[k] - ub[k]);
		oa[k] += f;
		ob[k] -= f;
	}
}

// One-sided edge flux (used at thread boundaries i0-1 -> i0 and i1-1 -> i1).
SC_AVX2_FN static __attribute__((noinline)) void add_sym_edge_one_avx2(const double *ia, const double *ib, const double *ua, const double *ub,
                                                                       double *o, double sgn_lam, double len2, double dd, int m) {
	const __m256d vdd = _mm256_set1_pd(dd), vhalf = _mm256_set1_pd(0.5), v3h = _mm256_set1_pd(1.5);
	const __m256d vlen = _mm256_set1_pd(len2), vlam = _mm256_set1_pd(sgn_lam);
	int k = 0;
	for (; k + 8 <= m; k += 8) {
		const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k),     _mm256_loadu_pd(ib + k));
		const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 4), _mm256_loadu_pd(ib + k + 4));
		__m256d r0, r1;
		rsqrt8_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(d0, d0), vlen, vdd),
		              _mm256_fmadd_pd(_mm256_mul_pd(d1, d1), vlen, vdd), vhalf, v3h, &r0, &r1);
		const __m256d f0 = _mm256_mul_pd(_mm256_mul_pd(vlam, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k),     _mm256_loadu_pd(ub + k)));
		const __m256d f1 = _mm256_mul_pd(_mm256_mul_pd(vlam, r1), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 4), _mm256_loadu_pd(ub + k + 4)));
		_mm256_storeu_pd(o + k,     _mm256_add_pd(_mm256_loadu_pd(o + k),     f0));
		_mm256_storeu_pd(o + k + 4, _mm256_add_pd(_mm256_loadu_pd(o + k + 4), f1));
	}
	for (; k + 4 <= m; k += 4) {
		const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k), _mm256_loadu_pd(ib + k));
		const __m256d r0 = rsqrt_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(d0, d0), vlen, vdd), vhalf, v3h);
		const __m256d f0 = _mm256_mul_pd(_mm256_mul_pd(vlam, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k), _mm256_loadu_pd(ub + k)));
		_mm256_storeu_pd(o + k, _mm256_add_pd(_mm256_loadu_pd(o + k), f0));
	}
	for (; k < m; k++) {
		const double d = ia[k] - ib[k];
		o[k] += sgn_lam / sqrt(dd + d * d * len2) * (ua[k] - ub[k]);
	}
}

SC_AVX2_FN static inline __m256d shift_right1_pd(__m256d prev, __m256d cur) {
	const __m256d t = _mm256_permute2f128_pd(prev, cur, 0x21);
	return _mm256_shuffle_pd(t, cur, 0x5);
}

// Fused triple edge between rows a and b: straight (a[k],b[k]), fwd (a[k],b[k+1]), bwd (a[k+1],b[k]).
// Updates oa[k] and ob[k] in a single load/store per element with zero misaligned store-forwarding stalls
// and low register pressure (sequential edge phases avoid YMM spills).
SC_AVX2_FN static __attribute__((noinline)) void add_tri_edge_avx2(const double *ia, const double *ib, const double *ua, const double *ub,
                                                                   double *oa, double *ob, int n,
                                                                   double ls, double lf, double lb, double dd) {
	const __m256d vdd = _mm256_set1_pd(dd), vhalf = _mm256_set1_pd(0.5), v3h = _mm256_set1_pd(1.5);
	__m256d prev_f = _mm256_setzero_pd(), prev_b = _mm256_setzero_pd();
	int k = 0;
	for (; k + 8 <= n - 1; k += 8) {
		__m256d da0, da1, db0, db1;
		{
			const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k),     _mm256_loadu_pd(ib + k));
			const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 4), _mm256_loadu_pd(ib + k + 4));
			__m256d r0, r1;
			rsqrt8_pd_nr2(_mm256_fmadd_pd(d0, d0, vdd), _mm256_fmadd_pd(d1, d1, vdd), vhalf, v3h, &r0, &r1);
			const __m256d vls = _mm256_set1_pd(ls);
			da0 = _mm256_mul_pd(_mm256_mul_pd(vls, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k),     _mm256_loadu_pd(ub + k)));
			da1 = _mm256_mul_pd(_mm256_mul_pd(vls, r1), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 4), _mm256_loadu_pd(ub + k + 4)));
			db0 = da0; db1 = da1;
		}
		{
			const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k),     _mm256_loadu_pd(ib + k + 1));
			const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 4), _mm256_loadu_pd(ib + k + 5));
			__m256d r0, r1;
			rsqrt8_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(d0, d0), vhalf, vdd),
			              _mm256_fmadd_pd(_mm256_mul_pd(d1, d1), vhalf, vdd), vhalf, v3h, &r0, &r1);
			const __m256d vlf = _mm256_set1_pd(lf);
			const __m256d f0 = _mm256_mul_pd(_mm256_mul_pd(vlf, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k),     _mm256_loadu_pd(ub + k + 1)));
			const __m256d f1 = _mm256_mul_pd(_mm256_mul_pd(vlf, r1), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 4), _mm256_loadu_pd(ub + k + 5)));
			da0 = _mm256_add_pd(da0, f0);
			da1 = _mm256_add_pd(da1, f1);
			db0 = _mm256_add_pd(db0, shift_right1_pd(prev_f, f0));
			db1 = _mm256_add_pd(db1, shift_right1_pd(f0, f1));
			prev_f = f1;
		}
		{
			const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 1), _mm256_loadu_pd(ib + k));
			const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 5), _mm256_loadu_pd(ib + k + 4));
			__m256d r0, r1;
			rsqrt8_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(d0, d0), vhalf, vdd),
			              _mm256_fmadd_pd(_mm256_mul_pd(d1, d1), vhalf, vdd), vhalf, v3h, &r0, &r1);
			const __m256d vlb = _mm256_set1_pd(lb);
			const __m256d f0 = _mm256_mul_pd(_mm256_mul_pd(vlb, r0), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 1), _mm256_loadu_pd(ub + k)));
			const __m256d f1 = _mm256_mul_pd(_mm256_mul_pd(vlb, r1), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 5), _mm256_loadu_pd(ub + k + 4)));
			da0 = _mm256_add_pd(da0, shift_right1_pd(prev_b, f0));
			da1 = _mm256_add_pd(da1, shift_right1_pd(f0, f1));
			db0 = _mm256_add_pd(db0, f0);
			db1 = _mm256_add_pd(db1, f1);
			prev_b = f1;
		}
		if (oa) {
			_mm256_storeu_pd(oa + k,     _mm256_add_pd(_mm256_loadu_pd(oa + k),     da0));
			_mm256_storeu_pd(oa + k + 4, _mm256_add_pd(_mm256_loadu_pd(oa + k + 4), da1));
		}
		if (ob) {
			_mm256_storeu_pd(ob + k,     _mm256_sub_pd(_mm256_loadu_pd(ob + k),     db0));
			_mm256_storeu_pd(ob + k + 4, _mm256_sub_pd(_mm256_loadu_pd(ob + k + 4), db1));
		}
	}
	for (; k + 4 <= n - 1; k += 4) {
		const __m256d ds0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k),     _mm256_loadu_pd(ib + k));
		const __m256d rs0 = rsqrt_pd_nr2(_mm256_fmadd_pd(ds0, ds0, vdd), vhalf, v3h);
		const __m256d fs0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(ls), rs0), _mm256_sub_pd(_mm256_loadu_pd(ua + k), _mm256_loadu_pd(ub + k)));
		const __m256d df0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k),     _mm256_loadu_pd(ib + k + 1));
		const __m256d rf0 = rsqrt_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(df0, df0), vhalf, vdd), vhalf, v3h);
		const __m256d ff0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(lf), rf0), _mm256_sub_pd(_mm256_loadu_pd(ua + k), _mm256_loadu_pd(ub + k + 1)));
		const __m256d db0 = _mm256_sub_pd(_mm256_loadu_pd(ia + k + 1), _mm256_loadu_pd(ib + k));
		const __m256d rb0 = rsqrt_pd_nr2(_mm256_fmadd_pd(_mm256_mul_pd(db0, db0), vhalf, vdd), vhalf, v3h);
		const __m256d fb0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(lb), rb0), _mm256_sub_pd(_mm256_loadu_pd(ua + k + 1), _mm256_loadu_pd(ub + k)));
		const __m256d da0 = _mm256_add_pd(_mm256_add_pd(fs0, ff0), shift_right1_pd(prev_b, fb0));
		const __m256d do0 = _mm256_add_pd(_mm256_add_pd(fs0, shift_right1_pd(prev_f, ff0)), fb0);
		prev_b = fb0; prev_f = ff0;
		if (oa) _mm256_storeu_pd(oa + k, _mm256_add_pd(_mm256_loadu_pd(oa + k), da0));
		if (ob) _mm256_storeu_pd(ob + k, _mm256_sub_pd(_mm256_loadu_pd(ob + k), do0));
	}
	double pbt[4], pft[4];
	_mm256_storeu_pd(pbt, prev_b); _mm256_storeu_pd(pft, prev_f);
	double pb = pbt[3], pf = pft[3];
	for (; k < n; k++) {
		const double ds = ia[k] - ib[k], fs = ls / sqrt(dd + ds * ds) * (ua[k] - ub[k]);
		double ff = 0, fb = 0;
		if (k + 1 < n) {
			const double df = ia[k] - ib[k + 1], db = ia[k + 1] - ib[k];
			ff = lf / sqrt(dd + df * df * 0.5) * (ua[k] - ub[k + 1]);
			fb = lb / sqrt(dd + db * db * 0.5) * (ua[k + 1] - ub[k]);
		}
		if (oa) oa[k] += (fs + ff) + pb;
		if (ob) ob[k] -= (fs + pf) + fb;
		pb = fb; pf = ff;
	}
}

SC_AVX2_FN static inline void add_cross_row_avx2(const charb *c, size_t p, int j, double *o_lo_r, double *o_hi_r,
                                                 double l0, double l5, double l6, double dd, int fast_rsqrt) {
	const int n = c->d[2];
	const size_t s0 = c->s[0], s1 = c->s[1], q0 = p * s0 + (size_t)j * s1, q1 = q0 + s0;
	const double *ia = c->iter + q0, *ib = c->iter + q1, *ua = c->src + q0, *ub = c->src + q1;
	if (fast_rsqrt) {
		add_tri_edge_avx2(ia, ib, ua, ub, o_lo_r, o_hi_r, n, l0, l5, l6, dd);
		return;
	}
	add_sym_edge_scalar(ia, ib, ua, ub, o_lo_r, o_hi_r, n, l0, 1.0, dd);
	if (n > 1) {
		add_sym_edge_scalar(ia, ib + 1, ua, ub + 1, o_lo_r, o_hi_r ? o_hi_r + 1 : NULL, n - 1, l5, 0.5, dd);
		add_sym_edge_scalar(ia + 1, ib, ua + 1, ub, o_lo_r ? o_lo_r + 1 : NULL, o_hi_r, n - 1, l6, 0.5, dd);
	}
}

SC_AVX2_FN static inline void add_cross_pair_avx2(const charb *c, size_t p, int j0,
                                                  double *o_lo_0, double *o_lo_1, double *o_hi_0, double *o_hi_1,
                                                  double l3, double l4, double dd, int fast_rsqrt) {
	const int n = c->d[2];
	const size_t s0 = c->s[0], s1 = c->s[1], q0 = p * s0 + (size_t)j0 * s1, q1 = q0 + s0;
	if (!fast_rsqrt) {
		add_sym_edge_scalar(c->iter + q0,      c->iter + q1 + s1, c->src + q0,      c->src + q1 + s1, o_lo_0, o_hi_1, n, l3, 0.5, dd);
		add_sym_edge_scalar(c->iter + q0 + s1, c->iter + q1,      c->src + q0 + s1, c->src + q1,      o_lo_1, o_hi_0, n, l4, 0.5, dd);
		return;
	}
	if (o_lo_0 && o_hi_0) {
		add_sym_edge_both_avx2(c->iter + q0,      c->iter + q1 + s1, c->src + q0,      c->src + q1 + s1, o_lo_0, o_hi_1, n, l3, 0.5, dd);
		add_sym_edge_both_avx2(c->iter + q0 + s1, c->iter + q1,      c->src + q0 + s1, c->src + q1,      o_lo_1, o_hi_0, n, l4, 0.5, dd);
	} else if (o_lo_0) {
		add_sym_edge_one_avx2(c->iter + q0,      c->iter + q1 + s1, c->src + q0,      c->src + q1 + s1, o_lo_0,  l3, 0.5, dd, n);
		add_sym_edge_one_avx2(c->iter + q0 + s1, c->iter + q1,      c->src + q0 + s1, c->src + q1,      o_lo_1,  l4, 0.5, dd, n);
	} else if (o_hi_0) {
		add_sym_edge_one_avx2(c->iter + q0,      c->iter + q1 + s1, c->src + q0,      c->src + q1 + s1, o_hi_1, -l3, 0.5, dd, n);
		add_sym_edge_one_avx2(c->iter + q0 + s1, c->iter + q1,      c->src + q0 + s1, c->src + q1,      o_hi_0, -l4, 0.5, dd, n);
	}
}

SC_AVX2_FN static inline void dot_row_avx2(const double *a, const double *b, int n, __m256d *acc0, __m256d *acc1, double *rem) {
	int k = 0;
	for (; k + 8 <= n; k += 8) {
		*acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k),     _mm256_loadu_pd(b + k),     *acc0);
		*acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4), *acc1);
	}
	for (; k + 4 <= n; k += 4)
		*acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), *acc0);
	for (; k < n; k++) *rem += a[k] * b[k];
}

// Row-fused operator_fly_task: compact L1i-resident kernels, zero store-forwarding stalls,
// L1d-resident row working set, fused dot product, thread-count bit-identical.
SC_AVX2_FN static void operator_fly_task(size_t i0, size_t i1, void *arg, void *ws) {
	const charb *c = (const charb *)arg;
	const int n = c->d[2], d1 = c->d[1];
	const size_t s0 = c->s[0], s1 = c->s[1];
	const double dl = c->delta, dd = dl * dl;
	const int fast_rsqrt = dd >= 1e-20 && dd <= 1e20;
	const __m256d vdd = _mm256_set1_pd(dd), vhalf = _mm256_set1_pd(0.5), v3h = _mm256_set1_pd(1.5);
	const double l0 = edge_lambda(c, 0) / dl, l1 = edge_lambda(c, 1) / dl, l2 = edge_lambda(c, 2) / dl;
	const double l3 = edge_lambda(c, 3) / dl, l4 = edge_lambda(c, 4) / dl, l5 = edge_lambda(c, 5) / dl;
	const double l6 = edge_lambda(c, 6) / dl, l7 = edge_lambda(c, 7) / dl, l8 = edge_lambda(c, 8) / dl;
	const __m256d vl2 = _mm256_set1_pd(l2);
	double *fl = (double *)ws;         // n + 1 doubles for e=2 line fluxes
	double *nf_in = fl + (size_t)n + 1;
	double *nf_out = nf_in + s0;
	if (i0 < i1 && i0 > 0) {
		memset(nf_in, 0, s0 * sizeof(double));
		for (int j = 0; j < d1; j++) {
			const size_t r = (size_t)j * s1;
			add_cross_row_avx2(c, i0 - 1, j, NULL, nf_in + r, l0, l5, l6, dd, fast_rsqrt);
			if (j > 0)
				add_cross_pair_avx2(c, i0 - 1, j - 1, NULL, NULL, nf_in + r - s1, nf_in + r, l3, l4, dd, fast_rsqrt);
		}
	}
	for (size_t i = i0; i < i1; i++) {
		double *oi = c->dst + i * s0;
		const double *ui = c->src + i * s0, *iui = c->iter + i * s0;
		const int has_next = i + 1 < (size_t)c->d[0];
		const int carry = has_next && (i + 1 < i1);
		__m256d dacc0 = _mm256_setzero_pd(), dacc1 = _mm256_setzero_pd();
		double drem = 0;
		for (int j = 0; j < d1; j++) {
			const size_t r = (size_t)j * s1;
			const double *u = ui + r, *iu = iui + r;
			double *restrict o = oi + r;
			const int val = c->valid[i * (size_t)d1 + (size_t)j];
			fl[0] = 0; fl[n] = 0;
			int k = 0;
			if (fast_rsqrt) {
				for (; k + 8 <= n - 1; k += 8) {
					const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(iu + k),     _mm256_loadu_pd(iu + k + 1));
					const __m256d d1_ = _mm256_sub_pd(_mm256_loadu_pd(iu + k + 4), _mm256_loadu_pd(iu + k + 5));
					__m256d r0, r1;
					rsqrt8_pd_nr2(_mm256_fmadd_pd(d0, d0, vdd), _mm256_fmadd_pd(d1_, d1_, vdd), vhalf, v3h, &r0, &r1);
					_mm256_storeu_pd(fl + k + 1, _mm256_mul_pd(_mm256_mul_pd(vl2, r0), _mm256_sub_pd(_mm256_loadu_pd(u + k),     _mm256_loadu_pd(u + k + 1))));
					_mm256_storeu_pd(fl + k + 5, _mm256_mul_pd(_mm256_mul_pd(vl2, r1), _mm256_sub_pd(_mm256_loadu_pd(u + k + 4), _mm256_loadu_pd(u + k + 5))));
				}
				for (; k + 4 <= n - 1; k += 4) {
					const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(iu + k), _mm256_loadu_pd(iu + k + 1));
					const __m256d r0 = rsqrt_pd_nr2(_mm256_fmadd_pd(d0, d0, vdd), vhalf, v3h);
					_mm256_storeu_pd(fl + k + 1, _mm256_mul_pd(_mm256_mul_pd(vl2, r0), _mm256_sub_pd(_mm256_loadu_pd(u + k), _mm256_loadu_pd(u + k + 1))));
				}
			}
			for (; k < n - 1; k++) {
				const double d = iu[k] - iu[k + 1];
				fl[k + 1] = l2 / sqrt(dd + d * d) * (u[k] - u[k + 1]);
			}
			if (i > 0) {
				const double *nfr = nf_in + r;
				k = 0;
				if (val) {
					for (; k + 4 <= n; k += 4) {
						const __m256d base = _mm256_add_pd(_mm256_loadu_pd(u + k), _mm256_loadu_pd(nfr + k));
						_mm256_storeu_pd(o + k, _mm256_add_pd(base, _mm256_sub_pd(_mm256_loadu_pd(fl + k + 1), _mm256_loadu_pd(fl + k))));
					}
					for (; k < n; k++) o[k] = (u[k] + nfr[k]) + (fl[k + 1] - fl[k]);
				} else {
					for (; k + 4 <= n; k += 4)
						_mm256_storeu_pd(o + k, _mm256_add_pd(_mm256_loadu_pd(nfr + k), _mm256_sub_pd(_mm256_loadu_pd(fl + k + 1), _mm256_loadu_pd(fl + k))));
					for (; k < n; k++) o[k] = nfr[k] + (fl[k + 1] - fl[k]);
				}
			} else {
				k = 0;
				if (val) {
					for (; k + 4 <= n; k += 4)
						_mm256_storeu_pd(o + k, _mm256_add_pd(_mm256_loadu_pd(u + k), _mm256_sub_pd(_mm256_loadu_pd(fl + k + 1), _mm256_loadu_pd(fl + k))));
					for (; k < n; k++) o[k] = u[k] + (fl[k + 1] - fl[k]);
				} else {
					for (; k + 4 <= n; k += 4)
						_mm256_storeu_pd(o + k, _mm256_sub_pd(_mm256_loadu_pd(fl + k + 1), _mm256_loadu_pd(fl + k)));
					for (; k < n; k++) o[k] = fl[k + 1] - fl[k];
				}
			}
			if (carry) memset(nf_out + r, 0, s1 * sizeof(double));
			if (j > 0) {
				const size_t r0 = r - s1;
				const double *ia = iui + r0, *ib = iui + r, *ua = ui + r0, *ub = ui + r;
				double *oa = oi + r0, *ob = o;
				if (fast_rsqrt) {
					add_tri_edge_avx2(ia, ib, ua, ub, oa, ob, n, l1, l7, l8, dd);
				} else {
					add_sym_edge_scalar(ia, ib, ua, ub, oa, ob, n, l1, 1.0, dd);
					if (n > 1) {
						add_sym_edge_scalar(ia, ib + 1, ua, ub + 1, oa, ob + 1, n - 1, l7, 0.5, dd);
						add_sym_edge_scalar(ia + 1, ib, ua + 1, ub, oa + 1, ob, n - 1, l8, 0.5, dd);
					}
				}
			}
			if (has_next) {
				add_cross_row_avx2(c, i, j, o, carry ? nf_out + r : NULL, l0, l5, l6, dd, fast_rsqrt);
				if (j > 0)
					add_cross_pair_avx2(c, i, j - 1, oi + r - s1, o, carry ? nf_out + r - s1 : NULL, carry ? nf_out + r : NULL,
					                    l3, l4, dd, fast_rsqrt);
			}
			if (j > 0 && c->dots) dot_row_avx2(ui + r - s1, oi + r - s1, n, &dacc0, &dacc1, &drem);
		}
		if (c->dots) {
			if (d1 > 0) dot_row_avx2(ui + (size_t)(d1 - 1) * s1, oi + (size_t)(d1 - 1) * s1, n, &dacc0, &dacc1, &drem);
			const __m256d acc = _mm256_add_pd(dacc0, dacc1);
			double tmp[2]; _mm_storeu_pd(tmp, _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1)));
			c->plane[i] = (tmp[0] + tmp[1]) + drem;
		}
		if (carry) { double *sw = nf_in; nf_in = nf_out; nf_out = sw; }
	}
}
#endif

#if !defined(__aarch64__) || defined(__EMSCRIPTEN__)
// Divide the spectrum by the symbol of the operator with constant weights: one column along axis 0.
static void symbol_column(void *arg, int j, int k0, int m, double *re, double *im) {
	const charb *c = (const charb *)arg;
	const double *l = c->sym, c1 = c->cs_c[1][j], s1 = c->cs_s[1][j];
	const double *cc2 = c->cs_c[2] + k0, *cs2 = c->cs_s[2] + k0;
	for (int i = 0; i < c->d[0]; i++) {
		const double c0 = c->cs_c[0][i], s0 = c->cs_s[0][i];
		const double row = 1 + l[0] * (1 - c0) + l[1] * (1 - c1)
		                 + l[3] * (1 - (c0 * c1 - s0 * s1)) + l[4] * (1 - (c0 * c1 + s0 * s1));
		double *restrict r = re + (size_t)i * SC_FFT_LANES, *restrict q = im + (size_t)i * SC_FFT_LANES;
		for (int h = 0; h < m; h++) {
			const double c2 = cc2[h], s2 = cs2[h];
			const double K = row + l[2] * (1 - c2)
			               + l[5] * (1 - (c0 * c2 - s0 * s2)) + l[6] * (1 - (c0 * c2 + s0 * s2))
			               + l[7] * (1 - (c1 * c2 - s1 * s2)) + l[8] * (1 - (c1 * c2 + s1 * s2));
			const double f = 1.0 / (K > c->floor ? K : c->floor);
			r[h] *= f;
			q[h] *= f;
		}
	}
}
#endif
#ifdef SC_AVX2
SC_AVX2_FN static void symbol_column_avx2(void *arg, int j, int k0, int m, double *re, double *im) {
	const charb *c = (const charb *)arg;
	const double *l = c->sym, c1 = c->cs_c[1][j], s1 = c->cs_s[1][j];
	const double *cc2 = c->cs_c[2] + k0, *cs2 = c->cs_s[2] + k0;
	const __m256d one = _mm256_set1_pd(1.0), fl = _mm256_set1_pd(c->floor);
	const double l2 = l[2], l5 = l[5], l6 = l[6], l7 = l[7], l8 = l[8];
	// K = row + l2 + l5 + l6 + l7 + l8 - (l2 + (l5+l6)*c0 + (l7+l8)*c1)*c2 + ((l5-l6)*s0 + (l7-l8)*s1)*s2
	const double base_add = l2 + l5 + l6 + l7 + l8, c1_term = l2 + (l7 + l8) * c1, s1_term = (l7 - l8) * s1;
	const double l5p6 = l5 + l6, l5m6 = l5 - l6;
	const int full = m == SC_FFT_LANES;
	__m256d vc2_0 = _mm256_setzero_pd(), vs2_0 = _mm256_setzero_pd(), vc2_1 = _mm256_setzero_pd(), vs2_1 = _mm256_setzero_pd();
	if (full) {
		vc2_0 = _mm256_loadu_pd(cc2);     vs2_0 = _mm256_loadu_pd(cs2);
		vc2_1 = _mm256_loadu_pd(cc2 + 4); vs2_1 = _mm256_loadu_pd(cs2 + 4);
	}
	for (int i = 0; i < c->d[0]; i++) {
		const double c0 = c->cs_c[0][i], s0 = c->cs_s[0][i];
		const double row = 1 + l[0] * (1 - c0) + l[1] * (1 - c1)
		                 + l[3] * (1 - (c0 * c1 - s0 * s1)) + l[4] * (1 - (c0 * c1 + s0 * s1));
		double *restrict r = re + (size_t)i * SC_FFT_LANES, *restrict q = im + (size_t)i * SC_FFT_LANES;
		if (full) {
			const __m256d a = _mm256_set1_pd(row + base_add);
			const __m256d bc = _mm256_set1_pd(c1_term + l5p6 * c0);
			const __m256d bs = _mm256_set1_pd(s1_term + l5m6 * s0);
			const __m256d K0 = _mm256_max_pd(_mm256_fmadd_pd(bs, vs2_0, _mm256_fnmadd_pd(bc, vc2_0, a)), fl);
			const __m256d K1 = _mm256_max_pd(_mm256_fmadd_pd(bs, vs2_1, _mm256_fnmadd_pd(bc, vc2_1, a)), fl);
			const __m256d f0 = _mm256_div_pd(one, K0), f1 = _mm256_div_pd(one, K1);
			_mm256_storeu_pd(r,     _mm256_mul_pd(_mm256_loadu_pd(r),     f0));
			_mm256_storeu_pd(r + 4, _mm256_mul_pd(_mm256_loadu_pd(r + 4), f1));
			_mm256_storeu_pd(q,     _mm256_mul_pd(_mm256_loadu_pd(q),     f0));
			_mm256_storeu_pd(q + 4, _mm256_mul_pd(_mm256_loadu_pd(q + 4), f1));
		} else {
			const double a = row + base_add, bc = c1_term + l5p6 * c0, bs = s1_term + l5m6 * s0;
			for (int h = 0; h < m; h++) {
				const double K = a - bc * cc2[h] + bs * cs2[h];
				const double f = 1.0 / (K > c->floor ? K : c->floor);
				r[h] *= f;
				q[h] *= f;
			}
		}
	}
}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static void symbol_column_neon(void *arg, int j, int k0, int m, double *re, double *im) {
	const charb *c = (const charb *)arg;
	const double *l = c->sym, c1 = c->cs_c[1][j], s1 = c->cs_s[1][j];
	const double *cc2 = c->cs_c[2] + k0, *cs2 = c->cs_s[2] + k0;
	const float64x2_t vone = vdupq_n_f64(1.0), vfl = vdupq_n_f64(c->floor);
	const double l2 = l[2], l5 = l[5], l6 = l[6], l7 = l[7], l8 = l[8];
	const double base_add = l2 + l5 + l6 + l7 + l8, c1_term = l2 + (l7 + l8) * c1, s1_term = (l7 - l8) * s1;
	const double l5p6 = l5 + l6, l5m6 = l5 - l6;
	const int full = m == SC_FFT_LANES;
	float64x2_t vc2[4], vs2[4];
	if (full) {
		for (int h = 0; h < 4; h++) {
			vc2[h] = vld1q_f64(cc2 + 2 * h);
			vs2[h] = vld1q_f64(cs2 + 2 * h);
		}
	}
	for (int i = 0; i < c->d[0]; i++) {
		const double c0 = c->cs_c[0][i], s0 = c->cs_s[0][i];
		const double row = 1 + l[0] * (1 - c0) + l[1] * (1 - c1)
		                 + l[3] * (1 - (c0 * c1 - s0 * s1)) + l[4] * (1 - (c0 * c1 + s0 * s1));
		double *restrict r = re + (size_t)i * SC_FFT_LANES, *restrict q = im + (size_t)i * SC_FFT_LANES;
		if (full) {
			const float64x2_t va = vdupq_n_f64(row + base_add);
			const double bc = c1_term + l5p6 * c0, bs = s1_term + l5m6 * s0;
			for (int h = 0; h < 4; h++) {
				const float64x2_t K = vmaxq_f64(vfmaq_n_f64(vfmsq_n_f64(va, vc2[h], bc), vs2[h], bs), vfl);
				const float64x2_t f = vdivq_f64(vone, K);
				vst1q_f64(r + 2 * h, vmulq_f64(vld1q_f64(r + 2 * h), f));
				vst1q_f64(q + 2 * h, vmulq_f64(vld1q_f64(q + 2 * h), f));
			}
		} else {
			const double a = row + base_add, bc = c1_term + l5p6 * c0, bs = s1_term + l5m6 * s0;
			for (int h = 0; h < m; h++) {
				const double K = a - bc * cc2[h] + bs * cs2[h];
				const double f = 1.0 / (K > c->floor ? K : c->floor);
				r[h] *= f;
				q[h] *= f;
			}
		}
	}
}
#endif
static sc_spectral pick_symbol(void) {
#ifdef SC_AVX2
	if (sc_avx2()) return symbol_column_avx2;
	return symbol_column;
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	return symbol_column_neon;
#else
	return symbol_column;
#endif
}
static void symbol_weights(charb *c) {
	for (int e = 0; e < NEDGE; e++) c->sym[e] = 2 * edge_lambda(c, e) * c->mean[e];
}

static int precondition(charb *c, const double *r, double *z, double *rho, sc_pool *p) {
	symbol_weights(c);
	return sc_fft_filter(c->fft, r, c->re, c->im, pick_symbol(), c, z, rho, p);
}

typedef struct { const double *a, *b; double *y, *plane; double f; size_t m; int op; } vec;
enum { V_DOT, V_XPAY, V_AXPY, V_DIFF2, V_COPY };
static void vec_task(size_t i0, size_t i1, void *arg, void *ws) {
	const vec *v = (const vec *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const double *a = v->a + i * v->m, *b = v->b ? v->b + i * v->m : NULL;
		double *restrict y = v->y ? v->y + i * v->m : NULL, s = 0;
		const double f = v->f;
		switch (v->op) {
			case V_DOT: s = dot_line(a, b, v->m); break;
			case V_DIFF2: s = diff2_line(a, b, v->m); break;
			case V_XPAY: for (size_t k = 0; k < v->m; k++) y[k] = a[k] + f * y[k]; break;
			case V_AXPY: for (size_t k = 0; k < v->m; k++) y[k] += f * a[k]; break;
			case V_COPY: memcpy(y, a, v->m * sizeof(double)); break;
		}
		if (v->plane) v->plane[i] = s;
	}
}
#ifdef SC_AVX2
SC_AVX2_FN static void vec_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const vec *v = (const vec *)arg;
	const size_t m = v->m;
	const __m256d vf = _mm256_set1_pd(v->f);
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const double *a = v->a + i * m, *b = v->b ? v->b + i * m : NULL;
		double *restrict y = v->y ? v->y + i * m : NULL, s = 0;
		size_t k = 0;
		switch (v->op) {
			case V_DOT: {
				__m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
				for (; k + 8 <= m; k += 8) {
					acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k),     _mm256_loadu_pd(b + k),     acc0);
					acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4), acc1);
				}
				__m256d acc = _mm256_add_pd(acc0, acc1);
				for (; k + 4 <= m; k += 4) acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), acc);
				__m128d lo = _mm256_castpd256_pd128(acc), hi = _mm256_extractf128_pd(acc, 1);
				__m128d sum2 = _mm_add_pd(lo, hi);
				double tmp[2]; _mm_storeu_pd(tmp, sum2);
				s = tmp[0] + tmp[1];
				for (; k < m; k++) s += a[k] * b[k];
				break;
			}
			case V_DIFF2: {
				__m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
				for (; k + 8 <= m; k += 8) {
					__m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + k),     _mm256_loadu_pd(b + k));
					__m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4));
					acc0 = _mm256_fmadd_pd(d0, d0, acc0);
					acc1 = _mm256_fmadd_pd(d1, d1, acc1);
				}
				__m256d acc = _mm256_add_pd(acc0, acc1);
				for (; k + 4 <= m; k += 4) {
					__m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k));
					acc = _mm256_fmadd_pd(d0, d0, acc);
				}
				__m128d lo = _mm256_castpd256_pd128(acc), hi = _mm256_extractf128_pd(acc, 1);
				__m128d sum2 = _mm_add_pd(lo, hi);
				double tmp[2]; _mm_storeu_pd(tmp, sum2);
				s = tmp[0] + tmp[1];
				for (; k < m; k++) s += (a[k] - b[k]) * (a[k] - b[k]);
				break;
			}
			case V_XPAY:
				for (; k + 4 <= m; k += 4) _mm256_storeu_pd(y + k, _mm256_fmadd_pd(vf, _mm256_loadu_pd(y + k), _mm256_loadu_pd(a + k)));
				for (; k < m; k++) y[k] = a[k] + v->f * y[k];
				break;
			case V_AXPY:
				for (; k + 4 <= m; k += 4) _mm256_storeu_pd(y + k, _mm256_fmadd_pd(vf, _mm256_loadu_pd(a + k), _mm256_loadu_pd(y + k)));
				for (; k < m; k++) y[k] += v->f * a[k];
				break;
			case V_COPY:
				memcpy(y, a, m * sizeof(double));
				break;
		}
		if (v->plane) v->plane[i] = s;
	}
}
#endif

// x += f s and r -= f q, then the planes of r . r (fused so r is not reloaded)
typedef struct { double *x, *r, *plane; const double *s, *q; double f; size_t m; } step_ctx;
static void step_task(size_t i0, size_t i1, void *arg, void *ws) {
	const step_ctx *c = (const step_ctx *)arg;
	const double f = c->f, g = -c->f;
	const size_t m = c->m;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		double *restrict x = c->x + i * m, *restrict r = c->r + i * m;
		const double *s = c->s + i * m, *q = c->q + i * m;
		pair acc = { 0, 0 };
		size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
		const float64x2_t vf = vdupq_n_f64(f), vg = vdupq_n_f64(g);
		pair acc1 = { 0, 0 };
		for (; k + 4 <= m; k += 4) {
			vst1q_f64(x + k, vfmaq_f64(vld1q_f64(x + k), vf, vld1q_f64(s + k)));
			vst1q_f64(x + k + 2, vfmaq_f64(vld1q_f64(x + k + 2), vf, vld1q_f64(s + k + 2)));
			const float64x2_t r0 = vfmaq_f64(vld1q_f64(r + k), vg, vld1q_f64(q + k));
			const float64x2_t r1 = vfmaq_f64(vld1q_f64(r + k + 2), vg, vld1q_f64(q + k + 2));
			vst1q_f64(r + k, r0);
			vst1q_f64(r + k + 2, r1);
			acc = vfmaq_f64(acc, r0, r0);
			acc1 = vfmaq_f64(acc1, r1, r1);
		}
		acc = vaddq_f64(acc, acc1);
		for (; k + 2 <= m; k += 2) {
			vst1q_f64(x + k, vfmaq_f64(vld1q_f64(x + k), vf, vld1q_f64(s + k)));
			const float64x2_t r0 = vfmaq_f64(vld1q_f64(r + k), vg, vld1q_f64(q + k));
			vst1q_f64(r + k, r0);
			acc = vfmaq_f64(acc, r0, r0);
		}
#else
		for (; k + 2 <= m; k += 2) {
			pair vx, vs, vr, vq;
			memcpy(&vx, x + k, sizeof(vx)); memcpy(&vs, s + k, sizeof(vs));
			vx += f * vs; memcpy(x + k, &vx, sizeof(vx));
			memcpy(&vr, r + k, sizeof(vr)); memcpy(&vq, q + k, sizeof(vq));
			vr += g * vq; memcpy(r + k, &vr, sizeof(vr));
			acc += vr * vr;
		}
#endif
		double rr = acc[0] + acc[1];
		for (; k < m; k++) { x[k] += f * s[k]; r[k] += g * q[k]; rr += r[k] * r[k]; }
		c->plane[i] = rr;
	}
}
// Deferred x += alpha_prev * s fused with s = z + beta * s (reads s once instead of twice).
typedef struct { double *x, *s; const double *z; double alpha, beta; size_t m; } xs_ctx;
static void xs_task(size_t i0, size_t i1, void *arg, void *ws) {
	const xs_ctx *c = (const xs_ctx *)arg;
	const double a = c->alpha, b = c->beta;
	const size_t m = c->m;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		double *restrict x = c->x + i * m, *restrict s = c->s + i * m;
		const double *z = c->z + i * m;
		for (size_t k = 0; k < m; k++) { const double sk = s[k]; x[k] += a * sk; s[k] = z[k] + b * sk; }
	}
}
#ifdef SC_AVX2
SC_AVX2_FN static void xs_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const xs_ctx *c = (const xs_ctx *)arg;
	const double a = c->alpha, b = c->beta;
	const size_t m = c->m;
	const __m256d va = _mm256_set1_pd(a), vb = _mm256_set1_pd(b);
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		double *restrict x = c->x + i * m, *restrict s = c->s + i * m;
		const double *z = c->z + i * m;
		size_t k = 0;
		for (; k + 8 <= m; k += 8) {
			const __m256d s0 = _mm256_loadu_pd(s + k), s1 = _mm256_loadu_pd(s + k + 4);
			_mm256_storeu_pd(x + k,     _mm256_fmadd_pd(va, s0, _mm256_loadu_pd(x + k)));
			_mm256_storeu_pd(x + k + 4, _mm256_fmadd_pd(va, s1, _mm256_loadu_pd(x + k + 4)));
			_mm256_storeu_pd(s + k,     _mm256_fmadd_pd(vb, s0, _mm256_loadu_pd(z + k)));
			_mm256_storeu_pd(s + k + 4, _mm256_fmadd_pd(vb, s1, _mm256_loadu_pd(z + k + 4)));
		}
		for (; k + 4 <= m; k += 4) {
			const __m256d s0 = _mm256_loadu_pd(s + k);
			_mm256_storeu_pd(x + k, _mm256_fmadd_pd(va, s0, _mm256_loadu_pd(x + k)));
			_mm256_storeu_pd(s + k, _mm256_fmadd_pd(vb, s0, _mm256_loadu_pd(z + k)));
		}
		for (; k < m; k++) { const double sk = s[k]; x[k] += a * sk; s[k] = z[k] + b * sk; }
	}
}
SC_AVX2_FN static void step_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const step_ctx *c = (const step_ctx *)arg;
	const double g = -c->f;
	const size_t m = c->m;
	const __m256d vg = _mm256_set1_pd(g);
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		double *restrict r = c->r + i * m;
		const double *q = c->q + i * m;
		__m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
		size_t k = 0;
		for (; k + 8 <= m; k += 8) {
			const __m256d r0 = _mm256_fmadd_pd(vg, _mm256_loadu_pd(q + k),     _mm256_loadu_pd(r + k));
			const __m256d r1 = _mm256_fmadd_pd(vg, _mm256_loadu_pd(q + k + 4), _mm256_loadu_pd(r + k + 4));
			_mm256_storeu_pd(r + k, r0);
			_mm256_storeu_pd(r + k + 4, r1);
			acc0 = _mm256_fmadd_pd(r0, r0, acc0);
			acc1 = _mm256_fmadd_pd(r1, r1, acc1);
		}
		__m256d acc = _mm256_add_pd(acc0, acc1);
		for (; k + 4 <= m; k += 4) {
			const __m256d r0 = _mm256_fmadd_pd(vg, _mm256_loadu_pd(q + k), _mm256_loadu_pd(r + k));
			_mm256_storeu_pd(r + k, r0);
			acc = _mm256_fmadd_pd(r0, r0, acc);
		}
		__m128d lo = _mm256_castpd256_pd128(acc), hi = _mm256_extractf128_pd(acc, 1);
		__m128d sum2 = _mm_add_pd(lo, hi);
		double tmp[2]; _mm_storeu_pd(tmp, sum2);
		double rr = tmp[0] + tmp[1];
		for (; k < m; k++) { r[k] += g * q[k]; rr += r[k] * r[k]; }
		c->plane[i] = rr;
	}
}
#endif
static double sum_planes(const charb *c) {
	double s = 0;
	for (int i = 0; i < c->d[0]; i++) s += c->plane[i];
	return s;
}

static double vec_sum(charb *c, int op, const double *a, const double *b, sc_pool *p) {
	vec v = { a, b, NULL, c->plane, 0, c->s[0], op };
#ifdef SC_AVX2
	if (sc_avx2()) { sc_parallel(p, (size_t)c->d[0], vec_task_avx2, &v, 0); return sum_planes(c); }
#endif
	sc_parallel(p, (size_t)c->d[0], vec_task, &v, 0);
	return sum_planes(c);
}
static void vec_update(charb *c, int op, double *y, double f, const double *a, sc_pool *p) {
	vec v = { a, NULL, y, NULL, f, c->s[0], op };
#ifdef SC_AVX2
	if (sc_avx2()) { sc_parallel(p, (size_t)c->d[0], vec_task_avx2, &v, 0); return; }
#endif
	sc_parallel(p, (size_t)c->d[0], vec_task, &v, 0);
}
// out = A u. Only read the dot product after all planes have been written.
static int apply_operator(charb *c, const double *u, double *out, double *dot, sc_pool *p) {
	c->src = u;
	c->dst = out;
	c->dots = dot != NULL;
	sc_task task = operator_task;
	size_t scratch = 0;
#ifdef SC_AVX2
	if (c->fly) {
		task = operator_fly_task;
		scratch = (2 * c->s[0] + (size_t)c->d[2] + 1) * sizeof(double);
	}
#endif
	if (!sc_parallel(p, (size_t)c->d[0], task, c, scratch)) return 0;
	if (dot) *dot = sum_planes(c);
	return 1;
}

// As scipy.sparse.linalg.cg, x holding the start.
static int solve_pcg(charb *c, const double *b, double *x, double *r, double *z, double *s, double *q, sc_pool *p) {
	const double bb = vec_sum(c, V_DOT, b, b, p), atol = 1e-4 * sqrt(bb);
	double rho0 = 1, pending_alpha = 0;
	int has_pending = 0;
	if (bb == 0) { memset(x, 0, c->nv * sizeof(double)); return 1; }
	if (!apply_operator(c, x, r, NULL, p)) return 0;
	vec_update(c, V_XPAY, r, -1, b, p);
	double rr = vec_sum(c, V_DOT, r, r, p);
	for (int it = 0; it < 20; it++) {
		if (sqrt(rr) < atol) break;
		double rho = 0;
		if (!precondition(c, r, z, &rho, p)) return 0;
		if (it) {
			if (has_pending) {
				xs_ctx xs = { x, s, z, pending_alpha, rho / rho0, c->s[0] };
#ifdef SC_AVX2
				if (sc_avx2()) sc_parallel(p, (size_t)c->d[0], xs_task_avx2, &xs, 0);
				else
#endif
				sc_parallel(p, (size_t)c->d[0], xs_task, &xs, 0);
				has_pending = 0;
			} else {
				vec_update(c, V_XPAY, s, rho / rho0, z, p);
			}
		} else {
			double *tmp = s; s = z; z = tmp; // zero-copy s = z on first step
		}
		double sq;
		if (!apply_operator(c, s, q, &sq, p)) return 0;
		const double alpha = rho / sq;
		step_ctx st = { x, r, c->plane, s, q, alpha, c->s[0] };
#ifdef SC_AVX2
		if (sc_avx2()) {
			sc_parallel(p, (size_t)c->d[0], step_task_avx2, &st, 0);
			pending_alpha = alpha;
			has_pending = 1;
		} else
#endif
		sc_parallel(p, (size_t)c->d[0], step_task, &st, 0);
		rr = sum_planes(c);
		rho0 = rho;
	}
	if (has_pending) vec_update(c, V_AXPY, x, pending_alpha, s, p);
	return 1;
}

// Discrepancy principle: the weight at which the quadratic solution is as
// rough across PE as the noise along PE.
static double morozov(charb *c, const double *b, double target, double ratio, double *hr, double *u, double *t, sc_pool *p) {
	const size_t nb = sc_fft_bins(c->fft);
	double *hi_ = hr + nb, lo = 1e-3, hi = 1e4, best = 1;
	const sc_spectral sym = pick_symbol();
	if (!sc_rfft3(c->fft, b, hr, hi_, p)) return -1;
	for (int e = 0; e < NEDGE; e++) c->mean[e] = 1;
	c->floor = 1e-12;
	for (int it = 0; it < 20; it++) {
		best = sqrt(lo * hi);
		c->lam[0] = c->lam[1] = best;
		c->lam[2] = best * ratio;
		symbol_weights(c);
		if (!sc_irfft3_filter(c->fft, hr, hi_, sym, c, c->re, c->im, u, p)) return -1;
		const double g = sc_cross_grad_sd_d(u, c->d, t, p);
		if (fabs(g - target) / sc_max(target, 1e-12) < 0.05) break;
		if (g > target) lo = best; else hi = best;
	}
	return best;
}

typedef struct { const double *f0; const unsigned char *valid; double *b; size_t n; } rhs_ctx;
static void rhs_task(size_t i0, size_t i1, void *arg, void *ws) {
	const rhs_ctx *c = (const rhs_ctx *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) c->b[i] = c->valid[i / c->n] ? c->f0[i] : 0;
}

sc_status sc_charbonnier(const double *f0, const unsigned char *valid, const int d[3], double tau, sc_pool *p, double *u) {
	const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2];
	const int fly = sc_avx2();
	charb c = { .d = d, .s = { (size_t)d[1] * (size_t)d[2], (size_t)d[2], 1 }, .nv = nv, .valid = valid, .fly = fly };
	sc_fft *fft = sc_fft_create(d);
	c.fft = fft;
	const size_t nb = fft ? sc_fft_bins(fft) : 0;
	// With fly=1, edge weights w[0..8] are not stored: only 6 volumes + morozov scratch are needed.
	const size_t mor_need = 2 * nb + 4 * nv; // hr, hi, u, t(2*nv), plus b at end
	const size_t buf_n = fly ? (mor_need > 6 * nv ? mor_need : 6 * nv) : (NEDGE + 6) * nv;
	double *buf = SC_NEW(double, buf_n);
	double *spec = SC_NEW(double, 2 * nb);
	double *small = SC_NEW(double, (size_t)d[0] * NEDGE + 2 * (size_t)(d[0] + d[1] + d[2]));
	sc_status st = SC_ERR_MEM;
	if (!fft || !buf || !spec || !small) goto done;
	if (!fly) for (int e = 0; e < NEDGE; e++) c.w[e] = buf + (size_t)e * nv;
	double *base6 = buf + buf_n - 6 * nv;
	double *x = base6, *r = x + nv, *z = r + nv, *s = z + nv, *q = s + nv, *b = q + nv;
	c.re = spec;
	c.im = spec + nb;
	c.plane = small;
	double *cs = small + (size_t)d[0] * NEDGE;
	for (int a = 0; a < 3; a++) {
		c.cs_c[a] = cs; cs += d[a];
		c.cs_s[a] = cs; cs += d[a];
		for (int k = 0; k < d[a]; k++) {
			const double w = 2 * SC_PI * k / d[a];
			c.cs_c[a][k] = cos(w);
			c.cs_s[a][k] = sin(w);
		}
	}
	rhs_ctx rc = { f0, valid, b, c.s[1] };
	sc_parallel(p, nv, rhs_task, &rc, 0);

	double sd[3];
	field_noise(f0, valid, d, buf, sd, p);
	const double cross = 0.5 * (sd[0] + sd[1]), ratio = pow(sd[2] / sc_max(cross, 1e-8), 2);
	c.delta = tau * cross;
	// x, r, z, s, q (and w when !fly) are not in use yet: scratch before b.
	const double lam = morozov(&c, b, sd[2], ratio, buf, buf + 2 * nb, buf + 2 * nb + nv, p);
	if (lam < 0) goto done;
	c.lam[0] = c.lam[1] = lam;
	c.lam[2] = lam * ratio;
	c.floor = 1e-8;

	memcpy(u, f0, nv * sizeof(double));
	for (int it = 0; it < 5; it++) {
		c.src = c.iter = u;
		sc_parallel(p, (size_t)d[0], weight_task, &c, 0);
		for (int e = 0; e < NEDGE; e++) {
			double sum = 0, m = 1;
			for (int i = 0; i < d[0]; i++) sum += c.plane[(size_t)i * NEDGE + (size_t)e];
			for (int a = 0; a < 3; a++) m *= d[a] - (edge_lo[e][a] | edge_hi[e][a]);
			c.mean[e] = sum / m;
		}
		vec_update(&c, V_COPY, x, 0, u, p);
		if (!solve_pcg(&c, b, x, r, z, s, q, p)) goto done;
		const double change = sqrt(vec_sum(&c, V_DIFF2, x, u, p) / (double)nv);
		vec_update(&c, V_COPY, u, 0, x, p);
		if (change < 1e-5) break;
	}
	st = SC_OK;
done:
	sc_fft_free(fft);
	free(buf);
	free(spec);
	free(small);
	return st;
}
