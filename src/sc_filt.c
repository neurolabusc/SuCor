// sc_filt.c -- the scipy.ndimage operations SuCor uses, with scipy's borders.
#include "sc_core.h"
#include "sc_simd.h"

static inline int border_index(int i, int n, int border) {
	if (i >= 0 && i < n) return i;
	if (border == SC_NEAREST) return i < 0 ? 0 : n - 1;
	// d c b a | a b c d | d c b a
	const int period = 2 * n;
	i %= period;
	if (i < 0) i += period;
	return i < n ? i : period - 1 - i;
}

// Half of the normalized kernel: w[0] is the center. Uses stack buf if r <= 64.
static double *gauss_kernel(double sigma, int r, double *sbuf) {
	double *w = r <= 64 ? sbuf : SC_NEW(double, (size_t)r + 1);
	if (!w) return NULL;
	double sum = 0;
	for (int j = 0; j <= r; j++) {
		w[j] = exp(-0.5 / (sigma * sigma) * ((double)j * j));
		sum += j ? 2 * w[j] : w[j];
	}
	for (int j = 0; j <= r; j++) w[j] /= sum;
	return w;
}

double sc_fwhm_sigma(double fwhm) { return fwhm / sqrt(8 * log(2)); }

void sc_block_dims(const int d[3], int ss, int o[3]) {
	for (int a = 0; a < 3; a++) o[a] = (d[a] + ss - 1) / ss;
}

// Linear interpolation of one axis: samples i[0], i[1], weight w on the second.
typedef struct { int *i[2]; double *w; char *out; } axis_table;

static void tables_free(axis_table t[3]) {
	for (int a = 0; a < 3; a++) { free(t[a].i[0]); free(t[a].i[1]); free(t[a].w); free(t[a].out); }
}
static int tables(axis_table t[3], const int d[3]) {
	int ok = 1;
	for (int a = 0; a < 3; a++) {
		const size_t n = (size_t)d[a];
		t[a].i[0] = SC_NEW(int, n); t[a].i[1] = SC_NEW(int, n);
		t[a].w = SC_NEW(double, n); t[a].out = (char *)calloc(n, 1);
		ok = ok && t[a].i[0] && t[a].i[1] && t[a].w && t[a].out;
	}
	return ok;
}
static void table_set(axis_table *t, int i, double x, int n) {
	const int f = (int)floor(x);
	t->i[0][i] = f;
	t->i[1][i] = f < n - 1 ? f + 1 : f;
	t->w[i] = x - f;
}

#define SEG 1024 // samples of a row in one unit of work (fits L1/L2 across 2r+1 neighbors)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
typedef double pair __attribute__((vector_size(16)));
#ifdef SC_AVX2
typedef double quad __attribute__((vector_size(32)));
#endif
#define REAL float
#define NAME(x) CAT(x, _f)
#include "sc_filt.inc"
#undef REAL
#undef NAME
#define REAL double
#define NAME(x) CAT(x, _d)
#include "sc_filt.inc"

int sc_upsample_d(const double *v, const int cd[3], int ss, double *out, const int d[3], sc_pool *p) {
	axis_table t[3];
	int ok = tables(t, d);
	for (int a = 0; ok && a < 3; a++)
		for (int i = 0; i < d[a]; i++) {
			double x = (i - 0.5 * (ss - 1)) / ss;
			x = x < 0 ? 0 : x > cd[a] - 1 ? cd[a] - 1 : x;
			table_set(&t[a], i, x, cd[a]);
		}
	tctx_d c = { v, out, cd, d, t };
#ifdef SC_AVX2
	if (ok) ok = sc_parallel(p, (size_t)d[0], sc_avx2() ? tri_planes_avx2_d : tri_planes_d, &c, (size_t)cd[2] * sizeof(double));
#else
	if (ok) ok = sc_parallel(p, (size_t)d[0], tri_planes_d, &c, (size_t)cd[2] * sizeof(double));
#endif
	tables_free(t);
	return ok;
}

// DIPY's fluid levels interpolate z, then y, then x in float32, even for PE=i or j.
typedef struct { const float *v; float *out; size_t src[3], dst[3]; int dim[3], cd[3], ss; } expand_ctx;
typedef struct { size_t lo, hi; float w0, w1; } linear_sample;

static inline linear_sample expand_axis(const expand_ctx *c, int axis, int i, float scale, float shift) {
	const int last = c->cd[axis] - 1;
	const float x = fminf(fmaxf(scale * i - shift, 0), last);
	const int a = (int)x;
	const float w = x - a;
	const size_t step = c->src[axis];
	return (linear_sample){ a * step, (a < last ? a + 1 : a) * step, 1 - w, w };
}

static inline float blend_z(const float *v, linear_sample z) {
	return z.w0 * v[z.lo] + z.w1 * v[z.hi];
}

static void expand_planes(size_t lo, size_t hi, void *arg, void *ws) {
	const expand_ctx *c = arg;
	const float scale = 1.0f / c->ss, shift = (c->ss - 1) / (2.0f * c->ss);
	(void)ws;
	for (size_t i = lo; i < hi; i++) {
		const linear_sample x = expand_axis(c, 0, (int)i, scale, shift);
		for (int j = 0; j < c->dim[1]; j++) {
			const linear_sample y = expand_axis(c, 1, j, scale, shift);
			const float *a = c->v + x.lo, *b = c->v + x.hi;
			float *dst = c->out + i * c->dst[0] + j * c->dst[1];
			for (int k = 0; k < c->dim[2]; k++) {
				const linear_sample z = expand_axis(c, 2, k, scale, shift);
				dst[k * c->dst[2]] = x.w0 * (y.w0 * blend_z(a + y.lo, z) + y.w1 * blend_z(a + y.hi, z))
				                   + x.w1 * (y.w0 * blend_z(b + y.lo, z) + y.w1 * blend_z(b + y.hi, z));
			}
		}
	}
}

void sc_upsample_f(const float *v, const int cd[3], int ss, float *out, const sc_geom *g, sc_pool *p) {
	expand_ctx c = { .v = v, .out = out, .ss = ss };
	size_t src = 1, dst = 1;
	for (int i = 2; i >= 0; i--) {
		const int ax = g->ax[i];
		c.src[ax] = src; c.dst[ax] = dst;
		c.cd[ax] = cd[i]; c.dim[ax] = g->d[i];
		src *= cd[i]; dst *= g->d[i];
	}
	sc_parallel(p, (size_t)c.dim[0], expand_planes, &c, 0);
}

int sc_gauss_into_f(const float *src, float *dst, float *tmp, const int d[3], const double sigma[3], const int order[3], int border, int every, sc_pool *p) {
	return gauss_f(src, dst, tmp, d, sigma, order, border, every, p, NULL);
}
int sc_gauss_into_max_f(const float *src, float *dst, float *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p, double *out_max) {
	return gauss_f(src, dst, tmp, d, sigma, order, border, 1, p, out_max);
}

// Python's round(s * 0.5): ties to even.
void sc_half_dims(const int d[3], int o[3]) {
	for (int a = 0; a < 3; a++) o[a] = (int)rint(d[a] * 0.5);
}

// The corner samples of both grids coincide. Like scipy, a coordinate that
// rounding puts past the last sample gives 0.
int sc_half_f(const float *v, const int d[3], float *out) {
	int o[3];
	sc_half_dims(d, o);
	int si0[3][256], si1[3][256];
	double sw[3][256];
	char so[3][256];
	const int use_stack = o[0] <= 256 && o[1] <= 256 && o[2] <= 256;
	axis_table t[3];
	int ok = 1;
	if (use_stack) {
		for (int a = 0; a < 3; a++) {
			t[a].i[0] = si0[a]; t[a].i[1] = si1[a]; t[a].w = sw[a]; t[a].out = so[a];
			memset(so[a], 0, (size_t)o[a]);
		}
	} else ok = tables(t, o);
	for (int a = 0; ok && a < 3; a++) {
		const double ratio = o[a] > 1 ? (double)(d[a] - 1) / (double)(o[a] - 1) : 1.0;
		for (int i = 0; i < o[a]; i++) {
			const double x = i * ratio;
			if (x > d[a] - 1) t[a].out[i] = 1;
			table_set(&t[a], i, sc_min(x, d[a] - 1), d[a]);
		}
	}
	tctx_f c = { v, out, d, o, t };
	double rbuf[512];
	const int r_stack = d[2] <= 512;
	double *rws = ok ? (r_stack ? rbuf : SC_NEW(double, (size_t)d[2])) : NULL;
	if (!rws) ok = 0;
#ifdef SC_AVX2
	if (ok) sc_parallel_buf(NULL, (size_t)o[0], sc_avx2() ? tri_planes_avx2_f : tri_planes_f, &c, rws, (size_t)d[2] * sizeof(double));
#else
	if (ok) sc_parallel_buf(NULL, (size_t)o[0], tri_planes_f, &c, rws, (size_t)d[2] * sizeof(double));
#endif
	if (rws && !r_stack) free(rws);
	if (!use_stack) tables_free(t);
	return ok;
}

// ------------------------------------------------------------ cubic B-spline

#define SPLINE_PAD 12 // scipy's

// Interpolation coefficients of one line (scipy's ni_splines.c recursions).
static void prefilter_line(double *c, int n, int mirror) {
	const double z = sqrt(3.0) - 2.0;
	if (n < 2) return;
	for (int i = 0; i < n; i++) c[i] *= 6.0;
	double zi = z;
	if (mirror) {
		const double zn = pow(z, n - 1);
		c[0] += zn * c[n - 1];
		for (int i = 1; i < n - 1; i++, zi *= z) c[0] += zi * (c[i] + zn * c[n - 1 - i]);
		c[0] /= 1 - zn * zn;
	} else {
		const double zn = pow(z, n), c0 = c[0];
		c[0] += zn * c[n - 1];
		for (int i = 1; i < n; i++, zi *= z) c[0] += zi * (c[i] + zn * c[n - 1 - i]);
		c[0] = c[0] * z / (1 - zn * zn) + c0;
	}
	for (int i = 1; i < n; i++) c[i] += z * c[i - 1];
	if (mirror) c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1);
	else c[n - 1] *= z / (z - 1);
	for (int i = n - 2; i >= 0; i--) c[i] = z * (c[i + 1] - c[i]);
}

typedef struct { double *c; const double *M; double *out; const int *d; int pd[3]; int axis, zero; } spline_ctx;

static void prefilter_task(size_t i0, size_t i1, void *arg, void *ws) {
	const spline_ctx *s = (const spline_ctx *)arg;
	const int n = s->pd[s->axis];
	const size_t stride = s->axis == 2 ? 1 : s->axis == 1 ? (size_t)s->pd[2] : (size_t)s->pd[1] * (size_t)s->pd[2];
	double *line = (double *)ws;
	for (size_t u = i0; u < i1; u++) {
		double *p = s->c + (u / stride) * stride * (size_t)n + u % stride;
		for (int i = 0; i < n; i++) line[i] = p[(size_t)i * stride];
		prefilter_line(line, n, s->zero);
		for (int i = 0; i < n; i++) p[(size_t)i * stride] = line[i];
	}
}

static void spline_task(size_t i0, size_t i1, void *arg, void *ws) {
	const spline_ctx *s = (const spline_ctx *)arg;
	const int *d = s->d, pd0 = s->pd[0], pd1 = s->pd[1], pd2 = s->pd[2];
	const size_t ps1 = (size_t)pd2, ps0 = (size_t)pd1 * ps1;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		for (int j = 0; j < d[1]; j++) {
			double *dst = s->out + (i * (size_t)d[1] + (size_t)j) * (size_t)d[2];
			for (int k = 0; k < d[2]; k++) {
				double w[3][4], acc = 0;
				int at[3];
				for (int a = 0; a < 3; a++) {
					double x = s->M[4 * a] * (double)i + s->M[4 * a + 1] * j + s->M[4 * a + 2] * k + s->M[4 * a + 3] + SPLINE_PAD;
					if (!s->zero) x = x < 0 ? 0 : x > s->pd[a] - 1 ? s->pd[a] - 1 : x;
					else x = x < -4 ? -4 : x > s->pd[a] + 4 ? s->pd[a] + 4 : x; // all support outside
					const double f = floor(x), y = x - f, z = 1 - y;
					at[a] = (int)f - 1;
					w[a][0] = z * z * z / 6;
					w[a][1] = (y * y * (y - 2) * 3 + 4) / 6;
					w[a][2] = (z * z * (z - 2) * 3 + 4) / 6;
					w[a][3] = 1 - w[a][0] - w[a][1] - w[a][2];
				}
				if (at[0] >= 0 && at[0] + 3 < pd0 && at[1] >= 0 && at[1] + 3 < pd1 && at[2] >= 0 && at[2] + 3 < pd2) {
					const double *base = s->c + (size_t)at[0] * ps0 + (size_t)at[1] * ps1 + (size_t)at[2];
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					const float64x2_t wz0 = vld1q_f64(w[2]), wz1 = vld1q_f64(w[2] + 2);
					for (int p = 0; p < 4; p++) {
						const double *plane = base + (size_t)p * ps0;
						double psum = 0;
						for (int q = 0; q < 4; q++) {
							const double *row = plane + (size_t)q * ps1;
							const float64x2_t s2 = vaddq_f64(vmulq_f64(wz0, vld1q_f64(row)), vmulq_f64(wz1, vld1q_f64(row + 2)));
							psum += w[1][q] * vaddvq_f64(s2);
						}
						acc += w[0][p] * psum;
					}
#else
					for (int p = 0; p < 4; p++) {
						const double *plane = base + (size_t)p * ps0;
						double psum = 0;
						for (int q = 0; q < 4; q++) {
							const double *row = plane + (size_t)q * ps1;
							psum += w[1][q] * (w[2][0] * row[0] + w[2][1] * row[1] + w[2][2] * row[2] + w[2][3] * row[3]);
						}
						acc += w[0][p] * psum;
					}
#endif
				} else {
					for (int p = 0; p < 4; p++) {
						int x = at[0] + p;
						if (x < 0 || x >= pd0) { if (s->zero) continue; x = x < 0 ? 0 : pd0 - 1; }
						for (int q = 0; q < 4; q++) {
							int y = at[1] + q;
							if (y < 0 || y >= pd1) { if (s->zero) continue; y = y < 0 ? 0 : pd1 - 1; }
							const double *row = s->c + (size_t)x * ps0 + (size_t)y * ps1;
							double sum = 0;
							for (int r = 0; r < 4; r++) {
								int z = at[2] + r;
								if (z < 0 || z >= pd2) { if (s->zero) continue; z = z < 0 ? 0 : pd2 - 1; }
								sum += w[2][r] * row[z];
							}
							acc += w[0][p] * w[1][q] * sum;
						}
					}
				}
				dst[k] = acc;
			}
		}
	}
}

#ifdef SC_AVX2
SC_AVX2_FN static void spline_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const spline_ctx *s = (const spline_ctx *)arg;
	const int *d = s->d, pd0 = s->pd[0], pd1 = s->pd[1], pd2 = s->pd[2];
	const size_t ps1 = (size_t)pd2, ps0 = (size_t)pd1 * ps1;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		for (int j = 0; j < d[1]; j++) {
			double *dst = s->out + (i * (size_t)d[1] + (size_t)j) * (size_t)d[2];
			for (int k = 0; k < d[2]; k++) {
				double w[3][4], acc = 0;
				int at[3];
				for (int a = 0; a < 3; a++) {
					double x = s->M[4 * a] * (double)i + s->M[4 * a + 1] * j + s->M[4 * a + 2] * k + s->M[4 * a + 3] + SPLINE_PAD;
					if (!s->zero) x = x < 0 ? 0 : x > s->pd[a] - 1 ? s->pd[a] - 1 : x;
					else x = x < -4 ? -4 : x > s->pd[a] + 4 ? s->pd[a] + 4 : x;
					const double f = floor(x), y = x - f, z = 1 - y;
					at[a] = (int)f - 1;
					w[a][0] = z * z * z / 6;
					w[a][1] = (y * y * (y - 2) * 3 + 4) / 6;
					w[a][2] = (z * z * (z - 2) * 3 + 4) / 6;
					w[a][3] = 1 - w[a][0] - w[a][1] - w[a][2];
				}
				if (at[0] >= 0 && at[0] + 3 < pd0 && at[1] >= 0 && at[1] + 3 < pd1 && at[2] >= 0 && at[2] + 3 < pd2) {
					const double *base = s->c + (size_t)at[0] * ps0 + (size_t)at[1] * ps1 + (size_t)at[2];
					const __m256d wz = _mm256_loadu_pd(w[2]);
					__m256d vtot = _mm256_setzero_pd();
					for (int p = 0; p < 4; p++) {
						const double *plane = base + (size_t)p * ps0;
						__m256d pvec = _mm256_mul_pd(_mm256_set1_pd(w[1][0]), _mm256_loadu_pd(plane));
						pvec = _mm256_fmadd_pd(_mm256_set1_pd(w[1][1]), _mm256_loadu_pd(plane + ps1), pvec);
						pvec = _mm256_fmadd_pd(_mm256_set1_pd(w[1][2]), _mm256_loadu_pd(plane + 2 * ps1), pvec);
						pvec = _mm256_fmadd_pd(_mm256_set1_pd(w[1][3]), _mm256_loadu_pd(plane + 3 * ps1), pvec);
						vtot = _mm256_fmadd_pd(_mm256_set1_pd(w[0][p]), pvec, vtot);
					}
					const __m256d prod = _mm256_mul_pd(vtot, wz);
					const __m128d lo = _mm256_castpd256_pd128(prod), hi = _mm256_extractf128_pd(prod, 1);
					double tmp[2]; _mm_storeu_pd(tmp, _mm_add_pd(lo, hi));
					acc = tmp[0] + tmp[1];
				} else {
					for (int p = 0; p < 4; p++) {
						int x = at[0] + p;
						if (x < 0 || x >= pd0) { if (s->zero) continue; x = x < 0 ? 0 : pd0 - 1; }
						for (int q = 0; q < 4; q++) {
							int y = at[1] + q;
							if (y < 0 || y >= pd1) { if (s->zero) continue; y = y < 0 ? 0 : pd1 - 1; }
							const double *row = s->c + (size_t)x * ps0 + (size_t)y * ps1;
							double sum = 0;
							for (int r = 0; r < 4; r++) {
								int z = at[2] + r;
								if (z < 0 || z >= pd2) { if (s->zero) continue; z = z < 0 ? 0 : pd2 - 1; }
								sum += w[2][r] * row[z];
							}
							acc += w[0][p] * w[1][q] * sum;
						}
					}
				}
				dst[k] = acc;
			}
		}
	}
}
#endif

int sc_spline_affine(const double *v, const int d[3], const double M[12], int zero, double *out, sc_pool *p) {
	spline_ctx s = { NULL, M, out, d, { d[0] + 2 * SPLINE_PAD, d[1] + 2 * SPLINE_PAD, d[2] + 2 * SPLINE_PAD }, 0, zero };
	const size_t nv = (size_t)s.pd[0] * (size_t)s.pd[1] * (size_t)s.pd[2];
	double *c = s.c = SC_NEW(double, nv);
	if (!c) return 0;
	for (int i = 0; i < s.pd[0]; i++)
		for (int j = 0; j < s.pd[1]; j++)
			for (int k = 0; k < s.pd[2]; k++) {
				const int x = i - SPLINE_PAD, y = j - SPLINE_PAD, z = k - SPLINE_PAD;
				const int cx = border_index(x, d[0], SC_NEAREST), cy = border_index(y, d[1], SC_NEAREST), cz = border_index(z, d[2], SC_NEAREST);
				*c++ = zero && (cx != x || cy != y || cz != z) ? 0 : v[((size_t)cx * (size_t)d[1] + (size_t)cy) * (size_t)d[2] + (size_t)cz];
			}
	int ok = 1;
	for (s.axis = 0; ok && s.axis < 3; s.axis++)
		ok = sc_parallel(p, nv / (size_t)s.pd[s.axis], prefilter_task, &s, sizeof(double) * (size_t)s.pd[s.axis]);
	if (ok) {
#ifdef SC_AVX2
		ok = sc_parallel(p, (size_t)d[0], sc_avx2() ? spline_task_avx2 : spline_task, &s, 0);
#else
		ok = sc_parallel(p, (size_t)d[0], spline_task, &s, 0);
#endif
	}
	free(s.c);
	return ok;
}

// ------------------------------------------------------ masks and statistics

// Binary erosion by the 6-neighbor cross; outside the volume counts as empty.
int sc_erode(unsigned char *m, const int d[3], int iterations) {
	const size_t s0 = (size_t)d[1] * (size_t)d[2], s1 = (size_t)d[2], nv = (size_t)d[0] * s0;
	unsigned char *t = SC_NEW(unsigned char, nv);
	if (!t) return 0;
	for (int it = 0; it < iterations; it++) {
		memcpy(t, m, nv);
		size_t q = 0;
		for (int i = 0; i < d[0]; i++)
			for (int j = 0; j < d[1]; j++)
				for (int k = 0; k < d[2]; k++, q++)
					m[q] = i > 0 && i < d[0] - 1 && j > 0 && j < d[1] - 1 && k > 0 && k < d[2] - 1
					    && t[q] && t[q - s0] && t[q + s0] && t[q - s1] && t[q + s1] && t[q - 1] && t[q + 1];
	}
	free(t);
	return 1;
}

// k-th smallest, partially sorts x
static double sc_select(double *x, size_t n, size_t k) {
	ptrdiff_t lo = 0, hi = (ptrdiff_t)n - 1;
	const ptrdiff_t kk = (ptrdiff_t)k;
	while (lo < hi) {
		const double a = x[lo], b = x[lo + (hi - lo) / 2], c = x[hi];
		const double piv = a < b ? (b < c ? b : a < c ? c : a) : (a < c ? a : b < c ? c : b);
		ptrdiff_t i = lo, j = hi;
		while (i <= j) {
			while (x[i] < piv) i++;
			while (x[j] > piv) j--;
			if (i <= j) { const double t = x[i]; x[i++] = x[j]; x[j--] = t; }
		}
		if (kk <= j) hi = j;
		else if (kk >= i) lo = i;
		else break;
	}
	return x[k];
}

// Splits x into blocks of samples below, inside and above the bracket [lo, hi].
// mode: 0 = raw x[i], 1 = fabs(x[i] - center), 2 = (double)fabsf((float)x[i] - (float)center).
#define SPLIT 65536
typedef struct { const double *x; size_t n; double lo, hi, center; int mode; size_t *less, *at; double *mid; } split;
static inline double split_val(double x, double center, int mode) {
	if (mode == 0) return x;
	if (mode == 1) return fabs(x - center);
	return (double)fabsf((float)x - (float)center);
}
static void split_count(size_t i0, size_t i1, void *arg, void *ws) {
	const split *s = (const split *)arg;
	const double lo = s->lo, hi = s->hi, center = s->center;
	const int mode = s->mode;
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t end = (b + 1) * SPLIT < s->n ? (b + 1) * SPLIT : s->n;
		size_t less = 0, upto = 0;
		for (size_t i = b * SPLIT; i < end; i++) {
			const double v = split_val(s->x[i], center, mode);
			less += v < lo;
			upto += !(v > hi);
		}
		s->less[b] = less;
		s->at[b + 1] = upto - less;
	}
}
static void split_take(size_t i0, size_t i1, void *arg, void *ws) {
	const split *s = (const split *)arg;
	const double lo = s->lo, hi = s->hi, center = s->center;
	const int mode = s->mode;
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t end = (b + 1) * SPLIT < s->n ? (b + 1) * SPLIT : s->n;
		double *m = s->mid + s->at[b];
		for (size_t i = b * SPLIT; i < end; i++) {
			const double v = split_val(s->x[i], center, mode);
			if (!(v < lo || v > hi)) *m++ = v;
		}
	}
}
#ifdef SC_AVX2
SC_AVX2_FN static inline __m256d split_vec_avx2(const double *p, __m256d vcenter, __m256d absmask, __m128 vfcenter, __m128 vfabsmask, int mode) {
	const __m256d v = _mm256_loadu_pd(p);
	if (mode == 0) return v;
	if (mode == 1) return _mm256_and_pd(_mm256_sub_pd(v, vcenter), absmask);
	const __m128 vf = _mm_and_ps(_mm_sub_ps(_mm256_cvtpd_ps(v), vfcenter), vfabsmask);
	return _mm256_cvtps_pd(vf);
}
SC_AVX2_FN static void split_count_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const split *s = (const split *)arg;
	const double lo = s->lo, hi = s->hi, center = s->center;
	const int mode = s->mode;
	const __m256d vlo = _mm256_set1_pd(lo), vhi = _mm256_set1_pd(hi), vcenter = _mm256_set1_pd(center);
	const __m256d absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
	const __m128 vfcenter = _mm_set1_ps((float)center), vfabsmask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t start = b * SPLIT, end = (b + 1) * SPLIT < s->n ? (b + 1) * SPLIT : s->n;
		size_t less = 0, upto = 0, i = start;
		for (; i + 4 <= end; i += 4) {
			const __m256d v = split_vec_avx2(s->x + i, vcenter, absmask, vfcenter, vfabsmask, mode);
			less += (size_t)__builtin_popcount((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(v, vlo, _CMP_LT_OQ)));
			upto += (size_t)__builtin_popcount((unsigned)_mm256_movemask_pd(_mm256_cmp_pd(v, vhi, _CMP_NGT_UQ)));
		}
		for (; i < end; i++) {
			const double v = split_val(s->x[i], center, mode);
			less += v < lo;
			upto += !(v > hi);
		}
		s->less[b] = less;
		s->at[b + 1] = upto - less;
	}
}
SC_AVX2_FN static void split_take_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const split *s = (const split *)arg;
	const double lo = s->lo, hi = s->hi, center = s->center;
	const int mode = s->mode;
	const __m256d vlo = _mm256_set1_pd(lo), vhi = _mm256_set1_pd(hi), vcenter = _mm256_set1_pd(center);
	const __m256d absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
	const __m128 vfcenter = _mm_set1_ps((float)center), vfabsmask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t start = b * SPLIT, end = (b + 1) * SPLIT < s->n ? (b + 1) * SPLIT : s->n;
		double *m = s->mid + s->at[b];
		size_t i = start;
		for (; i + 4 <= end; i += 4) {
			const __m256d v = split_vec_avx2(s->x + i, vcenter, absmask, vfcenter, vfabsmask, mode);
			const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(v, vlo, _CMP_NLT_UQ), _mm256_cmp_pd(v, vhi, _CMP_NGT_UQ));
			const int mask = _mm256_movemask_pd(ok);
			if (!mask) continue;
			if (mask == 0xF) { _mm256_storeu_pd(m, v); m += 4; continue; }
			double t[4]; _mm256_storeu_pd(t, v);
			if (mask & 1) *m++ = t[0];
			if (mask & 2) *m++ = t[1];
			if (mask & 4) *m++ = t[2];
			if (mask & 8) *m++ = t[3];
		}
		for (; i < end; i++) {
			const double v = split_val(s->x[i], center, mode);
			if (!(v < lo || v > hi)) *m++ = v;
		}
	}
}
#endif

// Exact order statistic(s) without modifying x for large arrays: samples a
// tight bracket so that few elements enter quickselect. Falls back to
// in-place sc_select if the bracket misses or has too many ties.
static int sc_select_bracket_ex(const double *x, size_t n, size_t k, int neighbor, double center, int mode, double *out_a, double *out_b, sc_pool *p) {
	enum { NS = 8192, SIDE = 136 }; // 3 standard deviations of the rank among the samples
	if (n < 8 * NS) return 0;
	double *samp = SC_NEW(double, NS); // too large for the stack of a WASM thread
	if (!samp) return 0;
	for (int i = 0; i < NS; i++) samp[i] = split_val(x[(uint64_t)i * (n - 1) / (NS - 1)], center, mode); // size_t has 32 bits in WASM
	const int pos = (int)((double)k * (NS - 1.0) / (double)(n - 1));
	const double lo_piv = sc_select(samp, NS, (size_t)(pos > SIDE ? pos - SIDE : 0));
	const double hi_piv = sc_select(samp, NS, (size_t)(pos + SIDE < NS - 1 ? pos + SIDE : NS - 1));
	free(samp);
	if (!(lo_piv < hi_piv)) return 0;
	const size_t cap = n / 3 + 64, nb = (n + SPLIT - 1) / SPLIT;
	size_t *counts = SC_NEW(size_t, 2 * nb + 1);
	if (!counts) return 0;
	split s = { x, n, lo_piv, hi_piv, center, mode, counts, counts + nb, NULL };
#ifdef SC_AVX2
	sc_parallel(p, nb, sc_avx2() ? split_count_avx2 : split_count, &s, 0);
#else
	sc_parallel(p, nb, split_count, &s, 0);
#endif
	size_t n_less = 0;
	s.at[0] = 0;
	for (size_t b = 0; b < nb; b++) { n_less += s.less[b]; s.at[b + 1] += s.at[b]; }
	const size_t n_mid = s.at[nb], mk = k - n_less;
	// the neighbor must be inside as well
	if (n_mid <= cap && k >= n_less + (neighbor < 0) && k + (neighbor > 0) < n_less + n_mid) s.mid = SC_NEW(double, n_mid);
#ifdef SC_AVX2
	if (s.mid) sc_parallel(p, nb, sc_avx2() ? split_take_avx2 : split_take, &s, 0);
#else
	if (s.mid) sc_parallel(p, nb, split_take, &s, 0);
#endif
	free(counts);
	if (!s.mid) return 0;
	double *mid = s.mid;
	*out_a = sc_select(mid, n_mid, mk);
	if (neighbor < 0) {
		*out_b = mid[0];
		for (size_t i = 1; i < mk; i++) *out_b = sc_max(*out_b, mid[i]);
	} else if (neighbor > 0) {
		*out_b = mid[mk + 1];
		for (size_t i = mk + 2; i < n_mid; i++) *out_b = sc_min(*out_b, mid[i]);
	}
	free(mid);
	return 1;
}
static int sc_select_bracket(const double *x, size_t n, size_t k, int neighbor, double *out_a, double *out_b, sc_pool *p) {
	return sc_select_bracket_ex(x, n, k, neighbor, 0.0, 0, out_a, out_b, p);
}

static double sc_median(double *x, size_t n, sc_pool *p) {
	double hi, lo;
	if (sc_select_bracket(x, n, n / 2, n % 2 ? 0 : -1, &hi, &lo, p))
		return n % 2 ? hi : 0.5 * (lo + hi);
	hi = sc_select(x, n, n / 2);
	if (n % 2) return hi;
	lo = x[0];
	for (size_t i = 1; i < n / 2; i++) if (x[i] > lo) lo = x[i];
	return 0.5 * (lo + hi);
}

typedef struct { double *x, m; size_t n; } deviation;
static void deviation_task(size_t i0, size_t i1, void *arg, void *ws) {
	const deviation *d = (const deviation *)arg;
	(void)ws;
	const size_t end = i1 * SPLIT < d->n ? i1 * SPLIT : d->n;
	for (size_t i = i0 * SPLIT; i < end; i++) d->x[i] = fabs(d->x[i] - d->m);
}

// scipy.stats.median_abs_deviation preserves the dtype of the fluid gradients.
static void deviation_task_f(size_t i0, size_t i1, void *arg, void *ws) {
	const deviation *d = arg;
	const float m = (float)d->m;
	(void)ws;
	const size_t end = i1 * SPLIT < d->n ? i1 * SPLIT : d->n;
	for (size_t i = i0 * SPLIT; i < end; i++) d->x[i] = fabsf((float)d->x[i] - m);
}

double sc_mad_sd_f(double *x, size_t n, sc_pool *p) {
	const double m = sc_median(x, n, p);
	double hi, lo;
	if (sc_select_bracket_ex(x, n, n / 2, n % 2 ? 0 : -1, m, 2, &hi, &lo, p))
		return (float)(n % 2 ? hi : 0.5 * (lo + hi)) / 0.6744897501960817f;
	deviation d = { x, m, n };
	sc_parallel(p, (n + SPLIT - 1) / SPLIT, deviation_task_f, &d, 0);
	return (float)sc_median(x, n, p) / 0.6744897501960817f;
}

double sc_mad_sd(double *x, size_t n, sc_pool *p) {
	const double m = sc_median(x, n, p);
	double hi, lo;
	if (sc_select_bracket_ex(x, n, n / 2, n % 2 ? 0 : -1, m, 1, &hi, &lo, p))
		return (n % 2 ? hi : 0.5 * (lo + hi)) / 0.6744897501960817;
	deviation d = { x, m, n };
	sc_parallel(p, (n + SPLIT - 1) / SPLIT, deviation_task, &d, 0);
	return sc_median(x, n, p) / 0.6744897501960817;
}

// numpy's default, interpolating as numpy does: the result is compared for ties.
double sc_percentile_of(const double *x, size_t n, double q, sc_pool *p) {
	const double h = (double)(n - 1) * (q / 100.0);
	const size_t k = (size_t)h;
	const double t = h - (double)k;
	double a, b;
	if (sc_select_bracket(x, n, k, k + 1 < n ? 1 : 0, &a, &b, p)) {
		if (k + 1 >= n) return a;
		return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
	}
	double *y = SC_NEW(double, n);
	if (!y) return NAN;
	memcpy(y, x, n * sizeof(double));
	const double v = sc_percentile(y, n, q);
	free(y);
	return v;
}

double sc_percentile(double *x, size_t n, double q) {
	const double h = (double)(n - 1) * (q / 100.0);
	const size_t k = (size_t)h;
	const double t = h - (double)k;
	double a, b;
	if (sc_select_bracket(x, n, k, k + 1 < n ? 1 : 0, &a, &b, NULL)) {
		if (k + 1 >= n) return a;
		return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
	}
	a = sc_select(x, n, k);
	if (k + 1 >= n) return a;
	b = x[k + 1];
	for (size_t i = k + 2; i < n; i++) if (x[i] < b) b = x[i];
	return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
}
