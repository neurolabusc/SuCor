// fft.c -- 3-D FFT of real volumes with any dimensions.
//
// Stockham autosort FFT, LANES lines at a time so that the inner loops
// vectorize. The index map comes from niimath's stc.c (BSD-2-Clause, Chris
// Rorden's Lab). Real lines are transformed in pairs, as one complex line.
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#include <arm_neon.h>
#endif

#include "sc_core.h"
#include "sc_simd.h"

#define LANES SC_FFT_LANES
#define MAXRAD 32

typedef struct { int n, nrad, maxrad, rad[MAXRAD]; double *w; } plan; // w: cos, sin of 2 pi j / n
struct sc_fft { int d[3]; plan ax[3]; };

static int plan_init(plan *p, int n) {
	p->n = n;
	p->w = SC_NEW(double, 2 * (size_t)n);
	if (!p->w) return 0;
	for (int j = 0; j < n; j++) {
		p->w[2 * j] = cos(2 * SC_PI * j / n);
		p->w[2 * j + 1] = sin(2 * SC_PI * j / n);
	}
	p->maxrad = 4;
	while (n % 4 == 0) { p->rad[p->nrad++] = 4; n /= 4; }
	// ponytail: any prime is a direct butterfly, O(n r). Bluestein if grids with
	// a large prime factor (say 127) ever matter.
	for (int r = 2; n > 1; r++)
		while (n % r == 0) {
			p->rad[p->nrad++] = r;
			if (r > p->maxrad) p->maxrad = r;
			n /= r;
		}
	return 1;
}

// re, im: n x LANES in, transformed in place. t: work_size doubles.
static size_t work_size(const plan *p) { return (size_t)(2 * p->n + 4 * p->maxrad) * LANES; }

// FW doubles per vector FV; the same operations on every lane, unfused, so the same bits at any width
#define LD(p) ({ FV ld_; memcpy(&ld_, (p), sizeof(ld_)); ld_; })
#define ST(p, x) do { const FV st_ = (x); memcpy((p), &st_, sizeof(st_)); } while (0)
typedef double fft_v2 __attribute__((vector_size(16)));
#define FFT_NAME fft_base
#define FFT_ATTR
#define FV fft_v2
#define FW 2
#include "fft_lanes.inc"
#undef FFT_NAME
#undef FFT_ATTR
#undef FV
#undef FW
#ifdef SC_AVX2
typedef double fft_v4 __attribute__((vector_size(32)));
#define FFT_NAME fft_avx2
#define FFT_ATTR SC_AVX2_FN
#define FV fft_v4
#define FW 4
#include "fft_lanes.inc"
#undef FFT_NAME
#undef FFT_ATTR
#undef FV
#undef FW
#endif
static void fft_lanes(const plan *p, double *re, double *im, double sgn, double *t) {
#ifdef SC_AVX2
	if (sc_avx2()) { fft_avx2(p, re, im, sgn, t); return; }
#endif
	fft_base(p, re, im, sgn, t);
}

sc_fft *sc_fft_create(const int d[3]) {
	sc_fft *f = (sc_fft *)calloc(1, sizeof(*f));
	if (!f) return NULL;
	int ok = 1;
	for (int a = 0; a < 3; a++) { f->d[a] = d[a]; ok = plan_init(&f->ax[a], d[a]) && ok; }
	if (!ok) { sc_fft_free(f); return NULL; }
	return f;
}

void sc_fft_free(sc_fft *f) {
	if (!f) return;
	for (int a = 0; a < 3; a++) free(f->ax[a].w);
	free(f);
}

size_t sc_fft_bins(const sc_fft *f) { return (size_t)f->d[0] * (size_t)f->d[1] * (size_t)(f->d[2] / 2 + 1); }

// fwd, inv: axis 0 transforms forward, then (fn) is applied, then inverse; from sre, sim when they are set.
typedef struct {
	const sc_fft *f; const double *x; double *re, *im, *y; int axis; double sgn;
	int fwd, inv; const double *sre, *sim; sc_spectral fn; void *arg;
	const double *dot_with; double *dot_out;
} fft_ctx;

// Copies between bins (stride step) and lanes. A constant size makes each copy a few moves, not a call.
static inline __attribute__((always_inline)) void to_lanes(double *l, const double *x, size_t step, int n, size_t bytes) {
	for (int j = 0; j < n; j++) memcpy(l + j * LANES, x + (size_t)j * step, bytes);
}
static inline __attribute__((always_inline)) void from_lanes(double *x, const double *l, size_t step, int n, size_t bytes) {
	for (int j = 0; j < n; j++) memcpy(x + (size_t)j * step, l + j * LANES, bytes);
}

// Axes 0 and 1. Unit: one (plane, lane-block) pair, so 16 threads stay balanced even for small d[1].
static void cross_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fft_ctx *c = (const fft_ctx *)arg;
	const plan *p = &c->f->ax[c->axis];
	const int n = p->n, nb = c->f->d[2] / 2 + 1, nblk = (nb + LANES - 1) / LANES;
	const size_t row = (size_t)nb, plane = row * (size_t)c->f->d[1];
	const size_t step = c->axis ? row : plane, unit = c->axis ? plane : row;
	double *lr = (double *)ws, *li = lr + (size_t)n * LANES, *t = li + (size_t)n * LANES;
	for (size_t idx = i0; idx < i1; idx++) {
		const size_t u = idx / (size_t)nblk;
		const int b = (int)(idx % (size_t)nblk) * LANES;
		const int m = nb - b < LANES ? nb - b : LANES;
		double *re = c->re + u * unit + b, *im = c->im + u * unit + b;
		const double *sr = c->sre ? c->sre + u * unit + b : re, *si = c->sim ? c->sim + u * unit + b : im;
		const size_t full = LANES * sizeof(double), part = (size_t)m * sizeof(double);
		if (m == LANES) { to_lanes(lr, sr, step, n, full); to_lanes(li, si, step, n, full); }
		else {
			memset(lr, 0, 2 * (size_t)n * full);
			to_lanes(lr, sr, step, n, part); to_lanes(li, si, step, n, part);
		}
		if (!c->fn) fft_lanes(p, lr, li, c->sgn, t);
		else { // axis 0: the spectrum is complete here
			if (c->fwd) fft_lanes(p, lr, li, -1.0, t);
			c->fn(c->arg, (int)u, b, m, lr, li);
			if (c->inv) fft_lanes(p, lr, li, 1.0, t);
		}
		if (m == LANES) { from_lanes(re, lr, step, n, full); from_lanes(im, li, step, n, full); }
		else { from_lanes(re, lr, step, n, part); from_lanes(im, li, step, n, part); }
	}
}

#ifdef SC_AVX2
SC_AVX2_FN static inline void to_lanes_avx2(double *restrict l, const double *x, size_t step, int n) {
	for (int j = 0; j < n; j++) {
		const double *s = x + (size_t)j * step;
		_mm256_storeu_pd(l + j * LANES,     _mm256_loadu_pd(s));
		_mm256_storeu_pd(l + j * LANES + 4, _mm256_loadu_pd(s + 4));
	}
}
SC_AVX2_FN static inline void from_lanes_avx2(double *restrict x, const double *l, size_t step, int n) {
	for (int j = 0; j < n; j++) {
		double *d = x + (size_t)j * step;
		_mm256_storeu_pd(d,     _mm256_loadu_pd(l + j * LANES));
		_mm256_storeu_pd(d + 4, _mm256_loadu_pd(l + j * LANES + 4));
	}
}
SC_AVX2_FN static void cross_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const fft_ctx *c = (const fft_ctx *)arg;
	const plan *p = &c->f->ax[c->axis];
	const int n = p->n, nb = c->f->d[2] / 2 + 1, nblk = (nb + LANES - 1) / LANES;
	const size_t row = (size_t)nb, plane = row * (size_t)c->f->d[1];
	const size_t step = c->axis ? row : plane, unit = c->axis ? plane : row;
	double *lr = (double *)ws, *li = lr + (size_t)n * LANES, *t = li + (size_t)n * LANES;
	for (size_t idx = i0; idx < i1; idx++) {
		const size_t u = idx / (size_t)nblk;
		const int b = (int)(idx % (size_t)nblk) * LANES;
		const int m = nb - b < LANES ? nb - b : LANES;
		double *re = c->re + u * unit + b, *im = c->im + u * unit + b;
		const double *sr = c->sre ? c->sre + u * unit + b : re, *si = c->sim ? c->sim + u * unit + b : im;
		const size_t part = (size_t)m * sizeof(double);
		if (m == LANES) { to_lanes_avx2(lr, sr, step, n); to_lanes_avx2(li, si, step, n); }
		else {
			memset(lr, 0, 2 * (size_t)n * LANES * sizeof(double));
			to_lanes(lr, sr, step, n, part); to_lanes(li, si, step, n, part);
		}
		if (!c->fn) fft_avx2(p, lr, li, c->sgn, t);
		else {
			if (c->fwd) fft_avx2(p, lr, li, -1.0, t);
			c->fn(c->arg, (int)u, b, m, lr, li);
			if (c->inv) fft_avx2(p, lr, li, 1.0, t);
		}
		if (m == LANES) { from_lanes_avx2(re, lr, step, n); from_lanes_avx2(im, li, step, n); }
		else { from_lanes(re, lr, step, n, part); from_lanes(im, li, step, n, part); }
	}
}

SC_AVX2_FN static inline void transpose4x4_pd(__m256d *r0, __m256d *r1, __m256d *r2, __m256d *r3) {
	const __m256d t0 = _mm256_unpacklo_pd(*r0, *r1), t1 = _mm256_unpackhi_pd(*r0, *r1);
	const __m256d t2 = _mm256_unpacklo_pd(*r2, *r3), t3 = _mm256_unpackhi_pd(*r2, *r3);
	*r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
	*r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
	*r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
	*r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

// Fast 4x4 AVX2 pack/unpack for full blocks of 2 * LANES = 16 real rows.
SC_AVX2_FN static void real_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const fft_ctx *c = (const fft_ctx *)arg;
	const plan *p = &c->f->ax[2];
	const int n = p->n, nb = n / 2 + 1;
	const size_t rows = (size_t)c->f->d[0] * (size_t)c->f->d[1];
	const double norm = 1.0 / ((double)rows * n);
	const __m256d vnorm = _mm256_set1_pd(norm);
	double *lr = (double *)ws, *li = lr + (size_t)n * LANES, *t = li + (size_t)n * LANES;
	for (size_t u = i0; u < i1; u++) {
		const size_t base_r = u * 2 * LANES;
		const int full = base_r + 2 * LANES <= rows;
		if (!full) memset(lr, 0, 2 * (size_t)n * LANES * sizeof(double));
		if (c->x && full) {
			const double *a0 = c->x + base_r * (size_t)n;
			for (int blk = 0; blk < 2; blk++) {
				const int loff = blk * 4;
				const double *r0 = a0 + (size_t)(2 * loff + 0) * (size_t)n, *i0p = r0 + n;
				const double *r1 = a0 + (size_t)(2 * loff + 2) * (size_t)n, *i1p = r1 + n;
				const double *r2 = a0 + (size_t)(2 * loff + 4) * (size_t)n, *i2p = r2 + n;
				const double *r3 = a0 + (size_t)(2 * loff + 6) * (size_t)n, *i3p = r3 + n;
				int j = 0;
				for (; j + 4 <= n; j += 4) {
					__m256d a = _mm256_loadu_pd(r0 + j), b = _mm256_loadu_pd(r1 + j), g = _mm256_loadu_pd(r2 + j), d = _mm256_loadu_pd(r3 + j);
					transpose4x4_pd(&a, &b, &g, &d);
					_mm256_storeu_pd(lr + (j + 0) * LANES + loff, a); _mm256_storeu_pd(lr + (j + 1) * LANES + loff, b);
					_mm256_storeu_pd(lr + (j + 2) * LANES + loff, g); _mm256_storeu_pd(lr + (j + 3) * LANES + loff, d);
					a = _mm256_loadu_pd(i0p + j); b = _mm256_loadu_pd(i1p + j); g = _mm256_loadu_pd(i2p + j); d = _mm256_loadu_pd(i3p + j);
					transpose4x4_pd(&a, &b, &g, &d);
					_mm256_storeu_pd(li + (j + 0) * LANES + loff, a); _mm256_storeu_pd(li + (j + 1) * LANES + loff, b);
					_mm256_storeu_pd(li + (j + 2) * LANES + loff, g); _mm256_storeu_pd(li + (j + 3) * LANES + loff, d);
				}
				for (; j < n; j++) {
					lr[j * LANES + loff + 0] = r0[j]; lr[j * LANES + loff + 1] = r1[j]; lr[j * LANES + loff + 2] = r2[j]; lr[j * LANES + loff + 3] = r3[j];
					li[j * LANES + loff + 0] = i0p[j]; li[j * LANES + loff + 1] = i1p[j]; li[j * LANES + loff + 2] = i2p[j]; li[j * LANES + loff + 3] = i3p[j];
				}
			}
		} else if (!c->x && full) {
			for (int l = 0; l < LANES; l++) {
				const size_t r0 = base_r + 2 * (size_t)l;
				const double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
				lr[l] = ar[0] - ai[nb];
				li[l] = ai[0] + ar[nb];
			}
			for (int blk = 0; blk < 2; blk++) {
				const int loff = blk * 4;
				const size_t r0 = base_r + 2 * (size_t)loff;
				const double *er0 = c->re + (r0 + 0) * (size_t)nb, *ei0 = c->im + (r0 + 0) * (size_t)nb;
				const double *er1 = c->re + (r0 + 2) * (size_t)nb, *ei1 = c->im + (r0 + 2) * (size_t)nb;
				const double *er2 = c->re + (r0 + 4) * (size_t)nb, *ei2 = c->im + (r0 + 4) * (size_t)nb;
				const double *er3 = c->re + (r0 + 6) * (size_t)nb, *ei3 = c->im + (r0 + 6) * (size_t)nb;
				int k = 1;
				for (; k + 4 <= nb - 1; k += 4) {
					__m256d xr0 = _mm256_loadu_pd(er0 + k), xr1 = _mm256_loadu_pd(er1 + k), xr2 = _mm256_loadu_pd(er2 + k), xr3 = _mm256_loadu_pd(er3 + k);
					__m256d xi0 = _mm256_loadu_pd(ei0 + k), xi1 = _mm256_loadu_pd(ei1 + k), xi2 = _mm256_loadu_pd(ei2 + k), xi3 = _mm256_loadu_pd(ei3 + k);
					__m256d zr0 = _mm256_loadu_pd(er0 + nb + k), zr1 = _mm256_loadu_pd(er1 + nb + k), zr2 = _mm256_loadu_pd(er2 + nb + k), zr3 = _mm256_loadu_pd(er3 + nb + k);
					__m256d zi0 = _mm256_loadu_pd(ei0 + nb + k), zi1 = _mm256_loadu_pd(ei1 + nb + k), zi2 = _mm256_loadu_pd(ei2 + nb + k), zi3 = _mm256_loadu_pd(ei3 + nb + k);
					transpose4x4_pd(&xr0, &xr1, &xr2, &xr3); transpose4x4_pd(&xi0, &xi1, &xi2, &xi3);
					transpose4x4_pd(&zr0, &zr1, &zr2, &zr3); transpose4x4_pd(&zi0, &zi1, &zi2, &zi3);
					_mm256_storeu_pd(lr + (k + 0) * LANES + loff, _mm256_sub_pd(xr0, zi0));
					_mm256_storeu_pd(li + (k + 0) * LANES + loff, _mm256_add_pd(xi0, zr0));
					_mm256_storeu_pd(lr + (n - k - 0) * LANES + loff, _mm256_add_pd(xr0, zi0));
					_mm256_storeu_pd(li + (n - k - 0) * LANES + loff, _mm256_sub_pd(zr0, xi0));
					_mm256_storeu_pd(lr + (k + 1) * LANES + loff, _mm256_sub_pd(xr1, zi1));
					_mm256_storeu_pd(li + (k + 1) * LANES + loff, _mm256_add_pd(xi1, zr1));
					_mm256_storeu_pd(lr + (n - k - 1) * LANES + loff, _mm256_add_pd(xr1, zi1));
					_mm256_storeu_pd(li + (n - k - 1) * LANES + loff, _mm256_sub_pd(zr1, xi1));
					_mm256_storeu_pd(lr + (k + 2) * LANES + loff, _mm256_sub_pd(xr2, zi2));
					_mm256_storeu_pd(li + (k + 2) * LANES + loff, _mm256_add_pd(xi2, zr2));
					_mm256_storeu_pd(lr + (n - k - 2) * LANES + loff, _mm256_add_pd(xr2, zi2));
					_mm256_storeu_pd(li + (n - k - 2) * LANES + loff, _mm256_sub_pd(zr2, xi2));
					_mm256_storeu_pd(lr + (k + 3) * LANES + loff, _mm256_sub_pd(xr3, zi3));
					_mm256_storeu_pd(li + (k + 3) * LANES + loff, _mm256_add_pd(xi3, zr3));
					_mm256_storeu_pd(lr + (n - k - 3) * LANES + loff, _mm256_add_pd(xr3, zi3));
					_mm256_storeu_pd(li + (n - k - 3) * LANES + loff, _mm256_sub_pd(zr3, xi3));
				}
				for (; k < nb; k++) {
					for (int h = 0; h < 4; h++) {
						const double *ar = c->re + (r0 + 2 * (size_t)h) * (size_t)nb, *ai = c->im + (r0 + 2 * (size_t)h) * (size_t)nb;
						const double xr = ar[k], xi = ai[k], zr = ar[nb + k], zi = ai[nb + k];
						lr[(n - k) * LANES + loff + h] = xr + zi;
						li[(n - k) * LANES + loff + h] = zr - xi;
						lr[k * LANES + loff + h] = xr - zi;
						li[k * LANES + loff + h] = xi + zr;
					}
				}
			}
		} else {
			for (int l = 0; l < LANES; l++) {
				const size_t r0 = base_r + 2 * (size_t)l;
				if (r0 >= rows) break;
				const int two = r0 + 1 < rows;
				if (c->x) {
					const double *a = c->x + r0 * (size_t)n;
					for (int j = 0; j < n; j++) lr[j * LANES + l] = a[j];
					if (two) for (int j = 0; j < n; j++) li[j * LANES + l] = a[n + j];
				} else {
					const double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
					for (int k = 0; k < nb; k++) {
						const double xr = ar[k], xi = ai[k], zr = two ? ar[nb + k] : 0, zi = two ? ai[nb + k] : 0;
						if (k) { lr[(n - k) * LANES + l] = xr + zi; li[(n - k) * LANES + l] = zr - xi; }
						lr[k * LANES + l] = xr - zi;
						li[k * LANES + l] = xi + zr;
					}
				}
			}
		}
		fft_avx2(p, lr, li, c->sgn, t);
		double udot = 0;
		if (!c->x && full) {
			double *y0 = c->y + base_r * (size_t)n;
			const double *w0 = c->dot_with ? c->dot_with + base_r * (size_t)n : NULL;
			__m256d dacc0 = _mm256_setzero_pd(), dacc1 = _mm256_setzero_pd();
			for (int blk = 0; blk < 2; blk++) {
				const int loff = blk * 4;
				double *r0 = y0 + (size_t)(2 * loff + 0) * (size_t)n, *i0p = r0 + n;
				double *r1 = y0 + (size_t)(2 * loff + 2) * (size_t)n, *i1p = r1 + n;
				double *r2 = y0 + (size_t)(2 * loff + 4) * (size_t)n, *i2p = r2 + n;
				double *r3 = y0 + (size_t)(2 * loff + 6) * (size_t)n, *i3p = r3 + n;
				int j = 0;
				for (; j + 4 <= n; j += 4) {
					__m256d a = _mm256_mul_pd(_mm256_loadu_pd(lr + (j + 0) * LANES + loff), vnorm);
					__m256d b = _mm256_mul_pd(_mm256_loadu_pd(lr + (j + 1) * LANES + loff), vnorm);
					__m256d g = _mm256_mul_pd(_mm256_loadu_pd(lr + (j + 2) * LANES + loff), vnorm);
					__m256d d = _mm256_mul_pd(_mm256_loadu_pd(lr + (j + 3) * LANES + loff), vnorm);
					transpose4x4_pd(&a, &b, &g, &d);
					_mm256_storeu_pd(r0 + j, a); _mm256_storeu_pd(r1 + j, b); _mm256_storeu_pd(r2 + j, g); _mm256_storeu_pd(r3 + j, d);
					if (w0) {
						const double *wr = w0 + (size_t)(2 * loff) * (size_t)n;
						dacc0 = _mm256_fmadd_pd(_mm256_loadu_pd(wr + j), a, dacc0);
						dacc1 = _mm256_fmadd_pd(_mm256_loadu_pd(wr + 2 * (size_t)n + j), b, dacc1);
						dacc0 = _mm256_fmadd_pd(_mm256_loadu_pd(wr + 4 * (size_t)n + j), g, dacc0);
						dacc1 = _mm256_fmadd_pd(_mm256_loadu_pd(wr + 6 * (size_t)n + j), d, dacc1);
					}
					a = _mm256_mul_pd(_mm256_loadu_pd(li + (j + 0) * LANES + loff), vnorm);
					b = _mm256_mul_pd(_mm256_loadu_pd(li + (j + 1) * LANES + loff), vnorm);
					g = _mm256_mul_pd(_mm256_loadu_pd(li + (j + 2) * LANES + loff), vnorm);
					d = _mm256_mul_pd(_mm256_loadu_pd(li + (j + 3) * LANES + loff), vnorm);
					transpose4x4_pd(&a, &b, &g, &d);
					_mm256_storeu_pd(i0p + j, a); _mm256_storeu_pd(i1p + j, b); _mm256_storeu_pd(i2p + j, g); _mm256_storeu_pd(i3p + j, d);
					if (w0) {
						const double *wi = w0 + (size_t)(2 * loff + 1) * (size_t)n;
						dacc0 = _mm256_fmadd_pd(_mm256_loadu_pd(wi + j), a, dacc0);
						dacc1 = _mm256_fmadd_pd(_mm256_loadu_pd(wi + 2 * (size_t)n + j), b, dacc1);
						dacc0 = _mm256_fmadd_pd(_mm256_loadu_pd(wi + 4 * (size_t)n + j), g, dacc0);
						dacc1 = _mm256_fmadd_pd(_mm256_loadu_pd(wi + 6 * (size_t)n + j), d, dacc1);
					}
				}
				for (; j < n; j++) {
					const double vr0 = lr[j * LANES + loff + 0] * norm, vr1 = lr[j * LANES + loff + 1] * norm, vr2 = lr[j * LANES + loff + 2] * norm, vr3 = lr[j * LANES + loff + 3] * norm;
					const double vi0 = li[j * LANES + loff + 0] * norm, vi1 = li[j * LANES + loff + 1] * norm, vi2 = li[j * LANES + loff + 2] * norm, vi3 = li[j * LANES + loff + 3] * norm;
					r0[j] = vr0; r1[j] = vr1; r2[j] = vr2; r3[j] = vr3;
					i0p[j] = vi0; i1p[j] = vi1; i2p[j] = vi2; i3p[j] = vi3;
					if (w0) {
						const double *wb = w0 + (size_t)(2 * loff) * (size_t)n;
						udot += wb[j] * vr0 + wb[n + j] * vi0 + wb[2 * n + j] * vr1 + wb[3 * n + j] * vi1
						      + wb[4 * n + j] * vr2 + wb[5 * n + j] * vi2 + wb[6 * n + j] * vr3 + wb[7 * n + j] * vi3;
					}
				}
			}
			if (w0) {
				const __m256d s4 = _mm256_add_pd(dacc0, dacc1);
				double tmp[2]; _mm_storeu_pd(tmp, _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1)));
				udot += tmp[0] + tmp[1];
			}
		} else if (c->x && full) {
			const __m256d vhalf = _mm256_set1_pd(0.5);
			for (int l = 0; l < LANES; l++) {
				const size_t r0 = base_r + 2 * (size_t)l;
				double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
				ar[0] = 0.5 * (lr[l] + lr[l]);
				ai[0] = 0.5 * (li[l] - li[l]);
				ar[nb] = 0.5 * (li[l] + li[l]);
				ai[nb] = 0.5 * (lr[l] - lr[l]);
			}
			for (int blk = 0; blk < 2; blk++) {
				const int loff = blk * 4;
				const size_t r0 = base_r + 2 * (size_t)loff;
				double *er0 = c->re + (r0 + 0) * (size_t)nb, *ei0 = c->im + (r0 + 0) * (size_t)nb;
				double *er1 = c->re + (r0 + 2) * (size_t)nb, *ei1 = c->im + (r0 + 2) * (size_t)nb;
				double *er2 = c->re + (r0 + 4) * (size_t)nb, *ei2 = c->im + (r0 + 4) * (size_t)nb;
				double *er3 = c->re + (r0 + 6) * (size_t)nb, *ei3 = c->im + (r0 + 6) * (size_t)nb;
				int k = 1;
				for (; k + 4 <= nb; k += 4) {
					__m256d a0, a1, a2, a3, b0, b1, b2, b3, g0, g1, g2, g3, d0, d1, d2, d3;
					{
						const __m256d xr = _mm256_loadu_pd(lr + (k + 0) * LANES + loff), xi = _mm256_loadu_pd(li + (k + 0) * LANES + loff);
						const __m256d zr = _mm256_loadu_pd(lr + (n - k - 0) * LANES + loff), zi = _mm256_loadu_pd(li + (n - k - 0) * LANES + loff);
						a0 = _mm256_mul_pd(vhalf, _mm256_add_pd(xr, zr)); b0 = _mm256_mul_pd(vhalf, _mm256_sub_pd(xi, zi));
						g0 = _mm256_mul_pd(vhalf, _mm256_add_pd(xi, zi)); d0 = _mm256_mul_pd(vhalf, _mm256_sub_pd(zr, xr));
					}
					{
						const __m256d xr = _mm256_loadu_pd(lr + (k + 1) * LANES + loff), xi = _mm256_loadu_pd(li + (k + 1) * LANES + loff);
						const __m256d zr = _mm256_loadu_pd(lr + (n - k - 1) * LANES + loff), zi = _mm256_loadu_pd(li + (n - k - 1) * LANES + loff);
						a1 = _mm256_mul_pd(vhalf, _mm256_add_pd(xr, zr)); b1 = _mm256_mul_pd(vhalf, _mm256_sub_pd(xi, zi));
						g1 = _mm256_mul_pd(vhalf, _mm256_add_pd(xi, zi)); d1 = _mm256_mul_pd(vhalf, _mm256_sub_pd(zr, xr));
					}
					{
						const __m256d xr = _mm256_loadu_pd(lr + (k + 2) * LANES + loff), xi = _mm256_loadu_pd(li + (k + 2) * LANES + loff);
						const __m256d zr = _mm256_loadu_pd(lr + (n - k - 2) * LANES + loff), zi = _mm256_loadu_pd(li + (n - k - 2) * LANES + loff);
						a2 = _mm256_mul_pd(vhalf, _mm256_add_pd(xr, zr)); b2 = _mm256_mul_pd(vhalf, _mm256_sub_pd(xi, zi));
						g2 = _mm256_mul_pd(vhalf, _mm256_add_pd(xi, zi)); d2 = _mm256_mul_pd(vhalf, _mm256_sub_pd(zr, xr));
					}
					{
						const __m256d xr = _mm256_loadu_pd(lr + (k + 3) * LANES + loff), xi = _mm256_loadu_pd(li + (k + 3) * LANES + loff);
						const __m256d zr = _mm256_loadu_pd(lr + (n - k - 3) * LANES + loff), zi = _mm256_loadu_pd(li + (n - k - 3) * LANES + loff);
						a3 = _mm256_mul_pd(vhalf, _mm256_add_pd(xr, zr)); b3 = _mm256_mul_pd(vhalf, _mm256_sub_pd(xi, zi));
						g3 = _mm256_mul_pd(vhalf, _mm256_add_pd(xi, zi)); d3 = _mm256_mul_pd(vhalf, _mm256_sub_pd(zr, xr));
					}
					transpose4x4_pd(&a0, &a1, &a2, &a3); transpose4x4_pd(&b0, &b1, &b2, &b3);
					transpose4x4_pd(&g0, &g1, &g2, &g3); transpose4x4_pd(&d0, &d1, &d2, &d3);
					_mm256_storeu_pd(er0 + k, a0); _mm256_storeu_pd(er1 + k, a1); _mm256_storeu_pd(er2 + k, a2); _mm256_storeu_pd(er3 + k, a3);
					_mm256_storeu_pd(ei0 + k, b0); _mm256_storeu_pd(ei1 + k, b1); _mm256_storeu_pd(ei2 + k, b2); _mm256_storeu_pd(ei3 + k, b3);
					_mm256_storeu_pd(er0 + nb + k, g0); _mm256_storeu_pd(er1 + nb + k, g1); _mm256_storeu_pd(er2 + nb + k, g2); _mm256_storeu_pd(er3 + nb + k, g3);
					_mm256_storeu_pd(ei0 + nb + k, d0); _mm256_storeu_pd(ei1 + nb + k, d1); _mm256_storeu_pd(ei2 + nb + k, d2); _mm256_storeu_pd(ei3 + nb + k, d3);
				}
				for (; k < nb; k++) {
					const int q = n - k;
					for (int h = 0; h < 4; h++) {
						double *ar = c->re + (r0 + 2 * (size_t)h) * (size_t)nb, *ai = c->im + (r0 + 2 * (size_t)h) * (size_t)nb;
						const double xr = lr[k * LANES + loff + h], xi = li[k * LANES + loff + h], zr = lr[q * LANES + loff + h], zi = li[q * LANES + loff + h];
						ar[k] = 0.5 * (xr + zr); ai[k] = 0.5 * (xi - zi);
						ar[nb + k] = 0.5 * (xi + zi); ai[nb + k] = 0.5 * (zr - xr);
					}
				}
			}
		} else {
			for (int l = 0; l < LANES; l++) {
				const size_t r0 = base_r + 2 * (size_t)l;
				if (r0 >= rows) break;
				const int two = r0 + 1 < rows;
				if (c->x) {
					double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
					for (int k = 0; k < nb; k++) {
						const int q = k ? n - k : 0;
						const double xr = lr[k * LANES + l], xi = li[k * LANES + l], zr = lr[q * LANES + l], zi = li[q * LANES + l];
						ar[k] = 0.5 * (xr + zr);
						ai[k] = 0.5 * (xi - zi);
						if (two) { ar[nb + k] = 0.5 * (xi + zi); ai[nb + k] = 0.5 * (zr - xr); }
					}
				} else {
					double *restrict a = c->y + r0 * (size_t)n;
					if (c->dot_with) {
						const double *restrict w = c->dot_with + r0 * (size_t)n;
						double s0 = 0, s1 = 0;
						for (int j = 0; j < n; j++) { const double v = lr[j * LANES + l] * norm; a[j] = v; s0 += w[j] * v; }
						if (two) for (int j = 0; j < n; j++) { const double v = li[j * LANES + l] * norm; a[n + j] = v; s1 += w[n + j] * v; }
						udot += s0 + s1;
					} else {
						for (int j = 0; j < n; j++) a[j] = lr[j * LANES + l] * norm;
						if (two) for (int j = 0; j < n; j++) a[n + j] = li[j * LANES + l] * norm;
					}
				}
			}
		}
		if (c->dot_out) c->dot_out[u] = udot;
	}
}
#endif

#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
// Fast 2x2 NEON pack/unpack for full blocks of 2 * LANES = 16 real rows.
static void real_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fft_ctx *c = (const fft_ctx *)arg;
	const plan *p = &c->f->ax[2];
	const int n = p->n, nb = n / 2 + 1;
	const size_t rows = (size_t)c->f->d[0] * (size_t)c->f->d[1];
	const double norm = 1.0 / ((double)rows * n);
	const float64x2_t vnorm = vdupq_n_f64(norm);
	double *lr = (double *)ws, *li = lr + (size_t)n * LANES, *t = li + (size_t)n * LANES;
	for (size_t u = i0; u < i1; u++) {
		const size_t base_r = u * 2 * LANES;
		const int full = base_r + 2 * LANES <= rows;
		if (!full) memset(lr, 0, 2 * (size_t)n * LANES * sizeof(double));
		if (c->x && full) {
			const double *a0 = c->x + base_r * (size_t)n;
			for (int l = 0; l < LANES; l += 2) {
				const double *r0 = a0 + (size_t)(2 * l) * (size_t)n, *i0p = r0 + n;
				const double *r1 = r0 + 2 * (size_t)n, *i1p = r1 + n;
				int j = 0;
				for (; j + 2 <= n; j += 2) {
					const float64x2_t a = vld1q_f64(r0 + j), b = vld1q_f64(r1 + j);
					vst1q_f64(lr + j * LANES + l, vtrn1q_f64(a, b));
					vst1q_f64(lr + (j + 1) * LANES + l, vtrn2q_f64(a, b));
					const float64x2_t g = vld1q_f64(i0p + j), d = vld1q_f64(i1p + j);
					vst1q_f64(li + j * LANES + l, vtrn1q_f64(g, d));
					vst1q_f64(li + (j + 1) * LANES + l, vtrn2q_f64(g, d));
				}
				for (; j < n; j++) {
					lr[j * LANES + l] = r0[j]; lr[j * LANES + l + 1] = r1[j];
					li[j * LANES + l] = i0p[j]; li[j * LANES + l + 1] = i1p[j];
				}
			}
		} else {
			for (int l = 0; l < LANES; l++) {
				const size_t r0 = base_r + 2 * (size_t)l;
				if (r0 >= rows) break;
				const int two = r0 + 1 < rows;
				if (c->x) {
					const double *a = c->x + r0 * (size_t)n;
					for (int j = 0; j < n; j++) lr[j * LANES + l] = a[j];
					if (two) for (int j = 0; j < n; j++) li[j * LANES + l] = a[n + j];
				} else {
					const double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
					for (int k = 0; k < nb; k++) {
						const double xr = ar[k], xi = ai[k], zr = two ? ar[nb + k] : 0, zi = two ? ai[nb + k] : 0;
						if (k) { lr[(n - k) * LANES + l] = xr + zi; li[(n - k) * LANES + l] = zr - xi; }
						lr[k * LANES + l] = xr - zi;
						li[k * LANES + l] = xi + zr;
					}
				}
			}
		}
		fft_lanes(p, lr, li, c->sgn, t);
		double udot = 0;
		if (!c->x && full) {
			double *y0 = c->y + base_r * (size_t)n;
			const double *w0 = c->dot_with ? c->dot_with + base_r * (size_t)n : NULL;
			float64x2_t dacc0 = vdupq_n_f64(0), dacc1 = vdupq_n_f64(0);
			for (int l = 0; l < LANES; l += 2) {
				double *r0 = y0 + (size_t)(2 * l) * (size_t)n, *i0p = r0 + n;
				double *r1 = r0 + 2 * (size_t)n, *i1p = r1 + n;
				const double *wr = w0 ? w0 + (size_t)(2 * l) * (size_t)n : NULL;
				int j = 0;
				for (; j + 2 <= n; j += 2) {
					const float64x2_t a = vmulq_f64(vld1q_f64(lr + j * LANES + l), vnorm);
					const float64x2_t b = vmulq_f64(vld1q_f64(lr + (j + 1) * LANES + l), vnorm);
					const float64x2_t o0 = vtrn1q_f64(a, b), o1 = vtrn2q_f64(a, b);
					vst1q_f64(r0 + j, o0); vst1q_f64(r1 + j, o1);
					const float64x2_t g = vmulq_f64(vld1q_f64(li + j * LANES + l), vnorm);
					const float64x2_t d = vmulq_f64(vld1q_f64(li + (j + 1) * LANES + l), vnorm);
					const float64x2_t p0 = vtrn1q_f64(g, d), p1 = vtrn2q_f64(g, d);
					vst1q_f64(i0p + j, p0); vst1q_f64(i1p + j, p1);
					if (wr) {
						dacc0 = vfmaq_f64(dacc0, vld1q_f64(wr + j), o0);
						dacc1 = vfmaq_f64(dacc1, vld1q_f64(wr + 2 * (size_t)n + j), o1);
						dacc0 = vfmaq_f64(dacc0, vld1q_f64(wr + (size_t)n + j), p0);
						dacc1 = vfmaq_f64(dacc1, vld1q_f64(wr + 3 * (size_t)n + j), p1);
					}
				}
				for (; j < n; j++) {
					const double vr0 = lr[j * LANES + l] * norm, vr1 = lr[j * LANES + l + 1] * norm;
					const double vi0 = li[j * LANES + l] * norm, vi1 = li[j * LANES + l + 1] * norm;
					r0[j] = vr0; r1[j] = vr1; i0p[j] = vi0; i1p[j] = vi1;
					if (wr) udot += wr[j] * vr0 + wr[n + j] * vi0 + wr[2 * n + j] * vr1 + wr[3 * n + j] * vi1;
				}
			}
			if (w0) udot += vaddvq_f64(vaddq_f64(dacc0, dacc1));
		} else {
			for (int l = 0; l < LANES; l++) {
				const size_t r0 = base_r + 2 * (size_t)l;
				if (r0 >= rows) break;
				const int two = r0 + 1 < rows;
				if (c->x) {
					double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
					for (int k = 0; k < nb; k++) {
						const int q = k ? n - k : 0;
						const double xr = lr[k * LANES + l], xi = li[k * LANES + l], zr = lr[q * LANES + l], zi = li[q * LANES + l];
						ar[k] = 0.5 * (xr + zr);
						ai[k] = 0.5 * (xi - zi);
						if (two) { ar[nb + k] = 0.5 * (xi + zi); ai[nb + k] = 0.5 * (zr - xr); }
					}
				} else {
					double *restrict a = c->y + r0 * (size_t)n;
					if (c->dot_with) {
						const double *restrict w = c->dot_with + r0 * (size_t)n;
						double s0 = 0, s1 = 0;
						for (int j = 0; j < n; j++) { const double v = lr[j * LANES + l] * norm; a[j] = v; s0 += w[j] * v; }
						if (two) for (int j = 0; j < n; j++) { const double v = li[j * LANES + l] * norm; a[n + j] = v; s1 += w[n + j] * v; }
						udot += s0 + s1;
					} else {
						for (int j = 0; j < n; j++) a[j] = lr[j * LANES + l] * norm;
						if (two) for (int j = 0; j < n; j++) a[n + j] = li[j * LANES + l] * norm;
					}
				}
			}
		}
		if (c->dot_out) c->dot_out[u] = udot;
	}
}
#else
// Axis 2. Unit: 2 * LANES real rows, transformed as LANES complex ones.
static void real_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fft_ctx *c = (const fft_ctx *)arg;
	const plan *p = &c->f->ax[2];
	const int n = p->n, nb = n / 2 + 1;
	const size_t rows = (size_t)c->f->d[0] * (size_t)c->f->d[1];
	const double norm = 1.0 / ((double)rows * n);
	double *lr = (double *)ws, *li = lr + (size_t)n * LANES, *t = li + (size_t)n * LANES;
	for (size_t u = i0; u < i1; u++) {
		if (u * 2 * LANES + 2 * LANES > rows) memset(lr, 0, 2 * (size_t)n * LANES * sizeof(double));
		for (int l = 0; l < LANES; l++) {
			const size_t r0 = u * 2 * LANES + 2 * (size_t)l;
			if (r0 >= rows) break;
			const int two = r0 + 1 < rows;
			if (c->x) {
				const double *a = c->x + r0 * (size_t)n;
				for (int j = 0; j < n; j++) lr[j * LANES + l] = a[j];
				if (two) for (int j = 0; j < n; j++) li[j * LANES + l] = a[n + j];
			} else {
				const double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
				for (int k = 0; k < nb; k++) {
					const double xr = ar[k], xi = ai[k], zr = two ? ar[nb + k] : 0, zi = two ? ai[nb + k] : 0;
					if (k) { lr[(n - k) * LANES + l] = xr + zi; li[(n - k) * LANES + l] = zr - xi; }
					lr[k * LANES + l] = xr - zi;
					li[k * LANES + l] = xi + zr;
				}
			}
		}
		fft_lanes(p, lr, li, c->sgn, t);
		double udot = 0;
		for (int l = 0; l < LANES; l++) {
			const size_t r0 = u * 2 * LANES + 2 * (size_t)l;
			if (r0 >= rows) break;
			const int two = r0 + 1 < rows;
			if (c->x) {
				double *ar = c->re + r0 * (size_t)nb, *ai = c->im + r0 * (size_t)nb;
				for (int k = 0; k < nb; k++) {
					const int q = k ? n - k : 0;
					const double xr = lr[k * LANES + l], xi = li[k * LANES + l], zr = lr[q * LANES + l], zi = li[q * LANES + l];
					ar[k] = 0.5 * (xr + zr);
					ai[k] = 0.5 * (xi - zi);
					if (two) { ar[nb + k] = 0.5 * (xi + zi); ai[nb + k] = 0.5 * (zr - xr); }
				}
			} else {
				double *restrict a = c->y + r0 * (size_t)n;
				if (c->dot_with) {
					const double *restrict w = c->dot_with + r0 * (size_t)n;
					double s0 = 0, s1 = 0;
					for (int j = 0; j < n; j++) { const double v = lr[j * LANES + l] * norm; a[j] = v; s0 += w[j] * v; }
					if (two) for (int j = 0; j < n; j++) { const double v = li[j * LANES + l] * norm; a[n + j] = v; s1 += w[n + j] * v; }
					udot += s0 + s1;
				} else {
					for (int j = 0; j < n; j++) a[j] = lr[j * LANES + l] * norm;
					if (two) for (int j = 0; j < n; j++) a[n + j] = li[j * LANES + l] * norm;
				}
			}
		}
		if (c->dot_out) c->dot_out[u] = udot;
	}
}
#endif

static int run(fft_ctx *c, int axis, sc_pool *p) {
	const int *d = c->f->d;
	const size_t ws = (2 * (size_t)d[axis] * LANES + work_size(&c->f->ax[axis])) * sizeof(double);
	c->axis = axis;
	if (axis == 2) {
		const size_t nu = ((size_t)d[0] * (size_t)d[1] + 2 * LANES - 1) / (2 * LANES);
#ifdef SC_AVX2
		if (sc_avx2()) return sc_parallel(p, nu, real_task_avx2, c, ws);
#endif
		return sc_parallel(p, nu, real_task, c, ws);
	}
	const size_t nblk = (size_t)((d[2] / 2 + 1 + LANES - 1) / LANES);
#ifdef SC_AVX2
	if (sc_avx2()) return sc_parallel(p, (size_t)d[1 - axis] * nblk, cross_task_avx2, c, ws);
#endif
	return sc_parallel(p, (size_t)d[1 - axis] * nblk, cross_task, c, ws);
}

int sc_rfft3(const sc_fft *f, const double *x, double *re, double *im, sc_pool *p) {
	fft_ctx c = { f, x, re, im, NULL, 0, -1.0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL };
	return run(&c, 2, p) && run(&c, 1, p) && run(&c, 0, p);
}

int sc_irfft3(const sc_fft *f, double *re, double *im, double *x, sc_pool *p) {
	fft_ctx c = { f, NULL, re, im, x, 0, 1.0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL };
	return run(&c, 0, p) && run(&c, 1, p) && run(&c, 2, p);
}

// The same values as the separate passes; the two transforms of axis 0 share one pass.
int sc_fft_filter(const sc_fft *f, const double *x, double *re, double *im, sc_spectral fn, void *arg, double *y, double *dot, sc_pool *p) {
	const size_t nu = ((size_t)f->d[0] * (size_t)f->d[1] + 2 * LANES - 1) / (2 * LANES);
	double dbuf[2048];
	double *du = dot ? (nu <= 2048 ? dbuf : SC_NEW(double, nu)) : NULL;
	if (dot && !du) return 0;
	fft_ctx a = { f, x, re, im, NULL, 0, -1.0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL };
	fft_ctx b = { f, NULL, re, im, y, 0, 1.0, 1, 1, NULL, NULL, fn, arg, dot ? x : NULL, du };
	const int ok = run(&a, 2, p) && run(&a, 1, p) && run(&b, 0, p) && (b.fn = NULL, run(&b, 1, p)) && run(&b, 2, p);
	if (ok && dot) {
		double sum = 0;
		for (size_t u = 0; u < nu; u++) sum += du[u];
		*dot = sum;
	}
	if (du && du != dbuf) free(du);
	return ok;
}

int sc_irfft3_filter(const sc_fft *f, const double *sre, const double *sim, sc_spectral fn, void *arg, double *re, double *im, double *y, sc_pool *p) {
	fft_ctx c = { f, NULL, re, im, y, 0, 1.0, 0, 1, sre, sim, fn, arg, NULL, NULL };
	if (!run(&c, 0, p)) return 0;
	c.fn = NULL;
	c.sre = c.sim = NULL;
	return run(&c, 1, p) && run(&c, 2, p);
}
