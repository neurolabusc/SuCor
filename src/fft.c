// fft.c -- 3-D FFT of real volumes with any dimensions.
//
// Stockham autosort FFT, LANES lines at a time so that the inner loops
// vectorize. The index map comes from niimath's stc.c (BSD-2-Clause, Chris
// Rorden's Lab). Real lines are transformed in pairs, as one complex line.
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#include <arm_neon.h>
#endif

#include "sc_core.h"

#define LANES 8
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

static void fft_lanes(const plan *p, double *re, double *im, double sgn, double *t) {
	const int n = p->n;
	double *ar = re, *ai = im, *br = t, *bi = t + (size_t)n * LANES;
	double *vr = bi + (size_t)n * LANES, *vi = vr + (size_t)p->maxrad * LANES;
	double *sr = vi + (size_t)p->maxrad * LANES, *si = sr + (size_t)p->maxrad * LANES;
	int L = n, M = 1;
	for (int st = 0; st < p->nrad; st++) {
		const int r = p->rad[st], Lp = L / r, Mp = M * r, tw = n / Mp, h = r / 2;
		for (int jp = 0; jp < Lp; jp++)
			for (int m = 0; m < M; m++) {
				for (int a = 0; a < r; a++) {
					const size_t src = (size_t)((jp + Lp * a) * M + m) * LANES;
					const double c = p->w[2 * (a * m * tw)], s = sgn * p->w[2 * (a * m * tw) + 1];
					const double *restrict xr = ar + src, *restrict xi = ai + src;
					double *restrict yr = vr + a * LANES, *restrict yi = vi + a * LANES;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					if (a == 0 || m == 0) {
						memcpy(yr, xr, LANES * sizeof(double));
						memcpy(yi, xi, LANES * sizeof(double));
					} else {
						for (int l = 0; l < LANES; l += 2) {
							const float64x2_t rx = vld1q_f64(xr + l), ix = vld1q_f64(xi + l);
							vst1q_f64(yr + l, vsubq_f64(vmulq_n_f64(rx, c), vmulq_n_f64(ix, s)));
							vst1q_f64(yi + l, vaddq_f64(vmulq_n_f64(rx, s), vmulq_n_f64(ix, c)));
						}
					}
#else
					for (int l = 0; l < LANES; l++) {
						yr[l] = xr[l] * c - xi[l] * s;
						yi[l] = xr[l] * s + xi[l] * c;
					}
#endif
				}
				double *dr = br + (size_t)(jp * Mp + m) * LANES, *di = bi + (size_t)(jp * Mp + m) * LANES;
				const size_t q = (size_t)M * LANES;
				if (r == 4) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t v0r = vld1q_f64(vr + l), v0i = vld1q_f64(vi + l);
						const float64x2_t v1r = vld1q_f64(vr + LANES + l), v1i = vld1q_f64(vi + LANES + l);
						const float64x2_t v2r = vld1q_f64(vr + 2 * LANES + l), v2i = vld1q_f64(vi + 2 * LANES + l);
						const float64x2_t v3r = vld1q_f64(vr + 3 * LANES + l), v3i = vld1q_f64(vi + 3 * LANES + l);
						const float64x2_t pr = vaddq_f64(v0r, v2r), pi = vaddq_f64(v0i, v2i);
						const float64x2_t mr = vsubq_f64(v0r, v2r), mi = vsubq_f64(v0i, v2i);
						const float64x2_t ur = vaddq_f64(v1r, v3r), ui = vaddq_f64(v1i, v3i);
						const float64x2_t wr = vmulq_n_f64(vsubq_f64(v1r, v3r), sgn);
						const float64x2_t wi = vmulq_n_f64(vsubq_f64(v1i, v3i), sgn);
						vst1q_f64(dr + l, vaddq_f64(pr, ur));         vst1q_f64(di + l, vaddq_f64(pi, ui));
						vst1q_f64(dr + q + l, vsubq_f64(mr, wi));     vst1q_f64(di + q + l, vaddq_f64(mi, wr));
						vst1q_f64(dr + 2 * q + l, vsubq_f64(pr, ur)); vst1q_f64(di + 2 * q + l, vsubq_f64(pi, ui));
						vst1q_f64(dr + 3 * q + l, vaddq_f64(mr, wi)); vst1q_f64(di + 3 * q + l, vsubq_f64(mi, wr));
					}
#else
					for (int l = 0; l < LANES; l++) {
						const double pr = vr[l] + vr[2 * LANES + l], pi = vi[l] + vi[2 * LANES + l];
						const double mr = vr[l] - vr[2 * LANES + l], mi = vi[l] - vi[2 * LANES + l];
						const double ur = vr[LANES + l] + vr[3 * LANES + l], ui = vi[LANES + l] + vi[3 * LANES + l];
						const double wr = sgn * (vr[LANES + l] - vr[3 * LANES + l]), wi = sgn * (vi[LANES + l] - vi[3 * LANES + l]);
						dr[l] = pr + ur;         di[l] = pi + ui;
						dr[q + l] = mr - wi;     di[q + l] = mi + wr;
						dr[2 * q + l] = pr - ur; di[2 * q + l] = pi - ui;
						dr[3 * q + l] = mr + wi; di[3 * q + l] = mi - wr;
					}
#endif
				} else if (r == 2) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t v0r = vld1q_f64(vr + l), v0i = vld1q_f64(vi + l);
						const float64x2_t v1r = vld1q_f64(vr + LANES + l), v1i = vld1q_f64(vi + LANES + l);
						vst1q_f64(dr + l, vaddq_f64(v0r, v1r));     vst1q_f64(di + l, vaddq_f64(v0i, v1i));
						vst1q_f64(dr + q + l, vsubq_f64(v0r, v1r)); vst1q_f64(di + q + l, vsubq_f64(v0i, v1i));
					}
#else
					for (int l = 0; l < LANES; l++) {
						dr[l] = vr[l] + vr[LANES + l];     di[l] = vi[l] + vi[LANES + l];
						dr[q + l] = vr[l] - vr[LANES + l]; di[q + l] = vi[l] - vi[LANES + l];
					}
#endif
				} else if (r == 3) {
					const double c3 = p->w[2 * (n / 3)], s3 = sgn * p->w[2 * (n / 3) + 1];
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t v0r = vld1q_f64(vr + l), v0i = vld1q_f64(vi + l);
						const float64x2_t v1r = vld1q_f64(vr + LANES + l), v1i = vld1q_f64(vi + LANES + l);
						const float64x2_t v2r = vld1q_f64(vr + 2 * LANES + l), v2i = vld1q_f64(vi + 2 * LANES + l);
						const float64x2_t pr = vaddq_f64(v1r, v2r), pi = vaddq_f64(v1i, v2i);
						const float64x2_t mr = vmulq_n_f64(vsubq_f64(v1r, v2r), s3);
						const float64x2_t mi = vmulq_n_f64(vsubq_f64(v1i, v2i), s3);
						const float64x2_t hr = vaddq_f64(v0r, vmulq_n_f64(pr, c3)), hi = vaddq_f64(v0i, vmulq_n_f64(pi, c3));
						vst1q_f64(dr + l, vaddq_f64(v0r, pr));         vst1q_f64(di + l, vaddq_f64(v0i, pi));
						vst1q_f64(dr + q + l, vsubq_f64(hr, mi));      vst1q_f64(di + q + l, vaddq_f64(hi, mr));
						vst1q_f64(dr + 2 * q + l, vaddq_f64(hr, mi));  vst1q_f64(di + 2 * q + l, vsubq_f64(hi, mr));
					}
#else
					for (int l = 0; l < LANES; l++) {
						const double pr = vr[LANES + l] + vr[2 * LANES + l], pi = vi[LANES + l] + vi[2 * LANES + l];
						const double mr = s3 * (vr[LANES + l] - vr[2 * LANES + l]), mi = s3 * (vi[LANES + l] - vi[2 * LANES + l]);
						const double hr = vr[l] + c3 * pr, hi = vi[l] + c3 * pi;
						dr[l] = vr[l] + pr;      di[l] = vi[l] + pi;
						dr[q + l] = hr - mi;     di[q + l] = hi + mr;
						dr[2 * q + l] = hr + mi; di[2 * q + l] = hi - mr;
					}
#endif
				} else {
					// odd: pair a with r - a, so that cosines act on sums and sines on differences
					memcpy(dr, vr, LANES * sizeof(double));
					memcpy(di, vi, LANES * sizeof(double));
					for (int a = 1; a <= h; a++)
						for (int l = 0; l < LANES; l++) {
							const double xr = vr[a * LANES + l], xi = vi[a * LANES + l];
							const double zr = vr[(r - a) * LANES + l], zi = vi[(r - a) * LANES + l];
							sr[a * LANES + l] = xr + zr; sr[(r - a) * LANES + l] = xr - zr;
							si[a * LANES + l] = xi + zi; si[(r - a) * LANES + l] = xi - zi;
							dr[l] += xr + zr;
							di[l] += xi + zi;
						}
					for (int k = 1; k <= h; k++) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
						float64x2_t cr[4], ci[4], er[4], ei[4];
						for (int v = 0; v < 4; v++) {
							cr[v] = vld1q_f64(vr + 2 * v); ci[v] = vld1q_f64(vi + 2 * v);
							er[v] = vdupq_n_f64(0); ei[v] = vdupq_n_f64(0);
						}
						for (int a = 1; a <= h; a++) {
							const int j = a * k % r * (n / r);
							const double c = p->w[2 * j], s = sgn * p->w[2 * j + 1];
							const double *restrict tr = sr + a * LANES, *restrict ti = si + a * LANES;
							const double *restrict fr = sr + (r - a) * LANES, *restrict fi = si + (r - a) * LANES;
							for (int v = 0; v < 4; v++) {
								cr[v] = vaddq_f64(cr[v], vmulq_n_f64(vld1q_f64(tr + 2 * v), c));
								ci[v] = vaddq_f64(ci[v], vmulq_n_f64(vld1q_f64(ti + 2 * v), c));
								er[v] = vaddq_f64(er[v], vmulq_n_f64(vld1q_f64(fr + 2 * v), s));
								ei[v] = vaddq_f64(ei[v], vmulq_n_f64(vld1q_f64(fi + 2 * v), s));
							}
						}
						for (int v = 0; v < 4; v++) {
							vst1q_f64(dr + (size_t)k * q + 2 * v, vsubq_f64(cr[v], ei[v]));
							vst1q_f64(di + (size_t)k * q + 2 * v, vaddq_f64(ci[v], er[v]));
							vst1q_f64(dr + (size_t)(r - k) * q + 2 * v, vaddq_f64(cr[v], ei[v]));
							vst1q_f64(di + (size_t)(r - k) * q + 2 * v, vsubq_f64(ci[v], er[v]));
						}
#else
						double cr[LANES], ci[LANES], er[LANES] = { 0 }, ei[LANES] = { 0 };
						memcpy(cr, vr, sizeof(cr));
						memcpy(ci, vi, sizeof(ci));
						for (int a = 1; a <= h; a++) {
							const int j = a * k % r * (n / r);
							const double c = p->w[2 * j], s = sgn * p->w[2 * j + 1];
							const double *restrict tr = sr + a * LANES, *restrict ti = si + a * LANES;
							const double *restrict fr = sr + (r - a) * LANES, *restrict fi = si + (r - a) * LANES;
							for (int l = 0; l < LANES; l++) {
								cr[l] += c * tr[l]; ci[l] += c * ti[l];
								er[l] += s * fr[l]; ei[l] += s * fi[l];
							}
						}
						for (int l = 0; l < LANES; l++) {
							dr[(size_t)k * q + l] = cr[l] - ei[l];       di[(size_t)k * q + l] = ci[l] + er[l];
							dr[(size_t)(r - k) * q + l] = cr[l] + ei[l]; di[(size_t)(r - k) * q + l] = ci[l] - er[l];
						}
#endif
					}
				}
			}
		double *x = ar; ar = br; br = x;
		x = ai; ai = bi; bi = x;
		L = Lp; M = Mp;
	}
	if (ar != re) {
		memcpy(re, ar, (size_t)n * LANES * sizeof(double));
		memcpy(im, ai, (size_t)n * LANES * sizeof(double));
	}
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

typedef struct { const sc_fft *f; const double *x; double *re, *im, *y; int axis; double sgn; } fft_ctx;

// Axes 0 and 1. Unit: the plane of the other two axes.
static void cross_task(size_t i0, size_t i1, void *arg, void *ws) {
	const fft_ctx *c = (const fft_ctx *)arg;
	const plan *p = &c->f->ax[c->axis];
	const int n = p->n, nb = c->f->d[2] / 2 + 1;
	const size_t row = (size_t)nb, plane = row * (size_t)c->f->d[1];
	const size_t step = c->axis ? row : plane, unit = c->axis ? plane : row;
	double *lr = (double *)ws, *li = lr + (size_t)n * LANES, *t = li + (size_t)n * LANES;
	for (size_t u = i0; u < i1; u++)
		for (int b = 0; b < nb; b += LANES) {
			const int m = nb - b < LANES ? nb - b : LANES;
			double *re = c->re + u * unit + b, *im = c->im + u * unit + b;
			if (m < LANES) memset(lr, 0, 2 * (size_t)n * LANES * sizeof(double));
			for (int j = 0; j < n; j++) {
				memcpy(lr + j * LANES, re + (size_t)j * step, (size_t)m * sizeof(double));
				memcpy(li + j * LANES, im + (size_t)j * step, (size_t)m * sizeof(double));
			}
			fft_lanes(p, lr, li, c->sgn, t);
			for (int j = 0; j < n; j++) {
				memcpy(re + (size_t)j * step, lr + j * LANES, (size_t)m * sizeof(double));
				memcpy(im + (size_t)j * step, li + j * LANES, (size_t)m * sizeof(double));
			}
		}
}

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
				double *a = c->y + r0 * (size_t)n;
				for (int j = 0; j < n; j++) a[j] = lr[j * LANES + l] * norm;
				if (two) for (int j = 0; j < n; j++) a[n + j] = li[j * LANES + l] * norm;
			}
		}
	}
}

static int run(fft_ctx *c, int axis, sc_pool *p) {
	const int *d = c->f->d;
	const size_t ws = (2 * (size_t)d[axis] * LANES + work_size(&c->f->ax[axis])) * sizeof(double);
	c->axis = axis;
	if (axis == 2) return sc_parallel(p, ((size_t)d[0] * (size_t)d[1] + 2 * LANES - 1) / (2 * LANES), real_task, c, ws);
	return sc_parallel(p, (size_t)d[1 - axis], cross_task, c, ws);
}

int sc_rfft3(const sc_fft *f, const double *x, double *re, double *im, sc_pool *p) {
	fft_ctx c = { f, x, re, im, NULL, 0, -1.0 };
	return run(&c, 2, p) && run(&c, 1, p) && run(&c, 0, p);
}

int sc_irfft3(const sc_fft *f, double *re, double *im, double *x, sc_pool *p) {
	fft_ctx c = { f, NULL, re, im, x, 0, 1.0 };
	return run(&c, 0, p) && run(&c, 1, p) && run(&c, 2, p);
}
