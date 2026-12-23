// sc_charb.c -- Stage 3, Charbonnier regularization of the transport field:
// half-quadratic IRLS, each step solved by conjugate gradients with the
// constant-weight operator, inverted by FFT, as preconditioner.
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#include <arm_neon.h>
#endif

#include "sc_core.h"

#define NEDGE 9 // 3 axial and 6 diagonal differences; each joins voxel x + lo to x + hi
static const signed char edge_lo[NEDGE][3] = { {0,0,0}, {0,0,0}, {0,0,0}, {0,0,0}, {0,1,0}, {0,0,0}, {0,0,1}, {0,0,0}, {0,0,1} };
static const signed char edge_hi[NEDGE][3] = { {1,0,0}, {0,1,0}, {0,0,1}, {1,1,0}, {1,0,0}, {1,0,1}, {1,0,0}, {0,1,1}, {0,1,0} };

static double grad_sd(double *t, size_t m, sc_pool *p) { return m < 10 ? 0.0 : sc_mad_sd(t, m, p); }
#define CROSS_GRAD_SD(NAME, REAL) \
double NAME(const REAL *u, const int d[3], double *tmp, sc_pool *p) { \
	const size_t s0 = (size_t)d[1] * (size_t)d[2], s1 = (size_t)d[2], nv = (size_t)d[0] * s0; \
	size_t m = 0; \
	for (size_t q = 0; q + s0 < nv; q++) { tmp[m] = (double)(u[q + s0] - u[q]); m += tmp[m] != 0; } \
	for (int i = 0; i < d[0]; i++) { \
		const REAL *r = u + (size_t)i * s0; \
		for (size_t q = 0; q + s1 < s0; q++) { tmp[m] = (double)(r[q + s1] - r[q]); m += tmp[m] != 0; } \
	} \
	return grad_sd(tmp, m, p); \
}
CROSS_GRAD_SD(sc_cross_grad_sd_f, float)
CROSS_GRAD_SD(sc_cross_grad_sd_d, double)

// First differences along one axis that end on a valid line.
static size_t valid_diffs(const double *f, const unsigned char *valid, const int d[3], int ax, double *t) {
	const size_t s[3] = { (size_t)d[1] * (size_t)d[2], (size_t)d[2], 1 };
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
		const size_t k = valid_diffs(f, valid, d, ax, t);
		sd[ax] = k < 10 ? -1 : diff_noise(t, k, p);
		missing += k < 10;
	}
	if (!missing) return;
	double all;
	if (missing < 3) {
		for (int ax = 0; ax < 3; ax++) if (sd[ax] > 0) m += valid_diffs(f, valid, d, ax, t + m);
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
	double mean[NEDGE], lam[3];
	double *cs[3];             // cos, sin of the frequencies of each axis
	double delta;
	double *plane;             // d[0] x NEDGE partial sums
	double floor;              // smallest symbol value
	const double *src;
	double *dst;
} charb;

static int inside(const charb *c, int e, int ax, int i) {
	return i >= 0 && i + (edge_lo[e][ax] | edge_hi[e][ax]) < c->d[ax];
}
static double edge_lambda(const charb *c, int e) {
	double l = 1;
	int na = 0;
	for (int a = 0; a < 3; a++) if (edge_lo[e][a] | edge_hi[e][a]) { l *= c->lam[a]; na++; }
	return na == 1 ? l : 0.25 * sqrt(l);
}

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
					double *restrict w = c->w[e] + q;
					const int m = c->d[2] - (edge_lo[e][2] | edge_hi[e][2]);
					for (int k = 0; k < m; k++) {
						const double t = a[k] - b[k];
						w[k] = 1.0 / (dl * sqrt(dd + t * t * len2));
					}
					for (int k = 0; k < m; k++) { sum += w[k]; w[k] *= lam; }
				}
			c->plane[i * NEDGE + (size_t)e] = sum;
		}
}

// out(x) = valid(x) u(x) + sum over the 18 neighbors y of w(x, y) (u(x) - u(y))
static void operator_task(size_t i0, size_t i1, void *arg, void *ws) {
	const charb *c = (const charb *)arg;
	const int n = c->d[2];
	(void)ws;
	for (size_t i = i0; i < i1; i++)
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
					t[nt].w = c->w[e] + (size_t)ci * c->s[0] + (size_t)cj * c->s[1] - me[2];
					t[nt].v = c->src + (size_t)(ci + nb[0]) * c->s[0] + (size_t)(cj + nb[1]) * c->s[1] + nb[2] - me[2];
					t[nt].k0 = me[2];
					t[nt++].k1 = n - nb[2];
				}
			enum { B = 4 }; // samples kept in registers over all neighbors
			for (int k = 0; k < n;) {
				if (k == 0 || k + B > n - 1) { // the ends lack some neighbors
					for (int h = 0; h < nt; h++) if (k >= t[h].k0 && k < t[h].k1) o[k] += t[h].w[k] * (u[k] - t[h].v[k]);
					k++;
					continue;
				}
				double x[B], y[B];
				memcpy(x, o + k, sizeof(x));
				memcpy(y, u + k, sizeof(y));
				for (int h = 0; h < nt; h++) {
					const double *w = t[h].w + k, *v = t[h].v + k;
					for (int l = 0; l < B; l++) x[l] += w[l] * (y[l] - v[l]);
				}
				memcpy(o + k, x, sizeof(x));
				k += B;
			}
		}
}

// Divide the spectrum by the symbol of the operator with constant weights.
static void symbol_task(size_t i0, size_t i1, void *arg, void *ws) {
	const charb *c = (const charb *)arg;
	const int nb = c->d[2] / 2 + 1;
	double l[NEDGE];
	(void)ws;
	for (int e = 0; e < NEDGE; e++) l[e] = 2 * edge_lambda(c, e) * c->mean[e];
	for (size_t i = i0; i < i1; i++) {
		const double c0 = c->cs[0][2 * i], s0 = c->cs[0][2 * i + 1];
		for (int j = 0; j < c->d[1]; j++) {
			const double c1 = c->cs[1][2 * j], s1 = c->cs[1][2 * j + 1];
			const double row = 1 + l[0] * (1 - c0) + l[1] * (1 - c1)
			                 + l[3] * (1 - (c0 * c1 - s0 * s1)) + l[4] * (1 - (c0 * c1 + s0 * s1));
			const size_t q = (i * (size_t)c->d[1] + (size_t)j) * (size_t)nb;
			double *restrict re = c->re + q, *restrict im = c->im + q;
			const double *restrict cs = c->cs[2];
			for (int k = 0; k < nb; k++) {
				const double c2 = cs[2 * k], s2 = cs[2 * k + 1];
				const double K = row + l[2] * (1 - c2)
				               + l[5] * (1 - (c0 * c2 - s0 * s2)) + l[6] * (1 - (c0 * c2 + s0 * s2))
				               + l[7] * (1 - (c1 * c2 - s1 * s2)) + l[8] * (1 - (c1 * c2 + s1 * s2));
				const double f = 1.0 / (K > c->floor ? K : c->floor);
				re[k] *= f;
				im[k] *= f;
			}
		}
	}
}

static int precondition(charb *c, const double *r, double *z, sc_pool *p) {
	return sc_rfft3(c->fft, r, c->re, c->im, p)
	    && sc_parallel(p, (size_t)c->d[0], symbol_task, c, 0)
	    && sc_irfft3(c->fft, c->re, c->im, z, p);
}

typedef struct { const double *a, *b; double *y, *plane; double f; size_t m; int op; } vec;
enum { V_DOT, V_XPAY, V_AXPY, V_DIFF2 };
static void vec_task(size_t i0, size_t i1, void *arg, void *ws) {
	const vec *v = (const vec *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const double *a = v->a + i * v->m, *b = v->b ? v->b + i * v->m : NULL;
		double *restrict y = v->y ? v->y + i * v->m : NULL, s = 0;
		const double f = v->f;
		switch (v->op) {
			case V_DOT: {
				size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
				float64x2_t acc = vdupq_n_f64(0);
				for (; k + 2 <= v->m; k += 2) acc = vaddq_f64(acc, vmulq_f64(vld1q_f64(a + k), vld1q_f64(b + k)));
				s = vaddvq_f64(acc);
#endif
				for (; k < v->m; k++) s += a[k] * b[k];
				break;
			}
			case V_DIFF2: {
				size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
				float64x2_t acc = vdupq_n_f64(0);
				for (; k + 2 <= v->m; k += 2) {
					const float64x2_t d = vsubq_f64(vld1q_f64(a + k), vld1q_f64(b + k));
					acc = vaddq_f64(acc, vmulq_f64(d, d));
				}
				s = vaddvq_f64(acc);
#endif
				for (; k < v->m; k++) s += (a[k] - b[k]) * (a[k] - b[k]);
				break;
			}
			case V_XPAY: {
				size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
				for (; k + 2 <= v->m; k += 2) vst1q_f64(y + k, vaddq_f64(vld1q_f64(a + k), vmulq_n_f64(vld1q_f64(y + k), f)));
#endif
				for (; k < v->m; k++) y[k] = a[k] + f * y[k];
				break;
			}
			case V_AXPY: {
				size_t k = 0;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
				for (; k + 2 <= v->m; k += 2) vst1q_f64(y + k, vaddq_f64(vld1q_f64(y + k), vmulq_n_f64(vld1q_f64(a + k), f)));
#endif
				for (; k < v->m; k++) y[k] += f * a[k];
				break;
			}
		}
		if (v->plane) v->plane[i] = s;
	}
}
static double vec_sum(charb *c, int op, const double *a, const double *b, sc_pool *p) {
	vec v = { a, b, NULL, c->plane, 0, c->s[0], op };
	sc_parallel(p, (size_t)c->d[0], vec_task, &v, 0);
	double s = 0;
	for (int i = 0; i < c->d[0]; i++) s += c->plane[i];
	return s;
}
static void vec_update(charb *c, int op, double *y, double f, const double *a, sc_pool *p) {
	vec v = { a, NULL, y, NULL, f, c->s[0], op };
	sc_parallel(p, (size_t)c->d[0], vec_task, &v, 0);
}
static void apply_operator(charb *c, const double *u, double *out, sc_pool *p) {
	c->src = u;
	c->dst = out;
	sc_parallel(p, (size_t)c->d[0], operator_task, c, 0);
}

// As scipy.sparse.linalg.cg, x holding the start.
static int solve_pcg(charb *c, const double *b, double *x, double *r, double *z, double *s, double *q, sc_pool *p) {
	const double bb = vec_sum(c, V_DOT, b, b, p), atol = 1e-4 * sqrt(bb);
	double rho0 = 1;
	if (bb == 0) { memset(x, 0, c->nv * sizeof(double)); return 1; }
	apply_operator(c, x, r, p);
	vec_update(c, V_XPAY, r, -1, b, p);
	for (int it = 0; it < 20; it++) {
		if (sqrt(vec_sum(c, V_DOT, r, r, p)) < atol) break;
		if (!precondition(c, r, z, p)) return 0;
		const double rho = vec_sum(c, V_DOT, r, z, p);
		if (it) vec_update(c, V_XPAY, s, rho / rho0, z, p);
		else memcpy(s, z, c->nv * sizeof(double));
		apply_operator(c, s, q, p);
		const double alpha = rho / vec_sum(c, V_DOT, s, q, p);
		vec_update(c, V_AXPY, x, alpha, s, p);
		vec_update(c, V_AXPY, r, -alpha, q, p);
		rho0 = rho;
	}
	return 1;
}

// Discrepancy principle: the weight at which the quadratic solution is as
// rough across PE as the noise along PE.
static double morozov(charb *c, const double *b, double target, double ratio, double *hr, double *u, double *t, sc_pool *p) {
	const size_t nb = sc_fft_bins(c->fft);
	double *hi_ = hr + nb, lo = 1e-3, hi = 1e4, best = 1;
	if (!sc_rfft3(c->fft, b, hr, hi_, p)) return -1;
	for (int e = 0; e < NEDGE; e++) c->mean[e] = 1;
	c->floor = 1e-12;
	for (int it = 0; it < 20; it++) {
		best = sqrt(lo * hi);
		c->lam[0] = c->lam[1] = best;
		c->lam[2] = best * ratio;
		memcpy(c->re, hr, nb * sizeof(double));
		memcpy(c->im, hi_, nb * sizeof(double));
		sc_parallel(p, (size_t)c->d[0], symbol_task, c, 0);
		if (!sc_irfft3(c->fft, c->re, c->im, u, p)) return -1;
		const double g = sc_cross_grad_sd_d(u, c->d, t, p);
		if (fabs(g - target) / sc_max(target, 1e-12) < 0.05) break;
		if (g > target) lo = best; else hi = best;
	}
	return best;
}

sc_status sc_charbonnier(const double *f0, const unsigned char *valid, const int d[3], double tau, sc_pool *p, double *u) {
	const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2];
	charb c = { .d = d, .s = { (size_t)d[1] * (size_t)d[2], (size_t)d[2], 1 }, .nv = nv, .valid = valid };
	sc_fft *fft = sc_fft_create(d);
	c.fft = fft;
	const size_t nb = fft ? sc_fft_bins(fft) : 0;
	double *buf = SC_NEW(double, (NEDGE + 6) * nv);
	double *spec = SC_NEW(double, 2 * nb);
	double *small = SC_NEW(double, (size_t)d[0] * NEDGE + 2 * (size_t)(d[0] + d[1] + d[2]));
	sc_status st = SC_ERR_MEM;
	if (!fft || !buf || !spec || !small) goto done;
	for (int e = 0; e < NEDGE; e++) c.w[e] = buf + (size_t)e * nv;
	double *x = buf + NEDGE * nv, *b = x + nv, *r = b + nv, *z = r + nv, *s = z + nv, *q = s + nv;
	c.re = spec;
	c.im = spec + nb;
	c.plane = small;
	double *cs = small + (size_t)d[0] * NEDGE;
	for (int a = 0; a < 3; a++) {
		c.cs[a] = cs;
		for (int k = 0; k < d[a]; k++) {
			const double w = 2 * SC_PI * k / d[a];
			*cs++ = cos(w);
			*cs++ = sin(w);
		}
	}
	for (size_t i = 0; i < nv; i++) b[i] = valid[i / c.s[1]] ? f0[i] : 0;

	double sd[3];
	field_noise(f0, valid, d, buf, sd, p);
	const double cross = 0.5 * (sd[0] + sd[1]), ratio = pow(sd[2] / sc_max(cross, 1e-8), 2);
	c.delta = tau * cross;
	// the weights are not in use yet: scratch. The half spectrum may exceed nv.
	const double lam = morozov(&c, b, sd[2], ratio, buf, buf + 4 * nv, buf + 5 * nv, p);
	if (lam < 0) goto done;
	c.lam[0] = c.lam[1] = lam;
	c.lam[2] = lam * ratio;
	c.floor = 1e-8;

	memcpy(u, f0, nv * sizeof(double));
	for (int it = 0; it < 5; it++) {
		c.src = u;
		sc_parallel(p, (size_t)d[0], weight_task, &c, 0);
		for (int e = 0; e < NEDGE; e++) {
			double sum = 0, m = 1;
			for (int i = 0; i < d[0]; i++) sum += c.plane[(size_t)i * NEDGE + (size_t)e];
			for (int a = 0; a < 3; a++) m *= d[a] - (edge_lo[e][a] | edge_hi[e][a]);
			c.mean[e] = sum / m;
		}
		memcpy(x, u, nv * sizeof(double));
		if (!solve_pcg(&c, b, x, r, z, s, q, p)) goto done;
		const double change = sqrt(vec_sum(&c, V_DIFF2, x, u, p) / (double)nv);
		memcpy(u, x, nv * sizeof(double));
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
