// sc_eddy.c -- eddy currents and head motion of a diffusion series. Every
// volume is registered to its prediction from the others (Gaussian process in
// q-space), and the raw data are interpolated once.
#include <float.h>
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
#include <arm_neon.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP2_SME
#define HWCAP2_SME (1UL << 23)
#endif
#endif
#if defined(__clang__) && __has_include(<arm_sme.h>)
#include <arm_sme.h>
#define SC_HAVE_SME 1
#endif
#endif

#include "sc_core.h"
#include "sc_simd.h"

#define K 4      // coefficients of the eddy field: 1 and three linear terms
#define SAMPLE 4000

#ifdef SC_HAVE_SME
static int sc_cpu_has_sme(void) {
	static int cached = -1;
	int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
	if (v >= 0) return v;
	v = 0;
#ifdef __APPLE__
	size_t sz = sizeof(v);
	if (sysctlbyname("hw.optional.arm.FEAT_SME", &v, &sz, NULL, 0) != 0) v = 0;
#elif defined(__linux__)
	v = (getauxval(AT_HWCAP2) & HWCAP2_SME) != 0;
#endif
	__atomic_store_n(&cached, v ? 1 : 0, __ATOMIC_RELAXED);
	return v ? 1 : 0;
}

// Y[M x N] = Wt[K x M]^T * S[K x N], row-major Wt(K x M), S(K x N), Y(M x N).
__attribute__((target("+sme")))
__arm_locally_streaming __arm_new("za")
static void gemm_sme_f32(const float *restrict Wt, const float *restrict S, float *restrict Y, size_t M, size_t N, size_t Kdim) {
	const uint64_t svl = svcntw();
	for (size_t i = 0; i < M; i += 2 * svl) {
		const svbool_t pi0 = svwhilelt_b32_u64(i, M);
		const svbool_t pi1 = svwhilelt_b32_u64(i + svl, M);
		const int has_i1 = i + svl < M;
		for (size_t j = 0; j < N; j += 2 * svl) {
			const svbool_t pj0 = svwhilelt_b32_u64(j, N);
			const svbool_t pj1 = svwhilelt_b32_u64(j + svl, N);
			const int has_j1 = j + svl < N;
			svzero_za();
			for (size_t k = 0; k < Kdim; k++) {
				const float *wk = Wt + k * M + i;
				const float *sk = S + k * N + j;
				const svfloat32_t a0 = svld1_f32(pi0, wk);
				const svfloat32_t b0 = svld1_f32(pj0, sk);
				svmopa_za32_f32_m(0, pi0, pj0, a0, b0);
				if (has_j1) {
					const svfloat32_t b1 = svld1_f32(pj1, sk + svl);
					svmopa_za32_f32_m(1, pi0, pj1, a0, b1);
					if (has_i1) {
						const svfloat32_t a1 = svld1_f32(pi1, wk + svl);
						svmopa_za32_f32_m(2, pi1, pj0, a1, b0);
						svmopa_za32_f32_m(3, pi1, pj1, a1, b1);
					}
				} else if (has_i1) {
					const svfloat32_t a1 = svld1_f32(pi1, wk + svl);
					svmopa_za32_f32_m(2, pi1, pj0, a1, b0);
				}
			}
			const uint32_t r0max = (uint32_t)(M - i < svl ? M - i : svl);
			for (uint32_t r = 0; r < r0max; r++) {
				svst1_hor_za32(0, r, pj0, Y + (i + r) * N + j);
				if (has_j1) svst1_hor_za32(1, r, pj1, Y + (i + r) * N + j + svl);
			}
			if (has_i1) {
				const uint32_t r1max = (uint32_t)(M - (i + svl) < svl ? M - (i + svl) : svl);
				for (uint32_t r = 0; r < r1max; r++) {
					svst1_hor_za32(2, r, pj0, Y + (i + svl + r) * N + j);
					if (has_j1) svst1_hor_za32(3, r, pj1, Y + (i + svl + r) * N + j + svl);
				}
			}
		}
	}
}
#endif

static void gemm_f32(const float *restrict Wt, const float *restrict S, float *restrict Y, size_t M, size_t N, size_t Kdim) {
#ifdef SC_HAVE_SME
	if (sc_cpu_has_sme()) { gemm_sme_f32(Wt, S, Y, M, N, Kdim); return; }
#endif
	for (size_t i = 0; i < M; i += 4) {
		const size_t im = M - i < 4 ? M - i : 4;
		for (size_t j = 0; j < N; j += 8) {
			v4f c00 = { 0 }, c01 = { 0 };
			v4f c10 = { 0 }, c11 = { 0 };
			v4f c20 = { 0 }, c21 = { 0 };
			v4f c30 = { 0 }, c31 = { 0 };
			for (size_t k = 0; k < Kdim; k++) {
				const float *wk = Wt + k * M + i;
				const v4f s0 = v4_load(S + k * N + j);
				const v4f s1 = v4_load(S + k * N + j + 4);
				c00 = v4_fma(c00, s0, v4_set(wk[0])); c01 = v4_fma(c01, s1, v4_set(wk[0]));
				if (im > 1) { c10 = v4_fma(c10, s0, v4_set(wk[1])); c11 = v4_fma(c11, s1, v4_set(wk[1])); }
				if (im > 2) { c20 = v4_fma(c20, s0, v4_set(wk[2])); c21 = v4_fma(c21, s1, v4_set(wk[2])); }
				if (im > 3) { c30 = v4_fma(c30, s0, v4_set(wk[3])); c31 = v4_fma(c31, s1, v4_set(wk[3])); }
			}
			v4_store(Y + (i + 0) * N + j, c00); v4_store(Y + (i + 0) * N + j + 4, c01);
			if (im > 1) { v4_store(Y + (i + 1) * N + j, c10); v4_store(Y + (i + 1) * N + j + 4, c11); }
			if (im > 2) { v4_store(Y + (i + 2) * N + j, c20); v4_store(Y + (i + 2) * N + j + 4, c21); }
			if (im > 3) { v4_store(Y + (i + 3) * N + j, c30); v4_store(Y + (i + 3) * N + j + 4, c31); }
		}
	}
}

// ---------------------------------------------------------------- prediction

typedef struct { const double *G, *b, *dot; int n; double *A, *inv; } gp; // dot: cosines, < 0 without a direction

static void gp_kernel(const gp *p, const double h[4], double *A) {
	const int n = p->n;
	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++) {
			const double c = p->dot[i * n + j], db = (p->b[i] - p->b[j]) / sc_max(h[1], 1e-6);
			// c: -1 for a volume with and one without a direction, -2 for two without
			const double ang = c >= 0 ? exp(-0.5 * (1 - c * c) / (h[0] * h[0])) : c < -1.5;
			A[i * n + j] = (1 - h[3] + h[3] * ang) * exp(-0.5 * db * db) + (i == j ? h[2] : 0);
		}
}

static void gp_params(const double x[4], double h[4]) {
	for (int i = 0; i < 3; i++) h[i] = exp(x[i]);
	h[3] = 1 / (1 + exp(-x[3]));
}

// Negative log marginal likelihood, the signal variance profiled out.
static double gp_nll(const gp *p, const double x[4]) {
	const int n = p->n;
	double h[4], tr = 0, logdet = 0;
	gp_params(x, h);
	gp_kernel(p, h, p->A);
	if (!sc_cholesky(p->A, n)) return 1e12;
	sc_chol_inverse(p->A, n, p->inv);
	for (int i = 0; i < n * n; i++) tr += p->inv[i] * p->G[i];
	for (int i = 0; i < n; i++) logdet += log(p->A[i * n + i]);
	return tr > 0 ? logdet + 0.5 * n * log(tr / n) : 1e12;
}

// The likelihood often has two minima, and which one is found depends on the path. So this
// follows the path of DIPY's optimizer, L-BFGS-B 3.0 (Byrd, Lu, Nocedal & Zhu 1995), with the
// line search of More & Thuente (1994), written out for four bounded parameters.
#define NP 4
#define PAIRS 10

static double dot4(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; }

typedef struct { double x[NP], g[NP], f; } point;

// Forward differences with SciPy's step, as in DIPY: on a flat stretch their error decides where the search ends.
static void gp_grad(const gp *p, const double hi[NP], point *at) {
	at->f = gp_nll(p, at->x);
	for (int i = 0; i < NP; i++) {
		double y[NP];
		memcpy(y, at->x, sizeof(y));
		y[i] += y[i] + 1e-8 > hi[i] ? -1e-8 : 1e-8;
		at->g[i] = (gp_nll(p, y) - at->f) / (y[i] - at->x[i]);
	}
}

typedef struct { double t, f, d; } probe; // step, value, slope

// Next trial step from the best point x, the other end y and the trial q; updates the interval.
static double trial_step(probe *x, probe *y, probe q, int *bracket, double tmin, double tmax) {
	const int turned = q.d * x->d < 0, higher = q.f > x->f;
	const probe o = !higher && !turned && fabs(q.d) >= fabs(x->d) ? *y : *x; // the cubic runs through q and o
	const double th = 3 * (o.f - q.f) / (q.t - o.t) + o.d + q.d, s = sc_max(fabs(th), sc_max(fabs(o.d), fabs(q.d)));
	double ga = s * sqrt(sc_max(0, th / s * (th / s) - o.d / s * (q.d / s))), t;
	if (higher) {
		if (q.t < x->t) ga = -ga;
		const double c = x->t + (ga - x->d + th) / (ga - x->d + ga + q.d) * (q.t - x->t);
		const double m = x->t + x->d / ((x->f - q.f) / (q.t - x->t) + x->d) / 2 * (q.t - x->t);
		t = fabs(c - x->t) < fabs(m - x->t) ? c : c + (m - c) / 2;
		*bracket = 1;
	} else {
		if (q.t > o.t) ga = -ga;
		const double r = (ga - q.d + th) / (ga - q.d + ga + o.d), c = q.t + r * (o.t - q.t), m = q.t + q.d / (q.d - x->d) * (x->t - q.t);
		const double end = q.t > x->t ? tmax : tmin;
		if (turned) {
			t = fabs(c - q.t) > fabs(m - q.t) ? c : m;
			*bracket = 1;
		} else if (fabs(q.d) < fabs(x->d)) {
			const double k = r < 0 && ga != 0 ? c : end;
			if (*bracket) {
				const double most = q.t + 0.66 * (y->t - q.t);
				t = fabs(k - q.t) < fabs(m - q.t) ? k : m;
				t = q.t > x->t ? sc_min(most, t) : sc_max(most, t);
			} else t = sc_max(tmin, sc_min(tmax, fabs(k - q.t) > fabs(m - q.t) ? k : m));
		} else t = *bracket ? c : end;
	}
	if (higher) *y = q;
	else {
		if (turned) *y = *x;
		*x = q;
	}
	return t;
}

// Moves from o along d to z. Returns the step, 0 if there is none.
static double line_search(const gp *p, const double lo[NP], const double hi[NP], const point *o, const double d[NP], double top, point *z) {
	const double f0 = o->f, d0 = dot4(o->g, d), least = 1e-3 * d0;
	double t = sc_min(1, top), tmin = 0, tmax = 5 * t, width = top, width1 = 2 * top;
	probe a = { 0, f0, d0 }, b = a;
	int bracket = 0, first = 1, last = 0;
	if (!(d0 < 0)) return 0;
	for (int k = 0; k < 20; k++) {
		for (int i = 0; i < NP; i++) z->x[i] = sc_min(sc_max(o->x[i] + t * d[i], lo[i]), hi[i]);
		gp_grad(p, hi, z);
		const probe q = { t, z->f, dot4(z->g, d) };
		const double enough = f0 + t * least;
		if (q.f <= enough && q.d >= 0) first = 0;
		if (last || (t == top && q.f <= enough && q.d <= least)
		    || (q.f <= enough && fabs(q.d) <= -0.9 * d0)) return t;
		if (first && q.f <= a.f && q.f > enough) { // on the function less its required decrease
			probe m = { t, q.f - t * least, q.d - least };
			a.f -= a.t * least; a.d -= least; b.f -= b.t * least; b.d -= least;
			t = trial_step(&a, &b, m, &bracket, tmin, tmax);
			a.f += a.t * least; a.d += least; b.f += b.t * least; b.d += least;
		} else t = trial_step(&a, &b, q, &bracket, tmin, tmax);
		if (bracket) {
			if (fabs(b.t - a.t) >= 0.66 * width1) t = a.t + 0.5 * (b.t - a.t);
			width1 = width;
			width = fabs(b.t - a.t);
			tmin = sc_min(a.t, b.t);
			tmax = sc_max(a.t, b.t);
		} else {
			tmin = t + 1.1 * (t - a.t);
			tmax = t + 4 * (t - a.t);
		}
		t = sc_max(0, sc_min(top, t));
		last = bracket && (t <= tmin || t >= tmax || tmax - tmin <= 0.1 * tmax);
		if (last) t = a.t;
	}
	return 0;
}

// Minimum of the quadratic model within the bounds, from x: first along the projected
// gradient, then over the parameters that this leaves free.
static void model_step(const double B[NP][NP], int curved, const double lo[NP], const double hi[NP], const double x[NP], const double g[NP], double z[NP]) {
	double d[NP], at[NP], t = 0, r[NP], S[NP * NP], y[NP], part = 1;
	for (int i = 0; i < NP; i++) {
		at[i] = g[i] < 0 ? (x[i] - hi[i]) / g[i] : g[i] > 0 ? (x[i] - lo[i]) / g[i] : INFINITY;
		d[i] = at[i] > 0 ? -g[i] : 0;
		z[i] = 0;
	}
	for (;;) {
		double s1 = 0, s2 = 0, next = INFINITY;
		int hit = -1;
		for (int i = 0; i < NP; i++) {
			s1 += d[i] * (g[i] + dot4(B[i], z));
			s2 += d[i] * dot4(B[i], d);
			if (d[i] != 0 && at[i] < next) { next = at[i]; hit = i; }
		}
		if (!(s2 > 0)) break;
		const double best = sc_max(-s1 / s2, 0);
		if (hit < 0 || best < next - t) { for (int i = 0; i < NP; i++) z[i] += best * d[i]; break; }
		for (int i = 0; i < NP; i++) z[i] += (next - t) * d[i];
		z[hit] = (d[hit] > 0 ? hi[hit] : lo[hit]) - x[hit];
		d[hit] = 0;
		t = next;
	}
	if (!curved) return;
	int loose[NP];
	for (int i = 0; i < NP; i++) loose[i] = d[i] != 0 || (g[i] == 0 && x[i] > lo[i] && x[i] < hi[i]);
	for (int i = 0; i < NP; i++) { // a parameter at its bound: a row of the identity
		r[i] = loose[i] ? -g[i] - dot4(B[i], z) : 0;
		for (int j = 0; j < NP; j++) S[i * NP + j] = loose[i] && loose[j] ? B[i][j] : i == j;
	}
	if (!sc_solve(S, r, NP)) return;
	for (int i = 0; i < NP; i++) {
		const double room = (r[i] > 0 ? hi[i] : lo[i]) - x[i] - z[i];
		y[i] = sc_min(sc_max(z[i] + r[i], lo[i] - x[i]), hi[i] - x[i]);
		if (fabs(r[i]) > fabs(room)) part = sc_min(part, room / r[i]);
	}
	const int uphill = dot4(y, g) > 0;
	for (int i = 0; i < NP; i++) z[i] = uphill ? z[i] + part * r[i] : y[i];
}

static void gp_fit(const gp *p, const double lo[NP], const double hi[NP], point *at) {
	double s[PAIRS][NP], y[PAIRS][NP];
	int n = 0;
	gp_grad(p, hi, at);
	for (int it = 0; it < 200; it++) {
		const point o = *at;
		double B[NP][NP], d[NP], most = 0, top = it ? 1e10 : 1;
		for (int i = 0; i < NP; i++) most = sc_max(most, fabs(sc_min(sc_max(o.x[i] - o.g[i], lo[i]), hi[i]) - o.x[i]));
		if (most <= 1e-5) return;
		const double scale = n ? dot4(y[n - 1], y[n - 1]) / dot4(s[n - 1], y[n - 1]) : 1;
		for (int i = 0; i < NP; i++) for (int j = 0; j < NP; j++) B[i][j] = i == j ? scale : 0;
		for (int k = 0; k < n; k++) {
			double Bs[NP];
			for (int i = 0; i < NP; i++) Bs[i] = dot4(B[i], s[k]);
			const double sBs = dot4(s[k], Bs), sy = dot4(s[k], y[k]);
			for (int i = 0; i < NP; i++) for (int j = 0; j < NP; j++) B[i][j] += y[k][i] * y[k][j] / sy - Bs[i] * Bs[j] / sBs;
		}
		model_step(B, n > 0, lo, hi, o.x, o.g, d);
		for (int i = 0; it && i < NP; i++) if (d[i] != 0) top = sc_min(top, ((d[i] > 0 ? hi[i] : lo[i]) - o.x[i]) / d[i]);
		const double t = line_search(p, lo, hi, &o, d, top, at);
		if (!(t > 0)) {
			*at = o;
			if (!n) return;
			n = 0; // once more along the gradient
			continue;
		}
		if (o.f - at->f <= 2.2e-9 * sc_max(sc_max(fabs(o.f), fabs(at->f)), 1)) return;
		double sn[NP], yn[NP];
		for (int i = 0; i < NP; i++) { sn[i] = t * d[i]; yn[i] = at->g[i] - o.g[i]; }
		if (!(dot4(sn, yn) > -DBL_EPSILON * t * dot4(o.g, d))) continue;
		if (n == PAIRS) {
			memmove(s, s + 1, sizeof(s) - sizeof(s[0]));
			memmove(y, y + 1, sizeof(y) - sizeof(y[0]));
			n--;
		}
		memcpy(s[n], sn, sizeof(sn));
		memcpy(y[n++], yn, sizeof(yn));
	}
}

int sc_gp_weights(const double *G, const double *bvals, const double *bvecs, int n, double h[4], double *W) {
	const size_t nn = (size_t)n * (size_t)n;
	double *buf = SC_NEW(double, 3 * nn);
	if (!buf) return 0;
	double *dot = buf, m = 0, v = 0;
	gp p = { G, bvals, dot, n, buf + nn, buf + 2 * nn };
	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++) {
			double c = 0, a = 0, b = 0;
			for (int k = 0; k < 3; k++) {
				const double x = bvecs[k * n + i], y = bvecs[k * n + j];
				c += x * y; a += x * x; b += y * y;
			}
			const int di = sqrt(a) > 1e-8, dj = sqrt(b) > 1e-8;
			dot[i * n + j] = di && dj ? sc_min(fabs(c) / sqrt(a * b), 1) : di || dj ? -1 : -2;
		}
	if (!(h[0] > 0)) {
		for (int i = 0; i < n; i++) m += bvals[i] / n;
		for (int i = 0; i < n; i++) v += (bvals[i] - m) * (bvals[i] - m) / n;
		const double spread = sc_max(sqrt(v), 1);
		const double lo[4] = { log(0.1), log(0.2 * spread), log(1e-3), -4 }, hi[4] = { log(2), log(5 * spread), 0, 4 };
		point at = { .x = { log(0.5), log(spread), log(0.05), 0 } };
		gp_fit(&p, lo, hi, &at);
		gp_params(at.x, h);
	}
	gp_kernel(&p, h, p.A);
	const int ok = sc_cholesky(p.A, n);
	if (ok) {
		// Rasmussen & Williams 5.12 about the mean of all volumes, then the mean
		// of the others: W = 1/n + (I - Kinv / diag - r / (n - 1)) (I - 1/n)
		sc_chol_inverse(p.A, n, p.inv);
		for (int i = 0; i < n; i++) {
			const double *Ki = p.inv + (size_t)i * (size_t)n;
			double sum = 0, row = 0;
			for (int j = 0; j < n; j++) sum += Ki[j];
			for (int j = 0; j < n; j++) {
				W[i * n + j] = (i == j ? 1 - sum / (Ki[i] * sc_max(n - 1, 1)) : 0) - Ki[j] / Ki[i];
				row += W[i * n + j];
			}
			for (int j = 0; j < n; j++) W[i * n + j] += (1 - row) / n;
		}
	}
	free(buf);
	return ok;
}

// ---------------------------------------------------------------- motion

#define RUN 64 // voxels of a line handled together

// Voxel enclosing x, clamped to the d samples, and the position in it. Two samples or more.
static inline int cell_of(double x, int d, float *w) {
	x = x > 0 ? x : 0;
	x = x < d - 1 ? x : d - 1;
	int i = (int)x; // non-negative: truncation is floor
	i = i < d - 2 ? i : d - 2;
	*w = (float)(x - i);
	return i;
}

// Position x + dx q of voxel q of a chunk, relative to base + lead * q so that single precision loses no digits.
typedef struct { v4f x, dx, lo, hi, top; int base, lead, inside; } track;

static track track_start(double x, double dx, int m, int d, int lead) {
	const double last = x + dx * (m + 2), least = sc_min(x, last); // groups of four may pass the end of the line
	const int end = d > 1 ? d - 2 : 0, base = (int)sc_min(sc_max(least, 0), end);
	return (track){ v4_set((float)(x - base)), v4_set((float)(dx - lead)), v4_set((float)-base), v4_set((float)(d - 1 - base)),
	                v4_set((float)(end - base)), base, lead, least > 1e-3 && sc_max(x, last) < d - 1 - 1e-3 }; // rounding to float must not leave the grid
}
// Cells, relative to base + lead * q, and weights of four voxels. shift: added to the position.
static inline v4f track_clamped(const track *t, v4f q, v4f shift, v4i *c) {
	const v4f run = t->lead ? q : v4_set(0);
	const v4f x = v4_clamp(v4_fma(t->x, t->dx, q) + shift, t->lo - run, t->hi - run);
	v4i i = v4_floor(x);
	i += (v4i)(v4_float(i) > t->top - run); // on the last sample: the end of the cell before
	*c = i;
	return x - v4_float(i);
}
static inline v4f track_cells(const track *t, v4f q, v4i *c) {
	if (!t->inside) return track_clamped(t, q, v4_set(0), c);
	const v4f x = v4_fma(t->x, t->dx, q);
	*c = v4_floor(x);
	return x - v4_float(*c);
}

typedef struct { const double *g2w, *w2g, *A, *q, *e, *c; } rigid_map;

// World offsets from the center before and after the motion, and where the voxel lands.
static void rigid_at(const rigid_map *m, int i, int j, int k, double r0[3], double rp[3], double v[3]) {
	const double *g2w = m->g2w, *w2g = m->w2g, *A = m->A;
	double x[3], xp[3], t = 0;
	for (int a = 0; a < 3; a++) {
		x[a] = g2w[4 * a] * i + g2w[4 * a + 1] * j + g2w[4 * a + 2] * k + g2w[4 * a + 3];
		r0[a] = x[a] - m->c[a];
		t += r0[a] * m->q[a];
	}
	for (int a = 0; a < 3; a++) x[a] += t * m->e[a];
	for (int a = 0; a < 3; a++) {
		xp[a] = A[4 * a] * x[0] + A[4 * a + 1] * x[1] + A[4 * a + 2] * x[2] + A[4 * a + 3];
		rp[a] = xp[a] - m->c[a];
	}
	for (int a = 0; a < 3; a++) v[a] = w2g[4 * a] * xp[0] + w2g[4 * a + 1] * xp[1] + w2g[4 * a + 2] * xp[2] + w2g[4 * a + 3];
}

typedef struct { int i, j, n; } rigid_line; // a line with n voxels above the threshold

#define NJ 11 // Jacobian of nine parameters, moved image, fixed image

// One Gauss-Newton step: rotation, translation, and a displacement along PE
// that is linear in position; the intensity scale is fitted alongside.
static void rigid_equations(const float *mov, const float *fix, const int d[3], const rigid_line *lines, int nlines, const float *active,
                            const rigid_map *map, double N[81], double rhs[9]) {
	const double *w2g = map->w2g, *A = map->A, *q = map->q, *e = map->e;
	const float jac = (float)(1 + q[0] * e[0] + q[1] * e[1] + q[2] * e[2]), ef[3] = { (float)e[0], (float)e[1], (float)e[2] };
	const size_t s1 = (size_t)d[2], s0 = (size_t)d[1] * s1;
	const size_t up0 = d[0] > 1 ? 4 * s0 : 0, up1 = d[1] > 1 ? 4 * s1 : 0, up2 = d[2] > 1 ? 4 : 0;
	const v4i n0 = { (int)s0, (int)s0, (int)s0, (int)s0 }, n1 = { d[2], d[2], d[2], d[2] };
	float Re[3], W[9];
	double S[NJ + 1][NJ + 1] = { { 0 } };
	for (int a = 0; a < 3; a++) {
		Re[a] = (float)(A[4 * a] * e[0] + A[4 * a + 1] * e[1] + A[4 * a + 2] * e[2]);
		for (int b = 0; b < 3; b++) W[3 * a + b] = (float)w2g[4 * a + b]; // voxel to world gradient
	}
	for (int l = 0; l < nlines; active += lines[l++].n) {
		const int i = lines[l].i, j = lines[l].j;
		const float *row = fix + ((size_t)i * (size_t)d[1] + (size_t)j) * s1;
		// all positions are linear in k
		double r0[3], rp[3], v[3], end[3][3], dv[3];
		float p[12];
		const double per = 1.0 / (d[2] > 1 ? d[2] - 1 : 1);
		rigid_at(map, i, j, 0, r0, rp, v);
		rigid_at(map, i, j, d[2] - 1, end[0], end[1], end[2]);
		for (int a = 0; a < 3; a++) {
			dv[a] = (end[2][a] - v[a]) * per;
			p[a] = (float)r0[a]; p[3 + a] = (float)((end[0][a] - r0[a]) * per);
			p[6 + a] = (float)rp[a]; p[9 + a] = (float)((end[1][a] - rp[a]) * per);
		}
		double k0 = 0, k1 = d[2] - 1; // between them voxels land well inside the volume
		for (int a = 0; a < 3; a++) {
			const double x0 = (1e-6 - v[a]) / dv[a], x1 = (d[a] - 1 - 1e-6 - v[a]) / dv[a];
			if (fabs(dv[a]) > 1e-9) { k0 = sc_max(k0, sc_min(x0, x1) + 1e-6); k1 = sc_min(k1, sc_max(x0, x1) - 1e-6); }
			else if (v[a] < 1e-6 || v[a] > d[a] - 1 - 1e-6) k1 = -1;
		}
		track at_x[3];
		for (int a = 0; a < 3; a++) at_x[a] = track_start(v[a], dv[a], d[2], d[a], a == 2);
		const float *corner = mov + 4 * ((size_t)at_x[0].base * s0 + (size_t)at_x[1].base * s1 + (size_t)at_x[2].base);
		const float *near[4] = { corner, corner + up1, corner + up0, corner + up0 + up1 };
		for (int from = 0; from < lines[l].n; from += RUN) {
			float at[RUN], M[RUN][4], J[NJ + 1][RUN];
			int m = 0;
			for (int n = from; n < lines[l].n && n < from + RUN; n++) {
				const int k = (int)active[n];
				if (k < k0 || k > k1) {
					// The last bit decides which voxels on the border count: only the full expression will do.
					double r[3], x[3];
					rigid_at(map, i, j, k, r, r, x);
					if (x[0] < 0 || x[0] > d[0] - 1 || x[1] < 0 || x[1] > d[1] - 1 || x[2] < 0 || x[2] > d[2] - 1) continue;
				}
				J[10][m] = row[k];
				at[m++] = (float)k;
			}
			if (!m) continue;
			const int voxels = m;
			for (; m % 4; m++) { at[m] = at[m - 1]; J[10][m] = 0; }
			for (int n = 0; n < m; n += 4) {
				const v4f run = v4_load(at + n), one = v4_set(1);
				v4i c0, c1, c2;
				const v4f wx = track_cells(&at_x[0], run, &c0), wy = track_cells(&at_x[1], run, &c1), wz = track_cells(&at_x[2], run, &c2);
				const v4f xy = wx * wy, w[4] = { one - wx - wy + xy, wy - xy, wx - xy, xy };
				const v4i cell = c0 * n0 + c1 * n1 + c2 + __builtin_convertvector(run, v4i);
				v4f lo[4], hi[4];
				for (int r = 0; r < 4; r++) { hi[r] = w[r] * wz; lo[r] = w[r] - hi[r]; }
				for (int h = 0; h < 4; h++) {
					v4f o = v4_set(0);
					for (int r = 0; r < 4; r++) {
						const float *f = near[r] + 4 * (ptrdiff_t)cell[h];
						o = v4_fma(v4_fma(o, v4_load(f), v4_set(lo[r][h])), v4_load(f + up2), v4_set(hi[r][h]));
					}
					v4_store(M[n + h], o);
				}
			}
			for (int n = voxels; n < m; n++) memset(M[n], 0, sizeof(M[n]));
			for (int n = 0; n < m; n++) {
				const float t = at[n], u = M[n][0], g0 = M[n][1], g1 = M[n][2], g2 = M[n][3];
				const float a0 = p[0] + p[3] * t, a1 = p[1] + p[4] * t, a2 = p[2] + p[5] * t;
				const float b0 = p[6] + p[9] * t, b1 = p[7] + p[10] * t, b2 = p[8] + p[11] * t;
				const float x = jac * (g0 * W[0] + g1 * W[3] + g2 * W[6]);
				const float y = jac * (g0 * W[1] + g1 * W[4] + g2 * W[7]);
				const float z = jac * (g0 * W[2] + g1 * W[5] + g2 * W[8]);
				const float gd = x * Re[0] + y * Re[1] + z * Re[2];
				J[0][n] = b1 * z - b2 * y;
				J[1][n] = b2 * x - b0 * z;
				J[2][n] = b0 * y - b1 * x;
				J[3][n] = x;
				J[4][n] = y;
				J[5][n] = z;
				J[6][n] = gd * a0 + u * ef[0];
				J[7][n] = gd * a1 + u * ef[1];
				J[8][n] = gd * a2 + u * ef[2];
				J[9][n] = jac * u;
				J[11][n] = 0;
			}
			// blocks of 2 x 4 pairs stay in registers; the last ones hold a few that are not needed
			for (int a = 0; a < NJ - 1; a += 2)
				for (int b = a & ~3; b < NJ; b += 4) {
					v4f p0[4] = { { 0 } }, p1[4] = { { 0 } };
					for (int n = 0; n < m; n += 4) {
						const v4f y0 = v4_load(&J[a][n]), y1 = v4_load(&J[a + 1][n]);
						for (int h = 0; h < 4; h++) {
							const v4f z = v4_load(&J[b + h][n]);
							p0[h] = v4_fma(p0[h], y0, z);
							p1[h] = v4_fma(p1[h], y1, z);
						}
					}
					for (int h = 0; h < 4; h++) { S[a][b + h] += v4_sum(p0[h]); S[a + 1][b + h] += v4_sum(p1[h]); }
				}
		}
	}
	const double scale = S[9][9] > 0 ? S[9][10] / S[9][9] : 1;
	for (int a = 0; a < 9; a++) {
		rhs[a] = scale * (S[a][10] - scale * S[a][9]);
		for (int b = a; b < 9; b++) N[9 * b + a] = N[9 * a + b] = S[a][b] * scale * scale;
	}
}

static void identity(double A[16]) { for (int i = 0; i < 16; i++) A[i] = i % 5 == 0; }
static double norm3(const double *v) { return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// World transform with moving(A x) ~ fixed(x). d, affine: the volumes' grid,
// PE last. Returns 0 if memory ran out, and the identity if nothing can be fitted.
int sc_fit_motion(const sc_geom *g, const float *moving, const float *fixed, const int d[3], const double affine[16], double A[16]) {
	static const struct { double sigma; int step; } levels[2] = { { 1.5, 2 }, { 0, 1 } };
	const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2], st[3] = { (size_t)d[1] * (size_t)d[2], (size_t)d[2], 1 };
	double w2g[16], c[3], e[3], shear[3] = { 0, 0, 0 };
	float *buf = SC_NEW(float, 7 * nv);
	rigid_line *lines = SC_NEW(rigid_line, st[0] / st[1] * (size_t)d[0]);
	if (!buf || !lines) { free(buf); free(lines); return 0; }
	float *m = buf, *fix = m + nv, *tmp = fix + nv, *mov = tmp + nv;
	identity(A);
	int ok = sc_inv4(affine, w2g);
	for (int a = 0; a < 3; a++) {
		c[a] = affine[4 * a] * (d[0] - 1) / 2.0 + affine[4 * a + 1] * (d[1] - 1) / 2.0 + affine[4 * a + 2] * (d[2] - 1) / 2.0 + affine[4 * a + 3];
		e[a] = affine[4 * a + 2];
	}
	const double len = norm3(e);
	for (int a = 0; a < 3; a++) e[a] /= len;
	const rigid_map map = { affine, w2g, A, shear, e, c };
	for (int l = 0; ok && l < 2; l++) {
		const double sig[3] = { levels[l].sigma, levels[l].sigma, levels[l].sigma };
		const int step = levels[l].step;
		const float *ms = moving, *fs = fixed;
		if (levels[l].sigma > 0) {
			if (!sc_gauss_into_f(moving, m, tmp, d, sig, g->pos, SC_REFLECT, NULL) ||
			    !sc_gauss_into_f(fixed, fix, tmp, d, sig, g->pos, SC_REFLECT, NULL)) { free(buf); free(lines); return 0; }
			ms = m; fs = fix;
		}
		float top = -INFINITY;
		for (int i = 0; i < d[0]; i++)
			for (int j = 0; j < d[1]; j++) { // the image and its gradient, one-sided at the edges
				const size_t at = (size_t)i * st[0] + (size_t)j * st[1];
				const float *v = ms + at, *f = fs + at;
				const size_t u0 = i < d[0] - 1 ? st[0] : 0, n0 = i ? st[0] : 0, u1 = j < d[1] - 1 ? st[1] : 0, n1 = j ? st[1] : 0;
				const float h0 = u0 && n0 ? 0.5f : 1, h1 = u1 && n1 ? 0.5f : 1;
				float *restrict o = mov + 4 * at;
				for (int k = 0; k < d[2]; k++) {
					const int up = k < d[2] - 1, dn = k > 0;
					o[4 * k] = v[k];
					o[4 * k + 1] = (v[(size_t)k + u0] - (v - n0)[k]) * h0;
					o[4 * k + 2] = (v[(size_t)k + u1] - (v - n1)[k]) * h1;
					o[4 * k + 3] = (v[k + up] - v[k - dn]) * (up && dn ? 0.5f : 1);
				}
				if (i % step == 0 && j % step == 0) for (int k = 0; k < d[2]; k += step) top = f[k] > top ? f[k] : top;
			}
		const double thr = 0.05 * (double)top;
		float *active = tmp; // positions along their lines
		int nlines = 0;
		for (int i = 0; i < d[0]; i += step)
			for (int j = 0; j < d[1]; j += step) {
				const float *f = fs + (size_t)i * st[0] + (size_t)j * st[1];
				int n = 0;
				for (int k = 0; k < d[2]; k += step) { active[n] = (float)k; n += (double)f[k] > thr; }
				active += n;
				if (n) lines[nlines++] = (rigid_line){ i, j, n };
			}
		for (int it = 0; it < 20; it++) {
			double N[81], x[9], R[9], S[16] = { 0 };
			rigid_equations(mov, fs, d, lines, nlines, tmp, &map, N, x);
			for (int a = 0; a < 9; a++) N[10 * a] *= 1 + 1e-6;
			if (!(ok = sc_solve(N, x, 9))) break;
			sc_rotation(x, R, NULL);
			for (int a = 0; a < 3; a++) {
				for (int b = 0; b < 3; b++) S[4 * a + b] = R[3 * a + b];
				S[4 * a + 3] = c[a] - (R[3 * a] * c[0] + R[3 * a + 1] * c[1] + R[3 * a + 2] * c[2]) + x[3 + a];
			}
			S[15] = 1;
			sc_mul4(S, A, A);
			for (int a = 0; a < 3; a++) shear[a] += x[6 + a];
			if ((norm3(x) + norm3(x + 6)) * 60 + norm3(x + 3) < 1e-3) break;
		}
	}
	free(buf);
	free(lines);
	if (!ok) identity(A);
	return 1;
}

// ---------------------------------------------------------------- eddy field

static inline double eddy_x(const int d[3], int pos, int i) { return (i - d[pos] / 2.0) / (d[pos] / 2.0); }

// Coefficients of the PE displacement that brings acq onto pred: three
// Gauss-Newton steps over the voxels above 5% of the prediction's maximum.
// Returns 0 if memory ran out.
int sc_fit_eddy(const sc_geom *g, const float *acq, const float *pred, double coef[4]) {
	const int *d = g->d, n = d[2];
	const size_t m = (size_t)n + 1;
	float top = 0;
	size_t count = 0, nused = 0;
	memset(coef, 0, K * sizeof(double));
	v4f most = { 0 };
	for (size_t i = 0; i + 4 <= g->nv; i += 4) { const v4f v = v4_load(pred + i); most = v4_pick(v > most, v, most); }
	for (int i = 0; i < 4; i++) top = most[i] > top ? most[i] : top;
	for (size_t i = g->nv & ~(size_t)3; i < g->nv; i++) top = pred[i] > top ? pred[i] : top;
	const float thr = (float)(0.05 * (double)top);
	size_t *used = SC_NEW(size_t, g->nline);
	if (!used) return 0;
	for (size_t i = 0; i < g->nline; i++) {
		int c = 0;
		for (int k = 0; k < n; k++) c += pred[i * (size_t)n + (size_t)k] > thr;
		if (c) used[nused++] = i;
		count += (size_t)c;
	}
	if (count < K + 1) { free(used); return 1; }
	// One line of: samples, where the edges land (cell relative to the edge, and fraction), warped image, basis
	const size_t pad = m + 5;
	float *line = SC_NEW(float, 4 * pad);
	int *cell = SC_NEW(int, pad);
	if (!line || !cell) { free(used); free(line); free(cell); return 0; }
	float *in = line, *frac = in + pad, *warped = frac + pad + 1, *b3 = warped + pad - 1;
	const double inv_h2 = 1.0 / (d[2] / 2.0);
	for (int k = 0; k < n + 3; k++) b3[k] = (float)(-1.0 + k * inv_h2);
	const v4f vthr = v4_set(thr), half = v4_set(0.5f);
	for (int it = 0; it < 3; it++) {
		double N[K * K] = { 0 }, rhs[K] = { 0 }, dc[K];
		const double step2 = coef[3] * inv_h2;
		for (size_t l = 0; l < nused; l++) {
			const size_t i = used[l];
			const float *p = pred + i * (size_t)n, *raw = acq + i * (size_t)n;
			const double basis[3] = { 1, eddy_x(d, 0, (int)(i / (size_t)d[1])), eddy_x(d, 1, (int)(i % (size_t)d[1])) };
			float *samples = it ? in : warped;
			for (int k = 0; k < n; k++) samples[k] = raw[k] > 0 ? raw[k] : 0;
			if (it) { // the first step has zero displacement
				const double base = coef[0] + coef[1] * basis[1] + coef[2] * basis[2] - coef[3];
				// Displaced edges, counted from 0: e plus the mean displacement of the two voxels; the end
				// edges copy their neighbor. In single precision relative to e.
				const v4f v0 = v4_set((float)(base - 0.5 * step2)), v1 = v4_set((float)step2), lo = v4_set(0), hi = v4_set((float)n);
				for (int e = 0; e <= n; e += 4) {
					const v4f at = v4_set((float)e) + (v4f){ 0, 1, 2, 3 }, near = n > 2 ? v4_clamp(at, v4_set(1), v4_set((float)(n - 1))) : at * v4_set(0.5f) + v4_set(0.5f);
					const v4f x = v4_clamp(v4_fma(v0, v1, near), lo - at, hi - at);
					v4i c = v4_floor(x);
					c += (v4i)(v4_float(c) > v4_set((float)(n - 1)) - at);
					memcpy(cell + e, &c, sizeof(c));
					v4_store(frac + e, x - v4_float(c));
				}
				// Each voxel holds what lies between its edges. Taken from the samples there, not as a difference of
				// cumulative sums: their rounding looks like contrast where the image is flat.
				for (int k = 0; k < n; k += 4) {
					const int *c = cell + k;
					if (k + 4 <= n && c[0] == c[1] && c[0] == c[2] && c[0] == c[3] && c[0] == c[4]) {
						const float *v = in + k + c[0];
						v4_store(warped + k, v4_abs(v4_fma(v4_load(v) * (v4_set(1) - v4_load(frac + k)), v4_load(v + 1), v4_load(frac + k + 1))));
					} else
						for (int h = k; h < k + 4 && h < n; h++) {
							const int from = h + cell[h], to = h + 1 + cell[h + 1];
							float sum = in[from] * (1 - frac[h]) + in[to] * frac[h + 1];
							for (int q = from + 1; q < to; q++) sum += in[q];
							for (int q = to; q <= from; q++) sum -= in[q];
							warped[h] = fabsf(sum);
						}
				}
			}
			// one-sided differences at the ends: twice the step, since the loop halves it
			warped[-1] = 2 * warped[0] - warped[1];
			warped[n] = 2 * warped[n - 1] - warped[n - 2];
			v4f gg = { 0 }, gb = { 0 }, gbb = { 0 }, gr = { 0 }, grb = { 0 };
			for (int k = 0; k < n; k += 4) {
				float tail[4][4] = { { 0 } };
				const float *pk = p + k, *up = warped + k + 1, *dn = warped + k - 1, *wk = warped + k;
				if (k + 4 > n) {
					const size_t left = (size_t)(n - k) * sizeof(float);
					memcpy(tail[0], pk, left); memcpy(tail[1], up, left); memcpy(tail[2], dn, left); memcpy(tail[3], wk, left);
					for (int q = n - k; q < 4; q++) tail[0][q] = -INFINITY; // below the threshold
					pk = tail[0]; up = tail[1]; dn = tail[2]; wk = tail[3];
				}
				const v4f pv = v4_load(pk), b = v4_load(b3 + k);
				v4f gv = (v4_load(up) - v4_load(dn)) * half, res = pv - v4_load(wk);
				gv = v4_and(pv > vthr, gv);
				res = v4_and(pv > vthr, res);
				const v4f g2 = gv * gv, g2b = g2 * b, g1 = gv * res;
				gg += g2; gb += g2b; gbb = v4_fma(gbb, g2b, b);
				gr += g1; grb = v4_fma(grb, g1, b);
			}
			const double s0 = v4_sum(gg), s1 = v4_sum(gb), r0 = v4_sum(gr);
			for (int a = 0; a < 3; a++) {
				rhs[a] += basis[a] * r0;
				for (int b = a; b < 3; b++) N[K * a + b] += basis[a] * basis[b] * s0;
				N[K * a + 3] += basis[a] * s1;
			}
			rhs[3] += v4_sum(grb);
			N[15] += v4_sum(gbb);
		}
		for (int a = 0; a < K; a++) for (int b = 0; b < a; b++) N[K * a + b] = N[K * b + a];
		sc_lstsq_sym(N, rhs, K, dc);
		if (!isfinite(dc[0] + dc[1] + dc[2] + dc[3])) break;
		for (int a = 0; a < K; a++) coef[a] += dc[a];
	}
	free(used);
	free(line);
	free(cell);
	return 1;
}

// ---------------------------------------------------------------- one interpolation

// out(x) = raw(x1 + field(x1)) |1 + field'(x1)| |1 + eddy'|, x1 = M (x + eddy(x));
// displacements along PE, M in PE-last voxels. fg: the field, then its gradient,
// or NULL. lines: skip those where this is 0, or NULL.
void sc_joint_resample(const sc_geom *g, const float *raw, const float *fg, const double M[16], const double coef[4], const unsigned char *lines, float *out) {
	const int *d = g->d, d0 = d[0], d1 = d[1], d2 = d[2];
	const size_t s1 = (size_t)d2, s0 = (size_t)d1 * s1, side[4] = { 0, s1, s0, s0 + s1 };
	const double kz = 1 + coef[3] / (d2 / 2.0);
	const v4f jac = v4_set((float)fabs(kz)), one = v4_set(1), none = v4_set(0);
	int moves = 0;
	for (int i = 0; i < 12; i++) moves |= M[i] != (i % 5 == 0);
	for (int i = 0; i < K; i++) moves |= coef[i] != 0;
	for (int i = 0; i < d0; i++)
		for (int j = 0; j < d1; j++) {
			const size_t l = ((size_t)i * (size_t)d1 + (size_t)j) * s1;
			if (lines && !lines[l / s1]) continue;
			if (!moves) {
				if (!fg) { memcpy(out + l, raw + l, s1 * sizeof(float)); continue; }
				const float *v = raw + l, *f = fg + l, *df = f + g->nv;
				for (int k = 0; k < d2; k++) {
					float w;
					const int c = cell_of(k + (double)f[k], d2, &w);
					out[l + (size_t)k] = (v[c] + (v[c + 1] - v[c]) * w) * fabsf(1 + df[k]);
				}
				continue;
			}
			const double e0 = coef[0] + coef[1] * eddy_x(d, 0, i) + coef[2] * eddy_x(d, 1, j) - coef[3];
			double x[3];
			for (int a = 0; a < 3; a++) x[a] = M[4 * a] * i + M[4 * a + 1] * j + M[4 * a + 2] * e0 + M[4 * a + 3];
			for (int k0 = 0; k0 < d2; k0 += RUN) {
				track t[3];
				for (int a = 0; a < 3; a++) t[a] = track_start(x[a] + M[4 * a + 2] * kz * k0, M[4 * a + 2] * kz, d2 - k0 < RUN ? d2 - k0 : RUN, d[a], a == 2);
				// the four lines around the chunk's first voxel; cells are relative to it
				const size_t corner = (size_t)t[0].base * s0 + (size_t)t[1].base * s1 + (size_t)t[2].base;
				const float *near[4], *fnear[4];
				for (int r = 0; r < 4; r++) { near[r] = raw + corner + side[r]; fnear[r] = fg ? fg + corner + side[r] : NULL; }
				const v4i n0 = { (int)s0, (int)s0, (int)s0, (int)s0 }, n1 = { d2, d2, d2, d2 };
				for (int q = 0; q < RUN && k0 + q < d2; q += 4) {
					const v4i ahead = (v4i){ q, q, q, q } + (v4i){ 0, 1, 2, 3 };
					const v4f at = v4_float(ahead);
					v4i c0, c1, c2;
					const v4f wx = track_cells(&t[0], at, &c0), wy = track_cells(&t[1], at, &c1);
					const v4f xy = wx * wy, w[4] = { one - wx - wy + xy, wy - xy, wx - xy, xy };
					const v4i in = c0 * n0 + c1 * n1 + ahead;
					v4f shift = none, scale = jac;
					if (fg) {
						const v4f wz = track_cells(&t[2], at, &c2);
						const v4i cell = in + c2;
						const ptrdiff_t first = cell[0];
						v4f v[4] = { none, none, none, none }; // field at both ends of the cell, gradient at both ends
						if (cell[1] == first + 1 && cell[2] == first + 2 && cell[3] == first + 3) { // the usual case: neighbors along the line
							for (int r = 0; r < 4; r++) {
								const float *f = fnear[r] + first, *df = f + g->nv;
								v[0] = v4_fma(v[0], w[r], v4_load(f)); v[1] = v4_fma(v[1], w[r], v4_load(f + 1));
								v[2] = v4_fma(v[2], w[r], v4_load(df)); v[3] = v4_fma(v[3], w[r], v4_load(df + 1));
							}
						} else
							for (int h = 0; h < 4; h++)
								for (int r = 0; r < 4; r++) {
									const float *f = fnear[r] + (h & 1) + (h > 1 ? g->nv : 0);
									v[h] = v4_fma(v[h], w[r], (v4f){ f[cell[0]], f[cell[1]], f[cell[2]], f[cell[3]] });
								}
						shift = v4_lerp(v[0], v[1], wz);
						scale = jac * v4_abs(one + v4_lerp(v[2], v[3], wz));
					}
					const v4f wz = track_clamped(&t[2], at, shift, &c2);
					const v4i cell = in + c2;
					int64_t to[2]; // two 64-bit moves instead of four of 32
					memcpy(to, &cell, sizeof(to));
					const ptrdiff_t p0 = (int32_t)to[0], p1 = to[0] >> 32, p2 = (int32_t)to[1], p3 = to[1] >> 32;
					v4f a = none, b = none;
					for (int r = 0; r < 4; r++) {
						const float *v = near[r];
						const v4f x01 = v4_pairs(v + p0, v + p1), x23 = v4_pairs(v + p2, v + p3);
						a = v4_fma(a, w[r], V4_SHUFFLE(x01, x23, 0, 2, 4, 6));
						b = v4_fma(b, w[r], V4_SHUFFLE(x01, x23, 1, 3, 5, 7));
					}
					const v4f o = v4_lerp(a, b, wz) * scale;
					const int left = d2 - k0 - q;
					if (left >= 4) v4_store(out + l + k0 + q, o);
					else memcpy(out + l + k0 + q, &o, (size_t)left * sizeof(float));
				}
			}
		}
}

// ---------------------------------------------------------------- the series

typedef struct {
	const sc_geom *g;
	const sc_series *in;
	const float *fg;
	const double *bvals;
	double affine[16], inverse[16], coarse[16], pre[16]; // coarse: PE-last voxels of the half grid to world
	int hd[3], lone_b0;
	size_t nh, nm;
	const int *where;  // masked voxels in PE-last order
	const unsigned char *lines; // that hold masked voxels
	float *out, *Wt, *half;
	double *W, *rot, *motion, *mean;
	int first, last, *fail;
} eddy;

// Rotation of a b-vector: transpose of the rotation of the volume, in the
// frame of .bvec files (first component negated for positive determinants).
static void bvec_rotation(const eddy *e, const double A[16], double R[9]) {
	const double *a = e->affine;
	double size[3], S[9], P[9];
	for (int i = 0; i < 3; i++) size[i] = sqrt(a[i] * a[i] + a[4 + i] * a[4 + i] + a[8 + i] * a[8 + i]);
	for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) S[3 * i + j] = A[4 * i + j] * size[i] / size[j];
	if (!sc_polar3(S, P)) memcpy(P, (double[9]){ 1, 0, 0, 0, 1, 0, 0, 0, 1 }, sizeof(P));
#define DET3(m, w) (m[0] * (m[w + 1] * m[2 * w + 2] - m[w + 2] * m[2 * w + 1]) - m[1] * (m[w] * m[2 * w + 2] - m[w + 2] * m[2 * w]) \
                  + m[2] * (m[w] * m[2 * w + 1] - m[w + 1] * m[2 * w]))
	if (DET3(P, 3) < 0) for (int i = 0; i < 3; i++) P[3 * i] = -P[3 * i];
	const int flip = DET3(a, 4) > 0;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) R[3 * i + j] = P[3 * j + i] * (flip && (i == 0) != (j == 0) ? -1 : 1);
}

// First pass: susceptibility only. Its half-resolution copy is what the
// registration moves in every round. Later: motion and eddy field as well.
static void volume_task(size_t i0, size_t i1, void *arg, void *wsv) {
	const eddy *e = (const eddy *)arg;
	const sc_geom *g = e->g;
	static const double none[4] = { 0, 0, 0, 0 }, one[3] = { 1, 1, 1 };
	float *raw = (float *)wsv, *fit = raw + g->nv, *hp = fit + g->nv;
	for (size_t v = i0; v < i1; v++) {
		double A[16], M[16], coef[4] = { 0, 0, 0, 0 };
		const int b0 = e->bvals[v] <= 50;
		// Keep intermediate volumes in PE-last order through prediction.
		float *pred = e->out + v * g->nv, *cor = e->last ? fit : pred;
		sc_load_f(e->in, (int)v, g, raw);
		memcpy(A, e->pre, sizeof(A));
		if (e->first) {
			for (size_t i = 0; i < g->nv; i++) if (!isfinite(raw[i])) { e->fail[v] = SC_ERR_DATA; return; }
			sc_pos_affine(g, A, one, one, M);
			sc_joint_resample(g, raw, e->fg, M, none, NULL, cor);
			if (!sc_half_f(cor, g->d, e->half + v * e->nh)) { e->fail[v] = 1; return; }
			continue;
		}
		if (!(b0 && e->lone_b0)) {
			double T[16];
			if (!sc_half_f(pred, g->d, hp) || !sc_fit_motion(g, e->half + v * e->nh, hp, e->hd, e->coarse, T)) { e->fail[v] = 1; return; }
			sc_mul4(e->inverse, T, T);
			sc_mul4(T, e->affine, T);
			sc_mul4(e->pre, T, A);
		}
		sc_pos_affine(g, A, one, one, M);
		// the eddy fit and the next round read only the mask
		if (!b0) {
			sc_joint_resample(g, raw, e->fg, M, none, e->lines, fit);
			if (!sc_fit_eddy(g, fit, pred, coef)) { e->fail[v] = 1; return; }
		}
		sc_joint_resample(g, raw, e->fg, M, coef, e->last ? NULL : e->lines, cor);
		if (e->last) sc_store_f(g, cor, e->out + v * g->nv);
		double sum = 0;
		if (!b0) {
			const int n2 = g->d[2];
			const double b = coef[3] / (n2 / 2.0), half_nn = (double)n2 * (n2 - 1) * 0.5;
			for (int i = 0; i < g->d[0]; i++) {
				const double ci = coef[0] + coef[1] * eddy_x(g->d, 0, i) - coef[3];
				for (int j = 0; j < g->d[1]; j++) {
					const double a = ci + coef[2] * eddy_x(g->d, 1, j), v1 = a + b * (n2 - 1);
					if ((a >= 0 && v1 >= 0) || (a <= 0 && v1 <= 0) || b == 0) {
						sum += fabs(n2 * a + b * half_nn);
					} else {
						const int m = (int)floor(-a / b);
						const int n_lo = m + 1, n_hi = n2 - n_lo;
						sum += fabs(n_lo * a + b * ((double)m * n_lo * 0.5))
						     + fabs(n_hi * a + b * ((double)(n_lo + n2 - 1) * n_hi * 0.5));
					}
				}
			}
		}
		e->mean[v] = sum / (double)g->nv;
		memcpy(e->motion + 16 * v, A, sizeof(A));
		bvec_rotation(e, A, e->rot + 9 * v);
	}
}

#define BLOCK 256
static void predict_task(size_t i0, size_t i1, void *arg, void *ws) {
	const eddy *e = (const eddy *)arg;
	const size_t n = (size_t)e->in->nt;
	float *S = (float *)ws, *Y = S + n * BLOCK;
	for (size_t b = i0; b < i1; b++) {
		const size_t at = b * BLOCK, m = e->nm - at < BLOCK ? e->nm - at : BLOCK;
		const int *idx = e->where + at;
		for (size_t v = 0; v < n; v++) {
			const float *o = e->out + v * e->g->nv;
			float *sv = S + v * BLOCK;
			for (size_t q = 0; q < m; q++) sv[q] = o[idx[q]];
			if (m < BLOCK) memset(sv + m, 0, (BLOCK - m) * sizeof(float));
		}
		gemm_f32(e->Wt, S, Y, n, BLOCK, n);
		// The sorted mask partitions each volume into disjoint output intervals.
		const size_t first = at ? (size_t)idx[0] : 0;
		const size_t end = at + m < e->nm ? (size_t)idx[m] : e->g->nv;
		for (size_t v = 0; v < n; v++) {
			float *o = e->out + v * e->g->nv;
			memset(o + first, 0, (end - first) * sizeof(float));
			for (size_t q = 0; q < m; q++) o[idx[q]] = Y[v * BLOCK + q];
		}
	}
}

typedef struct { const float *Wt, *S; float *Y; size_t n, nm; } gp_pred_ctx;
static void gp_pred_task(size_t i0, size_t i1, void *arg, void *ws) {
	const gp_pred_ctx *c = (const gp_pred_ctx *)arg;
	const size_t n = c->n;
	float *S = (float *)ws, *Y = S + n * BLOCK;
	for (size_t b = i0; b < i1; b++) {
		const size_t at = b * BLOCK, m = c->nm - at < BLOCK ? c->nm - at : BLOCK;
		for (size_t v = 0; v < n; v++) {
			float *sv = S + v * BLOCK;
			memcpy(sv, c->S + v * c->nm + at, m * sizeof(float));
			if (m < BLOCK) memset(sv + m, 0, (BLOCK - m) * sizeof(float));
		}
		gemm_f32(c->Wt, S, Y, n, BLOCK, n);
		for (size_t v = 0; v < n; v++) memcpy(c->Y + v * c->nm + at, Y + v * BLOCK, m * sizeof(float));
	}
}

int sc_gp_predict(const double *W, const float *S, int n, size_t nm, sc_pool *p, float *Y) {
	if (n < 1 || nm == 0) return 1;
	const size_t N = (size_t)n;
	float *Wt = SC_NEW(float, N * N);
	if (!Wt) return 0;
	for (size_t v = 0; v < N; v++) for (size_t w = 0; w < N; w++) Wt[w * N + v] = (float)W[v * N + w];
	gp_pred_ctx c = { Wt, S, Y, N, nm };
	const int ok = sc_parallel(p, (nm + BLOCK - 1) / BLOCK, gp_pred_task, &c, sizeof(float) * 2 * N * BLOCK);
	free(Wt);
	return ok;
}

// Covariance of the volumes over an evenly drawn random sample of the masked voxels.
static void sample_covariance(const eddy *e, double *t, double *G) {
	const int n = e->in->nt;
	const size_t want = e->nm < SAMPLE ? e->nm : SAMPLE;
	uint64_t s = 1;
	size_t left = want;
	memset(G, 0, sizeof(double) * (size_t)n * (size_t)n);
	for (size_t i = 0; i < e->nm && left; i++) {
		s = s * 6364136223846793005u + 1442695040888963407u;
		if ((double)(s >> 11) * 0x1p-53 * (double)(e->nm - i) >= (double)left) continue;
		left--;
		double m = 0;
		for (int v = 0; v < n; v++) { t[v] = (double)e->out[(size_t)v * e->g->nv + (size_t)e->where[i]]; m += t[v] / n; }
		for (int v = 0; v < n; v++) t[v] -= m;
		for (int v = 0; v < n; v++) for (int w = 0; w <= v; w++) G[v * n + w] += t[v] * t[w] / (double)want;
	}
	for (int v = 0; v < n; v++) for (int w = 0; w < v; w++) G[w * n + v] = G[v * n + w];
}

sc_status sc_eddy_series(const sc_geom *g, const sc_series *in, const double *bvals, double *bvecs, const double *field,
                         const double affine[16], const double *prealign, int rounds, sc_pool *pool, float *out,
                         double *affines, sc_eddy_info *info) {
	const int n = in->nt;
	const size_t N = (size_t)n, nv = g->nv;
	if (n < 2 || rounds < 1) return SC_ERR_ARG;
	eddy e = { .g = g, .in = in, .bvals = bvals, .out = out, .first = 1 };
	memcpy(e.affine, affine, sizeof(e.affine));
	if (!sc_inv4(affine, e.inverse)) return SC_ERR_ARG;
	for (int i = 0; i < 16; i++) e.pre[i] = prealign ? prealign[i] : i % 5 == 0;
	sc_half_dims(g->d, e.hd);
	e.nh = (size_t)e.hd[0] * (size_t)e.hd[1] * (size_t)e.hd[2];
	for (int a = 0; a < 3; a++) {
		for (int p = 0; p < 3; p++) e.coarse[4 * a + p] = affine[4 * a + g->ax[p]] * (g->d[p] - 1) / sc_max(e.hd[p] - 1, 1);
		e.coarse[4 * a + 3] = affine[4 * a + 3];
	}
	e.coarse[15] = 1;

	sc_status st = SC_ERR_MEM;
	const size_t ws = sizeof(float) * (2 * nv + e.nh);
	float *fg = SC_NEW(float, field ? 2 * nv : 1);
	double *ref = SC_NEW(double, nv);
	double *small = SC_NEW(double, 2 * N * N + 32 * N), *orig = small ? small + 2 * N * N + 29 * N : NULL;
	int *where = SC_NEW(int, nv);
	unsigned char *lines = (unsigned char *)calloc(g->nline, 1);
	e.fail = (int *)calloc(N, sizeof(int));
	e.half = SC_NEW(float, N * e.nh);
	e.Wt = SC_NEW(float, N * N);
	if (!fg || !ref || !small || !where || !lines || !e.fail || !e.half || !e.Wt) goto done;
	double *G = small;
	e.W = G + N * N;
	e.rot = e.W + N * N;
	e.motion = e.rot + 9 * N;
	e.mean = e.motion + 16 * N;
	e.where = where;
	e.lines = lines;
	e.fg = field ? fg : NULL;
	memcpy(orig, bvecs, 3 * N * sizeof(double));
	for (size_t i = 0; field && i < nv; i++) {
		const size_t k = i % (size_t)g->d[2];
		const size_t up = k < (size_t)g->d[2] - 1, dn = k > 0;
		fg[i] = (float)field[i];
		fg[nv + i] = (float)((field[i + up] - field[i - dn]) / (double)(up + dn));
	}
	if (!sc_parallel(pool, N, volume_task, &e, ws)) goto done;
	for (int v = 0; v < n; v++) if (e.fail[v]) { if (e.fail[v] == SC_ERR_DATA) st = SC_ERR_DATA; goto done; }

	// mask: 8% of the maximum of the mean b0 (of all volumes if there is none)
	int nb0 = 0;
	double top = 0;
	for (int v = 0; v < n; v++) nb0 += bvals[v] <= 50;
	e.lone_b0 = nb0 == 1;
	memset(ref, 0, nv * sizeof(double));
	for (int v = 0; v < n; v++)
		if (!nb0 || bvals[v] <= 50)
			for (size_t i = 0; i < nv; i++) ref[i] += (double)out[(size_t)v * nv + i];
	for (size_t i = 0; i < nv; i++) top = sc_max(top, ref[i]);
	if (!(top > 0)) { st = SC_ERR_DATA; goto done; }
	for (size_t q = 0; q < nv; q++)
		if (ref[q] > 0.08 * top) {
			lines[q / (size_t)g->d[2]] = 1;
			where[e.nm++] = (int)q;
		}

	free(ref);
	ref = NULL;
	if (prealign) {
		double R[9];
		bvec_rotation(&e, e.pre, R);
		for (int v = 0; v < n; v++)
			for (int a = 0; a < 3; a++) bvecs[a * n + v] = R[3 * a] * orig[v] + R[3 * a + 1] * orig[n + v] + R[3 * a + 2] * orig[2 * n + v];
	}
	e.first = 0;
	for (int it = 0; it < rounds; it++) {
		e.last = it == rounds - 1;
		double h[4] = { 0, 0, 0, 0 }, *dirs = e.mean + N; // 3 N
		for (int v = 0; v < n; v++) for (int a = 0; a < 3; a++) dirs[a * n + v] = bvals[v] <= 50 ? 0 : bvecs[a * n + v];
		sample_covariance(&e, e.mean, G);
		if (!sc_gp_weights(G, bvals, dirs, n, h, e.W)) goto done;
		for (int v = 0; v < n; v++) for (int w = 0; w < n; w++) e.Wt[w * n + v] = (float)e.W[v * n + w];
		if (!sc_parallel(pool, (e.nm + BLOCK - 1) / BLOCK, predict_task, &e, sizeof(float) * 2 * N * BLOCK)) goto done;
		if (!sc_parallel(pool, N, volume_task, &e, ws)) goto done;
		double sum = 0;
		for (int v = 0; v < n; v++) {
			const double *R = e.rot + 9 * v;
			if (e.fail[v]) goto done;
			if (norm3((double[3]){ orig[v], orig[n + v], orig[2 * n + v] }) > 1e-6)
				for (int a = 0; a < 3; a++) bvecs[a * n + v] = R[3 * a] * orig[v] + R[3 * a + 1] * orig[n + v] + R[3 * a + 2] * orig[2 * n + v];
			sum += e.mean[v] / n;
		}
		if (info && it < 16) info->updates[it] = sum;
	}
	for (int v = 0; affines && v < n; v++) {
		sc_mul4(affine, e.motion + 16 * v, affines + 16 * v);
		sc_mul4(affines + 16 * v, e.inverse, affines + 16 * v);
	}
	st = SC_OK;
done:
	free(fg); free(ref); free(small); free(where); free(lines); free(e.fail); free(e.half); free(e.Wt);
	return st;
}

void sc_eddy_minus(const sc_geom *g, const sc_result *r, double *field, double prealign[16]) {
	const double *f = r->moved ? r->field_minus : r->field;
	for (size_t i = 0; i < g->nv; i++) field[i] = -f[i];
	for (int i = 0; i < 16; i++) prealign[i] = i % 5 == 0;
	for (int i = 0; r->moved && i < 3; i++)
		for (int j = 0; j < 4; j++) prealign[4 * i + j] = r->A[4 * i + j] * (j < 3 ? g->vox[g->pos[j]] : 1) / g->vox[g->pos[i]];
}
