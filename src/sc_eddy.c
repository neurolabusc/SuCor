// sc_eddy.c -- eddy currents and head motion of a diffusion series. Every
// volume is registered to its prediction from the others (Gaussian process in
// q-space), and the raw data are interpolated once.
#include <float.h>
#include <limits.h>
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

// ---------------------------------------------------------------- prediction

typedef struct { const double *G, *b, *dot; int n; double *A, *inv; sc_pool *pool; } gp; // dot: cosines, < 0 without a direction

static void gp_kernel(const gp *p, const double h[4], double *A) {
	const int n = p->n;
	const double inv_h0_2 = -0.5 / (h[0] * h[0]), inv_h1 = 1.0 / sc_max(h[1], 1e-6);
	const double base = 1.0 - h[3], mix = h[3], noise = h[2];
	for (int i = 0; i < n; i++) {
		const double bi = p->b[i];
		const double *di = p->dot + (size_t)i * (size_t)n;
		double *Ai = A + (size_t)i * (size_t)n;
		double prev_bj = bi, prev_eb = 1.0;
		for (int j = 0; j < i; j++) {
			const double c = di[j], bj = p->b[j];
			double eb;
			if (bj == bi) eb = 1.0;
			else if (bj == prev_bj) eb = prev_eb;
			else {
				const double db = (bi - bj) * inv_h1;
				eb = prev_eb = exp(-0.5 * db * db);
				prev_bj = bj;
			}
			const double ang = c >= 0 ? exp(inv_h0_2 * (1 - c * c)) : c < -1.5;
			const double v = (base + mix * ang) * eb;
			Ai[j] = v;
			A[(size_t)j * (size_t)n + (size_t)i] = v;
		}
		const double c = di[i];
		const double ang = c >= 0 ? exp(inv_h0_2 * (1 - c * c)) : c < -1.5;
		Ai[i] = (base + mix * ang) + noise;
	}
}

static void gp_params(const double x[4], double h[4]) {
	for (int i = 0; i < 3; i++) h[i] = exp(x[i]);
	h[3] = 1 / (1 + exp(-x[3]));
}

// Negative log marginal likelihood, the signal variance profiled out.
// A and inv: n x n scratch.
static double gp_nll(const gp *p, const double x[4], double *A, double *inv) {
	const int n = p->n;
	double h[4], tr = 0, logdet = 0;
	gp_params(x, h);
	gp_kernel(p, h, A);
	if (!sc_cholesky(A, n)) return 1e12;
	sc_chol_inverse(A, n, inv);
	for (int i = 0; i < n * n; i++) tr += inv[i] * p->G[i];
	for (int i = 0; i < n; i++) logdet += log(A[i * n + i]);
	return tr > 0 ? logdet + 0.5 * n * log(tr / n) : 1e12;
}

// The likelihood often has two minima, and which one is found depends on the path. So this
// follows the path of DIPY's optimizer, L-BFGS-B 3.0 (Byrd, Lu, Nocedal & Zhu 1995), with the
// line search of More & Thuente (1994), written out for four bounded parameters.
#define NP 4
#define PAIRS 10

static double dot4(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; }

typedef struct { double x[NP], g[NP], f; } point;

// The point and its NP neighbors, each with its own pair of matrices after p->A.
typedef struct { const gp *p; double x[NP + 1][NP], f[NP + 1]; } nll_job;
static void nll_task(size_t i0, size_t i1, void *arg, void *ws) {
	nll_job *j = (nll_job *)arg;
	const size_t nn = (size_t)j->p->n * (size_t)j->p->n;
	(void)ws;
	for (size_t t = i0; t < i1; t++) {
		double *A = j->p->pool ? j->p->A + 2 * t * nn : j->p->A;
		j->f[t] = gp_nll(j->p, j->x[t], A, A + nn);
	}
}

// Forward differences with SciPy's step, as in DIPY: on a flat stretch their error decides where the search ends.
static void gp_grad(const gp *p, const double hi[NP], point *at) {
	nll_job j = { .p = p };
	for (int t = 0; t <= NP; t++) memcpy(j.x[t], at->x, sizeof(at->x));
	for (int i = 0; i < NP; i++) j.x[i + 1][i] += j.x[i + 1][i] + 1e-8 > hi[i] ? -1e-8 : 1e-8;
	sc_parallel(p->pool, NP + 1, nll_task, &j, 0);
	at->f = j.f[0];
	for (int i = 0; i < NP; i++) at->g[i] = (j.f[i + 1] - at->f) / (j.x[i + 1][i] - at->x[i]);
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

// The GP kernels use signed matrix indices and at least three dense double matrices.
static int gp_size_ok(int n) {
	return n > 0 && n <= INT_MAX / n && (size_t)n <= SIZE_MAX / sizeof(double) / 3 / (size_t)n;
}

int sc_gp_weights(const double *G, const double *bvals, const double *bvecs, int n, double h[4], double *W, sc_pool *pool) {
	if (!gp_size_ok(n)) return 0;
	const size_t nn = (size_t)n * (size_t)n;
	// Fixed hyperparameters and serial fits need only one scratch pair.
	// If all five likelihoods cannot fit at once, evaluate them serially.
	double *buf = NULL;
	if (!(h[0] > 0) && sc_pool_threads(pool) > 1)
		buf = sc_alloc(nn, (1 + 2 * (NP + 1)) * sizeof(double));
	if (!buf) {
		pool = NULL;
		buf = sc_alloc(nn, 3 * sizeof(double));
	}
	if (!buf) return 0;
	double *dot = buf, m = 0, v = 0;
	gp p = { G, bvals, dot, n, buf + nn, buf + 2 * nn, pool };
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

static inline double eddy_x(const int d[3], int pos, int i) { return (i - d[pos] / 2.0) / (d[pos] / 2.0); }

// Compiled for SSE2/Neon/WASM (4-wide), plus 8-wide AVX2+FMA on x86-64.
#define KERN(x) x##_base
#define KATTR
#include "sc_eddy.inc"
#undef KERN
#undef KATTR
#ifdef SC_AVX2
#include "sc_eddy_avx2.inc"
#define PICK(x) (sc_avx2() ? x##_avx2 : x##_base)
#else
#define PICK(x) x##_base
#endif

static void gemm_f32(const float *restrict Wt, const float *restrict S, float *restrict Y, size_t M, size_t N, size_t Kdim) {
#ifdef SC_HAVE_SME
	if (sc_cpu_has_sme()) { gemm_sme_f32(Wt, S, Y, M, N, Kdim); return; }
#endif
	PICK(gemm)(Wt, S, Y, M, N, Kdim);
}
int sc_fit_eddy(const sc_geom *g, const float *acq, const float *pred, double coef[4]) { return PICK(fit_eddy)(g, acq, pred, coef, NULL, NULL, NULL); }
void sc_joint_resample(const sc_geom *g, const float *raw, const float *fg, const double M[16], const double coef[4], const unsigned char *lines, float *out) {
	PICK(joint_resample)(g, raw, fg, M, coef, lines, out);
}

#ifdef SC_AVX2
SC_AVX2_FN static float build_mov_grad_avx2(const float *ms, const float *fs, const int d[3], const size_t st[3], int step, float *restrict mov) {
	float top = -INFINITY;
	const int n2 = d[2];
	const __m128 vhalf = _mm_set1_ps(0.5f);
	__m256 vtop = _mm256_set1_ps(-INFINITY);
	for (int i = 0; i < d[0]; i++)
		for (int j = 0; j < d[1]; j++) {
			const size_t at = (size_t)i * st[0] + (size_t)j * st[1];
			const float *v = ms + at, *f = fs + at;
			const size_t u0 = i < d[0] - 1 ? st[0] : 0, n0 = i ? st[0] : 0, u1 = j < d[1] - 1 ? st[1] : 0, n1 = j ? st[1] : 0;
			const float h0 = u0 && n0 ? 0.5f : 1, h1 = u1 && n1 ? 0.5f : 1;
			const float *vp0 = v + u0, *vn0 = v - n0, *vp1 = v + u1, *vn1 = v - n1;
			float *restrict o = mov + 4 * at;
			if (n2 > 0) {
				o[0] = v[0];
				o[1] = (vp0[0] - vn0[0]) * h0;
				o[2] = (vp1[0] - vn1[0]) * h1;
				o[3] = n2 > 1 ? v[1] - v[0] : 0.0f;
			}
			const __m128 vh0 = _mm_set1_ps(h0), vh1 = _mm_set1_ps(h1);
			int k = 1;
			for (; k + 4 <= n2 - 1; k += 4) {
				__m128 c0 = _mm_loadu_ps(v + k);
				__m128 c1 = _mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(vp0 + k), _mm_loadu_ps(vn0 + k)), vh0);
				__m128 c2 = _mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(vp1 + k), _mm_loadu_ps(vn1 + k)), vh1);
				__m128 c3 = _mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(v + k + 1), _mm_loadu_ps(v + k - 1)), vhalf);
				_MM_TRANSPOSE4_PS(c0, c1, c2, c3);
				_mm_storeu_ps(o + 4 * k, c0);
				_mm_storeu_ps(o + 4 * k + 4, c1);
				_mm_storeu_ps(o + 4 * k + 8, c2);
				_mm_storeu_ps(o + 4 * k + 12, c3);
			}
			for (; k < n2; k++) {
				const int up = k < n2 - 1, dn = k > 0;
				o[4 * k] = v[k];
				o[4 * k + 1] = (vp0[k] - vn0[k]) * h0;
				o[4 * k + 2] = (vp1[k] - vn1[k]) * h1;
				o[4 * k + 3] = (v[k + up] - v[k - dn]) * (up && dn ? 0.5f : 1);
			}
			if (i % step == 0 && j % step == 0) {
				if (step == 1) {
					int q = 0;
					for (; q + 8 <= n2; q += 8) vtop = _mm256_max_ps(vtop, _mm256_loadu_ps(f + q));
					for (; q < n2; q++) top = f[q] > top ? f[q] : top;
				} else {
					for (int q = 0; q < n2; q += step) top = f[q] > top ? f[q] : top;
				}
			}
		}
	float tt[8]; _mm256_storeu_ps(tt, vtop);
	for (int q = 0; q < 8; q++) top = tt[q] > top ? tt[q] : top;
	return top;
}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static float build_mov_grad_neon(const float *ms, const float *fs, const int d[3], const size_t st[3], int step, float *restrict mov) {
	float top = -INFINITY;
	const int n2 = d[2];
	const float32x4_t vhalf = vdupq_n_f32(0.5f);
	float32x4_t vtop = vdupq_n_f32(-INFINITY);
	for (int i = 0; i < d[0]; i++)
		for (int j = 0; j < d[1]; j++) {
			const size_t at = (size_t)i * st[0] + (size_t)j * st[1];
			const float *v = ms + at, *f = fs + at;
			const size_t u0 = i < d[0] - 1 ? st[0] : 0, n0 = i ? st[0] : 0, u1 = j < d[1] - 1 ? st[1] : 0, n1 = j ? st[1] : 0;
			const float h0 = u0 && n0 ? 0.5f : 1, h1 = u1 && n1 ? 0.5f : 1;
			const float *vp0 = v + u0, *vn0 = v - n0, *vp1 = v + u1, *vn1 = v - n1;
			float *restrict o = mov + 4 * at;
			if (n2 > 0) {
				o[0] = v[0];
				o[1] = (vp0[0] - vn0[0]) * h0;
				o[2] = (vp1[0] - vn1[0]) * h1;
				o[3] = n2 > 1 ? v[1] - v[0] : 0.0f;
			}
			const float32x4_t vh0 = vdupq_n_f32(h0), vh1 = vdupq_n_f32(h1);
			int k = 1;
			for (; k + 4 <= n2 - 1; k += 4) {
				float32x4x4_t q;
				q.val[0] = vld1q_f32(v + k);
				q.val[1] = vmulq_f32(vsubq_f32(vld1q_f32(vp0 + k), vld1q_f32(vn0 + k)), vh0);
				q.val[2] = vmulq_f32(vsubq_f32(vld1q_f32(vp1 + k), vld1q_f32(vn1 + k)), vh1);
				q.val[3] = vmulq_f32(vsubq_f32(vld1q_f32(v + k + 1), vld1q_f32(v + k - 1)), vhalf);
				vst4q_f32(o + 4 * k, q);
			}
			for (; k < n2; k++) {
				const int up = k < n2 - 1, dn = k > 0;
				o[4 * k] = v[k];
				o[4 * k + 1] = (vp0[k] - vn0[k]) * h0;
				o[4 * k + 2] = (vp1[k] - vn1[k]) * h1;
				o[4 * k + 3] = (v[k + up] - v[k - dn]) * (up && dn ? 0.5f : 1);
			}
			if (i % step == 0 && j % step == 0) {
				if (step == 1) {
					int q = 0;
					for (; q + 4 <= n2; q += 4) vtop = vmaxq_f32(vtop, vld1q_f32(f + q));
					for (; q < n2; q++) top = f[q] > top ? f[q] : top;
				} else {
					for (int q = 0; q < n2; q += step) top = f[q] > top ? f[q] : top;
				}
			}
		}
	const float m = vmaxvq_f32(vtop);
	return m > top ? m : top;
}
#endif

static void identity(double A[16]) { for (int i = 0; i < 16; i++) A[i] = i % 5 == 0; }
static double norm3(const double *v) { return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// World transform with moving(A x) ~ fixed(x). d, affine: the volumes' grid,
// PE last. buf (7*nv floats) and lines (d0*d1) are optional caller scratch.
static int fit_motion_ws(const sc_geom *g, const float *moving, const float *fixed, const int d[3], const double affine[16], double A[16],
                         float *buf_ws, rigid_line *lines_ws) {
	static const struct { double sigma; int step; } levels[2] = { { 1.5, 2 }, { 0, 1 } };
	const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2], st[3] = { (size_t)d[1] * (size_t)d[2], (size_t)d[2], 1 };
	double w2g[16], c[3], e[3], shear[3] = { 0, 0, 0 };
	float *buf = buf_ws ? buf_ws : SC_NEW(float, 7 * nv);
	rigid_line *lines = lines_ws ? lines_ws : SC_NEW(rigid_line, st[0] / st[1] * (size_t)d[0]);
	if (!buf || !lines) { if (!buf_ws) free(buf); if (!lines_ws) free(lines); return 0; }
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
			if (!sc_gauss_into_f(moving, m, tmp, d, sig, g->pos, SC_REFLECT, 1, NULL) ||
			    !sc_gauss_into_f(fixed, fix, tmp, d, sig, g->pos, SC_REFLECT, step, NULL)) {
				if (!buf_ws) free(buf);
				if (!lines_ws) free(lines);
				return 0;
			}
			ms = m; fs = fix;
		}
		float top = -INFINITY;
#ifdef SC_AVX2
		if (sc_avx2()) {
			top = build_mov_grad_avx2(ms, fs, d, st, step, mov);
		} else
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
		if (1) {
			top = build_mov_grad_neon(ms, fs, d, st, step, mov);
		} else
#endif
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
			PICK(rigid_equations)(mov, fs, d, lines, nlines, tmp, &map, N, x);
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
	if (!buf_ws) free(buf);
	if (!lines_ws) free(lines);
	if (!ok) identity(A);
	return 1;
}

int sc_fit_motion(const sc_geom *g, const float *moving, const float *fixed, const int d[3], const double affine[16], double A[16]) {
	return fit_motion_ws(g, moving, fixed, d, affine, A, NULL, NULL);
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
	size_t hp_offset, aux_offset, cell_offset; // byte offsets in each worker workspace
	const int *where;  // masked voxels in PE-last order
	const unsigned char *lines; // that hold masked voxels
	float *out, *Wt, *half;
	double *W, *rot, *motion, *mean;
	int first, last, check_finite, *fail;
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

// Partition once, before allocating. Motion and eddy fitting run sequentially,
// so the fit buffer and auxiliary index space can each serve both operations.
static size_t volume_ws_bytes(eddy *e) {
	const sc_geom *g = e->g;
	// nv fits a signed index. Size the entire layout before narrowing on WASM32.
	const uint64_t pad = (uint64_t)g->d[2] + 10, half = e->nh;
	const uint64_t fit = g->nv >= 7 * half ? g->nv : 7 * half;
	const uint64_t lines = (uint64_t)e->hd[0] * e->hd[1] * sizeof(rigid_line);
	const uint64_t used = (uint64_t)g->nline * sizeof(size_t);
	const uint64_t hp = (g->nv + fit) * sizeof(float);
	const uint64_t aux = (hp + (half + 4 * pad) * sizeof(float) + 15) & ~UINT64_C(15);
	const uint64_t cell = aux + (lines > used ? lines : used);
	const uint64_t bytes = (cell + pad * sizeof(int) + 127) & ~UINT64_C(127);
	if (bytes > SIZE_MAX) return 0;
	e->hp_offset = (size_t)hp;
	e->aux_offset = (size_t)aux;
	e->cell_offset = (size_t)cell;
	return (size_t)bytes;
}

// First pass: susceptibility only. Its half-resolution copy is what the
// registration moves in every round. Later: motion and eddy field as well.
static void volume_task(size_t i0, size_t i1, void *arg, void *wsv) {
	const eddy *e = (const eddy *)arg;
	const sc_geom *g = e->g;
	static const double none[4] = { 0, 0, 0, 0 }, one[3] = { 1, 1, 1 };
	float *raw = (float *)wsv, *fit = raw + g->nv;
	float *hp = (float *)((char *)wsv + e->hp_offset), *line_ws = hp + e->nh;
	void *aux = (char *)wsv + e->aux_offset;
	int *cell_ws = (int *)((char *)wsv + e->cell_offset);
	for (size_t v = i0; v < i1; v++) {
		double A[16], M[16], coef[4] = { 0, 0, 0, 0 };
		const int b0 = e->bvals[v] <= 50;
		// Keep intermediate volumes in PE-last order through prediction.
		float *pred = e->out + v * g->nv, *cor = e->last ? fit : pred;
		sc_load_f(e->in, (int)v, g, raw);
		memcpy(A, e->pre, sizeof(A));
		if (e->first) {
			if (e->check_finite) {
				for (size_t i = 0; i < g->nv; i++) if (!isfinite(raw[i])) { e->fail[v] = SC_ERR_DATA; return; }
			}
			sc_pos_affine(g, A, one, one, M);
			sc_joint_resample(g, raw, e->fg, M, none, NULL, cor);
			if (!sc_half_f(cor, g->d, e->half + v * e->nh)) { e->fail[v] = 1; return; }
			continue;
		}
		if (!(b0 && e->lone_b0)) {
			double T[16];
			if (!sc_half_f(pred, g->d, hp) || !fit_motion_ws(g, e->half + v * e->nh, hp, e->hd, e->coarse, T, fit, (rigid_line *)aux)) { e->fail[v] = 1; return; }
			sc_mul4(e->inverse, T, T);
			sc_mul4(T, e->affine, T);
			sc_mul4(e->pre, T, A);
		}
		sc_pos_affine(g, A, one, one, M);
		// the eddy fit and the next round read only the mask
		if (!b0) {
			sc_joint_resample(g, raw, e->fg, M, none, e->lines, fit);
			if (!PICK(fit_eddy)(g, fit, pred, coef, (size_t *)aux, line_ws, cell_ws)) { e->fail[v] = 1; return; }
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
	struct { size_t off; int q0, len; } runs[BLOCK];
	for (size_t b = i0; b < i1; b++) {
		const size_t at = b * BLOCK, m = e->nm - at < BLOCK ? e->nm - at : BLOCK;
		const int *idx = e->where + at;
		int nr = 0;
		for (size_t q = 0; q < m;) {
			const size_t start = (size_t)idx[q];
			size_t len = 1;
			while (q + len < m && (size_t)idx[q + len] == start + len) len++;
			runs[nr].off = start;
			runs[nr].q0 = (int)q;
			runs[nr].len = (int)len;
			nr++;
			q += len;
		}
		for (size_t v = 0; v < n; v++) {
			const float *o = e->out + v * e->g->nv;
			float *sv = S + v * BLOCK;
			for (int r = 0; r < nr; r++) memcpy(sv + runs[r].q0, o + runs[r].off, (size_t)runs[r].len * sizeof(float));
			if (m < BLOCK) memset(sv + m, 0, (BLOCK - m) * sizeof(float));
		}
		gemm_f32(e->Wt, S, Y, n, BLOCK, n);
		// The sorted mask partitions each volume into disjoint output intervals; zero only the unmasked gaps.
		const size_t first = at ? (size_t)idx[0] : 0;
		const size_t end = at + m < e->nm ? (size_t)idx[m] : e->g->nv;
		for (size_t v = 0; v < n; v++) {
			float *o = e->out + v * e->g->nv;
			const float *yv = Y + v * BLOCK;
			size_t pos = first;
			for (int r = 0; r < nr; r++) {
				if (runs[r].off > pos) memset(o + pos, 0, (runs[r].off - pos) * sizeof(float));
				memcpy(o + runs[r].off, yv + runs[r].q0, (size_t)runs[r].len * sizeof(float));
				pos = runs[r].off + (size_t)runs[r].len;
			}
			if (end > pos) memset(o + pos, 0, (end - pos) * sizeof(float));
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
	if (!gp_size_ok(n) || nm > SIZE_MAX / sizeof(float) / (size_t)n) return 0;
	const size_t N = (size_t)n;
	float *Wt = SC_NEW(float, N * N);
	if (!Wt) return 0;
	for (size_t v = 0; v < N; v++) for (size_t w = 0; w < N; w++) Wt[w * N + v] = (float)W[v * N + w];
	gp_pred_ctx c = { Wt, S, Y, N, nm };
	const int ok = sc_parallel(p, (nm + BLOCK - 1) / BLOCK, gp_pred_task, &c, sizeof(float) * 2 * N * BLOCK);
	free(Wt);
	return ok;
}

typedef struct { const double *T; double *G; int n; size_t m; double want; } cov_ctx;
static void cov_task(size_t i0, size_t i1, void *arg, void *ws) {
	const cov_ctx *c = (const cov_ctx *)arg;
	const size_t n = (size_t)c->n;
	(void)ws;
	for (size_t v = i0; v < i1; v++) {
		double *restrict g = c->G + v * n;
		for (size_t q = 0; q < c->m; q++) {
			const double *t = c->T + q * n, tv = t[v];
			for (size_t w = 0; w <= v; w++) g[w] += tv * t[w] / c->want;
		}
	}
}
#ifdef SC_AVX2
SC_AVX2_FN static void cov_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const cov_ctx *c = (const cov_ctx *)arg;
	const size_t n = (size_t)c->n;
	const __m256d vwant = _mm256_set1_pd(c->want);
	(void)ws;
	for (size_t v = i0; v < i1; v++) {
		double *restrict g = c->G + v * n;
		for (size_t q = 0; q < c->m; q++) {
			const double *t = c->T + q * n, tv = t[v];
			const __m256d vtv = _mm256_set1_pd(tv);
			size_t w = 0;
			for (; w + 4 <= v + 1; w += 4)
				_mm256_storeu_pd(g + w, _mm256_add_pd(_mm256_loadu_pd(g + w),
				                                      _mm256_div_pd(_mm256_mul_pd(vtv, _mm256_loadu_pd(t + w)), vwant)));
			for (; w <= v; w++) g[w] += tv * t[w] / c->want;
		}
	}
}
#endif

typedef struct { const float *out; const int *sel; double *T; size_t nv; int n; } cov_gather_ctx;
static void cov_gather_task(size_t q0, size_t q1, void *arg, void *ws) {
	const cov_gather_ctx *c = (const cov_gather_ctx *)arg;
	const int n = c->n;
	const size_t nv = c->nv;
	(void)ws;
	for (size_t q = q0; q < q1; q++) {
		const size_t idx = (size_t)c->sel[q];
		double *t = c->T + q * (size_t)n, mean = 0;
		for (int v = 0; v < n; v++) { t[v] = (double)c->out[(size_t)v * nv + idx]; mean += t[v] / n; }
		for (int v = 0; v < n; v++) t[v] -= mean;
	}
}

// Covariance of the volumes over an evenly drawn random sample of the masked
// voxels; each entry sums the samples in the order they were drawn.
static int sample_covariance(const eddy *e, double *G, sc_pool *pool) {
	const int n = e->in->nt;
	const size_t want = e->nm < SAMPLE ? e->nm : SAMPLE;
	double *T = SC_NEW(double, want * (size_t)n);
	if (!T) return 0;
	int sel[SAMPLE];
	uint64_t s = 1;
	size_t left = want, m = 0;
	memset(G, 0, sizeof(double) * (size_t)n * (size_t)n);
	for (size_t i = 0; i < e->nm && left; i++) {
		s = s * 6364136223846793005u + 1442695040888963407u;
		if ((double)(s >> 11) * 0x1p-53 * (double)(e->nm - i) >= (double)left) continue;
		left--;
		sel[m++] = e->where[i];
	}
	cov_gather_ctx gc = { e->out, sel, T, e->g->nv, n };
	sc_parallel(pool, m, cov_gather_task, &gc, 0);
	cov_ctx c = { T, G, n, m, (double)want };
#ifdef SC_AVX2
	const int ok = sc_parallel(pool, (size_t)n, sc_avx2() ? cov_task_avx2 : cov_task, &c, 0);
#else
	const int ok = sc_parallel(pool, (size_t)n, cov_task, &c, 0);
#endif
	free(T);
	for (int v = 0; v < n; v++) for (int w = 0; w < v; w++) G[w * n + v] = G[v * n + w];
	return ok;
}

// The field in float and its slope along PE, a line at a time.
typedef struct { const double *field; float *fg; size_t nv; int n; const float *out; const double *bvals; double *ref, *top; int nt, all; } prep;
static void field_task(size_t i0, size_t i1, void *arg, void *ws) {
	const prep *c = (const prep *)arg;
	const size_t n = (size_t)c->n;
	(void)ws;
	for (size_t i = i0 * n; i < i1 * n; i++) {
		const size_t k = i % n;
		const size_t up = k < n - 1, dn = k > 0;
		c->fg[i] = (float)c->field[i];
		c->fg[c->nv + i] = (float)((c->field[i + up] - c->field[i - dn]) / (double)(up + dn));
	}
}
// Sum of the b0 volumes (all if none) and its maximum, per block of voxels.
#define MASK_BLK 16384
static void ref_task(size_t i0, size_t i1, void *arg, void *ws) {
	const prep *c = (const prep *)arg;
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t s = b * MASK_BLK, e = s + MASK_BLK < c->nv ? s + MASK_BLK : c->nv;
		double top = 0;
		memset(c->ref + s, 0, (e - s) * sizeof(double));
		for (int v = 0; v < c->nt; v++)
			if (c->all || c->bvals[v] <= 50)
				for (size_t i = s; i < e; i++) c->ref[i] += (double)c->out[(size_t)v * c->nv + i];
		for (size_t i = s; i < e; i++) top = sc_max(top, c->ref[i]);
		c->top[b] = top;
	}
}

sc_status sc_eddy_series(const sc_geom *g, const sc_series *in, const double *bvals, double *bvecs, const double *field,
                         const double affine[16], const double *prealign, int rounds, sc_pool *pool, float *out,
                         double *affines, sc_eddy_info *info) {
	const int n = in->nt;
	const size_t N = (size_t)n, nv = g->nv;
	if (n < 2 || rounds < 1 || nv > INT_MAX) return SC_ERR_ARG;
	if (!gp_size_ok(n) || nv > SIZE_MAX / sizeof(float) / N) return SC_ERR_MEM;
	eddy e = { .g = g, .in = in, .bvals = bvals, .out = out, .first = 1 };
	// An integer has magnitude at most 2^64. Skip the scan only when even
	// that bound after NIfTI scaling fits in a float.
	e.check_finite = in->datatype == 16 || in->datatype == 64 ||
	                 !(fabs(in->slope) * 0x1p64 + fabs(in->inter) <= FLT_MAX);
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
	const size_t ws = volume_ws_bytes(&e);
	if (!ws) return SC_ERR_MEM;
	const size_t nthr = (size_t)sc_pool_threads(pool);
	char *ws_vol = (char *)sc_alloc(nthr, ws);
	float *fg = SC_NEW(float, field ? 2 * nv : 1);
	const size_t nblk = (nv + MASK_BLK - 1) / MASK_BLK;
	double *ref = SC_NEW(double, nv + nblk);
	double *small = SC_NEW(double, 2 * N * N + 32 * N), *orig = small ? small + 2 * N * N + 29 * N : NULL;
	int *where = SC_NEW(int, nv);
	unsigned char *lines = (unsigned char *)calloc(g->nline, 1);
	e.fail = (int *)calloc(N, sizeof(int));
	e.half = SC_NEW(float, N * e.nh);
	e.Wt = SC_NEW(float, N * N);
	if (!ws_vol || !fg || !ref || !small || !where || !lines || !e.fail || !e.half || !e.Wt) goto done;
	double *G = small;
	e.W = G + N * N;
	e.rot = e.W + N * N;
	e.motion = e.rot + 9 * N;
	e.mean = e.motion + 16 * N;
	e.where = where;
	e.lines = lines;
	e.fg = field ? fg : NULL;
	memcpy(orig, bvecs, 3 * N * sizeof(double));
	prep pc = { field, fg, nv, g->d[2], out, bvals, ref, ref + nv, n, 0 };
	if (field) sc_parallel(pool, g->nline, field_task, &pc, 0);
	sc_parallel_buf(pool, N, volume_task, &e, ws_vol, ws);
	for (int v = 0; v < n; v++) if (e.fail[v]) { if (e.fail[v] == SC_ERR_DATA) st = SC_ERR_DATA; goto done; }

	// mask: 8% of the maximum of the mean b0 (of all volumes if there is none)
	int nb0 = 0;
	double top = 0;
	for (int v = 0; v < n; v++) nb0 += bvals[v] <= 50;
	e.lone_b0 = nb0 == 1;
	pc.all = !nb0;
	sc_parallel(pool, nblk, ref_task, &pc, 0);
	for (size_t b = 0; b < nblk; b++) top = sc_max(top, pc.top[b]);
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
		if (!sample_covariance(&e, G, pool)) goto done;
		if (!sc_gp_weights(G, bvals, dirs, n, h, e.W, pool)) goto done;
		for (int v = 0; v < n; v++) for (int w = 0; w < n; w++) e.Wt[w * n + v] = (float)e.W[v * n + w];
		if (!sc_parallel(pool, (e.nm + BLOCK - 1) / BLOCK, predict_task, &e, sizeof(float) * 2 * N * BLOCK)) goto done;
		sc_parallel_buf(pool, N, volume_task, &e, ws_vol, ws);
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
	free(ws_vol); free(fg); free(ref); free(small); free(where); free(lines); free(e.fail); free(e.half); free(e.Wt);
	return st;
}

void sc_eddy_minus(const sc_geom *g, const sc_result *r, double *field, double prealign[16]) {
	const double *f = r->moved ? r->field_minus : r->field;
	for (size_t i = 0; i < g->nv; i++) field[i] = -f[i];
	for (int i = 0; i < 16; i++) prealign[i] = i % 5 == 0;
	for (int i = 0; r->moved && i < 3; i++)
		for (int j = 0; j < 4; j++) prealign[4 * i + j] = r->A[4 * i + j] * (j < 3 ? g->vox[g->pos[j]] : 1) / g->vox[g->pos[i]];
}
