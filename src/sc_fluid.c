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
static void sample_arm(const float *restrict cdf, const float *restrict ue, float sign, int n,
                       float *restrict cm, float *restrict sm, float *restrict w, int *restrict il) {
	const float hi = (float)n - 0.5f, top = (float)(n - 1);
	for (int e = 0; e <= n; e++) {
		const float raw = ((float)e - 0.5f) + sign * ue[e];
		float me = raw < -0.5f ? -0.5f : raw;
		me = me > hi ? hi : me;
		// not floor(me + 0.5): that rounds to the wrong side at edges on the grid
		float f = floorf(me);
		f = me > f + 0.5f ? f + 1 : f;
		f = f < 0 ? 0 : f;
		f = f > top ? top : f;
		w[e] = me - (f - 0.5f);
		il[e] = (int)f;
		sm[e] = raw == me ? 1.0f : 0.0f;
	}
	int e = 0;
	for (; e + 4 <= n + 1; e += 4) {
		const v4f p = v4_pairs(cdf + il[e], cdf + il[e + 1]), q = v4_pairs(cdf + il[e + 2], cdf + il[e + 3]);
		const v4f c = V4_SHUFFLE(p, q, 0, 2, 4, 6), slope = V4_SHUFFLE(p, q, 1, 3, 5, 7) - c;
		v4_store(cm + e, v4_load(w + e) * slope + c);
		v4_store(sm + e, v4_load(sm + e) * slope);
	}
	for (; e <= n; e++) {
		const float c = cdf[il[e]], slope = cdf[il[e] + 1] - c;
		cm[e] = w[e] * slope + c;
		sm[e] *= slope;
	}
}

#define LINE_WS 7 // floats per edge

// Squared differences of the two corrected lines; g: g0 times the gradient in
// u. On return ws[2m..] holds minus the gradient in the PE- CDF at the mapped
// edges, ws[5m..] and il their place.
static double line_ssd(const float *ca, const float *cb, const float *u, float *restrict g, int n, float g0, float *restrict ws, int *restrict il) {
	const int m = n + 1;
	float *restrict ue = ws, *restrict cma = ws + m, *restrict cmb = ws + 2 * m, *restrict sa = ws + 3 * m;
	float *restrict sb = ws + 4 * m, *restrict w = ws + 5 * m, *restrict wa = ws + 6 * m;
	double ssd = 0;
	for (int e = 1; e < n; e++) ue[e] = (u[e - 1] + u[e]) * 0.5f;
	ue[0] = n > 2 ? ue[1] : u[0];
	ue[n] = n > 2 ? ue[n - 1] : u[n - 1];
	sample_arm(ca, ue, 1, n, cma, sa, wa, il);
	sample_arm(cb, ue, -1, n, cmb, sb, w, il);
	// from here ue holds the gradient in the edge displacements
	float pa = 0, pb = 0;
	for (int e = 0; e < n; e++) {
		const float da = cma[e + 1] - cma[e], db = cmb[e + 1] - cmb[e];
		const float res = fabsf(da) - fabsf(db), per = res * 2 * g0;
		ssd += (double)res * (double)res;
		const float ga = da > 0 ? per : da < 0 ? -per : 0, gb = db > 0 ? per : db < 0 ? -per : 0;
		cmb[e] = pb - gb;
		ue[e] = (pa - ga) * sa[e] + cmb[e] * sb[e];
		pa = ga;
		pb = gb;
	}
	cmb[n] = pb;
	ue[n] = pa * sa[n] + pb * sb[n];
	if (n > 2) { ue[1] += ue[0]; ue[n - 1] += ue[n]; ue[0] = ue[n] = 0; }
	for (int k = 0; k < n; k++) g[k] = ue[k + 1] * 0.5f + ue[k] * 0.5f;
	if (n <= 2) { // the end edges follow their voxel alone
		g[0] += ue[0] * 0.5f;
		g[n - 1] += ue[n] * 0.5f;
	}
	return ssd;
}

void sc_ssd_grad(const float *ca, const float *cb, const float *u, int nline, int n, double den, float *g, double *ssd) {
	const size_t m = (size_t)n + 1;
	float *ws = SC_NEW(float, LINE_WS * m);
	int *il = SC_NEW(int, m);
	for (size_t i = 0; ws && il && i < (size_t)nline; i++)
		ssd[i] = line_ssd(ca + i * m, cb + i * m, u + i * (size_t)n, g + i * (size_t)n, n, (float)(1.0 / den), ws, il);
	free(ws);
	free(il);
}

// ---------------------------------------------------------------- one step

typedef struct {
	int d[3];
	float *u, *acc, *step, *ca, *cb;
	double *ssd;
	float g0, momentum, scale, delta;
	const float *in; // cdf, denoise
	float *out;
	// Stage 0; axes in PE-last order
	const float *vol;
	const int *vd;
	double M[12], origin[3], spacing[3], lstep[3], *motion;
} level;

static void cdf_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const size_t n = (size_t)l->d[2];
	(void)ws;
	for (size_t i = i0; i < i1; i++) cdf_line_f(l->in + i * n, (int)n, l->out + i * (n + 1));
}

// The moved PE- volume (trilinear, 0 outside) along one line, with its
// derivatives in the voxel position.
static void moved_line(const level *l, size_t line, float *restrict b, double *restrict dj, double *restrict xs) {
	const int *vd = l->vd, n = l->d[2];
	const double at[2] = { (double)(line / (size_t)l->d[1]), (double)(line % (size_t)l->d[1]) };
	for (int k = 0; k < n; k++) {
		const double x[3] = { at[0] * l->lstep[0] + l->origin[0], at[1] * l->lstep[1] + l->origin[1], k * l->lstep[2] + l->origin[2] };
		double t[3], val = 0, g[3] = { 0, 0, 0 };
		int a[3];
		for (int q = 0; q < 3; q++) {
			const double j = (l->M[4 * q] * x[0] + l->M[4 * q + 1] * x[1] + l->M[4 * q + 2] * x[2] + l->M[4 * q + 3]) / l->spacing[q];
			const double f = floor(j);
			a[q] = (int)f;
			t[q] = j - f;
			xs[3 * k + q] = x[q];
		}
		for (int c = 0; c < 8; c++) {
			const int c0 = c >> 2, c1 = c >> 1 & 1, c2 = c & 1, i0 = a[0] + c0, i1 = a[1] + c1, i2 = a[2] + c2;
			if (i0 < 0 || i0 >= vd[0] || i1 < 0 || i1 >= vd[1] || i2 < 0 || i2 >= vd[2]) continue;
			const double w0 = c0 ? t[0] : 1 - t[0], w1 = c1 ? t[1] : 1 - t[1], w2 = c2 ? t[2] : 1 - t[2];
			const double v = (double)l->vol[((size_t)i0 * (size_t)vd[1] + (size_t)i1) * (size_t)vd[2] + (size_t)i2];
			val += w0 * w1 * w2 * v;
			g[0] += c0 ? w1 * w2 * v : -w1 * w2 * v;
			g[1] += c1 ? w0 * w2 * v : -w0 * w2 * v;
			g[2] += c2 ? w0 * w1 * v : -w0 * w1 * v;
		}
		b[k] = (float)val;
		for (int q = 0; q < 3; q++) dj[3 * k + q] = g[q];
	}
}

// Back through the PE- line: mapped edges, cumulative sum, interpolation, map.
static void motion_grad(const level *l, const float *b, const double *dj, const double *xs, const float *gcm, const float *w,
                        const int *il, double *restrict gc, double *restrict gm) {
	const int n = l->d[2];
	memset(gc, 0, sizeof(double) * (size_t)(n + 1));
	memset(gm, 0, sizeof(double) * 12);
	for (int e = 0; e <= n; e++) {
		gc[il[e]] -= (double)gcm[e] * (1 - (double)w[e]);
		gc[il[e] + 1] -= (double)gcm[e] * (double)w[e];
	}
	double acc = 0;
	for (int k = n - 1; k >= 0; k--) {
		acc += gc[k + 1];
		if (b[k] < 0) continue;
		for (int q = 0; q < 3; q++) {
			const double gb = acc * dj[3 * k + q] / l->spacing[q];
			for (int r = 0; r < 3; r++) gm[4 * q + r] += gb * xs[3 * k + r];
			gm[4 * q + 3] += gb;
		}
	}
}

static size_t grad_ws(int n) {
	const size_t m = (size_t)n + 1;
	return m * (7 * sizeof(double) + (LINE_WS + 3) * sizeof(float) + sizeof(int));
}
static void grad_task(size_t i0, size_t i1, void *arg, void *wsv) {
	const level *l = (const level *)arg;
	const int n = l->d[2];
	const size_t N = (size_t)n, m = N + 1;
	double *dj = (double *)wsv, *xs = dj + 3 * m, *gc = xs + 3 * m;
	float *ws = (float *)(gc + m), *g = ws + LINE_WS * m, *b = g + m, *cdf = b + m;
	int *il = (int *)(cdf + m);
	for (size_t i = i0; i < i1; i++) {
		const float *cb = l->cb ? l->cb + i * m : cdf;
		if (!l->cb) {
			moved_line(l, i, b, dj, xs);
			cdf_line_f(b, n, cdf);
		}
		l->ssd[i] = line_ssd(l->ca + i * m, cb, l->u + i * N, g, n, l->g0, ws, il);
		if (!l->cb) motion_grad(l, b, dj, xs, ws + 2 * m, ws + 5 * m, il, gc, l->motion + 12 * i);
		float *restrict acc = l->acc + i * N;
		const float mom = l->momentum;
		for (int k = 0; k < n; k++) acc[k] = mom * acc[k] + g[k];
	}
}

static void max_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const size_t n = (size_t)l->d[2];
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const float *s = l->step + i * n;
		v4f v = { 0 };
		size_t k = 0;
		for (; k + 4 <= n; k += 4) { const v4f x = v4_abs(v4_load(s + k)); v = v4_pick(x > v, x, v); }
		float m = 0;
		for (int q = 0; q < 4; q++) m = v[q] > m ? v[q] : m;
		for (; k < n; k++) m = fabsf(s[k]) > m ? fabsf(s[k]) : m;
		l->ssd[i] = (double)m;
	}
}
static void update_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const size_t n = (size_t)l->d[2];
	(void)ws;
	for (size_t k = i0 * n; k < i1 * n; k++) l->u[k] -= l->step[k] * l->scale;
}

static inline float flux(float d, float inv) {
	const float t = d * inv;
	return d / sqrtf(1.0f + t * t);
}
// One Perona-Malik step across PE.
static void denoise_task(size_t i0, size_t i1, void *arg, void *ws) {
	const level *l = (const level *)arg;
	const int n = l->d[2], d0 = l->d[0], d1 = l->d[1];
	const float inv = 1.0f / l->delta;
	(void)ws;
	for (size_t q = i0; q < i1; q++) {
		const int i = (int)(q / (size_t)d1), j = (int)(q % (size_t)d1);
		const float *u = l->in + q * (size_t)n;
		// a neighbor outside is the voxel itself: no flux
		const float *up = i < d0 - 1 ? u + (size_t)d1 * (size_t)n : u, *dn = i ? u - (size_t)d1 * (size_t)n : u;
		const float *rt = j < d1 - 1 ? u + n : u, *lf = j ? u - n : u;
		float *restrict o = l->out + q * (size_t)n;
		for (int k = 0; k < n; k++)
			o[k] = u[k] + 0.2f * (flux(up[k] - u[k], inv) - flux(u[k] - dn[k], inv) + flux(rt[k] - u[k], inv) - flux(u[k] - lf[k], inv));
	}
}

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

// Adam. G: 3 x 4 gradient in the matrix, image axes.
static void rigid_step(const sc_geom *g, rigid *r, const double G[12], double dR[3][9]) {
	double gr[5] = { 0 };
	for (int k = 0; k < 3; k++)
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++) gr[k] += (G[4 * i + j] - G[4 * i + 3] * r->center[j]) * dR[k][3 * i + j];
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
	while (it < s->steps * o->max_scale) {
		double A[16], dR[3][9];
		if (rg) {
			rigid_matrix(g, rg, A, dR);
			for (int i = 0; i < 3; i++) {
				for (int j = 0; j < 3; j++) l->M[4 * i + j] = A[4 * g->ax[i] + g->ax[j]];
				l->M[4 * i + 3] = A[4 * g->ax[i] + 3];
			}
		}
		if (!sc_parallel(p, nl, grad_task, l, grad_ws(l->d[2]))) return 0;
		ssd = 0;
		for (size_t i = 0; i < nl; i++) ssd += l->ssd[i];
		ssd /= den;
		if (rg) {
			double G[12] = { 0 };
			for (size_t i = 0; i < nl; i++)
				for (int q = 0; q < 12; q++)
					G[4 * g->ax[q / 4] + (q % 4 < 3 ? g->ax[q % 4] : 3)] += l->motion[12 * i + (size_t)q];
			rigid_step(g, rg, G, dR);
		}
		if (!sc_gauss_into_f(l->acc, l->step, tmp, l->d, sig, g->pos, SC_NEAREST, p)) return 0;
		sc_parallel(p, nl, max_task, l, 0);
		double top = 0;
		for (size_t i = 0; i < nl; i++) top = sc_max(top, l->ssd[i]);
		l->scale = top > 1e-12 ? (float)s->max_step / (float)top : 1.0f;
		sc_parallel(p, nl, update_task, l, 0);
		it++;
		if (it % DENOISE_EVERY == 0)
			for (int k = 0; k < DENOISE_ITERS; k++) { // an even count, so u ends where it began
				l->in = k % 2 ? tmp : l->u;
				l->out = k % 2 ? l->u : tmp;
				sc_parallel(p, nl, denoise_task, l, 0);
			}
		if (ssd < best * (1.0 - TOL)) { best = ssd; since = 0; }
		else if (++since >= o->patience) break;
	}
	*nit = it;
	return 1;
}

sc_status sc_fluid(const sc_geom *g, const double *a, const double *b, double *field, const sc_fluid_opts *o,
                   sc_pool *p, double A[16], int *nit) {
	const size_t nv = g->nv, nl = g->nline;
	double mean = 0, mb = 0;
	for (size_t i = 0; i < nv; i++) { mean += a[i]; mb += b[i]; }
	mean = 0.5 * (mean + mb) / (double)nv;
	if (!(mean > 0)) return SC_ERR_DATA;
	const double sf = 100.0 / mean;
	const int joint = o->center != NULL;

	float *f = SC_NEW(float, (joint ? 10 : 9) * nv + 2 * nl);
	double *t = SC_NEW(double, 2 * nv + (joint ? 13 : 1) * nl);
	sc_status st = SC_ERR_MEM;
	if (!f || !t) goto done;
	float *as = f, *bs = as + nv, *u = bs + nv, *lu = u + nv, *acc = lu + nv, *step = acc + nv, *tmp = step + nv;
	float *ca = tmp + nv, *vol = ca + 2 * (nv + nl);
	for (size_t i = 0; i < nv; i++) { as[i] = (float)(a[i] * sf); bs[i] = (float)(b[i] * sf); u[i] = (float)field[i]; }
	rigid rg = { .center = o->center };

	for (int v = 0; v < o->nlv; v++) {
		const sc_level *s = &o->lv[v];
		level l = { .u = lu, .acc = acc, .step = step, .ca = ca, .ssd = t + 2 * nv,
		            .vol = vol, .vd = g->d, .motion = t + 2 * nv + nl };
		double sig[3], full[3];
		for (int q = 0; q < 3; q++) {
			full[q] = sc_fwhm_sigma(s->fwhm) / g->vox[q];
			sig[q] = full[q] / s->ss;
			l.spacing[q] = g->vox[q];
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
			sc_block_mean_f(src[q], g->d, s->ss, lu);
			ok = sc_gauss_f(lu, tmp, l.d, sig, g->pos, SC_NEAREST, p);
			if (q == 2) break;
			l.in = lu;
			l.out = q ? ca + lv + ln : ca;
			sc_parallel(p, ln, cdf_task, &l, 0);
		}
		if (!ok) goto done;
		for (size_t i = 0; i < lv; i++) lu[i] /= (float)s->ss;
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
			if (!sc_upsample_f(lu, l.d, s->ss, u, g->d, p)) goto done;
			for (size_t i = 0; i < nv; i++) u[i] *= (float)s->ss;
		} else memcpy(u, lu, nv * sizeof(float));
	}
	for (size_t i = 0; i < nv; i++) field[i] = (double)u[i];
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
		val[m] = s * y[i] + c * i;
		wt[m++] = 1;
		while (m > 1 && val[m - 2] >= val[m - 1]) {
			val[m - 2] = (val[m - 2] * wt[m - 2] + val[m - 1] * wt[m - 1]) / (wt[m - 2] + wt[m - 1]);
			wt[m - 2] += wt[m - 1];
			m--;
		}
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

// Projection of a line onto |y[i+1] - y[i]| <= FOLD_BOUND. Returns 1 if changed. ws: 6n.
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
