// sc_field.c -- field of an opposite-PE pair: motion between the two images
// (Stage 0), their smooth gain ratio (Stage 1), then Stages 2 to 4.
#include "sc_core.h"

sc_status sc_geom_init(sc_geom *g, const int dim[3], const double vox[3], int pe_axis) {
	if (pe_axis < 0 || pe_axis > 2) return SC_ERR_ARG;
	const size_t s[3] = { 1, (size_t)dim[0], (size_t)dim[0] * (size_t)dim[1] };
	int p = 0;
	for (int a = 0; a < 3; a++) {
		if (dim[a] < 2 || !(vox[a] > 0.01 && vox[a] < 500)) return SC_ERR_ARG; // mm
		const int q = a == pe_axis ? 2 : p++;
		g->ax[q] = a;
		g->pos[a] = q;
		g->d[q] = dim[a];
		g->fs[q] = s[a];
		g->vox[q] = vox[a];
	}
	g->nline = (size_t)g->d[0] * (size_t)g->d[1];
	g->nv = g->nline * (size_t)g->d[2];
	return SC_OK;
}

// NumPy averages unscaled float32 b0s in float32. Divide only on the last volume.
void sc_add_b0(const sc_series *s, size_t nv, const double *v, double *sum, int count) {
	if (s->datatype == 16 && s->slope == 1 && s->inter == 0) {
		if (count > 1) for (size_t i = 0; i < nv; i++) sum[i] = ((float)sum[i] + (float)v[i]) / count;
		else for (size_t i = 0; i < nv; i++) sum[i] = (float)sum[i] + (float)v[i];
	} else {
		if (count > 1) for (size_t i = 0; i < nv; i++) sum[i] = (sum[i] + v[i]) / count;
		else for (size_t i = 0; i < nv; i++) sum[i] += v[i];
	}
}

// Element-wise passes over a volume, in parallel: each element as the serial loop would compute it.
enum { M_CLIP2, M_SCALE, M_GAIN, M_SUM, M_FLOAT, M_FLOAT_POS };
typedef struct { int op; const double *a, *b; double *x, *y, f; } emap;
static void map_task(size_t i0, size_t i1, void *arg, void *ws) {
	const emap *m = (const emap *)arg;
	const double *a = m->a, *b = m->b;
	double *x = m->x, *y = m->y;
	(void)ws;
	switch (m->op) {
	case M_CLIP2: for (size_t i = i0; i < i1; i++) { x[i] = sc_max(a[i], 0); y[i] = sc_max(b[i], 0); } break;
	case M_SCALE: for (size_t i = i0; i < i1; i++) x[i] = a[i] * m->f; break;
	case M_GAIN: for (size_t i = i0; i < i1; i++) { x[i] *= exp(-0.5 * a[i]); y[i] *= exp(0.5 * a[i]); } break;
	case M_SUM: for (size_t i = i0; i < i1; i++) x[i] = a[i] + b[i]; break;
	case M_FLOAT: for (size_t i = i0; i < i1; i++) x[i] = (double)(float)a[i]; break;
	case M_FLOAT_POS: for (size_t i = i0; i < i1; i++) x[i] = x[i] > 0 ? (double)(float)x[i] : 0; break;
	}
}
static void map(sc_pool *p, size_t n, int op, const double *a, const double *b, double *x, double *y, double f) {
	emap m = { op, a, b, x, y, f };
	sc_parallel(p, n, map_task, &m, 0);
}

void sc_opts_default(sc_opts *o) { *o = (sc_opts){ 1.5, 1, 1, 1, 1.0, 0 }; }

void sc_result_free(sc_result *r) {
	free(r->field);
	free(r->field_minus);
	free(r->field_unscaled);
	memset(r, 0, sizeof(*r));
}

static double sc_head_threshold(const double *v, size_t n, sc_pool *p) {
	return 0.075 * sc_percentile_of(v, n, 99, p);
}

// M = diag(left) A diag(right), with the axes in PE-last order.
void sc_pos_affine(const sc_geom *g, const double A[16], const double left[3], const double right[3], double M[16]) {
	memset(M, 0, 16 * sizeof(double));
	M[15] = 1;
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) M[4 * i + j] = left[i] * A[4 * g->ax[i] + g->ax[j]] * right[j];
		M[4 * i + 3] = left[i] * A[4 * g->ax[i] + 3];
	}
}

static void voxel_affine(const sc_geom *g, const double A[16], double M[16]) {
	const double inv[3] = { 1 / g->vox[0], 1 / g->vox[1], 1 / g->vox[2] };
	sc_pos_affine(g, A, inv, g->vox, M);
}

sc_status sc_minus_to_plus(const sc_geom *g, const double A[16], double *vol, sc_pool *pool) {
	double M[16], *t = SC_NEW(double, g->nv);
	if (!t) return SC_ERR_MEM;
	voxel_affine(g, A, M);
	map(pool, g->nv, M_FLOAT, vol, NULL, t, NULL, 0);
	const int ok = sc_spline_affine(t, g->d, M, 1, vol, pool);
	map(pool, g->nv, M_FLOAT_POS, NULL, NULL, vol, NULL, 0); // cubic overshoot
	free(t);
	return ok ? SC_OK : SC_ERR_MEM;
}

// The field as seen in the PE- frame, invertible again after the resampling.
double *sc_minus_field(const sc_geom *g, const double A[16], const double *field, sc_pool *pool) {
	double M[16], *out = SC_NEW(double, g->nv);
	voxel_affine(g, A, M);
	if (out && sc_inv4(M, M) && sc_spline_affine(field, g->d, M, 0, out, pool) && sc_project_bound(g, out, 0) >= 0) return out;
	free(out);
	return NULL;
}

// ---------------------------------------------------------------- Stage 0

static sc_status align(const sc_geom *g, const double *a, const double *b, sc_pool *pool, sc_result *r) {
	double *buf = (double *)calloc(3 * g->nv, sizeof(double));
	if (!buf) return SC_ERR_MEM;
	double *ac = buf, *bc = buf + g->nv, *f = bc + g->nv, c[3] = { 0, 0, 0 }, center[3];
	map(pool, g->nv, M_CLIP2, a, b, ac, bc, 0);
	const double thr = sc_head_threshold(ac, g->nv, pool);
	size_t n = 0, q = 0;
	for (int i = 0; i < g->d[0]; i++)
		for (int j = 0; j < g->d[1]; j++)
			for (int k = 0; k < g->d[2]; k++, q++)
				if (ac[q] > thr) { c[0] += i; c[1] += j; c[2] += k; n++; }
	for (int i = 0; i < 3; i++) center[g->ax[i]] = (n ? c[i] / (double)n : (g->d[i] - 1) / 2.0) * g->vox[i];
	const sc_fluid_opts o = { sc_schedule, 2, 0.0, 0.9, 15, 4, 0, center, 0, 2 };
	const sc_status st = isnan(thr) ? SC_ERR_MEM : sc_fluid(g, ac, bc, f, &o, pool, r->A, NULL);
	free(buf);
	if (st) return st;
	double t2 = 0;
	for (int i = 0; i < 3; i++) {
		const double *R = r->A + 4 * i, t = R[0] * center[0] + R[1] * center[1] + R[2] * center[2] + R[3] - center[i];
		t2 += t * t;
	}
	r->motion_mm = sqrt(t2);
	r->motion_deg = acos(sc_max(-1, sc_min(1, (r->A[0] + r->A[5] + r->A[10] - 1) / 2))) * 180 / SC_PI;
	r->moved = !(r->motion_mm < 0.3 && r->motion_deg < 0.15);
	return SC_OK;
}

// ---------------------------------------------------------------- Stages 2-4

static sc_status estimate(const sc_geom *g, const double *a, const double *b, const sc_opts *o, sc_pool *pool, double *field, int nifti_inputs) {
	double *buf = SC_NEW(double, 3 * g->nv);
	unsigned char *valid = SC_NEW(unsigned char, g->nline);
	sc_status st = SC_ERR_MEM;
	if (buf && valid) {
		double *ac = buf, *bc = buf + g->nv, *f0 = bc + g->nv;
		map(pool, g->nv, M_CLIP2, a, b, ac, bc, 0);
		// moveaxis(..., pe, -1).reshape(-1, n) leaves strided lines only for C-order PE=i.
		const int contiguous = g->ax[2] == 0 ? nifti_inputs : 2;
		st = sc_column_ot((int)g->nline, g->d[2], ac, bc, contiguous, pool, f0, valid);
		if (!st) st = sc_charbonnier(f0, valid, g->d, o->tau, pool, field);
		const sc_fluid_opts fo = { sc_schedule, 4, 1.0, 0.95, 15, 4, 1, NULL, o->gpu, nifti_inputs };
		if (!st && o->refine)
			st = sc_fluid(g, ac, bc, field, &fo, pool, NULL, NULL);
	}
	free(buf);
	free(valid);
	return st;
}

// ---------------------------------------------------------------- Stage 1

sc_status sc_gain(const sc_geom *g, const double *a, const double *b, const sc_opts *o, sc_pool *pool, double *log_gain, double *rms, int nifti_inputs) {
	int dim[3], cd[3];
	double vox[3], sig[3];
	sc_geom h;
	sc_block_dims(g->d, 2, cd);
	for (int i = 0; i < 3; i++) { dim[g->ax[i]] = cd[i]; vox[g->ax[i]] = 2 * g->vox[i]; }
	const sc_status bad = sc_geom_init(&h, dim, vox, g->ax[2]);
	if (bad) return bad;
	double *buf = SC_NEW(double, 6 * h.nv);
	unsigned char *m = SC_NEW(unsigned char, h.nv);
	sc_status st = SC_ERR_MEM;
	if (!buf || !m) goto done;
	double *ca = buf, *cb = ca + h.nv, *f = cb + h.nv, *lr = f + h.nv, *den = lr + h.nv, *tmp = den + h.nv;
	sc_block_mean_d(a, g, 2, nifti_inputs > 0, ca, pool);
	sc_block_mean_d(b, g, 2, nifti_inputs == 2, cb, pool);
	if ((st = estimate(&h, ca, cb, o, pool, f, nifti_inputs))) goto done;
	st = SC_ERR_MEM;
	if (!sc_pullback(&h, ca, f, 1, 0, ca, pool) || !sc_pullback(&h, cb, f, -1, 0, cb, pool)) goto done;
	for (size_t i = 0; i < h.nv; i++) tmp[i] = 0.5 * (ca[i] + cb[i]);
	double thr = sc_head_threshold(tmp, h.nv, pool);
	if (isnan(thr)) goto done;
	for (size_t i = 0; i < h.nv; i++) m[i] = tmp[i] > thr;
	if (!sc_erode(m, h.d, 3)) goto done;
	for (size_t i = 0; i < h.nv; i++) {
		den[i] = m[i];
		lr[i] = m[i] ? log(sc_max(ca[i], 1e-6) / sc_max(cb[i], 1e-6)) : 0;
	}
	for (int i = 0; i < 3; i++) sig[i] = sc_fwhm_sigma(24.0) / h.vox[i];
	if (!sc_gauss_d(den, tmp, h.d, sig, h.pos, SC_REFLECT, pool) || !sc_gauss_d(lr, tmp, h.d, sig, h.pos, SC_REFLECT, pool)) goto done;
	// a masked mean that tapers to 0 away from the head
	for (size_t i = 0; i < h.nv; i++) lr[i] = lr[i] / sc_max(den[i], 1e-3) * sc_min(sc_max(den[i] / 0.2, 0), 1);
	if (!sc_upsample_d(lr, h.d, 2, log_gain, g->d, pool)) goto done;

	double *sum = SC_NEW(double, g->nv), ss = 0;
	if (!sum) goto done;
	map(pool, g->nv, M_SUM, a, b, sum, NULL, 0);
	thr = sc_head_threshold(sum, g->nv, pool);
	size_t n = 0;
	for (size_t i = 0; i < g->nv; i++) if (sum[i] > thr) { ss += log_gain[i] * log_gain[i]; n++; }
	free(sum);
	if (isnan(thr)) goto done;
	*rms = sqrt(ss / (double)(n ? n : 1));
	st = SC_OK;
done:
	free(buf);
	free(m);
	return st;
}

static double positive_signal(const double *v, size_t n) {
	double sum = 0;
	for (size_t i = 0; i < n; i++) {
		if (!isfinite(v[i])) return 0;
		sum += sc_max(v[i], 0);
	}
	return sum;
}

sc_status sc_estimate(const sc_geom *g, const double *plus, const double *minus, const sc_opts *o, sc_pool *pool, sc_result *r) {
	const size_t nv = g->nv, bytes = nv * sizeof(double);
	memset(r, 0, sizeof(*r));
	if (!(o->field_scale > 0 && isfinite(o->field_scale))) return SC_ERR_ARG;
	const double sa = positive_signal(plus, nv), sb = positive_signal(minus, nv);
	if (!sa || !sb) return SC_ERR_DATA;
	// DIPY PR #4393: match total positive signal before fitting motion or distortion.
	const double ratio = o->gain ? sa / sb : 1;
	if (!(ratio > 0 && isfinite(ratio))) return SC_ERR_DATA;
	sc_status st = SC_ERR_MEM;
	double *buf = SC_NEW(double, 3 * nv);
	r->field = SC_NEW(double, nv);
	if (!buf || !r->field) goto fail;
	double *a = buf, *b = a + nv, *lg = b + nv;
	memcpy(a, plus, bytes);
	if (ratio == 1) memcpy(b, minus, bytes);
	else map(pool, nv, M_SCALE, minus, NULL, b, NULL, ratio);
	if (o->align) {
		if ((st = align(g, a, b, pool, r))) goto fail;
		if (r->moved && (st = sc_minus_to_plus(g, r->A, b, pool))) goto fail;
	}
	// Resampling and gain correction create C-order arrays in DIPY.
	const int nifti_inputs = r->moved ? 1 : 2;
	if (o->gain) {
		if ((st = sc_gain(g, a, b, o, pool, lg, &r->rms_log_gain, nifti_inputs))) goto fail;
		map(pool, nv, M_GAIN, lg, NULL, a, b, 0);
	}
	if ((st = estimate(g, a, b, o, pool, r->field, o->gain ? 0 : nifti_inputs))) goto fail;
	st = SC_ERR_MEM;
	if (o->field_scale != 1) {
		r->field_unscaled = SC_NEW(double, nv);
		if (!r->field_unscaled) goto fail;
		memcpy(r->field_unscaled, r->field, bytes);
		if (!o->refine && sc_project_bound(g, r->field_unscaled, 0) < 0) goto fail;
		for (size_t i = 0; i < nv; i++) r->field[i] *= o->field_scale;
	}
	if ((o->field_scale != 1 || !o->refine) && sc_project_bound(g, r->field, 0) < 0) goto fail;
	if (r->moved && !(r->field_minus = sc_minus_field(g, r->A, r->field, pool))) goto fail;
	free(buf);
	return SC_OK;
fail:
	free(buf);
	sc_result_free(r);
	return st;
}
