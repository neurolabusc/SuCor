// sucor_wasm.c -- flat entry points for JavaScript. sucor.js is their only caller.
#include <emscripten.h>

#include "../src/sc_core.h"

typedef struct {
	sc_geom g;
	sc_opts o;
	sc_result r;
	sc_pool *pool;
	double *pair[2]; // volumes the field is estimated from, PE last
} session;

#define API EMSCRIPTEN_KEEPALIVE

API session *sw_new(int nx, int ny, int nz, double vx, double vy, double vz, int pe, double tau, int refine, int align, int gain,
                    double scale, int threads) {
	session *s = (session *)calloc(1, sizeof(*s));
	if (!s) return NULL;
	s->o = (sc_opts){ tau, refine, align, gain, scale, 0 };
	const sc_status st = sc_geom_init(&s->g, (const int[3]){ nx, ny, nz }, (const double[3]){ vx, vy, vz }, pe);
	if (!st) {
		s->pair[0] = (double *)calloc(2 * s->g.nv, sizeof(double));
		s->pool = sc_pool_create(threads);
	}
	if (!s->pair[0] || !s->pool) { free(s->pair[0]); sc_pool_free(s->pool); free(s); return NULL; }
	s->pair[1] = s->pair[0] + s->g.nv;
	return s;
}

API void sw_free(session *s) {
	sc_result_free(&s->r);
	sc_pool_free(s->pool);
	free(s->pair[0]);
	free(s);
}

// Adds weight x volume to the image of a side: 0 PE+, 1 PE-.
API int sw_add(session *s, int side, const void *data, int type, double slope, double inter, int nt, int vol, double weight) {
	const sc_series in = { data, type, slope, inter, nt };
	double *v = SC_NEW(double, s->g.nv);
	if (!v) return SC_ERR_MEM;
	sc_load(&in, vol, &s->g, v);
	for (size_t i = 0; i < s->g.nv; i++) s->pair[side][i] += weight * v[i];
	free(v);
	return SC_OK;
}

API int sw_estimate(session *s) { return sc_estimate(&s->g, s->pair[0], s->pair[1], &s->o, s->pool, &s->r); }
API const double *sw_motion(const session *s) { return &s->r.motion_mm; } // then motion_deg

static const double *field_of(const session *s, int side) { return side && s->r.moved ? s->r.field_minus : s->r.field; }

// 0: field, 1: Jacobian, 2: compression, in the frame of a side.
API void sw_map(const session *s, int which, int side, float *out) {
	const sc_geom *g = &s->g;
	const double *f = field_of(s, side);
	if (which == 1) sc_jacobian(g, f, out);
	else if (which == 2) sc_compression(g, f, out);
	else sc_store(g, f, out);
	if (which == 1 && side) for (size_t i = 0; i < g->nv; i++) out[i] = 2 - out[i];
}

API int sw_uncertainty(session *s, int cubic, int samples, float *misfit, float *sd) {
	return sc_uncertainty(&s->g, s->pair[0], s->pair[1], &s->r, &s->o, cubic, samples, 0, s->pool, misfit, sd, NULL);
}

API int sw_apply(const session *s, int side, int cubic, int jacobian, const void *data, int type, double slope, double inter, int nt, float *out) {
	const sc_series in = { data, type, slope, inter, nt };
	return sc_apply(&s->g, field_of(s, side), side ? -1 : 1, cubic, jacobian, &in, s->pool, out);
}

// bvecs: 3 x N, rotated in place.
API int sw_eddy(const session *s, int side, const void *data, int type, double slope, double inter, int nt, const double *bvals,
                double *bvecs, const double *affine, int rounds, float *out, double *affines) {
	const sc_series in = { data, type, slope, inter, nt };
	double pre[16], *f = NULL;
	if (side) {
		if (!(f = SC_NEW(double, s->g.nv))) return SC_ERR_MEM;
		sc_eddy_minus(&s->g, &s->r, f, pre);
	}
	const int st = sc_eddy_series(&s->g, &in, bvals, bvecs, f ? f : s->r.field, affine, side && s->r.moved ? pre : NULL, rounds, s->pool, out, affines, NULL);
	free(f);
	return st;
}
