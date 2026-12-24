// test_sucor.c -- checks that need no reference: known distortions are
// recovered, invariants hold, and results do not depend on the thread count.
// On x86 with AVX2 all of it runs twice, the second time with SSE2 alone.
#include <stdio.h>

#include "sc_core.h"

static int fails;
static void check(const char *what, double got, double limit) {
	const int ok = got <= limit; // false for NaN
	printf("  %s %-52s %.3g (limit %g)\n", ok ? "ok  " : "FAIL", what, got, limit);
	fails += !ok;
}

enum { NX = 28, NY = 32, NZ = 16, NT = 14 };
static const int dim[3] = { NX, NY, NZ };
static const double vox[3] = { 2, 2.2, 2.5 };

static double noise(uint64_t *s) { // uniform, +- 0.5
	*s = *s * 6364136223846793005u + 1442695040888963407u;
	return (double)(*s >> 11) * 0x1p-53 - 0.5;
}

// Head and field at voxel coordinates, PE = y.
static double head(double x, double y, double z) {
	x = 2 * x / (NX - 1) - 1; y = 2 * y / (NY - 1) - 1; z = 2 * z / (NZ - 1) - 1;
	const double r = sqrt(x * x / 0.5 + y * y / 0.6 + z * z / 0.7);
	return 600 / (1 + exp((r - 1) * 20)) * (1 + 0.5 * sin(9 * x) * cos(8 * y) * cos(5 * z));
}
static double bump(double x, double y, double z) {
	x = 2 * x / (NX - 1) - 1; y = 2 * y / (NY - 1) - 1.4; z = 2 * z / (NZ - 1) - 1;
	return 2.5 * exp(-(x * x + y * y + z * z) / 0.25) - 0.5 * x;
}

// Exercise both tile tails, scaling, signedness and a nonzero volume offset for PE=j.
static void load16_test(void) {
	enum { X = 13, Y = 11, Z = 3, N = X * Y * Z };
	const int shape[3] = { X, Y, Z };
	sc_geom g;
	sc_geom_init(&g, shape, vox, 1);
	uint16_t raw[2 * N];
	float out[N], stored[N];
	for (int i = 0; i < 2 * N; i++) raw[i] = (uint16_t)(i * 7919);
	for (int sign = 0; sign <= 1; sign++) for (int scale = 0; scale <= 1; scale++) {
		const sc_series s = { raw, sign ? 4 : 512, scale ? 0.45502403378486633 : 1, scale ? -1234.567 : 0, 2 };
		sc_load_f(&s, 1, &g, out);
		sc_store_f(&g, out, stored);
		int errors = 0;
		for (int x = 0; x < X; x++) for (int z = 0; z < Z; z++) for (int y = 0; y < Y; y++) {
			const int u = raw[N + x + X * (y + Y * z)];
			const int v = sign && u >= 32768 ? u - 65536 : u;
			const float expected = (float)(v * s.slope + s.inter);
			errors += out[(x * Z + z) * Y + y] != expected;
			errors += stored[x + X * (y + Y * z)] != expected;
		}
		check(sign ? (scale ? "scaled int16 load/store" : "int16 load/store")
		           : (scale ? "scaled uint16 load/store" : "uint16 load/store"), errors, 0);
	}
}

static void boundary_tests(void) {
	// A halved PE axis can have length one. Both remaining passes then have unit stride.
	const int d[3] = { 2, 9, 1 }, order[3] = { 0, 1, 2 };
	const double both[3] = { 0, 1, 1 }, rows[3] = { 0, 1, 0 };
	float x[18], y[18], tmp[18];
	for (int i = 0; i < 18; i++) x[i] = y[i] = (float)(i * i);
	check("singleton PE, fused Gaussian", !sc_gauss_f(x, tmp, d, both, order, SC_REFLECT, NULL) ||
	      !sc_gauss_f(y, tmp, d, rows, order, SC_REFLECT, NULL) || memcmp(x, y, sizeof(x)), 0);

	const sc_series b0 = { NULL, 16, 1, 0, 3 };
	double sum = 0;
	const double values[] = { 256, 0x1p-16, 1 };
	for (int i = 0; i < 3; i++) sc_add_b0(&b0, 1, values + i, &sum, i == 2 ? 3 : 0);
	check("float32 b0 mean", fabs(sum - 257.0f / 3), 0);

	// A float32 absolute coordinate rounds this subvoxel displacement to zero.
	enum { N = 2 * 2 * 136 };
	const int shape[3] = { 2, 136, 2 };
	const double I[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }, coef[4] = { 0 };
	sc_geom g;
	sc_geom_init(&g, shape, vox, 1);
	float raw[N] = { 0 }, fg[2 * N] = { 0 }, out[N];
	raw[129] = 1;
	fg[128] = 0x1p-20f;
	sc_joint_resample(&g, raw, fg, I, coef, NULL, out);
	check("small PE displacement at voxel 128", fabs(out[128] - fg[128]), 0);
	check("reject overflowing GP matrix before allocation", sc_gp_weights(NULL, NULL, NULL, 65536, NULL, NULL, NULL), 0);
}

// Match the serial b0 accumulation used by WASM, including float32 rounding.
static void mean_b0_test(sc_pool *pool) {
	enum { N = 11 * 9 * 5 };
	const int shape[3] = { 11, 9, 5 }, vols[3] = { 0, 2, 3 };
	float data[4 * N];
	for (int i = 0; i < 4 * N; i++) data[i] = (float)(i % 71) / 13;
	for (int pe = 0; pe < 3; pe++) {
		sc_geom g;
		sc_geom_init(&g, shape, vox, pe);
		for (int scaled = 0; scaled <= 1; scaled++) {
			const sc_series s = { data, 16, scaled ? 0.7 : 1, scaled ? -1.3 : 0, 4 };
			double tmp[N], expected[N] = { 0 }, got[N];
			for (int i = 0; i < 3; i++) {
				sc_load(&s, vols[i], &g, tmp);
				sc_add_b0(&s, N, tmp, expected, i == 2 ? 3 : 0);
			}
			check(scaled ? "scaled parallel b0 mean" : "float32 parallel b0 mean",
			      sc_mean_b0(&s, &g, vols, 3, pool, got) != SC_OK || memcmp(expected, got, sizeof(got)), 0);
		}
	}
}

static void suite(void) {
	load16_test();
	boundary_tests();
	sc_geom g;
	sc_pool *one = sc_pool_create(1), *four = sc_pool_create(4);
	mean_b0_test(four);
	uint64_t seed = 1;
	sc_geom_init(&g, dim, vox, 1);
	const size_t nv = g.nv;
	double *truth = SC_NEW(double, 5 * nv), *a = truth + nv, *b = a + nv, *img = b + nv, *t = img + nv;
	size_t q = 0;
	for (int p0 = 0; p0 < g.d[0]; p0++) for (int p1 = 0; p1 < g.d[1]; p1++) for (int k = 0; k < g.d[2]; k++, q++) {
		const int at[3] = { p0, p1, k };
		const double x = at[g.pos[0]], y = k, z = at[g.pos[2]];
		img[q] = head(x, y, z);
		truth[q] = bump(x, y, z);
	}

	puts("susceptibility");
	sc_pullback(&g, img, truth, -1, 0, a, one);
	sc_pullback(&g, img, truth, 1, 0, b, one);
	for (size_t i = 0; i < nv; i++) { a[i] = rint(a[i] + 4 * noise(&seed)); b[i] = rint(b[i] + 4 * noise(&seed)); }
	// Stage 2 decides ties by the last bit, so it must give the same bits everywhere
	unsigned char *valid = SC_NEW(unsigned char, g.nline);
	sc_column_ot((int)g.nline, g.d[2], a, b, 2, four, t, valid);
	uint64_t hash = 14695981039346656037u;
	for (size_t i = 0; i < nv; i++) { uint64_t bits; memcpy(&bits, t + i, 8); hash = (hash ^ bits) * 1099511628211u; }
	printf("       Stage 2 hash %016llx\n", (unsigned long long)hash);
	check("Stage 2 differs from the reference platform", hash != 0x45a8942d3635844bu, 0);
	free(valid);
	{ // empty tails: neither the order of the lines nor the PE direction may matter
		const double A[15] = { 1, 0, 0, 0, 0, 4, 4, 4, 4, 4, 1, 1, 0, 0, 0 }, B[15] = { 1, 0, 0, 0, 0, 4, 4, 4, 4, 4, 0, 1, 6, 0, 0 };
		double ra[15], rb[15], fa[15], fb[15], u[15], v[15], w[15], order = 0, flip = 0;
		unsigned char ok[3];
		for (int i = 0; i < 15; i++) {
			const int row = 10 - i / 5 * 5 + i % 5, pe = i / 5 * 5 + 4 - i % 5;
			ra[i] = A[row]; rb[i] = B[row]; fa[i] = A[pe]; fb[i] = B[pe];
		}
		sc_column_ot(3, 5, A, B, 2, one, u, ok);
		sc_column_ot(3, 5, ra, rb, 2, one, v, ok);
		sc_column_ot(3, 5, fa, fb, 2, one, w, ok);
		for (int i = 0; i < 15; i++) {
			order = sc_max(order, fabs(u[i] - v[10 - i / 5 * 5 + i % 5]));
			flip = sc_max(flip, fabs(u[i] + w[i / 5 * 5 + 4 - i % 5]));
		}
		check("Stage 2, lines reordered", order, 0);
		check("Stage 2, PE reversed", flip, 1e-15);
	}
	sc_opts o;
	sc_opts_default(&o);
	sc_result r, s;
	for (size_t i = 0; i < nv; i++) b[i] /= 3;
	check("estimate, status", sc_estimate(&g, a, b, &o, one, &r), 0);
	check("estimate with 4 threads, status", sc_estimate(&g, a, b, &o, four, &s), 0);
	check("fields differ with the thread count", memcmp(r.field, s.field, nv * sizeof(double)) != 0, 0);
	double err = 0, before = 0, bound = 0;
	for (size_t i = 0; i < nv; i++) {
		if (img[i] > 60) { err += pow(r.field[i] - truth[i], 2); before += pow(truth[i], 2); }
		if (i % (size_t)g.d[2]) bound = sc_max(bound, fabs(r.field[i] - r.field[i - 1]));
	}
	check("field error / field, rms in the head with 3:1 gain", sqrt(err / before), 0.15);
	check("steepest |du/dPE|", bound, 0.99 + 1e-12);
	for (int cubic = 0; cubic < 2; cubic++) {
		double worst = 0;
		sc_pullback(&g, a, r.field, 1, cubic, t, four);
		for (size_t l = 0; l < g.nline; l++) {
			double in = 0, out = 0;
			int zero_ends = fabs(a[l * (size_t)g.d[2]]) + fabs(a[(l + 1) * (size_t)g.d[2] - 1]) == 0;
			for (int k = 0; k < g.d[2]; k++) { in += sc_max(a[l * (size_t)g.d[2] + (size_t)k], 0); out += t[l * (size_t)g.d[2] + (size_t)k]; }
			if (zero_ends) worst = sc_max(worst, fabs(in - out) / sc_max(in, 1));
		}
		check(cubic ? "sum of a line, cubic" : "sum of a line, linear", worst, 1e-9);
	}
	sc_result_free(&r);
	sc_result_free(&s);

	{ // An oblique grid, and lines that start before the first sample with steps longer than a voxel
		const int od[3] = { 30, 28, 34 };
		const double affine[16] = { 1.9, .5, -.3, -20, -.45, 2.1, .4, -30, .35, -.3, 2.3, -40, 0, 0, 0, 1 };
		const double id[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 }, coef[4] = { .36, 0, 0, .4 }, none[4] = { 0 }, turn[3] = { .02, -.03, .025 };
		sc_geom og;
		sc_geom_init(&og, od, vox, 1);
		const int *d = og.d;
		float *f = SC_NEW(float, 5 * og.nv), *ramp = f + 2 * og.nv, *out = ramp + og.nv, *blob = out + og.nv;
		size_t at = 0;
		for (int i = 0; i < d[0]; i++) for (int j = 0; j < d[1]; j++) for (int k = 0; k < d[2]; k++, at++) {
			const double x = (i - .45 * d[0]) / 6, y = (j - .5 * d[1]) / 8, z = (k - .55 * d[2]) / 7;
			ramp[at] = (float)k;
			f[at] = .1f * (float)k;
			f[og.nv + at] = .1f;
			blob[at] = (float)(1000 * exp(-x * x - y * y - z * z - .4 * x * y));
		}
		sc_joint_resample(&og, ramp, f, id, coef, NULL, out);
		double worst = 0;
		const double kz = 1 + coef[3] / (d[2] / 2.0), last = d[2] - 1;
		for (size_t v = 0; v < og.nv; v++) {
			const double z = coef[0] - coef[3] + kz * (double)(v % (size_t)d[2]);
			const double to = sc_min(sc_max(z + .1 * sc_min(sc_max(z, 0), last), 0), last);
			worst = sc_max(worst, fabs((double)out[v] - to * kz * 1.1));
		}
		check("resampled ramp", worst, 2e-5);
		// the same for the eddy fit, against its first version, in double precision
		double k4[4];
		for (size_t v = 0; v < og.nv; v++) ramp[v] = 100 + 10 * sinf((float)(v % (size_t)d[2]) * .5f);
		sc_joint_resample(&og, ramp, NULL, id, coef, NULL, out);
		sc_fit_eddy(&og, ramp, out, k4);
		check("eddy fit, voxels", sc_max(fabs(k4[0] - 0.2187655), fabs(k4[3] - 0.7897772)), 1e-4);
		// a flat image holds no displacement: rounding must not look like contrast
		for (size_t v = 0; v < og.nv; v++) ramp[v] = 100.1f;
		sc_fit_eddy(&og, ramp, ramp, k4);
		check("eddy fit, flat image", fabs(k4[0]) + fabs(k4[1]) + fabs(k4[2]) + fabs(k4[3]), 0);
		double inv[16], R[9], T[16], M[16], want[16] = { [3] = .8, [7] = -1.1, [11] = .9, [15] = 1 };
		sc_rotation(turn, R, NULL);
		for (int v = 0; v < 9; v++) want[v / 3 * 4 + v % 3] = R[v];
		sc_inv4(affine, inv);
		sc_mul4(inv, want, T);
		sc_mul4(T, affine, M);
		sc_joint_resample(&og, blob, NULL, M, none, NULL, out);
		sc_fit_motion(&og, blob, out, d, affine, T);
		worst = 0;
		for (int v = 0; v < 12; v++) worst = sc_max(worst, fabs(T[v] - want[v]) / (v % 4 == 3 ? 50 : 1));
		check("rigid fit, oblique grid", worst, 5e-3);
		free(f);
	}

	// Non-multiple-of-4 PE length at both ss=1 (19) and ss=2 (10) catches chunk-boundary SIMD tail drift.
	{
		const int od[3] = { 17, 19, 13 };
		sc_geom og;
		sc_geom_init(&og, od, vox, 1);
		double *oa = SC_NEW(double, 3 * og.nv), *ob = oa + og.nv, *ou = ob + og.nv;
		size_t oq = 0;
		for (int i = 0; i < og.d[0]; i++) for (int j = 0; j < og.d[1]; j++) for (int k = 0; k < og.d[2]; k++, oq++) {
			const double x = (double)i * (NX - 1) / (od[0] - 1), y = (double)k * (NY - 1) / (od[1] - 1), z = (double)j * (NZ - 1) / (od[2] - 1);
			oa[oq] = head(x, y, z);
			ou[oq] = bump(x, y, z);
		}
		sc_pullback(&og, oa, ou, 1, 0, ob, one);
		sc_pullback(&og, oa, ou, -1, 0, oa, one);
		check("odd-PE fields differ with the thread count",
		      sc_estimate(&og, oa, ob, &o, one, &r) || sc_estimate(&og, oa, ob, &o, four, &s)
		      || memcmp(r.field, s.field, og.nv * sizeof(double)) != 0, 0);
		sc_result_free(&r);
		sc_result_free(&s);
		free(oa);
	}

	// analytic SSD gradient against central differences
	enum { L = 3, M = 24 };
	float ca[L * (M + 1)], cb[L * (M + 1)], u[L * M], gr[L * M], gt[L * M];
	double worst = 0, ssd[L], hi[L], lo[L];
	for (int l = 0; l < L; l++) {
		ca[l * (M + 1)] = cb[l * (M + 1)] = 0;
		for (int k = 0; k < M; k++) {
			ca[l * (M + 1) + k + 1] = ca[l * (M + 1) + k] + (float)(1 + sin(0.4 * k + l));
			cb[l * (M + 1) + k + 1] = cb[l * (M + 1) + k] + (float)(1 + cos(0.3 * k - l));
			u[l * M + k] = (float)(0.37 * sin(0.7 * k + l));
		}
	}
	sc_ssd_grad(ca, cb, u, L, M, 1, gr, ssd);
	for (int k = 0; k < M; k++) {
		const float h = 0.01f, keep = u[M + k];
		u[M + k] = keep + h; sc_ssd_grad(ca, cb, u, L, M, 1, gt, hi);
		u[M + k] = keep - h; sc_ssd_grad(ca, cb, u, L, M, 1, gt, lo);
		u[M + k] = keep;
		worst = sc_max(worst, fabs((hi[1] - lo[1]) / 0.02 - (double)gr[M + k]) / 4);
	}
	check("SSD gradient against differences", worst, 1e-3);

	puts("eddy currents and motion");
	double A[16] = { -2, 0, 0, 30, 0, 2.2, 0, -30, 0, 0, 2.5, -20, 0, 0, 0, 1 }, bvals[NT], bvecs[3 * NT], keep[3 * NT], Rm[NT][9], shift[NT][3], aff[16 * NT];
	float *raw = SC_NEW(float, (3 * NT + 2) * nv), *o1 = raw + nv * NT, *o4 = o1 + nv * NT, *still = o4 + nv * NT, *moved = still + nv;
	memset(truth, 0, nv * sizeof(double));
	for (int v = 0; v < NT; v++) {
		double w[3], tr[3], M4[16] = { 0 }, coef[4] = { 0 };
		bvals[v] = v % 7 ? 1000 : 0;
		const double ph = 2.4 * v, cz = (v % 7) / 7.0, sz = sqrt(1 - cz * cz);
		for (int i = 0; i < 3; i++) bvecs[i * NT + v] = v % 7 ? (i == 0 ? sz * cos(ph) : i == 1 ? sz * sin(ph) : cz) : 0;
		for (int i = 0; i < 3; i++) { w[i] = v ? 0.03 * noise(&seed) : 0; tr[i] = v ? noise(&seed) : 0; }
		for (int i = 0; i < 4; i++) coef[i] = v % 7 ? 1.2 * noise(&seed) : 0;
		memcpy(shift[v], tr, sizeof(tr));
		sc_rotation(w, Rm[v], NULL);
		for (int i = 0; i < 3; i++) {
			M4[4 * i + 3] = tr[i] + (g.d[i] - 1) / 2.0;
			for (int j = 0; j < 3; j++) { M4[4 * i + j] = Rm[v][3 * i + j]; M4[4 * i + 3] -= Rm[v][3 * i + j] * (g.d[j] - 1) / 2.0; }
		}
		M4[15] = 1;
		// one decay for all: registration takes contrast that varies in space for a shift
		for (size_t i = 0; i < nv; i++) still[i] = (float)(img[i] * exp(-bvals[v] * 5e-4));
		sc_joint_resample(&g, still, NULL, M4, coef, NULL, moved);
		for (int p0 = 0; p0 < g.d[0]; p0++) for (int p1 = 0; p1 < g.d[1]; p1++) for (int k = 0; k < g.d[2]; k++)
			raw[(size_t)v * nv + (size_t)p0 * g.fs[0] + (size_t)p1 * g.fs[1] + (size_t)k * g.fs[2]] =
				(float)((double)moved[((size_t)p0 * (size_t)g.d[1] + (size_t)p1) * (size_t)g.d[2] + (size_t)k] + 2 * noise(&seed));
	}
	// Both scaling parameters are finite, but converting the scaled voxel to float overflows.
	int16_t *integers = calloc(2 * nv, sizeof(*integers));
	integers[0] = INT16_MAX;
	const sc_series overflow = { integers, 4, 1e35, 0, 2 };
	check("reject scaled integer overflow", sc_eddy_series(&g, &overflow, bvals, bvecs, NULL, A, NULL, 1, four, o1, NULL, NULL) != SC_ERR_DATA, 0);
	free(integers);
	const sc_series in = { raw, 16, 1, 0, NT };
	memcpy(keep, bvecs, sizeof(keep));
	check("series, status", sc_eddy_series(&g, &in, bvals, bvecs, NULL, A, NULL, 3, one, o1, aff, NULL), 0);
	check("series with 4 threads, status", sc_eddy_series(&g, &in, bvals, keep, NULL, A, NULL, 3, four, o4, NULL, NULL), 0);
	check("series differ with the thread count", memcmp(o1, o4, nv * NT * sizeof(float)) || memcmp(keep, bvecs, sizeof(keep)), 0);
	// Shift of the head across PE, against the simulated one. Volumes meet at a
	// common position, not at the true one, so each is taken relative to the mean.
	err = before = 0;
	for (int p = 0; p < 2; p++) {
		double got[NT], mean_got = 0, mean_true = 0;
		const int ax = g.ax[p];
		for (int v = 0; v < NT; v++) {
			const double *m = aff + 16 * v;
			double c[3], y = m[4 * ax + 3];
			for (int i = 0; i < 3; i++) { c[i] = A[5 * i] * (dim[i] - 1) / 2.0 + A[4 * i + 3]; y += m[4 * ax + i] * c[i]; }
			got[v] = -(y - c[ax]) / A[5 * ax]; // voxels; the correction undoes the shift
			mean_got += got[v] / NT;
			mean_true += shift[v][p] / NT;
		}
		for (int v = 0; v < NT; v++) {
			err += pow(got[v] - mean_got - shift[v][p] + mean_true, 2);
			before += pow(shift[v][p] - mean_true, 2);
		}
	}
	check("error / motion across PE, rms", sqrt(err / before), 0.35);
	free(raw);
	free(truth);
	sc_pool_free(one);
	sc_pool_free(four);
}

static void identity_filter(void *arg, int j, int k, int m, double *re, double *im) {
	(void)arg; (void)j; (void)k; (void)m; (void)re; (void)im;
}

// Filters and FFTs do the same operations at any vector width: the same bits.
static void widths(void) {
	enum { N0 = 20, N1 = 27, N2 = 35 };
	const int d[3] = { N0, N1, N2 }, order[3] = { 0, 1, 2 };
	const double sigma[3] = { 1.5, 0.7, 2.2 };
	const size_t nv = (size_t)N0 * N1 * N2;
	double *v = SC_NEW(double, 8 * nv), *t = v + 2 * nv, *re = t + nv, *im = re + 2 * nv, *x = im + 2 * nv;
	float *f = SC_NEW(float, 4 * nv), *ft = f + 2 * nv;
	uint64_t seed = 3;
	sc_fft *fft = sc_fft_create(d);
	const size_t nb = sc_fft_bins(fft);
	for (size_t i = 0; i < nv; i++) v[i] = v[nv + i] = noise(&seed), f[i] = f[nv + i] = (float)noise(&seed), x[i] = noise(&seed);
	for (int level = 1; level >= 0; level--) {
		sc_simd(level);
		sc_gauss_d(v + (1 - level) * nv, t, d, sigma, order, SC_REFLECT, NULL);
		sc_gauss_f(f + (1 - level) * nv, ft, d, sigma, order, SC_NEAREST, NULL);
		sc_rfft3(fft, x, re + (1 - level) * nb, im + (1 - level) * nb, NULL);
	}
	sc_simd(1);
	check("Gaussian, double: AVX2 differs from SSE2", memcmp(v, v + nv, nv * sizeof(double)) != 0, 0);
	check("Gaussian, float: AVX2 differs from SSE2", memcmp(f, f + nv, nv * sizeof(float)) != 0, 0);
	check("FFT: AVX2 differs from SSE2", memcmp(re, re + nb, nb * sizeof(double)) != 0 || memcmp(im, im + nb, nb * sizeof(double)) != 0, 0);
	// Odd dimensions exercise incomplete vectors and clamped interpolation edges.
	int half[3], coarse[3];
	sc_half_dims(d, half);
	sc_block_dims(d, 2, coarse);
	const size_t nh = (size_t)half[0] * half[1] * half[2];
	for (int level = 0; level <= 1; level++) {
		sc_simd(level);
		check("half-grid resampling completed", !sc_half_f(f, d, ft + level * nh), 0);
		check("coarse-grid resampling completed", !sc_upsample_d(x, coarse, 2, v + level * nv, d, NULL), 0);
	}
	check("half-grid samples across widths", memcmp(ft, ft + nh, nh * sizeof(float)) != 0, 0);
	check("coarse-grid samples across widths", memcmp(v, v + nv, nv * sizeof(double)) != 0, 0);
	double dot[2], *filtered = SC_NEW(double, 2 * nv);
	for (int level = 0; level <= 1; level++) {
		sc_simd(level);
		check("FFT filter completed", !sc_fft_filter(fft, x, re, im, identity_filter, NULL, filtered + level * nv, dot + level, NULL), 0);
	}
	double norm = 0;
	for (size_t i = 0; i < nv; i++) norm += x[i] * x[i];
	check("identity FFT filter dot", fabs(dot[0] - norm) / norm, 1e-13);
	check("filtered FFT output across widths", memcmp(filtered, filtered + nv, nv * sizeof(double)) != 0, 0);
	check("filtered FFT dot relative difference", fabs(dot[0] - dot[1]) / dot[0], 1e-13);
	free(filtered);
	sc_fft_free(fft);
	free(v);
	free(f);
}

int main(void) {
	suite();
	if (sc_simd(-1)) {
		puts("SSE2 instead of AVX2");
		widths();
		sc_simd(0);
		suite();
		sc_simd(1);
	}
	printf(fails ? "%d FAILED\n" : "all passed\n", fails);
	return fails != 0;
}
