// sc_ot.c -- Stage 2, column-wise optimal transport.
//
// Where a cumulative sum is flat, rounding decides which end of the flat
// stretch a query returns. Matching DIPY there takes its exact arithmetic: NumPy's layout-dependent
// sums and no fused multiply-add (the Makefile turns contraction off).
#include "sc_core.h"

#define EPS 1e-8

void sc_edge_field(const double *u, int n, double *ue) {
	for (int e = 1; e < n; e++) ue[e] = 0.5 * (u[e - 1] + u[e]);
	ue[0] = n > 2 ? ue[1] : u[0];
	ue[n] = n > 2 ? ue[n - 1] : u[n - 1];
}

void sc_cdf_line(const double *rho, int n, double *cdf) {
	double acc = 0;
	cdf[0] = 0;
	for (int i = 0; i < n; i++) {
		if (rho[i] > 0) acc += rho[i];
		cdf[i + 1] = acc;
	}
}

// np.sum
static double pairwise_sum(const double *a, int n) {
	if (n > 128) {
		int h = n / 2;
		h -= h % 8;
		return pairwise_sum(a, h) + pairwise_sum(a + h, n - h);
	}
	double s = 0;
	int i = 0;
	if (n >= 8) {
		double r[8];
		memcpy(r, a, sizeof(r));
		for (i = 8; i < n - n % 8; i += 8)
			for (int k = 0; k < 8; k++) r[k] += a[i + k];
		s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
	}
	for (; i < n; i++) s += a[i];
	return s;
}

// Position at which cdf reaches each of the n + 1 non-decreasing masses. Zero and total mass map to the
// ends of the signal, also when the two totals round apart; other ties take the right end of the plateau.
static void inverse_cdf(const double *cdf, const double *masses, int n, double *out) {
	const double total = cdf[n];
	int left = 0, i = 0;
	for (; masses[i] < total && masses[i] != masses[n]; i++) {
		while (left < n - 1 && cdf[left + 1] <= masses[i]) left++;
		out[i] = left - 0.5 + (masses[i] - cdf[left]) / sc_max(cdf[left + 1] - cdf[left], EPS);
	}
	while (left < n && cdf[left] < total) left++;
	for (; i <= n; i++) out[i] = left - 0.5;
}

// Adds the mass of each voxel to the voxels its mapped interval covers.
static void pushforward(const double *rho, const double *t, int n, double *out) {
	const double top = n - 0.5;
	memset(out, 0, sizeof(double) * (size_t)n);
	for (int j = n - 1; j >= 0; j--) { // descending: numpy's order of addition
		const double x = sc_min(sc_max(0.5 * ((j - 0.5) + t[j]), -0.5), top);
		const double y = sc_min(sc_max(0.5 * ((j + 0.5) + t[j + 1]), -0.5), top);
		const double lo = sc_min(x, y), hi = sc_max(x, y), width = hi - lo, mass = sc_max(rho[j], 0);
		const int first = (int)floor(lo + 0.5);
		if (width <= EPS) {
			if (first < n) out[first] += mass;
			continue;
		}
		for (int k = first > 0 ? first - 1 : 0; k < n && k - 0.5 < hi; k++) {
			const double overlap = sc_min(hi, k + 0.5) - sc_max(lo, k - 0.5);
			if (overlap > 0) out[k] += mass * overlap / width;
		}
	}
}

typedef struct {
	int n;
	const double *a, *b;
	double *ma, *mb, *field;
	const unsigned char *valid;
	int contiguous;
} ot_ctx;

// NumPy uses a sequential sum when the PE samples are strided.
static double mass_sum(const double *a, int n, int contiguous) {
	if (contiguous) return pairwise_sum(a, n);
	double s = 0;
	for (int i = 0; i < n; i++) s += a[i];
	return s;
}

static void mass_task(size_t i0, size_t i1, void *arg, void *ws) {
	const ot_ctx *c = (const ot_ctx *)arg;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		c->ma[i] = mass_sum(c->a + i * (size_t)c->n, c->n, c->contiguous > 0);
		c->mb[i] = mass_sum(c->b + i * (size_t)c->n, c->n, c->contiguous > 1);
	}
}

static void scaled_cdf(const double *v, int n, double f, double *r, double *cdf) {
	for (int k = 0; k < n; k++) r[k] = v[k] * f;
	sc_cdf_line(r, n, cdf);
}

static void ot_task(size_t i0, size_t i1, void *arg, void *ws) {
	const ot_ctx *c = (const ot_ctx *)arg;
	const int n = c->n;
	const size_t m = (size_t)n + 1;
	double *ra = (double *)ws, *rb = ra + m, *pa = rb + m, *pb = pa + m;
	double *fa = pb + m, *fb = fa + m, *fm = fb + m, *ta = fm + m, *tb = ta + m;
	for (size_t i = i0; i < i1; i++) {
		double *u = c->field + i * (size_t)n;
		if (!c->valid[i]) { memset(u, 0, sizeof(double) * (size_t)n); continue; }
		const double ma = c->ma[i], mb = c->mb[i], mbar = 0.5 * (ma + mb);
		const double conf = sc_min(ma, mb) / sc_max(sc_max(ma, mb), EPS);
		scaled_cdf(c->a + i * (size_t)n, n, mbar / sc_max(ma, EPS), ra, fa);
		scaled_cdf(c->b + i * (size_t)n, n, mbar / sc_max(mb, EPS), rb, fb);
		// transport maps between the arms, and the density halfway along them
		inverse_cdf(fb, fa, n, ta);
		inverse_cdf(fa, fb, n, tb);
		pushforward(ra, ta, n, pa);
		pushforward(rb, tb, n, pb);
		for (int k = 0; k < n; k++) pa[k] = 0.5 * (pa[k] + pb[k]);
		const double mid = pairwise_sum(pa, n);
		if (mid > EPS)
			for (int k = 0; k < n; k++) pa[k] *= mbar / mid;
		sc_cdf_line(pa, n, fm);
		// half the difference of the maps from the midpoint to each arm
		inverse_cdf(fa, fm, n, ta);
		inverse_cdf(fb, fm, n, tb);
		for (int e = 0; e <= n; e++) ta[e] = 0.5 * (ta[e] - tb[e]);
		for (int k = 0; k < n; k++) u[k] = 0.5 * (ta[k] + ta[k + 1]) * conf;
	}
}

sc_status sc_column_ot(int nline, int n, const double *a, const double *b, int contiguous, sc_pool *p, double *field, unsigned char *valid) {
	const size_t N = (size_t)nline;
	double *buf = SC_NEW(double, 3 * N);
	if (!buf) return SC_ERR_MEM;
	ot_ctx c = { n, a, b, buf, buf + N, field, valid, contiguous };
	double *mass = buf + 2 * N;
	sc_parallel(p, N, mass_task, &c, 0);

	size_t m = 0;
	for (size_t i = 0; i < N; i++) {
		const double mx = sc_max(c.ma[i], c.mb[i]);
		if (mx > EPS) mass[m++] = mx;
	}
	const double floor_mass = m ? sc_percentile(mass, m, 1.0) : EPS;
	for (size_t i = 0; i < N; i++) valid[i] = sc_max(c.ma[i], c.mb[i]) > floor_mass;
	const int ok = sc_parallel(p, N, ot_task, &c, sizeof(double) * 9 * ((size_t)n + 1));
	free(buf);
	return ok ? SC_OK : SC_ERR_MEM;
}
