// sc_filt.inc -- filters compiled for float and double (REAL, NAME).

typedef REAL NAME(four) __attribute__((vector_size(4 * sizeof(REAL))));

// out[k] = w[0] a[0][k] + sum over j of w[j] (a[j][k] + b[j][k]), summed in double without FMA: the same bits as scipy.
static void NAME(weigh)(REAL *restrict out, const REAL *const *a, const REAL *const *b, const double *w, int r, int m) {
	int k = 0;
	for (; k + 8 <= m; k += 8) { // sums stay in registers
		NAME(four) x0, x1, y0, y1;
#define GET(v, u, p) (memcpy(&v##u, (p) + k + 4 * u, sizeof(v##u)), __builtin_convertvector(v##u, wide))
		wide s0 = GET(x, 0, a[0]) * w[0], s1 = GET(x, 1, a[0]) * w[0];
		for (int j = 1; j <= r; j++) {
			s0 += (GET(x, 0, a[j]) + GET(y, 0, b[j])) * w[j];
			s1 += (GET(x, 1, a[j]) + GET(y, 1, b[j])) * w[j];
		}
#undef GET
		x0 = __builtin_convertvector(s0, NAME(four));
		x1 = __builtin_convertvector(s1, NAME(four));
		memcpy(out + k, &x0, sizeof(x0));
		memcpy(out + k + 4, &x1, sizeof(x1));
	}
	for (; k < m; k++) {
		double s = w[0] * (double)a[0][k];
		for (int j = 1; j <= r; j++) s += w[j] * ((double)a[j][k] + (double)b[j][k]);
		out[k] = (REAL)s;
	}
}

typedef struct { const REAL *src; REAL *dst; const double *w; int r, n, m, border; size_t inner; } NAME(gctx);

// Unit: one row of m contiguous samples for every position along the filtered axis.
static void NAME(gauss_rows)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(gctx) *c = (const NAME(gctx) *)arg;
	const size_t per = c->inner / (size_t)c->m;
	const REAL **a = (const REAL **)ws, **b = a + c->r + 1;
	for (size_t u = i0; u < i1; u++) {
		const size_t base = (u / per) * c->inner * (size_t)c->n + (u % per) * (size_t)c->m;
		for (int i = 0; i < c->n; i++) {
			for (int j = 0; j <= c->r; j++) {
				a[j] = c->src + base + (size_t)border_index(i - j, c->n, c->border) * c->inner;
				b[j] = c->src + base + (size_t)border_index(i + j, c->n, c->border) * c->inner;
			}
			NAME(weigh)(c->dst + base + (size_t)i * c->inner, a, b, c->w, c->r, c->m);
		}
	}
}

static void NAME(gauss_line)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(gctx) *c = (const NAME(gctx) *)arg;
	const int n = c->n, r = c->r;
	const REAL **a = (const REAL **)ws, **b = a + r + 1;
	REAL *pad = (REAL *)(b + r + 1);
	for (int j = 0; j <= r; j++) { a[j] = pad + r - j; b[j] = pad + r + j; }
	for (size_t u = i0; u < i1; u++) {
		const REAL *s = c->src + u * (size_t)n;
		memcpy(pad + r, s, (size_t)n * sizeof(REAL));
		for (int j = 1; j <= r; j++) {
			pad[r - j] = s[border_index(-j, n, c->border)];
			pad[r + n - 1 + j] = s[border_index(n - 1 + j, n, c->border)];
		}
		NAME(weigh)(c->dst + u * (size_t)n, a, b, c->w, r, n);
	}
}

static int NAME(gauss)(const REAL *v, REAL *out, REAL *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p) {
	const REAL *src = v;
	REAL *dst = tmp;
	if (v != out) {
		const int passes = (sigma[0] > 1e-15) + (sigma[1] > 1e-15) + (sigma[2] > 1e-15);
		if (passes % 2) dst = out;
	}
	const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2];
	for (int q = 0; q < 3; q++) {
		const int ax = order[q];
		if (!(sigma[ax] > 1e-15)) continue;
		const int r = (int)(4.0 * sigma[ax] + 0.5);
		double *w = gauss_kernel(sigma[ax], r);
		if (!w) return 0;
		const size_t inner = ax == 2 ? 1 : ax == 1 ? (size_t)d[2] : (size_t)d[1] * (size_t)d[2];
		const size_t rows = 2 * ((size_t)r + 1) * sizeof(REAL *); // pointers to them
		NAME(gctx) c = { src, dst, w, r, d[ax], d[2], border, inner };
		const int ok = ax == 2
			? sc_parallel(p, nv / (size_t)d[2], NAME(gauss_line), &c, rows + sizeof(REAL) * (size_t)(d[2] + 2 * r))
			: sc_parallel(p, nv / ((size_t)d[ax] * (size_t)d[2]), NAME(gauss_rows), &c, rows);
		free(w);
		if (!ok) return 0;
		src = dst;
		dst = dst == tmp ? out : tmp;
	}
	if (src != out) memcpy(out, src, nv * sizeof(REAL));
	return 1;
}

int NAME(sc_gauss)(REAL *v, REAL *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p) {
	return NAME(gauss)(v, v, tmp, d, sigma, order, border, p);
}

// Blocks past the end repeat the edge samples.
void NAME(sc_block_mean)(const REAL *v, const int d[3], int ss, REAL *out) {
	int o[3];
	sc_block_dims(d, ss, o);
	const double inv = 1.0 / ((double)ss * ss * ss);
	for (int i = 0; i < o[0]; i++)
		for (int j = 0; j < o[1]; j++)
			for (int k = 0; k < o[2]; k++) {
				double acc = 0;
				for (int a = 0; a < ss; a++) {
					const int x = i * ss + a < d[0] ? i * ss + a : d[0] - 1;
					for (int b = 0; b < ss; b++) {
						const int y = j * ss + b < d[1] ? j * ss + b : d[1] - 1;
						const REAL *row = v + ((size_t)x * (size_t)d[1] + (size_t)y) * (size_t)d[2];
						for (int c = 0; c < ss; c++) acc += (double)row[k * ss + c < d[2] ? k * ss + c : d[2] - 1];
					}
				}
				*out++ = (REAL)(acc * inv);
			}
}

typedef struct { const REAL *src; REAL *dst; const int *sd, *dd; const axis_table *t; } NAME(tctx);

static void NAME(tri_planes)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(tctx) *c = (const NAME(tctx) *)arg;
	const int *sd = c->sd, *dd = c->dd;
	(void)ws;
	for (size_t i = i0; i < i1; i++) {
		const double x1 = c->t[0].w[i], x0 = 1 - x1;
		for (int j = 0; j < dd[1]; j++) {
			const double y1 = c->t[1].w[j], y0 = 1 - y1;
			REAL *d = c->dst + (i * (size_t)dd[1] + (size_t)j) * (size_t)dd[2];
#define ROW(a, b) (c->src + ((size_t)c->t[0].i[a][i] * (size_t)sd[1] + (size_t)c->t[1].i[b][j]) * (size_t)sd[2])
			const REAL *p00 = ROW(0, 0), *p01 = ROW(0, 1), *p10 = ROW(1, 0), *p11 = ROW(1, 1);
#undef ROW
			const int out2 = c->t[0].out[i] || c->t[1].out[j];
			for (int k = 0; k < dd[2]; k++) {
				const int a = c->t[2].i[0][k], b = c->t[2].i[1][k];
				const double z1 = c->t[2].w[k], z0 = 1 - z1;
				const double v = x0 * (y0 * (z0 * (double)p00[a] + z1 * (double)p00[b]) + y1 * (z0 * (double)p01[a] + z1 * (double)p01[b]))
				               + x1 * (y0 * (z0 * (double)p10[a] + z1 * (double)p10[b]) + y1 * (z0 * (double)p11[a] + z1 * (double)p11[b]));
				d[k] = out2 || c->t[2].out[k] ? (REAL)0 : (REAL)v;
			}
		}
	}
}

int NAME(sc_upsample)(const REAL *v, const int cd[3], int ss, REAL *out, const int d[3], sc_pool *p) {
	axis_table t[3];
	int ok = tables(t, d);
	for (int a = 0; ok && a < 3; a++)
		for (int i = 0; i < d[a]; i++) {
			double x = (i - 0.5 * (ss - 1)) / ss;
			x = x < 0 ? 0 : x > cd[a] - 1 ? cd[a] - 1 : x;
			table_set(&t[a], i, x, cd[a]);
		}
	NAME(tctx) c = { v, out, cd, d, t };
	if (ok) ok = sc_parallel(p, (size_t)d[0], NAME(tri_planes), &c, 0);
	tables_free(t);
	return ok;
}
