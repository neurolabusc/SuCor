// sc_filt.inc -- filters compiled for float and double (REAL, NAME).

typedef REAL NAME(two) __attribute__((vector_size(2 * sizeof(REAL))));
static inline pair NAME(get2)(const REAL *p) { NAME(two) x; memcpy(&x, p, sizeof(x)); return __builtin_convertvector(x, pair); }
static inline void NAME(put2)(REAL *p, pair v) { const NAME(two) x = __builtin_convertvector(v, NAME(two)); memcpy(p, &x, sizeof(x)); }

// out[k] = w[0] a[0][k] + sum over j of w[j] (a[j][k] + b[j][k]), outermost pairs first as in scipy.
// Pairs of doubles, which SSE2 and Neon hold in one register: wider vectors spill with GCC.
static void NAME(weigh)(REAL *restrict out, const REAL *const *a, const REAL *const *b, const double *w, int r, int m) {
	int k = 0;
	for (; k + 8 <= m; k += 8) { // sums stay in registers
		pair s[4];
		for (int q = 0; q < 4; q++) s[q] = NAME(get2)(a[0] + k + 2 * q) * w[0];
		for (int j = r; j > 0; j--) {
			const REAL *x = a[j] + k, *y = b[j] + k;
			for (int q = 0; q < 4; q++) s[q] = v4_fma(s[q], NAME(get2)(x + 2 * q) + NAME(get2)(y + 2 * q), w[j]);
		}
		for (int q = 0; q < 4; q++) NAME(put2)(out + k + 2 * q, s[q]);
	}
	for (; k + 2 <= m; k += 2) {
		pair s = NAME(get2)(a[0] + k) * w[0];
		for (int j = r; j > 0; j--) s = v4_fma(s, NAME(get2)(a[j] + k) + NAME(get2)(b[j] + k), w[j]);
		NAME(put2)(out + k, s);
	}
	for (; k < m; k++) {
		double s = w[0] * (double)a[0][k];
		for (int j = r; j > 0; j--) s = v4_fma(s, w[j], (double)a[j][k] + (double)b[j][k]);
		out[k] = (REAL)s;
	}
}

#ifdef SC_AVX2
typedef REAL NAME(four) __attribute__((vector_size(4 * sizeof(REAL))));
SC_AVX2_FN static inline quad NAME(get4)(const REAL *p) { NAME(four) x; memcpy(&x, p, sizeof(x)); return __builtin_convertvector(x, quad); }
SC_AVX2_FN static inline void NAME(put4)(REAL *p, quad v) { const NAME(four) x = __builtin_convertvector(v, NAME(four)); memcpy(p, &x, sizeof(x)); }
// The same sums, four doubles at a time.
SC_AVX2_FN static void NAME(weigh_avx2)(REAL *restrict out, const REAL *const *a, const REAL *const *b, const double *w, int r, int m) {
	int k = 0;
	for (; k + 16 <= m; k += 16) {
		quad s[4];
		for (int q = 0; q < 4; q++) s[q] = NAME(get4)(a[0] + k + 4 * q) * w[0];
		for (int j = r; j > 0; j--) {
			const REAL *x = a[j] + k, *y = b[j] + k;
			for (int q = 0; q < 4; q++) s[q] += (NAME(get4)(x + 4 * q) + NAME(get4)(y + 4 * q)) * w[j];
		}
		for (int q = 0; q < 4; q++) NAME(put4)(out + k + 4 * q, s[q]);
	}
	for (; k + 4 <= m; k += 4) {
		quad s = NAME(get4)(a[0] + k) * w[0];
		for (int j = r; j > 0; j--) s += (NAME(get4)(a[j] + k) + NAME(get4)(b[j] + k)) * w[j];
		NAME(put4)(out + k, s);
	}
	for (; k < m; k++) {
		double s = w[0] * (double)a[0][k];
		for (int j = r; j > 0; j--) s += w[j] * ((double)a[j][k] + (double)b[j][k]);
		out[k] = (REAL)s;
	}
}
#endif

typedef void (*NAME(weigher))(REAL *restrict, const REAL *const *, const REAL *const *, const double *, int, int);
typedef struct { const REAL *src; REAL *dst; const double *w; int r, n, axis, border, every, outer; size_t inner; NAME(weigher) weigh; double *umax; } NAME(gctx);

#ifdef SC_AVX2
SC_AVX2_FN static double NAME(row_max_abs_avx2)(const REAL *p, size_t n) {
	double top = 0;
	size_t k = 0;
	if (sizeof(REAL) == 4) {
		const float *pf = (const float *)p;
		const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
		__m256 vmax = _mm256_setzero_ps();
		for (; k + 8 <= n; k += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(pf + k), absmask));
		const __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
		const __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
		top = (double)_mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
	} else {
		const double *pd = (const double *)p;
		const __m256d absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
		__m256d vmax = _mm256_setzero_pd();
		for (; k + 4 <= n; k += 4) vmax = _mm256_max_pd(vmax, _mm256_and_pd(_mm256_loadu_pd(pd + k), absmask));
		const __m128d m2 = _mm_max_pd(_mm256_castpd256_pd128(vmax), _mm256_extractf128_pd(vmax, 1));
		double t2[2]; _mm_storeu_pd(t2, m2);
		top = t2[0] > t2[1] ? t2[0] : t2[1];
	}
	for (; k < n; k++) { const double a = fabs((double)p[k]); if (a > top) top = a; }
	return top;
}
#endif

static inline double NAME(row_max_abs)(const REAL *p, size_t n) {
#ifdef SC_AVX2
	if (sc_avx2()) return NAME(row_max_abs_avx2)(p, n);
#endif
	double top = 0;
	for (size_t k = 0; k < n; k++) { const double a = fabs((double)p[k]); if (a > top) top = a; }
	return top;
}

// Unit: one position along the filtered axis, and up to SEG of the contiguous samples there.
// `i` varies fastest so each thread sweeps consecutive rows of the same segment, reusing 2r neighbors in L1/L2.
static void NAME(gauss_rows)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(gctx) *c = (const NAME(gctx) *)arg;
	const size_t nseg = (c->inner + SEG - 1) / SEG, n = (size_t)c->n;
	const REAL **a = (const REAL **)ws, **b = a + c->r + 1;
	for (size_t u = i0; u < i1; u++) {
		const size_t i = u % n, outer = u / n, seg = outer % nseg, blk = outer / nseg;
		if (i % (size_t)c->every || blk % (size_t)c->outer) continue;
		const size_t from = seg * SEG, base = blk * c->inner * n + from;
		const size_t len = c->inner - from < SEG ? c->inner - from : SEG;
		for (int j = 0; j <= c->r; j++) {
			a[j] = c->src + base + (size_t)border_index((int)i - j, c->n, c->border) * c->inner;
			b[j] = c->src + base + (size_t)border_index((int)i + j, c->n, c->border) * c->inner;
		}
		REAL *dst = c->dst + base + i * c->inner;
		c->weigh(dst, a, b, c->w, c->r, (int)len);
		if (c->umax) c->umax[u] = NAME(row_max_abs)(dst, len);
	}
}

// Direct padded-line AVX2 convolution (avoids a[]/b[] pointer indirection and indirect calls; bit-identical to weigh).
#ifdef SC_AVX2
SC_AVX2_FN static void NAME(gauss_line_avx2)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(gctx) *c = (const NAME(gctx) *)arg;
	const int n = c->n, r = c->r;
	const double *w = c->w;
	REAL *pad = (REAL *)((const REAL **)ws + 2 * (r + 1));
	for (size_t u = i0; u < i1; u++) {
		if (u % (size_t)c->outer) continue;
		const REAL *s = c->src + u * (size_t)n;
		memcpy(pad + r, s, (size_t)n * sizeof(REAL));
		for (int j = 1; j <= r; j++) {
			pad[r - j] = s[border_index(-j, n, c->border)];
			pad[r + n - 1 + j] = s[border_index(n - 1 + j, n, c->border)];
		}
		const REAL *p0 = pad + r;
		REAL *restrict dst = c->dst + u * (size_t)n;
		int k = 0;
		if (r == 1) {
			const double w0 = w[0], w1 = w[1];
			for (; k + 16 <= n; k += 16)
				for (int q = 0; q < 4; q++) {
					const int off = k + 4 * q;
					quad acc = NAME(get4)(p0 + off) * w0;
					acc += (NAME(get4)(p0 + off - 1) + NAME(get4)(p0 + off + 1)) * w1;
					NAME(put4)(dst + off, acc);
				}
		} else if (r == 2) {
			const double w0 = w[0], w1 = w[1], w2 = w[2];
			for (; k + 16 <= n; k += 16)
				for (int q = 0; q < 4; q++) {
					const int off = k + 4 * q;
					quad acc = NAME(get4)(p0 + off) * w0;
					acc += (NAME(get4)(p0 + off - 2) + NAME(get4)(p0 + off + 2)) * w2;
					acc += (NAME(get4)(p0 + off - 1) + NAME(get4)(p0 + off + 1)) * w1;
					NAME(put4)(dst + off, acc);
				}
		} else {
			for (; k + 16 <= n; k += 16) {
				quad acc[4];
				for (int q = 0; q < 4; q++) acc[q] = NAME(get4)(p0 + k + 4 * q) * w[0];
				for (int j = r; j > 0; j--) {
					const REAL *x = p0 + k - j, *y = p0 + k + j;
					const double wj = w[j];
					for (int q = 0; q < 4; q++) acc[q] += (NAME(get4)(x + 4 * q) + NAME(get4)(y + 4 * q)) * wj;
				}
				for (int q = 0; q < 4; q++) NAME(put4)(dst + k + 4 * q, acc[q]);
			}
		}
		for (; k + 4 <= n; k += 4) {
			quad acc = NAME(get4)(p0 + k) * w[0];
			for (int j = r; j > 0; j--) acc += (NAME(get4)(p0 + k - j) + NAME(get4)(p0 + k + j)) * w[j];
			NAME(put4)(dst + k, acc);
		}
		for (; k < n; k++) {
			double acc = w[0] * (double)p0[k];
			for (int j = r; j > 0; j--) acc += w[j] * ((double)p0[k - j] + (double)p0[k + j]);
			dst[k] = (REAL)acc;
		}
		if (c->umax) c->umax[u] = NAME(row_max_abs_avx2)(dst, (size_t)n);
	}
}
#endif

static void NAME(gauss_line)(size_t i0, size_t i1, void *arg, void *ws) {
#ifdef SC_AVX2
	if (sc_avx2()) { NAME(gauss_line_avx2)(i0, i1, arg, ws); return; }
#endif
	const NAME(gctx) *c = (const NAME(gctx) *)arg;
	const int n = c->n, r = c->r;
	const REAL **a = (const REAL **)ws, **b = a + r + 1;
	REAL *pad = (REAL *)(b + r + 1);
	for (int j = 0; j <= r; j++) { a[j] = pad + r - j; b[j] = pad + r + j; }
	for (size_t u = i0; u < i1; u++) {
		if (u % (size_t)c->outer) continue;
		const REAL *s = c->src + u * (size_t)n;
		memcpy(pad + r, s, (size_t)n * sizeof(REAL));
		for (int j = 1; j <= r; j++) {
			pad[r - j] = s[border_index(-j, n, c->border)];
			pad[r + n - 1 + j] = s[border_index(n - 1 + j, n, c->border)];
		}
		REAL *dst = c->dst + u * (size_t)n;
		c->weigh(dst, a, b, c->w, r, n);
		if (c->umax) c->umax[u] = NAME(row_max_abs)(dst, (size_t)n);
	}
}

// Two passes within each plane of axes 1 and 2 (in the given order), the plane in between kept in ws.
typedef struct { NAME(gctx) first, second; size_t plane; int d1, every; double *pmax; } NAME(pctx);
static void NAME(in_plane)(const NAME(gctx) *c, int d1, void *ws) {
	if (c->axis == 2) NAME(gauss_line)(0, (size_t)d1, (void *)c, ws);
	else NAME(gauss_rows)(0, (size_t)c->n * ((c->inner + SEG - 1) / SEG), (void *)c, ws);
}
static void NAME(gauss_plane)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(pctx) *c = (const NAME(pctx) *)arg;
	REAL *buf = (REAL *)ws;
	void *rest = (char *)ws + ((c->plane * sizeof(REAL) + 63) & ~(size_t)63);
	for (size_t i = i0; i < i1; i++) {
		if (i % (size_t)c->every) continue;
		NAME(gctx) x = c->first, y = c->second;
		x.src += i * c->plane;
		x.dst = buf;
		y.src = buf;
		y.dst += i * c->plane;
		NAME(in_plane)(&x, c->d1, rest);
		NAME(in_plane)(&y, c->d1, rest);
		if (c->pmax) c->pmax[i] = NAME(row_max_abs)(y.dst, c->plane);
	}
}

// Only planes and lines at multiples of `every` along axes 0 and 1 are wanted; the others may hold anything.
// `outer`: what a pass over the axis before left out. Enough for the orders of sc_geom.pos.
static int NAME(gauss)(const REAL *v, REAL *out, REAL *tmp, const int d[3], const double sigma[3], const int order[3], int border, int every, sc_pool *p, double *out_max) {
	int ax[3], np = 0;
	for (int q = 0; q < 3; q++) if (sigma[order[q]] > 1e-15) ax[np++] = order[q];
	// consecutive passes along axes 1 and 2 share a sweep: one write fewer, the same bits
	const int fuse = np >= 2 && ax[np - 2] > 0 && ax[np - 1] > 0 ? np - 2 : np == 3 && ax[0] > 0 && ax[1] > 0 ? 0 : -1;
	const int steps = np - (fuse >= 0);
	const REAL *src = v;
	REAL *dst = v != out && steps % 2 ? out : tmp;
	const size_t nv = (size_t)d[0] * (size_t)d[1] * (size_t)d[2], plane = (size_t)d[1] * (size_t)d[2];
	NAME(gctx) c[3];
	double wbuf[3][65], *w[3] = { NULL, NULL, NULL };
	size_t rows[3];
	int ok = 1;
	for (int q = 0; q < np; q++) {
		const int a = ax[q], r = (int)(4.0 * sigma[a] + 0.5);
		w[q] = gauss_kernel(sigma[a], r, wbuf[q]);
		ok = ok && w[q];
		const size_t inner = a == 2 ? 1 : a == 1 ? (size_t)d[2] : plane;
		rows[q] = 2 * ((size_t)r + 1) * sizeof(REAL *) + (a == 2 ? sizeof(REAL) * (size_t)(d[2] + 2 * r) : 0); // pointers to them, a padded line
		c[q] = (NAME(gctx)){ src, dst, w[q], r, d[a], a, border, every, q && ax[q - 1] == a - 1 ? every : 1, inner, NAME(weigh), NULL };
#ifdef SC_AVX2
		if (sc_avx2()) c[q].weigh = NAME(weigh_avx2);
#endif
	}
	double top = 0, mbuf[1024];
	int got_max = 0;
	for (int q = 0; ok && q < np; q++) {
		const int is_last = (q == fuse) ? (q + 2 == np) : (q + 1 == np);
		c[q].src = src;
		c[q].dst = dst;
		if (q == fuse) {
			double *pmax = is_last && out_max ? ((size_t)d[0] <= 1024 ? mbuf : SC_NEW(double, (size_t)d[0])) : NULL;
			NAME(pctx) f = { c[q], c[q + 1], plane, d[1], q ? every : 1, pmax }; // a pass along axis 0 may follow: it reads all planes
			f.second.dst = dst;
			const size_t ws = ((plane * sizeof(REAL) + 63) & ~(size_t)63) + (rows[q] > rows[q + 1] ? rows[q] : rows[q + 1]);
			ok = sc_parallel(p, (size_t)d[0], NAME(gauss_plane), &f, ws);
			if (ok && pmax) { for (int i = 0; i < d[0]; i++) if (pmax[i] > top) top = pmax[i]; got_max = 1; }
			if (pmax && pmax != mbuf) free(pmax);
			q++;
		} else {
			const size_t nu = ax[q] == 2 ? nv / (size_t)d[2] : nv / c[q].inner * ((c[q].inner + SEG - 1) / SEG);
			double *umax = is_last && out_max ? (nu <= 1024 ? mbuf : SC_NEW(double, nu)) : NULL;
			c[q].umax = umax;
			ok = sc_parallel(p, nu, ax[q] == 2 ? NAME(gauss_line) : NAME(gauss_rows), &c[q], rows[q]);
			if (ok && umax) { for (size_t u = 0; u < nu; u++) if (umax[u] > top) top = umax[u]; got_max = 1; }
			if (umax && umax != mbuf) free(umax);
		}
		src = dst;
		dst = dst == tmp ? out : tmp;
	}
	for (int q = 0; q < np; q++) if (w[q] != wbuf[q]) free(w[q]);
	if (!ok) return 0;
	if (src != out) memcpy(out, src, nv * sizeof(REAL));
	if (out_max) *out_max = got_max ? top : NAME(row_max_abs)(out, nv);
	return 1;
}

int NAME(sc_gauss)(REAL *v, REAL *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p) {
	return NAME(gauss)(v, v, tmp, d, sigma, order, border, 1, p, NULL);
}

typedef struct { const REAL *v; REAL *out; const int *d, *o; int ss, axes[3]; } NAME(bctx);

static inline REAL NAME(mean2)(const REAL *r, size_t x, size_t y, size_t z) {
	return ((r[0] + r[z]) + (r[y] + r[y + z]) + (r[x] + r[x + z]) + (r[x + y] + r[x + y + z])) * (REAL)0.125;
}

static void NAME(block_mean_task)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(bctx) *bc = (const NAME(bctx) *)arg;
	const REAL *v = bc->v;
	const int *d = bc->d, *o = bc->o, ss = bc->ss;
	const size_t s1 = (size_t)d[2], s0 = (size_t)d[1] * s1;
	const size_t os1 = (size_t)o[2], os0 = (size_t)o[1] * os1;
	(void)ws;
	if (ss == 1) {
		memcpy(bc->out + i0 * os0, v + i0 * s0, (i1 - i0) * s0 * sizeof(REAL));
		return;
	}
	if (ss == 2) {
		// NumPy reduces contiguous pairs first, then adds those pairs in memory order.
		const int *ax = bc->axes;
		for (size_t i = i0; i < i1; i++)
			for (int j = 0; j < o[1]; j++) {
				const size_t stride[3] = { 2 * i + 1 < (size_t)d[0] ? s0 : 0, 2 * j + 1 < d[1] ? s1 : 0, 1 };
				const REAL *row = v + 2 * (i * s0 + (size_t)j * s1);
				REAL *dst = bc->out + i * os0 + (size_t)j * os1;
				const size_t x = stride[ax[0]], y = stride[ax[1]], z = stride[ax[2]];
				for (int k = 0; k < d[2] / 2; k++) dst[k] = NAME(mean2)(row + 2 * k, x, y, z);
				if (d[2] % 2) {
					const size_t edge[3] = { stride[0], stride[1], 0 };
					dst[d[2] / 2] = NAME(mean2)(row + d[2] - 1, edge[ax[0]], edge[ax[1]], edge[ax[2]]);
				}
			}
		return;
	}
	const double inv = 1.0 / ((double)ss * ss * ss);
	for (size_t i = i0; i < i1; i++) {
		REAL *out = bc->out + i * os0;
		for (int j = 0; j < o[1]; j++)
			for (int k = 0; k < o[2]; k++) {
				double acc = 0;
				for (int a = 0; a < ss; a++) {
					const int x = (int)i * ss + a < d[0] ? (int)i * ss + a : d[0] - 1;
					for (int b = 0; b < ss; b++) {
						const int y = j * ss + b < d[1] ? j * ss + b : d[1] - 1;
						const REAL *row = v + ((size_t)x * (size_t)d[1] + (size_t)y) * s1;
						for (int c = 0; c < ss; c++) acc += (double)row[k * ss + c < d[2] ? k * ss + c : d[2] - 1];
					}
				}
				*out++ = (REAL)(acc * inv);
			}
	}
}

// Blocks past the end repeat the edge samples.
void NAME(sc_block_mean)(const REAL *v, const sc_geom *g, int ss, int nifti, REAL *out, sc_pool *p) {
	const int *d = g->d;
	int o[3];
	sc_block_dims(d, ss, o);
	NAME(bctx) bc = { v, out, d, o, ss, { g->pos[nifti ? 2 : 0], g->pos[1], g->pos[nifti ? 0 : 2] } };
	sc_parallel(p, (size_t)o[0], NAME(block_mean_task), &bc, 0);
}

typedef struct { const REAL *src; REAL *dst; const int *sd, *dd; const axis_table *t; } NAME(tctx);

static void NAME(tri_planes)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(tctx) *c = (const NAME(tctx) *)arg;
	const int *sd = c->sd, *dd = c->dd;
	const int *ka = c->t[2].i[0], *kb = c->t[2].i[1];
	const double *kw = c->t[2].w;
	const char *ko = c->t[2].out;
	double *r = (double *)ws; // the four rows around a line, combined
	for (size_t i = i0; i < i1; i++) {
		const double x1 = c->t[0].w[i], x0 = 1 - x1;
		for (int j = 0; j < dd[1]; j++) {
			const double y1 = c->t[1].w[j], y0 = 1 - y1;
			REAL *d = c->dst + (i * (size_t)dd[1] + (size_t)j) * (size_t)dd[2];
			if (c->t[0].out[i] || c->t[1].out[j]) { memset(d, 0, (size_t)dd[2] * sizeof(REAL)); continue; }
#define ROW(a, b) (c->src + ((size_t)c->t[0].i[a][i] * (size_t)sd[1] + (size_t)c->t[1].i[b][j]) * (size_t)sd[2])
			const REAL *p00 = ROW(0, 0), *p01 = ROW(0, 1), *p10 = ROW(1, 0), *p11 = ROW(1, 1);
#undef ROW
			const double w00 = x0 * y0, w01 = x0 * y1, w10 = x1 * y0, w11 = x1 * y1;
			int q = 0;
			for (; q + 2 <= sd[2]; q += 2) {
				const pair s = NAME(get2)(p00 + q) * w00 + NAME(get2)(p01 + q) * w01 + NAME(get2)(p10 + q) * w10 + NAME(get2)(p11 + q) * w11;
				memcpy(r + q, &s, sizeof(s));
			}
			for (; q < sd[2]; q++) r[q] = w00 * (double)p00[q] + w01 * (double)p01[q] + w10 * (double)p10[q] + w11 * (double)p11[q];
			for (int k = 0; k < dd[2]; k++) d[k] = ko[k] ? (REAL)0 : (REAL)((1 - kw[k]) * r[ka[k]] + kw[k] * r[kb[k]]);
		}
	}
}

#ifdef SC_AVX2
SC_AVX2_FN static void NAME(tri_planes_avx2)(size_t i0, size_t i1, void *arg, void *ws) {
	const NAME(tctx) *c = (const NAME(tctx) *)arg;
	const int *sd = c->sd, *dd = c->dd, sn = sd[2], dn = dd[2];
	const int *ka = c->t[2].i[0], *kb = c->t[2].i[1];
	const double *kw = c->t[2].w;
	const char *ko = c->t[2].out;
	double *r = (double *)ws;
	const __m256d vone = _mm256_set1_pd(1.0);
	for (size_t i = i0; i < i1; i++) {
		const double x1 = c->t[0].w[i], x0 = 1 - x1;
		for (int j = 0; j < dd[1]; j++) {
			const double y1 = c->t[1].w[j], y0 = 1 - y1;
			REAL *d = c->dst + (i * (size_t)dd[1] + (size_t)j) * (size_t)dn;
			if (c->t[0].out[i] || c->t[1].out[j]) { memset(d, 0, (size_t)dn * sizeof(REAL)); continue; }
#define ROW(a, b) (c->src + ((size_t)c->t[0].i[a][i] * (size_t)sd[1] + (size_t)c->t[1].i[b][j]) * (size_t)sn)
			const REAL *p00 = ROW(0, 0), *p01 = ROW(0, 1), *p10 = ROW(1, 0), *p11 = ROW(1, 1);
#undef ROW
			const double w00 = x0 * y0, w01 = x0 * y1, w10 = x1 * y0, w11 = x1 * y1;
			const __m256d vw00 = _mm256_set1_pd(w00), vw01 = _mm256_set1_pd(w01), vw10 = _mm256_set1_pd(w10), vw11 = _mm256_set1_pd(w11);
			int q = 0;
			for (; q + 4 <= sn; q += 4) {
				const __m256d s0 = _mm256_add_pd(_mm256_mul_pd(vw00, (__m256d)NAME(get4)(p00 + q)), _mm256_mul_pd(vw01, (__m256d)NAME(get4)(p01 + q)));
				const __m256d s1 = _mm256_add_pd(s0, _mm256_mul_pd(vw10, (__m256d)NAME(get4)(p10 + q)));
				_mm256_storeu_pd(r + q, _mm256_add_pd(s1, _mm256_mul_pd(vw11, (__m256d)NAME(get4)(p11 + q))));
			}
			for (; q < sn; q++) r[q] = ((w00 * (double)p00[q] + w01 * (double)p01[q]) + w10 * (double)p10[q]) + w11 * (double)p11[q];
			int k = 0;
			for (; k + 4 <= dn; k += 4) {
				if (ko[k] | ko[k + 1] | ko[k + 2] | ko[k + 3]) {
					for (int h = 0; h < 4; h++) d[k + h] = ko[k + h] ? (REAL)0 : (REAL)((1.0 - kw[k + h]) * r[ka[k + h]] + kw[k + h] * r[kb[k + h]]);
					continue;
				}
				const __m256d z1 = _mm256_loadu_pd(kw + k), z0 = _mm256_sub_pd(vone, z1);
				const __m256d r0 = _mm256_set_pd(r[ka[k + 3]], r[ka[k + 2]], r[ka[k + 1]], r[ka[k]]);
				const __m256d r1 = _mm256_set_pd(r[kb[k + 3]], r[kb[k + 2]], r[kb[k + 1]], r[kb[k]]);
				NAME(put4)(d + k, (quad)_mm256_add_pd(_mm256_mul_pd(z0, r0), _mm256_mul_pd(z1, r1)));
			}
			for (; k < dn; k++) d[k] = ko[k] ? (REAL)0 : (REAL)((1.0 - kw[k]) * r[ka[k]] + kw[k] * r[kb[k]]);
		}
	}
}
#endif
