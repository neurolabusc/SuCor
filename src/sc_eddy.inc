// sc_eddy.inc -- the kernels of motion and eddy fits and of the interpolation, named KERN(x)
// and marked KATTR. v4_fma and v4_lerp are those of the instruction set.

KATTR static void KERN(gemm)(const float *restrict Wt, const float *restrict S, float *restrict Y, size_t M, size_t N, size_t Kdim) {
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

// Cells, relative to base + lead * q, and weights of four voxels. shift: added to the position.
KATTR static inline v4f KERN(track_clamped)(const track *t, v4f q, v4f shift, v4i *c) {
	const v4f run = t->lead ? q : v4_set(0);
	const v4f x = v4_clamp(v4_fma(t->x, t->dx, q) + shift, t->lo - run, t->hi - run);
	v4i i = v4_floor(x);
	i += (v4i)(v4_float(i) > t->top - run); // on the last sample: the end of the cell before
	*c = i;
	return x - v4_float(i);
}
KATTR static inline v4f KERN(track_cells)(const track *t, v4f q, v4i *c) {
	if (!t->inside) return KERN(track_clamped)(t, q, v4_set(0), c);
	const v4f x = v4_fma(t->x, t->dx, q);
	*c = v4_floor(x);
	return x - v4_float(*c);
}


// One Gauss-Newton step: rotation, translation, and a displacement along PE
// that is linear in position; the intensity scale is fitted alongside.
KATTR static void KERN(rigid_equations)(const float *mov, const float *fix, const int d[3], const rigid_line *lines, int nlines, const float *active,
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
			float at[RUN], J[NJ + 1][RUN];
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
			const v4f one = v4_set(1), zero = v4_set(0), vjac = v4_set(jac);
			const v4f vp0 = v4_set(p[0]), vp1 = v4_set(p[1]), vp2 = v4_set(p[2]);
			const v4f vp3 = v4_set(p[3]), vp4 = v4_set(p[4]), vp5 = v4_set(p[5]);
			const v4f vp6 = v4_set(p[6]), vp7 = v4_set(p[7]), vp8 = v4_set(p[8]);
			const v4f vp9 = v4_set(p[9]), vp10 = v4_set(p[10]), vp11 = v4_set(p[11]);
			const v4f vW0 = v4_set(W[0]), vW1 = v4_set(W[1]), vW2 = v4_set(W[2]);
			const v4f vW3 = v4_set(W[3]), vW4 = v4_set(W[4]), vW5 = v4_set(W[5]);
			const v4f vW6 = v4_set(W[6]), vW7 = v4_set(W[7]), vW8 = v4_set(W[8]);
			const v4f vRe0 = v4_set(Re[0]), vRe1 = v4_set(Re[1]), vRe2 = v4_set(Re[2]);
			const v4f vef0 = v4_set(ef[0]), vef1 = v4_set(ef[1]), vef2 = v4_set(ef[2]);
			for (int n = 0; n < m; n += 4) {
				const v4f run = v4_load(at + n);
				v4i c0, c1, c2;
				const v4f wx = KERN(track_cells)(&at_x[0], run, &c0), wy = KERN(track_cells)(&at_x[1], run, &c1), wz = KERN(track_cells)(&at_x[2], run, &c2);
				const v4f xy = wx * wy, w[4] = { one - wx - wy + xy, wy - xy, wx - xy, xy };
				const v4i cell = c0 * n0 + c1 * n1 + c2 + __builtin_convertvector(run, v4i);
				v4f lo[4], hi[4], o[4];
				for (int r = 0; r < 4; r++) { hi[r] = w[r] * wz; lo[r] = w[r] - hi[r]; }
				for (int h = 0; h < 4; h++) {
					if (n + h >= voxels) { o[h] = zero; continue; }
					v4f acc = zero;
					for (int r = 0; r < 4; r++) {
						const float *f = near[r] + 4 * (ptrdiff_t)cell[h];
						acc = v4_fma(v4_fma(acc, v4_load(f), v4_set(lo[r][h])), v4_load(f + up2), v4_set(hi[r][h]));
					}
					o[h] = acc;
				}
				const v4f t0 = V4_SHUFFLE(o[0], o[1], 0, 4, 1, 5), t1 = V4_SHUFFLE(o[0], o[1], 2, 6, 3, 7);
				const v4f t2 = V4_SHUFFLE(o[2], o[3], 0, 4, 1, 5), t3 = V4_SHUFFLE(o[2], o[3], 2, 6, 3, 7);
				const v4f u = V4_SHUFFLE(t0, t2, 0, 1, 4, 5), g0 = V4_SHUFFLE(t0, t2, 2, 3, 6, 7);
				const v4f g1 = V4_SHUFFLE(t1, t3, 0, 1, 4, 5), g2 = V4_SHUFFLE(t1, t3, 2, 3, 6, 7);
				const v4f a0 = v4_fma(vp0, vp3, run), a1 = v4_fma(vp1, vp4, run), a2 = v4_fma(vp2, vp5, run);
				const v4f b0 = v4_fma(vp6, vp9, run), b1 = v4_fma(vp7, vp10, run), b2 = v4_fma(vp8, vp11, run);
				const v4f x = vjac * v4_fma(v4_fma(g0 * vW0, g1, vW3), g2, vW6);
				const v4f y = vjac * v4_fma(v4_fma(g0 * vW1, g1, vW4), g2, vW7);
				const v4f z = vjac * v4_fma(v4_fma(g0 * vW2, g1, vW5), g2, vW8);
				const v4f gd = v4_fma(v4_fma(x * vRe0, y, vRe1), z, vRe2);
				v4_store(&J[0][n], b1 * z - b2 * y);
				v4_store(&J[1][n], b2 * x - b0 * z);
				v4_store(&J[2][n], b0 * y - b1 * x);
				v4_store(&J[3][n], x);
				v4_store(&J[4][n], y);
				v4_store(&J[5][n], z);
				v4_store(&J[6][n], v4_fma(u * vef0, gd, a0));
				v4_store(&J[7][n], v4_fma(u * vef1, gd, a1));
				v4_store(&J[8][n], v4_fma(u * vef2, gd, a2));
				v4_store(&J[9][n], vjac * u);
				v4_store(&J[11][n], zero);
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
					v4_sum4(p0, &S[a][b]);
					v4_sum4(p1, &S[a + 1][b]);
				}
		}
	}
	const double scale = S[9][9] > 0 ? S[9][10] / S[9][9] : 1;
	for (int a = 0; a < 9; a++) {
		rhs[a] = scale * (S[a][10] - scale * S[a][9]);
		for (int b = a; b < 9; b++) N[9 * b + a] = N[9 * a + b] = S[a][b] * scale * scale;
	}
}

// Coefficients of the PE displacement that brings acq onto pred: three
// Gauss-Newton steps over the voxels above 5% of the prediction's maximum.
// Returns 0 if memory ran out.
KATTR static int KERN(fit_eddy)(const sc_geom *g, const float *acq, const float *pred, double coef[4], size_t *used_ws, float *line_ws, int *cell_ws) {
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
	size_t *used = used_ws ? used_ws : SC_NEW(size_t, g->nline);
	if (!used) return 0;
	for (size_t i = 0; i < g->nline; i++) {
		int c = 0;
		for (int k = 0; k < n; k++) c += pred[i * (size_t)n + (size_t)k] > thr;
		if (c) used[nused++] = i;
		count += (size_t)c;
	}
	if (count < K + 1) { if (!used_ws) free(used); return 1; }
	// One line of: samples, where the edges land (cell relative to the edge, and fraction), warped image, basis
	const size_t pad = m + 5;
	float *line = line_ws ? line_ws : SC_NEW(float, 4 * pad);
	int *cell = cell_ws ? cell_ws : SC_NEW(int, pad);
	if (!line || !cell) { if (!used_ws) free(used); if (!line_ws) free(line); if (!cell_ws) free(cell); return 0; }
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
	if (!used_ws) free(used);
	if (!line_ws) free(line);
	if (!cell_ws) free(cell);
	return 1;
}

KATTR static inline int KERN(consecutive)(v4i cell) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	const int32x4_t same = vsubq_s32((int32x4_t)cell, (int32x4_t){0, 1, 2, 3});
	return vminvq_u32(vceqq_s32(same, vdupq_laneq_s32(same, 0))) != 0;
#elif defined(__SSE2__) && !defined(__EMSCRIPTEN__) // SC_AVX2 alone also covers i386 without SSE
	const v4i same = cell - (v4i){0, 1, 2, 3};
	return _mm_movemask_ps((v4f)(same == V4_SHUFFLE(same, same, 0, 0, 0, 0))) == 15;
#else
	const ptrdiff_t first = cell[0];
	return cell[1] == first + 1 && cell[2] == first + 2 && cell[3] == first + 3;
#endif
}

// out(x) = raw(x1 + field(x1)) |1 + field'(x1)| |1 + eddy'|, x1 = M (x + eddy(x));
// displacements along PE, M in PE-last voxels. fg: the field, then its gradient,
// or NULL. lines: skip those where this is 0, or NULL.
KATTR static void KERN(joint_resample)(const sc_geom *g, const float *raw, const float *fg, const double M[16], const double coef[4], const unsigned char *lines, float *out) {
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
					const v4f wx = KERN(track_cells)(&t[0], at, &c0), wy = KERN(track_cells)(&t[1], at, &c1);
					const v4f xy = wx * wy, w[4] = { one - wx - wy + xy, wy - xy, wx - xy, xy };
					const v4i in = c0 * n0 + c1 * n1 + ahead;
					v4f shift = none, scale = jac;
					if (fg) {
						const v4f wz = KERN(track_cells)(&t[2], at, &c2);
						const v4i cell = in + c2;
						const ptrdiff_t first = cell[0];
						v4f v[4] = { none, none, none, none }; // field at both ends of the cell, gradient at both ends
						if (KERN(consecutive)(cell)) { // the usual case: neighbors along the line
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
					const v4f wz = KERN(track_clamped)(&t[2], at, shift, &c2);
					const v4i cell = in + c2;
					v4f a = none, b = none;
#ifdef SC_AVX2
					// Consecutive cells share endpoints. Load both windows directly.
					if (KERN(consecutive)(cell)) {
						for (int r = 0; r < 4; r++) {
							const float *v = near[r] + cell[0];
							a = v4_fma(a, w[r], v4_load(v));
							b = v4_fma(b, w[r], v4_load(v + 1));
						}
					} else
#endif
					{
						int64_t to[2]; // two 64-bit moves instead of four of 32
						memcpy(to, &cell, sizeof(to));
						const ptrdiff_t p0 = (int32_t)to[0], p1 = to[0] >> 32, p2 = (int32_t)to[1], p3 = to[1] >> 32;
						for (int r = 0; r < 4; r++) {
							const float *v = near[r];
							const v4f x01 = v4_pairs(v + p0, v + p1), x23 = v4_pairs(v + p2, v + p3);
							a = v4_fma(a, w[r], V4_SHUFFLE(x01, x23, 0, 2, 4, 6));
							b = v4_fma(b, w[r], V4_SHUFFLE(x01, x23, 1, 3, 5, 7));
						}
					}
					const v4f o = v4_lerp(a, b, wz) * scale;
					const int left = d2 - k0 - q;
					if (left >= 4) v4_store(out + l + k0 + q, o);
					else memcpy(out + l + k0 + q, &o, (size_t)left * sizeof(float));
				}
			}
		}
}
