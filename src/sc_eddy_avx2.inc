// sc_eddy_avx2.inc -- 8-wide (256-bit) AVX2+FMA kernels for motion, eddy fits,
// joint resampling and GP prediction. Included inside #ifdef SC_AVX2 from sc_eddy.c.

SC_AVX2_FN static inline double hsum256_ps_to_f64(__m256 v) {
	const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
	const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
	const __m256d s4 = _mm256_add_pd(lo, hi);
	const __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1));
	double tmp[2];
	_mm_storeu_pd(tmp, s2);
	return tmp[0] + tmp[1];
}

// 6 x 16 AVX2+FMA microkernel (12 YMM accumulators, 50% fewer S reloads than 4x16; N = BLOCK is a multiple of 16).
SC_AVX2_FN static void gemm_avx2(const float *restrict Wt, const float *restrict S, float *restrict Y, size_t M, size_t N, size_t Kdim) {
	size_t i = 0;
	for (; i + 6 <= M; i += 6) {
		for (size_t j = 0; j < N; j += 16) {
			__m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
			__m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
			__m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
			__m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
			__m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
			__m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
			for (size_t k = 0; k < Kdim; k++) {
				const float *wk = Wt + k * M + i;
				const __m256 s0 = _mm256_loadu_ps(S + k * N + j);
				const __m256 s1 = _mm256_loadu_ps(S + k * N + j + 8);
				__m256 w = _mm256_broadcast_ss(wk);
				c00 = _mm256_fmadd_ps(s0, w, c00); c01 = _mm256_fmadd_ps(s1, w, c01);
				w = _mm256_broadcast_ss(wk + 1);
				c10 = _mm256_fmadd_ps(s0, w, c10); c11 = _mm256_fmadd_ps(s1, w, c11);
				w = _mm256_broadcast_ss(wk + 2);
				c20 = _mm256_fmadd_ps(s0, w, c20); c21 = _mm256_fmadd_ps(s1, w, c21);
				w = _mm256_broadcast_ss(wk + 3);
				c30 = _mm256_fmadd_ps(s0, w, c30); c31 = _mm256_fmadd_ps(s1, w, c31);
				w = _mm256_broadcast_ss(wk + 4);
				c40 = _mm256_fmadd_ps(s0, w, c40); c41 = _mm256_fmadd_ps(s1, w, c41);
				w = _mm256_broadcast_ss(wk + 5);
				c50 = _mm256_fmadd_ps(s0, w, c50); c51 = _mm256_fmadd_ps(s1, w, c51);
			}
			_mm256_storeu_ps(Y + (i + 0) * N + j, c00); _mm256_storeu_ps(Y + (i + 0) * N + j + 8, c01);
			_mm256_storeu_ps(Y + (i + 1) * N + j, c10); _mm256_storeu_ps(Y + (i + 1) * N + j + 8, c11);
			_mm256_storeu_ps(Y + (i + 2) * N + j, c20); _mm256_storeu_ps(Y + (i + 2) * N + j + 8, c21);
			_mm256_storeu_ps(Y + (i + 3) * N + j, c30); _mm256_storeu_ps(Y + (i + 3) * N + j + 8, c31);
			_mm256_storeu_ps(Y + (i + 4) * N + j, c40); _mm256_storeu_ps(Y + (i + 4) * N + j + 8, c41);
			_mm256_storeu_ps(Y + (i + 5) * N + j, c50); _mm256_storeu_ps(Y + (i + 5) * N + j + 8, c51);
		}
	}
	for (; i < M; i += 4) {
		const size_t im = M - i < 4 ? M - i : 4;
		for (size_t j = 0; j < N; j += 16) {
			__m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
			__m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
			__m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
			__m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
			for (size_t k = 0; k < Kdim; k++) {
				const float *wk = Wt + k * M + i;
				const __m256 s0 = _mm256_loadu_ps(S + k * N + j);
				const __m256 s1 = _mm256_loadu_ps(S + k * N + j + 8);
				const __m256 w0 = _mm256_broadcast_ss(wk);
				c00 = _mm256_fmadd_ps(s0, w0, c00); c01 = _mm256_fmadd_ps(s1, w0, c01);
				if (im > 1) { const __m256 w1 = _mm256_broadcast_ss(wk + 1); c10 = _mm256_fmadd_ps(s0, w1, c10); c11 = _mm256_fmadd_ps(s1, w1, c11); }
				if (im > 2) { const __m256 w2 = _mm256_broadcast_ss(wk + 2); c20 = _mm256_fmadd_ps(s0, w2, c20); c21 = _mm256_fmadd_ps(s1, w2, c21); }
				if (im > 3) { const __m256 w3 = _mm256_broadcast_ss(wk + 3); c30 = _mm256_fmadd_ps(s0, w3, c30); c31 = _mm256_fmadd_ps(s1, w3, c31); }
			}
			_mm256_storeu_ps(Y + (i + 0) * N + j, c00); _mm256_storeu_ps(Y + (i + 0) * N + j + 8, c01);
			if (im > 1) { _mm256_storeu_ps(Y + (i + 1) * N + j, c10); _mm256_storeu_ps(Y + (i + 1) * N + j + 8, c11); }
			if (im > 2) { _mm256_storeu_ps(Y + (i + 2) * N + j, c20); _mm256_storeu_ps(Y + (i + 2) * N + j + 8, c21); }
			if (im > 3) { _mm256_storeu_ps(Y + (i + 3) * N + j, c30); _mm256_storeu_ps(Y + (i + 3) * N + j + 8, c31); }
		}
	}
}

typedef struct { __m256 x, dx, lo, hi, top; int base, lead, inside; } track8;

SC_AVX2_FN static inline track8 track8_from(const track *t) {
	return (track8){
		_mm256_set1_ps(t->x[0]), _mm256_set1_ps(t->dx[0]), _mm256_set1_ps(t->lo[0]),
		_mm256_set1_ps(t->hi[0]), _mm256_set1_ps(t->top[0]), t->base, t->lead, t->inside
	};
}

SC_AVX2_FN static inline __m256 track8_clamped(const track8 *t, __m256 q, __m256 shift, __m256i *c) {
	const __m256 run = t->lead ? q : _mm256_setzero_ps();
	const __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(_mm256_fmadd_ps(t->dx, q, t->x), shift), _mm256_sub_ps(t->lo, run)), _mm256_sub_ps(t->hi, run));
	__m256 fi = _mm256_floor_ps(x);
	const __m256 over = _mm256_cmp_ps(fi, _mm256_sub_ps(t->top, run), _CMP_GT_OQ);
	fi = _mm256_add_ps(fi, _mm256_and_ps(over, _mm256_set1_ps(-1.0f)));
	*c = _mm256_cvttps_epi32(fi);
	return _mm256_sub_ps(x, fi);
}

SC_AVX2_FN static inline __m256 track8_cells(const track8 *t, __m256 q, __m256i *c) {
	if (!t->inside) return track8_clamped(t, q, _mm256_setzero_ps(), c);
	const __m256 x = _mm256_fmadd_ps(t->dx, q, t->x);
	const __m256 fi = _mm256_floor_ps(x);
	*c = _mm256_cvttps_epi32(fi);
	return _mm256_sub_ps(x, fi);
}

SC_AVX2_FN static inline int consecutive8(__m256i cell, int *first_out) {
	const int first = _mm_cvtsi128_si32(_mm256_castsi256_si128(cell));
	*first_out = first;
	const __m256i expect = _mm256_add_epi32(_mm256_set1_epi32(first), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
	return _mm256_movemask_epi8(_mm256_cmpeq_epi32(cell, expect)) == -1;
}

// Load 8 adjacent float pairs (v[idx[l]], v[idx[l]+1]) into (a, b) via 8 64-bit loads.
SC_AVX2_FN static inline void load_pairs8(const float *v, const int32_t idx[8], __m256 *a_out, __m256 *b_out) {
	const __m128 x01 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[0])), (const __m64 *)(v + idx[1]));
	const __m128 x23 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[2])), (const __m64 *)(v + idx[3]));
	const __m128 x45 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[4])), (const __m64 *)(v + idx[5]));
	const __m128 x67 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(v + idx[6])), (const __m64 *)(v + idx[7]));
	const __m128 alo = _mm_shuffle_ps(x01, x23, 0x88), blo = _mm_shuffle_ps(x01, x23, 0xDD);
	const __m128 ahi = _mm_shuffle_ps(x45, x67, 0x88), bhi = _mm_shuffle_ps(x45, x67, 0xDD);
	*a_out = _mm256_insertf128_ps(_mm256_castps128_ps256(alo), ahi, 1);
	*b_out = _mm256_insertf128_ps(_mm256_castps128_ps256(blo), bhi, 1);
}

// Add horizontal double sums of 4 __m256 vectors into s[0..3].
// hsum256_ps_to_f64 of four vectors at once: the same additions in the same order.
SC_AVX2_FN static inline __m256d hsum4_256_avx2(const __m256 x[4]) {
	__m256d a[4];
	for (int h = 0; h < 4; h++) a[h] = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x[h])), _mm256_cvtps_pd(_mm256_extractf128_ps(x[h], 1)));
	const __m256d u01 = _mm256_add_pd(_mm256_permute2f128_pd(a[0], a[1], 0x20), _mm256_permute2f128_pd(a[0], a[1], 0x31));
	const __m256d u23 = _mm256_add_pd(_mm256_permute2f128_pd(a[2], a[3], 0x20), _mm256_permute2f128_pd(a[2], a[3], 0x31));
	return _mm256_permute4x64_pd(_mm256_hadd_pd(u01, u23), 0xD8);
}

SC_AVX2_FN static inline void sum4_256_avx2(const __m256 x[4], double *s) {
	// Widen before any horizontal addition, including across the two halves.
	_mm256_storeu_pd(s, _mm256_add_pd(_mm256_loadu_pd(s), hsum4_256_avx2(x)));
}

SC_AVX2_FN static inline __m128 track4_clamped_avx2(const track *t, __m128 q, __m128i *c) {
	const __m128 run = t->lead ? q : _mm_setzero_ps();
	const __m128 x = _mm_min_ps(_mm_max_ps(_mm_fmadd_ps((__m128)t->dx, q, (__m128)t->x), _mm_sub_ps((__m128)t->lo, run)), _mm_sub_ps((__m128)t->hi, run));
	__m128 fi = _mm_floor_ps(x);
	const __m128 over = _mm_cmpgt_ps(fi, _mm_sub_ps((__m128)t->top, run));
	fi = _mm_add_ps(fi, _mm_and_ps(over, _mm_set1_ps(-1.0f)));
	*c = _mm_cvttps_epi32(fi);
	return _mm_sub_ps(x, fi);
}

SC_AVX2_FN static inline __m128 track4_cells_avx2(const track *t, __m128 q, __m128i *c) {
	if (!t->inside) return track4_clamped_avx2(t, q, c);
	const __m128 x = _mm_fmadd_ps((__m128)t->dx, q, (__m128)t->x);
	const __m128 fi = _mm_floor_ps(x);
	*c = _mm_cvttps_epi32(fi);
	return _mm_sub_ps(x, fi);
}

// 4-wide XMM/YMM FMA: non-spilling 3-pass structure with precomputed affine line maps (zero uninlined calls).
SC_AVX2_FN static void rigid_equations_avx2(const float *mov, const float *fix, const int d[3], const rigid_line *lines, int nlines, const float *active,
                                            const rigid_map *map, double N[81], double rhs[9]) {
	const double *w2g = map->w2g, *A = map->A, *q = map->q, *e = map->e;
	const float jac = (float)(1 + q[0] * e[0] + q[1] * e[1] + q[2] * e[2]), ef[3] = { (float)e[0], (float)e[1], (float)e[2] };
	const size_t s1 = (size_t)d[2], s0 = (size_t)d[1] * s1;
	const size_t up0 = d[0] > 1 ? 4 * s0 : 0, up1 = d[1] > 1 ? 4 * s1 : 0, up2 = d[2] > 1 ? 4 : 0;
	const __m128i n0_4 = _mm_set1_epi32((int)s0), n1_4 = _mm_set1_epi32(d[2]);
	const __m128 one4 = _mm_set1_ps(1.0f), zero4 = _mm_setzero_ps();
	float Re[3], W[9];
	double S[NJ + 1][NJ + 1] = { { 0 } };
	for (int a = 0; a < 3; a++) {
		Re[a] = (float)(A[4 * a] * e[0] + A[4 * a + 1] * e[1] + A[4 * a + 2] * e[2]);
		for (int b = 0; b < 3; b++) W[3 * a + b] = (float)w2g[4 * a + b];
	}
	// Precompute the affine maps (i, j, k) -> (r0, rp, v) once for all lines.
	double r0_0[3], rp_0[3], v_0[3], r0_i[3], rp_i[3], v_i[3], r0_j[3], rp_j[3], v_j[3], r0_k[3], rp_k[3], v_k[3];
	rigid_at(map, 0, 0, 0, r0_0, rp_0, v_0);
	rigid_at(map, 1, 0, 0, r0_i, rp_i, v_i);
	rigid_at(map, 0, 1, 0, r0_j, rp_j, v_j);
	rigid_at(map, 0, 0, 1, r0_k, rp_k, v_k);
	double dr0_i[3], dr0_j[3], dr0_k[3], drp_i[3], drp_j[3], drp_k[3], dv_i[3], dv_j[3], dv_k[3], inv_dv[3];
	int has_dv[3];
	for (int a = 0; a < 3; a++) {
		dr0_i[a] = r0_i[a] - r0_0[a]; dr0_j[a] = r0_j[a] - r0_0[a]; dr0_k[a] = r0_k[a] - r0_0[a];
		drp_i[a] = rp_i[a] - rp_0[a]; drp_j[a] = rp_j[a] - rp_0[a]; drp_k[a] = rp_k[a] - rp_0[a];
		dv_i[a] = v_i[a] - v_0[a]; dv_j[a] = v_j[a] - v_0[a]; dv_k[a] = v_k[a] - v_0[a];
		has_dv[a] = fabs(dv_k[a]) > 1e-9;
		inv_dv[a] = has_dv[a] ? 1.0 / dv_k[a] : 0.0;
	}
	const float p_dk[6] = {
		(float)dr0_k[0], (float)dr0_k[1], (float)dr0_k[2],
		(float)drp_k[0], (float)drp_k[1], (float)drp_k[2]
	};

	// Batch J across lines (up to 256+80=336 voxels, 14.8 KiB L1-resident) to amortize Pass 3 horizontal reductions ~6x.
	enum { RUN_RIGID = 80, J_BATCH = 256, J_CAP = J_BATCH + RUN_RIGID + 8 };
	float J[NJ][J_CAP];
	int jn = 0;
	const __m256 vjac8 = _mm256_set1_ps(jac);
	const __m256 vW0 = _mm256_broadcast_ss(W),     vW1 = _mm256_broadcast_ss(W + 1), vW2 = _mm256_broadcast_ss(W + 2);
	const __m256 vW3 = _mm256_broadcast_ss(W + 3), vW4 = _mm256_broadcast_ss(W + 4), vW5 = _mm256_broadcast_ss(W + 5);
	const __m256 vW6 = _mm256_broadcast_ss(W + 6), vW7 = _mm256_broadcast_ss(W + 7), vW8 = _mm256_broadcast_ss(W + 8);
	const __m256 vRe0 = _mm256_broadcast_ss(Re), vRe1 = _mm256_broadcast_ss(Re + 1), vRe2 = _mm256_broadcast_ss(Re + 2);
	const __m256 vef0 = _mm256_broadcast_ss(ef), vef1 = _mm256_broadcast_ss(ef + 1), vef2 = _mm256_broadcast_ss(ef + 2);
	const __m256 z8 = _mm256_setzero_ps();

#define FLUSH_GRAM() do { \
		const int _m8 = (jn + 7) & ~7; \
		for (int _r = 0; _r < NJ; _r++) for (int _k = jn; _k < _m8; _k++) J[_r][_k] = 0.0f; \
		/* 3x4 upper-triangle AVX2+FMA Gram matrix (7 passes, no J[11]). */ \
		for (int _b = 0; _b < 8; _b += 4) { \
			__m256 p0[4] = { z8, z8, z8, z8 }, p1[4] = { z8, z8, z8, z8 }, p2[4] = { z8, z8, z8, z8 }; \
			for (int _n = 0; _n < _m8; _n += 8) { \
				const __m256 y0 = _mm256_loadu_ps(&J[0][_n]), y1 = _mm256_loadu_ps(&J[1][_n]), y2 = _mm256_loadu_ps(&J[2][_n]); \
				for (int _h = 0; _h < 4; _h++) { \
					const __m256 z = _mm256_loadu_ps(&J[_b + _h][_n]); \
					p0[_h] = _mm256_fmadd_ps(y0, z, p0[_h]); \
					p1[_h] = _mm256_fmadd_ps(y1, z, p1[_h]); \
					p2[_h] = _mm256_fmadd_ps(y2, z, p2[_h]); \
				} \
			} \
			sum4_256_avx2(p0, &S[0][_b]); sum4_256_avx2(p1, &S[1][_b]); sum4_256_avx2(p2, &S[2][_b]); \
		} \
		{ \
			__m256 p0[4] = { z8, z8, z8, z8 }, p1[4] = { z8, z8, z8, z8 }, p2[4] = { z8, z8, z8, z8 }; \
			for (int _n = 0; _n < _m8; _n += 8) { \
				const __m256 y0 = _mm256_loadu_ps(&J[0][_n]), y1 = _mm256_loadu_ps(&J[1][_n]), y2 = _mm256_loadu_ps(&J[2][_n]); \
				for (int _h = 0; _h < 3; _h++) { \
					const __m256 z = _mm256_loadu_ps(&J[8 + _h][_n]); \
					p0[_h] = _mm256_fmadd_ps(y0, z, p0[_h]); \
					p1[_h] = _mm256_fmadd_ps(y1, z, p1[_h]); \
					p2[_h] = _mm256_fmadd_ps(y2, z, p2[_h]); \
				} \
			} \
			sum4_256_avx2(p0, &S[0][8]); sum4_256_avx2(p1, &S[1][8]); sum4_256_avx2(p2, &S[2][8]); \
		} \
		for (int _b = 3; _b <= 7; _b += 4) { \
			__m256 p0[4] = { z8, z8, z8, z8 }, p1[4] = { z8, z8, z8, z8 }, p2[4] = { z8, z8, z8, z8 }; \
			for (int _n = 0; _n < _m8; _n += 8) { \
				const __m256 y0 = _mm256_loadu_ps(&J[3][_n]), y1 = _mm256_loadu_ps(&J[4][_n]), y2 = _mm256_loadu_ps(&J[5][_n]); \
				for (int _h = 0; _h < 4; _h++) { \
					const __m256 z = _mm256_loadu_ps(&J[_b + _h][_n]); \
					p0[_h] = _mm256_fmadd_ps(y0, z, p0[_h]); \
					p1[_h] = _mm256_fmadd_ps(y1, z, p1[_h]); \
					p2[_h] = _mm256_fmadd_ps(y2, z, p2[_h]); \
				} \
			} \
			sum4_256_avx2(p0, &S[3][_b]); sum4_256_avx2(p1, &S[4][_b]); sum4_256_avx2(p2, &S[5][_b]); \
		} \
		{ \
			__m256 p0[4] = { z8, z8, z8, z8 }, p1[4] = { z8, z8, z8, z8 }, p2[4] = { z8, z8, z8, z8 }; \
			for (int _n = 0; _n < _m8; _n += 8) { \
				const __m256 y0 = _mm256_loadu_ps(&J[6][_n]), y1 = _mm256_loadu_ps(&J[7][_n]), y2 = _mm256_loadu_ps(&J[8][_n]); \
				for (int _h = 0; _h < 4; _h++) { \
					const __m256 z = _mm256_loadu_ps(&J[6 + _h][_n]); \
					p0[_h] = _mm256_fmadd_ps(y0, z, p0[_h]); \
					p1[_h] = _mm256_fmadd_ps(y1, z, p1[_h]); \
					p2[_h] = _mm256_fmadd_ps(y2, z, p2[_h]); \
				} \
			} \
			sum4_256_avx2(p0, &S[6][6]); sum4_256_avx2(p1, &S[7][6]); sum4_256_avx2(p2, &S[8][6]); \
		} \
		{ \
			__m256 qt4[4] = { z8, z8, z8, z8 }, q99 = z8; \
			for (int _n = 0; _n < _m8; _n += 8) { \
				const __m256 z10 = _mm256_loadu_ps(&J[10][_n]), y9 = _mm256_loadu_ps(&J[9][_n]); \
				qt4[0] = _mm256_fmadd_ps(_mm256_loadu_ps(&J[6][_n]), z10, qt4[0]); \
				qt4[1] = _mm256_fmadd_ps(_mm256_loadu_ps(&J[7][_n]), z10, qt4[1]); \
				qt4[2] = _mm256_fmadd_ps(_mm256_loadu_ps(&J[8][_n]), z10, qt4[2]); \
				qt4[3] = _mm256_fmadd_ps(y9, z10, qt4[3]); \
				q99 = _mm256_fmadd_ps(y9, y9, q99); \
			} \
			double qt[4]; \
			_mm256_storeu_pd(qt, hsum4_256_avx2(qt4)); \
			S[6][10] += qt[0]; S[7][10] += qt[1]; S[8][10] += qt[2]; S[9][10] += qt[3]; \
			S[9][9] += hsum256_ps_to_f64(q99); \
		} \
		jn = 0; \
	} while (0)

	for (int l = 0; l < nlines; active += lines[l++].n) {
		const int i = lines[l].i, j = lines[l].j;
		const float *row = fix + ((size_t)i * (size_t)d[1] + (size_t)j) * s1;
		double v[3];
		float p[12];
		for (int a = 0; a < 3; a++) {
			v[a] = v_0[a] + dv_i[a] * i + dv_j[a] * j;
			p[a] = (float)(r0_0[a] + dr0_i[a] * i + dr0_j[a] * j);
			p[3 + a] = p_dk[a];
			p[6 + a] = (float)(rp_0[a] + drp_i[a] * i + drp_j[a] * j);
			p[9 + a] = p_dk[3 + a];
		}
		double k0 = 0, k1 = d[2] - 1;
		for (int a = 0; a < 3; a++) {
			if (has_dv[a]) {
				const double x0 = (1e-6 - v[a]) * inv_dv[a], x1 = (d[a] - 1 - 1e-6 - v[a]) * inv_dv[a];
				const double lo = (x0 < x1 ? x0 : x1) + 1e-6, hi = (x0 > x1 ? x0 : x1) - 1e-6;
				if (lo > k0) k0 = lo;
				if (hi < k1) k1 = hi;
			} else if (v[a] < 1e-6 || v[a] > d[a] - 1 - 1e-6) k1 = -1;
		}
		track at_x[3];
		for (int a = 0; a < 3; a++) at_x[a] = track_start(v[a], dv_k[a], d[2], d[a], a == 2);
		const int all_inside = at_x[0].inside & at_x[1].inside & at_x[2].inside;
		const float *corner = mov + 4 * ((size_t)at_x[0].base * s0 + (size_t)at_x[1].base * s1 + (size_t)at_x[2].base);
		const float *near[4] = { corner, corner + up1, corner + up0, corner + up0 + up1 };

		for (int from = 0; from < lines[l].n; from += RUN_RIGID) {
			float at[RUN_RIGID], M[RUN_RIGID][4];
			int m = 0;
			for (int n = from; n < lines[l].n && n < from + RUN_RIGID; n++) {
				const int k = (int)active[n];
				if (k < k0 || k > k1) {
					double r[3], x[3];
					rigid_at(map, i, j, k, r, r, x);
					if (x[0] < 0 || x[0] > d[0] - 1 || x[1] < 0 || x[1] > d[1] - 1 || x[2] < 0 || x[2] > d[2] - 1) continue;
				}
				J[10][jn + m] = row[k];
				at[m++] = (float)k;
			}
			if (!m) continue;
			const int m4 = (m + 3) & ~3, m8 = (m + 7) & ~7;
			for (int n = m; n < m8; n++) at[n] = at[m - 1];
			// Pass 1: trilinear gather of 4-channel AoS mov; register-extracted indices & split FMA chains.
			const __m128 tx0 = (__m128)at_x[0].x, tdx0 = (__m128)at_x[0].dx;
			const __m128 tx1 = (__m128)at_x[1].x, tdx1 = (__m128)at_x[1].dx;
			const __m128 tx2 = (__m128)at_x[2].x, tdx2 = (__m128)at_x[2].dx;
			for (int n = 0; n < m4; n += 4) {
				const __m128 run = _mm_loadu_ps(at + n);
				__m128i c0, c1, c2;
				__m128 wx, wy, wz;
				if (all_inside) {
					const __m128 x0 = _mm_fmadd_ps(tdx0, run, tx0), f0 = _mm_floor_ps(x0); c0 = _mm_cvttps_epi32(f0); wx = _mm_sub_ps(x0, f0);
					const __m128 x1 = _mm_fmadd_ps(tdx1, run, tx1), f1 = _mm_floor_ps(x1); c1 = _mm_cvttps_epi32(f1); wy = _mm_sub_ps(x1, f1);
					const __m128 x2 = _mm_fmadd_ps(tdx2, run, tx2), f2 = _mm_floor_ps(x2); c2 = _mm_cvttps_epi32(f2); wz = _mm_sub_ps(x2, f2);
				} else {
					wx = track4_cells_avx2(&at_x[0], run, &c0);
					wy = track4_cells_avx2(&at_x[1], run, &c1);
					wz = track4_cells_avx2(&at_x[2], run, &c2);
				}
				const __m128 xy = _mm_mul_ps(wx, wy);
				const __m128 w[4] = {
					_mm_add_ps(_mm_sub_ps(_mm_sub_ps(one4, wx), wy), xy),
					_mm_sub_ps(wy, xy), _mm_sub_ps(wx, xy), xy
				};
				const __m128i cell = _mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(c0, n0_4), _mm_mullo_epi32(c1, n1_4)),
				                                   _mm_add_epi32(c2, _mm_cvttps_epi32(run)));
				__m128 hi0 = _mm_mul_ps(w[0], wz), lo0 = _mm_sub_ps(w[0], hi0);
				__m128 hi1 = _mm_mul_ps(w[1], wz), lo1 = _mm_sub_ps(w[1], hi1);
				__m128 hi2 = _mm_mul_ps(w[2], wz), lo2 = _mm_sub_ps(w[2], hi2);
				__m128 hi3 = _mm_mul_ps(w[3], wz), lo3 = _mm_sub_ps(w[3], hi3);
				_MM_TRANSPOSE4_PS(lo0, lo1, lo2, lo3);
				_MM_TRANSPOSE4_PS(hi0, hi1, hi2, hi3);
				const __m128 lvec[4] = { lo0, lo1, lo2, lo3 }, hvec[4] = { hi0, hi1, hi2, hi3 };
				int32_t idx[4];
				_mm_storeu_si128((__m128i *)idx, cell);
				if (up2 == 4) {
					for (int h = 0; h < 4; h++) {
						const ptrdiff_t off = 4 * (ptrdiff_t)idx[h];
						const __m256 lh = _mm256_insertf128_ps(_mm256_castps128_ps256(lvec[h]), hvec[h], 1);
						__m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(near[0] + off), _mm256_permute_ps(lh, 0x00));
						__m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(near[2] + off), _mm256_permute_ps(lh, 0xAA));
						a0 = _mm256_fmadd_ps(_mm256_loadu_ps(near[1] + off), _mm256_permute_ps(lh, 0x55), a0);
						a1 = _mm256_fmadd_ps(_mm256_loadu_ps(near[3] + off), _mm256_permute_ps(lh, 0xFF), a1);
						const __m256 acc = _mm256_add_ps(a0, a1);
						_mm_storeu_ps(M[n + h], _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
					}
				} else {
					for (int h = 0; h < 4; h++) {
						const ptrdiff_t off = 4 * (ptrdiff_t)idx[h];
						const __m128 lv = lvec[h], hv = hvec[h];
						__m128 o = zero4;
						o = _mm_fmadd_ps(_mm_loadu_ps(near[0] + off), _mm_add_ps(_mm_permute_ps(lv, 0x00), _mm_permute_ps(hv, 0x00)), o);
						o = _mm_fmadd_ps(_mm_loadu_ps(near[1] + off), _mm_add_ps(_mm_permute_ps(lv, 0x55), _mm_permute_ps(hv, 0x55)), o);
						o = _mm_fmadd_ps(_mm_loadu_ps(near[2] + off), _mm_add_ps(_mm_permute_ps(lv, 0xAA), _mm_permute_ps(hv, 0xAA)), o);
						o = _mm_fmadd_ps(_mm_loadu_ps(near[3] + off), _mm_add_ps(_mm_permute_ps(lv, 0xFF), _mm_permute_ps(hv, 0xFF)), o);
						_mm_storeu_ps(M[n + h], o);
					}
				}
			}
			for (int n = m; n < m8; n++) _mm_storeu_ps(M[n], zero4);
			// Pass 2: 8-wide AVX2+FMA Jacobian written directly into batched J[0..9][jn + n].
			const __m256 vp0 = _mm256_broadcast_ss(p),     vp1 = _mm256_broadcast_ss(p + 1),  vp2 = _mm256_broadcast_ss(p + 2);
			const __m256 vp3 = _mm256_broadcast_ss(p + 3), vp4 = _mm256_broadcast_ss(p + 4),  vp5 = _mm256_broadcast_ss(p + 5);
			const __m256 vp6 = _mm256_broadcast_ss(p + 6), vp7 = _mm256_broadcast_ss(p + 7),  vp8 = _mm256_broadcast_ss(p + 8);
			const __m256 vp9 = _mm256_broadcast_ss(p + 9), vp10 = _mm256_broadcast_ss(p + 10), vp11 = _mm256_broadcast_ss(p + 11);
			for (int n = 0; n < m8; n += 8) {
				__m128 u0 = _mm_loadu_ps(M[n]),     g00 = _mm_loadu_ps(M[n + 1]), g10 = _mm_loadu_ps(M[n + 2]), g20 = _mm_loadu_ps(M[n + 3]);
				__m128 u1 = _mm_loadu_ps(M[n + 4]), g01 = _mm_loadu_ps(M[n + 5]), g11 = _mm_loadu_ps(M[n + 6]), g21 = _mm_loadu_ps(M[n + 7]);
				_MM_TRANSPOSE4_PS(u0, g00, g10, g20);
				_MM_TRANSPOSE4_PS(u1, g01, g11, g21);
				const __m256 u  = _mm256_insertf128_ps(_mm256_castps128_ps256(u0),  u1,  1);
				const __m256 g0 = _mm256_insertf128_ps(_mm256_castps128_ps256(g00), g01, 1);
				const __m256 g1 = _mm256_insertf128_ps(_mm256_castps128_ps256(g10), g11, 1);
				const __m256 g2 = _mm256_insertf128_ps(_mm256_castps128_ps256(g20), g21, 1);
				const __m256 run = _mm256_loadu_ps(at + n);
				const __m256 x = _mm256_mul_ps(vjac8, _mm256_fmadd_ps(g2, vW6, _mm256_fmadd_ps(g1, vW3, _mm256_mul_ps(g0, vW0))));
				const __m256 y = _mm256_mul_ps(vjac8, _mm256_fmadd_ps(g2, vW7, _mm256_fmadd_ps(g1, vW4, _mm256_mul_ps(g0, vW1))));
				const __m256 z = _mm256_mul_ps(vjac8, _mm256_fmadd_ps(g2, vW8, _mm256_fmadd_ps(g1, vW5, _mm256_mul_ps(g0, vW2))));
				const __m256 b0 = _mm256_fmadd_ps(vp9,  run, vp6);
				const __m256 b1 = _mm256_fmadd_ps(vp10, run, vp7);
				const __m256 b2 = _mm256_fmadd_ps(vp11, run, vp8);
				const int dst = jn + n;
				_mm256_storeu_ps(&J[0][dst], _mm256_fmsub_ps(b1, z, _mm256_mul_ps(b2, y)));
				_mm256_storeu_ps(&J[1][dst], _mm256_fmsub_ps(b2, x, _mm256_mul_ps(b0, z)));
				_mm256_storeu_ps(&J[2][dst], _mm256_fmsub_ps(b0, y, _mm256_mul_ps(b1, x)));
				_mm256_storeu_ps(&J[3][dst], x);
				_mm256_storeu_ps(&J[4][dst], y);
				_mm256_storeu_ps(&J[5][dst], z);
				const __m256 gd = _mm256_fmadd_ps(z, vRe2, _mm256_fmadd_ps(y, vRe1, _mm256_mul_ps(x, vRe0)));
				_mm256_storeu_ps(&J[6][dst], _mm256_fmadd_ps(gd, _mm256_fmadd_ps(vp3, run, vp0), _mm256_mul_ps(u, vef0)));
				_mm256_storeu_ps(&J[7][dst], _mm256_fmadd_ps(gd, _mm256_fmadd_ps(vp4, run, vp1), _mm256_mul_ps(u, vef1)));
				_mm256_storeu_ps(&J[8][dst], _mm256_fmadd_ps(gd, _mm256_fmadd_ps(vp5, run, vp2), _mm256_mul_ps(u, vef2)));
				_mm256_storeu_ps(&J[9][dst], _mm256_mul_ps(vjac8, u));
			}
			jn += m;
			if (jn >= J_BATCH) FLUSH_GRAM();
		}
	}
	if (jn > 0) FLUSH_GRAM();
#undef FLUSH_GRAM
	const double scale = S[9][9] > 0 ? S[9][10] / S[9][9] : 1;
	for (int a = 0; a < 9; a++) {
		rhs[a] = scale * (S[a][10] - scale * S[a][9]);
		for (int b = a; b < 9; b++) N[9 * b + a] = N[9 * a + b] = S[a][b] * scale * scale;
	}
}

SC_AVX2_FN static int fit_eddy_avx2(const sc_geom *g, const float *acq, const float *pred, double coef[4], size_t *used_ws, float *line_ws, int *cell_ws) {
	const int *d = g->d, n = d[2];
	const size_t m = (size_t)n + 1;
	float top = 0;
	size_t nused = 0;
	memset(coef, 0, K * sizeof(double));
	size_t nline = g->nline;
	size_t *used = used_ws ? used_ws : SC_NEW(size_t, nline);
	float lmax_buf[16384];
	float *lmax = nline <= 16384 ? lmax_buf : (nline <= ((size_t)1 << 30) ? SC_NEW(float, nline) : NULL);
	if (!used || !lmax) { if (!used_ws) free(used); if (lmax != lmax_buf) free(lmax); return 0; }
	// Single-pass scan over pred: record per-line maximum and global maximum (eliminates second full-volume pass).
	for (size_t i = 0; i < nline; i++) {
		const float *pr = pred + i * (size_t)n;
		__m256 lm = _mm256_setzero_ps();
		int k = 0;
		for (; k + 8 <= n; k += 8) lm = _mm256_max_ps(lm, _mm256_loadu_ps(pr + k));
		const __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(lm), _mm256_extractf128_ps(lm, 1));
		const __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
		float lt = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
		for (; k < n; k++) if (pr[k] > lt) lt = pr[k];
		lmax[i] = lt;
		if (lt > top) top = lt;
	}
	const float thr = (float)(0.05 * (double)top);
	for (size_t i = 0; i < nline; i++) if (lmax[i] > thr) used[nused++] = i;
	if (lmax != lmax_buf) free(lmax);
	if (nused < K + 1) {
		size_t count = 0;
		for (size_t l = 0; l < nused; l++) {
			const float *pr = pred + used[l] * (size_t)n;
			for (int k = 0; k < n; k++) count += pr[k] > thr;
		}
		if (count < K + 1) { if (!used_ws) free(used); return 1; }
	}
	const __m256 vthr = _mm256_set1_ps(thr);
	const size_t pad = m + 9;
	float *line = line_ws ? line_ws : SC_NEW(float, 4 * pad);
	int *cell = cell_ws ? cell_ws : SC_NEW(int, pad);
	if (!line || !cell) { if (!used_ws) free(used); if (!line_ws) free(line); if (!cell_ws) free(cell); return 0; }
	float *in = line, *frac = in + pad, *warped = frac + pad + 1, *b3 = warped + pad - 1;
	const double inv_h2 = 1.0 / (d[2] / 2.0);
	for (int k = 0; k < n + 8; k++) b3[k] = (float)(-1.0 + k * inv_h2);
	const __m256 half = _mm256_set1_ps(0.5f), zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
	const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256 ramp = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
	const __m256 vn = _mm256_set1_ps((float)n), vnm1 = _mm256_set1_ps((float)(n - 1));
	for (int it = 0; it < 3; it++) {
		double N[K * K] = { 0 }, rhs[K] = { 0 }, dc[K];
		const double step2 = coef[3] * inv_h2;
		for (size_t l = 0; l < nused; l++) {
			const size_t i = used[l];
			const float *p = pred + i * (size_t)n, *raw = acq + i * (size_t)n;
			const double basis[3] = { 1, eddy_x(d, 0, (int)(i / (size_t)d[1])), eddy_x(d, 1, (int)(i % (size_t)d[1])) };
			float *samples = it ? in : warped;
			int k = 0;
			for (; k + 8 <= n; k += 8) _mm256_storeu_ps(samples + k, _mm256_max_ps(_mm256_loadu_ps(raw + k), zero));
			for (; k < n; k++) samples[k] = raw[k] > 0 ? raw[k] : 0;
			if (it) {
				const double base = coef[0] + coef[1] * basis[1] + coef[2] * basis[2] - coef[3];
				const __m256 v0 = _mm256_set1_ps((float)(base - 0.5 * step2)), v1 = _mm256_set1_ps((float)step2);
				for (int e = 0; e <= n; e += 8) {
					const __m256 at = _mm256_add_ps(_mm256_set1_ps((float)e), ramp);
					const __m256 near = n > 2 ? _mm256_min_ps(_mm256_max_ps(at, one), vnm1) : _mm256_fmadd_ps(at, half, half);
					const __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(v1, near, v0), _mm256_sub_ps(zero, at)), _mm256_sub_ps(vn, at));
					__m256 fc = _mm256_floor_ps(x);
					const __m256 over = _mm256_cmp_ps(fc, _mm256_sub_ps(vnm1, at), _CMP_GT_OQ);
					fc = _mm256_add_ps(fc, _mm256_and_ps(over, _mm256_set1_ps(-1.0f)));
					_mm256_storeu_si256((__m256i *)(cell + e), _mm256_cvttps_epi32(fc));
					_mm256_storeu_ps(frac + e, _mm256_sub_ps(x, fc));
				}
				for (k = 0; k < n; k += 8) {
					const int *c = cell + k;
					if (k + 8 <= n && _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)c),
					                                                          _mm256_loadu_si256((const __m256i *)(c + 1)))) == -1) {
						const float *v = in + k + c[0];
						const __m256 a = _mm256_mul_ps(_mm256_loadu_ps(v), _mm256_sub_ps(one, _mm256_loadu_ps(frac + k)));
						const __m256 w = _mm256_fmadd_ps(_mm256_loadu_ps(v + 1), _mm256_loadu_ps(frac + k + 1), a);
						_mm256_storeu_ps(warped + k, _mm256_and_ps(w, absmask));
					} else
						for (int h = k; h < k + 8 && h < n; h++) {
							const int from = h + cell[h], to = h + 1 + cell[h + 1];
							float sum = in[from] * (1 - frac[h]) + in[to] * frac[h + 1];
							for (int q = from + 1; q < to; q++) sum += in[q];
							for (int q = to; q <= from; q++) sum -= in[q];
							warped[h] = fabsf(sum);
						}
				}
			}
			warped[-1] = 2 * warped[0] - warped[1];
			warped[n] = 2 * warped[n - 1] - warped[n - 2];
			__m256 gg = zero, gb = zero, gbb = zero, gr = zero, grb = zero;
			for (k = 0; k + 8 <= n; k += 8) {
				const __m256 pv = _mm256_loadu_ps(p + k), b = _mm256_loadu_ps(b3 + k);
				const __m256 mask = _mm256_cmp_ps(pv, vthr, _CMP_GT_OQ);
				const __m256 gv = _mm256_and_ps(mask, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(warped + k + 1), _mm256_loadu_ps(warped + k - 1)), half));
				const __m256 res = _mm256_and_ps(mask, _mm256_sub_ps(pv, _mm256_loadu_ps(warped + k)));
				const __m256 g2 = _mm256_mul_ps(gv, gv), g2b = _mm256_mul_ps(g2, b), g1 = _mm256_mul_ps(gv, res);
				gg = _mm256_add_ps(gg, g2); gb = _mm256_add_ps(gb, g2b); gbb = _mm256_fmadd_ps(g2b, b, gbb);
				gr = _mm256_add_ps(gr, g1); grb = _mm256_fmadd_ps(g1, b, grb);
			}
			double h4[4];
			_mm256_storeu_pd(h4, hsum4_256_avx2((const __m256[4]){ gg, gb, gr, gbb }));
			double s0 = h4[0], s1 = h4[1], r0 = h4[2], s2 = h4[3], r1 = hsum256_ps_to_f64(grb);
			for (; k < n; k++) {
				const float pv = p[k];
				if (!(pv > thr)) continue;
				const float b = b3[k], gv = (warped[k + 1] - warped[k - 1]) * 0.5f, res = pv - warped[k];
				const float g2 = gv * gv, g2b = g2 * b, g1 = gv * res;
				s0 += (double)g2; s1 += (double)g2b; s2 += (double)(g2b * b);
				r0 += (double)g1; r1 += (double)(g1 * b);
			}
			for (int a = 0; a < 3; a++) {
				rhs[a] += basis[a] * r0;
				for (int b = a; b < 3; b++) N[K * a + b] += basis[a] * basis[b] * s0;
				N[K * a + 3] += basis[a] * s1;
			}
			rhs[3] += r1;
			N[15] += s2;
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

SC_AVX2_FN static void joint_resample_avx2(const sc_geom *g, const float *raw, const float *fg, const double M[16], const double coef[4], const unsigned char *lines, float *out) {
	const int *d = g->d, d0 = d[0], d1 = d[1], d2 = d[2];
	const size_t s1 = (size_t)d2, s0 = (size_t)d1 * s1, side[4] = { 0, s1, s0, s0 + s1 };
	const double kz = 1 + coef[3] / (d2 / 2.0);
	const __m256 jac = _mm256_set1_ps((float)fabs(kz)), one = _mm256_set1_ps(1.0f), none = _mm256_setzero_ps();
	const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256i ramp8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
	const __m256i n0 = _mm256_set1_epi32((int)s0), n1 = _mm256_set1_epi32(d2);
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
				const __m256d hi = _mm256_set1_pd(d2 - 1), top = _mm256_set1_pd(d2 - 2);
				int k = 0;
				for (; k + 8 <= d2; k += 8) {
					// Match cell_of: a float coordinate can erase small displacements at large k.
					__m128 frac[2];
					__m128i cells[2];
					for (int h = 0; h < 2; h++) {
						const int j0 = k + 4 * h;
						const __m256d pos = _mm256_setr_pd(j0, j0 + 1, j0 + 2, j0 + 3);
						const __m256d at = _mm256_add_pd(pos, _mm256_cvtps_pd(_mm_loadu_ps(f + j0)));
						const __m256d x = _mm256_min_pd(_mm256_max_pd(at, _mm256_setzero_pd()), hi);
						const __m256d fc = _mm256_min_pd(_mm256_floor_pd(x), top);
						frac[h] = _mm256_cvtpd_ps(_mm256_sub_pd(x, fc));
						cells[h] = _mm256_cvttpd_epi32(fc);
					}
					const __m256 w = _mm256_insertf128_ps(_mm256_castps128_ps256(frac[0]), frac[1], 1);
					const __m256i ci = _mm256_inserti128_si256(_mm256_castsi128_si256(cells[0]), cells[1], 1);
					int first;
					__m256 va, vb;
					if (consecutive8(ci, &first)) {
						va = _mm256_loadu_ps(v + first);
						vb = _mm256_loadu_ps(v + first + 1);
					} else {
						const __m256i delta = _mm256_sub_epi32(ci, _mm256_set1_epi32(first));
						if (_mm256_testz_si256(delta, _mm256_set1_epi32(~7)) && first + 8 < d2) {
							va = _mm256_permutevar8x32_ps(_mm256_loadu_ps(v + first), delta);
							vb = _mm256_permutevar8x32_ps(_mm256_loadu_ps(v + first + 1), delta);
						} else {
							int32_t idx[8]; _mm256_storeu_si256((__m256i *)idx, ci);
							load_pairs8(v, idx, &va, &vb);
						}
					}
					const __m256 interp = _mm256_fmadd_ps(_mm256_sub_ps(vb, va), w, va);
					const __m256 sc = _mm256_and_ps(_mm256_add_ps(one, _mm256_loadu_ps(df + k)), absmask);
					_mm256_storeu_ps(out + l + k, _mm256_mul_ps(interp, sc));
				}
				for (; k < d2; k++) {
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
				const int rlen = d2 - k0 < RUN ? d2 - k0 : RUN;
				track8 t[3];
				for (int a = 0; a < 3; a++) {
					track tr = track_start(x[a] + M[4 * a + 2] * kz * k0, M[4 * a + 2] * kz, rlen, d[a], a == 2);
					t[a] = track8_from(&tr);
				}
				const size_t corner = (size_t)t[0].base * s0 + (size_t)t[1].base * s1 + (size_t)t[2].base;
				const ptrdiff_t safe_hi = (ptrdiff_t)g->nv - (ptrdiff_t)(corner + side[3]) - 8;
				const ptrdiff_t safe_hi16 = safe_hi - 8;
				const float *near[4], *fnear[4];
				for (int r = 0; r < 4; r++) { near[r] = raw + corner + side[r]; fnear[r] = fg ? fg + corner + side[r] : NULL; }
				const __m256i max_q = _mm256_set1_epi32(rlen - 1);
				const __m256i winmask = _mm256_set1_epi32(~7);
				const __m256i winmask16 = _mm256_set1_epi32(~15);
				const int all_inside = t[0].inside & t[1].inside & t[2].inside;
				for (int q = 0; q < rlen; q += 8) {
					const int left = rlen - q;
					__m256i ahead = _mm256_add_epi32(_mm256_set1_epi32(q), ramp8);
					if (left < 8) ahead = _mm256_min_epi32(ahead, max_q);
					const __m256 at = _mm256_cvtepi32_ps(ahead);
					__m256i c0, c1, c2;
					__m256 wx, wy;
					if (all_inside) {
						const __m256 x0 = _mm256_fmadd_ps(t[0].dx, at, t[0].x), f0 = _mm256_floor_ps(x0); c0 = _mm256_cvttps_epi32(f0); wx = _mm256_sub_ps(x0, f0);
						const __m256 x1 = _mm256_fmadd_ps(t[1].dx, at, t[1].x), f1 = _mm256_floor_ps(x1); c1 = _mm256_cvttps_epi32(f1); wy = _mm256_sub_ps(x1, f1);
					} else {
						wx = track8_cells(&t[0], at, &c0);
						wy = track8_cells(&t[1], at, &c1);
					}
					const __m256 xy = _mm256_mul_ps(wx, wy);
					const __m256 w[4] = {
						_mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(one, wx), wy), xy),
						_mm256_sub_ps(wy, xy), _mm256_sub_ps(wx, xy), xy
					};
					const __m256i in = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c0, n0), _mm256_mullo_epi32(c1, n1)), ahead);
					__m256 shift = none, scale = jac;
					if (fg) {
						__m256 wz;
						if (all_inside) {
							const __m256 x2 = _mm256_fmadd_ps(t[2].dx, at, t[2].x), f2 = _mm256_floor_ps(x2); c2 = _mm256_cvttps_epi32(f2); wz = _mm256_sub_ps(x2, f2);
						} else {
							wz = track8_cells(&t[2], at, &c2);
						}
						const __m256i cell = _mm256_add_epi32(in, c2);
						int first;
						__m256 v0, v1, v2, v3;
						if (consecutive8(cell, &first)) {
							const float *f0p = fnear[0] + first, *df0p = f0p + g->nv;
							v0 = _mm256_mul_ps(w[0], _mm256_loadu_ps(f0p));
							v1 = _mm256_mul_ps(w[0], _mm256_loadu_ps(f0p + 1));
							v2 = _mm256_mul_ps(w[0], _mm256_loadu_ps(df0p));
							v3 = _mm256_mul_ps(w[0], _mm256_loadu_ps(df0p + 1));
							for (int r = 1; r < 4; r++) {
								const float *f = fnear[r] + first, *df = f + g->nv;
								v0 = _mm256_fmadd_ps(w[r], _mm256_loadu_ps(f), v0);
								v1 = _mm256_fmadd_ps(w[r], _mm256_loadu_ps(f + 1), v1);
								v2 = _mm256_fmadd_ps(w[r], _mm256_loadu_ps(df), v2);
								v3 = _mm256_fmadd_ps(w[r], _mm256_loadu_ps(df + 1), v3);
							}
						} else {
							const __m256i delta = _mm256_sub_epi32(cell, _mm256_set1_epi32(first));
							if (_mm256_testz_si256(delta, winmask) && (ptrdiff_t)first < safe_hi) {
								v0 = v1 = v2 = v3 = none;
								for (int r = 0; r < 4; r++) {
									const float *f = fnear[r] + first, *df = f + g->nv;
									v0 = _mm256_fmadd_ps(w[r], _mm256_permutevar8x32_ps(_mm256_loadu_ps(f), delta), v0);
									v1 = _mm256_fmadd_ps(w[r], _mm256_permutevar8x32_ps(_mm256_loadu_ps(f + 1), delta), v1);
									v2 = _mm256_fmadd_ps(w[r], _mm256_permutevar8x32_ps(_mm256_loadu_ps(df), delta), v2);
									v3 = _mm256_fmadd_ps(w[r], _mm256_permutevar8x32_ps(_mm256_loadu_ps(df + 1), delta), v3);
								}
							} else {
								v0 = v1 = v2 = v3 = none;
								int32_t idx[8]; _mm256_storeu_si256((__m256i *)idx, cell);
								for (int r = 0; r < 4; r++) {
									__m256 a0, b0, a1, b1;
									load_pairs8(fnear[r], idx, &a0, &b0);
									load_pairs8(fnear[r] + g->nv, idx, &a1, &b1);
									v0 = _mm256_fmadd_ps(w[r], a0, v0); v1 = _mm256_fmadd_ps(w[r], b0, v1);
									v2 = _mm256_fmadd_ps(w[r], a1, v2); v3 = _mm256_fmadd_ps(w[r], b1, v3);
								}
							}
						}
						shift = _mm256_fmadd_ps(_mm256_sub_ps(v1, v0), wz, v0);
						const __m256 grad = _mm256_fmadd_ps(_mm256_sub_ps(v3, v2), wz, v2);
						scale = _mm256_mul_ps(jac, _mm256_and_ps(_mm256_add_ps(one, grad), absmask));
					}
					const __m256 wz = track8_clamped(&t[2], at, shift, &c2);
					const __m256i cell = _mm256_add_epi32(in, c2);
					__m256 a, b;
					int first;
					if (consecutive8(cell, &first)) {
						const float *v0p = near[0] + first;
						a = _mm256_mul_ps(w[0], _mm256_loadu_ps(v0p));
						b = _mm256_mul_ps(w[0], _mm256_loadu_ps(v0p + 1));
						for (int r = 1; r < 4; r++) {
							const float *v = near[r] + first;
							a = _mm256_fmadd_ps(w[r], _mm256_loadu_ps(v), a);
							b = _mm256_fmadd_ps(w[r], _mm256_loadu_ps(v + 1), b);
						}
					} else {
						const __m256i delta = _mm256_sub_epi32(cell, _mm256_set1_epi32(first));
						if (_mm256_testz_si256(delta, winmask) && (ptrdiff_t)first < safe_hi) {
							const float *v0p = near[0] + first;
							a = _mm256_mul_ps(w[0], _mm256_permutevar8x32_ps(_mm256_loadu_ps(v0p), delta));
							b = _mm256_mul_ps(w[0], _mm256_permutevar8x32_ps(_mm256_loadu_ps(v0p + 1), delta));
							for (int r = 1; r < 4; r++) {
								const float *v = near[r] + first;
								a = _mm256_fmadd_ps(w[r], _mm256_permutevar8x32_ps(_mm256_loadu_ps(v), delta), a);
								b = _mm256_fmadd_ps(w[r], _mm256_permutevar8x32_ps(_mm256_loadu_ps(v + 1), delta), b);
							}
						} else if (_mm256_testz_si256(delta, winmask16) && (ptrdiff_t)first < safe_hi16) {
							const __m256 hi_sel = _mm256_castsi256_ps(_mm256_slli_epi32(delta, 28));
							a = b = none;
							for (int r = 0; r < 4; r++) {
								const float *v = near[r] + first;
								const __m256 ar = _mm256_blendv_ps(_mm256_permutevar8x32_ps(_mm256_loadu_ps(v), delta),
								                                   _mm256_permutevar8x32_ps(_mm256_loadu_ps(v + 8), delta), hi_sel);
								const __m256 br = _mm256_blendv_ps(_mm256_permutevar8x32_ps(_mm256_loadu_ps(v + 1), delta),
								                                   _mm256_permutevar8x32_ps(_mm256_loadu_ps(v + 9), delta), hi_sel);
								a = _mm256_fmadd_ps(w[r], ar, a);
								b = _mm256_fmadd_ps(w[r], br, b);
							}
						} else {
							a = b = none;
							int32_t idx[8]; _mm256_storeu_si256((__m256i *)idx, cell);
							for (int r = 0; r < 4; r++) {
								__m256 ar, br;
								load_pairs8(near[r], idx, &ar, &br);
								a = _mm256_fmadd_ps(w[r], ar, a);
								b = _mm256_fmadd_ps(w[r], br, b);
							}
						}
					}
					const __m256 o = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(b, a), wz, a), scale);
					if (left >= 8) _mm256_storeu_ps(out + l + k0 + q, o);
					else if (left == 4) _mm_storeu_ps(out + l + k0 + q, _mm256_castps256_ps128(o));
					else { float tmp[8]; _mm256_storeu_ps(tmp, o); for (int h = 0; h < left; h++) out[l + k0 + q + h] = tmp[h]; }
				}
			}
		}
}
