// sc_apply.c -- Stage 5, the sum-conserving correction, and the maps derived
// from a field.
#include "sc_core.h"
#include "sc_simd.h"

#ifdef SC_AVX2
SC_AVX2_FN static inline void transpose8x8_ps(__m256 r[8]) {
	__m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
	__m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
	__m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
	__m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
	__m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
	__m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
	__m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
	__m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
	r[0] = _mm256_permute2f128_ps(s0, s4, 0x20); r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
	r[2] = _mm256_permute2f128_ps(s2, s6, 0x20); r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
	r[4] = _mm256_permute2f128_ps(s0, s4, 0x31); r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
	r[6] = _mm256_permute2f128_ps(s2, s6, 0x31); r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Transpose 8x8 scanner tiles with scalar tails, keeping NIfTI scaling exact.
SC_AVX2_FN static void load16(const sc_series *s, size_t base, const sc_geom *g, float *out) {
	const int nx = g->d[0], nz = g->d[1], ny = g->d[2];
	const size_t stride = (size_t)nz * (size_t)ny;
	const int unscaled = s->slope == 1.0 && s->inter == 0.0;
	const int zero_inter = s->inter == 0.0;
	const int is_signed = s->datatype == 4;
	const __m256d m = _mm256_set1_pd(s->slope), b = _mm256_set1_pd(s->inter);
	for (int z = 0; z < nz; z++) {
		const uint16_t *slice = (const uint16_t *)s->data + base + (size_t)z * g->fs[1];
		int x = 0;
		for (; x + 8 <= nx; x += 8) {
			float *dst = out + (size_t)x * stride + (size_t)z * (size_t)ny;
			int y = 0;
			if (unscaled) {
				if (is_signed) {
					for (; y + 8 <= ny; y += 8) {
						__m256 row[8];
						for (int r = 0; r < 8; r++)
							row[r] = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(slice + x + (size_t)(y + r) * (size_t)nx))));
						transpose8x8_ps(row);
						for (int r = 0; r < 8; r++) _mm256_storeu_ps(dst + (size_t)r * stride + y, row[r]);
					}
				} else {
					for (; y + 8 <= ny; y += 8) {
						__m256 row[8];
						for (int r = 0; r < 8; r++)
							row[r] = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(slice + x + (size_t)(y + r) * (size_t)nx))));
						transpose8x8_ps(row);
						for (int r = 0; r < 8; r++) _mm256_storeu_ps(dst + (size_t)r * stride + y, row[r]);
					}
				}
			} else if (zero_inter && !is_signed) {
				for (; y + 8 <= ny; y += 8) {
					__m256 row[8];
					for (int r = 0; r < 8; r++) {
						const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(slice + x + (size_t)(y + r) * (size_t)nx)));
						const __m128 lo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(v)), m));
						const __m128 hi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(v, 1)), m));
						row[r] = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
					}
					transpose8x8_ps(row);
					for (int r = 0; r < 8; r++) _mm256_storeu_ps(dst + (size_t)r * stride + y, row[r]);
				}
			} else {
				for (; y + 8 <= ny; y += 8) {
					__m256 row[8];
					for (int r = 0; r < 8; r++) {
						const __m128i u = _mm_loadu_si128((const __m128i *)(slice + x + (size_t)(y + r) * (size_t)nx));
						const __m256i v = is_signed ? _mm256_cvtepi16_epi32(u) : _mm256_cvtepu16_epi32(u);
						const __m128 lo = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(v)), m), b));
						const __m128 hi = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(v, 1)), m), b));
						row[r] = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
					}
					transpose8x8_ps(row);
					for (int r = 0; r < 8; r++) _mm256_storeu_ps(dst + (size_t)r * stride + y, row[r]);
				}
			}
			for (; y < ny; y++) {
				for (int r = 0; r < 8; r++) {
					const uint16_t u = slice[x + r + (size_t)y * (size_t)nx];
					const double v = is_signed ? (double)(int16_t)u : (double)u;
					dst[(size_t)r * stride + y] = (float)(v * s->slope + s->inter);
				}
			}
		}
		for (; x < nx; x++) {
			float *dst = out + (size_t)x * stride + (size_t)z * (size_t)ny;
			for (int y = 0; y < ny; y++) {
				const uint16_t u = slice[x + (size_t)y * (size_t)nx];
				const double v = is_signed ? (double)(int16_t)u : (double)u;
				dst[y] = (float)(v * s->slope + s->inter);
			}
		}
	}
}

SC_AVX2_FN static void store_f_avx2(const sc_geom *g, const float *v, float *out) {
	const int nx = g->d[0], nz = g->d[1], ny = g->d[2];
	const size_t stride = (size_t)nz * (size_t)ny, s1 = g->fs[1];
	for (int z = 0; z < nz; z++) {
		float *slice = out + (size_t)z * s1;
		int x = 0;
		for (; x + 8 <= nx; x += 8) {
			const float *src = v + (size_t)x * stride + (size_t)z * (size_t)ny;
			int y = 0;
			for (; y + 8 <= ny; y += 8) {
				__m256 row[8];
				for (int r = 0; r < 8; r++) row[r] = _mm256_loadu_ps(src + (size_t)r * stride + y);
				transpose8x8_ps(row);
				for (int r = 0; r < 8; r++) _mm256_storeu_ps(slice + x + (size_t)(y + r) * (size_t)nx, row[r]);
			}
			for (; y < ny; y++)
				for (int r = 0; r < 8; r++) slice[x + r + (size_t)y * (size_t)nx] = src[(size_t)r * stride + y];
		}
		for (; x < nx; x++) {
			const float *src = v + (size_t)x * stride + (size_t)z * (size_t)ny;
			for (int y = 0; y < ny; y++) slice[x + (size_t)y * (size_t)nx] = src[y];
		}
	}
}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static inline void transpose4x4_f32(float32x4_t *r0, float32x4_t *r1, float32x4_t *r2, float32x4_t *r3) {
	const float32x4x2_t t0 = vtrnq_f32(*r0, *r1);
	const float32x4x2_t t1 = vtrnq_f32(*r2, *r3);
	*r0 = vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0]));
	*r1 = vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1]));
	*r2 = vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0]));
	*r3 = vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1]));
}

static void load16_neon(const sc_series *s, size_t base, const sc_geom *g, float *out) {
	const int nx = g->d[0], nz = g->d[1], ny = g->d[2];
	const size_t stride = (size_t)nz * (size_t)ny;
	const int unscaled = s->slope == 1.0 && s->inter == 0.0;
	const int is_signed = s->datatype == 4;
	const float64x2_t vm = vdupq_n_f64(s->slope), vb = vdupq_n_f64(s->inter);
	for (int z = 0; z < nz; z++) {
		const uint16_t *slice = (const uint16_t *)s->data + base + (size_t)z * g->fs[1];
		int x = 0;
		for (; x + 4 <= nx; x += 4) {
			float *dst = out + (size_t)x * stride + (size_t)z * (size_t)ny;
			int y = 0;
			for (; y + 4 <= ny; y += 4) {
				float32x4_t row[4];
				for (int r = 0; r < 4; r++) {
					const uint16_t *p = slice + x + (size_t)(y + r) * (size_t)nx;
					const float32x4_t f = is_signed ? vcvtq_f32_s32(vmovl_s16(vld1_s16((const int16_t *)p)))
					                                : vcvtq_f32_u32(vmovl_u16(vld1_u16(p)));
					if (unscaled) {
						row[r] = f;
					} else {
						const float64x2_t lo = vaddq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(f)), vm), vb);
						const float64x2_t hi = vaddq_f64(vmulq_f64(vcvt_f64_f32(vget_high_f32(f)), vm), vb);
						row[r] = vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi));
					}
				}
				transpose4x4_f32(&row[0], &row[1], &row[2], &row[3]);
				for (int r = 0; r < 4; r++) vst1q_f32(dst + (size_t)r * stride + y, row[r]);
			}
			for (; y < ny; y++)
				for (int r = 0; r < 4; r++) {
					const uint16_t u = slice[x + r + (size_t)y * (size_t)nx];
					const double v = is_signed ? (double)(int16_t)u : (double)u;
					dst[(size_t)r * stride + y] = (float)(v * s->slope + s->inter);
				}
		}
		for (; x < nx; x++) {
			float *dst = out + (size_t)x * stride + (size_t)z * (size_t)ny;
			for (int y = 0; y < ny; y++) {
				const uint16_t u = slice[x + (size_t)y * (size_t)nx];
				const double v = is_signed ? (double)(int16_t)u : (double)u;
				dst[y] = (float)(v * s->slope + s->inter);
			}
		}
	}
}

static void load32_neon(const sc_series *s, size_t base, const sc_geom *g, float *out) {
	const int nx = g->d[0], nz = g->d[1], ny = g->d[2];
	const size_t stride = (size_t)nz * (size_t)ny;
	const int unscaled = s->slope == 1.0 && s->inter == 0.0;
	const float64x2_t vm = vdupq_n_f64(s->slope), vb = vdupq_n_f64(s->inter);
	for (int z = 0; z < nz; z++) {
		const float *slice = (const float *)s->data + base + (size_t)z * g->fs[1];
		int x = 0;
		for (; x + 4 <= nx; x += 4) {
			float *dst = out + (size_t)x * stride + (size_t)z * (size_t)ny;
			int y = 0;
			for (; y + 4 <= ny; y += 4) {
				float32x4_t row[4];
				for (int r = 0; r < 4; r++) {
					const float32x4_t f = vld1q_f32(slice + x + (size_t)(y + r) * (size_t)nx);
					if (unscaled) {
						row[r] = f;
					} else {
						const float64x2_t lo = vaddq_f64(vmulq_f64(vcvt_f64_f32(vget_low_f32(f)), vm), vb);
						const float64x2_t hi = vaddq_f64(vmulq_f64(vcvt_f64_f32(vget_high_f32(f)), vm), vb);
						row[r] = vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi));
					}
				}
				transpose4x4_f32(&row[0], &row[1], &row[2], &row[3]);
				for (int r = 0; r < 4; r++) vst1q_f32(dst + (size_t)r * stride + y, row[r]);
			}
			for (; y < ny; y++)
				for (int r = 0; r < 4; r++)
					dst[(size_t)r * stride + y] = (float)((double)slice[x + r + (size_t)y * (size_t)nx] * s->slope + s->inter);
		}
		for (; x < nx; x++) {
			float *dst = out + (size_t)x * stride + (size_t)z * (size_t)ny;
			for (int y = 0; y < ny; y++)
				dst[y] = (float)((double)slice[x + (size_t)y * (size_t)nx] * s->slope + s->inter);
		}
	}
}

static void store_f_neon(const sc_geom *g, const float *v, float *out) {
	const int nx = g->d[0], nz = g->d[1], ny = g->d[2];
	const size_t stride = (size_t)nz * (size_t)ny, s1 = g->fs[1];
	for (int z = 0; z < nz; z++) {
		float *slice = out + (size_t)z * s1;
		int x = 0;
		for (; x + 4 <= nx; x += 4) {
			const float *src = v + (size_t)x * stride + (size_t)z * (size_t)ny;
			int y = 0;
			for (; y + 4 <= ny; y += 4) {
				float32x4_t row[4];
				for (int r = 0; r < 4; r++) row[r] = vld1q_f32(src + (size_t)r * stride + y);
				transpose4x4_f32(&row[0], &row[1], &row[2], &row[3]);
				for (int r = 0; r < 4; r++) vst1q_f32(slice + x + (size_t)(y + r) * (size_t)nx, row[r]);
			}
			for (; y < ny; y++)
				for (int r = 0; r < 4; r++) slice[x + r + (size_t)y * (size_t)nx] = src[(size_t)r * stride + y];
		}
		for (; x < nx; x++) {
			const float *src = v + (size_t)x * stride + (size_t)z * (size_t)ny;
			for (int y = 0; y < ny; y++) slice[x + (size_t)y * (size_t)nx] = src[y];
		}
	}
}
#endif

int sc_datatype_bytes(int t) {
	switch (t) {
		case 2: case 256: return 1;              // uint8, int8
		case 4: case 512: return 2;              // int16, uint16
		case 8: case 768: case 16: return 4;     // int32, uint32, float32
		case 64: case 1024: case 1280: return 8; // float64, int64, uint64
		default: return 0;
	}
}

static size_t line_start(const sc_geom *g, size_t line) {
	return line / (size_t)g->d[1] * g->fs[0] + line % (size_t)g->d[1] * g->fs[1];
}

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define REAL float
#define NAME(x) CAT(x, _f)
#include "sc_apply.inc"
#undef REAL
#undef NAME
#define REAL double
#define NAME(x) x
#include "sc_apply.inc"
#undef REAL
#undef NAME

typedef struct { const sc_series *s; const sc_geom *g; const int *vols; int nvols, f32; double *out; } mean_b0_ctx;

static void mean_b0_slice_task(size_t j0, size_t j1, void *arg, void *ws) {
	const mean_b0_ctx *c = (const mean_b0_ctx *)arg;
	const sc_series *s = c->s;
	const sc_geom *g = c->g;
	const int d0 = g->d[0], d1 = g->d[1], d2 = g->d[2], nvols = c->nvols, f32 = c->f32;
	const size_t s1 = g->fs[1], s2 = g->fs[2];
	const double m = s->slope, b = s->inter;
	(void)ws;
	for (size_t j = j0; j < j1; j++) {
		for (int i = 0; i < d0; i++) memset(c->out + ((size_t)i * (size_t)d1 + j) * (size_t)d2, 0, (size_t)d2 * sizeof(double));
		for (int t = 0; t < nvols; t++) {
			const int div = t == nvols - 1 && nvols > 1;
			const size_t base = (size_t)c->vols[t] * g->nv + j * s1;
#define MTILE(code, T) case code: { \
			const T *slice = (const T *)s->data + base; \
			for (int i0 = 0; i0 < d0; i0 += 8) { \
				const int ie = i0 + 8 < d0 ? i0 + 8 : d0; \
				for (int k0 = 0; k0 < d2; k0 += 8) { \
					const int ke = k0 + 8 < d2 ? k0 + 8 : d2; \
					for (int k = k0; k < ke; k++) { \
						const T *src = slice + (size_t)k * s2; \
						for (int i = i0; i < ie; i++) { \
							double *dst = c->out + ((size_t)i * (size_t)d1 + j) * (size_t)d2 + (size_t)k; \
							const double val = (double)src[i] * m + b; \
							if (f32) *dst = div ? ((float)*dst + (float)val) / nvols : (float)*dst + (float)val; \
							else *dst = div ? (*dst + val) / nvols : *dst + val; \
						} \
					} \
				} \
			} break; }
			switch (s->datatype) {
				MTILE(2, uint8_t) MTILE(256, int8_t) MTILE(4, int16_t) MTILE(512, uint16_t) MTILE(8, int32_t) MTILE(768, uint32_t)
				MTILE(16, float) MTILE(64, double) MTILE(1024, int64_t) MTILE(1280, uint64_t)
				default: break;
			}
#undef MTILE
		}
	}
}

static void mean_b0_line_task(size_t i0, size_t i1, void *arg, void *ws) {
	const mean_b0_ctx *c = (const mean_b0_ctx *)arg;
	const sc_series *s = c->s;
	const sc_geom *g = c->g;
	const int d2 = g->d[2], nvols = c->nvols;
	double *line = (double *)ws;
	for (size_t i = i0; i < i1; i++) {
		double *dst = c->out + i * (size_t)d2;
		const size_t ls = line_start(g, i);
		memset(dst, 0, (size_t)d2 * sizeof(double));
		for (int t = 0; t < nvols; t++) {
			const int div = t == nvols - 1 && nvols > 1;
			load_run(s, (size_t)c->vols[t] * g->nv + ls, g->fs[2], d2, line);
			sc_add_b0(s, (size_t)d2, line, dst, div ? nvols : 0);
		}
	}
}

sc_status sc_mean_b0(const sc_series *s, const sc_geom *g, const int *vols, int nvols, sc_pool *pool, double *out) {
	if (nvols <= 0) return SC_ERR_ARG;
	const int f32 = s->datatype == 16 && s->slope == 1 && s->inter == 0;
	mean_b0_ctx c = { s, g, vols, nvols, f32, out };
	const int tiled = g->fs[0] == 1 && g->fs[2] > 1;
	const int ok = tiled ? sc_parallel(pool, (size_t)g->d[1], mean_b0_slice_task, &c, 0)
	                     : sc_parallel(pool, g->nline, mean_b0_line_task, &c, (size_t)g->d[2] * sizeof(double));
	return ok ? SC_OK : SC_ERR_MEM;
}

// ---------------------------------------------------------------- pullback

typedef struct {
	const sc_geom *g;
	const sc_series *in;  // or
	const double *vol;    // one PE-last volume
	int *il;              // where each voxel edge lands: enclosing voxel,
	double *t;            // position in it,
	double *iw;           // and 1 / mapped width, or NULL
	const double *field;
	int sign, cubic;
	float *out;
	double *vout;
} pull;

static void weights_task(size_t i0, size_t i1, void *arg, void *ws) {
	const pull *c = (const pull *)arg;
	const int n = c->g->d[2];
	double *ue = (double *)ws;
	for (size_t i = i0; i < i1; i++) {
		int *il = c->il + i * ((size_t)n + 1);
		double *t = c->t + i * ((size_t)n + 1);
		sc_edge_field(c->field + i * (size_t)n, n, ue);
		for (int e = 0; e <= n; e++) {
			ue[e] = sc_min(sc_max((e - 0.5) + c->sign * ue[e], -0.5), n - 0.5);
			il[e] = (int)sc_min(floor(ue[e] + 0.5), n - 1);
			t[e] = ue[e] - (il[e] - 0.5);
		}
		if (c->iw)
			for (int k = 0; k < n; k++) {
				const double w = fabs(ue[k + 1] - ue[k]);
				c->iw[i * (size_t)n + (size_t)k] = w > 1e-9 ? 1 / w : 0;
			}
	}
}

static void pull_task(size_t i0, size_t i1, void *arg, void *ws) {
	const pull *c = (const pull *)arg;
	const sc_geom *g = c->g;
	const int n = g->d[2];
	const size_t m = (size_t)n + 1;
	double *v = (double *)ws, *cdf = v + m, *s = cdf + m, *cm = s + m;
	for (size_t u = i0; u < i1; u++) {
		const size_t vol = u / g->nline, i = u % g->nline, at = vol * g->nv + line_start(g, i);
		const int *il = c->il + i * m;
		const double *t = c->t + i * m;
		if (c->in) load_run(c->in, at, g->fs[2], n, v);
		else memcpy(v, c->vol + i * (size_t)n, sizeof(double) * (size_t)n);
		sc_cdf_line(v, n, cdf);
		if (c->cubic) {
			// monotone cubic: the slope at an edge is the harmonic mean of its two voxels
			for (int k = 0; k < n; k++) v[k] = sc_max(v[k], 0);
			s[0] = v[0];
			s[n] = v[n - 1];
			for (int e = 1; e < n; e++) s[e] = v[e - 1] > 0 && v[e] > 0 ? 2 * v[e - 1] * v[e] / sc_max(v[e - 1] + v[e], 1e-300) : 0;
			for (int e = 0; e <= n; e++) {
				const double x = t[e], x2 = x * x, x3 = x2 * x;
				cm[e] = (2 * x3 - 3 * x2 + 1) * cdf[il[e]] + (x3 - 2 * x2 + x) * s[il[e]]
				      + (3 * x2 - 2 * x3) * cdf[il[e] + 1] + (x3 - x2) * s[il[e] + 1];
			}
		} else {
			for (int e = 0; e <= n; e++) cm[e] = cdf[il[e]] + t[e] * (cdf[il[e] + 1] - cdf[il[e]]);
		}
		for (int k = 0; k < n; k++) v[k] = fabs(cm[k + 1] - cm[k]);
		if (c->iw) for (int k = 0; k < n; k++) v[k] *= c->iw[i * (size_t)n + (size_t)k];
		if (c->out) for (int k = 0; k < n; k++) c->out[at + (size_t)k * g->fs[2]] = (float)v[k];
		else memcpy(c->vout + i * (size_t)n, v, sizeof(double) * (size_t)n);
	}
}

static int run_pull(pull *c, int jacobian, size_t nt, sc_pool *pool) {
	const size_t m = (size_t)c->g->d[2] + 1, nl = c->g->nline;
	c->il = SC_NEW(int, nl * m);
	c->t = SC_NEW(double, nl * m);
	if (!jacobian) c->iw = SC_NEW(double, c->g->nv);
	const int ok = c->il && c->t && (jacobian || c->iw)
	            && sc_parallel(pool, nl, weights_task, c, m * sizeof(double))
	            && sc_parallel(pool, nl * nt, pull_task, c, 4 * m * sizeof(double));
	free(c->il);
	free(c->t);
	free(c->iw);
	return ok;
}

sc_status sc_apply(const sc_geom *g, const double *field, int sign, int cubic, int jacobian, const sc_series *in, sc_pool *pool, float *out) {
	pull c = { .g = g, .in = in, .field = field, .sign = sign, .cubic = cubic, .out = out };
	return run_pull(&c, jacobian, (size_t)in->nt, pool) ? SC_OK : SC_ERR_MEM;
}

int sc_pullback(const sc_geom *g, const double *vol, const double *field, int sign, int cubic, double *out, sc_pool *pool) {
	pull c = { .g = g, .vol = vol, .field = field, .sign = sign, .cubic = cubic, .vout = out };
	return run_pull(&c, 1, 1, pool);
}

// ---------------------------------------------------------------- maps

void sc_jacobian(const sc_geom *g, const double *field, float *out) {
	const int n = g->d[2];
	for (size_t i = 0; i < g->nline; i++) {
		const double *u = field + i * (size_t)n;
		float *o = out + line_start(g, i);
		for (int k = 0; k < n; k++) {
			// edge displacements; the end edges copy their neighbor when n > 2
			const double lo = k ? 0.5 * (u[k - 1] + u[k]) : n > 2 ? 0.5 * (u[0] + u[1]) : u[0];
			const double hi = k < n - 1 ? 0.5 * (u[k] + u[k + 1]) : n > 2 ? 0.5 * (u[n - 2] + u[n - 1]) : u[n - 1];
			o[(size_t)k * g->fs[2]] = (float)(1 + (hi - lo));
		}
	}
}

void sc_compression(const sc_geom *g, const double *field, float *out) {
	const int n = g->d[2];
	for (size_t i = 0; i < g->nline; i++) {
		const double *u = field + i * (size_t)n;
		float *o = out + line_start(g, i);
		for (int k = 0; k < n; k++)
			o[(size_t)k * g->fs[2]] = (float)sc_max(k ? fabs(u[k] - u[k - 1]) : 0, k < n - 1 ? fabs(u[k + 1] - u[k]) : 0);
	}
}

// ---------------------------------------------------------------- uncertainty

static double next_uniform(uint64_t *s) { // splitmix64, (0, 1]
	uint64_t z = (*s += 0x9E3779B97F4A7C15u);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
	return ((double)((z ^ (z >> 31)) >> 11) + 1) * 0x1p-53;
}
static void add_noise(const double *v, double sd, size_t n, uint64_t *s, double *out) {
	for (size_t i = 0; i < n; i++) out[i] = v[i] + sd * sqrt(-2 * log(next_uniform(s))) * cos(2 * SC_PI * next_uniform(s));
}

// Noise from second differences along the slice axis, inside the head.
static double slice_noise(const sc_geom *g, const double *v, const unsigned char *head, double *t) {
	const size_t st[3] = { g->nv / (size_t)g->d[0], (size_t)g->d[2], 1 };
	const int p = g->pos[2];
	size_t m = 0;
	if (g->d[p] < 3) return 0;
	for (size_t q = 0; q < g->nv; q++) {
		const int c = (int)(q / st[p] % (size_t)g->d[p]);
		if (head[q] && c > 0 && c < g->d[p] - 1) t[m++] = v[q - st[p]] - 2 * v[q] + v[q + st[p]];
	}
	return m < 16 ? 0 : sc_mad_sd(t, m, NULL) / sqrt(6.0);
}

static sc_status misfit_map(const sc_geom *g, const double *a, const double *b, const sc_result *r, int cubic, sc_pool *pool, float *out) {
	const double *f = r->field_unscaled ? r->field_unscaled : r->field;
	const double s1[3] = { 1, 1, 1 }, s3[3] = { 3, 3, 3 };
	double *cp = SC_NEW(double, 3 * g->nv), *fm = r->moved ? sc_minus_field(g, r->A, f, pool) : NULL;
	int ok = cp && (fm || !r->moved);
	if (ok) {
		double *cm = cp + g->nv, *tmp = cm + g->nv;
		ok = sc_pullback(g, a, f, 1, cubic, cp, pool) && sc_pullback(g, b, fm ? fm : f, -1, cubic, cm, pool);
		if (ok && r->moved) ok = sc_minus_to_plus(g, r->A, cm, pool) == SC_OK;
		for (size_t i = 0; ok && i < g->nv; i++) {
			const double x = cp[i], y = cm[i];
			cp[i] = fabs(x - y);
			cm[i] = 0.5 * (x + y);
		}
		ok = ok && sc_gauss_d(cp, tmp, g->d, s1, g->pos, SC_REFLECT, pool) && sc_gauss_d(cm, tmp, g->d, s3, g->pos, SC_REFLECT, pool);
		for (size_t i = 0; ok && i < g->nv; i++) cp[i] /= sc_max(cm[i], 1e-6);
		if (ok) sc_store(g, cp, out);
	}
	free(cp);
	free(fm);
	return ok ? SC_OK : SC_ERR_MEM;
}

sc_status sc_uncertainty(const sc_geom *g, const double *plus, const double *minus, const sc_result *r, const sc_opts *o, int cubic,
                         int n_samples, uint64_t seed, sc_pool *pool, float *misfit, float *field_sd, double *noise_sigma) {
	const size_t nv = g->nv;
	sc_status st = SC_OK;
	if (misfit && (st = misfit_map(g, plus, minus, r, cubic, pool, misfit))) return st;
	if (!field_sd && !noise_sigma) return SC_OK;
	if (field_sd && n_samples < 2) return SC_ERR_ARG;
	double *a = SC_NEW(double, 4 * nv);
	unsigned char *head = SC_NEW(unsigned char, nv);
	if (!a || !head) { free(a); free(head); return SC_ERR_MEM; }
	double *b = a + nv, *mean = b + nv, *sq = mean + nv, ta = 0, tb = 0;
	for (size_t i = 0; i < nv; i++) { ta = sc_max(ta, plus[i]); tb = sc_max(tb, minus[i]); }
	for (size_t i = 0; i < nv; i++) head[i] = plus[i] > 0.08 * ta || minus[i] > 0.08 * tb;
	const double sd = 0.5 * (slice_noise(g, plus, head, a) + slice_noise(g, minus, head, a));
	if (noise_sigma) *noise_sigma = sd;
	memset(mean, 0, 2 * nv * sizeof(double));
	for (int k = 0; field_sd && !st && k < n_samples; k++) {
		sc_result s;
		add_noise(plus, sd, nv, &seed, a);
		add_noise(minus, sd, nv, &seed, b);
		if ((st = sc_estimate(g, a, b, o, pool, &s))) break;
		for (size_t i = 0; i < nv; i++) {
			const double d = s.field[i] - mean[i];
			mean[i] += d / (k + 1);
			sq[i] += d * (s.field[i] - mean[i]);
		}
		sc_result_free(&s);
	}
	for (size_t i = 0; field_sd && !st && i < nv; i++) sq[i] = sqrt(sq[i] / (n_samples - 1));
	if (field_sd && !st) sc_store(g, sq, field_sd);
	free(a);
	free(head);
	return st;
}
