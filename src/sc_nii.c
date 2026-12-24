// sc_nii.c -- NIfTI files and BIDS sidecars.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <dirent.h>
#include <pthread.h>
#include <zlib.h>

#include "sc_core.h"
#include "sc_nii.h"
#include "sc_simd.h"

// sform, else qform, else centered voxel sizes with x flipped: as nibabel.
static void best_affine(const nifti_image *n, double A[16]) {
	const nifti_dmat44 *m = n->sform_code ? &n->sto_xyz : n->qform_code ? &n->qto_xyz : NULL;
	const double s[3] = { -fabs(n->dx), fabs(n->dy), fabs(n->dz) }, d[3] = { (double)n->nx, (double)n->ny, (double)n->nz };
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++)
			A[4 * i + j] = m ? m->m[i][j] : i == 3 ? j == 3 : j == 3 ? -0.5 * (d[i] - 1) * s[i] : i == j ? s[i] : 0;
}

int sc_image_read(const char *path, sc_image *img) {
	memset(img, 0, sizeof(*img));
	nifti_image *n = nifti_image_read(path, 1);
	if (!n) return 0;
	const int64_t nt = n->nt > 0 ? n->nt : 1;
	if (!sc_datatype_bytes(n->datatype) || !n->data || n->nx < 1 || n->ny < 1 || n->nz < 1
	    || n->nx > INT16_MAX || n->ny > INT16_MAX || n->nz > INT16_MAX || nt > INT32_MAX || n->nu > 1 || n->nv > 1 || n->nw > 1) {
		nifti_image_free(n);
		return 0;
	}
	img->nim = n;
	img->path = path;
	img->dim[0] = (int)n->nx; img->dim[1] = (int)n->ny; img->dim[2] = (int)n->nz;
	best_affine(n, img->affine);
	for (int j = 0; j < 3; j++) img->vox[j] = sqrt(img->affine[j] * img->affine[j] + img->affine[4 + j] * img->affine[4 + j] + img->affine[8 + j] * img->affine[8 + j]);
	// a zero slope means unscaled, and disables the intercept too
	const int scaled = n->scl_slope != 0;
	img->s = (sc_series){ n->data, n->datatype, scaled ? n->scl_slope : 1, scaled ? n->scl_inter : 0, (int)nt };
	return 1;
}

void sc_image_free(sc_image *img) {
	if (img->nim) nifti_image_free(img->nim);
	memset(img, 0, sizeof(*img));
}

typedef struct { const float *v; size_t n, blk; double *lo, *hi; int *whole; } scan_ctx;

#if !defined(__aarch64__) || defined(__EMSCRIPTEN__)
static void scan_task(size_t i0, size_t i1, void *arg, void *ws) {
	const scan_ctx *c = (const scan_ctx *)arg;
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t s = b * c->blk, e = s + c->blk < c->n ? s + c->blk : c->n;
		double lo = INFINITY, hi = -INFINITY;
		v4f vlo = v4_set(INFINITY), vhi = v4_set(-INFINITY);
		v4i odd = { 0 };
		size_t i = s;
		for (; i + 4 <= e; i += 4) {
			const v4f x = v4_load(c->v + i), a = v4_abs(x);
			const v4i finite = (v4i)(a < v4_set(INFINITY)), small = (v4i)(a < v4_set(0x1p23f)); // larger ones are whole
			vlo = v4_pick(finite & (v4i)(x < vlo), x, vlo);
			vhi = v4_pick(finite & (v4i)(x > vhi), x, vhi);
			const v4f t = v4_and(small, x);
			odd |= (v4i)(v4_float(__builtin_convertvector(t, v4i)) != t);
		}
		int whole = !(odd[0] | odd[1] | odd[2] | odd[3]);
		for (int q = 0; q < 4; q++) { lo = sc_min(lo, (double)vlo[q]); hi = sc_max(hi, (double)vhi[q]); }
		for (; i < e; i++) {
			const float x = c->v[i];
			if (isfinite(x)) { lo = sc_min(lo, (double)x); hi = sc_max(hi, (double)x); whole &= x == rintf(x); }
		}
		c->lo[b] = lo; c->hi[b] = hi; c->whole[b] = whole;
	}
}
#endif

#ifdef SC_AVX2
SC_AVX2_FN static void scan_task_avx2(size_t i0, size_t i1, void *arg, void *ws) {
	const scan_ctx *c = (const scan_ctx *)arg;
	const __m256 vinf = _mm256_set1_ps(INFINITY), vbig = _mm256_set1_ps(0x1p23f);
	const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t s = b * c->blk, e = s + c->blk < c->n ? s + c->blk : c->n;
		double lo = INFINITY, hi = -INFINITY;
		__m256 vlo = _mm256_set1_ps(INFINITY), vhi = _mm256_set1_ps(-INFINITY);
		__m256i odd = _mm256_setzero_si256();
		size_t i = s;
		for (; i + 8 <= e; i += 8) {
			const __m256 x = _mm256_loadu_ps(c->v + i), a = _mm256_and_ps(x, absmask);
			const __m256 fin = _mm256_cmp_ps(a, vinf, _CMP_LT_OQ);
			const __m256 sml = _mm256_cmp_ps(a, vbig, _CMP_LT_OQ);
			vlo = _mm256_blendv_ps(vlo, x, _mm256_and_ps(fin, _mm256_cmp_ps(x, vlo, _CMP_LT_OQ)));
			vhi = _mm256_blendv_ps(vhi, x, _mm256_and_ps(fin, _mm256_cmp_ps(x, vhi, _CMP_GT_OQ)));
			const __m256 t = _mm256_and_ps(sml, x);
			const __m256 ne = _mm256_cmp_ps(_mm256_cvtepi32_ps(_mm256_cvttps_epi32(t)), t, _CMP_NEQ_OQ);
			odd = _mm256_or_si256(odd, _mm256_castps_si256(ne));
		}
		int whole = _mm256_testz_si256(odd, odd);
		float lt[8], ht[8]; _mm256_storeu_ps(lt, vlo); _mm256_storeu_ps(ht, vhi);
		for (int q = 0; q < 8; q++) { lo = sc_min(lo, (double)lt[q]); hi = sc_max(hi, (double)ht[q]); }
		for (; i < e; i++) {
			const float x = c->v[i];
			if (isfinite(x)) { lo = sc_min(lo, (double)x); hi = sc_max(hi, (double)x); whole &= x == rintf(x); }
		}
		c->lo[b] = lo; c->hi[b] = hi; c->whole[b] = whole;
	}
}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static void scan_task_neon(size_t i0, size_t i1, void *arg, void *ws) {
	const scan_ctx *c = (const scan_ctx *)arg;
	const float32x4_t vinf = vdupq_n_f32(INFINITY);
	(void)ws;
	for (size_t b = i0; b < i1; b++) {
		const size_t s = b * c->blk, e = s + c->blk < c->n ? s + c->blk : c->n;
		float32x4_t vlo = vdupq_n_f32(INFINITY), vhi = vdupq_n_f32(-INFINITY);
		uint32x4_t odd = vdupq_n_u32(0);
		size_t i = s;
		for (; i + 4 <= e; i += 4) {
			const float32x4_t x = vld1q_f32(c->v + i);
			const uint32x4_t fin = vcltq_f32(vabsq_f32(x), vinf);
			vlo = vbslq_f32(vandq_u32(fin, vcltq_f32(x, vlo)), x, vlo);
			vhi = vbslq_f32(vandq_u32(fin, vcgtq_f32(x, vhi)), x, vhi);
			odd = vorrq_u32(odd, vandq_u32(fin, vmvnq_u32(vceqq_f32(x, vrndnq_f32(x)))));
		}
		double lo = (double)vminvq_f32(vlo), hi = (double)vmaxvq_f32(vhi);
		int whole = vmaxvq_u32(odd) == 0;
		for (; i < e; i++) {
			const float x = c->v[i];
			if (isfinite(x)) { lo = sc_min(lo, (double)x); hi = sc_max(hi, (double)x); whole &= x == rintf(x); }
		}
		c->lo[b] = lo; c->hi[b] = hi; c->whole[b] = whole;
	}
}
#endif

static void quant_params(const float *v, size_t n, int type, double *out_m, double *out_b, sc_pool *pool) {
	const size_t blk = 65536, nb = (n + blk - 1) / blk;
	double lo = INFINITY, hi = -INFINITY;
	int whole = 1;
	if (pool && nb > 1) {
		double *lo_a = SC_NEW(double, 2 * nb);
		int *w_a = SC_NEW(int, nb);
		if (lo_a && w_a) {
			scan_ctx c = { v, n, blk, lo_a, lo_a + nb, w_a };
#ifdef SC_AVX2
			sc_parallel(pool, nb, sc_avx2() ? scan_task_avx2 : scan_task, &c, 0);
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
			sc_parallel(pool, nb, scan_task_neon, &c, 0);
#else
			sc_parallel(pool, nb, scan_task, &c, 0);
#endif
			for (size_t b = 0; b < nb; b++) {
				lo = sc_min(lo, lo_a[b]); hi = sc_max(hi, lo_a[nb + b]); whole &= w_a[b];
			}
		} else {
			for (size_t i = 0; i < n; i++)
				if (isfinite(v[i])) { lo = sc_min(lo, (double)v[i]); hi = sc_max(hi, (double)v[i]); whole &= v[i] == rintf(v[i]); }
		}
		free(lo_a); free(w_a);
	} else {
		for (size_t i = 0; i < n; i++)
			if (isfinite(v[i])) { lo = sc_min(lo, (double)v[i]); hi = sc_max(hi, (double)v[i]); whole &= v[i] == rintf(v[i]); }
	}
	if (!(lo <= hi)) lo = hi = 0;
	double tmin = 0, tmax = 0;
	switch (type) {
		case DT_UINT8:  tmin = 0; tmax = UINT8_MAX; break;
		case DT_INT8:   tmin = INT8_MIN; tmax = INT8_MAX; break;
		case DT_INT16:  tmin = INT16_MIN; tmax = INT16_MAX; break;
		case DT_UINT16: tmin = 0; tmax = UINT16_MAX; break;
		case DT_INT32:  tmin = INT32_MIN; tmax = INT32_MAX; break;
		case DT_UINT32: tmin = 0; tmax = UINT32_MAX; break;
		default: *out_m = 1; *out_b = 0; return;
	}
	const int keep = whole && lo >= tmin && hi <= tmax;
	const double m = keep || hi <= lo ? 1 : (double)(float)((hi - lo) / (tmax - tmin));
	const double b = keep ? 0 : (double)(float)(lo - tmin * m);
	*out_m = m; *out_b = b;
}

#ifdef SC_AVX2
SC_AVX2_FN static void quantize16_avx2(const float *v, size_t n, int is_signed, double m, double b, void *dst) {
	const double tmin = is_signed ? INT16_MIN : 0, tmax = is_signed ? INT16_MAX : UINT16_MAX;
	const __m256d vm = _mm256_set1_pd(m), vb = _mm256_set1_pd(b);
	const __m256d vlo = _mm256_set1_pd(tmin), vhi = _mm256_set1_pd(tmax);
	const __m256d vinf = _mm256_set1_pd(INFINITY), absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
	uint16_t *out = (uint16_t *)dst;
	size_t i = 0;
	for (; i + 8 <= n; i += 8) {
		const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(v + i));
		const __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(v + i + 4));
		const __m256d f0 = _mm256_cmp_pd(_mm256_and_pd(d0, absmask), vinf, _CMP_LT_OQ);
		const __m256d f1 = _mm256_cmp_pd(_mm256_and_pd(d1, absmask), vinf, _CMP_LT_OQ);
		const __m256d r0 = _mm256_and_pd(f0, _mm256_round_pd(_mm256_div_pd(_mm256_sub_pd(d0, vb), vm), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
		const __m256d r1 = _mm256_and_pd(f1, _mm256_round_pd(_mm256_div_pd(_mm256_sub_pd(d1, vb), vm), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
		const __m128i i0 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(r0, vlo), vhi));
		const __m128i i1 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(r1, vlo), vhi));
		const __m128i pk = is_signed ? _mm_packs_epi32(i0, i1) : _mm_packus_epi32(i0, i1);
		_mm_storeu_si128((__m128i *)(out + i), pk);
	}
	for (; i < n; i++) {
		const double x = isfinite(v[i]) ? rint(((double)v[i] - b) / m) : 0;
		const double c = sc_min(sc_max(x, tmin), tmax);
		if (is_signed) { const int16_t t = (int16_t)c; memcpy(out + i, &t, 2); }
		else { const uint16_t t = (uint16_t)c; memcpy(out + i, &t, 2); }
	}
}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
static void quantize16_neon(const float *v, size_t n, int is_signed, double m, double b, void *dst) {
	const double tmin = is_signed ? INT16_MIN : 0, tmax = is_signed ? INT16_MAX : UINT16_MAX;
	const float64x2_t vm = vdupq_n_f64(m), vb = vdupq_n_f64(b);
	const float64x2_t vlo = vdupq_n_f64(tmin), vhi = vdupq_n_f64(tmax);
	const float64x2_t vinf = vdupq_n_f64(INFINITY), vzero = vdupq_n_f64(0.0);
	uint16_t *out = (uint16_t *)dst;
	size_t i = 0;
	for (; i + 4 <= n; i += 4) {
		const float32x4_t vf = vld1q_f32(v + i);
		const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(vf));
		const float64x2_t d1 = vcvt_f64_f32(vget_high_f32(vf));
		const uint64x2_t f0 = vcltq_f64(vabsq_f64(d0), vinf);
		const uint64x2_t f1 = vcltq_f64(vabsq_f64(d1), vinf);
		const float64x2_t r0 = vbslq_f64(f0, vrndnq_f64(vdivq_f64(vsubq_f64(d0, vb), vm)), vzero);
		const float64x2_t r1 = vbslq_f64(f1, vrndnq_f64(vdivq_f64(vsubq_f64(d1, vb), vm)), vzero);
		const float64x2_t c0 = vminq_f64(vmaxq_f64(r0, vlo), vhi);
		const float64x2_t c1 = vminq_f64(vmaxq_f64(r1, vlo), vhi);
		const int32x4_t iv = vcombine_s32(vmovn_s64(vcvtq_s64_f64(c0)), vmovn_s64(vcvtq_s64_f64(c1)));
		if (is_signed) vst1_s16((int16_t *)(out + i), vmovn_s32(iv));
		else vst1_u16(out + i, vmovn_u32(vreinterpretq_u32_s32(iv)));
	}
	for (; i < n; i++) {
		const double x = isfinite(v[i]) ? rint(((double)v[i] - b) / m) : 0;
		const double c = sc_min(sc_max(x, tmin), tmax);
		if (is_signed) { const int16_t t = (int16_t)c; memcpy(out + i, &t, 2); }
		else { const uint16_t t = (uint16_t)c; memcpy(out + i, &t, 2); }
	}
}
#endif

static void quantize_slice(const float *v, size_t n, int type, double m, double b, void *dst) {
#ifdef SC_AVX2
	if ((type == DT_INT16 || type == DT_UINT16) && sc_avx2()) {
		quantize16_avx2(v, n, type == DT_INT16, m, b, dst);
		return;
	}
#elif defined(__aarch64__) && !defined(__EMSCRIPTEN__)
	if (type == DT_INT16 || type == DT_UINT16) {
		quantize16_neon(v, n, type == DT_INT16, m, b, dst);
		return;
	}
#endif
#define PUT(code, T, MIN, MAX) case code: { \
	const double tmin = MIN, tmax = MAX; \
	for (size_t i = 0; i < n; i++) { \
		const double x = isfinite(v[i]) ? rint(((double)v[i] - b) / m) : 0; \
		const T t = (T)sc_min(sc_max(x, tmin), tmax); \
		memcpy((char *)dst + i * sizeof(T), &t, sizeof(T)); \
	} break; }
	switch (type) {
		PUT(DT_UINT8, uint8_t, 0, UINT8_MAX) PUT(DT_INT8, int8_t, INT8_MIN, INT8_MAX) PUT(DT_INT16, int16_t, INT16_MIN, INT16_MAX)
		PUT(DT_UINT16, uint16_t, 0, UINT16_MAX) PUT(DT_INT32, int32_t, INT32_MIN, INT32_MAX) PUT(DT_UINT32, uint32_t, 0, UINT32_MAX)
		default: break;
	}
#undef PUT
}

typedef struct {
	const float *v;
	const unsigned char *hdr;
	size_t n, chunk_vox, nchunks, bpe;
	int datatype, level;
	double qm, qb;
	unsigned char **cbuf; // compressed chunks not yet written
	size_t *clen, *ulen;
	uLong *crc;
	FILE *fp;
	pthread_mutex_t mtx;  // of cbuf, next, writing and failed
	size_t first, next;
	int writing, failed;
} gz_ctx;

// Hands over chunk c (NULL: failed). Whoever finds the next chunk of the file ready writes, while the others compress.
static void gz_deliver(gz_ctx *g, size_t c, unsigned char *buf) {
	pthread_mutex_lock(&g->mtx);
	g->cbuf[c] = buf;
	if (!buf) g->failed = 1;
	if (!g->writing) {
		g->writing = 1;
		while (!g->failed && g->next < g->nchunks && g->cbuf[g->next]) {
			const size_t k = g->next;
			pthread_mutex_unlock(&g->mtx);
			const int ok = fwrite(g->cbuf[k], 1, g->clen[k], g->fp) == g->clen[k];
			free(g->cbuf[k]);
			pthread_mutex_lock(&g->mtx);
			g->cbuf[k] = NULL;
			g->next++;
			if (!ok) g->failed = 1;
		}
		g->writing = 0;
	}
	pthread_mutex_unlock(&g->mtx);
}

static void gz_chunk_task(size_t i0, size_t i1, void *arg, void *ws) {
	gz_ctx *g = (gz_ctx *)arg;
	i0 += g->first; i1 += g->first;
	z_stream zs;
	memset(&zs, 0, sizeof(zs));
	// runs only: twice as fast as matching strings; files are 5% smaller (diffusion) to 5% larger (fMRI)
	const int zinit = deflateInit2(&zs, g->level, Z_DEFLATED, -15, 8, Z_RLE) == Z_OK;
	for (size_t c = i0; c < i1; c++) {
		if (!zinit) { gz_deliver(g, c, NULL); continue; }
		const size_t v0 = c * g->chunk_vox;
		const size_t cnt = g->n - v0 < g->chunk_vox ? g->n - v0 : g->chunk_vox;
		const size_t hlen = c == 0 ? 352 : 0;
		const size_t raw_len = hlen + cnt * g->bpe;
		const unsigned char *raw;
		if (g->datatype == DT_FLOAT32 && c > 0) {
			raw = (const unsigned char *)(g->v + v0);
		} else {
			unsigned char *buf = (unsigned char *)ws;
			if (hlen) memcpy(buf, g->hdr, 352);
			if (g->datatype == DT_FLOAT32) memcpy(buf + hlen, g->v + v0, cnt * g->bpe);
			else quantize_slice(g->v + v0, cnt, g->datatype, g->qm, g->qb, buf + hlen);
			raw = buf;
		}
		g->crc[c] = crc32(0L, raw, (uInt)raw_len);
		g->ulen[c] = raw_len;
		const size_t cap = (size_t)deflateBound(&zs, (uLong)raw_len) + 64;
		unsigned char *out = (unsigned char *)malloc(cap);
		int ok = out && (c == i0 || deflateReset(&zs) == Z_OK);
		if (ok) {
			zs.next_in = (Bytef *)raw;
			zs.avail_in = (uInt)raw_len;
			zs.next_out = out;
			zs.avail_out = (uInt)cap;
			const int flush = c + 1 == g->nchunks ? Z_FINISH : Z_FULL_FLUSH, rc = deflate(&zs, flush);
			ok = flush == Z_FINISH ? rc == Z_STREAM_END : (rc == Z_OK && zs.avail_in == 0 && zs.avail_out > 0);
			g->clen[c] = (size_t)zs.total_out;
		}
		if (!ok) { free(out); out = NULL; }
		gz_deliver(g, c, out);
	}
	if (zinit) deflateEnd(&zs);
}

// Returns 1 on success, 0 on write/alloc error, -1 to fall back to nifti_image_write_status.
static int write_gz_parallel(nifti_image *w, const char *path, const float *v, size_t n, int datatype, double qm, double qb, sc_pool *pool) {
	const size_t plen = strlen(path);
	if (!pool || plen < 3 || strcmp(path + plen - 3, ".gz")) return -1;
	const size_t bpe = (size_t)w->nbyper;
	if (bpe == 0 || n * bpe < (1u << 20)) return -1;
	unsigned char hdr[352];
	if (!nifti_fill_n1hdr(w, hdr)) return -1;
	const size_t chunk_vox = (2u << 20) / bpe;
	const size_t nchunks = (n + chunk_vox - 1) / chunk_vox;
	const int level = nifti_gz_level >= 1 && nifti_gz_level <= 9 ? nifti_gz_level : Z_DEFAULT_COMPRESSION;
	gz_ctx g = { .v = v, .hdr = hdr, .n = n, .chunk_vox = chunk_vox, .nchunks = nchunks, .bpe = bpe, .datatype = datatype, .level = level, .qm = qm, .qb = qb };
	g.cbuf = (unsigned char **)calloc(nchunks, sizeof(*g.cbuf));
	g.clen = SC_NEW(size_t, nchunks);
	g.ulen = SC_NEW(size_t, nchunks);
	g.crc = SC_NEW(uLong, nchunks);
	int ok = g.cbuf && g.clen && g.ulen && g.crc && pthread_mutex_init(&g.mtx, NULL) == 0;
	if (ok) {
		const unsigned char ghdr[10] = { 0x1f, 0x8b, 8, 0, 0, 0, 0, 0, level == 1 ? 4 : 0, 3 };
		// Keep any existing output intact until the complete member is closed.
		char *tmp = SC_NEW(char, plen + sizeof(".tmp.XXXXXX"));
		if (tmp) {
			memcpy(tmp, path, plen);
			memcpy(tmp + plen, ".tmp.XXXXXX", sizeof(".tmp.XXXXXX"));
#ifdef _WIN32
			if (_mktemp_s(tmp, plen + sizeof(".tmp.XXXXXX")) == 0) g.fp = fopen(tmp, "wbx");
#else
			const int fd = mkstemp(tmp);
			if (fd >= 0 && !(g.fp = fdopen(fd, "wb"))) { close(fd); remove(tmp); }
#endif
		}
		ok = g.fp && fwrite(ghdr, 1, 10, g.fp) == 10;
		// Bound the queue even if disk writes stall behind compression.
		while (ok && g.first < nchunks) {
			const size_t batch = nchunks - g.first < 32 ? nchunks - g.first : 32;
			ok = sc_parallel(pool, batch, gz_chunk_task, &g, 352 + chunk_vox * bpe)
			     && !g.failed && g.next == g.first + batch;
			g.first += batch;
		}
		if (ok) {
			uLong total_crc = crc32(0L, Z_NULL, 0);
			size_t total_len = 0;
			for (size_t c = 0; c < nchunks; c++) {
				total_crc = crc32_combine(total_crc, g.crc[c], (z_off_t)g.ulen[c]);
				total_len += g.ulen[c];
			}
			const uint32_t c32 = (uint32_t)total_crc, l32 = (uint32_t)total_len;
			const unsigned char gtrl[8] = {
				(unsigned char)c32, (unsigned char)(c32 >> 8), (unsigned char)(c32 >> 16), (unsigned char)(c32 >> 24),
				(unsigned char)l32, (unsigned char)(l32 >> 8), (unsigned char)(l32 >> 16), (unsigned char)(l32 >> 24)
			};
			ok = fwrite(gtrl, 1, 8, g.fp) == 8;
		}
		if (g.fp) {
			if (fclose(g.fp) != 0) ok = 0;
#ifdef _WIN32
			if (ok) ok = MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING) != 0;
#else
			if (ok) ok = rename(tmp, path) == 0;
#endif
			if (!ok) remove(tmp);
		}
		free(tmp);
		pthread_mutex_destroy(&g.mtx);
	}
	if (g.cbuf) for (size_t c = 0; c < nchunks; c++) free(g.cbuf[c]);
	free(g.cbuf); free(g.clen); free(g.ulen); free(g.crc);
	return ok;
}

int sc_image_write(const sc_image *like, const sc_image *grid, const char *path, int nt, int datatype, float *v, sc_pool *pool) {
	nifti_image *w = nifti_image_read(like->path, 0); // a private copy of the header
	if (!w) return 0;
	const nifti_image *g = grid->nim;
	const size_t n = (size_t)grid->dim[0] * (size_t)grid->dim[1] * (size_t)grid->dim[2] * (size_t)nt;
	if (sc_datatype_bytes(datatype) == 8) datatype = DT_FLOAT32; // results are float32
	w->datatype = datatype;
	nifti_datatype_sizes(datatype, &w->nbyper, &w->swapsize);
	w->scl_slope = 1;
	w->scl_inter = w->cal_min = w->cal_max = 0;
	double qm = 1, qb = 0;
	if (datatype != DT_FLOAT32) {
		quant_params(v, n, datatype, &qm, &qb, pool);
		w->scl_slope = qm; w->scl_inter = qb;
	}
	w->ndim = w->dim[0] = nt > 1 ? 4 : 3;
	w->nt = w->dim[4] = nt;
	w->nvox = (int64_t)n;
	w->qform_code = g->qform_code; w->sform_code = g->sform_code;
	w->quatern_b = g->quatern_b; w->quatern_c = g->quatern_c; w->quatern_d = g->quatern_d;
	w->qoffset_x = g->qoffset_x; w->qoffset_y = g->qoffset_y; w->qoffset_z = g->qoffset_z;
	w->qfac = g->qfac;
	w->dx = w->pixdim[1] = g->dx; w->dy = w->pixdim[2] = g->dy; w->dz = w->pixdim[3] = g->dz;
	w->sto_xyz = g->sto_xyz; w->qto_xyz = g->qto_xyz;
	int ok = nifti_set_filenames(w, path, 0, 1) == 0;
	if (ok) {
		const int pgz = write_gz_parallel(w, path, v, n, datatype, qm, qb, pool);
		if (pgz >= 0) ok = pgz;
		else {
			if (datatype != DT_FLOAT32) quantize_slice(v, n, datatype, qm, qb, v);
			w->data = v; // borrowed
			ok = nifti_image_write_status(w) == 0;
			w->data = NULL;
		}
	}
	nifti_image_free(w);
	return ok;
}

// ---------------------------------------------------------------- sidecars

static size_t stem_length(const char *p) {
	size_t n = strlen(p);
	if (n > 3 && !strcmp(p + n - 3, ".gz")) n -= 3;
	if (n > 4 && (!strncmp(p + n - 4, ".nii", 4) || !strncmp(p + n - 4, ".hdr", 4) || !strncmp(p + n - 4, ".img", 4))) n -= 4;
	return n;
}

char *sc_sibling(const char *nifti, const char *ext) {
	const size_t n = stem_length(nifti);
	char *p = (char *)malloc(n + strlen(ext) + 1);
	if (p) { memcpy(p, nifti, n); strcpy(p + n, ext); }
	return p;
}

// ponytail: finds the key at any depth; BIDS keys of interest are never nested
static int json_value(const char *path, const char *key, char *out, size_t size) {
	FILE *f = fopen(path, "rb");
	if (!f) return 0;
	char *buf = (char *)calloc(1, (1 << 20) + 1); // sidecars are a few kB
	const size_t klen = strlen(key);
	size_t n = 0;
	if (buf) (void)!fread(buf, 1, 1 << 20, f);
	fclose(f);
	for (const char *p = buf; p && (p = strstr(p, key)); p += klen) {
		if (p == buf || p[-1] != '"' || p[klen] != '"') continue;
		const char *v = p + klen + 1;
		v += strspn(v, " \t\r\n");
		if (*v++ != ':') continue;
		v += strspn(v, " \t\r\n\"");
		n = strcspn(v, "\",}\r\n\t ");
		if (n >= size || (n == 4 && !strncmp(v, "null", 4))) n = 0;
		memcpy(out, v, n);
		out[n] = 0;
		break;
	}
	free(buf);
	return n > 0;
}

// Entities of the sidecar name (its chunks before the suffix) if all are in the
// image's and the suffixes agree, else -1. Chunks that are not key-label never match.
static int applies(const char *side, size_t ns, const char *img, size_t ni) {
	int count = 0;
	for (size_t i = 0; i <= ns;) {
		size_t n = 0, hit = 0;
		while (i + n < ns && side[i + n] != '_') n++;
		const int last = i + n == ns;
		for (size_t j = 0; j <= ni && !hit;) {
			size_t m = 0;
			while (j + m < ni && img[j + m] != '_') m++;
			hit = m == n && !memcmp(side + i, img + j, n) && (j + m == ni) == last;
			j += m + 1;
		}
		if (!hit) return -1;
		count += !last;
		i += n + 1;
	}
	return count;
}

int sc_sidecar(const char *nifti, const char *key, char *out, size_t size) {
	const char *slash = strrchr(nifti, '/'), *base = slash ? slash + 1 : nifti;
	const size_t nb = stem_length(base), ndir = (size_t)(base - nifti);
	char *own = sc_sibling(nifti, ".json");
	int found = own && json_value(own, key, out, size), bids = 1;
	free(own);
	if (found) return 1;
	// inheritance needs a BIDS name: dwi.json must not give PA_dwi a polarity
	for (size_t i = 0, start = 0; i < nb; i++)
		if (base[i] == '_') {
			const char *dash = (const char *)memchr(base + start, '-', i - start);
			if (!dash || dash == base + start || dash == base + i - 1) bids = 0;
			start = i + 1;
		}
	if (!bids) return 0;
	char *dir = (char *)calloc(1, ndir + 3), val[256], best_name[256] = "";
	if (!dir) return 0;
	memcpy(dir, ndir ? nifti : "./", ndir ? ndir : 2);
	DIR *d = opendir(dir);
	int best = -1;
	for (struct dirent *e; d && (e = readdir(d));) {
		const size_t n = strlen(e->d_name);
		if (n < 6 || n > 255 || strcmp(e->d_name + n - 5, ".json")) continue;
		const int c = applies(e->d_name, n - 5, base, nb);
		if (c < 0 || c < best || (c == best && strcmp(e->d_name, best_name) > 0)) continue;
		char path[4096];
		if (snprintf(path, sizeof(path), "%s/%s", dir, e->d_name) >= (int)sizeof(path) || !json_value(path, key, val, sizeof(val))) continue;
		if (strlen(val) >= size) continue;
		strcpy(out, val);
		strcpy(best_name, e->d_name);
		best = c;
	}
	if (d) closedir(d);
	free(dir);
	return best >= 0;
}
