// sc_core.h -- internal interfaces.
#ifndef SC_CORE_H
#define SC_CORE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sucor.h"

#define SC_PI 3.14159265358979323846

static inline void *sc_alloc(size_t n, size_t size) {
	if (size && n > SIZE_MAX / size) return NULL;
	size_t bytes = n * size;
	return malloc(bytes ? bytes : 1);
}
#define SC_NEW(T, n) ((T *)sc_alloc((n), sizeof(T)))
static inline double sc_max(double a, double b) { return a > b ? a : b; }
static inline double sc_min(double a, double b) { return a < b ? a : b; }

// Runs fn over [0, n) in chunks. A chunk writes only outputs of its own range,
// so results do not depend on the thread count. ws: private scratch of wsbytes.
// Returns 0, with nothing run, if the scratch cannot be allocated.
typedef void (*sc_task)(size_t i0, size_t i1, void *arg, void *ws);
int sc_parallel(sc_pool *p, size_t n, sc_task fn, void *arg, size_t wsbytes);
int sc_pool_threads(const sc_pool *p);
void sc_parallel_buf(sc_pool *p, size_t n, sc_task fn, void *arg, void *ws, size_t wsbytes);

// ---- sc_filt.c
enum { SC_NEAREST, SC_REFLECT };
// Gaussian of a contiguous d[0] x d[1] x d[2] volume, positions visited in `order`.
int sc_gauss_into_f(const float *src, float *dst, float *tmp, const int d[3], const double sigma[3], const int order[3], int border, int every, sc_pool *p);
int sc_gauss_into_max_f(const float *src, float *dst, float *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p, double *out_max);
int sc_gauss_f(float *v, float *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p);
int sc_gauss_d(double *v, double *tmp, const int d[3], const double sigma[3], const int order[3], int border, sc_pool *p);
double sc_fwhm_sigma(double fwhm);
void sc_block_dims(const int d[3], int ss, int o[3]);
void sc_block_mean_f(const float *v, const sc_geom *g, int ss, int nifti, float *out, sc_pool *p);
void sc_block_mean_d(const double *v, const sc_geom *g, int ss, int nifti, double *out, sc_pool *p);
// Trilinear: block-mean grid back to d (edges extended), and scipy's zoom(v, 0.5, order=1).
void sc_upsample_f(const float *v, const int cd[3], int ss, float *out, const sc_geom *g, sc_pool *p);
int sc_upsample_d(const double *v, const int cd[3], int ss, double *out, const int d[3], sc_pool *p);
void sc_half_dims(const int d[3], int o[3]);
int sc_half_f(const float *v, const int d[3], float *out);
// Cubic B-spline out(x) = v(M x), M 3 x 4 in positions. zero: 0 outside, else edge values.
int sc_spline_affine(const double *v, const int d[3], const double M[12], int zero, double *out, sc_pool *p);
int sc_erode(unsigned char *m, const int d[3], int iterations);
double sc_mad_sd_f(double *x, size_t n, sc_pool *p);
double sc_mad_sd(double *x, size_t n, sc_pool *p); // normal-scaled; overwrites x
double sc_percentile(double *x, size_t n, double q);
double sc_percentile_of(const double *x, size_t n, double q, sc_pool *p); // leaves x as it is; NAN without memory

// ---- sc_linalg.c
int sc_cholesky(double *A, int n);                                // lower, in place
void sc_chol_inverse(const double *L, int n, double *inv);
int sc_solve(double *A, double *b, int n);                        // LU, x in b
void sc_lstsq_sym(const double *A, const double *b, int n, double *x); // minimum norm
void sc_mul4(const double A[16], const double B[16], double C[16]);
int sc_inv4(const double A[16], double inv[16]);                  // affine
void sc_rotation(const double w[3], double R[9], double dR[3][9]);
int sc_polar3(const double A[9], double R[9]);

// ---- fft.c
typedef struct sc_fft sc_fft;
sc_fft *sc_fft_create(const int d[3]);
void sc_fft_free(sc_fft *f);
size_t sc_fft_bins(const sc_fft *f); // d0 * d1 * (d2 / 2 + 1)
int sc_rfft3(const sc_fft *f, const double *x, double *re, double *im, sc_pool *p);
int sc_irfft3(const sc_fft *f, double *re, double *im, double *x, sc_pool *p); // normalized
// Applied to the spectrum of column (j, k0 .. k0 + m - 1) along axis 0: entry (i, k0 + l) at [i * SC_FFT_LANES + l].
#define SC_FFT_LANES 8
typedef void (*sc_spectral)(void *arg, int j, int k0, int m, double *re, double *im);
// y = irfft3(fn(rfft3(x))); re, im: the spectrum, overwritten. If dot is non-NULL, *dot = x . y.
int sc_fft_filter(const sc_fft *f, const double *x, double *re, double *im, sc_spectral fn, void *arg, double *y, double *dot, sc_pool *p);
// y = irfft3(fn(sre, sim)), the spectrum unchanged; re, im: work of the same size.
int sc_irfft3_filter(const sc_fft *f, const double *sre, const double *sim, sc_spectral fn, void *arg, double *re, double *im, double *y, sc_pool *p);

// ---- sc_ot.c, sc_charb.c
void sc_edge_field(const double *u, int n, double *ue);
void sc_cdf_line(const double *rho, int n, double *cdf);
sc_status sc_column_ot(int nline, int n, const double *a, const double *b, int contiguous, sc_pool *p, double *field, unsigned char *valid);
double sc_cross_grad_sd_f(const float *u, const int d[3], double *tmp, sc_pool *p);
double sc_cross_grad_sd_d(const double *u, const int d[3], double *tmp, sc_pool *p);
sc_status sc_charbonnier(const double *f0, const unsigned char *valid, const int d[3], double tau, sc_pool *p, double *u);

// ---- sc_fluid.c
typedef struct { int ss; double fwhm; int steps; double sig_cross, sig_pe, max_step; } sc_level;
extern const sc_level sc_schedule[4];
typedef struct {
	const sc_level *lv; int nlv;
	double pe_sigma_min, momentum;
	int patience, max_scale, project;
	const double *center; // image axes, mm: also estimate motion (Stage 0)
	int gpu;
	int nifti_inputs; // leading images still in NIfTI order in DIPY (0, 1 or 2)
} sc_fluid_opts;
sc_status sc_fluid(const sc_geom *g, const double *a, const double *b, double *field, const sc_fluid_opts *o,
                   sc_pool *p, double A[16], int *nit);
void sc_ssd_grad(const float *ca, const float *cb, const float *u, int nline, int n, double den, float *g, double *ssd);

// ---- sc_webgpu.c
typedef struct {
	const double *sigma; // of the step, voxels per position
	const int *order;    // in which positions are smoothed
	float delta, momentum, max_step;
	int steps, patience, denoise_every, denoise_iters;
	double tol;
} sc_gpu_params;
// cdf: PE+ lines, then PE- lines. 0 if the GPU failed; u is then unchanged.
int sc_gpu_level(const int d[3], const float *cdf, float *u, const sc_gpu_params *o, int *nit);

// ---- sc_field.c
void sc_add_b0(const sc_series *s, size_t nv, const double *v, double *sum, int count);
void sc_pos_affine(const sc_geom *g, const double A[16], const double left[3], const double right[3], double M[16]);

sc_status sc_gain(const sc_geom *g, const double *a, const double *b, const sc_opts *o, sc_pool *pool, double *log_gain, double *rms, int nifti_inputs);
double *sc_minus_field(const sc_geom *g, const double A[16], const double *field, sc_pool *pool);

// ---- sc_apply.c
void sc_load_f(const sc_series *s, int vol, const sc_geom *g, float *pe_last);
void sc_store_f(const sc_geom *g, const float *pe_last, float *out);
sc_status sc_mean_b0(const sc_series *s, const sc_geom *g, const int *vols, int nvols, sc_pool *pool, double *out);
int sc_pullback(const sc_geom *g, const double *vol, const double *field, int sign, int cubic, double *out, sc_pool *pool); // may be in place

// ---- sc_eddy.c
// Leave-one-out prediction W S of n volumes. G: covariance of a voxel sample.
// hyper: angle and b-value scales, noise, mix; fitted unless hyper[0] > 0.
int sc_gp_weights(const double *G, const double *bvals, const double *bvecs, int n, double hyper[4], double *W, sc_pool *p);
int sc_gp_predict(const double *W, const float *S, int n, size_t nm, sc_pool *p, float *Y);
int sc_fit_motion(const sc_geom *g, const float *moving, const float *fixed, const int d[3], const double affine[16], double A[16]);
int sc_fit_eddy(const sc_geom *g, const float *acq, const float *pred, double coef[4]);
void sc_joint_resample(const sc_geom *g, const float *raw, const float *fg, const double M[16], const double coef[4], const unsigned char *lines, float *out);
#endif
