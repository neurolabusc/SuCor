// sucor.h -- susceptibility, eddy-current and motion correction of EPI.
// A C port of DIPY's dipy.align.sucor and dipy.align.sucor_eddy.
//
// Images are plain buffers in NIfTI order (first axis fastest). The library
// does no file I/O, prints nothing and, but for an open GPU and sc_simd, keeps no global state.

#ifndef SUCOR_H
#define SUCOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUCOR_VERSION "0.2.0"

typedef enum { SC_OK = 0, SC_ERR_ARG, SC_ERR_DATA, SC_ERR_MEM, SC_ERR_GPU } sc_status;

typedef struct sc_pool sc_pool;
sc_pool *sc_pool_create(int nthreads); // < 1: all processors
void sc_pool_free(sc_pool *p);

// x86-64: 1 if AVX2 and FMA are used, as when the processor has them; 0 for SSE2 alone (always elsewhere).
// sc_simd(0) forces SSE2 for the whole process, sc_simd(1) returns to the default; sc_simd(-1) only reports.
// Fused multiply-adds round once, so results differ from SSE2 in the last bits, as they do on ARM.
int sc_simd(int level);

// Volume grid. Internally every volume is "PE-last": the phase-encoding axis is
// contiguous and the other two keep their order, slowest first.
typedef struct {
	int d[3];      // size of each position; d[2] runs along PE
	int ax[3];     // image axis held by each position
	int pos[3];    // position of each image axis
	size_t fs[3];  // stride of each position in the NIfTI-order buffer
	double vox[3]; // mm, per position
	size_t nline, nv;
} sc_geom;

sc_status sc_geom_init(sc_geom *g, const int dim[3], const double vox[3], int pe_axis);

// Stored samples: NIfTI datatype code; value = stored * slope + inter.
typedef struct {
	const void *data;
	int datatype;
	double slope, inter;
	int nt;
} sc_series;

int sc_datatype_bytes(int datatype); // 0 if unsupported
void sc_load(const sc_series *s, int vol, const sc_geom *g, double *pe_last);
void sc_store(const sc_geom *g, const double *pe_last, float *out); // NIfTI order

typedef struct {
	double tau;         // edge knee of the field regularization (1.5)
	int refine;         // Stage 4
	int align;          // Stage 0
	int gain;           // global gain before alignment and smooth gain in Stage 1
	double field_scale; // readout time of the data / that of the pair
	int gpu;            // Stage 4 on WebGPU: only if sc_gpu_available()
} sc_opts;
void sc_opts_default(sc_opts *o);
int sc_gpu_available(void); // 0 without a hardware GPU, or if built without WEBGPU=1

typedef struct {
	double *field;          // PE-last, voxels, PE+ frame
	double *field_minus;    // in the PE- frame; NULL when nothing moved
	double *field_unscaled; // NULL when field_scale == 1
	int moved;              // Stage 0 removed motion
	double A[16];           // PE- to PE+ rigid transform, mm along the image axes
	double motion_mm, motion_deg, rms_log_gain;
} sc_result;
void sc_result_free(sc_result *r);

// Field of an opposite-PE pair of PE-last volumes (Stages 0 to 4).
sc_status sc_estimate(const sc_geom *g, const double *plus, const double *minus,
                      const sc_opts *o, sc_pool *pool, sc_result *r);

// Mass-conserving correction (Stage 5). sign: +1 for PE+ data, -1 for PE-.
// jacobian 0 leaves out the intensity modulation (gradient-echo BOLD).
sc_status sc_apply(const sc_geom *g, const double *field, int sign, int cubic, int jacobian,
                   const sc_series *in, sc_pool *pool, float *out);

int sc_project_bound(const sc_geom *g, double *field, int float32); // lines changed
void sc_jacobian(const sc_geom *g, const double *field, float *out);
void sc_compression(const sc_geom *g, const double *field, float *out);
// PE- volume moved onto the PE+ grid, in place.
sc_status sc_minus_to_plus(const sc_geom *g, const double A[16], double *vol, sc_pool *pool);

typedef struct {
	double updates[16]; // mean |eddy| of the first rounds, voxels
} sc_eddy_info;

// Eddy-current, motion and susceptibility correction of one series.
// field: PE-last displacement that corrects this series, sign included; NULL: none.
// affine: row-major voxel-to-world. prealign: voxel transform from the output
// grid to the raw series, or NULL. bvecs: 3 x N, FSL convention, rotated in place.
// affines: N x 16 world transforms, or NULL.
sc_status sc_eddy_series(const sc_geom *g, const sc_series *in, const double *bvals,
                         double *bvecs, const double *field, const double affine[16],
                         const double *prealign, int rounds, sc_pool *pool, float *out,
                         double *affines, sc_eddy_info *info);

// The PE- side of a pair: its negated field and prealign, from sc_estimate.
void sc_eddy_minus(const sc_geom *g, const sc_result *r, double *field, double prealign[16]);

// Observability maps (NIfTI order; any may be NULL). field_sd needs n_samples >= 2;
// seed selects their noise.
sc_status sc_uncertainty(const sc_geom *g, const double *plus, const double *minus,
                         const sc_result *r, const sc_opts *o, int cubic, int n_samples,
                         uint64_t seed, sc_pool *pool, float *misfit, float *field_sd, double *noise_sigma);

#ifdef __cplusplus
}
#endif
#endif
