// sc_nii.h -- NIfTI files and BIDS sidecars, for the command line only.
#ifndef SC_NII_H
#define SC_NII_H

#include "nifti_io.h"
#include "sucor.h"

typedef struct {
	nifti_image *nim;
	const char *path; // borrowed
	int dim[3];
	double affine[16], vox[3];
	sc_series s;
} sc_image;

int sc_image_read(const char *path, sc_image *img); // 0 if unusable
void sc_image_free(sc_image *img);

// Writes nt volumes with the header of `like`, on the grid of `grid`.
// Integer types get a new scale factor. Overwrites v.
int sc_image_write(const sc_image *like, const sc_image *grid, const char *path, int nt, int datatype, float *v, sc_pool *pool);

// Value of a top-level key that applies to a NIfTI file; BIDS inheritance
// within its folder. 0 if there is none.
int sc_sidecar(const char *nifti, const char *key, char *out, size_t size);

// Path of `nifti` with its extension replaced; free() it.
char *sc_sibling(const char *nifti, const char *ext);

#endif
