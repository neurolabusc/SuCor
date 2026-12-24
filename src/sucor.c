// sucor.c -- command line. Options and output names are those of DIPY's
// dipy_correct_sucor, and of dipy_correct_eddy as `sucor eddy`.
#include <pthread.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _WIN32
#include <direct.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define mkdir(path, mode) _mkdir(path)
#else
#include <strings.h>
#include <unistd.h>
#endif

#include "sc_core.h"
#include "sc_nii.h"

static void die(const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	fputs("sucor: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
	exit(1);
}
static void *need(void *p) {
	if (!p) die("out of memory");
	return p;
}
#define NEED(T, n) ((T *)need(SC_NEW(T, n)))

static void check(sc_status st) {
	static const char *const why[] = { "", "invalid argument", "the images cannot be used: values must be finite, with signal", "out of memory", "the GPU failed" };
	if (st) die("%s", why[st]);
}
static void note(const char *what) {
	static struct timespec t0;
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	if (!t0.tv_sec) t0 = t;
	fprintf(stderr, "%7.1f s  %s\n", (double)(t.tv_sec - t0.tv_sec) + 1e-9 * (double)(t.tv_nsec - t0.tv_nsec), what);
}

// ---------------------------------------------------------------- options

typedef struct { const char *name; char type; void *to; const char *help; } option; // b: flag, i, d: double, s

static void usage(const char *line, const char *about, const option *o) {
	printf("usage: %s [options]\n\nC port of the DIPY team's Python reference implementation of SuCor.\n%s\n\noptions:\n", line, about);
	for (; o->name; o++) {
		printf("  --%-22s %s", o->name, o->help);
		if (o->type == 's' && *(const char **)o->to) printf(" [%s]", *(const char **)o->to);
		if (o->type == 'i' && *(int *)o->to >= 0) printf(" [%d]", *(int *)o->to);
		if (o->type == 'd' && *(double *)o->to > 0) printf(" [%g]", *(double *)o->to);
		putchar('\n');
	}
}

static int parse(int argc, char **argv, const option *opts, const char **pos, int npos) {
	int n = 0;
	for (int i = 1; i < argc; i++) {
		if (strncmp(argv[i], "--", 2)) {
			if (n == npos) die("unexpected argument %s", argv[i]);
			pos[n++] = argv[i];
			continue;
		}
		const char *name = argv[i] + 2, *eq = strchr(name, '='), *val = eq ? eq + 1 : NULL;
		const size_t len = eq ? (size_t)(eq - name) : strlen(name);
		const option *o = opts;
		while (o->name && (strncmp(o->name, name, len) || o->name[len])) o++;
		if (!o->name) die("unknown option %s", argv[i]);
		if (o->type == 'b' && eq) die("--%s takes no value", o->name);
		if (o->type == 'b') { *(int *)o->to = 1; continue; }
		if (!val && ++i == argc) die("--%s needs a value", o->name);
		if (!val) val = argv[i];
		char *end = NULL;
		if (o->type == 's') *(const char **)o->to = val;
		else if (o->type == 'd') *(double *)o->to = strtod(val, &end);
		else *(int *)o->to = (int)strtol(val, &end, 10);
		if (end && (end == val || *end || (o->type == 'd' && !isfinite(*(double *)o->to)))) die("--%s needs a number, not %s", o->name, val);
	}
	return n;
}

// ---------------------------------------------------------------- inputs

typedef struct { const char *path; sc_image *img; int ok; } read_job;
static void *read_worker(void *p) {
	read_job *j = (read_job *)p;
	j->ok = strcmp(j->path, "-") && sc_image_read(j->path, j->img);
	return NULL;
}

// Returning a large block to the system takes tens of ms with many threads: overlap it with writing.
static void *free_worker(void *p) { free(p); return NULL; }
static void free_later(void *p, pthread_t *t, int *busy) {
	if (*busy) pthread_join(*t, NULL);
	*busy = pthread_create(t, NULL, free_worker, p) == 0;
	if (!*busy) free(p);
}

static void read_image(const char *path, sc_image *img) {
	if (!strcmp(path, "-") || !sc_image_read(path, img)) die("cannot read %s as a real-valued 3-D or 4-D NIfTI image", path);
	if (img->nim->xyz_units != NIFTI_UNITS_MM && img->nim->xyz_units != NIFTI_UNITS_UNKNOWN) die("%s is not in mm", path);
}

static void same_grid(const sc_image *a, const sc_image *b) {
	double gap = 0;
	if (memcmp(a->dim, b->dim, sizeof(a->dim))) die("%s and %s have different grids", a->path, b->path);
	for (int c = 0; c < 8; c++) {
		double s = 0;
		for (int i = 0; i < 3; i++) {
			double x = a->affine[4 * i + 3] - b->affine[4 * i + 3];
			for (int j = 0; j < 3; j++) x += (a->affine[4 * i + j] - b->affine[4 * i + j]) * (c >> j & 1 ? a->dim[j] - 1 : 0);
			s += x * x;
		}
		gap = sc_max(gap, sqrt(s));
	}
	if (!(gap <= 0.1)) die("%s and %s differ in position by up to %.2f mm; resample them to one grid first", a->path, b->path, gap);
}

static int pe_letter(const char *s) { // -1 unless i, j, k, i-, j- or k-
	return s[0] >= 'i' && s[0] <= 'k' && (!s[1] || (s[1] == '-' && !s[2])) ? s[0] - 'i' : -1;
}
static int sidecar_axis(const char *path) {
	char s[16];
	if (!sc_sidecar(path, "PhaseEncodingDirection", s, sizeof(s)) && !sc_sidecar(path, "PhaseEncodingAxis", s, sizeof(s))) return -1;
	if (pe_letter(s) < 0) die("the sidecar of %s gives phase encoding %s", path, s);
	return pe_letter(s);
}

static int resolve_axis(int axis, const char *direction, const sc_image *const *img, int n) {
	char a[16], b[16];
	if (n == 2 && sc_sidecar(img[0]->path, "PhaseEncodingDirection", a, sizeof(a))
	    && sc_sidecar(img[1]->path, "PhaseEncodingDirection", b, sizeof(b)) && !strcmp(a, b))
		die("the sidecars of %s and %s give the same phase-encoding direction %s; opposite polarities are needed", img[0]->path, img[1]->path, a);
	if (direction) {
		if ((axis = pe_letter(direction)) < 0) die("--pe_direction must be i, j or k, optionally followed by -");
		return axis;
	}
	if (axis != -1) {
		if (axis < 0 || axis > 2) die("--pe_axis must be 0, 1 or 2");
		return axis;
	}
	for (int source = 0; source < 2; source++) {
		int found = -1;
		for (int i = 0; i < n; i++) {
			const int x = source ? img[i]->nim->phase_dim - 1 : sidecar_axis(img[i]->path);
			if (x >= 0 && found >= 0 && x != found) die("the images have different phase-encoding axes; give --pe_axis");
			if (x >= 0) found = x;
		}
		if (found >= 0) return found;
	}
	die("no sidecar or header gives the phase-encoding axis; give --pe_axis or --pe_direction");
	return -1;
}

static double readout(const char *path) { // 0: unknown
	char s[64], *end;
	if (!sc_sidecar(path, "TotalReadoutTime", s, sizeof(s))) return 0;
	const double t = strtod(s, &end);
	if (end == s || *end) return 0;
	if (!(t > 0 && isfinite(t))) die("the readout time of %s must be positive", path);
	return t;
}

// Numbers of a text table, row by row; *cols: length of its first row.
static double *read_table(const char *path, int *count, int *cols) {
	FILE *f = fopen(path, "r");
	if (!f) die("cannot read %s", path);
	double *v = NULL;
	int n = 0, cap = 0, c;
	*cols = 0;
	for (;;) {
		while ((c = fgetc(f)) == ' ' || c == ',' || c == '\t' || c == '\r' || c == '\n')
			if (c == '\n' && n && !*cols) *cols = n;
		if (c == EOF) break;
		ungetc(c, f);
		if (n == cap) v = (double *)need(realloc(v, sizeof(double) * (size_t)(cap = 2 * cap + 64)));
		if (fscanf(f, "%lf", v + n) != 1) die("%s holds something other than numbers", path);
		n++;
	}
	fclose(f);
	if (!*cols) *cols = n;
	*count = n;
	return v;
}
static double *read_bvals(const char *path, int nt) {
	int n, cols;
	double *b = read_table(path, &n, &cols);
	if (n != nt) die("%s has %d b-values for %d volumes", path, n, nt);
	return b;
}
static double *read_bvecs(const char *path, int nt) { // 3 x N, which a 3 x 3 table is taken to be
	int n, cols;
	double *t = read_table(path, &n, &cols), *v = NEED(double, 3 * nt);
	if (n != 3 * nt || (cols != 3 && cols != nt)) die("%s must hold 3 rows or columns of %d values", path, nt);
	for (int i = 0; i < nt; i++) for (int a = 0; a < 3; a++) v[a * nt + i] = cols == nt ? t[a * nt + i] : t[3 * i + a];
	free(t);
	return v;
}
static const char *gradient_file(const char *given, const char *nifti, const char *ext) {
	if (given) return given;
	for (int plural = 0; plural < 2; plural++) {
		char e[8];
		struct stat st;
		snprintf(e, sizeof(e), "%s%s", ext, plural ? "s" : "");
		char *p = (char *)need(sc_sibling(nifti, e));
		if (!stat(p, &st)) return p;
		free(p);
	}
	die("no %s file next to %s; give it explicitly", ext, nifti);
	return NULL;
}

// b0_ref, or the first b0 if the b-values say that volume is not one.
static int pick_b0(int ref, const char *bvals, int nt) {
	if (bvals) {
		double *b = read_bvals(bvals, nt);
		const int at = ref < 0 ? ref + nt : ref;
		int first = -1;
		for (int i = nt - 1; i >= 0; i--) if (b[i] <= 50) first = i;
		if (first >= 0 && !(at >= 0 && at < nt && b[at] <= 50)) {
			fprintf(stderr, "volume %d is not a b0 according to %s: volume %d is used\n", ref, bvals, first);
			ref = first;
		}
		free(b);
	}
	if (nt == 1) return 0;
	if (ref < 0) ref += nt;
	if (ref < 0 || ref >= nt) die("--b0_ref is outside a series of %d volumes", nt);
	return ref;
}

static void mean_below(const sc_image *img, const sc_geom *g, const double *bvals, double thr, sc_pool *pool, double *out) {
	int *vols = NEED(int, img->s.nt);
	int n = 0;
	for (int t = 0; t < img->s.nt; t++)
		if (bvals[t] < thr) vols[n++] = t;
	if (!n) die("%s has no b0", img->path);
	const sc_status st = sc_mean_b0(&img->s, g, vols, n, pool, out);
	free(vols);
	check(st);
}

// ---------------------------------------------------------------- outputs

static const char *out_dir = "";
static int as_float, force;

enum { OUT_PATH_SIZE = 4096 };
static const char *out_path(const char *name) {
	static char path[OUT_PATH_SIZE];
	int sep = *out_dir && *name != '/';
#ifdef _WIN32
	if (*name && name[1] == ':') sep = 0;
#endif
	if (snprintf(path, sizeof(path), "%s%s%s", sep ? out_dir : "", sep ? "/" : "", name) >= (int)sizeof(path)) die("path too long: %s", name);
	return path;
}
static void make_out_dir(void) {
	char *p = (char *)need(nifti_strdup(out_dir));
	for (char *s = p; *s; s++)
		if (*s == '/' && s > p) { *s = 0; mkdir(p, 0777); *s = '/'; }
	if (*p) mkdir(p, 0777); // an unusable folder shows when the first file is written
	free(p);
}
#ifdef _WIN32
// Windows stat reports zero for every inode, even on different files.
static BY_HANDLE_FILE_INFORMATION file_id(const char *path) {
	BY_HANDLE_FILE_INFORMATION id;
	HANDLE h = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
	if (h == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(h, &id)) die("cannot identify %s", path);
	CloseHandle(h);
	return id;
}
static int same_file(const char *a, const char *b) {
	BY_HANDLE_FILE_INFORMATION x = file_id(a), y = file_id(b);
	return x.dwVolumeSerialNumber == y.dwVolumeSerialNumber && x.nFileIndexHigh == y.nFileIndexHigh && x.nFileIndexLow == y.nFileIndexLow;
}
#else
static int same_file(const char *a, const char *b) {
	struct stat x, y;
	return !stat(a, &x) && !stat(b, &y) && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}
#endif
// New files have no file ID yet. Compare their names in the resolved directory.
static int same_output(const char *a, const char *b) {
	struct stat st;
	if (!strcmp(a, b)) return 1;
	if (!stat(a, &st) && !stat(b, &st)) return same_file(a, b);
	char x[OUT_PATH_SIZE], y[OUT_PATH_SIZE];
#ifdef _WIN32
	if (!_fullpath(x, a, sizeof(x)) || !_fullpath(y, b, sizeof(y))) die("cannot resolve output path");
	return !_stricmp(x, y);
#else
	strcpy(x, a);
	strcpy(y, b);
	char *p = strrchr(x, '/'), *q = strrchr(y, '/');
	const char *left = p ? p + 1 : x, *right = q ? q + 1 : y;
	const int exact = !strcmp(left, right);
#ifdef _PC_CASE_SENSITIVE
	if (!exact && strcasecmp(left, right)) return 0;
#else
	if (!exact) return 0;
#endif
	if (p) p[1] = 0;
	if (q) q[1] = 0;
#ifdef _PC_CASE_SENSITIVE
	if (!exact && pathconf(p ? x : ".", _PC_CASE_SENSITIVE) != 0) return 0;
#endif
	return same_file(p ? x : ".", q ? y : ".");
#endif
}
// Before the first write: no output may be an input, or replace a file unasked.
// The first `images` names are NIfTI files.
static void check_outputs(const char *const *in, int nin, const char *const *out, int nout, int images) {
	struct stat a;
	make_out_dir(); // first: stat cannot see new/../file before `new` exists
	for (int i = 0; i < nout; i++) {
		const size_t n = strlen(out[i]);
		if (i < images && !(n > 4 && !strcmp(out[i] + n - 4, ".nii")) && !(n > 7 && !strcmp(out[i] + n - 7, ".nii.gz"))) die("%s must end in .nii or .nii.gz", out[i]);
		char path[OUT_PATH_SIZE];
		strcpy(path, out_path(out[i]));
		for (int j = 0; j < i; j++)
			if (same_output(path, out_path(out[j]))) die("two outputs are named %s", path);
		if (stat(path, &a)) continue;
		if (!force) die("%s exists; --force replaces it", path);
		for (int j = 0; j < nin; j++)
			if (in[j] && same_file(path, in[j])) die("the output %s is an input", path);
	}
}
static void write_series(const sc_image *like, const sc_image *grid, const char *name, int nt, float *v, sc_pool *pool) {
	if (!sc_image_write(like, grid, out_path(name), nt, as_float ? DT_FLOAT32 : like->nim->datatype, v, pool)) die("cannot write %s", out_path(name));
}
static void write_map(const sc_image *grid, const char *name, float *v, sc_pool *pool) {
	if (!sc_image_write(grid, grid, out_path(name), 1, DT_FLOAT32, v, pool)) die("cannot write %s", out_path(name));
}
static FILE *open_text(const char *name) {
	FILE *f = fopen(out_path(name), "w");
	if (!f) die("cannot write %s", out_path(name));
	return f;
}
static void close_text(FILE *f, const char *name) {
	const int failed = ferror(f);
	if (fclose(f) || failed) die("cannot write %s", out_path(name));
}
static void write_table(const char *name, const double *v, int rows, int cols, const char *fmt) {
	FILE *f = open_text(name);
	for (int i = 0; i < rows * cols; i++) {
		fprintf(f, fmt, v[i]);
		fputc((i + 1) % cols ? ' ' : '\n', f);
	}
	close_text(f, name);
}

static void eddy_run(const sc_geom *g, const sc_image *img, const double *bvals, double *bvecs, const double *field, const double *affine,
                     const double *prealign, int rounds, sc_pool *pool, float *out, double *affines) {
	sc_eddy_info info = { 0 };
	check(sc_eddy_series(g, &img->s, bvals, bvecs, field, affine, prealign, rounds, pool, out, affines, &info));
	for (int i = 0; i < rounds && i < 16; i++) fprintf(stderr, "           round %d: mean |eddy| %.4f voxels\n", i + 1, info.updates[i]);
}

// ---------------------------------------------------------------- sucor eddy

static int main_eddy(int argc, char **argv) {
	const char *pos[3], *field_file = NULL, *units = "mm", *direction = NULL;
	const char *o_corr = "eddy_corrected.nii.gz", *o_bvec = "eddy_corrected.bvec", *o_bval = "eddy_corrected.bval", *o_aff = "eddy_affine.txt";
	int axis = -1, rounds = 2, threads = 0, help = 0;
	const option opts[] = {
		{ "field_file", 's', &field_file, "susceptibility field: where a corrected voxel reads the raw series, along PE" },
		{ "field_units", 's', &units, "mm or voxels" },
		{ "pe_axis", 'i', &axis, "phase-encoding axis, 0-2 (default: sidecar, then header)" },
		{ "pe_direction", 's', &direction, "the same as BIDS writes it: i, j, k, i-, j-, k-" },
		{ "eddy_iters", 'i', &rounds, "rounds of prediction and correction" },
		{ "num_processes", 'i', &threads, "threads (0: all processors)" },
		{ "force", 'b', &force, "replace existing output files" },
		{ "out_dir", 's', &out_dir, "output folder" },
		{ "out_corrected", 's', &o_corr, "corrected series (float32)" },
		{ "out_bvecs", 's', &o_bvec, "rotated b-vectors" },
		{ "out_bvals", 's', &o_bval, "b-values" },
		{ "out_affine", 's', &o_aff, "world transforms, corrected to raw, 4 x 4 x N" },
		{ "help", 'b', &help, "this text" }, { 0 }
	};
	const int n = parse(argc, argv, opts, pos, 3);
	if (help || n < 3) {
		usage("sucor eddy <series> <bvals> <bvecs>", "Eddy-current, motion and susceptibility correction of one diffusion series.", opts);
		return !help;
	}
	if (rounds < 1) die("--eddy_iters must be 1 or more");
	const int mm = !strcmp(units, "mm");
	if (!mm && strcmp(units, "voxels")) die("--field_units must be mm or voxels");
	sc_image img, fi;
	sc_geom g;
	read_image(pos[0], &img);
	const sc_image *one[1] = { &img };
	check(sc_geom_init(&g, img.dim, img.vox, resolve_axis(axis, direction, one, 1)));
	const int nt = img.s.nt;
	double *bvals = read_bvals(pos[1], nt), *bvecs = read_bvecs(pos[2], nt), *field = NULL, *aff = NEED(double, 16 * (size_t)nt);
	if (field_file) {
		read_image(field_file, &fi);
		same_grid(&img, &fi);
		if (fi.s.nt != 1) die("%s must hold one volume, not %d", field_file, fi.s.nt);
		field = NEED(double, g.nv);
		sc_load(&fi.s, 0, &g, field);
		for (size_t i = 0; i < g.nv; i++) {
			if (mm) field[i] /= g.vox[2];
			if (!(fabs(field[i]) < INT16_MAX)) die("%s holds values that are not displacements", field_file); // NaN too
		}
	}
	const char *const inputs[] = { img.nim->iname, img.nim->fname, pos[1], pos[2], field_file ? fi.nim->iname : NULL, field_file ? fi.nim->fname : NULL }, *const outputs[] = { o_corr, o_bvec, o_bval, o_aff };
	check_outputs(inputs, 6, outputs, 4, 1);
	if (field_file) sc_image_free(&fi);
	float *out = NEED(float, g.nv * (size_t)nt);
	sc_pool *pool = (sc_pool *)need(sc_pool_create(threads));
	note("eddy-current and motion correction");
	eddy_run(&g, &img, bvals, bvecs, field, img.affine, NULL, rounds, pool, out, aff);
	note("writing");
	as_float = 1;
	write_series(&img, &img, o_corr, nt, out, pool);
	write_table(o_bvec, bvecs, 3, nt, "%.8f");
	write_table(o_bval, bvals, 1, nt, "%g");
	FILE *f = open_text(o_aff);
	fprintf(f, "# Array shape: (4, 4, %d)\n", nt);
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 4; j++) for (int v = 0; v < nt; v++) fprintf(f, "%-12.6f%c", aff[16 * v + 4 * i + j], v < nt - 1 ? ' ' : '\n');
		fputs("# New slice\n", f);
	}
	close_text(f, o_aff);
	sc_image_free(&img);
	free(out);
	free(field);
	note("done");
	return 0;
}

// ---------------------------------------------------------------- sucor

static int main_sucor(int argc, char **argv) {
	const char *pos[2], *bold = NULL, *bold_dir = NULL, *direction = NULL, *interp = "linear", *device = "cpu";
	const char *bval[2] = { NULL, NULL }, *bvec[2] = { NULL, NULL };
	const char *o_ser[2] = { "sucor_plus.nii.gz", "sucor_minus.nii.gz" }, *o_bold = "sucor_bold.nii.gz";
	const char *o_field = "sucor_field.nii.gz", *o_jac = "sucor_jacobian.nii.gz";
	const char *o_bvec[2] = { "sucor_plus.bvec", "sucor_minus.bvec" }, *o_bval[2] = { "sucor_plus.bval", "sucor_minus.bval" };
	const char *o_comp = "sucor_compression.nii.gz", *o_pile = "sucor_pileup_mask.nii.gz", *o_misfit = "sucor_misfit.nii.gz", *o_sd = "sucor_field_sd.nii.gz";
	int bold_jac = 0, axis = -1, b0_ref = 0, no_refine = 0, no_align = 0, no_gain = 0, eddy = 0, rounds = 2, threads = 0, unc = 0, help = 0, version = 0;
	double t_est = NAN, t_app = NAN; // not given
	sc_opts o;
	sc_opts_default(&o);
	const option opts[] = {
		{ "bold_file", 's', &bold, "fMRI series to correct, on the fieldmap grid" },
		{ "bold_pe_direction", 's', &bold_dir, "its polarity, plus or minus (default: sidecars, else plus)" },
		{ "bold_jacobian", 'b', &bold_jac, "keep the intensity modulation (spin-echo fMRI)" },
		{ "pe_axis", 'i', &axis, "phase-encoding axis, 0-2 (default: sidecars, then headers)" },
		{ "pe_direction", 's', &direction, "the same as BIDS writes it: i, j, k, i-, j-, k-" },
		{ "b0_ref", 'i', &b0_ref, "volume the field is estimated from" },
		{ "estimate_readout", 'd', &t_est, "total readout time of the pair, s (default: sidecar)" },
		{ "apply_readout", 'd', &t_app, "total readout time of the corrected data, s (default: sidecar)" },
		{ "tau", 'd', &o.tau, "edge knee of the field; lower is sharper and noisier" },
		{ "interpolation", 's', &interp, "linear or cubic" },
		{ "skip_refine", 'b', &no_refine, "skip the refinement on the images" },
		{ "skip_align_arms", 'b', &no_align, "skip motion between the two inputs" },
		{ "skip_harmonize_gain", 'b', &no_gain, "skip global and smooth intensity matching" },
		{ "eddy", 'b', &eddy, "diffusion: also correct eddy currents and motion of every volume" },
		{ "eddy_iters", 'i', &rounds, "with --eddy: rounds of prediction and correction" },
		{ "bvalues_files_plus", 's', &bval[0], "b-values (default with --eddy: next to the image)" },
		{ "bvectors_files_plus", 's', &bvec[0], "b-vectors" },
		{ "bvalues_files_minus", 's', &bval[1], "b-values" },
		{ "bvectors_files_minus", 's', &bvec[1], "b-vectors" },
		{ "device", 's', &device, "cpu, webgpu or auto: where the refinement runs" },
		{ "num_threads", 'i', &threads, "threads (0: all processors)" },
		{ "uncertainty", 'b', &unc, "also write the compression, pile-up, misfit and field s.d. maps" },
		{ "float", 'b', &as_float, "write corrected series as float32, not in the input's type (64-bit types always are)" },
		{ "force", 'b', &force, "replace existing output files" },
		{ "out_dir", 's', &out_dir, "output folder" },
		{ "out_plus", 's', &o_ser[0], "corrected PE+ series" },
		{ "out_minus", 's', &o_ser[1], "corrected PE- series" },
		{ "out_bold", 's', &o_bold, "corrected fMRI series" },
		{ "out_field", 's', &o_field, "displacement field, voxels along PE" },
		{ "out_jacobian", 's', &o_jac, "intensity modulation" },
		{ "out_bvecs_plus", 's', &o_bvec[0], "rotated b-vectors" },
		{ "out_bvecs_minus", 's', &o_bvec[1], "rotated b-vectors" },
		{ "out_bvals_plus", 's', &o_bval[0], "b-values" },
		{ "out_bvals_minus", 's', &o_bval[1], "b-values" },
		{ "out_compression", 's', &o_comp, "largest one-sided compression" },
		{ "out_pileup_mask", 's', &o_pile, "compression >= 0.85" },
		{ "out_misfit", 's', &o_misfit, "relative difference of the corrected pair" },
		{ "out_field_sd", 's', &o_sd, "standard deviation of the field, voxels" },
		{ "version", 'b', &version, "print the SuCor and reference DIPY versions" }, { "help", 'b', &help, "this text" }, { 0 }
	};
	const int n = parse(argc, argv, opts, pos, 2);
	if (version) { puts("sucor " SUCOR_VERSION "\nDIPY 1.13.0.dev0+git20261224.93ce41b"); return 0; }
	if (help || n < 2) {
		usage("sucor <PE+ image> <PE- image>", "Susceptibility distortion correction of opposite phase-encoding EPI.\n"
		      "`sucor eddy --help`: eddy-current and motion correction of one series.", opts);
		return !help;
	}
	if (bold_dir && strcmp(bold_dir, "plus") && strcmp(bold_dir, "minus")) die("--bold_pe_direction must be plus or minus");
	const int cubic = !strcmp(interp, "cubic");
	if (!cubic && strcmp(interp, "linear")) die("--interpolation must be linear or cubic");
	if (eddy && bold) die("--eddy corrects diffusion series; drop --bold_file");
	if (rounds < 1) die("--eddy_iters must be 1 or more");
	if (!(o.tau > 0)) die("--tau must be positive");
	if (t_est <= 0 || t_app <= 0) die("readout times must be positive");
	if (strcmp(device, "cpu")) {
		if (strcmp(device, "webgpu") && strcmp(device, "auto")) die("--device must be cpu, webgpu or auto");
		o.gpu = sc_gpu_available();
		if (!o.gpu && *device == 'w') die("no GPU was found, or sucor was built without WEBGPU=1");
	}
	o.refine = !no_refine;
	o.align = !no_align;
	o.gain = !no_gain;

	note("reading");
	sc_image im[2], bi;
	double *bv[2] = { NULL, NULL }, *bd[2] = { NULL, NULL };
	{
		read_job r1 = { pos[1], &im[1], 0 };
		pthread_t rt;
		const int threaded = pthread_create(&rt, NULL, read_worker, &r1) == 0;
		read_image(pos[0], &im[0]);
		if (threaded) {
			pthread_join(rt, NULL);
			if (!r1.ok) die("cannot read %s as a real-valued 3-D or 4-D NIfTI image", pos[1]);
			if (im[1].nim->xyz_units != NIFTI_UNITS_MM && im[1].nim->xyz_units != NIFTI_UNITS_UNKNOWN) die("%s is not in mm", pos[1]);
		} else read_image(pos[1], &im[1]);
	}
	same_grid(&im[0], &im[1]);
	const sc_image *pair[2] = { &im[0], &im[1] };
	axis = resolve_axis(axis, direction, pair, 2);
	if (bold) {
		read_image(bold, &bi);
		same_grid(&im[0], &bi);
		const int x = sidecar_axis(bold);
		if (x >= 0 && x != axis) die("the sidecar of %s gives another phase-encoding axis than the pair", bold);
	}
	const double tp = readout(pos[0]), tm = readout(pos[1]);
	if (tp > 0 && tm > 0 && fabs(tp - tm) / tp > 0.01) fprintf(stderr, "warning: the readout times of the pair differ, %g and %g s\n", tp, tm);
	if (isnan(t_est)) t_est = tp > 0 ? tp : tm;
	if (isnan(t_app)) t_app = bold ? readout(bold) : t_est;
	if ((t_est > 0) != (t_app > 0)) die("only one readout time is known; give --estimate_readout and --apply_readout, or neither");
	if (t_est > 0) o.field_scale = t_app / t_est;
	if (o.field_scale != 1) fprintf(stderr, "field x %.5f for the readout time\n", o.field_scale);

	sc_geom g;
	check(sc_geom_init(&g, im[0].dim, im[0].vox, axis));
	sc_pool *pool = (sc_pool *)need(sc_pool_create(threads));
	double *a = NEED(double, 2 * g.nv), *b = a + g.nv;
	if (eddy) {
		double thr = INFINITY;
		for (int i = 0; i < 2; i++) {
			if (im[i].s.nt < 2) die("--eddy needs two 4-D series");
			bv[i] = read_bvals(bval[i] = gradient_file(bval[i], pos[i], ".bval"), im[i].s.nt);
			bd[i] = read_bvecs(bvec[i] = gradient_file(bvec[i], pos[i], ".bvec"), im[i].s.nt);
			for (int v = 0; v < im[i].s.nt; v++) thr = sc_min(thr, bv[i][v] + 100);
		}
		for (int i = 0; i < 2; i++) mean_below(&im[i], &g, bv[i], thr, pool, i ? b : a);
	} else {
		for (int i = 0; i < 2; i++) sc_load(&im[i].s, pick_b0(b0_ref, bval[i], im[i].s.nt), &g, i ? b : a);
	}

	const char *const inputs[] = { im[0].nim->iname, im[1].nim->iname, bold ? bi.nim->iname : NULL, im[0].nim->fname, im[1].nim->fname, bold ? bi.nim->fname : NULL, bval[0], bval[1], bvec[0], bvec[1] };
	const char *outputs[12];
	int nout = 0;
	outputs[nout++] = o_field;
	outputs[nout++] = o_jac;
	if (unc) { outputs[nout++] = o_comp; outputs[nout++] = o_pile; outputs[nout++] = o_misfit; outputs[nout++] = o_sd; }
	if (bold) outputs[nout++] = o_bold;
	else for (int i = 0; i < 2; i++) outputs[nout++] = o_ser[i];
	const int images = nout;
	for (int i = 0; eddy && i < 2; i++) { outputs[nout++] = o_bvec[i]; outputs[nout++] = o_bval[i]; }
	check_outputs(inputs, 10, outputs, nout, images);

	note("estimating the field");
	sc_result r;
	check(sc_estimate(&g, a, b, &o, pool, &r));
	if (r.moved) fprintf(stderr, "           motion between the inputs: %.2f mm, %.2f deg\n", r.motion_mm, r.motion_deg);
	if (o.gain) fprintf(stderr, "           residual rms log intensity ratio %.3f\n", r.rms_log_gain);

	// the field of the data being corrected; that of the PE+ data otherwise
	char d[3][16] = { "", "", "" };
	int minus = 0;
	if (bold) {
		const char *files[3] = { bold, pos[0], pos[1] };
		for (int i = 0; i < 3; i++) if (!sc_sidecar(files[i], "PhaseEncodingDirection", d[i], 16) || pe_letter(d[i]) != axis) d[i][0] = 0;
		minus = bold_dir ? !strcmp(bold_dir, "minus") : *d[0] && (!strcmp(d[0], d[2]) || (*d[1] && strcmp(d[0], d[1])));
		fprintf(stderr, "           fMRI polarity: %s\n", minus ? "minus" : "plus");
	}
	const double *applied = minus && r.moved ? r.field_minus : r.field;
	float *map = NEED(float, 2 * g.nv), *map2 = map + g.nv;
	sc_store(&g, applied, map);
	write_map(&im[0], o_field, map, pool);
	sc_jacobian(&g, applied, map);
	if (minus) for (size_t i = 0; i < g.nv; i++) map[i] = 2 - map[i];
	write_map(&im[0], o_jac, map, pool);

	if (unc) {
		note("uncertainty");
		sc_compression(&g, applied, map);
		for (size_t i = 0; i < g.nv; i++) map2[i] = map[i] >= 0.85f;
		write_map(&im[0], o_comp, map, pool);
		if (!sc_image_write(&im[0], &im[0], out_path(o_pile), 1, DT_UINT8, map2, pool)) die("cannot write %s", out_path(o_pile));
		check(sc_uncertainty(&g, a, b, &r, &o, cubic, 8, 0, pool, map, map2, NULL));
		write_map(&im[0], o_misfit, map, pool);
		write_map(&im[0], o_sd, map2, pool);
	}
	free(map);
	free(a);

	if (bold) {
		note("correcting the fMRI series");
		float *out = NEED(float, g.nv * (size_t)bi.s.nt);
		check(sc_apply(&g, applied, minus ? -1 : 1, cubic, bold_jac, &bi.s, pool, out));
		note("writing");
		write_series(&bi, &bi, o_bold, bi.s.nt, out, pool);
		free(out);
	} else {
		const size_t max_nt = (size_t)(im[0].s.nt > im[1].s.nt ? im[0].s.nt : im[1].s.nt);
		float *out = NEED(float, g.nv * max_nt); // reused across both arms to avoid a second 600 MB page-fault sweep
		pthread_t freeing;
		int busy = 0;
		for (int i = 0; i < 2; i++) { // one series at a time, to hold one result
			const int nt = im[i].s.nt;
			note(i ? "correcting the PE- series" : "correcting the PE+ series");
			if (eddy) {
				double *f = NEED(double, g.nv), pre[16];
				if (i) sc_eddy_minus(&g, &r, f, pre);
				eddy_run(&g, &im[i], bv[i], bd[i], i ? f : r.field, im[0].affine, i && r.moved ? pre : NULL, rounds, pool, out, NULL);
				free(f);
				write_table(o_bvec[i], bd[i], 3, nt, "%.8f");
				write_table(o_bval[i], bv[i], 1, nt, "%g");
			} else {
				check(sc_apply(&g, i && r.moved ? r.field_minus : r.field, i ? -1 : 1, cubic, 1, &im[i].s, pool, out));
			}
			free_later(im[i].nim->data, &freeing, &busy); // writing uses the header only
			im[i].nim->data = NULL;
			note("writing");
			write_series(&im[i], &im[eddy ? 0 : i], o_ser[i], nt, out, pool);
		}
		free(out);
		if (busy) pthread_join(freeing, NULL);
	}
	sc_result_free(&r);
	for (int i = 0; i < 2; i++) sc_image_free(&im[i]);
	if (bold) sc_image_free(&bi);
	note("done");
	return 0;
}

int main(int argc, char **argv) {
#ifdef _WIN32
	for (int i = 1; i < argc; i++)
		for (char *p = argv[i]; *p; p++) if (*p == '\\') *p = '/';
#endif
	nifti_gz_level = 1; // as nibabel: level 6 is 1.7 times slower for 3% smaller files
	const char *simd = getenv("SUCOR_SIMD"); // sse2: not AVX2, even where the processor has it
	if (simd && !strcmp(simd, "sse2")) sc_simd(0);
	return argc > 1 && !strcmp(argv[1], "eddy") ? main_eddy(argc - 1, argv + 1) : main_sucor(argc, argv);
}
