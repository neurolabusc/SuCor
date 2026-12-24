// sc_linalg.c -- small dense linear algebra, row-major.
#include "sc_core.h"
#include "sc_simd.h"

#ifdef SC_AVX2
SC_AVX2_FN static int cholesky_avx2(double *A, int n) {
	for (int j = 0; j < n; j++) {
		double *Lj = A + (size_t)j * (size_t)n;
		for (int i = 0; i < j; i++) {
			const double *Li = A + (size_t)i * (size_t)n;
			__m256d acc = _mm256_setzero_pd();
			int k = 0;
			for (; k + 4 <= i; k += 4)
				acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_loadu_pd(Lj + k), _mm256_loadu_pd(Li + k)));
			__m128d sum2 = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
			double tmp[2]; _mm_storeu_pd(tmp, sum2);
			double s = Lj[i] - (tmp[0] + tmp[1]);
			for (; k < i; k++) s -= Lj[k] * Li[k];
			Lj[i] = s / Li[i];
		}
		__m256d acc = _mm256_setzero_pd();
		int k = 0;
		for (; k + 4 <= j; k += 4) {
			const __m256d v = _mm256_loadu_pd(Lj + k);
			acc = _mm256_add_pd(acc, _mm256_mul_pd(v, v));
		}
		__m128d sum2 = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
		double tmp[2]; _mm_storeu_pd(tmp, sum2);
		double s = Lj[j] - (tmp[0] + tmp[1]);
		for (; k < j; k++) s -= Lj[k] * Lj[k];
		if (!(s > 0)) return 0;
		Lj[j] = sqrt(s);
	}
	return 1;
}

SC_AVX2_FN static void chol_inverse_avx2(const double *L, int n, double *inv) {
	const size_t N = (size_t)n;
	memset(inv, 0, N * N * sizeof(double));
	for (int i = 0; i < n; i++) {
		double *Ti = inv + (size_t)i * N;
		const double *Li = L + (size_t)i * N;
		Ti[i] = 1;
		for (int k = 0; k < i; k++) {
			const double f = Li[k];
			const __m256d vf = _mm256_set1_pd(f);
			const double *Tk = inv + (size_t)k * N;
			int j = 0;
			for (; j + 4 <= k + 1; j += 4)
				_mm256_storeu_pd(Ti + j, _mm256_sub_pd(_mm256_loadu_pd(Ti + j), _mm256_mul_pd(vf, _mm256_loadu_pd(Tk + j))));
			for (; j <= k; j++) Ti[j] -= f * Tk[j];
		}
		const double inv_diag = 1.0 / Li[i];
		const __m256d vd = _mm256_set1_pd(inv_diag);
		int j = 0;
		for (; j + 4 <= i + 1; j += 4) _mm256_storeu_pd(Ti + j, _mm256_mul_pd(_mm256_loadu_pd(Ti + j), vd));
		for (; j <= i; j++) Ti[j] *= inv_diag;
	}
	// T^T * T: row-oriented outer accumulation Oi[0..i] = sum_{k=i}^{n-1} T[k][i] * T[k][0..i]
	// Since rows above i are already overwritten, update Oi in place starting from k = i.
	for (int i = 0; i < n; i++) {
		double *Oi = inv + (size_t)i * N;
		const double tii = Oi[i];
		const __m256d vtii = _mm256_set1_pd(tii);
		int j = 0;
		for (; j + 4 <= i + 1; j += 4) _mm256_storeu_pd(Oi + j, _mm256_mul_pd(vtii, _mm256_loadu_pd(Oi + j)));
		for (; j <= i; j++) Oi[j] *= tii;
		for (int k = i + 1; k < n; k++) {
			const double *Tk = inv + (size_t)k * N;
			const double tki = Tk[i];
			const __m256d vt = _mm256_set1_pd(tki);
			j = 0;
			for (; j + 4 <= i + 1; j += 4)
				_mm256_storeu_pd(Oi + j, _mm256_add_pd(_mm256_loadu_pd(Oi + j), _mm256_mul_pd(vt, _mm256_loadu_pd(Tk + j))));
			for (; j <= i; j++) Oi[j] += tki * Tk[j];
		}
	}
	for (int i = 0; i < n; i++)
		for (int j = 0; j < i; j++) inv[(size_t)j * N + (size_t)i] = inv[(size_t)i * N + (size_t)j];
}
#endif

int sc_cholesky(double *A, int n) {
#ifdef SC_AVX2
	if (sc_avx2()) return cholesky_avx2(A, n);
#endif
	// L^t grows in the upper triangle, where updates run along rows. Each element meets
	// its subtractions in the order of the usual dot product: the same bits.
	const size_t N = (size_t)n;
	for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) A[(size_t)j * N + (size_t)i] = A[(size_t)i * N + (size_t)j];
	for (int k = 0; k < n; k++) {
		double *restrict U = A + (size_t)k * N;
		if (!(U[k] > 0)) return 0;
		U[k] = sqrt(U[k]);
		for (int j = k + 1; j < n; j++) U[j] /= U[k];
		for (int i = k + 1; i < n; i++) {
			double *restrict Ai = A + (size_t)i * N;
			const double f = U[i];
			for (int j = i; j < n; j++) Ai[j] -= f * U[j];
		}
	}
	for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) A[(size_t)i * N + (size_t)j] = A[(size_t)j * N + (size_t)i];
	return 1;
}

void sc_chol_inverse(const double *L, int n, double *inv) {
#ifdef SC_AVX2
	if (sc_avx2()) { chol_inverse_avx2(L, n, inv); return; }
#endif
	const size_t N = (size_t)n;
	// inv first holds T = L^-1, by rows; then T^t T
	memset(inv, 0, N * N * sizeof(double));
	for (int i = 0; i < n; i++) {
		double *Ti = inv + (size_t)i * N;
		const double *Li = L + (size_t)i * N;
		Ti[i] = 1;
		for (int k = 0; k < i; k++) {
			const double f = Li[k], *Tk = inv + (size_t)k * N;
			for (int j = 0; j <= k; j++) Ti[j] -= f * Tk[j];
		}
		for (int j = 0; j <= i; j++) Ti[j] /= Li[i];
	}
	for (int i = 0; i < n; i++) {
		double *restrict Oi = inv + (size_t)i * N;
		// rows above i are finished and no longer hold T; column i of T lives in rows >= i
		const double t = Oi[i];
		for (int j = 0; j <= i; j++) Oi[j] *= t;
		for (int k = i + 1; k < n; k++) {
			const double *restrict Tk = inv + (size_t)k * N, f = Tk[i];
			for (int j = 0; j <= i; j++) Oi[j] += f * Tk[j];
		}
	}
	for (int i = 0; i < n; i++)
		for (int j = 0; j < i; j++) inv[(size_t)j * N + (size_t)i] = inv[(size_t)i * N + (size_t)j];
}

int sc_solve(double *A, double *b, int n) {
	for (int c = 0; c < n; c++) {
		int p = c;
		for (int r = c + 1; r < n; r++) if (fabs(A[r * n + c]) > fabs(A[p * n + c])) p = r;
		if (!(fabs(A[p * n + c]) > 0)) return 0;
		if (p != c) {
			for (int k = c; k < n; k++) { const double t = A[c * n + k]; A[c * n + k] = A[p * n + k]; A[p * n + k] = t; }
			const double t = b[c]; b[c] = b[p]; b[p] = t;
		}
		for (int r = c + 1; r < n; r++) {
			const double f = A[r * n + c] / A[c * n + c];
			for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
			b[r] -= f * b[c];
		}
	}
	for (int r = n - 1; r >= 0; r--) {
		for (int k = r + 1; k < n; k++) b[r] -= A[r * n + k] * b[k];
		b[r] /= A[r * n + r];
	}
	return 1;
}

// Jacobi, columns of V.
static void sc_eigh(double *A, int n, double *w, double *V) {
	for (int i = 0; i < n * n; i++) V[i] = i % (n + 1) == 0;
	for (int sweep = 0; sweep < 60; sweep++) {
		double off = 0, dia = 0;
		for (int i = 0; i < n; i++)
			for (int j = 0; j < n; j++) *(i == j ? &dia : &off) += A[i * n + j] * A[i * n + j];
		if (!(off > 1e-32 * dia)) break;
		for (int p = 0; p < n; p++)
			for (int q = p + 1; q < n; q++) {
				if (A[p * n + q] == 0) continue;
				const double th = (A[q * n + q] - A[p * n + p]) / (2 * A[p * n + q]);
				const double t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1));
				const double c = 1 / sqrt(t * t + 1), s = t * c;
				for (int k = 0; k < n; k++) {
					const double x = A[k * n + p], y = A[k * n + q];
					A[k * n + p] = c * x - s * y; A[k * n + q] = s * x + c * y;
				}
				for (int k = 0; k < n; k++) {
					double x = A[p * n + k], y = A[q * n + k];
					A[p * n + k] = c * x - s * y; A[q * n + k] = s * x + c * y;
					x = V[k * n + p]; y = V[k * n + q];
					V[k * n + p] = c * x - s * y; V[k * n + q] = s * x + c * y;
				}
			}
	}
	for (int i = 0; i < n; i++) w[i] = A[i * n + i];
}

void sc_lstsq_sym(const double *A, const double *b, int n, double *x) {
	double M[81], V[81], w[9], top = 0;
	memcpy(M, A, sizeof(double) * (size_t)(n * n));
	sc_eigh(M, n, w, V);
	for (int i = 0; i < n; i++) { top = sc_max(top, fabs(w[i])); x[i] = 0; }
	for (int j = 0; j < n; j++) {
		if (!(fabs(w[j]) > 2.220446049250313e-16 * n * top)) continue;
		double s = 0;
		for (int i = 0; i < n; i++) s += V[i * n + j] * b[i];
		for (int i = 0; i < n; i++) x[i] += V[i * n + j] * s / w[j];
	}
}

void sc_mul4(const double A[16], const double B[16], double C[16]) {
	double T[16];
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++)
			T[4 * i + j] = A[4 * i] * B[j] + A[4 * i + 1] * B[4 + j] + A[4 * i + 2] * B[8 + j] + A[4 * i + 3] * B[12 + j];
	memcpy(C, T, sizeof(T));
}

int sc_inv4(const double A[16], double inv[16]) {
	double T[16] = { 0 };
	for (int c = 0; c < 4; c++) {
		double M[16], b[4] = { 0 };
		memcpy(M, A, sizeof(M));
		b[c] = 1;
		if (!sc_solve(M, b, 4)) return 0;
		for (int r = 0; r < 4; r++) T[4 * r + c] = b[r];
	}
	memcpy(inv, T, sizeof(T));
	return 1;
}

// Orthogonal polar factor: A (A^t A)^(-1/2).
int sc_polar3(const double A[9], double R[9]) {
	double S[9], V[9], w[3], H[9];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) S[3 * i + j] = A[i] * A[j] + A[3 + i] * A[3 + j] + A[6 + i] * A[6 + j];
	sc_eigh(S, 3, w, V);
	if (!(w[0] > 0 && w[1] > 0 && w[2] > 0)) return 0;
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) {
			H[3 * i + j] = 0;
			for (int k = 0; k < 3; k++) H[3 * i + j] += V[3 * i + k] * V[3 * j + k] / sqrt(w[k]);
		}
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) R[3 * i + j] = A[3 * i] * H[j] + A[3 * i + 1] * H[3 + j] + A[3 * i + 2] * H[6 + j];
	return 1;
}

// Rotation of a rotation vector; dR: its derivatives, or NULL.
void sc_rotation(const double w[3], double R[9], double dR[3][9]) {
	const double t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
	const double K[9] = { 0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0 };
	double a, b, da, db, K2[9];
	if (t2 < 1e-8) { // series of sin(t) / t and (1 - cos(t)) / t^2
		a = 1 - t2 / 6; b = 0.5 - t2 / 24; da = -1.0 / 3; db = -1.0 / 12;
	} else {
		const double t = sqrt(t2);
		a = sin(t) / t;
		b = (1 - cos(t)) / t2;
		da = (t * cos(t) - sin(t)) / (t2 * t);
		db = (t * sin(t) - 2 * (1 - cos(t))) / (t2 * t2);
	}
#define MUL3(A, B, i, j) (A[3 * (i)] * B[j] + A[3 * (i) + 1] * B[3 + (j)] + A[3 * (i) + 2] * B[6 + (j)])
	for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) K2[3 * i + j] = MUL3(K, K, i, j);
	for (int q = 0; q < 9; q++) R[q] = (q % 4 == 0) + a * K[q] + b * K2[q];
	for (int k = 0; dR && k < 3; k++) {
		double E[9] = { 0 };
		const int i = (k + 1) % 3, j = (k + 2) % 3;
		E[3 * j + i] = 1;
		E[3 * i + j] = -1;
		for (int r = 0; r < 3; r++)
			for (int c = 0; c < 3; c++) {
				const int q = 3 * r + c;
				dR[k][q] = da * w[k] * K[q] + a * E[q] + db * w[k] * K2[q] + b * (MUL3(E, K, r, c) + MUL3(K, E, r, c));
			}
	}
}
