// fft_lanes.inc -- one Stockham FFT of LANES lines (FFT_NAME, FFT_ATTR): compiled for SSE2 and AVX2 alike.

FFT_ATTR static void FFT_NAME(const plan *p, double *re, double *im, double sgn, double *t) {
	const int n = p->n;
	double *ar = re, *ai = im, *br = t, *bi = t + (size_t)n * LANES;
	double *vr = bi + (size_t)n * LANES, *vi = vr + (size_t)p->maxrad * LANES;
	double *sr = vi + (size_t)p->maxrad * LANES, *si = sr + (size_t)p->maxrad * LANES;
	int L = n, M = 1;
	for (int st = 0; st < p->nrad; st++) {
		const int r = p->rad[st], Lp = L / r, Mp = M * r, tw = n / Mp, h = r / 2;
		for (int jp = 0; jp < Lp; jp++)
			for (int m = 0; m < M; m++) {
				for (int a = 0; a < r; a++) {
					const size_t src = (size_t)((jp + Lp * a) * M + m) * LANES;
					const double c = p->w[2 * (a * m * tw)], s = sgn * p->w[2 * (a * m * tw) + 1];
					const double *restrict xr = ar + src, *restrict xi = ai + src;
					double *restrict yr = vr + a * LANES, *restrict yi = vi + a * LANES;
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					if (a == 0 || m == 0) {
						memcpy(yr, xr, LANES * sizeof(double));
						memcpy(yi, xi, LANES * sizeof(double));
					} else {
						for (int l = 0; l < LANES; l += 2) {
							const float64x2_t rx = vld1q_f64(xr + l), ix = vld1q_f64(xi + l);
							vst1q_f64(yr + l, vsubq_f64(vmulq_n_f64(rx, c), vmulq_n_f64(ix, s)));
							vst1q_f64(yi + l, vaddq_f64(vmulq_n_f64(rx, s), vmulq_n_f64(ix, c)));
						}
					}
#else
					if (a == 0 || m == 0) {
						memcpy(yr, xr, LANES * sizeof(double));
						memcpy(yi, xi, LANES * sizeof(double));
					} else
						for (int l = 0; l < LANES; l += FW) {
							const FV rx = LD(xr + l), ix = LD(xi + l);
							ST(yr + l, rx * c - ix * s);
							ST(yi + l, rx * s + ix * c);
						}
#endif
				}
				double *dr = br + (size_t)(jp * Mp + m) * LANES, *di = bi + (size_t)(jp * Mp + m) * LANES;
				const size_t q = (size_t)M * LANES;
				if (r == 4) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t v0r = vld1q_f64(vr + l), v0i = vld1q_f64(vi + l);
						const float64x2_t v1r = vld1q_f64(vr + LANES + l), v1i = vld1q_f64(vi + LANES + l);
						const float64x2_t v2r = vld1q_f64(vr + 2 * LANES + l), v2i = vld1q_f64(vi + 2 * LANES + l);
						const float64x2_t v3r = vld1q_f64(vr + 3 * LANES + l), v3i = vld1q_f64(vi + 3 * LANES + l);
						const float64x2_t pr = vaddq_f64(v0r, v2r), pi = vaddq_f64(v0i, v2i);
						const float64x2_t mr = vsubq_f64(v0r, v2r), mi = vsubq_f64(v0i, v2i);
						const float64x2_t ur = vaddq_f64(v1r, v3r), ui = vaddq_f64(v1i, v3i);
						const float64x2_t wr = vmulq_n_f64(vsubq_f64(v1r, v3r), sgn);
						const float64x2_t wi = vmulq_n_f64(vsubq_f64(v1i, v3i), sgn);
						vst1q_f64(dr + l, vaddq_f64(pr, ur));         vst1q_f64(di + l, vaddq_f64(pi, ui));
						vst1q_f64(dr + q + l, vsubq_f64(mr, wi));     vst1q_f64(di + q + l, vaddq_f64(mi, wr));
						vst1q_f64(dr + 2 * q + l, vsubq_f64(pr, ur)); vst1q_f64(di + 2 * q + l, vsubq_f64(pi, ui));
						vst1q_f64(dr + 3 * q + l, vaddq_f64(mr, wi)); vst1q_f64(di + 3 * q + l, vsubq_f64(mi, wr));
					}
#else
					for (int l = 0; l < LANES; l += FW) {
						const FV v0r = LD(vr + l), v0i = LD(vi + l), v1r = LD(vr + LANES + l), v1i = LD(vi + LANES + l);
						const FV v2r = LD(vr + 2 * LANES + l), v2i = LD(vi + 2 * LANES + l), v3r = LD(vr + 3 * LANES + l), v3i = LD(vi + 3 * LANES + l);
						const FV pr = v0r + v2r, pi = v0i + v2i, mr = v0r - v2r, mi = v0i - v2i;
						const FV ur = v1r + v3r, ui = v1i + v3i, wr = sgn * (v1r - v3r), wi = sgn * (v1i - v3i);
						ST(dr + l, pr + ur);         ST(di + l, pi + ui);
						ST(dr + q + l, mr - wi);     ST(di + q + l, mi + wr);
						ST(dr + 2 * q + l, pr - ur); ST(di + 2 * q + l, pi - ui);
						ST(dr + 3 * q + l, mr + wi); ST(di + 3 * q + l, mi - wr);
					}
#endif
				} else if (r == 2) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t v0r = vld1q_f64(vr + l), v0i = vld1q_f64(vi + l);
						const float64x2_t v1r = vld1q_f64(vr + LANES + l), v1i = vld1q_f64(vi + LANES + l);
						vst1q_f64(dr + l, vaddq_f64(v0r, v1r));     vst1q_f64(di + l, vaddq_f64(v0i, v1i));
						vst1q_f64(dr + q + l, vsubq_f64(v0r, v1r)); vst1q_f64(di + q + l, vsubq_f64(v0i, v1i));
					}
#else
					for (int l = 0; l < LANES; l += FW) {
						const FV v0r = LD(vr + l), v0i = LD(vi + l), v1r = LD(vr + LANES + l), v1i = LD(vi + LANES + l);
						ST(dr + l, v0r + v1r);     ST(di + l, v0i + v1i);
						ST(dr + q + l, v0r - v1r); ST(di + q + l, v0i - v1i);
					}
#endif
				} else if (r == 3) {
					const double c3 = p->w[2 * (n / 3)], s3 = sgn * p->w[2 * (n / 3) + 1];
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t v0r = vld1q_f64(vr + l), v0i = vld1q_f64(vi + l);
						const float64x2_t v1r = vld1q_f64(vr + LANES + l), v1i = vld1q_f64(vi + LANES + l);
						const float64x2_t v2r = vld1q_f64(vr + 2 * LANES + l), v2i = vld1q_f64(vi + 2 * LANES + l);
						const float64x2_t pr = vaddq_f64(v1r, v2r), pi = vaddq_f64(v1i, v2i);
						const float64x2_t mr = vmulq_n_f64(vsubq_f64(v1r, v2r), s3);
						const float64x2_t mi = vmulq_n_f64(vsubq_f64(v1i, v2i), s3);
						const float64x2_t hr = vaddq_f64(v0r, vmulq_n_f64(pr, c3)), hi = vaddq_f64(v0i, vmulq_n_f64(pi, c3));
						vst1q_f64(dr + l, vaddq_f64(v0r, pr));         vst1q_f64(di + l, vaddq_f64(v0i, pi));
						vst1q_f64(dr + q + l, vsubq_f64(hr, mi));      vst1q_f64(di + q + l, vaddq_f64(hi, mr));
						vst1q_f64(dr + 2 * q + l, vaddq_f64(hr, mi));  vst1q_f64(di + 2 * q + l, vsubq_f64(hi, mr));
					}
#else
					for (int l = 0; l < LANES; l += FW) {
						const FV v0r = LD(vr + l), v0i = LD(vi + l), v1r = LD(vr + LANES + l), v1i = LD(vi + LANES + l);
						const FV v2r = LD(vr + 2 * LANES + l), v2i = LD(vi + 2 * LANES + l);
						const FV pr = v1r + v2r, pi = v1i + v2i, mr = s3 * (v1r - v2r), mi = s3 * (v1i - v2i);
						const FV hr = v0r + c3 * pr, hi = v0i + c3 * pi;
						ST(dr + l, v0r + pr);      ST(di + l, v0i + pi);
						ST(dr + q + l, hr - mi);     ST(di + q + l, hi + mr);
						ST(dr + 2 * q + l, hr + mi); ST(di + 2 * q + l, hi - mr);
					}
#endif
				} else if (r == 5) {
					const double c1 = p->w[2 * (n / 5)], s1 = sgn * p->w[2 * (n / 5) + 1];
					const double c2 = p->w[2 * (2 * (n / 5))], s2 = sgn * p->w[2 * (2 * (n / 5)) + 1];
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t x0r = vld1q_f64(vr + l), x0i = vld1q_f64(vi + l);
						const float64x2_t x1r = vld1q_f64(vr + LANES + l), x1i = vld1q_f64(vi + LANES + l);
						const float64x2_t x2r = vld1q_f64(vr + 2 * LANES + l), x2i = vld1q_f64(vi + 2 * LANES + l);
						const float64x2_t x3r = vld1q_f64(vr + 3 * LANES + l), x3i = vld1q_f64(vi + 3 * LANES + l);
						const float64x2_t x4r = vld1q_f64(vr + 4 * LANES + l), x4i = vld1q_f64(vi + 4 * LANES + l);
						const float64x2_t t1r = vaddq_f64(x1r, x4r), d1r = vsubq_f64(x1r, x4r);
						const float64x2_t t1i = vaddq_f64(x1i, x4i), d1i = vsubq_f64(x1i, x4i);
						const float64x2_t t2r = vaddq_f64(x2r, x3r), d2r = vsubq_f64(x2r, x3r);
						const float64x2_t t2i = vaddq_f64(x2i, x3i), d2i = vsubq_f64(x2i, x3i);
						vst1q_f64(dr + l, vaddq_f64(vaddq_f64(x0r, t1r), t2r));
						vst1q_f64(di + l, vaddq_f64(vaddq_f64(x0i, t1i), t2i));
						const float64x2_t cr1 = vaddq_f64(vaddq_f64(x0r, vmulq_n_f64(t1r, c1)), vmulq_n_f64(t2r, c2));
						const float64x2_t ci1 = vaddq_f64(vaddq_f64(x0i, vmulq_n_f64(t1i, c1)), vmulq_n_f64(t2i, c2));
						const float64x2_t er1 = vaddq_f64(vmulq_n_f64(d1r, s1), vmulq_n_f64(d2r, s2));
						const float64x2_t ei1 = vaddq_f64(vmulq_n_f64(d1i, s1), vmulq_n_f64(d2i, s2));
						vst1q_f64(dr + q + l, vsubq_f64(cr1, ei1));     vst1q_f64(di + q + l, vaddq_f64(ci1, er1));
						vst1q_f64(dr + 4 * q + l, vaddq_f64(cr1, ei1)); vst1q_f64(di + 4 * q + l, vsubq_f64(ci1, er1));
						const float64x2_t cr2 = vaddq_f64(vaddq_f64(x0r, vmulq_n_f64(t1r, c2)), vmulq_n_f64(t2r, c1));
						const float64x2_t ci2 = vaddq_f64(vaddq_f64(x0i, vmulq_n_f64(t1i, c2)), vmulq_n_f64(t2i, c1));
						const float64x2_t er2 = vsubq_f64(vmulq_n_f64(d1r, s2), vmulq_n_f64(d2r, s1));
						const float64x2_t ei2 = vsubq_f64(vmulq_n_f64(d1i, s2), vmulq_n_f64(d2i, s1));
						vst1q_f64(dr + 2 * q + l, vsubq_f64(cr2, ei2)); vst1q_f64(di + 2 * q + l, vaddq_f64(ci2, er2));
						vst1q_f64(dr + 3 * q + l, vaddq_f64(cr2, ei2)); vst1q_f64(di + 3 * q + l, vsubq_f64(ci2, er2));
					}
#else
					for (int l = 0; l < LANES; l += FW) {
						const FV x0r = LD(vr + l), x0i = LD(vi + l);
						const FV x1r = LD(vr + LANES + l), x1i = LD(vi + LANES + l);
						const FV x2r = LD(vr + 2 * LANES + l), x2i = LD(vi + 2 * LANES + l);
						const FV x3r = LD(vr + 3 * LANES + l), x3i = LD(vi + 3 * LANES + l);
						const FV x4r = LD(vr + 4 * LANES + l), x4i = LD(vi + 4 * LANES + l);
						const FV t1r = x1r + x4r, d1r = x1r - x4r, t1i = x1i + x4i, d1i = x1i - x4i;
						const FV t2r = x2r + x3r, d2r = x2r - x3r, t2i = x2i + x3i, d2i = x2i - x3i;
						ST(dr + l, (x0r + t1r) + t2r); ST(di + l, (x0i + t1i) + t2i);
						const FV cr1 = (x0r + c1 * t1r) + c2 * t2r, ci1 = (x0i + c1 * t1i) + c2 * t2i;
						const FV er1 = s1 * d1r + s2 * d2r,         ei1 = s1 * d1i + s2 * d2i;
						ST(dr + q + l, cr1 - ei1);     ST(di + q + l, ci1 + er1);
						ST(dr + 4 * q + l, cr1 + ei1); ST(di + 4 * q + l, ci1 - er1);
						const FV cr2 = (x0r + c2 * t1r) + c1 * t2r, ci2 = (x0i + c2 * t1i) + c1 * t2i;
						const FV er2 = s2 * d1r - s1 * d2r,         ei2 = s2 * d1i - s1 * d2i;
						ST(dr + 2 * q + l, cr2 - ei2); ST(di + 2 * q + l, ci2 + er2);
						ST(dr + 3 * q + l, cr2 + ei2); ST(di + 3 * q + l, ci2 - er2);
					}
#endif
				} else if (r == 7) {
					const int s7 = n / 7;
					const double c1 = p->w[2 * s7],     s1 = sgn * p->w[2 * s7 + 1];
					const double c2 = p->w[4 * s7],     s2 = sgn * p->w[4 * s7 + 1];
					const double c3 = p->w[6 * s7],     s3 = sgn * p->w[6 * s7 + 1];
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
					for (int l = 0; l < LANES; l += 2) {
						const float64x2_t x0r = vld1q_f64(vr + l), x0i = vld1q_f64(vi + l);
						const float64x2_t x1r = vld1q_f64(vr + LANES + l), x1i = vld1q_f64(vi + LANES + l);
						const float64x2_t x2r = vld1q_f64(vr + 2 * LANES + l), x2i = vld1q_f64(vi + 2 * LANES + l);
						const float64x2_t x3r = vld1q_f64(vr + 3 * LANES + l), x3i = vld1q_f64(vi + 3 * LANES + l);
						const float64x2_t x4r = vld1q_f64(vr + 4 * LANES + l), x4i = vld1q_f64(vi + 4 * LANES + l);
						const float64x2_t x5r = vld1q_f64(vr + 5 * LANES + l), x5i = vld1q_f64(vi + 5 * LANES + l);
						const float64x2_t x6r = vld1q_f64(vr + 6 * LANES + l), x6i = vld1q_f64(vi + 6 * LANES + l);
						const float64x2_t t1r = vaddq_f64(x1r, x6r), d1r = vsubq_f64(x1r, x6r);
						const float64x2_t t1i = vaddq_f64(x1i, x6i), d1i = vsubq_f64(x1i, x6i);
						const float64x2_t t2r = vaddq_f64(x2r, x5r), d2r = vsubq_f64(x2r, x5r);
						const float64x2_t t2i = vaddq_f64(x2i, x5i), d2i = vsubq_f64(x2i, x5i);
						const float64x2_t t3r = vaddq_f64(x3r, x4r), d3r = vsubq_f64(x3r, x4r);
						const float64x2_t t3i = vaddq_f64(x3i, x4i), d3i = vsubq_f64(x3i, x4i);
						vst1q_f64(dr + l, vaddq_f64(vaddq_f64(vaddq_f64(x0r, t1r), t2r), t3r));
						vst1q_f64(di + l, vaddq_f64(vaddq_f64(vaddq_f64(x0i, t1i), t2i), t3i));
						const float64x2_t cr1 = vaddq_f64(vaddq_f64(vaddq_f64(x0r, vmulq_n_f64(t1r, c1)), vmulq_n_f64(t2r, c2)), vmulq_n_f64(t3r, c3));
						const float64x2_t ci1 = vaddq_f64(vaddq_f64(vaddq_f64(x0i, vmulq_n_f64(t1i, c1)), vmulq_n_f64(t2i, c2)), vmulq_n_f64(t3i, c3));
						const float64x2_t er1 = vaddq_f64(vaddq_f64(vmulq_n_f64(d1r, s1), vmulq_n_f64(d2r, s2)), vmulq_n_f64(d3r, s3));
						const float64x2_t ei1 = vaddq_f64(vaddq_f64(vmulq_n_f64(d1i, s1), vmulq_n_f64(d2i, s2)), vmulq_n_f64(d3i, s3));
						vst1q_f64(dr + q + l, vsubq_f64(cr1, ei1));     vst1q_f64(di + q + l, vaddq_f64(ci1, er1));
						vst1q_f64(dr + 6 * q + l, vaddq_f64(cr1, ei1)); vst1q_f64(di + 6 * q + l, vsubq_f64(ci1, er1));
						const float64x2_t cr2 = vaddq_f64(vaddq_f64(vaddq_f64(x0r, vmulq_n_f64(t1r, c2)), vmulq_n_f64(t2r, c3)), vmulq_n_f64(t3r, c1));
						const float64x2_t ci2 = vaddq_f64(vaddq_f64(vaddq_f64(x0i, vmulq_n_f64(t1i, c2)), vmulq_n_f64(t2i, c3)), vmulq_n_f64(t3i, c1));
						const float64x2_t er2 = vsubq_f64(vsubq_f64(vmulq_n_f64(d1r, s2), vmulq_n_f64(d2r, s3)), vmulq_n_f64(d3r, s1));
						const float64x2_t ei2 = vsubq_f64(vsubq_f64(vmulq_n_f64(d1i, s2), vmulq_n_f64(d2i, s3)), vmulq_n_f64(d3i, s1));
						vst1q_f64(dr + 2 * q + l, vsubq_f64(cr2, ei2)); vst1q_f64(di + 2 * q + l, vaddq_f64(ci2, er2));
						vst1q_f64(dr + 5 * q + l, vaddq_f64(cr2, ei2)); vst1q_f64(di + 5 * q + l, vsubq_f64(ci2, er2));
						const float64x2_t cr3 = vaddq_f64(vaddq_f64(vaddq_f64(x0r, vmulq_n_f64(t1r, c3)), vmulq_n_f64(t2r, c1)), vmulq_n_f64(t3r, c2));
						const float64x2_t ci3 = vaddq_f64(vaddq_f64(vaddq_f64(x0i, vmulq_n_f64(t1i, c3)), vmulq_n_f64(t2i, c1)), vmulq_n_f64(t3i, c2));
						const float64x2_t er3 = vaddq_f64(vsubq_f64(vmulq_n_f64(d1r, s3), vmulq_n_f64(d2r, s1)), vmulq_n_f64(d3r, s2));
						const float64x2_t ei3 = vaddq_f64(vsubq_f64(vmulq_n_f64(d1i, s3), vmulq_n_f64(d2i, s1)), vmulq_n_f64(d3i, s2));
						vst1q_f64(dr + 3 * q + l, vsubq_f64(cr3, ei3)); vst1q_f64(di + 3 * q + l, vaddq_f64(ci3, er3));
						vst1q_f64(dr + 4 * q + l, vaddq_f64(cr3, ei3)); vst1q_f64(di + 4 * q + l, vsubq_f64(ci3, er3));
					}
#else
					for (int l = 0; l < LANES; l += FW) {
						const FV x0r = LD(vr + l), x0i = LD(vi + l);
						const FV x1r = LD(vr + LANES + l), x1i = LD(vi + LANES + l);
						const FV x2r = LD(vr + 2 * LANES + l), x2i = LD(vi + 2 * LANES + l);
						const FV x3r = LD(vr + 3 * LANES + l), x3i = LD(vi + 3 * LANES + l);
						const FV x4r = LD(vr + 4 * LANES + l), x4i = LD(vi + 4 * LANES + l);
						const FV x5r = LD(vr + 5 * LANES + l), x5i = LD(vi + 5 * LANES + l);
						const FV x6r = LD(vr + 6 * LANES + l), x6i = LD(vi + 6 * LANES + l);
						const FV t1r = x1r + x6r, d1r = x1r - x6r, t1i = x1i + x6i, d1i = x1i - x6i;
						const FV t2r = x2r + x5r, d2r = x2r - x5r, t2i = x2i + x5i, d2i = x2i - x5i;
						const FV t3r = x3r + x4r, d3r = x3r - x4r, t3i = x3i + x4i, d3i = x3i - x4i;
						ST(dr + l, ((x0r + t1r) + t2r) + t3r); ST(di + l, ((x0i + t1i) + t2i) + t3i);
						const FV cr1 = ((x0r + c1 * t1r) + c2 * t2r) + c3 * t3r, ci1 = ((x0i + c1 * t1i) + c2 * t2i) + c3 * t3i;
						const FV er1 = (s1 * d1r + s2 * d2r) + s3 * d3r,         ei1 = (s1 * d1i + s2 * d2i) + s3 * d3i;
						ST(dr + q + l, cr1 - ei1);     ST(di + q + l, ci1 + er1);
						ST(dr + 6 * q + l, cr1 + ei1); ST(di + 6 * q + l, ci1 - er1);
						const FV cr2 = ((x0r + c2 * t1r) + c3 * t2r) + c1 * t3r, ci2 = ((x0i + c2 * t1i) + c3 * t2i) + c1 * t3i;
						const FV er2 = (s2 * d1r - s3 * d2r) - s1 * d3r,         ei2 = (s2 * d1i - s3 * d2i) - s1 * d3i;
						ST(dr + 2 * q + l, cr2 - ei2); ST(di + 2 * q + l, ci2 + er2);
						ST(dr + 5 * q + l, cr2 + ei2); ST(di + 5 * q + l, ci2 - er2);
						const FV cr3 = ((x0r + c3 * t1r) + c1 * t2r) + c2 * t3r, ci3 = ((x0i + c3 * t1i) + c1 * t2i) + c2 * t3i;
						const FV er3 = (s3 * d1r - s1 * d2r) + s2 * d3r,         ei3 = (s3 * d1i - s1 * d2i) + s2 * d3i;
						ST(dr + 3 * q + l, cr3 - ei3); ST(di + 3 * q + l, ci3 + er3);
						ST(dr + 4 * q + l, cr3 + ei3); ST(di + 4 * q + l, ci3 - er3);
					}
#endif
				} else {
					// odd: pair a with r - a, so that cosines act on sums and sines on differences
					const int step_r = n / r;
					memcpy(dr, vr, LANES * sizeof(double));
					memcpy(di, vi, LANES * sizeof(double));
					for (int a = 1; a <= h; a++)
						for (int l = 0; l < LANES; l += FW) {
							const FV xr = LD(vr + a * LANES + l), xi = LD(vi + a * LANES + l);
							const FV zr = LD(vr + (r - a) * LANES + l), zi = LD(vi + (r - a) * LANES + l);
							ST(sr + a * LANES + l, xr + zr); ST(sr + (r - a) * LANES + l, xr - zr);
							ST(si + a * LANES + l, xi + zi); ST(si + (r - a) * LANES + l, xi - zi);
							ST(dr + l, LD(dr + l) + (xr + zr));
							ST(di + l, LD(di + l) + (xi + zi));
						}
					for (int k = 1; k <= h; k++) {
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
						float64x2_t cr[4], ci[4], er[4], ei[4];
						for (int v = 0; v < 4; v++) {
							cr[v] = vld1q_f64(vr + 2 * v); ci[v] = vld1q_f64(vi + 2 * v);
							er[v] = vdupq_n_f64(0); ei[v] = vdupq_n_f64(0);
						}
						for (int a = 1, ak = k; a <= h; a++, ak = ak + k >= r ? ak + k - r : ak + k) {
							const int j = ak * step_r;
							const double c = p->w[2 * j], s = sgn * p->w[2 * j + 1];
							const double *restrict tr = sr + a * LANES, *restrict ti = si + a * LANES;
							const double *restrict fr = sr + (r - a) * LANES, *restrict fi = si + (r - a) * LANES;
							for (int v = 0; v < 4; v++) {
								cr[v] = vaddq_f64(cr[v], vmulq_n_f64(vld1q_f64(tr + 2 * v), c));
								ci[v] = vaddq_f64(ci[v], vmulq_n_f64(vld1q_f64(ti + 2 * v), c));
								er[v] = vaddq_f64(er[v], vmulq_n_f64(vld1q_f64(fr + 2 * v), s));
								ei[v] = vaddq_f64(ei[v], vmulq_n_f64(vld1q_f64(fi + 2 * v), s));
							}
						}
						for (int v = 0; v < 4; v++) {
							vst1q_f64(dr + (size_t)k * q + 2 * v, vsubq_f64(cr[v], ei[v]));
							vst1q_f64(di + (size_t)k * q + 2 * v, vaddq_f64(ci[v], er[v]));
							vst1q_f64(dr + (size_t)(r - k) * q + 2 * v, vaddq_f64(cr[v], ei[v]));
							vst1q_f64(di + (size_t)(r - k) * q + 2 * v, vsubq_f64(ci[v], er[v]));
						}
#else
						FV cr[LANES / FW], ci[LANES / FW], er[LANES / FW], ei[LANES / FW];
						for (int v = 0; v < LANES / FW; v++) {
							cr[v] = LD(vr + FW * v); ci[v] = LD(vi + FW * v);
							er[v] = ei[v] = (FV){ 0 };
						}
						for (int a = 1, ak = k; a <= h; a++, ak = ak + k >= r ? ak + k - r : ak + k) {
							const int j = ak * step_r;
							const double c = p->w[2 * j], s = sgn * p->w[2 * j + 1];
							const double *restrict tr = sr + a * LANES, *restrict ti = si + a * LANES;
							const double *restrict fr = sr + (r - a) * LANES, *restrict fi = si + (r - a) * LANES;
							for (int v = 0; v < LANES / FW; v++) {
								cr[v] += c * LD(tr + FW * v); ci[v] += c * LD(ti + FW * v);
								er[v] += s * LD(fr + FW * v); ei[v] += s * LD(fi + FW * v);
							}
						}
						for (int v = 0; v < LANES / FW; v++) {
							ST(dr + (size_t)k * q + FW * v, cr[v] - ei[v]);       ST(di + (size_t)k * q + FW * v, ci[v] + er[v]);
							ST(dr + (size_t)(r - k) * q + FW * v, cr[v] + ei[v]); ST(di + (size_t)(r - k) * q + FW * v, ci[v] - er[v]);
						}
#endif
					}
				}
			}
		double *x = ar; ar = br; br = x;
		x = ai; ai = bi; bi = x;
		L = Lp; M = Mp;
	}
	if (ar != re) {
		memcpy(re, ar, (size_t)n * LANES * sizeof(double));
		memcpy(im, ai, (size_t)n * LANES * sizeof(double));
	}
}
