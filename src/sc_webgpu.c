// sc_webgpu.c -- one level of the fluid refinement on a GPU, with DIPY's
// kernels. Built with WEBGPU=1: wgpu-native, or emdawnwebgpu in the browser.
#include "sc_core.h"

#ifndef SC_WEBGPU
int sc_gpu_available(void) { return 0; }
int sc_gpu_level(const int d[3], const float *cdf, float *u, const sc_gpu_params *o, int *nit) {
	(void)d; (void)cdf; (void)u; (void)o; (void)nit;
	return 0;
}
#else

#ifdef __EMSCRIPTEN__
#include <webgpu/webgpu.h>
#else
#include "wgpu.h"
#endif

static const char wgsl[] =
#include "sucor_kernels.h"
;

enum { SSD, GRAD, GAUSS, STATS, UPDATE, DENOISE, NPIPE };
static const char *const entry[NPIPE] = { "ssd_main", "grad_main", "gauss_main", "stats_main", "update_main", "denoise_main" };

typedef struct { // Params of the WGSL
	uint32_t s0, s1, n, row, axis, radius, tap0, n_axes, ax_a, ax_b, pad[2];
	float g0, momentum, scale, delta, dt, padf[3];
} params;

// The one piece of global state in the library: a device takes far longer to
// open than a level to run. Use from one thread.
static struct { WGPUInstance instance; WGPUAdapter adapter; WGPUDevice device; WGPUQueue queue; WGPUComputePipeline pipe[NPIPE]; } gpu;

static void wait_for(WGPUFuture f, const int *done) {
#ifdef __EMSCRIPTEN__
	(void)done;
	WGPUFutureWaitInfo w = { .future = f };
	wgpuInstanceWaitAny(gpu.instance, 1, &w, UINT64_MAX); // suspends the call (JSPI)
#else
	(void)f; // wgpu-native has no wgpuInstanceWaitAny
	while (!*done) {
		if (gpu.device) wgpuDevicePoll(gpu.device, 1, NULL);
		else wgpuInstanceProcessEvents(gpu.instance);
	}
#endif
}

#ifdef __EMSCRIPTEN__
#define MODE WGPUCallbackMode_WaitAnyOnly
#else
#define MODE WGPUCallbackMode_AllowProcessEvents
#endif

static void on_adapter(WGPURequestAdapterStatus st, WGPUAdapter a, WGPUStringView m, void *done, void *u) {
	(void)m; (void)u;
	if (st == WGPURequestAdapterStatus_Success) gpu.adapter = a;
	*(int *)done = 1;
}
static void on_device(WGPURequestDeviceStatus st, WGPUDevice d, WGPUStringView m, void *done, void *u) {
	(void)m; (void)u;
	if (st == WGPURequestDeviceStatus_Success) gpu.device = d;
	*(int *)done = 1;
}
static void on_map(WGPUMapAsyncStatus st, WGPUStringView m, void *done, void *u) {
	(void)m; (void)u;
	*(int *)done = st == WGPUMapAsyncStatus_Success ? 1 : -1;
}
static void on_error(WGPUDevice const *d, WGPUErrorType t, WGPUStringView m, void *a, void *b) {
	(void)d; (void)t; (void)m; (void)a; (void)b; // a failed buffer shows as a failed read
}

int sc_gpu_available(void) {
	if (gpu.pipe[NPIPE - 1]) return 1;
	int done = 0;
#ifdef __EMSCRIPTEN__
	const WGPUInstanceFeatureName timed = WGPUInstanceFeatureName_TimedWaitAny;
	const WGPUInstanceDescriptor id = { .requiredFeatureCount = 1, .requiredFeatures = &timed };
	if (!gpu.instance) gpu.instance = wgpuCreateInstance(&id);
#else
	if (!gpu.instance) gpu.instance = wgpuCreateInstance(NULL);
#endif
	if (!gpu.instance) return 0;
	const WGPURequestAdapterOptions ao = { .featureLevel = WGPUFeatureLevel_Core, .powerPreference = WGPUPowerPreference_HighPerformance };
	wait_for(wgpuInstanceRequestAdapter(gpu.instance, &ao, (WGPURequestAdapterCallbackInfo){ .mode = MODE, .callback = on_adapter, .userdata1 = &done }), &done);
	if (!gpu.adapter) return 0;
	WGPUAdapterInfo info = { 0 };
	wgpuAdapterGetInfo(gpu.adapter, &info);
	const int software = info.adapterType == WGPUAdapterType_CPU;
	wgpuAdapterInfoFreeMembers(info);
	if (software) return 0;
	// the default limits are too small for large volumes
	WGPULimits lim = WGPU_LIMITS_INIT, have = WGPU_LIMITS_INIT;
	wgpuAdapterGetLimits(gpu.adapter, &have);
	lim.maxBufferSize = have.maxBufferSize;
	lim.maxStorageBufferBindingSize = have.maxStorageBufferBindingSize;
	WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
	dd.requiredLimits = &lim;
	dd.uncapturedErrorCallbackInfo.callback = on_error;
	done = 0;
	wait_for(wgpuAdapterRequestDevice(gpu.adapter, &dd, (WGPURequestDeviceCallbackInfo){ .mode = MODE, .callback = on_device, .userdata1 = &done }), &done);
	if (!gpu.device) return 0;
	gpu.queue = wgpuDeviceGetQueue(gpu.device);
	WGPUShaderSourceWGSL src = { .chain = { .sType = WGPUSType_ShaderSourceWGSL }, .code = { wgsl, WGPU_STRLEN } };
	WGPUShaderModule mod = wgpuDeviceCreateShaderModule(gpu.device, &(WGPUShaderModuleDescriptor){ .nextInChain = &src.chain });
	for (int i = 0; i < NPIPE; i++)
		gpu.pipe[i] = wgpuDeviceCreateComputePipeline(gpu.device, &(WGPUComputePipelineDescriptor){ .compute = { .module = mod, .entryPoint = { entry[i], WGPU_STRLEN } } });
	wgpuShaderModuleRelease(mod);
	return gpu.pipe[NPIPE - 1] != NULL;
}

typedef struct { WGPUComputePipeline pipe; WGPUBindGroup group; uint32_t x, y; } pass;

static WGPUBuffer buffer(const void *data, size_t bytes, WGPUBufferUsage usage) {
	WGPUBuffer b = wgpuDeviceCreateBuffer(gpu.device, &(WGPUBufferDescriptor){ .usage = usage, .size = bytes });
	if (b && data) wgpuQueueWriteBuffer(gpu.queue, b, 0, data, bytes);
	return b;
}
static void grid(size_t count, uint32_t *x, uint32_t *y) { // workgroups of 64, at most 65535 a side
	const size_t groups = (count + 63) / 64;
	*x = (uint32_t)(groups < 65535 ? groups : 65535);
	*y = (uint32_t)((groups + *x - 1) / *x);
}

// Bindings: at[i] is the WGSL binding of buf[i].
static pass bind(int kind, size_t count, WGPUBuffer uniform, const int *at, const WGPUBuffer *buf, int n) {
	WGPUBindGroupEntry e[8] = { { .binding = 0, .buffer = uniform, .size = sizeof(params) } };
	for (int i = 0; i < n; i++) e[i + 1] = (WGPUBindGroupEntry){ .binding = (uint32_t)at[i], .buffer = buf[i], .size = wgpuBufferGetSize(buf[i]) };
	WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(gpu.pipe[kind], 0);
	pass p = { .pipe = gpu.pipe[kind] };
	p.group = wgpuDeviceCreateBindGroup(gpu.device, &(WGPUBindGroupDescriptor){ .layout = layout, .entryCount = (size_t)n + 1, .entries = e });
	wgpuBindGroupLayoutRelease(layout);
	grid(count, &p.x, &p.y);
	return p;
}

static void submit(const pass *const *p, int n, WGPUBuffer from, WGPUBuffer to, size_t bytes) {
	WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(gpu.device, NULL);
	for (int i = 0; i < n; i++) {
		WGPUComputePassEncoder c = wgpuCommandEncoderBeginComputePass(enc, NULL);
		wgpuComputePassEncoderSetPipeline(c, p[i]->pipe);
		wgpuComputePassEncoderSetBindGroup(c, 0, p[i]->group, 0, NULL);
		wgpuComputePassEncoderDispatchWorkgroups(c, p[i]->x, p[i]->y, 1);
		wgpuComputePassEncoderEnd(c);
		wgpuComputePassEncoderRelease(c);
	}
	if (to) wgpuCommandEncoderCopyBufferToBuffer(enc, from, 0, to, 0, bytes);
	WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
	wgpuQueueSubmit(gpu.queue, 1, &cb);
	wgpuCommandBufferRelease(cb);
	wgpuCommandEncoderRelease(enc);
}
static int read_back(WGPUBuffer b, void *out, size_t bytes) {
	int done = 0;
	wait_for(wgpuBufferMapAsync(b, WGPUMapMode_Read, 0, bytes, (WGPUBufferMapCallbackInfo){ .mode = MODE, .callback = on_map, .userdata1 = &done }), &done);
	const void *v = done == 1 ? wgpuBufferGetConstMappedRange(b, 0, bytes) : NULL;
	if (v) memcpy(out, v, bytes);
	if (done == 1) wgpuBufferUnmap(b);
	return v != NULL;
}

int sc_gpu_level(const int d[3], const float *cdf, float *u, const sc_gpu_params *o, int *nit) {
	if (!sc_gpu_available()) return 0;
	const size_t nl = (size_t)d[0] * (size_t)d[1], nv = nl * (size_t)d[2], bytes = nv * sizeof(float), cbytes = 2 * (nv + nl) * sizeof(float);
	const double den = 4.0 * (double)nv;
	const WGPUBufferUsage store = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
	const WGPUBufferUsage uni = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, map = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
	enum { CDF, U, RES, GA, GB, MOM, T1, T2, STAT, TAPS, SMAP, UMAP, P0, NBUF = P0 + 7 };
	WGPUBuffer b[NBUF] = { 0 };
	pass ps[9] = { 0 };
	int np = 0, ntap = 0, ok = 0;
	float *stats = SC_NEW(float, 2 * nl), *taps = SC_NEW(float, 3 * 1024);
	if (!stats || !taps) goto done;

	params p = { .s0 = (uint32_t)d[0], .s1 = (uint32_t)d[1], .n = (uint32_t)d[2], .g0 = (float)(1.0 / den), .momentum = o->momentum, .delta = o->delta, .dt = 0.2f, .n_axes = 2, .ax_b = 1 };
	uint32_t x, y;
	grid(nv, &x, &y);
	p.row = x * 64;
	b[CDF] = buffer(cdf, cbytes, store);
	b[U] = buffer(u, bytes, store);
	for (int i = RES; i <= T2; i++) b[i] = buffer(NULL, bytes, store); // zeroed, as WebGPU does
	b[STAT] = buffer(NULL, 8 * nl, store);
	b[SMAP] = buffer(NULL, 8 * nl, map);
	b[UMAP] = buffer(NULL, bytes, map);
	b[P0] = buffer(&p, sizeof(p), uni);
	ps[np++] = bind(SSD, nv, b[P0], (const int[]){ 1, 2, 3, 4, 5 }, &b[CDF], 5);
	ps[np++] = bind(GRAD, nv, b[P0], (const int[]){ 1, 2, 4, 5, 6 }, (const WGPUBuffer[]){ b[CDF], b[U], b[GA], b[GB], b[MOM] }, 5);
	int smooth = MOM, start[3], radius[3];
	for (int q = 0; q < 3; q++) {
		const double s = o->sigma[o->order[q]];
		radius[q] = -1;
		if (!(s > 1e-15)) continue;
		const int r = (int)(4 * s + 0.5);
		if (r >= 1024) goto done;
		double sum = 1;
		for (int i = 1; i <= r; i++) sum += 2 * exp(-0.5 / (s * s) * i * i);
		start[q] = ntap;
		radius[q] = r;
		for (int i = 0; i <= r; i++) taps[ntap++] = (float)(exp(-0.5 / (s * s) * i * i) / sum);
	}
	b[TAPS] = buffer(taps, (size_t)(ntap ? ntap : 1) * sizeof(float), store);
	for (int q = 0; q < 3; q++) {
		if (radius[q] < 0) continue;
		const int to = smooth == T1 ? T2 : T1;
		p.axis = (uint32_t)o->order[q];
		p.radius = (uint32_t)radius[q];
		p.tap0 = (uint32_t)start[q];
		b[P0 + 1 + q] = buffer(&p, sizeof(p), uni);
		ps[np++] = bind(GAUSS, nv, b[P0 + 1 + q], (const int[]){ 7, 8, 9 }, (const WGPUBuffer[]){ b[smooth], b[to], b[TAPS] }, 3);
		smooth = to;
	}
	const int spare = smooth == T1 ? T2 : T1, update = np + 1;
	grid(nl, &x, &y);
	p.row = x * 64;
	b[P0 + 4] = buffer(&p, sizeof(p), uni);
	ps[np++] = bind(STATS, nl, b[P0 + 4], (const int[]){ 3, 7, 10 }, (const WGPUBuffer[]){ b[RES], b[smooth], b[STAT] }, 3);
	grid(nv, &x, &y);
	p.row = x * 64;
	b[P0 + 5] = buffer(&p, sizeof(p), uni);
	ps[update] = bind(UPDATE, nv, b[P0 + 5], (const int[]){ 2, 7 }, (const WGPUBuffer[]){ b[U], b[smooth] }, 2);
	ps[update + 1] = bind(DENOISE, nv, b[P0], (const int[]){ 7, 8 }, (const WGPUBuffer[]){ b[U], b[spare] }, 2);
	ps[update + 2] = bind(DENOISE, nv, b[P0], (const int[]){ 7, 8 }, (const WGPUBuffer[]){ b[spare], b[U] }, 2);

	const pass *step[8], *after[1 + 64] = { &ps[update] };
	for (int i = 0; i < np; i++) step[i] = &ps[i];
	for (int i = 0; i < o->denoise_iters; i++) after[1 + i] = &ps[update + 1 + i % 2];
	double best = INFINITY, ssd = 0;
	int since = 0, it = 0;
	while (it < o->steps) {
		submit(step, np, b[STAT], b[SMAP], 8 * nl);
		if (!read_back(b[SMAP], stats, 8 * nl)) goto done;
		float top = 0;
		ssd = 0;
		for (size_t i = 0; i < nl; i++) { ssd += (double)stats[2 * i]; top = stats[2 * i + 1] > top ? stats[2 * i + 1] : top; }
		ssd /= den;
		const float scale = (double)top > 1e-12 ? o->max_step / top : 1;
		wgpuQueueWriteBuffer(gpu.queue, b[P0 + 5], offsetof(params, scale), &scale, sizeof(scale));
		it++;
		submit(after, it % o->denoise_every ? 1 : 1 + o->denoise_iters, NULL, NULL, 0);
		if (ssd < best * (1.0 - o->tol)) { best = ssd; since = 0; }
		else if (++since >= o->patience) break;
	}
	submit(NULL, 0, b[U], b[UMAP], bytes);
	if (!read_back(b[UMAP], u, bytes)) goto done;
	*nit = it;
	ok = 1;
done:
	for (int i = 0; i < 9; i++) if (ps[i].group) wgpuBindGroupRelease(ps[i].group);
	for (int i = 0; i < NBUF; i++) if (b[i]) { wgpuBufferDestroy(b[i]); wgpuBufferRelease(b[i]); }
	free(stats);
	free(taps);
	return ok;
}
#endif
