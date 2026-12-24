// sc_thread.c -- persistent pthread pool with one primitive, parallel-for.
#include "sc_core.h"
#include "sc_simd.h"

#include <pthread.h>
#include <unistd.h>

#define CHUNKS_PER_THREAD 4 // fewer atomic fetch_adds while still balancing head vs air lines

#define SPINS 6000 // keeps workers awake across short gaps in Stages 3 & 4, parks during long serial/I/O phases

// state: loop number << 17 | OPEN | workers inside. A worker joins only an open loop, so the
// caller closes it when the work has run out and never waits for threads that are still waking.
#define OPEN 0x10000u
#define INSIDE(s) ((s) & 0xffffu)

typedef struct { sc_pool *p; int slot; } worker_arg;
struct sc_pool {
	// Read-only during a parallel region (separated by cache-line pads from hot atomics)
	sc_task fn;
	void *arg;
	char *ws;
	size_t wsbytes, n, chunk;
	int nthreads, nspawned;
	pthread_t *tid;
	worker_arg *wargs;
	char *ws_buf;
	size_t ws_cap;
	char pad0[64];
	size_t next;
	char pad1[64];
	uint64_t state;
	char pad2[64];
	int parked, shutdown;
	pthread_mutex_t mtx;
	pthread_cond_t cv_work, cv_done;
};

static inline void relax(void) {
#if defined(__aarch64__)
	__asm__ volatile("isb"); // yield is a no-op on Apple cores
#elif defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#endif
}
static inline uint64_t get_state(sc_pool *p) { return __atomic_load_n(&p->state, __ATOMIC_SEQ_CST); }

static void run_chunks(sc_pool *p, int slot) {
	const size_t n = p->n, chunk = p->chunk;
	void *ws = p->ws ? p->ws + (size_t)slot * p->wsbytes : NULL;
	for (;;) {
		const size_t i0 = __atomic_fetch_add(&p->next, chunk, __ATOMIC_RELAXED);
		if (i0 >= n) return;
		const size_t i1 = i0 + chunk < n ? i0 + chunk : n;
		p->fn(i0, i1, p->arg, ws);
	}
}

static int is_new(uint64_t s, uint64_t seen) { return (s & OPEN) && s >> 17 != seen; }

static void *worker(void *v) {
	sc_pool *p = ((worker_arg *)v)->p;
	const int slot = ((worker_arg *)v)->slot;
	uint64_t seen = 0;
	for (;;) {
		uint64_t s = get_state(p);
		for (int k = 0; k < SPINS && !is_new(s, seen); k++) { relax(); s = get_state(p); }
		if (!is_new(s, seen)) {
			pthread_mutex_lock(&p->mtx);
			__atomic_fetch_add(&p->parked, 1, __ATOMIC_SEQ_CST);
			while (!p->shutdown && !is_new(s = get_state(p), seen)) pthread_cond_wait(&p->cv_work, &p->mtx);
			__atomic_fetch_sub(&p->parked, 1, __ATOMIC_SEQ_CST);
			const int stop = p->shutdown;
			pthread_mutex_unlock(&p->mtx);
			if (stop) return NULL;
		}
		if (!__atomic_compare_exchange_n(&p->state, &s, s + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) continue;
		seen = s >> 17;
		run_chunks(p, slot);
		s = __atomic_sub_fetch(&p->state, 1, __ATOMIC_SEQ_CST);
		if (!(s & OPEN) && !INSIDE(s)) {
			pthread_mutex_lock(&p->mtx);
			pthread_cond_signal(&p->cv_done);
			pthread_mutex_unlock(&p->mtx);
		}
	}
}

sc_pool *sc_pool_create(int nthreads) {
#ifdef _WIN32
	if (nthreads < 1) nthreads = pthread_num_processors_np();
#else
	if (nthreads < 1) nthreads = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
	if (nthreads < 1) nthreads = 1;
	sc_pool *p = (sc_pool *)calloc(1, sizeof(*p));
	if (!p) return NULL;
	p->tid = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
	p->wargs = (worker_arg *)calloc((size_t)nthreads, sizeof(worker_arg));
	if (!p->tid || !p->wargs || pthread_mutex_init(&p->mtx, NULL)) goto fail;
	if (pthread_cond_init(&p->cv_work, NULL)) goto fail_mutex;
	if (pthread_cond_init(&p->cv_done, NULL)) goto fail_work;
	// fewer threads than asked for is slower, not wrong
	for (int i = 0; i < nthreads - 1; i++) {
		p->wargs[i].p = p;
		p->wargs[i].slot = i;
		if (pthread_create(&p->tid[i], NULL, worker, &p->wargs[i]) != 0) break;
		p->nspawned++;
	}
	p->nthreads = p->nspawned + 1;
	return p;
fail_work:
	pthread_cond_destroy(&p->cv_work);
fail_mutex:
	pthread_mutex_destroy(&p->mtx);
fail:
	free(p->tid);
	free(p->wargs);
	free(p);
	return NULL;
}

void sc_pool_free(sc_pool *p) {
	if (!p) return;
	pthread_mutex_lock(&p->mtx);
	p->shutdown = 1;
	pthread_cond_broadcast(&p->cv_work);
	pthread_mutex_unlock(&p->mtx);
	for (int i = 0; i < p->nspawned; i++) pthread_join(p->tid[i], NULL);
	pthread_cond_destroy(&p->cv_done);
	pthread_cond_destroy(&p->cv_work);
	pthread_mutex_destroy(&p->mtx);
	free(p->ws_buf);
	free(p->tid);
	free(p->wargs);
	free(p);
}

int sc_pool_threads(const sc_pool *p) { return p ? p->nthreads : 1; }

void sc_parallel_buf(sc_pool *p, size_t n, sc_task fn, void *arg, void *ws, size_t wsbytes) {
	if (n == 0) return;
	const size_t nt = p ? (size_t)p->nthreads : 1;
	if (nt == 1) {
		fn(0, n, arg, ws);
		return;
	}
	// no worker is inside: the fields are the caller's
	p->fn = fn; p->arg = arg; p->ws = (char *)ws; p->wsbytes = wsbytes;
	p->n = n;
	p->next = 0;
	p->chunk = n / (nt * CHUNKS_PER_THREAD);
	if (p->chunk == 0) p->chunk = 1;
	__atomic_store_n(&p->state, ((get_state(p) >> 17) + 1) << 17 | OPEN, __ATOMIC_SEQ_CST);
	if (__atomic_load_n(&p->parked, __ATOMIC_SEQ_CST)) {
		pthread_mutex_lock(&p->mtx);
		pthread_cond_broadcast(&p->cv_work);
		pthread_mutex_unlock(&p->mtx);
	}
	run_chunks(p, p->nspawned);
	uint64_t s = __atomic_and_fetch(&p->state, ~(uint64_t)OPEN, __ATOMIC_SEQ_CST);
	for (int k = 0; k < SPINS && INSIDE(s); k++) { relax(); s = get_state(p); }
	if (INSIDE(s)) {
		pthread_mutex_lock(&p->mtx);
		while (INSIDE(get_state(p))) pthread_cond_wait(&p->cv_done, &p->mtx);
		pthread_mutex_unlock(&p->mtx);
	}
}

int sc_parallel(sc_pool *p, size_t n, sc_task fn, void *arg, size_t wsbytes) {
	if (n == 0) return 1;
	const size_t nt = p ? (size_t)p->nthreads : 1;
	if (wsbytes > SIZE_MAX - 127) return 0;
	wsbytes = (wsbytes + 127) & ~(size_t)127; // keep workers off each other's cache lines
	char *ws = NULL;
	int cached = 0;
	if (wsbytes) {
		if (p && wsbytes <= SIZE_MAX / nt && nt * wsbytes <= (64u << 20)) {
			const size_t need = nt * wsbytes;
			if (need > p->ws_cap) {
				char *nb = (char *)malloc(need);
				if (!nb) return 0;
				free(p->ws_buf);
				p->ws_buf = nb;
				p->ws_cap = need;
			}
			ws = p->ws_buf;
			cached = 1;
		} else {
			ws = (char *)sc_alloc(nt, wsbytes);
			if (!ws) return 0;
		}
	}
	sc_parallel_buf(p, n, fn, arg, ws, wsbytes);
	if (!cached) free(ws);
	return 1;
}

// ---------------------------------------------------------------- instructions

#ifdef SC_AVX2
static int simd_want = 1, simd_have = -1;
int sc_avx2(void) {
	int have = __atomic_load_n(&simd_have, __ATOMIC_RELAXED);
	if (have < 0) {
		__builtin_cpu_init();
		have = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); // and the system saves the registers
		__atomic_store_n(&simd_have, have, __ATOMIC_RELAXED);
	}
	return have && __atomic_load_n(&simd_want, __ATOMIC_RELAXED);
}
int sc_simd(int level) {
	if (level >= 0) __atomic_store_n(&simd_want, level > 0, __ATOMIC_RELAXED);
	return sc_avx2();
}
#else
int sc_simd(int level) { (void)level; return 0; }
#endif
