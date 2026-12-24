// gpu_host.hpp: the CPU side of gpu.hpp. Memory that both sides can follow, and the driver calls.
//
// A loop body is a lambda full of pointers to the caller's variables. launch() copies the calling stack to the card,
// follows every pointer it finds there into heap blocks (operator new is ours), copies those too, and rewrites the
// pointers. So a loop body may read anything the CPU loop could read, however it is nested.
// What a loop body may write: elements of gpu::vector. Writes to plain variables stay on the card and are lost;
// GPU_CHECK=1 stops the program when that happens.
#pragma once
#ifdef __CUDA__
#include <chrono>
#include <string>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
extern "C" const char gpu_ptx[];          // film.ptx, linked in by build.sh
extern "C" void* __libc_stack_end;
extern "C" char __data_start, _end;
#endif

namespace gpu::host {
#ifndef __CUDA__
inline bool on() { return false; }
inline void hide(const void*) {}
inline void* valloc(size_t n) { return ::operator new(n); }
inline void vfree(void* p) { ::operator delete(p); }
inline void forWrite(void*) {}
inline void forRead(const void*) {}
inline void discard(void*) {}
inline void copy(void* d, const void* s, size_t n) { memcpy(d, s, n); }
inline void fill(void* d, size_t n, size_t s, const void* v) { for (size_t i = 0; i < n; i++) memcpy((char*)d + i * s, v, s); }
#else
typedef unsigned long long Ptr;
enum State : int { HOST, SYNC, DEV, FILL };                 // which side holds the contents; FILL: neither, just a value
struct alignas(16) Head {
    Head* next; Ptr dev; size_t devCap, bytes, cap, hash;   // bytes: how much of the device copy is meaningful
    int state; short live; signed char vec, hidden; int words; int offs; unsigned pass; unsigned fill[13];
};
static_assert(sizeof(Head) == 128);

#define GPU_API(X) X(cuInit, "cuInit", (unsigned)) X(cuDeviceGet, "cuDeviceGet", (int*, int)) X(cuCtxCreate, "cuCtxCreate_v2", (void**, unsigned, int)) \
    X(cuModuleLoadDataEx, "cuModuleLoadDataEx", (void**, const void*, unsigned, int*, void**)) X(cuModuleGetFunction, "cuModuleGetFunction", (void**, void*, const char*)) \
    X(cuModuleGetGlobal, "cuModuleGetGlobal_v2", (Ptr*, size_t*, void*, const char*)) X(cuMemAlloc, "cuMemAlloc_v2", (Ptr*, size_t)) X(cuMemFree, "cuMemFree_v2", (Ptr)) \
    X(cuMemAllocHost, "cuMemAllocHost_v2", (void**, size_t)) X(cuMemcpyHtoD, "cuMemcpyHtoD_v2", (Ptr, const void*, size_t)) \
    X(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", (Ptr, const void*, size_t, void*)) X(cuMemcpyDtoH, "cuMemcpyDtoH_v2", (void*, Ptr, size_t)) \
    X(cuMemcpyDtoD, "cuMemcpyDtoD_v2", (Ptr, Ptr, size_t)) X(cuMemsetD32, "cuMemsetD32_v2", (Ptr, unsigned, size_t)) X(cuMemsetD8, "cuMemsetD8_v2", (Ptr, unsigned char, size_t)) \
    X(cuLaunchKernel, "cuLaunchKernel", (void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**)) X(cuCtxSetLimit, "cuCtxSetLimit", (int, size_t)) X(cuCtxSynchronize, "cuCtxSynchronize", (void))
struct Api {
#define GPU_DECL(n, s, a) int (*n) a = nullptr;
    GPU_API(GPU_DECL)
#undef GPU_DECL
};
struct Var { const void* host; size_t size; const char* name; Ptr dev; bool looked; std::vector<char>* last; };
struct Stat { double t; long n; };

// Everything below is reached before main() by static constructors, so it must not need one itself.
constexpr uintptr_t BASE = 0x500000000000ull; constexpr int LO = 8, HI = 34, SPAN = 37;
constexpr size_t OFF = 0x5A000000;                          // blocks start here, so that a pair of small ints never looks like an address
inline char* arena; inline Head* freeList[HI + 1]; inline size_t bump[HI + 1]; inline volatile int lockWord;
inline int mode = -1; inline Api cu; inline void* module; inline unsigned pass_;
inline char* ring; inline Ptr ringDev; inline size_t ringAt; constexpr size_t RING = size_t(32) << 20;
inline size_t stackBytes; inline Var vars[256]; inline int nvars; inline bool stats, check;

[[noreturn]] inline void die(const char* what, int e, const char* where) {
    fprintf(stderr, "gpu: %s failed (%d) in %s\n", what, e, where);
    if (e == 2) fprintf(stderr, "gpu: out of card memory, use fewer processes (JOBS)\n");
    if (e == 700) fprintf(stderr, "gpu: a loop body followed a pointer the library could not translate or a recursive function ran out of stack (gpu::stack). See README\n");
    _exit(4);
}
#define GPU_CK(call) do { if (int e_ = gpu::host::cu.call) gpu::host::die(#call, e_, gpu::host::where); } while (0)
inline const char* where = "start";

struct Lock { Lock() { while (__sync_lock_test_and_set(&lockWord, 1)) while (lockWord) __builtin_ia32_pause(); } ~Lock() { __sync_lock_release(&lockWord); } };
inline Head* head(const void* p) { return (Head*)p - 1; }
inline void* alloc(size_t n, bool vec) {
    size_t need = n + sizeof(Head); int k = LO; while ((size_t(1) << k) < need) k++;
    if (k > HI) { fprintf(stderr, "gpu: allocation of %zu bytes\n", n); _exit(4); }
    Lock l;
    if (!arena) {
        void* p = mmap((void*)BASE, size_t(HI + 1) << SPAN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
        if (p != (void*)BASE) { fprintf(stderr, "gpu: cannot reserve address space\n"); _exit(4); }
        arena = (char*)p;
    }
    Head* h = freeList[k];
    if (h) freeList[k] = h->next;
    else { if (OFF + bump[k] + (size_t(1) << k) > (size_t(1) << SPAN)) { fprintf(stderr, "gpu: arena full\n"); _exit(4); } h = (Head*)(arena + (size_t(k) << SPAN) + OFF + bump[k]); bump[k] += size_t(1) << k; h->dev = 0; h->devCap = 0; }
    h->cap = n; h->state = HOST; h->live = 1; h->vec = vec; h->hidden = 0; h->bytes = 0; h->hash = 0; h->pass = 0;
    return h + 1;
}
inline void release(void* p) { if (!p) return; Head* h = head(p); int k = int((uintptr_t(h) - BASE) >> SPAN); Lock l; h->live = 0; h->next = freeList[k]; freeList[k] = h; }
// the live block an address points into, or null
inline Head* find(uintptr_t a) {
    if (a - BASE >= (size_t(HI + 1) << SPAN) || !arena) return nullptr;
    int k = int((a - BASE) >> SPAN); size_t o = ((a - BASE) & ((size_t(1) << SPAN) - 1)) - OFF; if (k < LO || o >= bump[k]) return nullptr;
    Head* h = (Head*)(arena + (size_t(k) << SPAN) + OFF + (o >> k << k)); uintptr_t d = uintptr_t(h + 1);
    return h->live && a >= d && a <= d + h->cap ? h : nullptr;
}

inline Stat& stat(const char* n) { static auto* m = new std::unordered_map<std::string, Stat>; struct Print { ~Print() { if (stats) for (auto& k : *m) fprintf(stderr, "gpu %9.1f ms %6ld x %s\n", k.second.t * 1e3, k.second.n, k.first.c_str()); } }; static Print p; return (*m)[n]; }
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Clock { const char* n; double t; Clock(const char* n) : n(n), t(stats ? now() : 0) {} ~Clock() { if (stats) { Stat& s = stat(n); s.t += now() - t; s.n++; } } };
inline bool load() {
    void* so = dlopen("libcuda.so.1", RTLD_NOW); if (!so) so = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW); if (!so) return false;
#define GPU_LOAD(n, s, a) cu.n = (int(*) a)dlsym(so, s); if (!cu.n) return false;
    GPU_API(GPU_LOAD)
#undef GPU_LOAD
    int dev; void* ctx; return !cu.cuInit(0) && !cu.cuDeviceGet(&dev, 0) && !cu.cuCtxCreate(&ctx, 4, dev);   // 4: sleep while waiting, leave the cores to the encoder
}
inline bool start() {
    const char* g = getenv("GPU"); stats = getenv("GPU_STATS"); check = getenv("GPU_CHECK");
    if (g && !strcmp(g, "0")) return false;
    if (!load()) { fprintf(stderr, "gpu: no usable NVIDIA card, drawing on the CPU\n"); if (g && *g) _exit(4); return false; }
    static char log[16384]; int opt[] = {5, 6}; void* val[] = {log, (void*)sizeof log};
    if (int e = cu.cuModuleLoadDataEx(&module, gpu_ptx, 2, opt, val)) { fprintf(stderr, "gpu: program rejected (%d)\n%s\n", e, log); _exit(4); }
    if (stackBytes) GPU_CK(cuCtxSetLimit(0, stackBytes));
    GPU_CK(cuMemAllocHost((void**)&ring, RING)); GPU_CK(cuMemAlloc(&ringDev, RING));
    return true;
}
inline bool on() { if (mode < 0) { mode = 0; double t = now(); mode = start(); if (stats) stat("(host) start") = {now() - t, 1}; } return mode == 1; }

// ── contents of a vector block
inline void room(Head* h, size_t n) {
    if (h->devCap >= n && h->dev) return;
    if (h->dev) { GPU_CK(cuCtxSynchronize()); GPU_CK(cuMemFree(h->dev)); h->dev = 0; }
    size_t c = std::max<size_t>(256, n); c = c < 65536 ? c * 2 : (c + c / 8 + 65535) & ~size_t(65535);
    if (cu.cuMemAlloc(&h->dev, c)) { c = n; GPU_CK(cuMemAlloc(&h->dev, c)); }
    h->devCap = c;
}
inline void hostFill(Head* h) { size_t s = h->words * 4; char* p = (char*)(h + 1); for (size_t i = 0; i < h->bytes; i += s) memcpy(p + i, h->fill, s); }
void deviceFill(Head* h);
inline void toHost(Head* h, int next) {
    if (h->state == DEV) { if (stats) GPU_CK(cuCtxSynchronize()); Clock k("(host) download"); GPU_CK(cuMemcpyDtoH(h + 1, h->dev, h->bytes)); }
    else if (h->state == FILL) hostFill(h);
    h->state = next;
}
inline void forWrite(void* p) { Head* h = head(p); if (__builtin_expect(h->state != HOST, 0)) toHost(h, HOST); }
inline void forRead(const void* p) { Head* h = head(p); if (__builtin_expect(h->state > SYNC, 0)) toHost(h, h->state == DEV ? SYNC : HOST); }
inline void discard(void* p) { head(p)->state = HOST; }
inline void hide(const void* p) { head(p)->hidden = 1; }
inline void* valloc(size_t n) { void* p = alloc(n, true); if (n <= 65536) memset(p, 0, n); return p; }   // spare room must not keep the addresses of an earlier array
inline void vfree(void* p) { release(p); }
inline void fill(void* d, size_t n, size_t s, const void* v) {
    Head* h = head(d); h->bytes = n * s;
    unsigned wide = 0; if (s < 4 && 4 % s == 0 && n * s % 4 == 0) { for (size_t i = 0; i < 4; i += s) memcpy((char*)&wide + i, v, s); v = &wide; n = n * s / 4; s = 4; }
    if (mode == 1 && s % 4 == 0 && s <= sizeof h->fill && n * s >= 4096) { memcpy(h->fill, v, s); h->words = int(s / 4); h->state = FILL; return; }
    h->state = HOST; for (size_t i = 0; i < n; i++) memcpy((char*)d + i * s, v, s);
}
inline void copy(void* d, const void* s, size_t n) {
    Head *a = head(d), *b = head(s);
    if (b->state == FILL) { memcpy(a->fill, b->fill, sizeof a->fill); a->words = b->words; a->bytes = n; a->state = FILL; }
    else if (b->state != HOST && n >= 4096) { room(a, n); GPU_CK(cuMemcpyDtoD(a->dev, b->dev, n)); a->bytes = n; a->state = DEV; }
    else { forRead(s); memcpy(d, s, n); a->state = HOST; }
}

// ── one launch
struct Pack {                                               // what travels with this launch
    char* at; Ptr dev; size_t n = 0, cap; const char *stackLo, *stackHi; int dataOffs = -1;
    struct Item { const char* src; size_t len, offs; } todo[4096]; int nt = 0; Head* vecs[1024]; int nv = 0;
    size_t add(const void* src, size_t len) {
        n = (n + 15) & ~size_t(15); size_t o = n; if (n + len > cap || nt == 4096) { fprintf(stderr, "gpu: %s reads too many small blocks, use gpu::vector\n", where); _exit(4); }
        memcpy(at + o, src, len); n += len; todo[nt++] = {(const char*)src, len, o}; return o;
    }
    Ptr big(Head* h) {
        Clock k("(host) compare a large std::vector with its copy: use gpu::vector or gpu::hostOnly");                                      // large plain block: sent again only when it changed
        size_t H = 1469598103934665603ull, *w = (size_t*)(h + 1); for (size_t i = 0; i < h->cap / 8; i++) H = (H ^ w[i]) * 0x9E3779B97F4A7C15ull, H ^= H >> 29;
        if (!h->dev || h->hash != H) { room(h, h->cap); GPU_CK(cuMemcpyHtoD(h->dev, h + 1, h->cap)); h->hash = H; } return h->dev;
    }
    Ptr vec(Head* h, size_t used) {
        if (h->pass == pass_) return h->dev;
        h->pass = pass_; if (nv == 1024) { fprintf(stderr, "gpu: too many vectors in one loop\n"); _exit(4); }
        if (h->state == FILL) { Clock k("(host) fill"); room(h, h->bytes); deviceFill(h); }
        else if (h->state == HOST) {
            Clock k("(host) upload a gpu::vector");
            // `used` is a guess from two neighbouring words, and a pair into the first part of the array looks the same: send the whole block.
            // The guess only limits the search for pointers in a block with much spare room.
            size_t scan = h->cap <= 65536 ? h->cap : used <= 65536 ? used : 0;
            room(h, std::max<size_t>(h->cap, 16)); h->bytes = h->cap; GPU_CK(cuMemcpyHtoD(h->dev, h + 1, h->cap));
            if (scan) {                                     // may hold pointers itself: then it is sent every time and never read back
                std::vector<char> t(scan); memcpy(t.data(), h + 1, scan);
                bool ptr = false; for (size_t i = 0; i + 8 <= scan; i += 8) { uintptr_t* q = (uintptr_t*)(t.data() + i); Ptr d = map(*q, i + 16 <= scan ? q[1] : 0); if (d) { *q = d; ptr = true; } }
                if (ptr) { GPU_CK(cuMemcpyHtoD(h->dev, t.data(), scan)); return h->dev; }
            }
        }
        vecs[nv++] = h; return h->dev;
    }
    Ptr map(uintptr_t a, uintptr_t after) {
        if (a >= uintptr_t(stackLo) && a < uintptr_t(stackHi)) return dev + (a - uintptr_t(stackLo));
        if (Head* h = find(a)) {
            if (h->hidden) return 0;
            uintptr_t d = uintptr_t(h + 1);
            if (h->vec) return vec(h, a == d && after >= a && after <= a + h->cap ? after - a : h->cap) + (a - d);
            if (h->cap > 262144) return big(h) + (a - d);
            if (h->pass != pass_) { h->pass = pass_; h->offs = int(add(h + 1, h->cap)); }
            return dev + h->offs + (a - d);
        }
        if (a >= uintptr_t(&__data_start) && a < uintptr_t(&_end)) {
            if (dataOffs < 0) { dataOffs = 0; dataOffs = int(add(&__data_start, size_t(&_end - &__data_start))); }
            return dev + dataOffs + (a - uintptr_t(&__data_start));
        }
        return 0;
    }
    void words(char* p, size_t len) { for (size_t i = 0; i + 8 <= len; i += 8) { uintptr_t* q = (uintptr_t*)(p + i); uintptr_t a = *q; if (a < 0x100000) continue; if (Ptr d = map(a, i + 16 <= len ? q[1] : 0)) *q = d; } }
};

__attribute__((noinline)) inline void launch(const char* name, size_t threads, void** arg, const size_t* size, int n) {
    static auto* fns = new std::unordered_map<const char*, void*>; void*& fn = (*fns)[name]; where = name;
    if (!fn) GPU_CK(cuModuleGetFunction(&fn, module, name));
    static Pack& P = *new Pack; Clock* k = stats ? new Clock("(host) prepare and upload") : nullptr; pass_++; if (!pass_) pass_ = 1;
    const char* sp = (const char*)(uintptr_t(__builtin_frame_address(0)) & ~uintptr_t(15)); size_t stack = size_t((char*)__libc_stack_end - sp);
    constexpr size_t PART = RING / 4;                       // a launch uses at most a quarter of the ring
    if (stack > PART / 2) { fprintf(stderr, "gpu: %zu bytes of stack, move big arrays to gpu::vector\n", stack); _exit(4); }
    if (ringAt + PART > RING) { GPU_CK(cuCtxSynchronize()); ringAt = 0; }
    P.at = ring + ringAt; P.dev = ringDev + ringAt; P.n = 0; P.cap = PART; P.stackLo = sp; P.stackHi = sp + stack; P.nt = P.nv = 0; P.dataOffs = -1;
    P.add(sp, stack);
    alignas(16) char args[1024]; void* pp[16]; size_t o = 0;
    for (int i = 0; i < n; i++) { o = (o + 15) & ~size_t(15); if (o + size[i] > sizeof args) { fprintf(stderr, "gpu: loop body captures too much by value\n"); _exit(4); } memcpy(args + o, arg[i], size[i]); P.words(args + o, size[i]); pp[i] = args + o; o += size[i]; }
    for (int i = 0; i < P.nt; i++) P.words(P.at + P.todo[i].offs, P.todo[i].len);
    for (int i = 0; i < nvars; i++) {
        Var& v = vars[i]; if (!v.looked) { v.looked = true; size_t s; if (cu.cuModuleGetGlobal(&v.dev, &s, module, v.name)) v.dev = 0; else if (s != v.size) die("GPU_VAR size", int(s), v.name); v.last = new std::vector<char>; }
        if (!v.dev) continue; std::vector<char> b(v.size); memcpy(b.data(), v.host, v.size); int from = P.nt; P.words(b.data(), v.size);
        for (int k = from; k < P.nt; k++) P.words(P.at + P.todo[k].offs, P.todo[k].len);
        if (b != *v.last) { GPU_CK(cuMemcpyHtoD(v.dev, b.data(), v.size)); v.last->swap(b); }
    }
    size_t len = (P.n + 255) & ~size_t(255); { Clock k("(host) send the launch itself"); GPU_CK(cuMemcpyHtoDAsync(P.dev, P.at, P.n, nullptr)); } ringAt += len;
    delete k; double t = 0; if (stats) { GPU_CK(cuCtxSynchronize()); t = now(); }
    constexpr int B = 128; GPU_CK(cuLaunchKernel(fn, unsigned((threads + B - 1) / B), 1, 1, B, 1, 1, 0, nullptr, pp, nullptr));
    for (int i = 0; i < P.nv; i++) P.vecs[i]->state = DEV;
    if (stats) { GPU_CK(cuCtxSynchronize()); Stat& s = stat(name); s.t += now() - t; s.n++; }
    if (check) {
        std::vector<char> back(P.n); GPU_CK(cuMemcpyDtoH(back.data(), P.dev, P.n));
        if (memcmp(back.data(), P.at, P.n)) { size_t i = 0; while (back[i] == P.at[i]) i++; fprintf(stderr, "gpu: %s writes to a plain variable (byte %zu, %s). Only gpu::vector elements come back.\n", name, i, i < stack ? "on the stack" : "on the heap"); _exit(4); }
    }
}
template <class... A> void launchv(const char* name, size_t threads, A... a) { void* p[] = {(void*)&a...}; size_t s[] = {sizeof(a)...}; launch(name, threads, p, s, int(sizeof...(A))); }

struct Queue { Ptr count = 0, items = 0; int cap = 0; };
inline Queue& queue() { static Queue q; if (!q.cap) { q.cap = 2000000; GPU_CK(cuMemAlloc(&q.count, 4)); GPU_CK(cuMemAlloc(&q.items, size_t(q.cap) * 8)); } return q; }
inline void growQueue(int n) { Queue& q = queue(); GPU_CK(cuCtxSynchronize()); GPU_CK(cuMemFree(q.items)); q.cap = n + n / 4; GPU_CK(cuMemAlloc(&q.items, size_t(q.cap) * 8)); }
inline int readInt(Ptr p) { int v; GPU_CK(cuMemcpyDtoH(&v, p, 4)); return v; }
inline void zero(Ptr p, size_t n) { GPU_CK(cuMemsetD32(p, 0, n / 4)); }
// device address of a whole vector block, made valid there and marked as written
inline void* devOf(void* p, size_t n) {
    Head* h = head(p); if (h->state == FILL) { room(h, h->bytes); deviceFill(h); } else if (h->state == HOST) { room(h, n); GPU_CK(cuMemcpyHtoD(h->dev, p, n)); h->bytes = n; }
    h->state = DEV; return (void*)h->dev;
}
struct Reg { Reg(const void* p, size_t n, const char* name) { if (nvars == 256) { fprintf(stderr, "gpu: too many GPU_VAR\n"); _exit(4); } vars[nvars++] = {p, n, name, 0, false, nullptr}; } };
#endif
}  // namespace gpu::host

#ifdef __CUDA__
__global__ static void gpu_fill(unsigned* p, size_t n, const unsigned* v, int words) { size_t i = size_t(__nvvm_read_ptx_sreg_ctaid_x()) * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x(); if (i < n) p[i] = v[i % words]; }
namespace gpu::host {
inline void deviceFill(Head* h) {
    bool same = true; for (int i = 1; i < h->words; i++) same &= h->fill[i] == h->fill[0];
    if (same) { GPU_CK(cuMemsetD32(h->dev, h->fill[0], h->bytes / 4)); return; }
    static Ptr v = 0; static void* fn = nullptr; if (!v) { GPU_CK(cuMemAlloc(&v, sizeof h->fill)); GPU_CK(cuModuleGetFunction(&fn, module, __builtin_get_device_side_mangled_name(gpu_fill))); }
    GPU_CK(cuMemcpyHtoD(v, h->fill, h->words * 4)); size_t n = h->bytes / 4; void* a[] = {&h->dev, &n, &v, &h->words};
    GPU_CK(cuLaunchKernel(fn, unsigned((n + 127) / 128), 1, 1, 128, 1, 1, 0, nullptr, a, nullptr));
}
}
#ifndef __CUDA_ARCH__
// Every heap object must be findable by address.
void* operator new(size_t n) { return gpu::host::alloc(n, false); }
void* operator new[](size_t n) { return gpu::host::alloc(n, false); }
void operator delete(void* p) noexcept { gpu::host::release(p); }
void operator delete[](void* p) noexcept { gpu::host::release(p); }
void operator delete(void* p, size_t) noexcept { gpu::host::release(p); }
void operator delete[](void* p, size_t) noexcept { gpu::host::release(p); }
#endif
#endif
// A global that loop bodies read: GPU_VAR(float, wind) = 0;  or GPU_VAR(gpu::vector<Lamp>, lamps);  Arrays: use std::array.
#if defined(__CUDA_ARCH__)
#define GPU_VAR(T, name) __attribute__((used)) __device__ T name asm("gv_" #name)
#elif defined(__CUDA__)
#define GPU_VAR(T, name) extern T name; static gpu::host::Reg gpu_reg_##name(&name, sizeof(T), "gv_" #name); T name
#else
#define GPU_VAR(T, name) static T name
#endif
