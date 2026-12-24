// gpu.hpp: run a style's own per-pixel C++ on an NVIDIA card. One header, no CUDA toolkit: clang turns the same
// source into PTX, the driver (libcuda.so.1) loads it. See README.md for how to port a style.
//
//   gpu::each(w, h, [&](int x, int y){ ... });   the loop body, one GPU thread per pixel
//   gpu::each(n, [&](int i){ ... });
//   gpu::vector<T>                               std::vector whose contents follow the code to the card and back
//   gpu::raster(...) / gpu::rasterDepth(...)     z-buffer and shadow map from the style's own projected triangles
//   GPU_VAR(T, name);                            a mutable global that loop bodies read
//   GPU_CODE_BEGIN / GPU_CODE_END                around everything a loop body may call
//
// The library knows nothing about materials, light or shape. Those stay in the style.
// Built with a plain C++ compiler, or run with GPU=0, the same source runs on the CPU.
#pragma once
#ifdef __CUDA__
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __global__ __attribute__((global))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#endif
#include <stdlib.h>
#ifdef __CUDA__
#include "gpu_math.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __CUDA__
#define GPU_BOTH_BEGIN _Pragma("clang force_cuda_host_device begin")
#define GPU_BOTH_END _Pragma("clang force_cuda_host_device end")
#define GPU_MATH_BODY
#include "gpu_math.hpp"
#else
#define GPU_BOTH_BEGIN
#define GPU_BOTH_END
#endif
// The unnamed namespace keeps clang from compiling host-only functions (scene building, file reading) for the card.
#define GPU_CODE_BEGIN GPU_BOTH_BEGIN namespace {
#define GPU_CODE_END } GPU_BOTH_END

#include "gpu_host.hpp"

namespace gpu {
GPU_BOTH_BEGIN
// ───────────────────────── vector: contiguous array with one valid side at a time (or both)
// Host access brings the data back when a loop has run over it; a loop sends it up when the host has written it.
// assign(n, v) and vector(n) only note the value, so a cleared frame buffer never crosses the bus.
template <class T> struct vector {
    static_assert(alignof(T) <= 16, "gpu::vector: alignment");
    using value_type = T; using iterator = T*; using const_iterator = const T*;
    T *b = nullptr, *e = nullptr, *c = nullptr;
    constexpr vector() = default;
#ifdef __CUDA_ARCH__
    // The card only ever sees a vector someone else owns.
    T& operator[](size_t i) { return b[i]; }
    const T& operator[](size_t i) const { return b[i]; }
    T* data() { return b; }
    const T* data() const { return b; }
    explicit vector(size_t) {}
    vector(size_t, const T&) {}
    vector(const T*, const T*) {}
    vector(std::initializer_list<T>) {}
    void clear() {}
    void reserve(size_t) {}
    void resize(size_t) {}
    void assign(size_t, const T&) {}
    template <class I> std::enable_if_t<!std::is_integral_v<I>> assign(I, I) {}
    void swap(vector&) {}
    void push_back(const T&) {}
    void pop_back() {}
    template <class... A> T& emplace_back(A&&...) { return *b; }
    template <class I> T* insert(T* at, I, I) { return at; }
#else
    explicit vector(size_t n) { assign(n, T()); }
    vector(size_t n, const T& v) { assign(n, v); }
    vector(const T* f, const T* l) { insert(e, f, l); }
    vector(std::initializer_list<T> l) { insert(e, l.begin(), l.end()); }
    vector(const vector& o) { copy(o); }
    vector(vector&& o) noexcept : b(o.b), e(o.e), c(o.c) { o.b = o.e = o.c = nullptr; }
    vector& operator=(const vector& o) { if (this != &o) copy(o); return *this; }
    vector& operator=(vector&& o) noexcept { swap(o); return *this; }
    vector& operator=(std::initializer_list<T> l) { clear(); insert(e, l.begin(), l.end()); return *this; }
    ~vector() { if (b) host::vfree(b); }
    T& operator[](size_t i) { host::forWrite(b); return b[i]; }
    const T& operator[](size_t i) const { host::forRead(b); return b[i]; }
    T* data() { if (b) host::forWrite(b); return b; }
    const T* data() const { if (b) host::forRead(b); return b; }
    void swap(vector& o) noexcept { std::swap(b, o.b); std::swap(e, o.e); std::swap(c, o.c); }
    void clear() { e = b; if (b) host::discard(b); }
    void reserve(size_t n) {
        if (n <= size_t(c - b)) return;
        T* p = (T*)host::valloc(n * sizeof(T)); size_t k = size();
        if (k) { host::forWrite(b); memcpy((void*)p, (const void*)b, k * sizeof(T)); }
        if (b) host::vfree(b);
        b = p; e = p + k; c = p + n;
    }
    void assign(size_t n, const T& v) {
        T w = v; e = b; if (b) host::discard(b);
        if (n > size_t(c - b)) { if (b) host::vfree(b); b = e = c = nullptr; reserve(n); }
        e = b + n; if (n) host::fill(b, n, sizeof(T), &w);
    }
    template <class I> std::enable_if_t<!std::is_integral_v<I>> assign(I f, I l) { clear(); insert(e, f, l); }
    void resize(size_t n) {
        size_t k = size();
        if (!k) { assign(n, T()); return; }
        if (n > k) { host::forWrite(b); if (n > size_t(c - b)) reserve(std::max(n, 2 * k)); for (size_t i = k; i < n; i++) new (b + i) T(); }
        e = b + n;
    }
    void push_back(const T& v) { T w = v; if (e == c) grow(1); else host::forWrite(b); new (e++) T(w); }
    template <class... A> T& emplace_back(A&&... a) { push_back(T(std::forward<A>(a)...)); return e[-1]; }
    void pop_back() { host::forWrite(b); e--; }
    template <class I> T* insert(T* at, I f, I l) {
        size_t k = size_t(at - b), n = size_t(std::distance(f, l)); if (!n) return at;
        if (n > size_t(c - e)) grow(n); else host::forWrite(b);
        memmove((void*)(b + k + n), (const void*)(b + k), (size() - k) * sizeof(T)); e += n;
        for (T* p = b + k; f != l; ++f) *p++ = *f;
        return b + k;
    }
    void grow(size_t n) { reserve(std::max(size() + n, std::max<size_t>(16, 2 * size()))); host::forWrite(b); }
    void copy(const vector& o) {
        size_t n = o.size(); clear(); if (n > size_t(c - b)) reserve(n); e = b + n;
        if (n) host::copy(b, o.b, n * sizeof(T));
    }
#endif
    constexpr size_t size() const { return size_t(e - b); }
    constexpr size_t capacity() const { return size_t(c - b); }
    constexpr bool empty() const { return e == b; }
    T* begin() { return data(); }
    T* end() { return data() + size(); }
    const T* begin() const { return data(); }
    const T* end() const { return data() + size(); }
    T& front() { return (*this)[0]; }
    T& back() { return (*this)[size() - 1]; }
    const T& front() const { return (*this)[0]; }
    const T& back() const { return (*this)[size() - 1]; }
};
// The finished frame into plain memory.
template <class T> void copyOut(const vector<T>& v, void* to) {
#ifndef __CUDA_ARCH__
    memcpy(to, v.data(), v.size() * sizeof(T));
#endif
}
GPU_BOTH_END
// Stack for each card thread. Only a recursive loop body (a ray tracer) needs this; call it before the first loop.
// Costs bytes x about 25,000 threads of card memory in every process.
inline void stack(size_t bytes) { host::stackBytes = bytes; }
// A std::vector that loop bodies never read, but whose address sits on the stack (the output frame).
template <class T> void hostOnly(const std::vector<T>& v) { if (v.data()) host::hide(v.data()); }

// ───────────────────────── loops
#ifdef __CUDA__
GPU_D int threadId() { return __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x(); }
template <class F> __global__ void each1(F f, int n) { int i = threadId(); if (i < n) f(i); }
template <class F> __global__ void each2(F f, int w, int h) { int i = threadId(); if (i < w * h) f(i % w, i / w); }
#endif
GPU_BOTH_BEGIN
template <class F> void each(int n, const F& f) {
#ifdef __CUDA__
    if (host::on()) { if (n > 0) host::launchv(__builtin_get_device_side_mangled_name(each1<F>), n, f, n); return; }
#endif
    for (int i = 0; i < n; i++) f(i);
}
template <class F> void each(int w, int h, const F& f) {
#ifdef __CUDA__
    if (host::on()) { if (w > 0 && h > 0) host::launchv(__builtin_get_device_side_mangled_name(each2<F>), size_t(w) * h, f, w, h); return; }
#endif
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) f(x, y);
}

// ───────────────────────── triangles
// The style projects its vertices (x, y in pixels, z = depth key, larger is nearer) and says which triangles count.
struct P3 { float x, y, z; };
struct Rule {
    float centre = 0;           // sample position inside a pixel: 0 or .5, as in the style's own loop
    float eps = 3e-5f;          // how far outside an edge still counts
    float det = 1e-12f;         // smaller double areas are dropped
    int step = 0;               // 0: weights are computed per pixel. For a style that walks a row with "u += du": how many pixels until
                                // it computes them afresh, or gpu::ROW for once per row. The rounding of that walk decides which of two
                                // coplanar surfaces shows, so the picture only matches if the walk is the same.
};
constexpr int ROW = 1 << 30;
struct Edges {                  // u, v: weights of corners b and c, linear on screen
    P3 a; float ux, uy, vx, vy, zu, zv, jx, gx, d; int x0; bool ok;
    Edges(P3 a, P3 b, P3 c, const Rule& R) : a(a) {
        float gy = b.y - a.y, jy = c.y - a.y; gx = b.x - a.x; jx = c.x - a.x; d = gx * jy - gy * jx; ok = __builtin_fabsf(d) >= R.det;
        float i = 1 / d; uy = -jx * i; vy = gx * i; zu = b.z - a.z; zv = c.z - a.z;
        if (R.step) { ux = jy / d; vx = -gy / d; } else { ux = jy * i; vx = -gy * i; }
        float l = std::min(a.x, std::min(b.x, c.x)); x0 = l > 0 ? R.centre > 0 ? int(l + R.centre) : int(__builtin_ceilf(l)) : 0;
    }
    void at(float x, float y, float& u, float& v) const { x -= a.x; y -= a.y; u = x * ux + y * uy; v = x * vx + y * vy; }
    float z(float u, float v) const { return a.z + u * zu + v * zv; }
};
// u after "u += d" n times, to the last bit. While u stays between two powers of two every step adds the same amount, so whole runs
// are taken at once. Each run starts with a real step inside its range: it settles the case where d falls exactly between two floats.
inline float skip(float u, float d, int n) {
    while (n > 0) {
        const float p = u; u += d; if (--n < 4 || ((__builtin_bit_cast(int, p) ^ __builtin_bit_cast(int, u)) & 0xff800000)) continue;
        float w = u + d, s = w - u, r = __builtin_fabsf(s), m = __builtin_fabsf(u); if (r == 0) return u;
        float lo = __builtin_bit_cast(float, __builtin_bit_cast(int, m) & 0x7f800000), room = (u > 0) == (s > 0) ? lo - (m - lo) : m - lo;
        int k = std::min(int(std::min(room / r, 1e6f)) - 2, n); if (k > 1) { u += float(k) * s; n -= k; }
    }
    return u;
}
struct Walk {                   // the weights along one row, from pixel x on
    const Edges& E; const Rule& R; int x, y; float u, v;
    Walk(const Edges& E, const Rule& R, int to, int y) : E(E), R(R), x(to), y(y) {
        if (R.step) { x = std::min(to, std::max(E.x0, to / R.step * R.step)); fresh(); u = skip(u, E.ux, to - x); v = skip(v, E.vx, to - x); x = to; } else fresh();
    }
    void fresh() {
        if (!R.step) { E.at(x + R.centre, y + R.centre, u, v); return; }
        float X = x + R.centre - E.a.x, Y = y + R.centre - E.a.y; u = X * E.ux - Y * E.jx / E.d; v = X * E.vx + Y * E.gx / E.d;
    }
    void next() { x++; if (!R.step || x % R.step == 0) fresh(); else { u += E.ux; v += E.vx; } }
};
GPU_BOTH_END
#ifdef __CUDA__
namespace rs {
constexpr int TS = 64;
struct Box { int l, r, t, d; };
GPU_D bool box(P3 a, P3 b, P3 c, int w, int h, float o, Box& q) {
    float x0 = std::min(a.x, std::min(b.x, c.x)) - o, x1 = std::max(a.x, std::max(b.x, c.x)) - o, y0 = std::min(a.y, std::min(b.y, c.y)) - o, y1 = std::max(a.y, std::max(b.y, c.y)) - o;
    if (!(x1 >= 0 && y1 >= 0 && x0 <= w - 1 && y0 <= h - 1)) return false;
    q.l = int(__builtin_ceilf(std::max(x0, 0.f))); q.r = int(__builtin_floorf(std::min(x1, float(w - 1))));
    q.t = int(__builtin_ceilf(std::max(y0, 0.f))); q.d = int(__builtin_floorf(std::min(y1, float(h - 1))));
    return q.l <= q.r && q.t <= q.d;
}
// floats of either sign as unsigned keys that sort the same way; 0 stays free for "nothing here"
GPU_D unsigned key(float z) { int i = __builtin_bit_cast(int, z); return i < 0 ? unsigned(~i) : unsigned(i) | 0x80000000u; }
template <bool ID> GPU_D void plot(void* out, const Edges& E, const Rule& R, int x, int y, int w, unsigned id, float u, float v) {
    if (u < -R.eps || v < -R.eps || u + v > 1 + R.eps) return;
    unsigned k = key(E.z(u, v)); size_t i = size_t(y) * w + x;
    if constexpr (ID) {         // equal depth: the first triangle wins, as in a CPU loop with ">"
        unsigned long long n = (unsigned long long)k << 32 | unsigned(~id), *q = (unsigned long long*)out + i; if (*q < n) __nvvm_atom_max_gen_ull(q, n);
    } else { unsigned* q = (unsigned*)out + i; if (*q < k) __nvvm_atom_max_gen_ui(q, k); }
}
// one thread per triangle: small ones are filled here, large ones are cut into tiles
template <bool ID, class G> __global__ void tris(G g, int n, int w, int h, Rule R, void* out, int* nq, unsigned* q, int cap) {
    int id = threadId(); if (id >= n) return;
    P3 a, b, c; if (!g(id, a, b, c)) return;
    Edges E(a, b, c, R); Box B; if (!E.ok || !box(a, b, c, w, h, R.centre, B)) return;
    if ((B.r - B.l + 1) * (B.d - B.t + 1) <= 512) { for (int y = B.t; y <= B.d; y++) for (Walk k(E, R, B.l, y); k.x <= B.r; k.next()) plot<ID>(out, E, R, k.x, y, w, id, k.u, k.v); return; }
    const float far = 2 * R.eps + (R.step ? 5e-4f : 1e-5f);      // walked weights drift a little
    for (int ty = B.t / TS; ty <= B.d / TS; ty++) for (int tx = B.l / TS; tx <= B.r / TS; tx++) {
        float mu = -1e30f, mv = -1e30f, ms = 1e30f;
        for (int k = 0; k < 4; k++) { float u, v; E.at(tx * TS + (k & 1) * (TS - 1) + R.centre, ty * TS + (k >> 1) * (TS - 1) + R.centre, u, v); mu = std::max(mu, u); mv = std::max(mv, v); ms = std::min(ms, u + v); }
        if (mu < -far || mv < -far || ms > 1 + far) continue;
        int k = __nvvm_atom_add_gen_i(nq, 1); if (k < cap) { q[k * 2] = id; q[k * 2 + 1] = unsigned(ty) << 16 | unsigned(tx); }
    }
}
// one thread per tile row
template <bool ID, class G> __global__ void tiles(G g, int nq, int w, int h, Rule R, void* out, const unsigned* q) {
    int i = threadId(), k = i / TS, y = i % TS; if (k >= nq) return;
    unsigned id = q[k * 2], t = q[k * 2 + 1]; P3 a, b, c; g(id, a, b, c); Edges E(a, b, c, R); Box B; if (!box(a, b, c, w, h, R.centre, B)) return;
    y += int(t >> 16) * TS; int x0 = int(t & 65535) * TS; if (y < B.t || y > B.d) return;
    for (Walk k(E, R, std::max(x0, B.l), y); k.x <= std::min(x0 + TS - 1, B.r); k.next()) plot<ID>(out, E, R, k.x, y, w, id, k.u, k.v);
}
}  // namespace rs
#endif
GPU_BOTH_BEGIN
template <class G, class P> void rasterCpu(int w, int h, int n, const G& get, Rule R, const P& hit) {
    for (int id = 0; id < n; id++) {
        P3 a{}, b{}, c{}; if (!get(id, a, b, c)) continue;
        Edges E(a, b, c, R); if (!E.ok) continue;
        float o = R.centre, x0 = std::min({a.x, b.x, c.x}) - o, x1 = std::max({a.x, b.x, c.x}) - o, y0 = std::min({a.y, b.y, c.y}) - o, y1 = std::max({a.y, b.y, c.y}) - o;
        if (!(x1 >= 0 && y1 >= 0 && x0 <= w - 1 && y0 <= h - 1)) continue;
        int l = int(ceilf(std::max(x0, 0.f))), r = int(floorf(std::min(x1, float(w - 1)))), t = int(ceilf(std::max(y0, 0.f))), d = int(floorf(std::min(y1, float(h - 1))));
        for (int y = t; y <= d; y++) for (Walk k(E, R, l, y); k.x <= r; k.next()) { float u = k.u, v = k.v; if (u < -R.eps || v < -R.eps || u + v > 1 + R.eps) continue; hit(k.x, y, id, E.z(u, v), u, v); }
    }
}
#ifdef __CUDA__
template <bool ID, class G> void rasterRun(int w, int h, int n, const G& g, Rule R, void* devOut) {
    if (n <= 0) return;
    host::Queue& Q = host::queue();
    for (;;) {
        host::zero(Q.count, 4);
        host::launchv(__builtin_get_device_side_mangled_name(rs::tris<ID, G>), n, g, n, w, h, R, devOut, (int*)Q.count, (unsigned*)Q.items, Q.cap);
        int m = host::readInt(Q.count);
        if (m > Q.cap) { host::growQueue(m); continue; }       // painting twice is harmless
        if (m) host::launchv(__builtin_get_device_side_mangled_name(rs::tiles<ID, G>), size_t(m) * rs::TS, g, m, w, h, R, devOut, (const unsigned*)Q.items);
        return;
    }
}
#endif
// Depth and triangle number per pixel. get(int tri, P3& a, P3& b, P3& c) -> bool: false drops the triangle.
// put(int x, int y, int tri, float z, float u, float v) stores a covered pixel in the style's own struct.
template <class G, class P> void raster(int w, int h, int n, const G& get, const P& put, Rule R = {}) {
#ifdef __CUDA__
    if (host::on()) {
        vector<unsigned long long> vis(size_t(w) * h);
        rasterRun<true>(w, h, n, get, R, host::devOf(vis.b, vis.size() * 8));
        each(w, h, [&](int x, int y) {
            unsigned long long q = vis[size_t(y) * w + x]; if (!q) return;
            int id = int(~unsigned(q)); P3 a{}, b{}, c{}; get(id, a, b, c); Edges E(a, b, c, R); Walk k(E, R, x, y);
            put(x, y, id, E.z(k.u, k.v), k.u, k.v);
        });
        return;
    }
#endif
    std::vector<float> best(size_t(w) * h, -INFINITY);
    rasterCpu(w, h, n, get, R, [&](int x, int y, int id, float z, float u, float v) { float& q = best[size_t(y) * w + x]; if (z > q) { q = z; put(x, y, id, z, u, v); } });
}
// Nearest depth only (shadow maps). Untouched pixels get `clear`.
template <class G> void rasterDepth(int w, int h, int n, const G& get, vector<float>& out, float clear, Rule R = {}) {
    R.step = 0;                 // only the depth is kept, so it does not matter which of two coplanar triangles gave it
#ifdef __CUDA__
    if (host::on()) {
        out.assign(size_t(w) * h, 0.f);
        rasterRun<false>(w, h, n, get, R, host::devOf(out.b, out.size() * 4));
        each(w * h, [&](int i) { unsigned k = __builtin_bit_cast(unsigned, out[i]); out[i] = !k ? clear : k & 0x80000000u ? __builtin_bit_cast(float, k & 0x7fffffffu) : __builtin_bit_cast(float, ~k); });
        return;
    }
#endif
    out.assign(size_t(w) * h, clear);
    rasterCpu(w, h, n, get, R, [&](int x, int y, int, float z, float, float) { float& q = out[size_t(y) * w + x]; q = std::max(q, z); });
}
GPU_BOTH_END
}  // namespace gpu
