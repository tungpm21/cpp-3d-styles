// Runs every feature on the card and on the CPU and compares. ./test; GPU=0 ./test
#include "gpu.hpp"
#include <cstdio>
#include <memory>
GPU_CODE_BEGIN
namespace {
struct V3 { float x, y, z; };
struct Lamp { V3 at; float power; };
struct Tex { int w, h; std::vector<unsigned char> px; };
struct Face { int a, b, c, m; };
GPU_VAR(float, wind) = 2;
GPU_VAR(gpu::vector<Lamp>, lamps);
static constexpr float TAB[4] = {.1f, .2f, .3f, .4f};
struct Scene {
    std::vector<Tex> tex; gpu::vector<V3> v; gpu::vector<Face> f; std::function<float(float)> host; int w = 640, h = 360;
    float shade(float x, float y, int m) const {
        auto wave = [&](float k) { return sinf(x * k) * cosf(y * k) + powf(fabsf(x * .01f) + .1f, 2.2f); };
        const Tex& t = tex[size_t(m) % tex.size()]; float a = t.px[size_t(int(y) % t.h * t.w + int(x) % t.w)] / 255.f;
        for (const Lamp& l : lamps) a += l.power * expf(-(l.at.x - x) * (l.at.x - x) * 1e-4f);
        return a + wave(.03f) * wind + TAB[m & 3] + std::sqrt(x) + std::exp(-y * .01f) + atan2f(y - 50, x - 90);
    }
};
int bad = 0;
void same(const char* what, const gpu::vector<float>& a, const std::vector<float>& b, float tol) {
    double worst = 0; size_t n = 0, at = 0; for (size_t i = 0; i < b.size(); i++) { double d = fabs(double(a[i]) - b[i]); if (!(d <= tol)) n++; if (d > worst) worst = d, at = i; }
    printf("%-12s worst %.2e at %zu, %zu of %zu over %g%s\n", what, worst, at, n, b.size(), tol, n > b.size() / 5000 ? "  FAIL" : ""); if (n > b.size() / 5000 || a.size() != b.size()) bad++;
}
template <class F> std::vector<float> cpu(int w, int h, F f) { std::vector<float> o(size_t(w) * h); for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) o[size_t(y) * w + x] = f(x, y); return o; }
int run() {
    Scene s; for (int k = 0; k < 3; k++) { Tex t{32, 16, {}}; for (int i = 0; i < 512; i++) t.px.push_back((unsigned char)(i * (k + 3))); s.tex.push_back(t); }
    lamps.push_back({{100, 0, 0}, 1}); lamps.push_back({{400, 0, 0}, .5f}); wind = 1.5f;
    unsigned r = 7; auto rnd = [&] { r = r * 1664525u + 1013904223u; return (r >> 8) / float(1 << 24); };
    for (int i = 0; i < 25000; i++) { float X = rnd() * 760 - 60, Y = rnd() * 460 - 50, big = i % 500 ? 12 : 500; int n = int(s.v.size()); for (int k = 0; k < 3; k++) s.v.push_back({X + rnd() * big, Y + rnd() * big, rnd() * 2 - 1}); s.f.push_back({n, n + 1, n + 2, i}); }
    int w = s.w, h = s.h; size_t N = size_t(w) * h;
    {   // gpu::skip against the plain loop: every bit has to agree
        const int M = 200000; std::vector<float> want(M); gpu::vector<float> U(M), D(M), got(M); gpu::vector<int> T(M);
        for (int i = 0; i < M; i++) { U[i] = (rnd() * 2 - 1) * (i % 3 ? 1.f : 40.f); D[i] = i % 11 ? (rnd() * 2 - 1) * powf(2.f, -float(i % 26)) : ldexpf(float(i % 7) + .5f, -24 - i % 3); T[i] = int(rnd() * 2000);
            volatile float u = U[i]; for (int k = 0; k < T[i]; k++) u = u + D[i]; want[i] = u; }
        gpu::each(M, [&](int i) { got[i] = gpu::skip(U[i], D[i], T[i]); }); same("skip", got, want, 0);
    }
    for (int n : {3000, 60000}) {   // a pointer pair into the first part of an array is met before the array: all of it has to travel
        gpu::vector<float> a; for (int i = 0; i < n; i++) a.push_back(rnd() + 1);
        struct Part { const float *from, *to; } part{a.data(), a.data() + n / 10}; gpu::vector<float> got(n); std::vector<float> want(n); const auto& A = a;
        for (int i = 0; i < n; i++) want[i] = A[i] + part.from[i % (n / 10)];
        gpu::each(n, [&, part](int i) { got[i] = a[i] + part.from[i % int(part.to - part.from)]; }); same("part first", got, want, 0);
    }
    {   // spare room that still holds the addresses of an earlier array: the results have to come back all the same
        gpu::vector<float> x(64, 1.f); { gpu::vector<const float*> old; for (int i = 0; i < 512; i++) old.push_back(x.data()); }
        gpu::vector<float> a; a.reserve(1024); for (int i = 0; i < 100; i++) a.push_back(float(i));
        gpu::each(100, [&](int i) { a[i] = a[i] * 2 + 1; });
        std::vector<float> want; for (int i = 0; i < 100; i++) want.push_back(float(i) * 2 + 1); same("spare room", a, want, 0);
    }
    {   // a few pointers in an array with much spare room
        gpu::vector<float> x(64, 3.f), got(8); gpu::vector<const float*> few; few.reserve(20000); for (int i = 0; i < 8; i++) few.push_back(x.data() + i);
        gpu::each(8, [&](int i) { got[i] = *few[i] + i; }); std::vector<float> want; for (int i = 0; i < 8; i++) want.push_back(3.f + i); same("few pointers", got, want, 0);
    }
    // frame number two reuses every buffer
    for (int pass = 0; pass < 2; pass++) {
        wind += pass; gpu::vector<float> o(N, 1.f), p; auto shade = [&](int x, int y) { return s.shade(x, y, x / 9 + y) + pass; };
        gpu::each(w, h, [&](int x, int y) { if (x == 5) return; o[size_t(y) * w + x] = shade(x, y); });
        same("shade", o, cpu(w, h, [&](int x, int y) { return x == 5 ? 1.f : shade(x, y); }), 2e-4f);
        p = o; o[3] = 9; gpu::each(int(N), [&](int i) { p[i] = p[i] * 2 + (i == 3 ? o[i] : 0); });
        std::vector<float> q(N); for (size_t i = 0; i < N; i++) { const auto& c = o; q[i] = (i == 3 ? shade(3, 0) : c[i]) * 2 + (i == 3 ? 9 : 0); } same("copy", p, q, 4e-4f);
        struct Hit { float z, u, v; int id; }; gpu::vector<Hit> hit(N, Hit{-1e9f, 0, 0, -1});
        auto get = [&](int i, gpu::P3& a, gpu::P3& b, gpu::P3& c) { const Face& f = s.f[i]; if (f.m % 7 == 3) return false; auto P = [&](int k) { const V3& v = s.v[k]; return gpu::P3{v.x + pass, v.y, v.z}; }; a = P(f.a); b = P(f.b); c = P(f.c); return true; };
        gpu::raster(w, h, int(s.f.size()), get, [&](int x, int y, int id, float z, float u, float v) { hit[size_t(y) * w + x] = {z, u, v, id}; });
        std::vector<float> best(N, -1e9f), ids(N, -1.f); gpu::rasterCpu(w, h, int(s.f.size()), get, {}, [&](int x, int y, int id, float z, float, float) { size_t i = size_t(y) * w + x; if (z > best[i]) best[i] = z, ids[i] = id; });
        gpu::vector<float> z(N), id(N); gpu::each(w, h, [&](int x, int y) { size_t i = size_t(y) * w + x; z[i] = hit[i].z; id[i] = hit[i].id; }); same("raster z", z, best, 1e-5f); same("raster id", id, ids, 0);
        gpu::vector<float> sh; gpu::rasterDepth(w, h, int(s.f.size()), get, sh, -1e9f); same("depth", sh, best, 1e-5f);
        for (int step : {gpu::ROW, 64}) {   // two coplanar sheets: only the rounding of the walk decides, so follow the style's own loop
            gpu::Rule R{.5f, 2e-6f, 1e-7f, step}; const int M = 400;
            auto flat = [&](int i, gpu::P3& a, gpu::P3& b, gpu::P3& c) { float X = i / 2 % 20 * 31.3f - 7.7f, Y = i / 2 / 20 * 37.1f + 3.3f; auto P = [&](float x, float y) { return gpu::P3{x, y, .3f + x * .00037f + y * .00053f}; };
                a = P(X, Y); b = P(X + 90 + i % 2 * 31, Y + 11); c = P(X + 17, Y + 70 + i % 2 * 23); return true; };
            gpu::vector<float> got(N, -1.f); gpu::raster(w, h, M, flat, [&](int x, int y, int id, float, float, float) { got[size_t(y) * w + x] = id; }, R);
            std::vector<float> bz(N, -1e9f), want(N, -1.f);
            for (int i = 0; i < M; i++) { gpu::P3 p, q, r; flat(i, p, q, r); float ex = q.x - p.x, ey = q.y - p.y, fx = r.x - p.x, fy = r.y - p.y, det = ex * fy - ey * fx, du = fy / det, dv = -ey / det;
                int x0 = std::max(0, int(std::min({p.x, q.x, r.x}) + .5f)), x1 = std::min(w, int(std::max({p.x, q.x, r.x}) + .5f)), y0 = std::max(0, int(std::min({p.y, q.y, r.y}) + .5f)), y1 = std::min(h, int(std::max({p.y, q.y, r.y}) + .5f));
                for (int y = y0; y < y1; y++) { float u = 0, v = 0; for (int x = x0; x < x1; x++, u += du, v += dv) {
                    if (x == x0 || x % step == 0) { u = (x + .5f - p.x) * du - (y + .5f - p.y) * fx / det; v = (x + .5f - p.x) * dv + (y + .5f - p.y) * ex / det; }
                    if (u < -2e-6f || v < -2e-6f || u + v > 1.000002f) continue; float z = p.z + (q.z - p.z) * u + (r.z - p.z) * v; size_t l = size_t(y) * w + x; if (z > bz[l]) bz[l] = z, want[l] = i; } } }
            size_t off = 0; for (size_t i = 0; i < N; i++) { const auto& c = got; off += c[i] != want[i]; }
            // the compiler may fuse this reference loop its own way, which moves about 5 % of the pixels; without `step` half of them move
            if (off > N / 10) { printf("coplanar walk %d: %zu of %zu pixels differ\n", step, off, N); bad++; } else if (getenv("GPU_TEST_LOG")) printf("coplanar walk %d: %zu of %zu differ\n", step, off, N);
        }
    }
    printf("%s, %s\n", gpu::host::on() ? "card" : "cpu", bad ? "FAIL" : "all pass"); return bad != 0;
}
}
GPU_CODE_END
int main() { return run(); }
