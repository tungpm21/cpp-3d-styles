// gpu_math.hpp: float maths for the card. Included twice by gpu.hpp: declarations before <cmath>, bodies after it.
// clang lets <cmath>'s own constexpr functions give way to these only when they come from a system header.
#pragma clang system_header
#ifndef GPU_MATH_BODY
// These must be seen before <cmath>, or the host versions are taken for both sides.
namespace std {
__device__ float exp(float); __device__ float log(float); __device__ float pow(float, float);
__device__ float sin(float); __device__ float cos(float); __device__ float tan(float); __device__ float tanh(float);
__device__ float atan2(float, float); __device__ float atan(float); __device__ float acos(float); __device__ float asin(float);
__device__ float exp2(float); __device__ float log2(float); __device__ float fmod(float, float);
}
#else
// ───────────────────────── float maths on the card (a few ulp; the CPU keeps using libm)
#define GPU_D static __device__ __attribute__((always_inline)) inline
namespace gpu::dm {
GPU_D float fma_(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
GPU_D float bits(int i) { return __builtin_bit_cast(float, i); }
GPU_D int ibits(float f) { return __builtin_bit_cast(int, f); }
// reduce to [-pi/4, pi/4]; q is the quadrant
GPU_D float red(float x, int& q) {
    float k = __builtin_floorf(fma_(x, .636619772f, .5f)); q = int(k);
    x = fma_(-k, 1.57079601e+00f, x); x = fma_(-k, 3.13916473e-07f, x); return fma_(-k, 5.39030253e-15f, x);
}
GPU_D float ksin(float x) { float z = x * x; return fma_(fma_(fma_(-1.95152959e-4f, z, 8.33216087e-3f), z, -1.66666546e-1f) * z, x, x); }
GPU_D float kcos(float x) { float z = x * x; return fma_(fma_(fma_(2.44331571e-5f, z, -1.38873162e-3f), z, 4.16666456e-2f) * z, z, fma_(-.5f, z, 1.f)); }
GPU_D float sin_(float x) { int q; x = red(x, q); float r = (q & 1) ? kcos(x) : ksin(x); return (q & 2) ? -r : r; }
GPU_D float cos_(float x) { int q; x = red(x, q); float r = (q & 1) ? ksin(x) : kcos(x); return ((q + 1) & 2) ? -r : r; }
GPU_D float exp_(float x) {
    if (x > 88.722f) return __builtin_inff();
    if (x < -87.33f) return 0.f;
    float k = __builtin_floorf(fma_(x, 1.44269504f, .5f)), r = fma_(-k, 1.42860677e-6f, fma_(-k, .693145752f, x));
    float p = fma_(1.98756923e-4f, r, 1.39304355e-3f); p = fma_(p, r, 8.33336100e-3f); p = fma_(p, r, 4.16664466e-2f);
    p = fma_(p, r, .166666672f); p = fma_(p, r, .5f); p = fma_(p, r, 1.f); p = fma_(p, r, 1.f);
    int i = int(k), a = i >> 1; return p * bits((a + 127) << 23) * bits((i - a + 127) << 23);
}
// log(x) as hi + lo, so that pow keeps its accuracy
GPU_D float logs(float x, float& lo) {
    int i = ibits(x), e = (i - 0x3f3504f3) >> 23; float m = bits(i - (e << 23)), f = m - 1, s = f / (2 + f), z = s * s, k = float(e);
    float R = z * fma_(fma_(fma_(.24279078841f, z, .28498786688f), z, .40000972152f), z, .66666662693f), h = .5f * f * f;
    float a = k * .69313812256f, hi = a + f; float err = f - (hi - a);
    lo = err + (k * 9.0580006145e-6f + s * (h + R) - h); return hi;
}
GPU_D float log_(float x) { if (!(x > 0)) return x == 0 ? -__builtin_inff() : __builtin_nanf(""); if (x == __builtin_inff()) return x; float l, h = logs(x, l); return h + l; }
GPU_D float pow_(float x, float y) {
    if (y == 0 || x == 1) return 1;
    float s = 1, a = __builtin_fabsf(x);
    if (x < 0) { float t = __builtin_truncf(y); if (t != y) return __builtin_nanf(""); if (int(t) & 1) s = -1; }
    if (a == 0) return y > 0 ? 0 : __builtin_inff();
    float l, q = logs(a, l), h = q + l; l -= h - q; float p = y * h, e = fma_(y, h, -p) + y * l;
    float r = exp_(p); return s * (r == 0 || r == __builtin_inff() ? r : fma_(r, e, r));
}
GPU_D float atan_(float x) {
    float a = __builtin_fabsf(x), t = a > 1 ? 1 / a : a, z = t * t;
    float p = fma_(.00282363896f, z, -.0159569028f); p = fma_(p, z, .0425049886f); p = fma_(p, z, -.0748900920f); p = fma_(p, z, .106347933f);
    p = fma_(p, z, -.142027363f); p = fma_(p, z, .199926957f); p = fma_(p, z, -.333331018f);
    float r = fma_(p * z, t, t); if (a > 1) r = 1.57079633f - r; return __builtin_copysignf(r, x);
}
GPU_D float atan2_(float y, float x) {
    if (x == 0 && y == 0) return __builtin_copysignf(__builtin_signbitf(x) ? 3.14159265f : 0.f, y);
    float ax = __builtin_fabsf(x), ay = __builtin_fabsf(y), r = ay > ax ? 1.57079633f - atan_(ax / ay) : atan_(ay / ax);
    if (x < 0) r = 3.14159265f - r; return __builtin_copysignf(r, y);
}
GPU_D float asin_(float x) {
    float a = __builtin_fabsf(x), z = a > .5f ? .5f * (1 - a) : a * a, s = a > .5f ? __nvvm_sqrt_rn_f(z) : a;
    float p = fma_(4.2163199048e-2f, z, 2.4181311049e-2f); p = fma_(p, z, 4.5470025998e-2f); p = fma_(p, z, 7.4953002686e-2f); p = fma_(p, z, 1.6666752422e-1f);
    float r = fma_(p * z, s, s); if (a > .5f) r = 1.57079633f - 2 * r; return __builtin_copysignf(r, x);
}
GPU_D float tanh_(float x) { float a = __builtin_fabsf(x); if (a > 9) return __builtin_copysignf(1.f, x); if (a < .02f) return x - x * x * x * (1 / 3.f); float e = exp_(2 * a); return __builtin_copysignf((e - 1) / (e + 1), x); }
GPU_D float round_(float x) { float t = __builtin_truncf(x); return __builtin_fabsf(x - t) >= .5f ? t + __builtin_copysignf(1.f, x) : t; }
GPU_D float fmod_(float x, float y) { float ax = __builtin_fabsf(x), ay = __builtin_fabsf(y), r = fma_(-__builtin_truncf(ax / ay), ay, ax); if (r < 0) r += ay; if (r >= ay) r -= ay; return __builtin_copysignf(r, x); }
}
GPU_D float sinf(float x) { return gpu::dm::sin_(x); }
GPU_D float cosf(float x) { return gpu::dm::cos_(x); }
GPU_D float tanf(float x) { return gpu::dm::sin_(x) / gpu::dm::cos_(x); }
GPU_D float expf(float x) { return gpu::dm::exp_(x); }
GPU_D float exp2f(float x) { return gpu::dm::pow_(2.f, x); }
GPU_D float logf(float x) { return gpu::dm::log_(x); }
GPU_D float log2f(float x) { return gpu::dm::log_(x) * 1.44269504f; }
GPU_D float log10f(float x) { return gpu::dm::log_(x) * .434294482f; }
GPU_D float powf(float x, float y) { return gpu::dm::pow_(x, y); }
GPU_D float atanf(float x) { return gpu::dm::atan_(x); }
GPU_D float atan2f(float y, float x) { return gpu::dm::atan2_(y, x); }
GPU_D float asinf(float x) { return gpu::dm::asin_(x); }
GPU_D float acosf(float x) { return 1.57079633f - gpu::dm::asin_(x); }
GPU_D float tanhf(float x) { return gpu::dm::tanh_(x); }
GPU_D float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }
GPU_D float cbrtf(float x) { return __builtin_copysignf(gpu::dm::pow_(__builtin_fabsf(x), 1 / 3.f), x); }
GPU_D float hypotf(float x, float y) { return __nvvm_sqrt_rn_f(x * x + y * y); }
GPU_D float floorf(float x) { return __builtin_floorf(x); }
GPU_D float ceilf(float x) { return __builtin_ceilf(x); }
GPU_D float truncf(float x) { return __builtin_truncf(x); }
GPU_D float roundf(float x) { return gpu::dm::round_(x); }
GPU_D long lroundf(float x) { return long(gpu::dm::round_(x)); }
GPU_D float nearbyintf(float x) { return __builtin_nearbyintf(x); }
GPU_D float rintf(float x) { return __builtin_nearbyintf(x); }
GPU_D float fabsf(float x) { return __builtin_fabsf(x); }
GPU_D float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
GPU_D float fminf(float x, float y) { return __builtin_fminf(x, y); }
GPU_D float fmaxf(float x, float y) { return __builtin_fmaxf(x, y); }
GPU_D float fmaf(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
GPU_D float fmodf(float x, float y) { return gpu::dm::fmod_(x, y); }
// double calls slip into styles by accident (sin(x) without the f). They run in float on the card.
GPU_D double sqrt(double x) { return __nvvm_sqrt_rn_d(x); }
GPU_D double floor(double x) { return __builtin_floor(x); }
GPU_D double fabs(double x) { return __builtin_fabs(x); }
GPU_D double sin(double x) { return sinf(float(x)); }
GPU_D double cos(double x) { return cosf(float(x)); }
GPU_D double exp(double x) { return expf(float(x)); }
GPU_D double pow(double x, double y) { return powf(float(x), float(y)); }
namespace std {
__device__ inline float exp(float x) { return expf(x); }
__device__ inline float log(float x) { return logf(x); }
__device__ inline float pow(float x, float y) { return powf(x, y); }
__device__ inline float sin(float x) { return sinf(x); }
__device__ inline float cos(float x) { return cosf(x); }
__device__ inline float tan(float x) { return tanf(x); }
__device__ inline float tanh(float x) { return tanhf(x); }
__device__ inline float atan2(float y, float x) { return atan2f(y, x); }
__device__ inline float atan(float x) { return atanf(x); }
__device__ inline float acos(float x) { return acosf(x); }
__device__ inline float asin(float x) { return asinf(x); }
__device__ inline float exp2(float x) { return ::exp2f(x); }
__device__ inline float log2(float x) { return ::log2f(x); }
__device__ inline float fmod(float x, float y) { return fmodf(x, y); }
}
#endif
