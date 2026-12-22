// Type 48 uses a signed nonuniform codebook and four UE4M3 scales per 64 weights.
namespace {
struct LmAct {
    uint16_t d;
    int8_t q[32];
};
static_assert(sizeof(LmAct) == 34);

void lm_quant(const float *x, int n, void *dst) {
    thread_local std::vector<float> v;
    v.resize(n);
    for (int i = 0; i < n; ++i)
        v[i] = (i * 2654435761u >> 31) ? -x[i] : x[i];
    for (int h = 1; h < n; h *= 2)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
    const float norm = float(1.0 / std::sqrt(double(n)));
    for (int i = 0; i < n; i += 32) {
        float m = 0;
        for (int j = i; j < i + 32; ++j)
            m = std::max(m, std::abs(v[j] *= norm));
        const float d = std::min(m / 127.f, 65504.f);
        LmAct a{};
        a.d = ggml_fp32_to_fp16(d);
        if (d > 0)
            for (int j = 0; j < 32; ++j)
                a.q[j] = int8_t(std::clamp(std::round(v[i + j] / d), -127.f, 127.f));
        std::memcpy(static_cast<uint8_t *>(dst) + i / 32 * sizeof(a), &a, sizeof(a));
    }
}

constexpr int8_t lm_codes[16] = {1, 4, 7, 10, 14, 18, 23, 31, -1, -4, -7, -10, -14, -18, -23, -31};
static const auto lm_scale = [] {
    std::array<float, 256> tab{};
    for (int i = 0; i < 256; ++i) {
        int e = (i >> 3) & 15;
        tab[i] = (i & 127) == 127 ? 0.f : std::ldexp(float((e ? 8 : 0) + (i & 7)), std::max(e, 1) - 10);
    }
    return tab;
}();

using LmDot = float (*)(const uint8_t *, const void *, int);
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma,f16c"))) inline void lm_dot32(const uint8_t *w, const int8_t *a, int &p, int &q) {
    const auto x = _mm_loadu_si128((const __m128i *)w);
    const auto idx = _mm256_and_si256(
        _mm256_set_m128i(_mm_unpackhi_epi64(x, _mm_srli_epi16(x, 4)), _mm_unpacklo_epi64(x, _mm_srli_epi16(x, 4))),
        _mm256_set1_epi8(15));
    const auto v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lm_codes)), idx);
    const auto y = _mm256_loadu_si256((const __m256i *)a);
    // Pair sums fit signed 16 bits even at 2*31*127.
    auto t = _mm256_maddubs_epi16(_mm256_abs_epi8(y), _mm256_sign_epi8(v, y));
    auto r = _mm256_madd_epi16(t, _mm256_set1_epi16(1));
    r = _mm256_hadd_epi32(r, r);
    r = _mm256_hadd_epi32(r, r);
    p = _mm256_extract_epi32(r, 0);
    q = _mm256_extract_epi32(r, 4);
}
#endif
float lm_scalar(const uint8_t *w, const void *act, int n) {
    float partial[32];
    for (int i = 0; i < n / 64; ++i, w += 36) {
        LmAct a[2];
        std::memcpy(a, static_cast<const uint8_t *>(act) + i * sizeof(a), sizeof(a));
        float pair[2];
        for (int h = 0; h < 2; ++h) {
            const uint8_t *b = w + 4 + 16 * h;
            int p = 0, q = 0;
            for (int j = 0; j < 16; ++j) {
                const int k = j % 8, shift = j < 8 ? 0 : 4;
                p += lm_codes[(b[k] >> shift) & 15] * a[h].q[j];
                q += lm_codes[(b[k + 8] >> shift) & 15] * a[h].q[j + 16];
            }
            pair[h] = std::fma(lm_scale[w[2 * h]], float(p), lm_scale[w[2 * h + 1]] * q);
        }
        partial[i] = std::fma(ggml_fp16_to_fp32(a[0].d), pair[0], ggml_fp16_to_fp32(a[1].d) * pair[1]);
    }
    // Match the CUDA warp's reduction order.
    for (int step = n / 128; step; step /= 2)
        for (int j = 0; j < step; ++j)
            partial[j] += partial[j + step];
    return partial[0];
}
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma,f16c"))) float lm_avx2(const uint8_t *w, const void *act, int n) {
    float partial[32];
    for (int i = 0; i < n / 64; ++i, w += 36) {
        LmAct a[2];
        std::memcpy(a, static_cast<const uint8_t *>(act) + i * sizeof(a), sizeof(a));
        float pair[2];
        for (int h = 0; h < 2; ++h) {
            const uint8_t *b = w + 4 + 16 * h;
            int p = 0, q = 0;
            lm_dot32(b, a[h].q, p, q);
            pair[h] = std::fma(lm_scale[w[2 * h]], float(p), lm_scale[w[2 * h + 1]] * q);
        }
        partial[i] = std::fma(_cvtsh_ss(a[0].d), pair[0], _cvtsh_ss(a[1].d) * pair[1]);
    }
    // Match the CUDA warp's reduction order.
    for (int step = n / 128; step; step /= 2)
        for (int j = 0; j < step; ++j)
            partial[j] += partial[j + step];
    return partial[0];
}

__attribute__((target("avx512f,avx512bw,fma,f16c")))
float lm_avx512(const uint8_t *w, const void *act, int n) {
    constexpr bool use_vnni = false, use_vbmi = false;
#include "lm31_avx512.inc"
}

__attribute__((target("avx512f,avx512bw,fma,f16c,avx512vnni")))
float lm_vnni(const uint8_t *w, const void *act, int n) {
    constexpr bool use_vnni = true, use_vbmi = false;
#include "lm31_avx512.inc"
}

__attribute__((target("avx512f,avx512bw,fma,f16c,avx512vnni,avx512vbmi")))
float lm_vbmi(const uint8_t *w, const void *act, int n) {
    constexpr bool use_vnni = true, use_vbmi = true;
#include "lm31_avx512.inc"
}
#endif
LmDot lm_kernel() {
#if defined(__x86_64__) && defined(__GNUC__)
    if (cpu_avx2_ok() && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        // cpu_avx512_ok() also requires VBMI and VNNI for the i-quant kernels.
        if (cpu_isa_cap() >= 3 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
            if (__builtin_cpu_supports("avx512vnni"))
                return __builtin_cpu_supports("avx512vbmi") ? lm_vbmi : lm_vnni;
            return lm_avx512;
        }
        return lm_avx2;
    }
#endif
    return lm_scalar;
}
} // namespace
