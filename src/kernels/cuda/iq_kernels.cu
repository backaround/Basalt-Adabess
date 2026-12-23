// src/kernels/cuda/iq_kernels.cu - see include/basalt/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; MIT, Copyright (c) 2023-2026 The ggml authors, see
// THIRD_PARTY_LICENSES).  The block structs and codebook grids are basalt/ggml/ggml_common.h.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "basalt/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "iq_kernels_vecdot.cuh"
#include "iq_kernels_formats.cuh"
#include "iq_kernels_multi.cuh"
#include "iq_kernels_mma.cuh"
#include "iq_kernels_down.cuh"
#include "mxfp4_cpasync.cuh"
#include "mxfp4_expert_staged.cuh"
#include "iq_kernels_quant.cuh"
#include "iq_kernels_launch.cuh"

#ifndef IQ_DEV_ONLY   // host side: another translation unit takes only the device code above
#include "mx_mma.cuh"
namespace basalt::kernels {
#include "nvfp4_grouped_mma.cuh"

namespace {
// The NVFP4 and MXFP8 grouped experts at 2304 x 1152 on persistent grids. CT 2 (chunks of 16 entries): gate/up a block an
// SM (each holds the whole register file), down two. CT 1 (chunks of 8, half the activation registers), for calls of
// fewer than kStreamWide entries: gate/up two blocks an SM as well. An entry's arithmetic is the same in both. NVFP4
// gate/up runs CT 2 from kStreamWide entries (the per-tile kernels are as fast below, with the same bits); NVFP4 down and
// MXFP8 at every row count (their bits are these kernels').
constexpr int64_t kStreamWide = 160;
template<int TY, int CT>
__global__ void __launch_bounds__(256, CT == 1 ? 2 : 1) native_gu_stream_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                                const int32_t* __restrict__ grp_start,
                                                                                const int32_t* __restrict__ n_groups,
                                                                                const int32_t* __restrict__ ent_tok,
                                                                                const block_q8_1* __restrict__ xq,
                                                                                NativeExpertLayout L,
                                                                                float* __restrict__ gate,
                                                                                float* __restrict__ up) {
    extern __shared__ __align__(128) uint8_t gu_smem[];
    expert_stream_stage<TY, 2304, true, false, CT>((int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, gu_smem, grp_ptr,
                                                   grp_start, n_groups, ent_tok, xq, L, gate, up);
}

template<int TY, bool DEP, int CT>
__global__ void __launch_bounds__(256, 2) native_down_stream_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                    const int32_t* __restrict__ grp_start,
                                                                    const int32_t* __restrict__ n_groups,
                                                                    const int32_t* __restrict__ ent_dst,
                                                                    const block_q8_1* __restrict__ hq,
                                                                    NativeExpertLayout L,
                                                                    float* __restrict__ out) {
    extern __shared__ __align__(128) uint8_t dn_smem[];
    expert_stream_stage<TY, 1152, false, DEP, CT>((int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, dn_smem, grp_ptr,
                                                  grp_start, n_groups, ent_dst, hq, L, out, nullptr);
}

// The SMs of the current device: the persistent grids take as many blocks as fit on every one.
int sm_count() {
    static int sms[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (sms[dev] == 0) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    return sms[dev];
}

// The shared memory the stream grids take beyond 48 KB, set once a device for every instantiation.
template<int TY, int CT>
bool stream_smem_one() {
    return cudaFuncSetAttribute(native_gu_stream_kernel<TY, CT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) kNvSmemBytes<TY, 2304, true, CT>) == cudaSuccess &&
           cudaFuncSetAttribute(native_down_stream_kernel<TY, true, CT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) kNvSmemBytes<TY, 1152, false, CT>) == cudaSuccess &&
           cudaFuncSetAttribute(native_down_stream_kernel<TY, false, CT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) kNvSmemBytes<TY, 1152, false, CT>) == cudaSuccess;
}
void stream_smem() {
    static bool set[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (set[dev]) return;
    set[dev] = stream_smem_one<40, 1>() && stream_smem_one<40, 2>() && stream_smem_one<46, 1>() && stream_smem_one<46, 2>();
}

template<int TY, int CT>
void launch_gu_stream(cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L, float* gate, float* up) {
    stream_smem();
    native_gu_stream_kernel<TY, CT><<<(CT == 1 ? 2 : 1) * sm_count(), 256, kNvSmemBytes<TY, 2304, true, CT>, s>>>(
        grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}
template<int TY, int CT>
void launch_down_stream(cudaStream_t s, bool chain, const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                        float* out) {
    stream_smem();
    const dim3 gm((unsigned) (2 * sm_count()));
    constexpr size_t smem = kNvSmemBytes<TY, 1152, false, CT>;
    if (chain) launch_dependent_smem(native_down_stream_kernel<TY, true, CT>, gm, smem, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else native_down_stream_kernel<TY, false, CT><<<gm, 256, smem, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
template<int TY>
void gu_stream(int64_t cap_entries, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L, float* gate,
               float* up) {
    if (cap_entries < kStreamWide) launch_gu_stream<TY, 1>(s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else launch_gu_stream<TY, 2>(s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}
template<int TY>
void down_stream(int64_t cap_entries, cudaStream_t s, bool chain, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    if (cap_entries < kStreamWide) launch_down_stream<TY, 1>(s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else launch_down_stream<TY, 2>(s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
}  // namespace

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
int native_grouped_gu2() { return g_gu2; }
void native_grouped_set_gu2(int mode) { g_gu2 = mode; }
bool native_grouped_set_dependents(bool on) {
    const bool prev = t_dependents;
    t_dependents = on;
    return prev;
}
bool iq_old_kernels() { return g_old_kernels; }
void iq_set_mmvq_mma(bool on) { g_mmvq_mma = on; g_mmvq_mma_min_t = 1; }   // tests: every column count
bool iq_mmvq_mma() { return g_mmvq_mma; }
bool iq_mmvq_mma_available() { return mmvq_mma_sms() > 0; }
long iq_mmvq_mma_launches() { return g_mmvq_mma_launches.load(std::memory_order_relaxed); }

bool iq_supported(int t) noexcept { return is_iq(t); }
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 14 || t == 30; }   // Q6_K: the embedding and the expert gate/up

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 39: return (size_t) (n / 32) * sizeof(block_mxfp4);
        case 40: case 48: case 49: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 46: return (size_t) (n / 128) * sizeof(block_mxfp8);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    quantize_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void quantize_q8_1_rows_copy(const float* x, int64_t n_rows, int64_t n_cols, void* y, const void* src, void* dst,
                             int n_words, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    const unsigned qblocks = (unsigned) ((n + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (qblocks + cblocks == 0) return;
    quantize_q8_1_copy_kernel<<<qblocks + cblocks, 256, 0, (cudaStream_t) stream>>>(
        x, (block_q8_1*) y, n, qblocks, (const uint32_t*) src, (uint32_t*) dst, n_words);
    check("quantize_q8_1_rows_copy");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define MMVQ_CASE(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        MMVQ_FMTS(MMVQ_CASE)
#undef MMVQ_CASE
        default: basalt::log::error("basalt", "iq_mmvq: type %d is not supported", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !is_iq(t)) { basalt::log::error("basalt", "iq_dequant_f16: bad arguments"); std::exit(1); }
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

namespace {
// a block per token, four warps taking its 256-value blocks in turn (a warp a block, as the lane layout of dq_dispatch wants)
__global__ void __launch_bounds__(128) embed_rows_kernel(int ty, const uint8_t* __restrict__ table, const uint8_t* __restrict__ hot,
                                  int64_t n_hot, size_t row_bytes, const int32_t* __restrict__ tokens, int64_t n_embd,
                                  float* __restrict__ y) {
    const int t = blockIdx.x;
    const int32_t tok = tokens[t];
    const uint8_t* row = (tok < n_hot ? hot : table) + (size_t) tok * row_bytes;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int64_t b = warp; b < n_embd / QK_K; b += 4)
        dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, lane);
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream, const void* hot, int64_t n_hot) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_embed_rows: bad arguments"); std::exit(1); }
    if (hot == nullptr) n_hot = 0;
    // a block a token: the grid is a token count (at most 2^31 - 1), not limited as a grid's y dimension is
    embed_rows_kernel<<<(unsigned) n_tok, 128, 0, (cudaStream_t) stream>>>(
        t, (const uint8_t*) table, (const uint8_t*) hot, n_hot, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_dequant_f32: bad arguments"); std::exit(1); }
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* scale, int up_type) {
    if (up_type < 0) up_type = t;
    // checked like the other entry points: an unknown type would leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !is_iq(t) || !is_iq(up_type)) { basalt::log::error("basalt", "iq_dequant_gu_f16: type %d / %d / %lld", t, up_type, (long long) n_embd); std::exit(1); }
    const int64_t per_row = n_embd / 256;
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream>>>(t, up_type, gate, up, per_row,
                                                                                           (__half*) dst, scale);
    check("iq_dequant_gu_f16");
}

size_t native_expert_act_bytes(const cpu::NativeFmt& f) {
    if (f.gu_act == cpu::kNativeActF32) return f.act_bytes;
    return (size_t) (f.n_embd / 32) * sizeof(block_q8_1);
}


namespace {
inline bool ada_imma_u4_g64_dec_on() {
    static const bool v = []() {
#ifdef _MSC_VER
        char* e = nullptr; size_t len = 0;
        bool on = (_dupenv_s(&e, &len, "BASALT_ADA_IMMA_U4_G64") == 0 && e != nullptr && e[0] != '\0' && e[0] != '0');
        std::free(e);
        return on;
#else
        const char* e = std::getenv("BASALT_ADA_IMMA_U4_G64");
        return e && e[0] != '\0' && e[0] != '0';
#endif
    }();
    return v;
}


// Exact q8_1 store for rotated u4 decode: stores d * sum(q8) in ds.y to eliminate zp cancellation mismatch (+8 dB).
__device__ __forceinline__ void imma_q8_1_store_exact(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    int qsum = (int) q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, d * (float) qsum);
}

// Fused Rademacher H_2048 FWHT + q8_1_store (1 block of 512 threads per token, replaces quantize_q8_1_rows 1-for-1).
__global__ void __launch_bounds__(512) imma_fwht_2048_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                                                  int64_t n_rows) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, base = tid << 2;
    __shared__ float smem[2048];

    const float4 f4 = *reinterpret_cast<const float4*>(x + row * 2048 + base);
    float v0 = f4.x, v1 = f4.y, v2 = f4.z, v3 = f4.w;
    if ((uint32_t(base + 0) * 2654435761u) >> 31) v0 = -v0;
    if ((uint32_t(base + 1) * 2654435761u) >> 31) v1 = -v1;
    if ((uint32_t(base + 2) * 2654435761u) >> 31) v2 = -v2;
    if ((uint32_t(base + 3) * 2654435761u) >> 31) v3 = -v3;

    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float q0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float q1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float q2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float q3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if (lane & mask) { v0 = q0 - v0; v1 = q1 - v1; v2 = q2 - v2; v3 = q3 - v3; }
        else             { v0 = v0 + q0; v1 = v1 + q1; v2 = v2 + q2; v3 = v3 + q3; }
    }
    smem[base + 0] = v0; smem[base + 1] = v1; smem[base + 2] = v2; smem[base + 3] = v3;
    __syncthreads();
#pragma unroll
    for (int stride = 128; stride < 2048; stride <<= 1) {
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int p = tid + rep * 512;
            int blk = p / stride, off = p - blk * stride;
            int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
            float x0 = smem[i0], x1 = smem[i1];
            smem[i0] = x0 + x1; smem[i1] = x0 - x1;
        }
        __syncthreads();
    }
    constexpr float inv_s = 0.02209708691207961f;  // 1 / sqrt(2048)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int idx = (warp * 4 + b) * 32 + lane;
        imma_q8_1_store_exact(smem[idx] * inv_s, y, (long long) row * 2048 + idx);
    }
}

// Fused SwiGLU + Rademacher H_512 FWHT + q8_1_store (1 block of 128 threads per active entry).
__global__ void __launch_bounds__(128) imma_u4_g64_dec_swiglu_fwht_q8_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
    block_q8_1* __restrict__ hq
) {
    const int e0 = grp_start[0], e1 = grp_start[*n_groups];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, base = tid << 2;
    __shared__ float smem[512];

    for (int e = e0 + (int) blockIdx.x; e < e1; e += (int) gridDim.x) {
        const float4 gf = *reinterpret_cast<const float4*>(gate + (size_t) e * 512 + base);
        const float4 uf = *reinterpret_cast<const float4*>(up   + (size_t) e * 512 + base);
        float v0 = __fmul_rn(gf.x / (1.0f + __expf(-gf.x)), uf.x);
        float v1 = __fmul_rn(gf.y / (1.0f + __expf(-gf.y)), uf.y);
        float v2 = __fmul_rn(gf.z / (1.0f + __expf(-gf.z)), uf.z);
        float v3 = __fmul_rn(gf.w / (1.0f + __expf(-gf.w)), uf.w);
        if ((uint32_t(base + 0) * 2654435761u) >> 31) v0 = -v0;
        if ((uint32_t(base + 1) * 2654435761u) >> 31) v1 = -v1;
        if ((uint32_t(base + 2) * 2654435761u) >> 31) v2 = -v2;
        if ((uint32_t(base + 3) * 2654435761u) >> 31) v3 = -v3;

        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            float q0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            float q1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            float q2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            float q3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            if (lane & mask) { v0 = q0 - v0; v1 = q1 - v1; v2 = q2 - v2; v3 = q3 - v3; }
            else             { v0 = v0 + q0; v1 = v1 + q1; v2 = v2 + q2; v3 = v3 + q3; }
        }
        smem[base + 0] = v0; smem[base + 1] = v1; smem[base + 2] = v2; smem[base + 3] = v3;
        __syncthreads();
#pragma unroll
        for (int stride = 128; stride < 512; stride <<= 1) {
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int p = tid + rep * 128;
                int blk = p / stride, off = p - blk * stride;
                int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
                float x0 = smem[i0], x1 = smem[i1];
                smem[i0] = x0 + x1; smem[i1] = x0 - x1;
            }
            __syncthreads();
        }
        constexpr float inv_s = 0.04419417382415922f;  // 1 / sqrt(512)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int idx = (warp * 4 + b) * 32 + lane;
            imma_q8_1_store_exact(smem[idx] * inv_s, hq, (long long) e * 512 + idx);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void imma_unpack_u4_32B(const uint4 q0, const uint4 q1, int (&w0)[8], int (&w1)[8]) {
    const uint32_t a[4] = { q0.x, q0.y, q0.z, q0.w };
    const uint32_t b[4] = { q1.x, q1.y, q1.z, q1.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ev0 = a[i] & 0x0F0F0F0Fu, od0 = (a[i] >> 4) & 0x0F0F0F0Fu;
        // Center u4 (0..15) -> s8 (-8..7) via zero-carry ((x + 0x78787878) ^ 0x80808080), cutting |zp| by 8.3x
        w0[2 * i + 0] = (int) ((__byte_perm(ev0, od0, 0x5140u) + 0x78787878u) ^ 0x80808080u);
        w0[2 * i + 1] = (int) ((__byte_perm(ev0, od0, 0x7362u) + 0x78787878u) ^ 0x80808080u);
        const uint32_t ev1 = b[i] & 0x0F0F0F0Fu, od1 = (b[i] >> 4) & 0x0F0F0F0Fu;
        w1[2 * i + 0] = (int) ((__byte_perm(ev1, od1, 0x5140u) + 0x78787878u) ^ 0x80808080u);
        w1[2 * i + 1] = (int) ((__byte_perm(ev1, od1, 0x7362u) + 0x78787878u) ^ 0x80808080u);
    }
}

__device__ __forceinline__ float imma_dot_u4_64_q8(const int (&w0)[8], const int (&w1)[8], float2 sz,
                                                   const block_q8_1* __restrict__ y0,
                                                   const block_q8_1* __restrict__ y1) {
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sumi0 = ggml_cuda_dp4a(w0[j], get_int_b4(y0->qs, j), sumi0);
        sumi1 = ggml_cuda_dp4a(w1[j], get_int_b4(y1->qs, j), sumi1);
    }
    const float2 ds0 = __half22float2(y0->ds);
    const float2 ds1 = __half22float2(y1->ds);
    return fmaf(sz.x, fmaf(ds0.x, (float) sumi0, ds1.x * (float) sumi1), sz.y * (ds0.y + ds1.y));
}

// Loop-free native gate_up decode: 32 warp lanes = 32 groups of 64 weights (K=2048), 8 rows/CTA.
__global__ void __launch_bounds__(256) imma_u4_g64_dec_gu_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, float* __restrict__ gate, float* __restrict__ up
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= 1024) return;
    const bool is_up = row >= 512;
    const int r = is_up ? row - 512 : row;
    const size_t mat_off = is_up ? 589824u : 0u;
    const size_t q_off = mat_off + (size_t) r * 1024u + (size_t) lane * 32u;
    const size_t sz_off = mat_off + 524288u + (size_t) r * 128u;
    float* dst = is_up ? up : gate;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint4* wqp = reinterpret_cast<const uint4*>(blob + q_off);
        const uint4 q0 = wqp[0], q1 = wqp[1];
        float2 sz = __half22float2(reinterpret_cast<const __half2*>(blob + sz_off)[lane]);
        sz.y = fmaf(8.0f, sz.x, sz.y);
        int w0[8], w1[8];
        imma_unpack_u4_32B(q0, q1, w0, w1);

        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = xq + (size_t) ent_tok[e] * 64 + 2 * lane;
                const float s = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, x, x + 1));
                if (lane == 0) dst[(size_t) e * 512 + r] = s;
            } else if (n == 2) {
                const block_q8_1* xa = xq + (size_t) ent_tok[e]     * 64 + 2 * lane;
                const block_q8_1* xb = xq + (size_t) ent_tok[e + 1] * 64 + 2 * lane;
                const float sa = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, xa, xa + 1));
                const float sb = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, xb, xb + 1));
                if (lane == 0) dst[(size_t) e * 512 + r] = sa;
                else if (lane == 1) dst[(size_t) (e + 1) * 512 + r] = sb;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) {
                    if (c < n) {
                        const block_q8_1* xc = xq + (size_t) ent_tok[e + c] * 64 + 2 * lane;
                        s[c] = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, xc, xc + 1));
                    }
                }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * 512 + r] = s[c];
            }
        }
    }
}

// Loop-free native down decode: 8 sub-warp lanes/row = 8 groups of 64 weights (K=512), 32 rows/CTA.
__global__ void __launch_bounds__(256) imma_u4_g64_dec_down_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, float* __restrict__ out
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int t = threadIdx.x & 7;
    if (r >= 2048) return;
    constexpr size_t kDownOff = 1179648u;
    const size_t q_off = kDownOff + (size_t) r * 256u + (size_t) t * 32u;
    const size_t sz_off = kDownOff + 524288u + (size_t) r * 32u;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint4* wqp = reinterpret_cast<const uint4*>(blob + q_off);
        const uint4 q0 = wqp[0], q1 = wqp[1];
        float2 sz = __half22float2(reinterpret_cast<const __half2*>(blob + sz_off)[t]);
        sz.y = fmaf(8.0f, sz.x, sz.y);
        int w0[8], w1[8];
        imma_unpack_u4_32B(q0, q1, w0, w1);

        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = hq + (size_t) e * 16 + 2 * t;
                float s = imma_dot_u4_64_q8(w0, w1, sz, x, x + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = s;
            } else if (n == 2) {
                const block_q8_1* xa = hq + (size_t) e * 16 + 2 * t;
                const block_q8_1* xb = hq + (size_t) (e + 1) * 16 + 2 * t;
                float sa = imma_dot_u4_64_q8(w0, w1, sz, xa, xa + 1);
                float sb = imma_dot_u4_64_q8(w0, w1, sz, xb, xb + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, o);
                    sb += __shfl_xor_sync(0xffffffffu, sb, o);
                }
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = sa;
                else if (t == 1) out[(size_t) ent_dst[e + 1] * 2048 + r] = sb;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) {
                    if (c < n) {
                        const block_q8_1* xc = hq + (size_t) (e + c) * 16 + 2 * t;
                        float v = imma_dot_u4_64_q8(w0, w1, sz, xc, xc + 1);
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        s[c] = v;
                    }
                }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * 2048 + r] = s[c];
            }
        }
    }
}

inline bool ada_lm31_rot_dec_on() {
    static const bool v = []() {
#ifdef _MSC_VER
        char* e = nullptr; size_t len = 0;
        bool on = (_dupenv_s(&e, &len, "BASALT_ADA_LM31_ROT") == 0 && e != nullptr && e[0] != '\0' && e[0] != '0');
        std::free(e); return on;
#else
        const char* e = std::getenv("BASALT_ADA_LM31_ROT");
        return e && e[0] != '\0' && e[0] != '0';
#endif
    }();
    return v;
}

__device__ __forceinline__ int lm31_dec4_lo(uint32_t w32) {
    const uint32_t sel = (w32 & 7u) | (((w32 >> 8) & 7u) << 4) | (((w32 >> 16) & 7u) << 8) | (((w32 >> 24) & 7u) << 12);
    const uint32_t mags = __byte_perm(0x0A070401u, 0x1F17120Eu, sel);
    const uint32_t s_lsb = (w32 >> 3) & 0x01010101u;
    return (int) ((mags ^ (s_lsb * 0xFFu)) + s_lsb);
}
__device__ __forceinline__ int lm31_dec4_hi(uint32_t w32) {
    const uint32_t sel = ((w32 >> 4) & 7u) | (((w32 >> 12) & 7u) << 4) | (((w32 >> 20) & 7u) << 8) | (((w32 >> 28) & 7u) << 12);
    const uint32_t mags = __byte_perm(0x0A070401u, 0x1F17120Eu, sel);
    const uint32_t s_lsb = (w32 >> 7) & 0x01010101u;
    return (int) ((mags ^ (s_lsb * 0xFFu)) + s_lsb);
}

__device__ __forceinline__ float ada_ue4m3_to_f32_sw(uint32_t c) {
    c &= 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    if (c < 8u) return (float) c * 0.001953125f;
    return __uint_as_float((c << 20) + 0x3C000000u);
}
__device__ __forceinline__ void lm31_unpack_block(const uint8_t* __restrict__ blk, int (&q)[4][4], float (&sc)[4]) {
    // LM31 blobs, row offsets and the 36-byte block stride are word aligned.
    const auto* words = reinterpret_cast<const uint32_t*>(blk);
    uint32_t sc4 = __ldg(words);
    sc4 &= 0x7F7F7F7Fu;
#if __CUDA_ARCH__ >= 890
    uint16_t lo = uint16_t(sc4 & 0xFFFFu), hi = uint16_t(sc4 >> 16);
    uint32_t h0, h1;
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h0) : "h"(lo));
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h1) : "h"(hi));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    sc[0] = f01.x; sc[1] = f01.y; sc[2] = f23.x; sc[3] = f23.y;
#else
    sc[0] = ada_ue4m3_to_f32_sw(sc4);
    sc[1] = ada_ue4m3_to_f32_sw(sc4 >> 8);
    sc[2] = ada_ue4m3_to_f32_sw(sc4 >> 16);
    sc[3] = ada_ue4m3_to_f32_sw(sc4 >> 24);
#endif
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const uint32_t w0 = __ldg(words + 1 + 2 * sb);
        const uint32_t w1 = __ldg(words + 2 + 2 * sb);
        q[sb][0] = lm31_dec4_lo(w0);
        q[sb][1] = lm31_dec4_lo(w1);
        q[sb][2] = lm31_dec4_hi(w0);
        q[sb][3] = lm31_dec4_hi(w1);
    }
}

__device__ __forceinline__ float lm31_dot_64_q8(const int (&q)[4][4], const float (&sc)[4],
                                                 const block_q8_1* __restrict__ y0,
                                                 const block_q8_1* __restrict__ y1) {
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s0 = ggml_cuda_dp4a(q[0][j], get_int_b4(y0->qs, j),     s0);
        s1 = ggml_cuda_dp4a(q[1][j], get_int_b4(y0->qs, j + 4), s1);
        s2 = ggml_cuda_dp4a(q[2][j], get_int_b4(y1->qs, j),     s2);
        s3 = ggml_cuda_dp4a(q[3][j], get_int_b4(y1->qs, j + 4), s3);
    }
    const float d0 = __low2float(y0->ds), d1 = __low2float(y1->ds);
    return fmaf(d0, fmaf(sc[0], (float) s0, sc[1] * (float) s1),
                d1 * fmaf(sc[2], (float) s2, sc[3] * (float) s3));
}

__global__ void __launch_bounds__(256) lm31_b16_dec_gu_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, float* __restrict__ gate, float* __restrict__ up
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= 1024) return;
    const bool is_up = row >= 512;
    const int r = is_up ? row - 512 : row;
    const size_t blk_off = (is_up ? 589824u : 0u) + (size_t) r * 1152u + (size_t) lane * 36u;
    float* dst = is_up ? up : gate;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float gs = reinterpret_cast<const float*>(blob + 1769472u)[is_up ? 1 : 0];
        int q[4][4]; float sc[4];
        lm31_unpack_block(blob + blk_off, q, sc);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = xq + (size_t) ent_tok[e] * 64 + 2 * lane;
                const float s = warp_sum(lm31_dot_64_q8(q, sc, x, x + 1)) * gs;
                if (lane == 0) dst[(size_t) e * 512 + r] = s;
            } else if (n == 2) {
                const block_q8_1* xa = xq + (size_t) ent_tok[e]     * 64 + 2 * lane;
                const block_q8_1* xb = xq + (size_t) ent_tok[e + 1] * 64 + 2 * lane;
                const float sa = warp_sum(lm31_dot_64_q8(q, sc, xa, xa + 1)) * gs;
                const float sb = warp_sum(lm31_dot_64_q8(q, sc, xb, xb + 1)) * gs;
                if (lane == 0) dst[(size_t) e * 512 + r] = sa;
                else if (lane == 1) dst[(size_t) (e + 1) * 512 + r] = sb;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) {
                        const block_q8_1* xc = xq + (size_t) ent_tok[e + c] * 64 + 2 * lane;
                        s[c] = warp_sum(lm31_dot_64_q8(q, sc, xc, xc + 1)) * gs;
                    }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * 512 + r] = s[c];
            }
        }
    }
}

__global__ void __launch_bounds__(256) lm31_b16_dec_down_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, float* __restrict__ out
) {
    static_assert(sizeof(block_q8_1) == 9 * sizeof(int));
    __shared__ int staged[GRP_NC * 16 * 9];
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int t = threadIdx.x & 7;
    if (r >= 2048) return;
    const size_t blk_off = 1179648u + (size_t) r * 288u + (size_t) t * 36u;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float gs = reinterpret_cast<const float*>(blob + 1769472u)[2];
        int q[4][4]; float sc[4];
        lm31_unpack_block(blob + blk_off, q, sc);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            // All 32 output rows reuse the same 16 Q8 blocks per entry.
            const auto* src = reinterpret_cast<const int*>(hq + (size_t) e * 16);
            __syncthreads();  // Finish reading the previous chunk before overwriting it.
            for (int i = threadIdx.x; i < n * 16 * 9; i += blockDim.x) staged[i] = src[i];
            __syncthreads();
            const auto* rows = reinterpret_cast<const block_q8_1*>(staged);
            if (n == 1) {
                const block_q8_1* x = rows + 2 * t;
                float s = lm31_dot_64_q8(q, sc, x, x + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = s * gs;
            } else if (n == 2) {
                const block_q8_1* xa = rows + 2 * t;
                const block_q8_1* xb = rows + 16 + 2 * t;
                float sa = lm31_dot_64_q8(q, sc, xa, xa + 1);
                float sb = lm31_dot_64_q8(q, sc, xb, xb + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, o);
                    sb += __shfl_xor_sync(0xffffffffu, sb, o);
                }
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = sa * gs;
                else if (t == 1) out[(size_t) ent_dst[e + 1] * 2048 + r] = sb * gs;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) {
                        const block_q8_1* xc = rows + c * 16 + 2 * t;
                        float v = lm31_dot_64_q8(q, sc, xc, xc + 1);
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        s[c] = v * gs;
                    }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * 2048 + r] = s[c];
            }
        }
    }
}

}  // namespace

void native_expert_act_rows(const cpu::NativeFmt& f, const float* x, int64_t rows, void* y, void* stream) {
    if (f.gu_act == cpu::kNativeActF32) exl3_copy_rows(x, (float*) y, rows * f.n_embd, stream);
    else if ((f.gu_type == 48 || f.gu_type == 49 || ((ada_imma_u4_g64_dec_on() || ada_lm31_rot_dec_on()) && f.gu_type == 40)) && f.n_embd == 2048 && rows > 0) {
        imma_fwht_2048_q8_1_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, rows);
        check("imma_fwht_2048_q8_1");
    } else quantize_q8_1_rows(x, rows, f.n_embd, y, stream);
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) noexcept {
    if (!cpu::native_scales_supported(gu_type, up_type, d_type)) return false;
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    bool mix = up_type < 0 || up_type == gu_type;
    switch (gu_type * 100 + up_type) {
#define MIX_OK(TG, TU) case TG * 100 + TU: mix = true; break;
        GU_MIX(MIX_OK)
#undef MIX_OK
        default: break;
    }
    return mix && qg > 0 && qd > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

// the EXL3 / STQ-Trellis types: their own kernels, one trellis codebook per layer
inline bool exl3_family(int type) { return cpu::exl3_supported(type) || cpu::stq_pair_supported(type); }

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit,
                                        int up_type) {
    if (exl3_family(gu_type)) {   // exl3_expert_supported, not native_expert_supported, covers these types
        NativeExpertLayout L = exl3_expert_layout(gu_type, d_type, n_embd, n_ff);
        L.swiglu_limit = swiglu_limit;   // the grouped launcher refuses a limit
        return L;
    }
    NativeExpertLayout L;
    L.swiglu_limit = swiglu_limit;
    L.gu_type = gu_type;
    L.up_type = up_type < 0 ? gu_type : up_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.up_row = iq_row_bytes(L.up_type, n_embd);
    L.d_row = iq_row_bytes(d_type, down_k(d_type, n_ff));
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = L.up_off + (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + cpu::native_scale_bytes(gu_type, d_type);
    return L;
}

void native_expert_gateless(NativeExpertLayout& L, float cap) {
    L.relu2_cap = cap;
    L.up_off = 0;
    L.down_off = (size_t) L.n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) L.n_embd * L.d_row + cpu::native_scale_bytes(L.gu_type, L.d_type);
}

uint64_t native_expert_stride(int type, uint64_t blob) {
    const uint64_t block = type == 8 ? 34 : (type == 40 || type == 48 || type == 49) ? 36 : type == 46 ? 132 : 1;   // Q8_0, NVFP4/LM31/IMMA, MXFP8
    uint64_t a = block, b = 16;
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    const uint64_t unit = block / a * 16;
    return (blob + unit - 1) / unit * unit;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    const size_t hq = (size_t) cap * (size_t) (down_k(46, n_ff) / 32) * sizeof(block_q8_1);   // an MXFP8 down's padded entries
    return 3 * ((f + 255) & ~(size_t) 255) + ((hq + 255) & ~(size_t) 255);
}

size_t native_expert_scratch_bytes(const NativeExpertLayout& L, int64_t cap) {
    if (exl3_family(L.gu_type)) return exl3_expert_scratch_bytes(cap, L.n_embd, L.n_ff);
    return native_expert_scratch_bytes(cap, L.n_ff);
}

int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only

void native_expert_set_mode(int mode, int phase) {
    (void) mode;
    g_exp_phase = phase;
}

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }
bool native_grouped_v1() { return g_grouped_v1; }
int native_expert_phase() { return g_exp_phase; }
void native_grouped_set_mma_hint(bool on) {
    t_gu_mma_hint = on ? 1 : 0;
}

namespace {

// SwiGLU with a limit, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): gate is capped above at
// `limit`, up is clamped to [-limit, limit], silu is expf-exact.
template<bool PDL>
__global__ void __launch_bounds__(256) swiglu_clamp_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                        const float* __restrict__ up,
                                                                        const int32_t* __restrict__ grp_start,
                                                                        const int32_t* __restrict__ n_groups, int n_ff,
                                                                        float limit, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = fminf(gate[i], limit);
        const float u = fmaxf(fminf(up[i], limit), -limit);
        const float h = __fmul_rn(g / (1.0f + expf(-g)), u);
        q8_1_store(h, hq, i);
    }
}

// The softcapped SwiGLU, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = cg tanh(g / cg) sigmoid(g)
// cu tanh(u / cu), in fp32.
template<bool PDL>
__global__ void __launch_bounds__(256) swiglu_softcap_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                          const float* __restrict__ up,
                                                                          const int32_t* __restrict__ grp_start,
                                                                          const int32_t* __restrict__ n_groups, int n_ff,
                                                                          float cg, float cu, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i], u = up[i];
        const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
        const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
        const float h = __fmul_rn(__fmul_rn(gc, 1.0f / (1.0f + expf(-g))), uc);
        q8_1_store(h, hq, i);
    }
}

// GELU (tanh form) gating, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = gelu_tanh(g) u, in fp32.
template<bool PDL>
__global__ void __launch_bounds__(256) gelu_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups, int n_ff, int n_ffk,
                                                                block_q8_1* __restrict__ hq) {
    // n_ffk > n_ff: each entry's q8_1 row is n_ffk values wide, the values past n_ff zero (an MXFP8 down)
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ffk, hi = (long long) grp_start[*n_groups] * n_ffk;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        float v = 0.0f;
        if (n_ffk == n_ff) {
            const float g = gate[i];
            v = __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))), up[i]);
        } else {
            const long long e = i / n_ffk, c = i - e * n_ffk;
            if (c < n_ff) {
                const float g = gate[e * n_ff + c];
                v = __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))), up[e * n_ff + c]);
            }
        }
        q8_1_store(v, hq, i);
    }
}

// A gateless expert's squared ReLU, then the q8_1 blocks: entry e's up rows [0, n_ff / 2) are in gate, the rest in up
// (each [entries][n_ff / 2], the gate/up kernels run over the rows as two halves); h = relu(cap tanh(u / cap))^2 in fp32.
template<bool PDL>
__global__ void __launch_bounds__(256) relu2_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, int n_ff, float cap,
                                                                 block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    const int half = n_ff / 2;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const long long e = i / n_ff;
        const int c = (int) (i - e * n_ff);
        const float u = c < half ? gate[e * half + c] : up[e * half + c - half];
        const float r = fmaxf(cap * tanhf(u / cap), 0.0f);
        q8_1_store(__fmul_rn(r, r), hq, i);
    }
}

enum class Act { Plain, Clamp, Softcap, Gelu, Relu2 };

// native_expert_grouped's body; ACT selects the activation at compile time, so the plain instantiation is the original
// launch sequence.
template<Act ACT>
void grouped_impl(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                  int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                  int64_t grid_groups, [[maybe_unused]] float limit) {
    constexpr bool CLAMP = ACT == Act::Clamp;
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (exl3_family(L.gu_type)) {   // the EXL3 types have their own kernels and no clamp or softcap
        basalt::log::error("basalt", "native_expert_grouped: EXL3 type %d has no clamped or softcap variant", L.gu_type);
        std::exit(1);
    }
    if (L.n_ff % 32 != 0) { basalt::log::error("basalt", "native_expert_grouped: n_ff %lld", (long long) L.n_ff); std::exit(1); }
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const bool v1 = g_grouped_v1;
    const bool sm90 = sm90_usable((const void*) native_gu_stream_kernel<40, 2>);
    const bool chain = sm90 && g_gu2 >= 2 && !v1 && !g_old_kernels && t_dependents;   // SwiGLU and down as dependents (sm_90+)
    // Small group envelopes favor the cache-resident legacy MXFP4 path. Bound the decision by the host plan's
    // capacities, including entry capacity so padded small plans with few entries still fall back.
    const bool mxfp4_cpasync = cap_groups >= 2 && cap_entries >= 8 &&
                              (cap_groups >= 4 || cap_entries >= 4 * cap_groups);
    int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    if (chain && grid_groups <= 0 && g_dec_gy > 0 && gy > g_dec_gy) gy = g_dec_gy;
    // a gateless expert's up rows run through the gate/up kernels as two halves: rows [0, n_ff / 2) as the "gate", the
    // rest as the "up"
    NativeExpertLayout Lh = L;
    if constexpr (ACT == Act::Relu2) {
        Lh.n_ff = L.n_ff / 2;
        Lh.gu_row = L.up_row;
        Lh.up_off = L.up_off + (size_t) Lh.n_ff * L.up_row;
    }
    const NativeExpertLayout& Lg = Lh;
    const dim3 ggu((unsigned) ((2 * Lg.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) gy);
    if constexpr (ACT == Act::Plain) {
        if (((L.gu_type == 48 && L.up_type == 48 && L.d_type == 48) ||
             (ada_lm31_rot_dec_on() && L.gu_type == 40 && L.up_type == 40 && L.d_type == 40)) &&
            L.n_embd == 2048 && L.n_ff == 512) {
            if (g_exp_phase != 2) {
                lm31_b16_dec_gu_kernel<<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, gate, up);
                check("native_expert_grouped/lm31_gu");
                imma_u4_g64_dec_swiglu_fwht_q8_kernel<<<(unsigned) cap_entries, 128, 0, s>>>(
                    gate, up, grp_start, n_groups, hq);
                check("native_expert_grouped/lm31_swiglu");
            }
            if (g_exp_phase == 1) return;
            const dim3 gd8((unsigned) (2048 / 32), (unsigned) gy);
            lm31_b16_dec_down_kernel<<<gd8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, out);
            check("native_expert_grouped/lm31_down");
            return;
        }
        if (((L.gu_type == 49 && L.up_type == 49 && L.d_type == 49) ||
             (ada_imma_u4_g64_dec_on() && L.gu_type == 40 && L.up_type == 40 && L.d_type == 40)) &&
            L.n_embd == 2048 && L.n_ff == 512) {
            if (g_exp_phase != 2) {
                imma_u4_g64_dec_gu_kernel<<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, gate, up);
                check("native_expert_grouped/imma_gu");
                imma_u4_g64_dec_swiglu_fwht_q8_kernel<<<(unsigned) cap_entries, 128, 0, s>>>(
                    gate, up, grp_start, n_groups, hq);
                check("native_expert_grouped/imma_swiglu");
            }
            if (g_exp_phase == 1) return;
            const dim3 gd8((unsigned) (2048 / 32), (unsigned) gy);
            imma_u4_g64_dec_down_kernel<<<gd8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, out);
            check("native_expert_grouped/imma_down");
            return;
        }
    }
    if (g_exp_phase != 2) {
    if (ACT == Act::Relu2 && (L.up_type != L.gu_type || L.n_ff % 64 != 0)) {
        basalt::log::error("basalt", "native_expert_grouped: a gateless expert needs one type and n_ff %% 64 == 0");
        std::exit(1);
    }
    if (L.up_type != L.gu_type) {
        switch (L.gu_type * 100 + L.up_type) {
#define GU2_MIX_CASE(TG, TU) case TG * 100 + TU: { \
            if (v1 || !g_gu2 || g_old_kernels || !gu2_usable(L)) { \
                basalt::log::error("basalt", "native_expert_grouped: gate %d / up %d rows need the default kernels", \
                                   L.gu_type, L.up_type); \
                std::exit(1); \
            } \
            const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), ggu.y); \
            native_gu2_kernel<TG, TU><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            break; \
        }
            GU2_MIX(GU2_MIX_CASE)
#undef GU2_MIX_CASE
#define GU_MULTI_MIX_CASE(TG, TU) case TG * 100 + TU: \
            native_gu_multi_kernel<TG, false, 0, TU><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            break;
            GU_MULTI_MIX(GU_MULTI_MIX_CASE)
#undef GU_MULTI_MIX_CASE
            default: basalt::log::error("basalt", "native_expert_grouped: gate %d / up %d", L.gu_type, L.up_type); std::exit(1);
        }
    } else if (ACT != Act::Relu2 && sm90 && !v1 && !g_old_kernels && L.gu_type == 40 && cap_entries >= kStreamWide &&
               cap_groups <= kNvMaxGroups && L.n_embd == 2304 && L.n_ff % 16 == 0) {
        launch_gu_stream<40, 2>(s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else if (ACT != Act::Relu2 && sm90 && !v1 && !g_old_kernels && L.gu_type == 46 && cap_groups <= kNvMaxGroups &&
               L.n_embd == 2304 && L.n_ff % 16 == 0) {
        gu_stream<46>(cap_entries, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);   // every row count: its bits
    } else
    switch (L.gu_type) {
#define GU_CASE(T) case T: launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, Lg, gate, up, !v1, gu_rows2_on() && cap_entries <= 16, mxfp4_cpasync); break;
        GU_FMTS(GU_CASE)
#undef GU_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: gate/up type %d", L.gu_type); std::exit(1);
    }
    check("native_expert_grouped/gu");
    const int64_t n_ffk = down_k(L.d_type, L.n_ff);
    if (n_ffk != L.n_ff && ACT != Act::Gelu) {
        basalt::log::error("basalt", "native_expert_grouped: an MXFP8 down at n_ff %lld needs the GELU gate", (long long) L.n_ff);
        std::exit(1);
    }
    const long long nh = (long long) cap_entries * (ACT == Act::Gelu ? n_ffk : L.n_ff);
    const bool sw_v1 = v1;
    if constexpr (ACT == Act::Relu2) {
        if (chain)
            launch_dependent(relu2_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                             (const float*) up, grp_start, n_groups, (int) L.n_ff, L.relu2_cap, hq);
        else
            relu2_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                           (int) L.n_ff, L.relu2_cap, hq);
    } else if constexpr (ACT == Act::Gelu) {
        if (chain)
            launch_dependent(gelu_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                             (const float*) up, grp_start, n_groups, (int) L.n_ff, (int) n_ffk, hq);
        else
            gelu_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                          (int) L.n_ff, (int) n_ffk, hq);
    } else if constexpr (ACT == Act::Softcap) {
        if (chain)
            launch_dependent(swiglu_softcap_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s,
                             (const float*) gate, (const float*) up, grp_start, n_groups, (int) L.n_ff, L.gate_softcap,
                             L.up_softcap, hq);
        else
            swiglu_softcap_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, L.gate_softcap, L.up_softcap, hq);
    } else if constexpr (CLAMP) {
        if (chain)
            launch_dependent(swiglu_clamp_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s,
                             (const float*) gate, (const float*) up, grp_start, n_groups, (int) L.n_ff, limit, hq);
        else
            swiglu_clamp_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, limit, hq);
    } else if (sw_v1) {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        quantize_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    } else if (chain) {
        launch_dependent(swiglu_q8_1_entries_pdl_kernel, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                         (const float*) up, grp_start, n_groups, (int) L.n_ff, hq);
    } else {
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    const int d_rows = (!g_old_kernels && L.n_ff == 640) ? (kDown40Type(L.d_type) ? 32 : (L.d_type == 42 ? 16 : 8)) : 8;
    const dim3 gd((unsigned) ((L.n_embd + d_rows - 1) / d_rows), (unsigned) gy);
    // The streamed NVFP4 down kernel uses a different reduction order. Mixed experts keep the per-entry order.
    if (sm90 && !v1 && !g_old_kernels && L.d_type == GGML_TYPE_NVFP4 && L.gu_type == L.d_type &&
        cap_groups <= kNvMaxGroups && L.n_ff == 1152 && L.n_embd % 32 == 0) {
        down_stream<40>(cap_entries, s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);   // every row count: its bits
    } else if (sm90 && !v1 && !g_old_kernels && L.d_type == 46 && cap_groups <= kNvMaxGroups && L.n_ff == 1152 && L.n_embd % 16 == 0) {
        down_stream<46>(cap_entries, s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);   // every row count: its bits
    } else switch (L.d_type) {
#define DOWN_CASE(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, chain, mxfp4_cpasync); break;
        D_FMTS(DOWN_CASE)
#undef DOWN_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: down type %d", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
}

}  // namespace

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (exl3_family(L.gu_type)) {   // x_q8_1 holds the tokens' float rows (native_expert_act_rows)
        if (L.gelu || L.gate_softcap > 0.0f || L.up_softcap > 0.0f || L.relu2_cap > 0.0f) {
            basalt::log::error("basalt", "native_expert_grouped: EXL3 type %d has no GELU gate, softcap or gateless form",
                               L.gu_type);
            std::exit(1);
        }
        exl3_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                            (const float*) x_q8_1, scratch, out, stream, grid_groups, L.swiglu_limit);
        return;
    }
    if (L.relu2_cap > 0.0f)
        grouped_impl<Act::Relu2>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                 scratch, out, stream, grid_groups, 0.0f);
    else if (L.gelu)
        grouped_impl<Act::Gelu>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                scratch, out, stream, grid_groups, 0.0f);
    else if (L.gate_softcap > 0.0f || L.up_softcap > 0.0f)
        grouped_impl<Act::Softcap>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                   scratch, out, stream, grid_groups, 0.0f);
    else if (L.swiglu_limit > 0.0f)
        grouped_impl<Act::Clamp>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                                 out, stream, grid_groups, L.swiglu_limit);
    else
        grouped_impl<Act::Plain>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                                 out, stream, grid_groups, 0.0f);
}

void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                   void* scratch, float* out, void* stream, int64_t grid_groups) {
    if (exl3_family(L.gu_type)) {
        exl3_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                            (const float*) x_q8_1, scratch, out, stream, grid_groups, swiglu_limit);
        return;
    }
    grouped_impl<Act::Clamp>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                             out, stream, grid_groups, swiglu_limit);
}

namespace {
__global__ void gated_mlp_plan_kernel(const void* blob, int n_tok, unsigned long long* ptr, int32_t* start, int32_t* n_groups,
                                      int32_t* dst, int32_t* tok) {
    for (int i = threadIdx.x; i < n_tok; i += blockDim.x) {
        dst[i] = i;
        tok[i] = i;
    }
    if (threadIdx.x == 0) {
        ptr[0] = (unsigned long long) blob;
        start[0] = 0;
        start[1] = n_tok;
        n_groups[0] = 1;
    }
}
size_t plan_offset(int64_t cap_tok, int64_t n_ff) { return (native_expert_scratch_bytes(cap_tok, n_ff) + 255) & ~(size_t) 255; }
}  // namespace

size_t gated_mlp_scratch_bytes(int64_t cap_tok, int64_t n_ff) {
    return plan_offset(cap_tok, n_ff) + 256 + (size_t) cap_tok * 8;
}

void gated_mlp_clamped(const NativeExpertLayout& L, float swiglu_limit, const void* blob, int n_tok, int64_t cap_tok,
                       const void* x_q8_1, void* scratch, float* out, void* stream) {
    if (n_tok <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    uint8_t* plan = (uint8_t*) scratch + plan_offset(cap_tok, L.n_ff);
    auto* ptr = (unsigned long long*) plan;
    auto* start = (int32_t*) (plan + 8);
    auto* ng = start + 2;
    auto* dst = ng + 1;
    auto* tok = dst + cap_tok;
    gated_mlp_plan_kernel<<<1, 128, 0, s>>>(blob, n_tok, ptr, start, ng, dst, tok);
    check("gated_mlp_clamped/plan");
    grouped_impl<Act::Clamp>(L, ptr, start, ng, dst, tok, 1, n_tok, x_q8_1, scratch, out, stream, 0, swiglu_limit);
}

}  // namespace basalt::kernels
#endif  // IQ_DEV_ONLY
