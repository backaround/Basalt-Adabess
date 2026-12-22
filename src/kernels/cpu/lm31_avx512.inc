// Shared body for the three LM31 target functions in lm31.inc.
float partial[32];
for (int i = 0; i < n / 64; i++, w += 36) {
    auto a = (const uint8_t *)act + i * 2 * sizeof(LmAct);
    auto x = _mm256_loadu_si256((const __m256i *)(w + 4));
    auto lo = _mm512_castsi256_si512(x);
    auto hi = _mm512_srli_epi16(lo, 4);
    // Interleave each eight-byte group with its high nibbles. Only the low 256 bits are indexed.
    auto idx = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11), hi);
    auto codes = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lm_codes));
    // VBMI indexes a repeated 16-byte table, so high nibble bits do not affect the lookup.
    auto v = use_vbmi ? _mm512_permutexvar_epi8(idx, codes)
                      : _mm512_shuffle_epi8(codes, _mm512_and_si512(idx, _mm512_set1_epi8(15)));
    auto y = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(a + 2))),
                                _mm256_loadu_si256((const __m256i *)(a + sizeof(LmAct) + 2)), 1);
    auto z = _mm512_setzero_si512();
    // Move the activation sign onto the weights for the unsigned-by-signed dot product.
    v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(y), z, v);
    y = _mm512_abs_epi8(y);
    auto r =
        use_vnni ? _mm512_dpbusd_epi32(z, y, v) : _mm512_madd_epi16(_mm512_maddubs_epi16(y, v), _mm512_set1_epi16(1));
    r = _mm512_add_epi32(r, _mm512_shuffle_epi32(r, _MM_PERM_CDAB));
    r = _mm512_add_epi32(r, _mm512_shuffle_epi32(r, _MM_PERM_BADC));
    int t[16];
    _mm512_storeu_si512(t, r);
    uint16_t d, e;
    std::memcpy(&d, a, 2);
    std::memcpy(&e, a + sizeof(LmAct), 2);
    float p = std::fma(lm_scale[w[0]], float(t[0]), lm_scale[w[1]] * t[4]);
    float q = std::fma(lm_scale[w[2]], float(t[8]), lm_scale[w[3]] * t[12]);
    partial[i] = std::fma(_cvtsh_ss(d), p, _cvtsh_ss(e) * q);
}
// Preserve the AVX2 reduction order.
for (int s = n / 128; s; s /= 2)
    for (int j = 0; j < s; j++)
        partial[j] += partial[j + s];
return partial[0];
