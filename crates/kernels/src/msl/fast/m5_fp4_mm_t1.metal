// Tier T1 Metal 4.0 W4A16 FP4 / Ternary `matmul2d` (`Domain::FastM5Tensor`, `ExecMode::Fast`).
// Covers dense prefill (`M >= 16`) and heavy-bucket grouped MoE (`plain` + fused `gate+up+act`)
// for `MXFP4`, `NVFP4`, `Q2_0`, `TQ1_0`, and `TQ2_0` under `LanguageVersion::V4_0` + `MathMode::Safe`.
// Static SRAM <= 8.5 KiB (<= 12 KiB cap); 0 B extra epilogue SRAM via direct `cooperative_tensor<float>`
// drain; `ulong` offsets throughout; FTZ-safe E2M1 `2^-15` bit-pack; exact `E8M0` `e<=240`/`241..254`/`255`.

#if __METAL_VERSION__ >= 400

struct T1M5MoeParams {
    long x_ts, x_js, x_cs, x_off;
    long w_es, w_ns, w_ks, w_off;
    uint t, kk, n, k;
    uint e, idx_off, max_items, aux;
};

static inline bool t1_m5_moe_load_item(
    device const uint* sc, constant T1M5MoeParams& P, uint it,
    thread uint& e_out, thread device const uint*& rows_out, thread uint& len_out
) {
    if (it >= sc[0]) return false;
    device const uint* items = sc + 1u;
    e_out = items[3u * it];
    len_out = items[3u * it + 2u];
    rows_out = items + 3u * P.max_items + items[3u * it + 1u];
    return len_out > 0u;
}

static inline uint t1_m5_exp_rows(constant T1M5MoeParams& P, uint own_rows) {
    return (P.w_es != 0l) ? uint(P.w_es) : own_rows;
}

template <typename T, uint BN>
static inline void t1_m5_moe_fill_nan(
    device T* Y, device const uint* rows, uint len, uint n0, uint n_tot, uint tid
) {
    const float qnan = as_type<float>(0x7fc00000u);
    for (uint r = 0u; r < len; ++r) {
        const ulong yb = ulong(rows[r]) * ulong(n_tot);
        for (uint c = tid; c < BN; c += 128u) {
            if (n0 + c < n_tot) Y[yb + ulong(n0 + c)] = t1_from_f32<T>(qnan);
        }
    }
}

// Branchless half2 E2M1 decode (`2^-15`-scaled, preserving `0x0200` `±0.5` under `MathMode::Safe`).
static inline void t1_m5_fp4_unpack_half8_2m15(uint w, threadgroup half* dst) {
    const half2 h04 = as_type<half2>(((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u));
    const half2 h15 = as_type<half2>(((w & 0x00800080u) << 8u)  | ((w & 0x00700070u) << 5u));
    const half2 h26 = as_type<half2>(((w & 0x08000800u) << 4u)  | ((w & 0x07000700u) << 1u));
    const half2 h37 = as_type<half2>((w & 0x80008000u)          | ((w & 0x70007000u) >> 3u));
    *(threadgroup half4*)(dst)      = half4(h04.x, h15.x, h26.x, h37.x);
    *(threadgroup half4*)(dst + 4u) = half4(h04.y, h15.y, h26.y, h37.y);
}

static inline void t1_m5_nvfp4_unpack_half8(uint w, float s_blk, threadgroup half* dst) {
    const half2 h04 = as_type<half2>(((w & 0x00080008u) << 12u) | ((w & 0x00070007u) << 9u));
    const half2 h15 = as_type<half2>(((w & 0x00800080u) << 8u)  | ((w & 0x00700070u) << 5u));
    const half2 h26 = as_type<half2>(((w & 0x08000800u) << 4u)  | ((w & 0x07000700u) << 1u));
    const half2 h37 = as_type<half2>((w & 0x80008000u)          | ((w & 0x70007000u) >> 3u));
    const float2 f04 = float2(h04) * s_blk, f15 = float2(h15) * s_blk;
    const float2 f26 = float2(h26) * s_blk, f37 = float2(h37) * s_blk;
    *(threadgroup half4*)(dst)      = half4(f04.x, f15.x, f26.x, f37.x);
    *(threadgroup half4*)(dst + 4u) = half4(f04.y, f15.y, f26.y, f37.y);
}

// Exact E8M0 * 2^15 scaling across `e <= 240`, `241..254`, and `255` (`MathMode::Safe`).
static inline float t1_m5_mxfp4_scale(float tile_v, uint e) {
    if (e <= 240u) return tile_v * as_type<float>((e + 14u) << 23u);
    if (e < 255u) return (tile_v * 32768.0f) * as_type<float>((e - 1u) << 23u);
    return (tile_v * 32768.0f) * as_type<float>(254u << 23u);
}

static inline void t1_m5_ternary_unpack_half16(uint w, half ha, threadgroup half* dst) {
    const half4 c0 = (half4(as_type<uchar4>(w & 0x03030303u)) - 1.0h) * ha;
    const half4 c1 = (half4(as_type<uchar4>((w >> 2u) & 0x03030303u)) - 1.0h) * ha;
    const half4 c2 = (half4(as_type<uchar4>((w >> 4u) & 0x03030303u)) - 1.0h) * ha;
    const half4 c3 = (half4(as_type<uchar4>((w >> 6u) & 0x03030303u)) - 1.0h) * ha;
    *(threadgroup half4*)(dst)       = half4(c0.x, c1.x, c2.x, c3.x);
    *(threadgroup half4*)(dst + 4u)  = half4(c0.y, c1.y, c2.y, c3.y);
    *(threadgroup half4*)(dst + 8u)  = half4(c0.z, c1.z, c2.z, c3.z);
    *(threadgroup half4*)(dst + 12u) = half4(c0.w, c1.w, c2.w, c3.w);
}

static inline float t1_m5_apply_act(float g, float u, bool is_geglu) {
    if (is_geglu) {
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return (0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)))) * u;
    }
    return ((g < -80.0f) ? 0.0f : (g / (1.0f + fast::exp(-g)))) * u;
}

template <typename T>
static inline void t1_m5_stage_a_moe(
    device const T* A, threadgroup const long* row_base, uint sub, uint k0, long x_cs,
    uint tid, threadgroup half As[32][40]
) {
    const bool a_contig = (x_cs == 1l);
    _Pragma("unroll") for (uint vidx = tid; vidx < 32u * 8u; vidx += 128u) {
        const uint r = vidx >> 3u, c4 = (vidx & 7u) << 2u;
        half4 hv = half4(0.0h);
        if (r < sub) {
            const long rb = row_base[r];
            if (a_contig && ((rb & 3l) == 0l)) {
                hv = half4(float4(*(device const vec<T, 4>*)(A + rb + long(k0 + c4))));
            } else if (a_contig) {
                device const T* ap = A + rb + long(k0 + c4);
                hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                           half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
            } else {
                hv = half4(
                    half(t1_to_f32(A[rb + long(k0 + c4 + 0u) * x_cs])),
                    half(t1_to_f32(A[rb + long(k0 + c4 + 1u) * x_cs])),
                    half(t1_to_f32(A[rb + long(k0 + c4 + 2u) * x_cs])),
                    half(t1_to_f32(A[rb + long(k0 + c4 + 3u) * x_cs])));
            }
        }
        *(threadgroup half4*)(&As[r][c4]) = hv;
    }
}

template <uint TAG>
struct T1M5Fp4Pol { // TAG 2 = Q2_0 (64), TAG 3 = TQ1_0 / TAG 4 = TQ2_0 (256)
    static constant constexpr uint BLK = (TAG == 2u) ? 64u : 256u;
    static constant constexpr uint MASK = BLK - 1u;
    static constant constexpr bool PER_TILE_E8M0 = false;
    static constant constexpr bool POST_ROW_S2 = false;
    struct State { half d; };
    static inline float load_row_s2(device const uint*, ulong, uint) { return 1.0f; }
    static inline void deq16(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* dst, threadgroup uint*
    ) {
        const uint k_seg = k0 + (b_sh << 4u);
        if (col_ok && k_seg < K) {
            if ((k0 & MASK) == 0u) {
                st.d = as_type<half>(((device const ushort*)MT)[col * ulong(K / BLK) + ulong(k_seg / BLK)]);
            }
            t1_m5_ternary_unpack_half16(QS[col * ulong(K >> 4u) + ulong(k_seg >> 4u)], st.d, dst);
        } else { t1_zero_half16(dst); }
    }
};

template <> struct T1M5Fp4Pol<0u> { // MXFP4 (32-weight blocks, per-K-tile E8M0 scale in FP32)
    static constant constexpr bool PER_TILE_E8M0 = true;
    static constant constexpr bool POST_ROW_S2 = false;
    struct State { uchar e1; };
    static inline float load_row_s2(device const uint*, ulong, uint) { return 1.0f; }
    static inline void deq16(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* dst, threadgroup uint* meta_slot
    ) {
        const uint k_seg = k0 + (b_sh << 4u);
        if (col_ok && k_seg < K) {
            if (b_sh == 0u) {
                uint e;
                if ((k0 & 32u) == 0u) {
                    device const ushort* mp = (device const ushort*)MT + col * ulong(K >> 5u) + ulong(k0 >> 5u);
                    if (k0 + 64u <= K) {
                        const packed_ushort2 ee = *reinterpret_cast<device const packed_ushort2*>(mp);
                        e = uint(ee.x) & 0xffu; st.e1 = uchar(ee.y & 0xffu);
                    } else { e = uint(mp[0]) & 0xffu; }
                } else { e = uint(st.e1); }
                *meta_slot = e;
            }
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + col * ulong(K >> 3u) + ulong(k_seg >> 3u));
            t1_m5_fp4_unpack_half8_2m15(pv.x, dst);
            t1_m5_fp4_unpack_half8_2m15(pv.y, dst + 8u);
        } else {
            if (b_sh == 0u) *meta_slot = 127u;
            t1_zero_half16(dst);
        }
    }
};

template <> struct T1M5Fp4Pol<1u> { // NVFP4 (64-weight blocks, post-matmul2d hoisted row_s2)
    static constant constexpr bool PER_TILE_E8M0 = false;
    static constant constexpr bool POST_ROW_S2 = true;
    struct State { uint d4; };
    static inline float load_row_s2(device const uint* MT, ulong col, uint K) {
        return as_type<float>(MT[col * (1ul + ulong(K >> 6u))]);
    }
    static inline void deq16(
        device const uint* QS, device const uint* MT, ulong col, bool col_ok,
        uint k0, uint b_sh, uint K, thread State& st, threadgroup half* dst, threadgroup uint*
    ) {
        const uint k_seg = k0 + (b_sh << 4u);
        if (col_ok && k_seg < K) {
            if ((k0 & 63u) == 0u) st.d4 = MT[col * (1ul + ulong(K >> 6u)) + 1ul + ulong(k0 >> 6u)];
            const uint d_byte = (st.d4 >> (((k_seg >> 4u) & 3u) << 3u)) & 0xffu;
            const float s_blk = t1_fp4_ue4m3_scale_byte(d_byte) * 32768.0f;
            const packed_uint2 pv = *reinterpret_cast<device const packed_uint2*>(
                QS + col * ulong(K >> 3u) + ulong(k_seg >> 3u));
            t1_m5_nvfp4_unpack_half8(pv.x, s_blk, dst);
            t1_m5_nvfp4_unpack_half8(pv.y, s_blk, dst + 8u);
        } else { t1_zero_half16(dst); }
    }
};



template <typename T, uint TAG>
[[kernel]] void t1_m5_fp4_mm32_dense(
    device const T* A [[buffer(0)]], device const uint* QS [[buffer(1)]],
    device const uint* MT [[buffer(2)]], device T* __restrict C [[buffer(3)]],
    constant T1M5GgufParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    typedef T1M5Fp4Pol<TAG> Pol;
    constexpr uint BM = 32u, BN = 64u, BK = 32u, STRIDE = 40u;
    const uint n0 = tg.x * BN, m0 = tg.y * BM, bz = tg.z;
    const long a_base = p.a_off + long(bz) * p.a_bs;
    const ulong c_base = ulong(bz) * ulong(p.m) * ulong(p.n);
    const bool a_contig = (p.a_cs == 1l), full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    alignas(16) threadgroup half As[BM][STRIDE]; // 2,560 B
    alignas(16) threadgroup half Bs[BN][STRIDE]; // 5,120 B
    threadgroup uint meta_sram[BN];              //   256 B -> 7,936 B
    if constexpr (Pol::POST_ROW_S2) {
        if (tid < BN) meta_sram[tid] = (n0 + tid < p.n) ? as_type<uint>(Pol::load_row_s2(MT, ulong(n0 + tid), p.k)) : 0u;
    }

    constexpr auto d_acc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_acc, execution_simdgroups<4>> op_acc;
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto tAs = tensor(&As[0][0], extents<int, 32, 32>(), array<int, 2>{1, 40});
    auto tBs = tensor(&Bs[0][0], extents<int, 32, 64>(), array<int, 2>{1, 40});
    auto cT = op_acc.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBs)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint b_n = tid >> 1u, b_sh = tid & 1u;
    typename Pol::State st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        if (k0 + BK <= p.k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < 32u * 8u; vidx += 128u) {
                const uint r = vidx >> 3u, c4 = (vidx & 7u) << 2u, gm = m0 + r;
                const half4 hv = (full_m || gm < p.m)
                    ? half4(float4(*(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4))))
                    : half4(0.0h);
                *(threadgroup half4*)(&As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += 128u) {
                const uint r = idx >> 5u, c = idx & 31u, gm = m0 + r, gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m && gk < p.k) {
                    const long ia = a_contig ? (a_base + long(gm) * p.a_rs + long(gk))
                                             : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                    v = half(t1_to_f32(A[ia]));
                }
                As[r][c] = v;
            }
        }
        Pol::deq16(QS, MT, ulong(n0 + b_n), n0 + b_n < p.n, k0, b_sh, p.k, st, &Bs[b_n][b_sh << 4u], &meta_sram[b_n]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (Pol::PER_TILE_E8M0) {
            auto tileT = op_mul.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBs)>, float>();
            op_mul.run(tAs, tBs, tileT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tileT.get_capacity(); ++i) {
                if (tileT.is_valid_element(i)) cT[i] += t1_m5_mxfp4_scale(tileT[i], meta_sram[uint(tileT.get_multidimensional_index(i)[0])]);
            }
        } else { op_acc.run(tAs, tBs, cT); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto idx = cT.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]), lc = uint(idx[0]), c = n0 + lc;
            if (r < p.m && c < p.n) {
                float val = cT[i];
                if constexpr (Pol::POST_ROW_S2) val *= as_type<float>(meta_sram[lc]);
                C[c_base + ulong(r) * ulong(p.n) + ulong(c)] = t1_from_f32<T>(val);
            }
        }
    }
}

template <typename T, uint TAG>
[[kernel]] void t1_m5_moe_fp4_mm32_impl(
    device const T* A [[buffer(0)]], device const uint* QS [[buffer(1)]],
    device const uint* MT [[buffer(2)]], device T* __restrict Y [[buffer(4)]],
    constant T1M5MoeParams& P [[buffer(5)]], device const uint* sc [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    typedef T1M5Fp4Pol<TAG> Pol;
    constexpr uint BM = 32u, BN = 64u, BK = 32u, STRIDE = 40u;
    uint e = 0u, len = 0u;
    device const uint* rows = nullptr;
    if (!t1_m5_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) { t1_m5_moe_fill_nan<T, BN>(Y, rows, len, n0, P.n, tid); return; }

    const ulong e_col_base = ulong(e) * ulong(t1_m5_exp_rows(P, P.n));
    alignas(16) threadgroup half As[BM][STRIDE]; // 2,560 B
    alignas(16) threadgroup half Bs[BN][STRIDE]; // 5,120 B
    threadgroup uint meta_sram[BN], row_id[BM];  //   384 B
    threadgroup long row_base[BM];               //   256 B -> 8,320 B
    if constexpr (Pol::POST_ROW_S2) {
        if (tid < BN) meta_sram[tid] = (n0 + tid < P.n) ? as_type<uint>(Pol::load_row_s2(MT, e_col_base + ulong(n0 + tid), P.k)) : 0u;
    }

    constexpr auto d_acc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_acc, execution_simdgroups<4>> op_acc;
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto tAs = tensor(&As[0][0], extents<int, 32, 32>(), array<int, 2>{1, 40});
    auto tBs = tensor(&Bs[0][0], extents<int, 32, 64>(), array<int, 2>{1, 40});
    const uint b_n = tid >> 1u, b_sh = tid & 1u;

    for (uint m_off = 0u; m_off < len; m_off += BM) {
        const uint sub = min(BM, len - m_off);
        if (tid < sub) {
            const uint rid = rows[m_off + tid];
            row_id[tid] = rid;
            row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cT = op_acc.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBs)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        typename Pol::State st;
        for (uint k0 = 0u; k0 < P.k; k0 += BK) {
            t1_m5_stage_a_moe(A, row_base, sub, k0, P.x_cs, tid, As);
            Pol::deq16(QS, MT, e_col_base + ulong(n0 + b_n), n0 + b_n < P.n, k0, b_sh, P.k, st, &Bs[b_n][b_sh << 4u], &meta_sram[b_n]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (Pol::PER_TILE_E8M0) {
                auto tileT = op_mul.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBs)>, float>();
                op_mul.run(tAs, tBs, tileT);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < tileT.get_capacity(); ++i) {
                    if (tileT.is_valid_element(i)) cT[i] += t1_m5_mxfp4_scale(tileT[i], meta_sram[uint(tileT.get_multidimensional_index(i)[0])]);
                }
            } else { op_acc.run(tAs, tBs, cT); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const uint lr = uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
                if (lr < sub && gn < P.n) {
                    float val = cT[i];
                    if constexpr (Pol::POST_ROW_S2) val *= as_type<float>(meta_sram[lc]);
                    Y[ulong(row_id[lr]) * ulong(P.n) + ulong(gn)] = t1_from_f32<T>(val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename T, uint TAG>
[[kernel]] void t1_m5_moe_fp4_mm32_act_impl(
    device const T* A [[buffer(0)]], device const uint* G_QS [[buffer(1)]],
    device const uint* G_MT [[buffer(2)]], device const uint* U_QS [[buffer(3)]],
    device const uint* U_MT [[buffer(4)]], device T* __restrict Y [[buffer(5)]],
    constant T1M5MoeParams& P [[buffer(6)]], device const uint* sc [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    typedef T1M5Fp4Pol<TAG> Pol;
    constexpr uint BM = 32u, BN = 32u, BK = 32u, STRIDE = 40u;
    uint e = 0u, len = 0u;
    device const uint* rows = nullptr;
    if (!t1_m5_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint n0 = tg.x * BN;
    if (n0 >= P.n) return;
    if (e >= P.e) { t1_m5_moe_fill_nan<T, BN>(Y, rows, len, n0, P.n, tid); return; }

    const ulong e_col_base = ulong(e) * ulong(t1_m5_exp_rows(P, P.n));
    const bool is_geglu = (P.aux != 0u);
    alignas(16) threadgroup half As[BM][STRIDE], Bs_g[BN][STRIDE], Bs_u[BN][STRIDE]; // 7,680 B
    threadgroup uint meta_g[BN], meta_u[BN], row_id[BM];                             //   384 B
    threadgroup long row_base[BM];                                                   //   256 B -> 8,320 B
    if constexpr (Pol::POST_ROW_S2) {
        if (tid < BN) {
            const bool ok = (n0 + tid < P.n);
            meta_g[tid] = ok ? as_type<uint>(Pol::load_row_s2(G_MT, e_col_base + ulong(n0 + tid), P.k)) : 0u;
            meta_u[tid] = ok ? as_type<uint>(Pol::load_row_s2(U_MT, e_col_base + ulong(n0 + tid), P.k)) : 0u;
        }
    }

    constexpr auto d_acc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_mul = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_acc, execution_simdgroups<4>> op_acc;
    matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    auto tAs = tensor(&As[0][0], extents<int, 32, 32>(), array<int, 2>{1, 40});
    auto tBg = tensor(&Bs_g[0][0], extents<int, 32, 32>(), array<int, 2>{1, 40});
    auto tBu = tensor(&Bs_u[0][0], extents<int, 32, 32>(), array<int, 2>{1, 40});
    const bool is_up = (tid >= 64u);
    const uint b_n = (tid & 63u) >> 1u, b_sh = tid & 1u;

    for (uint m_off = 0u; m_off < len; m_off += BM) {
        const uint sub = min(BM, len - m_off);
        if (tid < sub) {
            const uint rid = rows[m_off + tid];
            row_id[tid] = rid;
            row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cTg = op_acc.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBg)>, float>();
        auto cTu = op_acc.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBu)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTg.get_capacity(); ++i) if (cTg.is_valid_element(i)) { cTg[i] = 0.0f; cTu[i] = 0.0f; }

        typename Pol::State st;
        for (uint k0 = 0u; k0 < P.k; k0 += BK) {
            t1_m5_stage_a_moe(A, row_base, sub, k0, P.x_cs, tid, As);
            const uint col_l = n0 + b_n;
            if (!is_up) Pol::deq16(G_QS, G_MT, e_col_base + ulong(col_l), col_l < P.n, k0, b_sh, P.k, st, &Bs_g[b_n][b_sh << 4u], &meta_g[b_n]);
            else        Pol::deq16(U_QS, U_MT, e_col_base + ulong(col_l), col_l < P.n, k0, b_sh, P.k, st, &Bs_u[b_n][b_sh << 4u], &meta_u[b_n]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (Pol::PER_TILE_E8M0) {
                auto tG = op_mul.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBg)>, float>();
                op_mul.run(tAs, tBg, tG);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < tG.get_capacity(); ++i) {
                    if (tG.is_valid_element(i)) cTg[i] += t1_m5_mxfp4_scale(tG[i], meta_g[uint(tG.get_multidimensional_index(i)[0])]);
                }
                auto tU = op_mul.get_destination_cooperative_tensor<remove_addrspace_t<decltype(tAs)>, remove_addrspace_t<decltype(tBu)>, float>();
                op_mul.run(tAs, tBu, tU);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < tU.get_capacity(); ++i) {
                    if (tU.is_valid_element(i)) cTu[i] += t1_m5_mxfp4_scale(tU[i], meta_u[uint(tU.get_multidimensional_index(i)[0])]);
                }
            } else { op_acc.run(tAs, tBg, cTg); op_acc.run(tAs, tBu, cTu); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTg.get_capacity(); ++i) {
            if (cTg.is_valid_element(i)) {
                const auto idx = cTg.get_multidimensional_index(i);
                const uint lr = uint(idx[1]), lc = uint(idx[0]), gn = n0 + lc;
                if (lr < sub && gn < P.n) {
                    float g = cTg[i], u = cTu[i];
                    if constexpr (Pol::POST_ROW_S2) { g *= as_type<float>(meta_g[lc]); u *= as_type<float>(meta_u[lc]); }
                    Y[ulong(row_id[lr]) * ulong(P.n) + ulong(gn)] = t1_from_f32<T>(t1_m5_apply_act(g, u, is_geglu));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_M5_FP4_DT(NAME, TAG, T, DTAG)                                                        \
    template [[host_name("t1_m5_fp4_mm32_" #NAME "_" #DTAG)]] [[kernel]] void                      \
        t1_m5_fp4_mm32_dense<T, TAG>(device const T*, device const uint*, device const uint*,      \
            device T* __restrict, constant T1M5GgufParams&, uint3, uint);                          \
    template [[host_name("t1_m5_moe_fp4_mm32_" #NAME "_" #DTAG)]] [[kernel]] void                  \
        t1_m5_moe_fp4_mm32_impl<T, TAG>(device const T*, device const uint*, device const uint*,   \
            device T* __restrict, constant T1M5MoeParams&, device const uint*, uint3, uint);       \
    template [[host_name("t1_m5_moe_fp4_mm32_act_" #NAME "_" #DTAG)]] [[kernel]] void              \
        t1_m5_moe_fp4_mm32_act_impl<T, TAG>(device const T*, device const uint*,                   \
            device const uint*, device const uint*, device const uint*, device T* __restrict,      \
            constant T1M5MoeParams&, device const uint*, uint3, uint);

#define RX_T1_M5_FP4_INST(NAME, TAG) \
    RX_T1_M5_FP4_DT(NAME, TAG, half, f16) RX_T1_M5_FP4_DT(NAME, TAG, bfloat, bf16) RX_T1_M5_FP4_DT(NAME, TAG, float, f32)

RX_T1_M5_FP4_INST(mxfp4, 0u)
RX_T1_M5_FP4_INST(nvfp4, 1u)
RX_T1_M5_FP4_INST(q2_0,  2u)
RX_T1_M5_FP4_INST(tq1_0, 3u)
RX_T1_M5_FP4_INST(tq2_0, 4u)

#endif // __METAL_VERSION__ >= 400
