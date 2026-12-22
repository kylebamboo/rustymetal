// Tier T1 fused GGUF simdgroup_matrix GEMM (`ExecMode::Fast`).
// Computes `C [batch, M, N] = A [batch, M, K] @ dequant(W [N, K])^T` in one pass with zero
// intermediate global-memory dequantization buffer:
//   - `mm64`: 256 threads (8 simdgroups, 4x2 layout), BM = 64, BN = 64, BK = 64 (`16.0 KiB` exact SRAM -> 2 TGs/core)
//   - `mm32`: 128 threads (4 simdgroups, 2x2 layout), BM = 32, BN = 64, BK = 32 (`6.0 KiB` SRAM -> 4 TGs/core)
//   - `mm16`: 128 threads (4 simdgroups, 2x2 layout), BM = 16, BN = 32, BK = 64 (`6.0 KiB` SRAM -> 4 TGs/core)
//   - Contiguous `8x8` block-packed SRAM (`As[BM/8][BK/8][64]`, `Bs[BN/8][BK/8][64]`, stride-8
//     `simdgroup_load`, zero `+8` padding) unioned with per-SG epilogue `Cs_sg[NSG][64]`
//   - `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` accumulators
//   - Hardware transpose on `Bs` via `simdgroup_load(..., 8, ulong2(0, 0), true)`.

struct T1GgufParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
};

template <typename T>
static inline void t1_gguf_store_tile(
    simdgroup_float8x8 acc,
    device T* C,
    ulong c_base,
    uint tile_m,
    uint tile_n,
    uint m_total,
    uint n_total,
    threadgroup float* cs,
    uint lane
) {
    simdgroup_store(acc, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
        const uint lr = idx >> 3;
        const uint lc = idx & 7u;
        const uint gm = tile_m + lr;
        const uint gn = tile_n + lc;
        if (gm < m_total && gn < n_total) {
            C[c_base + ulong(gm) * n_total + gn] = t1_from_f32<T>(cs[idx]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <>
inline void t1_gguf_store_tile<float>(
    simdgroup_float8x8 acc,
    device float* C,
    ulong c_base,
    uint tile_m,
    uint tile_n,
    uint m_total,
    uint n_total,
    threadgroup float* cs,
    uint lane
) {
    if (tile_m + 8u <= m_total && tile_n + 8u <= n_total) {
        simdgroup_store(acc, C + c_base + ulong(tile_m) * n_total + tile_n, n_total);
        return;
    }
    simdgroup_store(acc, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
        const uint lr = idx >> 3;
        const uint lc = idx & 7u;
        const uint gm = tile_m + lr;
        const uint gn = tile_n + lc;
        if (gm < m_total && gn < n_total) {
            C[c_base + ulong(gm) * n_total + gn] = cs[idx];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T, typename F, uint BM, uint BN, uint BK, uint NSG>
[[kernel]] void t1_gguf_mm(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NT = NSG * 32u;
    constexpr uint MB = BM >> 3;
    constexpr uint NB = BN >> 3;
    constexpr uint KB = BK >> 3;
    // `mm64` (64x64x64, NSG=8) uses 4M x 2N (`SG_M=4, SG_N=2`, `TM=2, TN=4`);
    // `mm32` (32x64x32, NSG=4) and `mm16` (16x32x64, NSG=4) use 2M x 2N (`SG_M=2, SG_N=2`).
    constexpr uint SG_N = (BN >= 64u || BM < 32u) ? 2u : 1u;
    constexpr uint SG_M = NSG / SG_N;
    constexpr uint TM = (BM / SG_M) >> 3;
    constexpr uint TN = (BN / SG_N) >> 3;
    static_assert(SG_M * SG_N == NSG && TM >= 1u && TN >= 1u, "t1_gguf_mm: invalid SG grid");
    static_assert(SG_M * TM * 8u == BM && SG_N * TN * 8u == BN, "t1_gguf_mm: tile mismatch");
    constexpr uint BK4 = BK >> 2;
    constexpr uint BK4_SHIFT = (BK == 128u) ? 5u : ((BK == 64u) ? 4u : 3u);
    constexpr uint BK_SHIFT  = (BK == 128u) ? 7u : ((BK == 64u) ? 6u : 5u);
    static_assert((1u << BK4_SHIFT) == BK4 && (1u << BK_SHIFT) == BK, "t1_gguf_mm: BK shift mismatch");

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    const uint b = tg.z;
    if (m0 >= p.m || n0 >= p.n || b >= p.batch) return;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong c_base = (ulong(b) * p.m) * p.n;
    const bool a_contig = (p.a_cs == 1);
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[MB][KB][64];
            alignas(16) half Bs[NB][KB][64];
        } ab;
        alignas(16) float Cs_sg[NSG][64];
    } smem;

    const uint sg_mb = ((SG_N == 2u) ? (sg_id >> 1) : sg_id) * TM;
    const uint sg_nb = ((SG_N == 2u) ? (sg_id & 1u) : 0u) * TN;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename T1DeqDispatch<F, BN, BK, NT>::State deq_st;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        // Stage A tile [BM, BK] into contiguous 8x8 half SRAM (zeroing OOB rows/cols to prevent 0*NaN)
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r >> 3][c4 >> 3][((r & 7u) << 3) | (c4 & 7u)]) = half4(float4(av));
            }
        } else if (full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (gm < p.m) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4));
                    hv = half4(float4(av));
                }
                *(threadgroup half4*)(&smem.ab.As[r >> 3][c4 >> 3][((r & 7u) << 3) | (c4 & 7u)]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> BK_SHIFT;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m && gk < p.k) {
                    const long idx_a = a_contig
                        ? (a_base + long(gm) * p.a_rs + long(gk))
                        : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                    v = half(t1_to_f32(A[idx_a]));
                }
                smem.ab.As[r >> 3][c >> 3][((r & 7u) << 3) | (c & 7u)] = v;
            }
        }

        // Dequantize K-tile directly into 8x8 Bs[NB][KB][64]
        T1DeqDispatch<F, BN, BK, NT>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // KB K-steps of 8 each using stride-8 hardware 8x8 half->float matrix multiply-accumulate
        _Pragma("unroll") for (uint kb = 0; kb < KB; ++kb) {
            simdgroup_half8x8 ma[TM];
            simdgroup_half8x8 mb[TN];
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_mb + i][kb][0], 8);
            }
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_load(mb[j], &smem.ab.Bs[sg_nb + j][kb][0], 8, ulong2(0, 0), true);
            }
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    // Per-SG epilogue via aliased smem.Cs_sg[sg_id] (direct simdgroup_store on interior f32 tiles)
    const uint sg_m0 = m0 + sg_mb * 8u;
    const uint sg_n0 = n0 + sg_nb * 8u;
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        const uint tile_m = sg_m0 + i * 8u;
        if (tile_m >= p.m) break;
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            const uint tile_n = sg_n0 + j * 8u;
            if (tile_n >= p.n) break;
            t1_gguf_store_tile<T>(acc[i][j], C, c_base, tile_m, tile_n, p.m, p.n, &smem.Cs_sg[sg_id][0], lane);
        }
    }
}

// Fused `[M, K] @ [2*N, K]^T` + SwiGLU (`p.batch == 0`) / GeGLU (`p.batch != 0`) using
// `BM=16, BN=16, BK=64, NSG=4` `simdgroup_matrix` tiles. Threads 0..63 dequantize `W_gate` into
// `Bs[0..1]` and threads 64..127 dequantize `W_up` into `Bs[2..3]` in parallel.
template <typename T, typename F>
[[kernel]] void t1_gguf_mm16_act(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device T*                C  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint MB = BM >> 3;
    constexpr uint NB2 = (2u * BN) >> 3;
    constexpr uint KB = BK >> 3;
    constexpr uint BK4 = BK >> 2;

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n) return;

    const bool is_geglu = (p.batch != 0u);
    const long a_base = p.a_off;
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    alignas(16) threadgroup half As[MB][KB][64];
    alignas(16) threadgroup half Bs[NB2][KB][64];
    threadgroup float Cs_g[NSG][64];
    threadgroup float Cs_u[NSG][64];

    const uint sg_mb = sg_id >> 1;
    const uint sg_nb = sg_id & 1u;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint b_row = tid >> 2;      // 0..15 = gate, 16..31 = up
    const uint b_sh  = tid & 3u;
    const bool is_up = (b_row >= BN);
    const uint col_local = n0 + (b_row & (BN - 1u));
    const bool valid_col = (col_local < p.n);
    const uint col_w = is_up ? (p.n + col_local) : col_local;

    typename T1DeqTile<F, BK>::State deq_st;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> 4;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&As[r >> 3][c4 >> 3][((r & 7u) << 3) | (c4 & 7u)]) = half4(float4(av));
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 6;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m && gk < p.k) {
                    v = half(t1_to_f32(A[a_base + long(gm) * p.a_rs + long(gk)]));
                }
                As[r >> 3][c >> 3][((r & 7u) << 3) | (c & 7u)] = v;
            }
        }

        // Parallel dequant: Bs[0..1] = W_gate, Bs[2..3] = W_up
        T1DeqTile<F, BK>::step(
            QS, MT, ulong(col_w), valid_col, k0, b_sh, p.k, deq_st,
            Bs[b_row >> 3], (b_row & 7u) << 3
        );

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint kb = 0; kb < KB; ++kb) {
            simdgroup_half8x8 ma, mb_g, mb_u;
            simdgroup_load(ma, &As[sg_mb][kb][0], 8);
            simdgroup_load(mb_g, &Bs[sg_nb][kb][0], 8, ulong2(0, 0), true);
            simdgroup_load(mb_u, &Bs[2u + sg_nb][kb][0], 8, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, ma, mb_g, acc_g);
            simdgroup_multiply_accumulate(acc_u, ma, mb_u, acc_u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_m = m0 + sg_mb * 8u;
    const uint tile_n = n0 + sg_nb * 8u;
    if (tile_m < p.m && tile_n < p.n) {
        simdgroup_store(acc_g, &Cs_g[sg_id][0], 8);
        simdgroup_store(acc_u, &Cs_u[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint lr = idx >> 3;
            const uint lc = idx & 7u;
            const uint gm = tile_m + lr;
            const uint gn = tile_n + lc;
            if (gm < p.m && gn < p.n) {
                const float g = Cs_g[sg_id][idx];
                const float u = Cs_u[sg_id][idx];
                float act;
                if (is_geglu) {
                    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                    act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                } else {
                    act = (g >= -80.0f) ? (g / (1.0f + fast::exp(-g))) : 0.0f;
                }
                C[ulong(gm) * p.n + gn] = t1_from_f32<T>(act * u);
            }
        }
    }
}

// Split-K `mm16` (`BM=16, BN=32, BK=64, NSG=4`) for narrow-N / large-K projections (e.g., Qwen4
// HcMixer `[16, 8192] @ [260, 8192]^T` and `out_proj [16, 4096] @ [2048, 4096]^T`). Splits `K` on
// 256-element GGUF super-block boundaries into `1 << split_shift` partial `float` outputs reduced
// by `t1_gguf_sk_reduce_<dt>`.
template <typename T, typename F>
[[kernel]] void t1_gguf_mm16_sk(
    device const T*          A  [[buffer(0)]],
    device const uint*       QS [[buffer(1)]],
    device const uint*       MT [[buffer(2)]],
    device float*            P  [[buffer(3)]],
    constant T1GgufParams&   p  [[buffer(4)]],
    constant uint&           split_shift [[buffer(5)]],
    uint3                    tg [[threadgroup_position_in_grid]],
    uint                     tid [[thread_index_in_threadgroup]],
    uint                     sg_id [[simdgroup_index_in_threadgroup]],
    uint                     lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint MB = BM >> 3;
    constexpr uint NB = BN >> 3;
    constexpr uint KB = BK >> 3;
    constexpr uint TN = 2u;
    constexpr uint BK4 = BK >> 2;

    const uint splits = 1u << split_shift;
    const uint b = tg.z >> split_shift;
    const uint s = tg.z & (splits - 1u);
    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n || b >= p.batch) return;

    const uint n_sb = p.k >> 8;
    const uint sb_per_split = (n_sb + splits - 1u) >> split_shift;
    const uint sb_start = s * sb_per_split;
    const uint sb_end = min(sb_start + sb_per_split, n_sb);
    const uint k_start = sb_start << 8u;
    const uint k_end = sb_end << 8u;

    const long a_base = p.a_off + long(b) * p.a_bs;
    const ulong p_base = (ulong(s) * p.batch + b) * p.m * p.n;
    const bool a_contig = (p.a_cs == 1);
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = a_contig && ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[MB][KB][64];
            alignas(16) half Bs[NB][KB][64];
        } ab;
        alignas(16) float Cs_sg[NSG][64];
    } smem;

    const uint sg_mb = sg_id >> 1;
    const uint sg_nb = (sg_id & 1u) * TN;

    simdgroup_float8x8 acc[TN];
    _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    typename T1DeqDispatch<F, BN, BK, NT>::State deq_st;
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        if (a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> 4;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const uint gm = m0 + r;
                half4 hv = half4(0.0h);
                if (full_m || gm < p.m) {
                    const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(gm) * p.a_rs + long(k0 + c4));
                    hv = half4(float4(av));
                }
                *(threadgroup half4*)(&smem.ab.As[r >> 3][c4 >> 3][((r & 7u) << 3) | (c4 & 7u)]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BK; idx += NT) {
                const uint r = idx >> 6;
                const uint c = idx & (BK - 1u);
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                half v = half(0.0h);
                if (gm < p.m) {
                    const long idx_a = a_contig
                        ? (a_base + long(gm) * p.a_rs + long(gk))
                        : (a_base + long(gm) * p.a_rs + long(gk) * p.a_cs);
                    v = half(t1_to_f32(A[idx_a]));
                }
                smem.ab.As[r >> 3][c >> 3][((r & 7u) << 3) | (c & 7u)] = v;
            }
        }

        T1DeqDispatch<F, BN, BK, NT>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint kb = 0; kb < KB; ++kb) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, &smem.ab.As[sg_mb][kb][0], 8);
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_nb + j][kb][0], 8, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_m = m0 + sg_mb * 8u;
    if (tile_m >= p.m) return;
    _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
        const uint tile_n = n0 + (sg_nb + j) * 8u;
        if (tile_n >= p.n) break;
        t1_gguf_store_tile<float>(acc[j], P, p_base, tile_m, tile_n, p.m, p.n, &smem.Cs_sg[sg_id][0], lane);
    }
}

template <typename T>
[[kernel]] void t1_gguf_sk_reduce(
    device const float* P      [[buffer(0)]],
    device T*           C      [[buffer(1)]],
    constant uint&      total  [[buffer(2)]],
    constant uint&      splits [[buffer(3)]],
    uint                gid    [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        acc += P[ulong(s) * total + gid];
    }
    C[gid] = t1_from_f32<T>(acc);
}

template [[host_name("t1_gguf_sk_reduce_f32")]]
[[kernel]] void t1_gguf_sk_reduce<float>(device const float*, device float*, constant uint&, constant uint&, uint);
template [[host_name("t1_gguf_sk_reduce_f16")]]
[[kernel]] void t1_gguf_sk_reduce<half>(device const float*, device half*, constant uint&, constant uint&, uint);
template [[host_name("t1_gguf_sk_reduce_bf16")]]
[[kernel]] void t1_gguf_sk_reduce<bfloat>(device const float*, device bfloat*, constant uint&, constant uint&, uint);

#define RX_T1_GGUF_DT(NAME, F, T, DTAG)                                                            \
    template [[host_name("t1_gguf_mm64_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 64, 64, 64, 8>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm32_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 32, 64, 32, 4>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm16_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm<T, F, 16, 32, 64, 4>(                                               \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm16_sk_" #NAME "_" #DTAG)]]                                     \
    [[kernel]] void t1_gguf_mm16_sk<T, F>(                                                         \
        device const T*, device const uint*, device const uint*, device float*,                    \
        constant T1GgufParams&, constant uint&, uint3, uint, uint, uint);                          \
    template [[host_name("t1_gguf_mm16_act_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_gguf_mm16_act<T, F>(                                                        \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);

#define RX_T1_GGUF_INST(NAME, F)                                                                   \
    RX_T1_GGUF_DT(NAME, F, float, f32)                                                             \
    RX_T1_GGUF_DT(NAME, F, half, f16)                                                              \
    RX_T1_GGUF_DT(NAME, F, bfloat, bf16)

RX_T1_GGUF_INST(q8_0,   T1GgufQ8_0)
RX_T1_GGUF_INST(q4_k,   T1GgufQ4K)
RX_T1_GGUF_INST(q6_k,   T1GgufQ6K)
RX_T1_GGUF_INST(q4_0,   T1GgufQ4_0)
RX_T1_GGUF_INST(q4_1,   T1GgufQ4_1)
RX_T1_GGUF_INST(q5_0,   T1GgufQ5L<false>)
RX_T1_GGUF_INST(q5_1,   T1GgufQ5L<true>)
RX_T1_GGUF_INST(q2_k,   T1GgufQ2K)
RX_T1_GGUF_INST(q3_k,   T1GgufQ3K)
RX_T1_GGUF_INST(q5_k,   T1GgufQ5K)
RX_T1_GGUF_INST(iq4_nl, T1GgufIQ4NL)
RX_T1_GGUF_INST(iq4_xs, T1GgufIQ4XS)
RX_T1_GGUF_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_GGUF_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_GGUF_INST(iq2_s,   T1GgufIQ2S)
RX_T1_GGUF_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_INST(iq3_s,   T1GgufIQ3S)
RX_T1_GGUF_INST(mxfp4, T1GgufMXFP4)
RX_T1_GGUF_INST(nvfp4, T1GgufNVFP4)
RX_T1_GGUF_INST(q1_0, T1GgufQ1_0)
RX_T1_GGUF_INST(q2_0, T1GgufQ2_0)
RX_T1_GGUF_INST(ptq1_0, T1GgufPTQ1_0)
