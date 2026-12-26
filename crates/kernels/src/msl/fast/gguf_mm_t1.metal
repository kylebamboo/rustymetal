// Tier T1 fused GGUF simdgroup_matrix GEMM (`ExecMode::Fast`).
// Computes `C [batch, M, N] = A [batch, M, K] @ dequant(W [N, K])^T` in one pass with zero
// intermediate global-memory dequantization buffer:
//   - `mm64` / `mm64_act`: see `gguf_mm64_t1.metal` (128T, `BK = 32`, `10,240 B` SRAM)
//   - `mm32`: 128 threads (4 simdgroups, 2x2 layout), BM = 32, BN = 64, BK = 32 (`7,680 B` SRAM)
//   - `mm16`: 128 threads (4 simdgroups, 2x2 layout), BM = 16, BN = 32, BK = 64 (`6,912 B` SRAM)
//   - Flat bank-conflict-free padded SRAM (`As[BM][BK+8]`, `Bs[BN][BK+8]`) unioned with
//     `Cs[BM][BN]` on mm16 or padded per-SG scratch on mm32 with a coalesced `vec<T, 4>` epilogue
//   - `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` accumulators
//   - Hardware transpose on `Bs` via `simdgroup_load(..., STRIDE, ulong2(0, 0), true)`.

struct T1GgufParams {
    uint m, n, k, batch;
    long a_bs, a_rs, a_cs, a_off;
};

// Drain one 8x32 SIMD-local strip. The padded row stride separates the matrix-store
// banks while keeping each row 16-byte aligned for coalesced float4 loads.
constant constexpr uint T1_GGUF_CS_STRIDE = 36u;

template <typename T>
static inline void t1_gguf_drain_sg_rows(
    device T* C,
    constant T1GgufParams& p,
    ulong c_base,
    uint row_base,
    uint col_base,
    bool n_vec4,
    uint lane,
    threadgroup const float cs[8][T1_GGUF_CS_STRIDE]
) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (n_vec4 && row_base + 8u <= p.m) {
        _Pragma("unroll") for (uint v = lane; v < 64u; v += 32u) {
            const uint r = v >> 3u;
            const uint c4 = (v & 7u) << 2u;
            const float4 fv = *(threadgroup const float4*)(&cs[r][c4]);
            *(device vec<T, 4>*)(C + c_base + ulong(row_base + r) * p.n + col_base + c4) = vec<T, 4>(fv);
        }
    } else {
        _Pragma("unroll") for (uint r = 0u; r < 8u; ++r) {
            const uint gm = row_base + r;
            const uint gn = col_base + lane;
            if (gm < p.m && gn < p.n) {
                C[c_base + ulong(gm) * p.n + gn] = t1_from_f32<T>(cs[r][lane]);
            }
        }
    }
}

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
    constexpr uint STRIDE = BK + 8u; // +8 half padding for bank-conflict-free 8x8 simdgroup loads
    constexpr uint SG_N = (BN >= 16u) ? 2u : 1u;
    constexpr uint SG_M = NSG / SG_N;
    constexpr uint TM = (BM / SG_M) >> 3; // 2 for mm32, 1 for mm16
    constexpr uint TN = (BN / SG_N) >> 3; // 4 for BN=64, 2 for BN=32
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
            alignas(16) half As[BM][STRIDE];
            alignas(16) half Bs[BN][STRIDE];
        } ab;
        alignas(16) float Cs[BM == 16u ? BM : 1u][BN];
        alignas(16) float Cs_sg[NSG][8][T1_GGUF_CS_STRIDE];
    } smem;

    const uint sg_m = ((SG_N == 2u) ? (sg_id >> 1) : sg_id) * (TM * 8u);
    const uint sg_n = ((SG_N == 2u) ? (sg_id & 1u) : 0u) * (TN * 8u);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const bool k_aligned = (p.k % BK == 0u);
    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        const bool full_k = k_aligned || BK <= p.k - k0;
        // Stage A tile [BM, BK] into flat padded half SRAM (zeroing OOB rows/cols to prevent 0*NaN)
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = half4(float4(av));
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
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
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
                smem.ab.As[r][c] = v;
            }
        }

        // Dequantize K-tile directly into Bs[BN][STRIDE]
        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // BK / 8 K-steps of 8 each using hardware 8x8 half->float matrix multiply-accumulate
        // Stream `mb` one `j` at a time to reduce peak VGPR pressure across all formats.
        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma[TM];
            _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
                _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb, acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs
    }

    if constexpr (BM == 32u) {
        static_assert(TN == 4u, "t1_gguf_mm: mm32 epilogue requires TN == 4");
        // Two 8x32 strips per SG. The 4,608 B scratch fits inside the 7,680 B As/Bs union.
        const uint col_base = n0 + sg_n;
        if (col_base >= p.n) return;
        const bool n_vec4 = (n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u);
        _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
            const uint row_base = m0 + sg_m + i * 8u;
            if (row_base >= p.m) break;
            if (i != 0u) simdgroup_barrier(mem_flags::mem_threadgroup); // Previous drain is done.
            _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
                simdgroup_store(acc[i][j], &smem.Cs_sg[sg_id][0][j * 8u], T1_GGUF_CS_STRIDE);
            }
            t1_gguf_drain_sg_rows<T>(C, p, c_base, row_base, col_base, n_vec4, lane, smem.Cs_sg[sg_id]);
        }
    } else {
        // Single-barrier coalesced vec4 epilogue via aliased smem.Cs[BM][BN]
        _Pragma("unroll") for (uint i = 0; i < TM; ++i) {
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8][sg_n + j * 8], BN);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Cs visible to all threads
        if (full_m && (n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u)) {
            constexpr uint BN4 = BN >> 2;
            constexpr uint BN4_SHIFT = (BN == 64u) ? 4u : 3u;
            static_assert((1u << BN4_SHIFT) == BN4, "t1_gguf_mm: BN4 shift mismatch");
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
                const uint r = vidx >> BN4_SHIFT;
                const uint c = (vidx & (BN4 - 1u)) << 2;
                const float4 fv = *(threadgroup const float4*)(&smem.Cs[r][c]);
                *(device vec<T, 4>*)(C + c_base + ulong(m0 + r) * p.n + n0 + c) = vec<T, 4>(fv);
            }
        } else {
            constexpr uint BN_SHIFT = (BN == 64u) ? 6u : 5u;
            static_assert((1u << BN_SHIFT) == BN, "t1_gguf_mm: BN shift mismatch");
            _Pragma("unroll") for (uint idx = tid; idx < BM * BN; idx += NT) {
                const uint r = idx >> BN_SHIFT;
                const uint c = idx & (BN - 1u);
                const uint gm = m0 + r;
                const uint gn = n0 + c;
                if (gm < p.m && gn < p.n) {
                    C[c_base + ulong(gm) * p.n + gn] = t1_from_f32<T>(smem.Cs[r][c]);
                }
            }
        }
    }
}

// Fused `[M, K] @ [2*N, K]^T` + SwiGLU (`p.batch == 0`) / GeGLU (`p.batch != 0`) using
// `BM=16, BN=16, BK=64, NSG=4` `simdgroup_matrix` tiles. Threads 0..63 dequantize `W_gate` into
// `Bs[0..15]` and threads 64..127 dequantize `W_up` into `Bs[16..31]` in parallel (2 barriers/K-tile,
// 2x threadgroup occupancy on N=512 shared experts, and `As` loaded once per K-step).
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
    constexpr uint STRIDE = BK + 8u;
    constexpr uint BK4 = BK >> 2;

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n) return;

    const bool is_geglu = (p.batch != 0u);
    const long a_base = p.a_off;
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    alignas(16) threadgroup half As[BM][STRIDE];
    alignas(16) threadgroup half Bs[2u * BN][STRIDE];
    threadgroup float Cs_g[NSG][64];
    threadgroup float Cs_u[NSG][64];

    const uint sg_m = (sg_id >> 1) * 8u;
    const uint sg_n = (sg_id & 1u) * 8u;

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
                *(threadgroup half4*)(&As[r][c4]) = half4(float4(av));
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
                As[r][c] = v;
            }
        }

        // Parallel dequant: Bs[0..15] = W_gate, Bs[16..31] = W_up
        T1DeqTile<F, BK>::step(QS, MT, ulong(col_w), valid_col, k0, b_sh, p.k, deq_st, &Bs[b_row][0]);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma, mb_g, mb_u;
            simdgroup_load(ma, &As[sg_m][ks], STRIDE);
            simdgroup_load(mb_g, &Bs[sg_n][ks], STRIDE, ulong2(0, 0), true);
            simdgroup_load(mb_u, &Bs[BN + sg_n][ks], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, ma, mb_g, acc_g);
            simdgroup_multiply_accumulate(acc_u, ma, mb_u, acc_u);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_m = m0 + sg_m;
    const uint tile_n = n0 + sg_n;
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
    constexpr uint STRIDE = BK + 8u;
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
            alignas(16) half As[BM][STRIDE];
            alignas(16) half Bs[BN][STRIDE];
        } ab;
        alignas(16) float Cs_sg[NSG][64];
    } smem;

    const uint sg_m = (sg_id >> 1) * 8u;
    const uint sg_n = (sg_id & 1u) * (TN * 8u);

    simdgroup_float8x8 acc[TN];
    _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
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
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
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
                smem.ab.As[r][c] = v;
            }
        }

        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ks = 0; ks < BK; ks += 8) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, &smem.ab.As[sg_m][ks], STRIDE);
            _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    const uint tile_m = m0 + sg_m;
    if (tile_m >= p.m) return;
    _Pragma("unroll") for (uint j = 0; j < TN; ++j) {
        const uint tile_n = n0 + sg_n + j * 8u;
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
RX_T1_GGUF_INST(iq1_s,   T1GgufIQ1S)
RX_T1_GGUF_INST(iq1_m,   T1GgufIQ1M)
RX_T1_GGUF_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_INST(iq3_s,   T1GgufIQ3S)
RX_T1_GGUF_INST(mxfp4, T1GgufMXFP4)
RX_T1_GGUF_INST(nvfp4, T1GgufNVFP4)
RX_T1_GGUF_INST(q1_0, T1GgufQ1_0)
RX_T1_GGUF_INST(q2_0, T1GgufQ2_0)
RX_T1_GGUF_INST(ptq1_0, T1GgufPTQ1_0)
RX_T1_GGUF_INST(tq1_0,  T1GgufTQ1_0)
RX_T1_GGUF_INST(tq2_0,  T1GgufTQ2_0)
