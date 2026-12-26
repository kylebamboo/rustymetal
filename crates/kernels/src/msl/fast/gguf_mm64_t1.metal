// Tier T1 `BM = 64, BK = 32, NSG = 4` (`NT = 128`, `10,240 B` unioned static SRAM = 3 TGs/core)
// dense GGUF `simdgroup_matrix` GEMM and fused gate+up activation kernels (`ExecMode::Fast`, Lock 2):
//   - `t1_gguf_mm64_<fmt>_<dt>`: `BM=64, BN=64, BK=32, NSG=4` (`2x2` SG layout, `TM=4, TN=4`,
//     16 `simdgroup_float8x8` accs/SG, `As[64][40] + Bs[64][40] = 10,240 B` unioned with
//     `Cs_sg[4][16][36] = 9,216 B`; 2 warp-local `16x32` epilogue passes with `simdgroup_barrier`,
//     0 cross-SG epilogue barriers).
//   - `t1_gguf_mm64_act_<fmt>_<dt>`: fused `[M, K] @ [2*N, K]^T` + SwiGLU (`p.batch == 0`) |
//     GeGLU (`p.batch != 0`) with `BM=64, BN=32` gate+up, `BK=32, NSG=4` (`4x1` M-split,
//     `acc_g[2][4] + acc_u[2][4]` = 16 accs/SG, `As[64][40] + Bs[64][40] = 10,240 B` unioned with
//     `c_sg.{g,u}[4][8][36] = 9,216 B`; 2 warp-local `8x32` passes with `simdgroup_barrier`).
// Depends on `gguf_mm_t1.metal` (`T1GgufParams`) and `gguf_deq_tile_t1.metal`
// (`T1DeqTile<F, 32u>`, `T1DeqDispatch`).

template <typename T, typename F>
[[kernel]] void t1_gguf_mm64_bk32(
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
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;   // 40 halves = 80 B (16B-aligned, 0 bank conflicts)
    constexpr uint CS_STRIDE = 36u;    // 36 floats = 144 B (16B-aligned, 0 bank conflicts)
    constexpr uint BK4 = BK >> 2u;     // 8
    constexpr uint BK4_SHIFT = 3u;
    constexpr uint BK_SHIFT = 5u;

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
            alignas(16) half As[BM][STRIDE];          // 5,120 B
            alignas(16) half Bs[BN][STRIDE];          // 5,120 B -> 10,240 B
        } ab;
        alignas(16) float Cs_sg[NSG][16][CS_STRIDE];  // 9,216 B <= 10,240 B
    } smem;

    const uint sg_m = (sg_id >> 1u) * 32u;
    const uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    _Pragma("unroll") for (uint i = 0u; i < 4u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = half4(float4(av));
            }
        } else if (full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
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

        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // Stream `mb` one `j` at a time to keep VGPR pressure below the spill threshold across all formats.
        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[4];
            _Pragma("unroll") for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                _Pragma("unroll") for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb, acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    // 2 warp-local 16x32 epilogue passes via smem.Cs_sg[sg_id] (0 cross-SG barriers).
    const uint col_base = n0 + sg_n;
    if (col_base >= p.n) return;
    const bool n_vec4 = (n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u);

    _Pragma("unroll") for (uint pass = 0u; pass < 2u; ++pass) {
        const uint row_base = m0 + sg_m + pass * 16u;
        if (row_base >= p.m) break;
        if (pass == 1u) {
            simdgroup_barrier(mem_flags::mem_threadgroup); // Pass 0 drain complete before Pass 1 simdgroup_store
        }
        const uint i0 = pass * 2u;
        _Pragma("unroll") for (uint ii = 0u; ii < 2u; ++ii) {
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i0 + ii][j], &smem.Cs_sg[sg_id][ii * 8u][j * 8u], CS_STRIDE);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // Cs_sg[sg_id] visible to all 32 lanes
        if (n_vec4 && (row_base + 16u <= p.m)) {
            _Pragma("unroll") for (uint v = lane; v < 128u; v += 32u) {
                const uint r = v >> 3u;
                const uint c4 = (v & 7u) << 2u;
                const float4 fv = *(threadgroup const float4*)(&smem.Cs_sg[sg_id][r][c4]);
                *(device vec<T, 4>*)(C + c_base + ulong(row_base + r) * p.n + col_base + c4) = vec<T, 4>(fv);
            }
        } else {
            _Pragma("unroll") for (uint idx = lane; idx < 512u; idx += 32u) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gm = row_base + r;
                const uint gn = col_base + c;
                if (gm < p.m && gn < p.n) {
                    C[c_base + ulong(gm) * p.n + gn] = t1_from_f32<T>(smem.Cs_sg[sg_id][r][c]);
                }
            }
        }
    }
}

// Bench-only dense GGUF GEMM. Each simdgroup computes one 32x16 output tile.
// The BK=64 tile keeps half staging, ascending K groups of eight, and f32 accumulation.
template <typename T, typename F>
[[kernel]] void t1_gguf_mm64x32_bk64(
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
    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u; // 72 halves (144 B)
    constexpr uint CS_STRIDE = 20u;  // 20 floats (80 B)
    constexpr uint BK4 = BK >> 2u;
    constexpr uint BK4_SHIFT = 4u;
    constexpr uint BK_SHIFT = 6u;
    constexpr uint TM = 4u;
    constexpr uint TN = 2u;
    constexpr uint SG_M = TM * 8u;
    constexpr uint SG_N = TN * 8u;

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
            alignas(16) half As[BM][STRIDE];          // 9,216 B
            alignas(16) half Bs[BN][STRIDE];          // 4,608 B -> 13,824 B
        } ab;
        alignas(16) float Cs_sg[NSG][SG_M][CS_STRIDE]; // 10,240 B <= 13,824 B
    } smem;

    const uint sg_m = (sg_id >> 1u) * SG_M;
    const uint sg_n = (sg_id & 1u) * SG_N;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    typename T1DeqDispatch<F, BN, BK, NT, STRIDE>::State deq_st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = half4(float4(av));
            }
        } else if (full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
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

        T1DeqDispatch<F, BN, BK, NT, STRIDE>::run(QS, MT, n0, p.n, 0ul, k0, p.k, tid, deq_st, smem.ab.Bs);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // Stream one transposed weight fragment at a time across the four activation fragments.
        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[TM];
            _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][ks], STRIDE);
            }
            _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[sg_n + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb, acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased Cs_sg
    }

    const uint col_base = n0 + sg_n;
    const uint row_base = m0 + sg_m;
    if (col_base >= p.n || row_base >= p.m) return;
    const bool n_vec4 = (n0 + BN <= p.n) && ((c_base & 3ul) == 0ul) && ((p.n & 3u) == 0u);

    // Each simdgroup drains its output in a single pass through its own scratch.
    _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TN; ++j) {
            simdgroup_store(acc[i][j], &smem.Cs_sg[sg_id][i * 8u][j * 8u], CS_STRIDE);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (n_vec4 && (row_base + SG_M <= p.m)) {
        _Pragma("unroll") for (uint v = lane; v < SG_M * (SG_N / 4u); v += 32u) {
            const uint r = v / (SG_N / 4u);
            const uint c4 = (v % (SG_N / 4u)) * 4u;
            const float4 fv = *(threadgroup const float4*)(&smem.Cs_sg[sg_id][r][c4]);
            *(device vec<T, 4>*)(C + c_base + ulong(row_base + r) * p.n + col_base + c4) = vec<T, 4>(fv);
        }
    } else {
        _Pragma("unroll") for (uint idx = lane; idx < SG_M * SG_N; idx += 32u) {
            const uint gm = row_base + idx / SG_N;
            const uint gn = col_base + idx % SG_N;
            if (gm < p.m && gn < p.n) {
                C[c_base + ulong(gm) * p.n + gn] = t1_from_f32<T>(smem.Cs_sg[sg_id][idx / SG_N][idx % SG_N]);
            }
        }
    }
}

template <typename T, typename F>
[[kernel]] void t1_gguf_mm64_act(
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
    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint STRIDE = BK + 8u;   // 40 halves = 80 B (16B-aligned, 0 bank conflicts)
    constexpr uint CS_STRIDE = 36u;    // 36 floats = 144 B (16B-aligned, 0 bank conflicts)
    constexpr uint BK4 = BK >> 2u;     // 8
    constexpr uint BK4_SHIFT = 3u;
    constexpr uint BK_SHIFT = 5u;

    const uint n0 = tg.x * BN;
    const uint m0 = tg.y * BM;
    if (m0 >= p.m || n0 >= p.n) return;

    const bool is_geglu = (p.batch != 0u);
    const long a_base = p.a_off;
    const bool full_m = (m0 + BM <= p.m);
    const bool a_vec4 = ((a_base & 3l) == 0l) && ((p.a_rs & 3l) == 0l);

    threadgroup union {
        struct {
            alignas(16) half As[BM][STRIDE];              // 5,120 B
            alignas(16) half Bs[2u * BN][STRIDE];         // 5,120 B -> 10,240 B
        } ab;
        struct {
            alignas(16) float g[NSG][8][CS_STRIDE];       // 4,608 B
            alignas(16) float u[NSG][8][CS_STRIDE];       // 4,608 B -> 9,216 B <= 10,240 B
        } c_sg;
    } smem;

    // 4 x 1 M-split: each SG computes 16 rows x 32 cols of gate and up (`16` float8x8 accs/SG).
    const uint sg_m = sg_id * 16u;

    simdgroup_float8x8 acc_g[2][4];
    simdgroup_float8x8 acc_u[2][4];
    _Pragma("unroll") for (uint i = 0u; i < 2u; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Cooperative gate + up dequant: b_row 0..31 = W_gate (SG 0..1), 32..63 = W_up (SG 2..3).
    const uint b_row = tid >> 1u;
    const uint b_sh = tid & 1u;
    const bool is_up = (b_row >= BN);
    const uint col_local = n0 + (b_row & (BN - 1u));
    const bool valid_col = (col_local < p.n);
    const ulong col_w = ulong(col_local) + (is_up ? ulong(p.n) : 0ul);

    typename T1DeqTile<F, BK>::State deq_st;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        const bool full_k = (k0 + BK <= p.k);
        if (full_m && full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
                const vec<T, 4> av = *(device const vec<T, 4>*)(A + a_base + long(m0 + r) * p.a_rs + long(k0 + c4));
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = half4(float4(av));
            }
        } else if (full_k && a_vec4) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BK4; vidx += NT) {
                const uint r = vidx >> BK4_SHIFT;
                const uint c4 = (vidx & (BK4 - 1u)) << 2u;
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
                    v = half(t1_to_f32(A[a_base + long(gm) * p.a_rs + long(gk)]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        T1DeqTile<F, BK>::step(QS, MT, col_w, valid_col, k0, b_sh, p.k, deq_st, &smem.ab.Bs[b_row][0]);

        threadgroup_barrier(mem_flags::mem_threadgroup); // As & Bs ready

        // Stream `mb` one `j` at a time for gate then up (only 3 half8x8 regs live across MMA).
        _Pragma("unroll") for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, &smem.ab.As[sg_m][ks], STRIDE);
            simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][ks], STRIDE);
            _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[j * 8u][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g[0][j], ma0, mb, acc_g[0][j]);
                simdgroup_multiply_accumulate(acc_g[1][j], ma1, mb, acc_g[1][j]);
                simdgroup_load(mb, &smem.ab.Bs[BN + j * 8u][ks], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_u[0][j], ma0, mb, acc_u[0][j]);
                simdgroup_multiply_accumulate(acc_u[1][j], ma1, mb, acc_u[1][j]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading As & Bs before next K-tile or aliased c_sg
    }

    // 2 warp-local 8x32 fused activation passes via smem.c_sg.{g,u}[sg_id] (0 cross-SG barriers).
    const bool n_vec4 = (n0 + BN <= p.n) && ((p.n & 3u) == 0u);

    _Pragma("unroll") for (uint pass = 0u; pass < 2u; ++pass) {
        const uint row_base = m0 + sg_m + pass * 8u;
        if (row_base >= p.m) break;
        if (pass == 1u) {
            simdgroup_barrier(mem_flags::mem_threadgroup); // Pass 0 drain complete before Pass 1 simdgroup_store
        }
        _Pragma("unroll") for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc_g[pass][j], &smem.c_sg.g[sg_id][0][j * 8u], CS_STRIDE);
            simdgroup_store(acc_u[pass][j], &smem.c_sg.u[sg_id][0][j * 8u], CS_STRIDE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // c_sg.{g,u}[sg_id] visible to all 32 lanes
        if (n_vec4 && (row_base + 8u <= p.m)) {
            _Pragma("unroll") for (uint v = lane; v < 64u; v += 32u) {
                const uint r = v >> 3u;
                const uint c4 = (v & 7u) << 2u;
                const float4 gv = *(threadgroup const float4*)(&smem.c_sg.g[sg_id][r][c4]);
                const float4 uv = *(threadgroup const float4*)(&smem.c_sg.u[sg_id][r][c4]);
                float4 act;
                if (is_geglu) {
                    const float4 inner = 0.7978845608028654f * (gv + 0.044715f * gv * gv * gv);
                    act = 0.5f * gv * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                } else {
                    act = select(gv / (1.0f + fast::exp(-gv)), float4(0.0f), gv < -80.0f);
                }
                *(device vec<T, 4>*)(C + ulong(row_base + r) * p.n + n0 + c4) = vec<T, 4>(act * uv);
            }
        } else {
            _Pragma("unroll") for (uint idx = lane; idx < 256u; idx += 32u) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gm = row_base + r;
                const uint gn = n0 + c;
                if (gm < p.m && gn < p.n) {
                    const float g = smem.c_sg.g[sg_id][r][c];
                    const float u = smem.c_sg.u[sg_id][r][c];
                    float act;
                    if (is_geglu) {
                        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                        act = 0.5f * g * (1.0f + fast::tanh(clamp(inner, -15.0f, 15.0f)));
                    } else {
                        act = (g < -80.0f) ? 0.0f : (g / (1.0f + fast::exp(-g)));
                    }
                    C[ulong(gm) * p.n + gn] = t1_from_f32<T>(act * u);
                }
            }
        }
    }
}

#define RX_T1_GGUF_MM64_DT(NAME, F, T, DTAG)                                                       \
    template [[host_name("t1_gguf_mm64_" #NAME "_" #DTAG)]]                                        \
    [[kernel]] void t1_gguf_mm64_bk32<T, F>(                                                       \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm64x32_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_gguf_mm64x32_bk64<T, F>(                                                   \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);                                          \
    template [[host_name("t1_gguf_mm64_act_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_gguf_mm64_act<T, F>(                                                        \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1GgufParams&, uint3, uint, uint, uint);

#define RX_T1_GGUF_MM64_INST(NAME, F)                                                              \
    RX_T1_GGUF_MM64_DT(NAME, F, float, f32)                                                        \
    RX_T1_GGUF_MM64_DT(NAME, F, half, f16)                                                         \
    RX_T1_GGUF_MM64_DT(NAME, F, bfloat, bf16)

RX_T1_GGUF_MM64_INST(q8_0,    T1GgufQ8_0)
RX_T1_GGUF_MM64_INST(q4_k,    T1GgufQ4K)
RX_T1_GGUF_MM64_INST(q6_k,    T1GgufQ6K)
RX_T1_GGUF_MM64_INST(q4_0,    T1GgufQ4_0)
RX_T1_GGUF_MM64_INST(q4_1,    T1GgufQ4_1)
RX_T1_GGUF_MM64_INST(q5_0,    T1GgufQ5L<false>)
RX_T1_GGUF_MM64_INST(q5_1,    T1GgufQ5L<true>)
RX_T1_GGUF_MM64_INST(q2_k,    T1GgufQ2K)
RX_T1_GGUF_MM64_INST(q3_k,    T1GgufQ3K)
RX_T1_GGUF_MM64_INST(q5_k,    T1GgufQ5K)
RX_T1_GGUF_MM64_INST(iq4_nl,  T1GgufIQ4NL)
RX_T1_GGUF_MM64_INST(iq4_xs,  T1GgufIQ4XS)
RX_T1_GGUF_MM64_INST(iq2_xxs, T1GgufIQ2XXS)
RX_T1_GGUF_MM64_INST(iq2_xs,  T1GgufIQ2XS)
RX_T1_GGUF_MM64_INST(iq2_s,   T1GgufIQ2S)
RX_T1_GGUF_MM64_INST(iq1_s,   T1GgufIQ1S)
RX_T1_GGUF_MM64_INST(iq1_m,   T1GgufIQ1M)
RX_T1_GGUF_MM64_INST(iq3_xxs, T1GgufIQ3XXS)
RX_T1_GGUF_MM64_INST(iq3_s,   T1GgufIQ3S)
RX_T1_GGUF_MM64_INST(mxfp4,   T1GgufMXFP4)
RX_T1_GGUF_MM64_INST(nvfp4,   T1GgufNVFP4)
RX_T1_GGUF_MM64_INST(q1_0,    T1GgufQ1_0)
RX_T1_GGUF_MM64_INST(q2_0,    T1GgufQ2_0)
RX_T1_GGUF_MM64_INST(ptq1_0,  T1GgufPTQ1_0)
RX_T1_GGUF_MM64_INST(tq1_0,   T1GgufTQ1_0)
RX_T1_GGUF_MM64_INST(tq2_0,   T1GgufTQ2_0)
