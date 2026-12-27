// Tier T1 batched MoE transposed GGUF simdgroup_matrix backward GEMM (`--fast-train` `dX = dY @ W`).
// Consumes the deterministic `moe_bucket` tile list (`sc`, `bm = 32`) with zero extra sorting:
//   - Computes `Y[row, k] = sum_{n=0..N_w-1} A[row, n] * dequant(W[e, n, k])` for `Q4_K`, `Q4_0`, `MXFP4`.
//   - Emits canonical `NaN` (`0x7fc00000`) for OOB expert buckets `e >= P.e` (including `u32::MAX`).
//   - Tile: `BM = 32, BN_step = 32, BK_out = 64, NSG = 4` (128 threads, `2x2` SG, `TM = 2, TK = 4`).
//   - SRAM: `As[32][40]` (`2,560 B`) + `Bs[32][72]` (`4,608 B`) = `7,168 B` unioned with
//     `Cs_sg[4][256]` + `row_id[32]` (`4,224 B`), plus `row_base[32]` (`256 B`) = `7,424 B <= 8,192 B`.
// Parameter mapping (`T1MoeGatherParams`): `P.n = K_w` (output cols), `P.k = N_w` (contraction rows).

template <typename T, typename F>
[[kernel]] void t1_moe_gguf_mm_t(
    device const T*             A  [[buffer(0)]],
    device const uint*          QS [[buffer(1)]],
    device const uint*          MT [[buffer(2)]],
    device T*                   Y  [[buffer(4)]],
    constant T1MoeGatherParams& P  [[buffer(5)]],
    device const uint*          sc [[buffer(7)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN_STEP = 32u;
    constexpr uint BK_OUT = 64u;
    constexpr uint NSG = 4u;
    constexpr uint NT = NSG * 32u;
    constexpr uint A_STRIDE = BN_STEP + 8u; // 40 halfs
    constexpr uint B_STRIDE = BK_OUT + 8u;  // 72 halfs
    constexpr uint TM = 2u;                 // 16 rows / SG
    constexpr uint TK = 4u;                 // 32 cols / SG
    constexpr uint BN4 = BN_STEP >> 2u;     // 8

    uint e, len;
    device const uint* rows;
    if (!t1_moe_load_item(sc, P, tg.y, e, rows, len)) return;
    const uint k0 = tg.x * BK_OUT;
    if (k0 >= P.n) return;
    if (e >= P.e) {
        t1_moe_fill_nan<T, BK_OUT>(Y, rows, len, k0, P.n, tid, NT);
        return;
    }

    const ulong e_row_base = ulong(e) * ulong(t1_gg_exp_rows(P, P.k));

    threadgroup union {
        struct {
            alignas(16) half As[BM][A_STRIDE];      // 2,560 B
            alignas(16) half Bs[BN_STEP][B_STRIDE]; // 4,608 B
        } ab;
        struct {
            alignas(16) float Cs_sg[NSG][8u * TK * 8u]; // 4,096 B
            uint row_id[BM];                            // 128 B
        } epi;
    } smem;
    threadgroup long row_base[BM];

    if (tid < len) {
        const uint rid = rows[tid];
        row_base[tid] = P.x_off + long(rid / P.kk) * P.x_ts + long(rid % P.kk) * P.x_js;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = (sg_id >> 1u) * (TM * 8u);
    const uint sg_k = (sg_id & 1u) * (TK * 8u);
    const bool a_contig = (P.x_cs == 1);
    const uint b_n = tid >> 2u;
    const uint b_sh = tid & 3u;

    simdgroup_float8x8 acc[TM][TK];
    _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
        _Pragma("unroll") for (uint j = 0u; j < TK; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint n0 = 0u; n0 < P.k; n0 += BN_STEP) {
        const bool full_n = (n0 + BN_STEP <= P.k);
        if (full_n && a_contig) {
            _Pragma("unroll") for (uint vidx = tid; vidx < BM * BN4; vidx += NT) {
                const uint r = vidx >> 3u;
                const uint c4 = (vidx & 7u) << 2u;
                half4 hv = half4(0.0h);
                if (r < len) {
                    const long rb = row_base[r];
                    if ((rb & 3l) == 0l) {
                        const vec<T, 4> av = *(device const vec<T, 4>*)(A + rb + long(n0 + c4));
                        hv = half4(float4(av));
                    } else {
                        device const T* ap = A + rb + long(n0 + c4);
                        hv = half4(half(t1_to_f32(ap[0])), half(t1_to_f32(ap[1])),
                                   half(t1_to_f32(ap[2])), half(t1_to_f32(ap[3])));
                    }
                }
                *(threadgroup half4*)(&smem.ab.As[r][c4]) = hv;
            }
        } else {
            _Pragma("unroll") for (uint idx = tid; idx < BM * BN_STEP; idx += NT) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const uint gn = n0 + c;
                half v = half(0.0h);
                if (r < len && gn < P.k) {
                    v = half(t1_to_f32(A[row_base[r] + long(gn) * P.x_cs]));
                }
                smem.ab.As[r][c] = v;
            }
        }

        const uint row_local = n0 + b_n;
        T1DeqRowT64<F>::step(
            QS, MT, e_row_base + ulong(row_local), row_local < P.k,
            k0, b_sh, P.n, &smem.ab.Bs[b_n][0]);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint ns = 0u; ns < BN_STEP; ns += 8u) {
            simdgroup_half8x8 ma[TM];
            _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
                simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][ns], A_STRIDE);
            }
            _Pragma("unroll") for (uint j = 0u; j < TK; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &smem.ab.Bs[ns][sg_k + j * 8u], B_STRIDE);
                _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb, acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < len) smem.epi.row_id[tid] = rows[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_k = k0 + sg_k;
    if (tile_k < P.n) {
        _Pragma("unroll") for (uint i = 0u; i < TM; ++i) {
            const uint tile_r = sg_m + i * 8u;
            if (tile_r >= len) break;
            _Pragma("unroll") for (uint j = 0u; j < TK; ++j) {
                simdgroup_store(acc[i][j], &smem.epi.Cs_sg[sg_id][j * 8u], TK * 8u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            t1_moe_store_tile<T, TK * 8u>(
                Y, smem.epi.row_id, tile_r, tile_k, len, P.n, &smem.epi.Cs_sg[sg_id][0], lane);
            if (i + 1u < TM) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

#define RX_T1_MOE_GGUF_MM_T_DT(NAME, F, T, DTAG)                                                   \
    template [[host_name("t1_moe_gguf_mm_t_" #NAME "_" #DTAG)]]                                    \
    [[kernel]] void t1_moe_gguf_mm_t<T, F>(                                                        \
        device const T*, device const uint*, device const uint*, device T*,                        \
        constant T1MoeGatherParams&, device const uint*, uint3, uint, uint, uint);

#define RX_T1_MOE_GGUF_MM_T_INST(NAME, F)                                                          \
    RX_T1_MOE_GGUF_MM_T_DT(NAME, F, float, f32)                                                    \
    RX_T1_MOE_GGUF_MM_T_DT(NAME, F, half, f16)                                                     \
    RX_T1_MOE_GGUF_MM_T_DT(NAME, F, bfloat, bf16)

RX_T1_MOE_GGUF_MM_T_INST(q4_k,  T1GgufQ4K)
RX_T1_MOE_GGUF_MM_T_INST(q4_0,  T1GgufQ4_0)
RX_T1_MOE_GGUF_MM_T_INST(mxfp4, T1GgufMXFP4)
