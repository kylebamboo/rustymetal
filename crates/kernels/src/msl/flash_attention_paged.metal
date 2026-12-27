// Bit-exact (T2) paged FlashAttention kernels (`Prim::FlashAttentionPaged`).
// Twin of `reference::flash_attention::flash_row_segments` over paged KV pools
// `[num_blocks, Hkv, block_size, D]` with per-sequence `BlockTable[B, max_blocks]`,
// `SeqLens[B]`, and `Offsets[B]`. Reuses `flash_attention.metal` constants, warp
// reductions, and `flash_combine_{f32,f16,bf16}` verbatim.
//
// Invariant I1: key j is visible to row i of sequence b iff
//   j < min(Offsets[b] + i + 1, SeqLens[b]) && (j / block_size) < max_blocks && phys < num_blocks.
// Stale tail rows beyond SeqLens[b] and out-of-bounds blocks are never read.

struct RxFlashPagedParams {
    uint b;
    uint h;
    uint hkv;
    uint tq;
    uint d;
    uint num_blocks;
    uint block_size;
    uint max_blocks;
    uint nseg;   // decode: max_nseg across batch (partials stride per row); prefill: max_nseg
    uint mode;   // decode: 0 = write partials, 1 = final output (max_nseg == 1)
    float scale; // already rounded to activation dtype T: R(scale)
};

// Decode: grid (max_nseg, ceil(G * Tq / R), B * Hkv) threadgroups of RX_FL_NT (128).
// Segments past SeqLens[b] skip K/V loads (m = -inf, l = 0) and merge cleanly in `flash_combine`.
template <typename T, typename KV, uint R, uint DC>
static void rx_fp_decode_body(device const typename T::bits* Q,
                              device const typename KV::bits* K,
                              device const typename KV::bits* V,
                              device const uint* BlockTable,
                              device const uint* SeqLens,
                              device const uint* Offsets,
                              device typename T::bits* O,
                              device float* part,
                              constant RxFlashPagedParams& P,
                              uint3 tg, uint t,
                              threadgroup float (*qs)[RX_FL_QW(DC)],
                              threadgroup float (*ps)[RX_FL_S],
                              threadgroup float (*al)[RX_FL_NB],
                              threadgroup float* mg,
                              threadgroup uint* rw) {
    constexpr uint KR = (R + RX_FL_SG - 1) / RX_FL_SG;
    constexpr uint KU = 8u;
    const uint lane = t % RX_SIMD, sg = t / RX_SIMD;
    const uint G = P.h / P.hkv, rows = G * P.tq, b = tg.z / P.hkv, hk = tg.z % P.hkv;
    const uint r0 = tg.y * R, nr = min(R, rows - r0), D = P.d;
    const uint seq_len = SeqLens[b], off = Offsets[b];
    const uint js = tg.x * RX_FL_S;
    #define RX_FP_GROW(r) ((ulong(b) * P.h + hk * G + (r0 + (r)) / P.tq) * P.tq + (r0 + (r)) % P.tq)

    if (js >= seq_len) {
        if (P.mode == 0u) {
            _Pragma("unroll") for (uint c = 0; c < DC; ++c) {
                const uint dd = t + RX_FL_NT * c;
                if (dd >= D) break;
                _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                    if (r >= nr) continue;
                    device float* pp = part + (RX_FP_GROW(r) * P.nseg + tg.x) * (D + 2u);
                    if (dd == 0u) {
                        pp[0] = -INFINITY;
                        pp[1] = 0.0f;
                    }
                    pp[2u + dd] = 0.0f;
                }
            }
        } else {
            _Pragma("unroll") for (uint c = 0; c < DC; ++c) {
                const uint dd = t + RX_FL_NT * c;
                if (dd >= D) break;
                _Pragma("unroll") for (uint r = 0; r < R; ++r)
                    if (r < nr) O[RX_FP_GROW(r) * D + dd] = T::store(0.0f / 0.0f);
            }
        }
        return;
    }

    for (uint e = t; e < nr * D; e += RX_FL_NT) {
        qs[e / D][e % D] = T::load(Q[RX_FP_GROW(e / D) * D + e % D]);
    }
    float Mr[KR], Lr[KR];
    _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
        Mr[k] = -INFINITY;
        Lr[k] = 0.0f;
        if (lane == 0 && sg + RX_FL_SG * k < R) mg[(sg + RX_FL_SG * k) * 6 + 3] = 0.0f;
    }
    uint vis_end[R];
    float Og[R][DC];
    _Pragma("unroll") for (uint r = 0; r < R; ++r) {
        vis_end[r] = r < nr ? min(off + (r0 + r) % P.tq + 1u, seq_len) : 0u;
        _Pragma("unroll") for (uint c = 0; c < DC; ++c) Og[r][c] = 0.0f;
    }
    device const uint* bt_row = BlockTable + ulong(b) * P.max_blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Scores of key js + t for every row
    {
        const uint j = js + t;
        const uint bi = j / P.block_size;
        const uint phys = (j < seq_len && bi < P.max_blocks) ? bt_row[bi] : P.num_blocks;
        rw[t] = phys;
        float acc[R];
        bool vis[R];
        bool any = false;
        _Pragma("unroll") for (uint r = 0; r < R; ++r) {
            vis[r] = phys < P.num_blocks && j < vis_end[r];
            any = any || vis[r];
            acc[r] = 0.0f;
        }
        if (any) {
            device const typename KV::bits* kr =
                K + ((ulong(phys) * P.hkv + hk) * P.block_size + (j % P.block_size)) * D;
            const uint dfull = D - D % KU;
            for (uint d0 = 0; d0 < dfull; d0 += KU) {
                float kv[KU];
                _Pragma("unroll") for (uint u = 0; u < KU; ++u) kv[u] = KV::load(kr[d0 + u]);
                _Pragma("unroll") for (uint u = 0; u < KU; ++u) {
                    _Pragma("unroll") for (uint r = 0; r < R; ++r) acc[r] = fma(qs[r][d0 + u], kv[u], acc[r]);
                }
            }
            for (uint dd = dfull; dd < D; ++dd) {
                const float kv = KV::load(kr[dd]);
                _Pragma("unroll") for (uint r = 0; r < R; ++r) acc[r] = fma(qs[r][dd], kv, acc[r]);
            }
        }
        _Pragma("unroll") for (uint r = 0; r < R; ++r) {
            float s = -INFINITY;
            if (vis[r]) {
                s = rx_round<T>(acc[r]);
                s = rx_round<T>(s * P.scale);
                s = rx_round<T>(s == 0.0f ? 0.0f : s);
                s = rx_flush(s);
            }
            ps[r][t] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Online softmax over the segment's blocks, one simdgroup per row
    _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
        const uint r = sg + RX_FL_SG * k;
        if (r >= nr) continue;
        float m = -INFINITY, l = 0.0f;
        for (uint blk = 0; blk < RX_FL_NB; ++blk) {
            const uint j = js + blk * RX_FL_B + lane;
            const float s = ps[r][blk * RX_FL_B + lane];
            const float mb = rx_fl_simd_max(s);
            if (mb == -INFINITY) {
                if (lane == 0) al[r][blk] = as_type<float>(RX_FL_SKIP);
                continue;
            }
            const float mn = rx_max(m, mb);
            const float a = rx_exp(m - mn);
            const float p = j < seq_len ? rx_exp(s - mn) : 0.0f;
            ps[r][blk * RX_FL_B + lane] = p;
            l = fma(l, a, rx_fl_simd_sum(p));
            if (lane == 0) al[r][blk] = a;
            m = mn;
        }
        if (lane == 0) {
            mg[r * 6 + 4] = m;
            mg[r * 6 + 5] = l;
            if (m == -INFINITY) {
                mg[r * 6 + 2] = 1.0f;
            } else {
                const float mn = rx_max(Mr[k], m);
                const float a = rx_exp(Mr[k] - mn), c = rx_exp(m - mn);
                Lr[k] = fma(Lr[k], a, l * c);
                Mr[k] = mn;
                mg[r * 6 + 0] = a;
                mg[r * 6 + 1] = c;
                mg[r * 6 + 2] = 0.0f;
                mg[r * 6 + 3] = Lr[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Block chains (step 2.8) for dims t + 128 c, then partials store or direct merge
    const uint nk = min(seq_len - js, RX_FL_S);
    _Pragma("unroll") for (uint c = 0; c < DC; ++c) {
        const uint dd = t + RX_FL_NT * c;
        if (dd >= D) break;
        float Os[R];
        _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = 0.0f;
        for (uint blk = 0; blk < RX_FL_NB && blk * RX_FL_B < nk; ++blk) {
            const uint jb = js + blk * RX_FL_B, je = min(nk - blk * RX_FL_B, RX_FL_B);
            bool live[R];
            float keep[R];
            bool full = true;
            bool anyl = false;
            _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                live[r] = r < nr && as_type<uint>(al[r][blk]) != RX_FL_SKIP;
                anyl = anyl || live[r];
                keep[r] = Os[r];
                Os[r] = Os[r] * al[r][blk];
                full = full && (!live[r] || jb + je <= vis_end[r]);
            }
            if (!anyl) {
                _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = keep[r];
                continue;
            }
            if (full && je == RX_FL_B) {
                for (uint h0 = 0; h0 < RX_FL_B; h0 += 8u) {
                    float vv[8];
                    _Pragma("unroll") for (uint u = 0; u < 8u; ++u) {
                        const uint j = jb + h0 + u;
                        const uint phys = rw[blk * RX_FL_B + h0 + u];
                        vv[u] = phys < P.num_blocks
                            ? KV::load(V[((ulong(phys) * P.hkv + hk) * P.block_size + (j % P.block_size)) * D + dd])
                            : 0.0f;
                    }
                    _Pragma("unroll") for (uint u = 0; u < 8u; ++u) {
                        _Pragma("unroll") for (uint r = 0; r < R; ++r)
                            Os[r] = fma(ps[r][blk * RX_FL_B + h0 + u], vv[u], Os[r]);
                    }
                }
            } else {
                for (uint u = 0; u < je; ++u) {
                    const uint j = jb + u;
                    const uint phys = rw[blk * RX_FL_B + u];
                    const float v = phys < P.num_blocks
                        ? KV::load(V[((ulong(phys) * P.hkv + hk) * P.block_size + (j % P.block_size)) * D + dd])
                        : 0.0f;
                    _Pragma("unroll") for (uint r = 0; r < R; ++r)
                        if (j < vis_end[r]) Os[r] = fma(ps[r][blk * RX_FL_B + u], v, Os[r]);
                }
            }
            _Pragma("unroll") for (uint r = 0; r < R; ++r) Os[r] = live[r] ? Os[r] : keep[r];
        }
        _Pragma("unroll") for (uint r = 0; r < R; ++r) {
            if (r >= nr) continue;
            if (P.mode == 0u) {
                device float* pp = part + (RX_FP_GROW(r) * P.nseg + tg.x) * (D + 2u);
                if (dd == 0u) {
                    pp[0] = mg[r * 6 + 4];
                    pp[1] = mg[r * 6 + 5];
                }
                pp[2u + dd] = Os[r];
            } else if (mg[r * 6 + 2] == 0.0f) {
                Og[r][c] = fma(Og[r][c], mg[r * 6 + 0], Os[r] * mg[r * 6 + 1]);
            }
        }
    }
    if (P.mode != 0u) {
        _Pragma("unroll") for (uint c = 0; c < DC; ++c) {
            const uint dd = t + RX_FL_NT * c;
            _Pragma("unroll") for (uint r = 0; r < R; ++r)
                if (r < nr && dd < D) O[RX_FP_GROW(r) * D + dd] = T::store(Og[r][c] / mg[r * 6 + 3]);
        }
    }
    #undef RX_FP_GROW
}

template <typename T, typename KV, uint R, uint DC>
[[kernel]] void flash_paged_decode(device const typename T::bits*  Q          [[buffer(0)]],
                                   device const typename KV::bits* K          [[buffer(1)]],
                                   device const typename KV::bits* V          [[buffer(2)]],
                                   device const uint*              BlockTable [[buffer(3)]],
                                   device const uint*              SeqLens    [[buffer(4)]],
                                   device const uint*              Offsets    [[buffer(5)]],
                                   device typename T::bits*        O          [[buffer(6)]],
                                   constant RxFlashPagedParams&    P          [[buffer(7)]],
                                   device float*                   part       [[buffer(8)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   uint3 lt [[thread_position_in_threadgroup]]) {
    RX_FL_TG_MEM(R, DC)
    rx_fp_decode_body<T, KV, R, DC>(Q, K, V, BlockTable, SeqLens, Offsets, O, part, P, tg, lt.x, qs, ps, al, mg, rw);
}

// Prefill (Tq > 4): register-tiled schedule mirroring `flash_attention_prefill.metal`.
// Uses distinct RX_FPT_* macros so `full_source()` never collides with `flash_attention_prefill.metal`.
#define RX_FPT_NT 256
#define RX_FPT_NT_F32 128
#define RX_FPT_R 16
#define RX_FPT_KC 64u
#define RX_FPT_R_WIDE 8
#define RX_FPT_KC_WIDE 128u

#define RX_FPT_TG_MEM(R, DP, KC) \
    threadgroup float qs[R][DP]; \
    threadgroup float ps[R][KC]; \
    threadgroup float al[R][RX_FL_NB]; \
    threadgroup float mg[R * 6]; \
    threadgroup uint rw[KC];

template <typename T, typename KV, uint R, uint DC, uint NT, uint KC>
static void rx_fpt_body(device const typename T::bits* Q,
                        device const typename KV::bits* K,
                        device const typename KV::bits* V,
                        device const uint* BlockTable,
                        device const uint* SeqLens,
                        device const uint* Offsets,
                        device typename T::bits* O,
                        constant RxFlashPagedParams& P,
                        uint2 tg, uint2 lt,
                        threadgroup float (*qs)[128u * DC],
                        threadgroup float (*ps)[KC],
                        threadgroup float (*al)[RX_FL_NB],
                        threadgroup float* mg,
                        threadgroup uint* rw) {
    constexpr uint DP = 128u * DC;
    constexpr uint QR = 4u;
    constexpr uint SK = R * KC / (QR * NT);
    constexpr uint KH = KC / SK;
    constexpr uint NCH = RX_FL_S / KC;
    constexpr uint BPC = KC / RX_FL_B;
    constexpr uint NSG = NT / RX_SIMD;
    constexpr uint KR = R / NSG;
    constexpr uint DX = DP / 4u;
    constexpr uint PR = R * DX / NT;
    constexpr uint QU = 8u;
    static_assert((R / PR) * DX == NT && (R / QR) * KH == NT && NCH * KC == RX_FL_S && KR * NSG == R, "tiles");

    const uint t = lt.x, lane = t % RX_SIMD, sg = t / RX_SIMD;
    const uint G = P.h / P.hkv, rows = G * P.tq, bz = tg.y, b = bz / P.hkv, hk = bz % P.hkv;
    const uint r0 = tg.x * R, nr = min(R, rows - r0), D = P.d;
    const uint seq_len = SeqLens[b], off = Offsets[b];
    device const uint* bt_row = BlockTable + ulong(b) * P.max_blocks;
    #define RX_FPT_GROW(r) ((ulong(b) * P.h + hk * G + (r0 + (r)) / P.tq) * P.tq + (r0 + (r)) % P.tq)

    const uint r1 = r0 + nr - 1u;
    const bool wrap = r0 / P.tq != r1 / P.tq;
    const uint pmax = off + (wrap ? P.tq - 1u : r1 % P.tq);
    const uint max_vis = min(pmax + 1u, seq_len);
    const uint hi = (max_vis + RX_FL_S - 1u) / RX_FL_S;

    for (uint e = t; e < R * DP; e += NT) {
        const uint r = e / DP, dd = e % DP;
        qs[r][dd] = (r < nr && dd < D) ? T::load(Q[RX_FPT_GROW(r) * D + dd]) : 0.0f;
    }
    float Mr[KR], Lr[KR], ms[KR], ls[KR];
    _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
        Mr[k] = -INFINITY;
        Lr[k] = 0.0f;
        if (lane == 0) mg[(sg + NSG * k) * 6 + 3] = 0.0f;
    }
    const uint kx = t % KH, qy = t / KH, dx = t % DX, ry = t / DX, d0 = 4u * dx;
    uint qvis[QR], pvis[PR];
    bool prow[PR];
    float Og[PR][4], Os[PR][4];
    _Pragma("unroll") for (uint i = 0; i < QR; ++i)
        qvis[i] = QR * qy + i < nr ? min(off + (r0 + QR * qy + i) % P.tq + 1u, seq_len) : 0u;
    _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
        prow[i] = PR * ry + i < nr;
        pvis[i] = prow[i] ? min(off + (r0 + PR * ry + i) % P.tq + 1u, seq_len) : 0u;
        _Pragma("unroll") for (uint c = 0; c < 4; ++c) Og[i][c] = 0.0f;
    }
    const bool dact = d0 < D;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint seg = 0u; seg < hi; ++seg) {
        const uint js = seg * RX_FL_S;
        const uint nch = min(NCH, (seq_len - js + KC - 1u) / KC);
        _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
            ms[k] = -INFINITY;
            ls[k] = 0.0f;
        }
        _Pragma("unroll") for (uint i = 0; i < PR; ++i)
            _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = 0.0f;

        for (uint ch = 0; ch < nch; ++ch) {
            const uint jc = js + ch * KC;
            for (uint e = t; e < KC; e += NT) {
                const uint je_k = jc + e;
                const uint bi = je_k / P.block_size;
                rw[e] = (je_k < seq_len && bi < P.max_blocks) ? bt_row[bi] : P.num_blocks;
            }
            // 1. Scores
            {
                bool vk[QR][SK];
                bool h_any[SK];
                bool any = false;
                float ac[QR][SK];
                device const typename KV::bits* kr[SK];
                _Pragma("unroll") for (uint h = 0; h < SK; ++h) {
                    const uint j = jc + kx + KH * h;
                    const uint bi = j / P.block_size;
                    const uint phys = (j < seq_len && bi < P.max_blocks) ? bt_row[bi] : P.num_blocks;
                    kr[h] = phys < P.num_blocks
                        ? (K + ((ulong(phys) * P.hkv + hk) * P.block_size + (j % P.block_size)) * D)
                        : K;
                    h_any[h] = false;
                    _Pragma("unroll") for (uint i = 0; i < QR; ++i) {
                        vk[i][h] = phys < P.num_blocks && j < qvis[i];
                        h_any[h] = h_any[h] || vk[i][h];
                        any = any || vk[i][h];
                        ac[i][h] = 0.0f;
                    }
                }
                if (any) {
                    const uint dfull = D - D % QU;
                    for (uint dq = 0; dq < dfull; dq += QU) {
                        float x[SK][QU];
                        _Pragma("unroll") for (uint h = 0; h < SK; ++h) {
                            if (h_any[h]) {
                                _Pragma("unroll") for (uint u = 0; u < QU; ++u) x[h][u] = KV::load(kr[h][dq + u]);
                            } else {
                                _Pragma("unroll") for (uint u = 0; u < QU; ++u) x[h][u] = 0.0f;
                            }
                        }
                        _Pragma("unroll") for (uint u = 0; u < QU; ++u) {
                            _Pragma("unroll") for (uint i = 0; i < QR; ++i) {
                                const float q = qs[QR * qy + i][dq + u];
                                _Pragma("unroll") for (uint h = 0; h < SK; ++h) ac[i][h] = fma(q, x[h][u], ac[i][h]);
                            }
                        }
                    }
                    for (uint dd = dfull; dd < D; ++dd) {
                        float x[SK];
                        _Pragma("unroll") for (uint h = 0; h < SK; ++h)
                            x[h] = h_any[h] ? KV::load(kr[h][dd]) : 0.0f;
                        _Pragma("unroll") for (uint i = 0; i < QR; ++i)
                            _Pragma("unroll") for (uint h = 0; h < SK; ++h) ac[i][h] = fma(qs[QR * qy + i][dd], x[h], ac[i][h]);
                    }
                }
                _Pragma("unroll") for (uint i = 0; i < QR; ++i) {
                    _Pragma("unroll") for (uint h = 0; h < SK; ++h) {
                        float s = -INFINITY;
                        if (vk[i][h]) {
                            s = rx_round<T>(ac[i][h]);
                            s = rx_round<T>(s * P.scale);
                            s = rx_round<T>(s == 0.0f ? 0.0f : s);
                            s = rx_flush(s);
                        }
                        ps[QR * qy + i][kx + KH * h] = s;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Online softmax over chunk blocks
            _Pragma("unroll") for (uint k = 0; k < KR; ++k) {
                const uint r = sg + NSG * k;
                if (r >= nr) continue;
                float m = ms[k], l = ls[k];
                for (uint bb = 0; bb < BPC; ++bb) {
                    const uint blk = ch * BPC + bb, j = jc + bb * RX_FL_B + lane;
                    const float s = ps[r][bb * RX_FL_B + lane];
                    const float mb = rx_fl_simd_max(s);
                    if (mb == -INFINITY) {
                        if (lane == 0) al[r][blk] = as_type<float>(RX_FL_SKIP);
                        continue;
                    }
                    const float mn = rx_max(m, mb);
                    const float a = rx_exp(m - mn);
                    const float p = j < seq_len ? rx_exp(s - mn) : 0.0f;
                    ps[r][bb * RX_FL_B + lane] = p;
                    l = fma(l, a, rx_fl_simd_sum(p));
                    if (lane == 0) al[r][blk] = a;
                    m = mn;
                }
                ms[k] = m;
                ls[k] = l;
                if (ch + 1u == nch && lane == 0) {
                    if (m == -INFINITY) {
                        mg[r * 6 + 2] = 1.0f;
                    } else {
                        const float mn = rx_max(Mr[k], m);
                        const float a = rx_exp(Mr[k] - mn), c = rx_exp(m - mn);
                        Lr[k] = fma(Lr[k], a, l * c);
                        Mr[k] = mn;
                        mg[r * 6 + 0] = a;
                        mg[r * 6 + 1] = c;
                        mg[r * 6 + 2] = 0.0f;
                        mg[r * 6 + 3] = Lr[k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Block chains (step 2.8) of PR rows x 4 dims
            for (uint bb = 0; bb < BPC && dact; ++bb) {
                const uint blk = ch * BPC + bb, jb = jc + bb * RX_FL_B;
                if (jb >= seq_len) break;
                const uint je = min(seq_len - jb, RX_FL_B);
                bool live[PR];
                bool full = je == RX_FL_B;
                bool anyl = false;
                _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                    const float a = al[PR * ry + i][blk];
                    live[i] = prow[i] && as_type<uint>(a) != RX_FL_SKIP;
                    anyl = anyl || live[i];
                    full = full && (!live[i] || jb + je <= pvis[i]);
                    _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = live[i] ? Os[i][c] * a : Os[i][c];
                }
                if (!anyl) continue;
                threadgroup const uint* rb = rw + bb * RX_FL_B;
                const uint dn = min(D - d0, 4u);
                if (full && dn == 4u) {
                    for (uint h0 = 0; h0 < RX_FL_B; h0 += 4u) {
                        float vv[4][4], pp[PR][4];
                        _Pragma("unroll") for (uint u = 0; u < 4; ++u) {
                            const uint j = jb + h0 + u;
                            const uint phys = rb[h0 + u];
                            if (phys < P.num_blocks) {
                                device const typename KV::bits* vr =
                                    V + ((ulong(phys) * P.hkv + hk) * P.block_size + (j % P.block_size)) * D + d0;
                                _Pragma("unroll") for (uint c = 0; c < 4; ++c) vv[u][c] = KV::load(vr[c]);
                            } else {
                                _Pragma("unroll") for (uint c = 0; c < 4; ++c) vv[u][c] = 0.0f;
                            }
                        }
                        _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                            _Pragma("unroll") for (uint u = 0; u < 4; ++u) pp[i][u] = ps[PR * ry + i][bb * RX_FL_B + h0 + u];
                        }
                        _Pragma("unroll") for (uint u = 0; u < 4; ++u)
                            _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                                if (!live[i]) continue;
                                _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = fma(pp[i][u], vv[u][c], Os[i][c]);
                            }
                    }
                } else {
                    for (uint u = 0; u < je; ++u) {
                        const uint j = jb + u;
                        const uint phys = rb[u];
                        float vv[4];
                        if (phys < P.num_blocks) {
                            device const typename KV::bits* vr =
                                V + ((ulong(phys) * P.hkv + hk) * P.block_size + (j % P.block_size)) * D + d0;
                            _Pragma("unroll") for (uint c = 0; c < 4; ++c) vv[c] = c < dn ? KV::load(vr[c]) : 0.0f;
                        } else {
                            _Pragma("unroll") for (uint c = 0; c < 4; ++c) vv[c] = 0.0f;
                        }
                        _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                            if (!live[i] || j >= pvis[i]) continue;
                            const float p = ps[PR * ry + i][bb * RX_FL_B + u];
                            _Pragma("unroll") for (uint c = 0; c < 4; ++c) Os[i][c] = fma(p, vv[c], Os[i][c]);
                        }
                    }
                }
            }
            if (ch + 1u == nch) {
                _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
                    const uint r = PR * ry + i;
                    if (!prow[i] || mg[r * 6 + 2] != 0.0f) continue;
                    const float a = mg[r * 6 + 0], c = mg[r * 6 + 1];
                    _Pragma("unroll") for (uint cc = 0; cc < 4; ++cc) Og[i][cc] = fma(Og[i][cc], a, Os[i][cc] * c);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    _Pragma("unroll") for (uint i = 0; i < PR; ++i) {
        const uint r = PR * ry + i;
        if (!prow[i]) continue;
        _Pragma("unroll") for (uint c = 0; c < 4; ++c)
            if (d0 + c < D) O[RX_FPT_GROW(r) * D + d0 + c] = T::store(Og[i][c] / mg[r * 6 + 3]);
    }
    #undef RX_FPT_GROW
}

template <typename T, typename KV, uint R, uint DC, uint NT, uint KC>
[[kernel]] void flash_paged_prefill(device const typename T::bits*  Q          [[buffer(0)]],
                                    device const typename KV::bits* K          [[buffer(1)]],
                                    device const typename KV::bits* V          [[buffer(2)]],
                                    device const uint*              BlockTable [[buffer(3)]],
                                    device const uint*              SeqLens    [[buffer(4)]],
                                    device const uint*              Offsets    [[buffer(5)]],
                                    device typename T::bits*        O          [[buffer(6)]],
                                    constant RxFlashPagedParams&    P          [[buffer(7)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint2 lt [[thread_position_in_threadgroup]]) {
    RX_FPT_TG_MEM(R, 128u * DC, KC)
    rx_fpt_body<T, KV, R, DC, NT, KC>(Q, K, V, BlockTable, SeqLens, Offsets, O, P, tg, lt, qs, ps, al, mg, rw);
}

// 75 dense-only T2 paged flash pipelines: 5 dtype pairs x (12 decode + 3 prefill).
#define RX_FPT_STR2(x) #x
#define RX_FPT_STR(x) RX_FPT_STR2(x)
#define RX_INST_FP_DEC_RD(TN, T, KV, R, DC) \
    RX_INSTANTIATE("flash_paged_decode_r" #R "_d" #DC "_" #TN, flash_paged_decode, T, KV, R, DC)
#define RX_INST_FP_DEC(TN, T, KV) \
    RX_INST_FP_DEC_RD(TN, T, KV, 1, 1) \
    RX_INST_FP_DEC_RD(TN, T, KV, 1, 2) \
    RX_INST_FP_DEC_RD(TN, T, KV, 1, 4) \
    RX_INST_FP_DEC_RD(TN, T, KV, 2, 1) \
    RX_INST_FP_DEC_RD(TN, T, KV, 2, 2) \
    RX_INST_FP_DEC_RD(TN, T, KV, 2, 4) \
    RX_INST_FP_DEC_RD(TN, T, KV, 4, 1) \
    RX_INST_FP_DEC_RD(TN, T, KV, 4, 2) \
    RX_INST_FP_DEC_RD(TN, T, KV, 4, 4) \
    RX_INST_FP_DEC_RD(TN, T, KV, 8, 1) \
    RX_INST_FP_DEC_RD(TN, T, KV, 8, 2) \
    RX_INST_FP_DEC_RD(TN, T, KV, 8, 4)
#define RX_INST_FP_PRE(TN, T, KV, NT1) \
    RX_INSTANTIATE("flash_paged_prefill_r" RX_FPT_STR(RX_FPT_R) "_t" RX_FPT_STR(NT1) "_d1_" #TN, flash_paged_prefill, T, KV, RX_FPT_R, 1, NT1, RX_FPT_KC) \
    RX_INSTANTIATE("flash_paged_prefill_r" RX_FPT_STR(RX_FPT_R) "_t" RX_FPT_STR(RX_FPT_NT) "_d2_" #TN, flash_paged_prefill, T, KV, RX_FPT_R, 2, RX_FPT_NT, RX_FPT_KC) \
    RX_INSTANTIATE("flash_paged_prefill_r" RX_FPT_STR(RX_FPT_R_WIDE) "_t" RX_FPT_STR(RX_FPT_NT) "_d4_" #TN, flash_paged_prefill, T, KV, RX_FPT_R_WIDE, 4, RX_FPT_NT, RX_FPT_KC_WIDE)
#define RX_INST_FP_ALL(TN, T, KV, NT1) \
    RX_INST_FP_DEC(TN, T, KV) \
    RX_INST_FP_PRE(TN, T, KV, NT1)

RX_INST_FP_ALL(f32, RxF32, RxF32, RX_FPT_NT_F32)
RX_INST_FP_ALL(f16, RxF16, RxF16, RX_FPT_NT)
RX_INST_FP_ALL(bf16, RxBF16, RxBF16, RX_FPT_NT)
RX_INST_FP_ALL(f32_kvf16, RxF32, RxF16, RX_FPT_NT)
RX_INST_FP_ALL(f32_kvbf16, RxF32, RxBF16, RX_FPT_NT)

kernel void flash_paged_params_layout(constant RxFlashPagedParams& P [[buffer(0)]],
                                      device uint* y [[buffer(1)]],
                                      uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxFlashPagedParams));
        y[1] = P.b; y[2] = P.h; y[3] = P.hkv; y[4] = P.tq; y[5] = P.d;
        y[6] = P.num_blocks; y[7] = P.block_size; y[8] = P.max_blocks;
        y[9] = P.nseg; y[10] = P.mode; y[11] = as_type<uint>(P.scale);
    }
}
