#![allow(clippy::unwrap_used, clippy::expect_used)]
#![deny(unsafe_code)]
//! Lock 1 regression tests for Slice 1 `T1DeqTile<F, 64u|32u>` specializations and vectorized
//! `T1GgufLowBit::deq_word_half4`:
//! 1. `kernelRegisterSpill == 0` across all 7 GEMM variants (`t1_gguf_{mm64,mm32,mm16,mm16_sk,mm16_act}`,
//!    `t1_moe_gguf_{mm64,mm32}`) x all 8 touched formats (`q5_k`, `q8_0`, `q4_0`, `mxfp4`, `nvfp4`,
//!    `q1_0`, `q2_0`, `ptq1_0`) x `{f32, f16, bf16}` (168 pipelines).
//! 2. Raw staged `half` (`ushort`) bit parity of `T1DeqTile<T1GgufMXFP4, 64u|32u>` and
//!    `T1DeqTile<T1GgufNVFP4, 64u|32u>` vs the prior `T1_MXFP4` table path (`F::deq_word_half4`),
//!    explicitly pinning `+0.0h` (`0x0000`) for BOTH nibble `0x0` and nibble `0x8`.

use kernels::Context;
use kernels::metal::{CompileOptions, MTLSize};

const TOUCHED_FORMATS: [&str; 8] = [
    "q5_k", "q8_0", "q4_0", "mxfp4", "nvfp4", "q1_0", "q2_0", "ptq1_0",
];
const DTYPES: [&str; 3] = ["f32", "f16", "bf16"];
const DENSE_VARIANTS: [&str; 5] = [
    "t1_gguf_mm64",
    "t1_gguf_mm32",
    "t1_gguf_mm16",
    "t1_gguf_mm16_sk",
    "t1_gguf_mm16_act",
];
const MOE_VARIANTS: [&str; 2] = ["t1_moe_gguf_mm64", "t1_moe_gguf_mm32"];

#[test]
fn t1_deq_tiles_all_touched_gemm_pipelines_zero_register_spill() {
    let ctx = Context::new().unwrap();
    let gguf_lib = ctx.compile_domain_for("t1_gguf_mm64_q5_k_f16").unwrap();
    let moe_lib = ctx.compile_domain_for("t1_moe_gguf_mm64_q5_k_f16").unwrap();

    let mut checked = 0usize;
    for (lib, variants) in [(&gguf_lib, DENSE_VARIANTS.as_slice()), (&moe_lib, MOE_VARIANTS.as_slice())] {
        for variant in variants {
            for fmt in TOUCHED_FORMATS {
                for dt in DTYPES {
                    let name = format!("{variant}_{fmt}_{dt}");
                    let func = lib.function(&name).unwrap();
                    let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
                    assert!(
                        !flags.register_spill,
                        "{name} must have kernelRegisterSpill=0"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 7 * 8 * 3);

    // Also lock kernelRegisterSpill=0 across all 42 Q8_0 & NVFP4 + 9 Q5_K M==1 il_kernel pipelines.
    let mut il_checked = 0usize;
    for tag in ["q80", "nvfp4"] {
        for (kind, scheds) in [
            ("qmv", &[(2, 2), (4, 2), (3, 4)][..]),
            ("qmv_add", &[(2, 2), (4, 2), (3, 4)][..]),
            ("act", &[(2, 4)][..]),
        ] {
            for &(nr, nsg) in scheds {
                for dt in DTYPES {
                    let name = format!("t1_gguf_{tag}_{kind}_nr{nr}_sg{nsg}_{dt}");
                    let func = gguf_lib.function(&name).unwrap();
                    let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
                    assert!(
                        !flags.register_spill,
                        "{name} must have kernelRegisterSpill=0"
                    );
                    il_checked += 1;
                }
            }
        }
    }
    assert_eq!(il_checked, 42);

    let mut q5k_il_checked = 0usize;
    for kind in ["qmv", "qmv_add", "act"] {
        for dt in DTYPES {
            let name = format!("t1_gguf_q5k_{kind}_nr2_sg2_{dt}");
            let func = gguf_lib.function(&name).unwrap();
            let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
            assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
            q5k_il_checked += 1;
        }
    }
    assert_eq!(q5k_il_checked, 9);

    let mut q5k_moe_checked = 0usize;
    for fmt in ["q5_k", "q8_0"] {
        for kind in ["qmv", "qmv_act", "bucket_qmv", "bucket_qmv_act"] {
            for dt in DTYPES {
                let name = format!("t1_moe_gguf_{kind}_{fmt}_{dt}");
                let func = moe_lib.function(&name).unwrap();
                let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
                assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
                q5k_moe_checked += 1;
            }
        }
    }
    assert_eq!(q5k_moe_checked, 24);
}

#[test]
fn nvfp4_ue4m3_metal_t1_and_t2_match_reference_zero_ulp_all_256_bytes() {
    let ctx = Context::new().unwrap();

    // Compile T1 fast-math probe (`t1_ue4m3_to_f32_half`) and T2 exact probe (`rx_ue4m3_to_f32`).
    let mut t1_src = String::new();
    t1_src.push_str(include_str!("../src/msl/fast/prelude_t1.metal"));
    t1_src.push('\n');
    t1_src.push_str(include_str!("../src/msl/fast/gguf_policies_t1.metal"));
    t1_src.push('\n');
    t1_src.push_str(include_str!("../src/msl/fast/gguf_fp4_t1.metal"));
    t1_src.push_str(
        r#"
[[kernel]] void probe_t1_ue4m3_all256(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 256u) out[gid] = as_type<uint>(t1_ue4m3_to_f32_half(gid));
}
"#,
    );
    let t1_lib = ctx.library_from(&t1_src, &CompileOptions::fast_t1().unwrap()).unwrap();
    let t1_pso = ctx.device.new_compute_pipeline(&t1_lib.function("probe_t1_ue4m3_all256").unwrap()).unwrap();
    let t1_out = ctx.empty::<u32>(256).unwrap();
    ctx.run(|enc| {
        enc.set_pipeline(&t1_pso);
        enc.set_buffer(0, &t1_out, 0);
        enc.dispatch_threads(MTLSize::x(256), MTLSize::x(64));
        Ok(())
    })
    .unwrap();
    let got_t1 = t1_out.to_vec::<u32>(0, 256).unwrap();

    // T2 exact probe using the exact `rx_ue4m3_to_f32` body from `msl/gguf_fp4.metal`.
    let mut t2_src = String::new();
    t2_src.push_str(include_str!("../src/msl/prelude.metal"));
    t2_src.push('\n');
    t2_src.push_str(
        r#"
static inline float rx_ue4m3_to_f32_probe(uint b) {
    if (b == 0u || b == 0x7Fu) return 0.0f;
    const uint exp = (b >> 3u) & 0xFu;
    const uint man = b & 7u;
    return (exp == 0u)
        ? (float(man) * 0x1.0p-10f)
        : as_type<float>(((exp + 119u) << 23u) | (man << 20u));
}
[[kernel]] void probe_t2_ue4m3_all256(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < 256u) out[gid] = as_type<uint>(rx_ue4m3_to_f32_probe(gid));
}
"#,
    );
    let t2_lib = ctx.library_from(&t2_src, &CompileOptions::new().unwrap()).unwrap();
    let t2_pso = ctx.device.new_compute_pipeline(&t2_lib.function("probe_t2_ue4m3_all256").unwrap()).unwrap();
    let t2_out = ctx.empty::<u32>(256).unwrap();
    ctx.run(|enc| {
        enc.set_pipeline(&t2_pso);
        enc.set_buffer(0, &t2_out, 0);
        enc.dispatch_threads(MTLSize::x(256), MTLSize::x(64));
        Ok(())
    })
    .unwrap();
    let got_t2 = t2_out.to_vec::<u32>(0, 256).unwrap();

    // Verify gguf_fp4.metal contains the identical rx_ue4m3_to_f32 definition.
    let fp4_t2_msl = include_str!("../src/msl/gguf_fp4.metal");
    assert!(fp4_t2_msl.contains("if (b == 0u || b == 0x7Fu) return 0.0f;"));
    assert!(fp4_t2_msl.contains("as_type<float>(((exp + 119u) << 23u) | (man << 20u))"));

    for b in 0u8..=255u8 {
        let want = reference::gguf::ue4m3_to_f32(b).to_bits();
        assert_eq!(
            got_t1[b as usize], want,
            "T1 t1_ue4m3_to_f32_half(0x{b:02x}) mismatch: got 0x{:08x}, want 0x{want:08x}",
            got_t1[b as usize]
        );
        assert_eq!(
            got_t2[b as usize], want,
            "T2 rx_ue4m3_to_f32(0x{b:02x}) mismatch: got 0x{:08x}, want 0x{want:08x}",
            got_t2[b as usize]
        );
    }
    assert_eq!(got_t1[0x00], 0.0f32.to_bits());
    assert_eq!(got_t1[0x7f], 0.0f32.to_bits());
    assert_eq!(got_t1[0x80], 0.0f32.to_bits());
    assert_eq!(got_t1[0xff], 240.0f32.to_bits());
}

#[test]
fn t1_deq_tiles_mxfp4_nvfp4_raw_staged_half_bits_match_table_and_nibble8_pos_zero() {
    let ctx = Context::new().unwrap();
    let mut src = String::new();
    src.push_str(include_str!("../src/msl/fast/prelude_t1.metal"));
    src.push('\n');
    src.push_str(include_str!("../src/msl/fast/gguf_policies_t1.metal"));
    src.push('\n');
    src.push_str(include_str!("../src/msl/fast/gguf_fp4_t1.metal"));
    src.push('\n');
    src.push_str(include_str!("../src/msl/fast/gguf_deq_tile_t1.metal"));
    src.push_str(
        r#"
template <typename F, uint BK>
[[kernel]] void probe_fp4_tile_vs_table(
    device const uint* QS [[buffer(0)]],
    device const uint* MT [[buffer(1)]],
    device ushort* out_tile [[buffer(2)]],
    device ushort* out_table [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint col = tg.x;
    if (col >= N) return;
    constexpr uint NT = BK / 16u;
    threadgroup half bs_tile[BK];
    threadgroup half bs_table[BK];
    typename T1DeqTile<F, BK>::State st;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        if (tid < NT) {
            T1DeqTile<F, BK>::step(QS, MT, ulong(col), true, k0, tid, K, st, bs_tile);
            const uint dst = tid << 4u;
            const uint k_seg = k0 + dst;
            if (k_seg < K) {
                const typename F::Meta seg_m = F::seg(MT, ulong(col), k_seg, K);
                const ulong wi = T1QL<F>::at(ulong(col), k_seg, K);
                constexpr uint W_PER_SEG = 16u / F::PER;
                uint ws[W_PER_SEG];
                t1_load_seg_words_shared<F, W_PER_SEG>(QS, wi, ws);
                for (uint jj = 0u; jj < W_PER_SEG; ++jj) {
                    const typename F::Meta mw = F::word(seg_m, jj);
                    F::deq_word_half4(ws[jj], mw, bs_table + dst + jj * F::PER);
                }
            } else {
                t1_zero_half16(bs_table + dst);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < NT) {
            const uint dst = tid << 4u;
            const uint k_seg = k0 + dst;
            if (k_seg < K) {
                for (uint i = 0u; i < 16u; ++i) {
                    const uint g = col * K + k_seg + i;
                    out_tile[g] = as_type<ushort>(bs_tile[dst + i]);
                    out_table[g] = as_type<ushort>(bs_table[dst + i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("probe_mxfp4_bk64")]] [[kernel]] void probe_fp4_tile_vs_table<T1GgufMXFP4, 64u>(
    device const uint*, device const uint*, device ushort*, device ushort*, constant uint&, constant uint&, uint3, uint);
template [[host_name("probe_mxfp4_bk32")]] [[kernel]] void probe_fp4_tile_vs_table<T1GgufMXFP4, 32u>(
    device const uint*, device const uint*, device ushort*, device ushort*, constant uint&, constant uint&, uint3, uint);
template [[host_name("probe_nvfp4_bk64")]] [[kernel]] void probe_fp4_tile_vs_table<T1GgufNVFP4, 64u>(
    device const uint*, device const uint*, device ushort*, device ushort*, constant uint&, constant uint&, uint3, uint);
template [[host_name("probe_nvfp4_bk32")]] [[kernel]] void probe_fp4_tile_vs_table<T1GgufNVFP4, 32u>(
    device const uint*, device const uint*, device ushort*, device ushort*, constant uint&, constant uint&, uint3, uint);
"#,
    );

    let lib = ctx.library_from(&src, &CompileOptions::fast_t1().unwrap()).unwrap();

    // --- MXFP4: N = 8 rows, K = 96 (3 blocks of 32 -> tests odd K % 64 == 32 & BK=32 st.e1 + mp[0] tail) ---
    let (n_mx, k_mx) = (8usize, 96usize);
    let exps: [u16; 8] = [0, 1, 2, 104, 108, 113, 127, 128];
    let mut qs_mx = vec![0u32; n_mx * (k_mx / 8)];
    let mut mt_mx = vec![0u16; n_mx * (k_mx / 32)];
    for row in 0..n_mx {
        for blk in 0..(k_mx / 32) {
            mt_mx[row * (k_mx / 32) + blk] = exps[(row + blk) % exps.len()];
        }
        for w in 0..(k_mx / 8) {
            let mut word = 0u32;
            for e in 0..8usize {
                let nib = ((w * 8 + e + row) & 0xf) as u32;
                word |= nib << (4 * e);
            }
            qs_mx[row * (k_mx / 8) + w] = word;
        }
    }
    let qs_mx_buf = ctx.buffer(&qs_mx).unwrap();
    let mt_mx_buf = ctx.buffer(&mt_mx).unwrap();
    for (kname, bk) in [("probe_mxfp4_bk64", 64usize), ("probe_mxfp4_bk32", 32usize)] {
        let pso = ctx.device.new_compute_pipeline(&lib.function(kname).unwrap()).unwrap();
        let out_tile = ctx.empty::<u16>(n_mx * k_mx).unwrap();
        let out_table = ctx.empty::<u16>(n_mx * k_mx).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &qs_mx_buf, 0);
            enc.set_buffer(1, &mt_mx_buf, 0);
            enc.set_buffer(2, &out_tile, 0);
            enc.set_buffer(3, &out_table, 0);
            enc.set_value(4, n_mx as u32);
            enc.set_value(5, k_mx as u32);
            enc.dispatch_threadgroups(MTLSize::x(n_mx), MTLSize::x(bk / 16));
            Ok(())
        })
        .unwrap();
        let got_tile = out_tile.to_vec::<u16>(0, n_mx * k_mx).unwrap();
        let got_table = out_table.to_vec::<u16>(0, n_mx * k_mx).unwrap();
        assert_eq!(got_tile, got_table, "{kname}: raw staged half bits must match T1_MXFP4 table bit-for-bit");
        let (mut saw0, mut saw8) = (0usize, 0usize);
        for row in 0..n_mx {
            for k in 0..k_mx {
                let nib = (qs_mx[row * (k_mx / 8) + (k / 8)] >> (4 * (k % 8))) & 0xf;
                let bits = got_tile[row * k_mx + k];
                if nib == 0 {
                    assert_eq!(bits, 0x0000u16, "{kname} nibble 0x0 at ({row},{k}) must stage +0.0h (0x0000), got 0x{bits:04x}");
                    saw0 += 1;
                } else if nib == 8 {
                    assert_eq!(bits, 0x0000u16, "{kname} nibble 0x8 at ({row},{k}) must stage +0.0h (0x0000), got 0x{bits:04x}");
                    saw8 += 1;
                }
            }
        }
        assert!(saw0 > 0 && saw8 > 0, "{kname}: expected both nibbles 0x0 and 0x8 to be exercised");
    }

    // --- NVFP4: N = 8 rows, K = 128 (2 blocks of 64; compact META U32 [N, 1 + K/64] = [8, 3]) ---
    let (n_nv, k_nv) = (8usize, 128usize);
    let row_s2s: [f32; 4] = [1.0f32, 0.125f32, 1e-4f32, 2.5f32];
    let ue_bytes: [u8; 8] = [0x00, 0x01, 0x04, 0x38, 0x40, 0x7e, 0x7f, 0xff];
    let mut qs_nv = vec![0u32; n_nv * (k_nv / 8)];
    let m_row_nv = 1 + k_nv / 64;
    let mut mt_nv = vec![0u32; n_nv * m_row_nv];
    for row in 0..n_nv {
        mt_nv[row * m_row_nv] = row_s2s[row % row_s2s.len()].to_bits();
        for blk in 0..(k_nv / 64) {
            let mut b4 = [0u8; 4];
            for s in 0..4usize {
                b4[s] = ue_bytes[(row + blk * 3 + s) % ue_bytes.len()];
            }
            mt_nv[row * m_row_nv + 1 + blk] = u32::from_le_bytes(b4);
        }
        for w in 0..(k_nv / 8) {
            let mut word = 0u32;
            for e in 0..8usize {
                let nib = ((w * 8 + e + row) & 0xf) as u32;
                word |= nib << (4 * e);
            }
            qs_nv[row * (k_nv / 8) + w] = word;
        }
    }
    let qs_nv_buf = ctx.buffer(&qs_nv).unwrap();
    let mt_nv_buf = ctx.buffer(&mt_nv).unwrap();
    for (kname, bk) in [("probe_nvfp4_bk64", 64usize), ("probe_nvfp4_bk32", 32usize)] {
        let pso = ctx.device.new_compute_pipeline(&lib.function(kname).unwrap()).unwrap();
        let out_tile = ctx.empty::<u16>(n_nv * k_nv).unwrap();
        let out_table = ctx.empty::<u16>(n_nv * k_nv).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &qs_nv_buf, 0);
            enc.set_buffer(1, &mt_nv_buf, 0);
            enc.set_buffer(2, &out_tile, 0);
            enc.set_buffer(3, &out_table, 0);
            enc.set_value(4, n_nv as u32);
            enc.set_value(5, k_nv as u32);
            enc.dispatch_threadgroups(MTLSize::x(n_nv), MTLSize::x(bk / 16));
            Ok(())
        })
        .unwrap();
        let got_tile = out_tile.to_vec::<u16>(0, n_nv * k_nv).unwrap();
        let got_table = out_table.to_vec::<u16>(0, n_nv * k_nv).unwrap();
        assert_eq!(got_tile, got_table, "{kname}: raw staged half bits must match T1_MXFP4 table bit-for-bit");
        let (mut saw0, mut saw8) = (0usize, 0usize);
        for row in 0..n_nv {
            for k in 0..k_nv {
                let nib = (qs_nv[row * (k_nv / 8) + (k / 8)] >> (4 * (k % 8))) & 0xf;
                let bits = got_tile[row * k_nv + k];
                if nib == 0 {
                    assert_eq!(bits, 0x0000u16, "{kname} nibble 0x0 at ({row},{k}) must stage +0.0h (0x0000), got 0x{bits:04x}");
                    saw0 += 1;
                } else if nib == 8 {
                    assert_eq!(bits, 0x0000u16, "{kname} nibble 0x8 at ({row},{k}) must stage +0.0h (0x0000), got 0x{bits:04x}");
                    saw8 += 1;
                }
            }
        }
        assert!(saw0 > 0 && saw8 > 0, "{kname}: expected both nibbles 0x0 and 0x8 to be exercised");
    }
}

#[test]
fn q1_0_bk32_and_bk64_stage_raw_half_bits() {
    let ctx = Context::new().unwrap();
    let src = concat!(
        include_str!("../src/msl/fast/prelude_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_policies_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_fp4_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_lowbit_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_deq_tile_t1.metal"), "\n",
        r#"
template <uint BK>
[[kernel]] void probe_q1_0(
    device const uint* qs [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    uint col [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    constexpr uint K = 384u, N = 3u;
    threadgroup half tile[BK];
    threadgroup half generic[BK];
    typename T1DeqTile<T1GgufQ1_0, BK>::State state;
    const uint dst = lane * 16u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint k = k0 + dst;
        T1DeqTile<T1GgufQ1_0, BK>::step(qs, qs, col, col < N, k0, lane, K, state, tile);
        if (col < N) {
            const ulong wi = T1QL<T1GgufQ1_0>::at(col, k, K);
            const uint w = T1QRead<T1GgufQ1_0>::word(qs, wi, 0u);
            T1GgufQ1_0::deq_word_half4(w, T1GgufQ1_0::seg(qs, col, k, K), generic + dst);
        } else {
            t1_zero_half16(generic + dst);
        }
        for (uint i = 0u; i < 16u; ++i) {
            const uint j = 2u * (col * K + k + i);
            out[j] = as_type<ushort>(tile[dst + i]);
            out[j + 1u] = as_type<ushort>(generic[dst + i]);
        }
    }
}
template [[host_name("probe_q1_0_bk32")]] [[kernel]] void probe_q1_0<32u>(
    device const uint*, device ushort*, uint, uint);
template [[host_name("probe_q1_0_bk64")]] [[kernel]] void probe_q1_0<64u>(
    device const uint*, device ushort*, uint, uint);
"#
    );
    let lib = ctx.library_from(src, &CompileOptions::fast_t1().unwrap()).unwrap();
    let scales = [0x0000u16, 0x8000, 0x0001, 0x83ff, 0x0400, 0xbc00, 0x3c00, 0x03ff, 0x8001];
    let mut raw = Vec::new();
    let mut want = Vec::new();
    for (block, d) in scales.into_iter().enumerate() {
        raw.push(d);
        for segment in 0..8 {
            let word = 0x96e1u16.rotate_left((block + segment * 3) as u32);
            raw.push(word);
            for e in 0..16 {
                let bits = d ^ (if (word >> e) & 1 == 0 { 0x8000 } else { 0 });
                want.extend([bits; 2]);
            }
        }
    }
    want.resize(2 * 4 * 384, 0); // the fourth row tests the invalid-column zero fill
    let qs = ctx.buffer(&raw).unwrap();
    for (name, lanes) in [("probe_q1_0_bk32", 2), ("probe_q1_0_bk64", 4)] {
        let pso = ctx.device.new_compute_pipeline(&lib.function(name).unwrap()).unwrap();
        let out = ctx.empty::<u16>(want.len()).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &qs, 0);
            enc.set_buffer(1, &out, 0);
            enc.dispatch_threadgroups(MTLSize::x(4), MTLSize::x(lanes));
            Ok(())
        }).unwrap();
        assert_eq!(out.to_vec::<u16>(0, want.len()).unwrap(), want, "{name}");
    }
}

#[test]
fn q5k_bk32_and_bk64_stage_raw_half_bits() {
    let ctx = Context::new().unwrap();
    let src = concat!(
        include_str!("../src/msl/fast/prelude_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_policies_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_fp4_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_deq_tile_t1.metal"), "\n",
        r#"
template <uint BK>
[[kernel]] void probe_q5k(
    device const uint* qs [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    uint col [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    constexpr uint K = 512u, N = 3u;
    threadgroup half tile[BK];
    threadgroup half generic[BK];
    typename T1DeqTile<T1GgufQ5K, BK>::State state;
    const uint dst = lane * 16u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint k = k0 + dst;
        T1DeqTile<T1GgufQ5K, BK>::step(qs, qs, col, col < N, k0, lane, K, state, tile);
        if (col < N) {
            const typename T1GgufQ5K::Meta sm = T1GgufQ5K::seg(qs, col, k, K);
            const ulong wi = T1QL<T1GgufQ5K>::at(col, k, K);
            uint ws[4];
            t1_load_seg_words_shared<T1GgufQ5K, 4u>(qs, wi, ws);
            for (uint jj = 0u; jj < 4u; ++jj) {
                T1GgufQ5K::deq_word_half4(ws[jj], T1GgufQ5K::word(sm, jj), generic + dst + jj * 4u);
            }
        } else {
            t1_zero_half16(generic + dst);
        }
        for (uint i = 0u; i < 16u; ++i) {
            const uint j = 2u * (col * K + k + i);
            out[j] = as_type<ushort>(tile[dst + i]);
            out[j + 1u] = as_type<ushort>(generic[dst + i]);
        }
    }
}
template [[host_name("probe_q5k_bk32")]] [[kernel]] void probe_q5k<32u>(
    device const uint*, device ushort*, uint, uint);
template [[host_name("probe_q5k_bk64")]] [[kernel]] void probe_q5k<64u>(
    device const uint*, device ushort*, uint, uint);
"#
    );
    let lib = ctx.library_from(src, &CompileOptions::fast_t1().unwrap()).unwrap();
    // 3 rows x 2 super-blocks (K = 512): normal (all 32 codes), `d*sc > 65504` overflow, subnormal `d`.
    let mut raw = Vec::with_capacity(3 * 2 * 176);
    for row in 0..3usize {
        for sb in 0..2usize {
            let (d, dmin, sc, mn): (u16, u16, [u8; 8], [u8; 8]) = match row {
                0 => (0x2c00, 0x2800, [1, 7, 15, 31, 42, 51, 58, 63], [2, 5, 11, 19, 29, 37, 49, 61]),
                1 => (0x6800, 0x6800, [60, 48, 36, 40, 52, 44, 56, 60], [59, 47, 35, 39, 51, 43, 55, 59]),
                _ => (0x0040, 0x0080, [17, 23, 31, 45, 53, 59, 61, 63], [3, 9, 13, 21, 27, 33, 41, 55]),
            };
            let mut blk = [0u8; 176];
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for j in 0..4 {
                blk[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
                blk[8 + j] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
                blk[12 + j] = (sc[j + 4] & 0xf) | ((mn[j + 4] & 0xf) << 4);
            }
            if row == 1 {
                blk[48..176].fill(0x11);
            } else {
                for i in 0..32 {
                    blk[16 + i] = ((i * 37 + row * 19 + sb * 73 + 0xa5) & 0xff) as u8;
                }
                for i in 0..128 {
                    let lo = ((i + row * 5 + sb * 3) & 0xf) as u8;
                    let hi = ((15 - (i & 0xf) + row * 7 + sb * 11) & 0xf) as u8;
                    blk[48 + i] = lo | (hi << 4);
                }
            }
            raw.extend_from_slice(&blk);
        }
    }
    let planes = reference::gguf::repack(reference::gguf::GgufFormat::Q5K, &raw, 3, 512).unwrap();
    let mut want = Vec::with_capacity(2 * 4 * 512);
    for row in 0..3usize {
        for kk in 0..512usize {
            let bits = reference::fp::f32_to_f16(reference::gguf::dequant_f32(
                reference::gguf::GgufFormat::Q5K, &planes, 512, row, kk,
            ));
            want.extend([bits; 2]);
        }
    }
    want.resize(2 * 4 * 512, 0); // row 3 tests invalid-column zero fill
    let qs = ctx.buffer(&planes.qs).unwrap();
    for (name, lanes) in [("probe_q5k_bk32", 2), ("probe_q5k_bk64", 4)] {
        let pso = ctx.device.new_compute_pipeline(&lib.function(name).unwrap()).unwrap();
        let out = ctx.empty::<u16>(want.len()).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &qs, 0);
            enc.set_buffer(1, &out, 0);
            enc.dispatch_threadgroups(MTLSize::x(4), MTLSize::x(lanes));
            Ok(())
        })
        .unwrap();
        assert_eq!(out.to_vec::<u16>(0, want.len()).unwrap(), want, "{name}");
    }
}

#[test]
fn q8_0_bk32_and_bk64_stage_raw_half_bits() {
    let ctx = Context::new().unwrap();
    let src = concat!(
        include_str!("../src/msl/fast/prelude_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_policies_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_fp4_t1.metal"), "\n",
        include_str!("../src/msl/fast/gguf_deq_tile_t1.metal"), "\n",
        r#"
template <uint BK>
[[kernel]] void probe_q8_0(
    device const uint* qs [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    uint col [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    constexpr uint K = 96u, N = 3u;
    threadgroup half tile[BK];
    threadgroup half generic[BK];
    typename T1DeqTile<T1GgufQ8_0, BK>::State state;
    const uint dst = lane * 16u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint k = k0 + dst;
        T1DeqTile<T1GgufQ8_0, BK>::step(qs, qs, col, col < N, k0, lane, K, state, tile);
        if (col < N && k < K) {
            const typename T1GgufQ8_0::Meta sm = T1GgufQ8_0::seg(qs, col, k, K);
            const ulong wi = T1QL<T1GgufQ8_0>::at(col, k, K);
            uint ws[4];
            t1_load_seg_words_shared<T1GgufQ8_0, 4u>(qs, wi, ws);
            for (uint jj = 0u; jj < 4u; ++jj) {
                T1GgufQ8_0::deq_word_half4(ws[jj], sm, generic + dst + jj * 4u);
            }
        } else {
            t1_zero_half16(generic + dst);
        }
        for (uint i = 0u; i < 16u; ++i) {
            if (k + i < K) {
                const uint j = 2u * (col * K + k + i);
                out[j] = as_type<ushort>(tile[dst + i]);
                out[j + 1u] = as_type<ushort>(generic[dst + i]);
            }
        }
    }
}
template [[host_name("probe_q8_0_bk32")]] [[kernel]] void probe_q8_0<32u>(
    device const uint*, device ushort*, uint, uint);
template [[host_name("probe_q8_0_bk64")]] [[kernel]] void probe_q8_0<64u>(
    device const uint*, device ushort*, uint, uint);
"#
    );
    let lib = ctx.library_from(src, &CompileOptions::fast_t1().unwrap()).unwrap();
    // 3 rows x 3 blocks (K = 96, odd block count): normal, subnormal, -0.0, signed i8 extremes [-128, 127].
    let scales: [u16; 9] = [0x3c00, 0xbc00, 0x2c00, 0x0040, 0x8000, 0x0000, 0x2800, 0x3800, 0x3400];
    let mut raw_u16 = Vec::with_capacity(9 * 17);
    let mut raw_bytes = Vec::with_capacity(9 * 34);
    for (b, &d) in scales.iter().enumerate() {
        raw_u16.push(d);
        raw_bytes.extend_from_slice(&d.to_le_bytes());
        for pair in 0..16usize {
            let q0 = match (b, pair) {
                (0, 0) => -128i8,
                (0, 1) => 127i8,
                _ => ((b * 31 + pair * 17) as i8).wrapping_sub(64),
            };
            let q1 = ((b * 19 + pair * 23) as i8).wrapping_sub(64);
            let u = u16::from_le_bytes([q0 as u8, q1 as u8]);
            raw_u16.push(u);
            raw_bytes.extend_from_slice(&u.to_le_bytes());
        }
    }
    let planes = reference::gguf::repack(reference::gguf::GgufFormat::Q8_0, &raw_bytes, 3, 96).unwrap();
    let mut want = Vec::with_capacity(2 * 4 * 96);
    for row in 0..3usize {
        for kk in 0..96usize {
            let bits = reference::fp::f32_to_f16(reference::gguf::dequant_f32(
                reference::gguf::GgufFormat::Q8_0, &planes, 96, row, kk,
            ));
            want.extend([bits; 2]);
        }
    }
    want.resize(2 * 4 * 96, 0); // row 3 tests invalid-column zero fill
    let qs = ctx.buffer(&raw_u16).unwrap();
    for (name, lanes) in [("probe_q8_0_bk32", 2), ("probe_q8_0_bk64", 4)] {
        let pso = ctx.device.new_compute_pipeline(&lib.function(name).unwrap()).unwrap();
        let out = ctx.empty::<u16>(want.len()).unwrap();
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &qs, 0);
            enc.set_buffer(1, &out, 0);
            enc.dispatch_threadgroups(MTLSize::x(4), MTLSize::x(lanes));
            Ok(())
        })
        .unwrap();
        assert_eq!(out.to_vec::<u16>(0, want.len()).unwrap(), want, "{name}");
    }
}
