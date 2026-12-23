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

    // --- NVFP4: N = 8 rows, K = 64 (4 sub-blocks of 16 weights, subnormal + normal f32 scales) ---
    let (n_nv, k_nv) = (8usize, 64usize);
    let nv_scales: [f32; 4] = [
        f32::from_bits(0x3a80_0000), // 2^-10 (small normal)
        f32::from_bits(0x3c80_0000), // 2^-6
        0.5f32,                      // baked 0.5 * 1.0
        1.0f32,                      // baked 0.5 * 2.0
    ];
    let mut qs_nv = vec![0u32; n_nv * (k_nv / 8)];
    let mut mt_nv = vec![0u32; n_nv * (k_nv / 16)];
    for row in 0..n_nv {
        for s in 0..(k_nv / 16) {
            mt_nv[row * (k_nv / 16) + s] = nv_scales[(row + s) % nv_scales.len()].to_bits();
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
