use crate::tmp_path::TmpPath;
use super::{SynthGemma4Opts, write_synth_gemma4_gguf};
use rustymetal::gguf::Gguf;
use rustymetal::{Device, ExecMode};

/// The Fast tier fuses each dense Gemma 4 layer's `u = x + post_attn_norm(yo)` and `post_attn_norm(u)` into
/// one `FastNormAddNorm` dispatch for decode rows (`<= FAST_NORM_PAIR_MAX_ROWS = 16`), and upgrades MoE
/// Gemma 4 layers to `FastGemma4PostAttnNorms` (`(u, h_mlp, h2, r_in)`) plus fused combine+post-FFN
/// `FastGemma4PostFfnNorms` (one node of each per layer, 3 here, up to `FAST_GEMMA4_NORM_MAX_ROWS = 4096`
/// so both decode and `pp512` prefill fuse while `FastMoeCombineRmsNorm` is absorbed into `FastGemma4PostFfnNorms`);
/// the Exact tier keeps the separate ops, and the fused logits stay within round-off of Exact.
#[test]
fn gemma4_fast_decode_fuses_the_attention_norm_pair_within_roundoff_of_exact() {
    let tmp = TmpPath::dir("rustymetal_gemma4", "fusion");
    let tokens: Vec<u32> = (0..24u32).map(|i| (i * 7 + 3) % 64).collect();
    let stat = |a: &rustymetal::Array, kind: &str| {
        rustymetal::graph_stats(&[a]).into_iter().find(|(n, _)| n == kind).map_or(0, |(_, c)| c)
    };
    for has_moe in [false, true] {
        let path = tmp.join(if has_moe { "gemma4_moe.gguf" } else { "gemma4_dense.gguf" });
        write_synth_gemma4_gguf(&path, &SynthGemma4Opts { has_moe, ..SynthGemma4Opts::default() });
        for (what, prefill, want_dense, want_moe) in [("decode", 3usize, 3usize, 3usize), ("long prefill", 20, 0, 3)] {
            let run = |mode: ExecMode| -> (Vec<f32>, (usize, usize, usize, usize)) {
                let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
                m.exec_mode = mode;
                let mut cache = m.new_cache();
                let pre = m.forward(&tokens[..prefill], &mut cache, true).unwrap();
                let counts = |a: &rustymetal::Array| {
                    (
                        stat(a, "FastNormAddNorm"),
                        stat(a, "FastGemma4PostAttnNorms"),
                        stat(a, "FastMoeCombineRmsNorm"),
                        stat(a, "FastGemma4PostFfnNorms"),
                    )
                };
                let (mut c, mut out) = (counts(&pre), pre.to_vec().unwrap());
                for &t in &tokens[prefill..prefill + 3] {
                    let step = m.forward(&[t], &mut cache, true).unwrap();
                    if want_dense > 0 {
                        let sc = counts(&step);
                        c = (c.0.max(sc.0), c.1.max(sc.1), c.2.max(sc.2), c.3.max(sc.3));
                    }
                    out.extend(step.to_vec().unwrap());
                }
                (out, c)
            };
            let ((fast, nf), (exact, ne)) = (run(ExecMode::Fast), run(ExecMode::Exact));
            assert_eq!(ne, (0, 0, 0, 0), "has_moe={has_moe} {what}: the exact tier fuses nothing");
            let expected = if has_moe { (0, want_moe, 0, want_moe) } else { (want_dense, 0, 0, 0) };
            assert_eq!(nf, expected, "has_moe={has_moe} {what}: fused norm ops in the Fast graph");
            let scale = exact.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            for (i, (a, b)) in fast.iter().zip(&exact).enumerate() {
                assert!(
                    (a - b).abs() <= 0.02 * scale,
                    "has_moe={has_moe} {what} logit {i}: fast {a} vs exact {b} (scale {scale})"
                );
            }
        }
    }
}

/// `try_fast_norm_add_norm` against the separate `rms_norm`, add, `rms_norm` ops on Gemma-shaped data (hidden 2816, large
/// residual magnitudes with outlier channels, weights well above 1, a different eps per norm), in bf16 / f16 / f32
/// activations with native or f32 weights: each element within 3 ulp of the activation dtype (8 ulp in f32, where the sums of squares of the two reduction trees differ in
/// the last places).
#[test]
fn norm_pair_matches_the_separate_ops_within_a_few_ulp_on_gemma_like_rows() {
    use rustymetal::{Array, BinaryOp, Dtype};
    let n = 2816usize;
    let mkv = |seed: u64, rows: usize, scale: f32, outlier: f32| -> Vec<f32> {
        let v = super::synth_vals(rows * n, seed, scale);
        // positive rows (no cancellation in the add, so every element has a relative tolerance)
        v.iter().enumerate().map(|(i, x)| if i % n == 17 || i % n == 1999 { x.abs() * outlier + 0.1 } else { x.abs() + 0.1 }).collect()
    };
    let arr = |v: &[f32], shape: &[usize], dt: Dtype| Array::from_slice(v, shape, Device::Gpu).unwrap().try_astype(dt).unwrap();
    let norm = |a: &Array, w: &Array, e: f32| -> Array {
        if w.dtype() == a.dtype() { a.try_rms_norm(w, e).unwrap() } else { a.try_astype(w.dtype()).unwrap().try_rms_norm(w, e).unwrap().try_astype(a.dtype()).unwrap() }
    };
    for (dt, ulp) in [(Dtype::BF16, 2f32.powi(-8)), (Dtype::F16, 2f32.powi(-11)), (Dtype::F32, 2f32.powi(-23))] {
        for f32_weights in [false, true] {
            if dt == Dtype::F32 && f32_weights {
                continue;
            }
            for rows in [1usize, 5, 16] {
                let wdt = if f32_weights { Dtype::F32 } else { dt };
                let yo = arr(&mkv(11 + rows as u64, rows, 6.0, 12.0), &[rows, n], dt);
                let x = arr(&mkv(23 + rows as u64, rows, 300.0, 9.0), &[rows, n], dt);
                let w1 = arr(&mkv(31, 1, 20.0, 1.0).iter().map(|v| v + 25.0).collect::<Vec<_>>(), &[n], wdt);
                let w2 = arr(&mkv(37, 1, 0.9, 1.0).iter().map(|v| v + 1.0).collect::<Vec<_>>(), &[n], wdt);
                let (e1, e2) = (1e-6f32, 1e-5f32);
                let (s, h) = yo.try_fast_norm_add_norm(&w1, &x, &w2, e1, e2).unwrap();
                let s_ref = x.try_binary(&norm(&yo, &w1, e1), BinaryOp::Add).unwrap();
                let h_ref = norm(&s_ref, &w2, e2);
                for (what, a, b) in [("sum", &s, &s_ref), ("h", &h, &h_ref)] {
                    let (a, b) = (a.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), b.try_astype(Dtype::F32).unwrap().to_vec().unwrap());
                    let mut worst = 0.0f32;
                    for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                        let allow = if dt == Dtype::F32 { 8.0 } else { 3.0 } * ulp * p.abs().max(q.abs());
                        assert!((p - q).abs() <= allow, "{dt:?} f32 weights {f32_weights} rows {rows} {what}[{i}]: fused {p} vs separate {q}");
                        worst = worst.max((p - q).abs() / (ulp * q.abs().max(1e-30)));
                    }
                    assert!(worst.is_finite());
                }
            }
        }
    }
}
