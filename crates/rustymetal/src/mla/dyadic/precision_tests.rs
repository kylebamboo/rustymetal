use super::*;
use crate::Device;
use reference::check::assert_max_diff_le;

const YARN: Scaling = Scaling::Yarn {
    factor: 4.0,
    original_max_position_embeddings: 4096.0,
    beta_fast: 32.0,
    beta_slow: 1.0,
    truncate: true,
    attention_factor: 1.2,
};

fn evaluate(
    dev: Device,
    q: &Array,
    kv: &Array,
    rotary: &Rotary<'_>,
    blocks: usize,
    budget: usize,
) -> Result<Array> {
    let mut layer = empty_layer(NodeIds::of([kv]), kv.shape()[0]);
    tree::refresh(&mut layer, kv, blocks, 0, rotary)?;
    let [sketches, forest, coeff] = layer.uploaded.ok_or_else(|| Error::Internal("missing test metadata".into()))?;
    let metadata = [sketches, forest, coeff].map(|a| Array::from_indices(&a.to_bits()?, a.shape(), dev));
    let [sketches, forest, coeff] = metadata;
    let q = Array::from_slice(&q.to_vec()?, q.shape(), dev)?.try_astype(q.dtype())?;
    let kv = Array::from_slice(&kv.to_vec()?, kv.shape(), dev)?.try_astype(kv.dtype())?;
    build(&q, &kv, &[sketches?, forest?, coeff?], budget, 0.125)
}

#[test]
fn mla_dyadic_rotary_matches_cpu_at_128k_with_yarn_split_halves() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &YARN, interleaved: false, nope: false };
    let blocks = 2048;
    let rows = SINK + blocks * PAGE + 3;
    let mut latent = vec![0.0; rows * WIDTH];
    for row in latent.as_chunks_mut::<WIDTH>().0 {
        row[0] = 0.01;
    }
    // Identical page sketches favor the last block. Rotary signal in both the
    // selected page and its neighbor makes the downdate and summary visible.
    let freq = reference::rope::inv_freq(ROTARY, rotary.theta, rotary.scaling, 0)[1];
    for r in rows - 2 * PAGE - 3..rows - 3 {
        let (s, c) = reference::rope::sin_cos_f64(r as f64 * freq);
        latent[r * WIDTH] = 2.0;
        latent[r * WIDTH + CONTENT + 1] = (4.0 * c * YARN.attention_factor()) as f32;
        latent[r * WIDTH + CONTENT + 1 + ROTARY / 2] = (4.0 * s * YARN.attention_factor()) as f32;
    }
    let kv = Array::from_slice(&latent, &[1, 1, rows, WIDTH], Device::Cpu)?;
    drop(latent);
    let mut query = vec![0.0; WIDTH];
    query[CONTENT + 1] = 20.0;
    let q = Array::from_slice(&query.repeat(8), &[1, 8, 1, WIDTH], Device::Cpu)?;
    let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    let cpu = evaluate(Device::Cpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    assert_max_diff_le(&gpu, &cpu, 1e-4, "dyadic MLA 128K YaRN split-half rotary");
    Ok(())
}

#[test]
fn mla_dyadic_nope_matches_cpu() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &YARN, interleaved: false, nope: true };
    let blocks = 3;
    let rows = SINK + blocks * PAGE + 2;
    let mut rng = reference::rng::Rng::new(41);
    let mut values = |n| (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect::<Vec<_>>();
    let q = Array::from_slice(&values(8 * WIDTH), &[1, 8, 1, WIDTH], Device::Cpu)?;
    let kv = Array::from_slice(&values(rows * WIDTH), &[1, 1, rows, WIDTH], Device::Cpu)?;
    let gpu = evaluate(Device::Gpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    let cpu = evaluate(Device::Cpu, &q, &kv, &rotary, blocks, 1)?.to_vec()?;
    assert_max_diff_le(&gpu, &cpu, 1e-4, "dyadic MLA no-RoPE");
    Ok(())
}

#[test]
fn mla_dyadic_phase_reduction_stays_accurate_at_block_limit() {
    let pos = (MAX_BLOCKS * PAGE + SINK) as f32;
    for freq in [1.0, 0.7498942093324559, 0.0001333521432163324] {
        let cycles = freq / core::f64::consts::TAU;
        let hi = cycles as f32;
        let lo = (cycles - f64::from(hi)) as f32;
        let got = f64::from(tree::phase_angle(pos, (hi, lo)));
        let want = (f64::from(pos) * freq).rem_euclid(core::f64::consts::TAU);
        assert!((got - want).abs() <= 1e-6, "{freq}: {got} vs {want}");
    }
}

#[test]
fn mla_dyadic_nonfinite_exact_and_summary_inputs_produce_canonical_nan() -> Result<()> {
    let rotary = Rotary { theta: 10000.0, scaling: &Scaling::None, interleaved: true, nope: false };
    let (blocks, h) = (3, 8);
    let rows = SINK + blocks * PAGE + 1;
    for (dtype, poison) in [
        (Dtype::F32, f32::from_bits(0x7fc01234)),
        (Dtype::F16, f32::INFINITY),
        (Dtype::BF16, f32::NEG_INFINITY),
    ] {
        let mut q = vec![1.0; h * WIDTH];
        q[WIDTH - 1] = poison;
        let mut kv = vec![0.0; 4 * rows * WIDTH];
        kv[19] = poison; // An exact sink value, outside lane zero.
        kv[(rows + SINK) * WIDTH + CONTENT + 13] = poison; // Residual rotary variance.
        kv[(2 * rows + SINK + 2 * PAGE) * WIDTH + 33] = poison; // Selected or residual content value.
        let q = Array::from_slice(&q.repeat(4), &[4, h, 1, WIDTH], Device::Cpu)?.try_astype(dtype)?;
        let kv = Array::from_slice(&kv, &[4, 1, rows, WIDTH], Device::Cpu)?.try_astype(dtype)?;
        for dev in [Device::Cpu, Device::Gpu] {
            let bits = evaluate(dev, &q, &kv, &rotary, blocks, 1)?.to_bits()?;
            let nan = dtype.canonical_nan().ok_or_else(|| Error::Internal("non-float test dtype".into()))?;
            for (head, row) in bits.as_chunks::<CONTENT>().0.iter().enumerate() {
                let expected = if head <= 3 * h { nan } else { 0 };
                assert!(row.iter().all(|&v| v == expected), "{device:?} {dtype:?} head {head}", device = dev);
            }
        }
    }
    Ok(())
}
