use crate::llama4_fixture::*;
use crate::tmp_path::TmpPath;
use rustymetal::gguf::GgmlType;
use rustymetal::image::RgbImage;
use rustymetal::vision::VisionModel;
use rustymetal::{Device, Result};

#[derive(Clone, Copy, Debug)]
enum Mutation {
    None,
    SwapAxes,
    ShiftY,
    RotateCls,
    Shuffle,
    SingleGelu,
}

fn weight(name: &str) -> Vec<f64> {
    let (_, dims) = VIT_TENSORS.iter().find(|(n, _)| *n == name).unwrap();
    vals(name, dims.iter().product()).into_iter().map(f64::from).collect()
}

fn dense(xs: &[Vec<f64>], name: &str) -> Vec<Vec<f64>> {
    let w = weight(&format!("{name}.weight"));
    let bias = VIT_TENSORS.iter().any(|(n, _)| *n == format!("{name}.bias")).then(|| weight(&format!("{name}.bias")));
    xs.iter()
        .map(|row| {
            w.chunks_exact(row.len())
                .enumerate()
                .map(|(c, wc)| wc.iter().zip(row).map(|(w, x)| w * x).sum::<f64>() + bias.as_ref().map_or(0.0, |b| b[c]))
                .collect()
        })
        .collect()
}

fn norm(xs: &[Vec<f64>], name: &str, bias: bool) -> Vec<Vec<f64>> {
    let w = weight(&format!("{name}.weight"));
    let b = if bias { weight(&format!("{name}.bias")) } else { vec![0.0; D] };
    xs.iter()
        .map(|row| {
            let mean = row.iter().sum::<f64>() / D as f64;
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / D as f64;
            row.iter().zip(w.iter().zip(&b)).map(|(x, (w, b))| (x - mean) / (variance + 1e-6).sqrt() * w + b).collect()
        })
        .collect()
}

fn gelu(xs: &mut [Vec<f64>]) {
    // A&S 7.1.26, maximum absolute erf error 1.5e-7.
    for x in xs.iter_mut().flatten() {
        let z = *x / 2.0f64.sqrt();
        let t = 1.0 / (1.0 + 0.3275911 * z.abs());
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        *x *= 0.5 * (1.0 + z.signum() * (1.0 - poly * (-z * z).exp()));
    }
}

fn add(xs: &mut [Vec<f64>], ys: Vec<Vec<f64>>) {
    for (x, y) in xs.iter_mut().flatten().zip(ys.into_iter().flatten()) {
        *x += y;
    }
}

fn rotate(xs: &mut [Vec<f64>], grid: usize, mutation: Mutation) {
    let hd = D / HEADS;
    for (i, row) in xs.iter_mut().enumerate() {
        let (x, y) = if i == grid * grid {
            if matches!(mutation, Mutation::RotateCls) { (1, 1) } else { (0, 0) }
        } else if matches!(mutation, Mutation::SwapAxes) {
            (i / grid + 1, i % grid + 1)
        } else {
            (i % grid + 1, i / grid + 1)
        };
        for head in row.chunks_exact_mut(hd) {
            for (j, pair) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let (axis, frequency) = if j < hd / 4 { (x, j) } else { (y, j - hd / 4) };
                let shift = usize::from(j >= hd / 4 && matches!(mutation, Mutation::ShiftY));
                let angle = axis as f64 / 10_000f64.powf((4 * frequency + 2 * shift) as f64 / hd as f64);
                let (s, c) = angle.sin_cos();
                let (a, b) = (pair[0], pair[1]);
                pair[0] = a * c - b * s;
                pair[1] = a * s + b * c;
            }
        }
    }
}

fn attention(q: &[Vec<f64>], k: &[Vec<f64>], v: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let hd = D / HEADS;
    q.iter()
        .map(|row| {
            let mut out = Vec::new();
            for head in 0..HEADS {
                let cols = head * hd..(head + 1) * hd;
                let scores: Vec<_> = k
                    .iter()
                    .map(|kr| {
                        let dot = row[cols.clone()].iter().zip(&kr[cols.clone()]).map(|(q, k)| q * k).sum::<f64>();
                        (dot / (hd as f64).sqrt()).exp()
                    })
                    .collect();
                let total = scores.iter().sum::<f64>();
                out.extend(cols.map(|d| scores.iter().zip(v).map(|(s, v)| s * v[d]).sum::<f64>() / total));
            }
            out
        })
        .collect()
}

fn oracle(img: &RgbImage, mutation: Mutation) -> Vec<f64> {
    let g = S / P;
    let mut patches = Vec::new();
    for y in (0..S).step_by(P) {
        for x in (0..S).step_by(P) {
            let mut p = Vec::new();
            for c in 0..3 {
                for i in y..y + P {
                    for j in x..x + P {
                        p.push(f64::from(img.pixels[(i * S + j) * 3 + c]) / 127.5 - 1.0);
                    }
                }
            }
            patches.push(p);
        }
    }
    let mut x = dense(&patches, "v.patch_embd");
    x.push(weight("v.class_embd"));
    let position = weight("v.position_embd.weight").as_chunks::<D>().0.iter().map(|row| row.to_vec()).collect();
    add(&mut x, position);
    let mut x = norm(&x, "v.pre_ln", false);

    let z = norm(&x, "v.blk.0.ln1", true);
    let mut q = dense(&z, "v.blk.0.attn_q");
    let mut k = dense(&z, "v.blk.0.attn_k");
    let v = dense(&z, "v.blk.0.attn_v");
    rotate(&mut q, g, mutation);
    rotate(&mut k, g, mutation);
    add(&mut x, dense(&attention(&q, &k, &v), "v.blk.0.attn_out"));
    let mut ff = dense(&norm(&x, "v.blk.0.ln2", false), "v.blk.0.ffn_up");
    gelu(&mut ff);
    add(&mut x, dense(&ff, "v.blk.0.ffn_down"));
    let x = norm(&x, "v.post_ln", true);

    let mut shuffled = Vec::new();
    for y in (0..g).step_by(2) {
        for col in (0..g).step_by(2) {
            let patch = |dy: usize, dx: usize| x[(y + dy) * g + col + dx].as_slice();
            let middle = if matches!(mutation, Mutation::Shuffle) { [patch(1, 0), patch(0, 1)] } else { [patch(0, 1), patch(1, 0)] };
            shuffled.push([patch(0, 0), middle[0], middle[1], patch(1, 1)].concat());
        }
    }
    let mut a = dense(&shuffled, "mm.model.mlp.1");
    gelu(&mut a);
    let mut b = dense(&a, "mm.model.mlp.2");
    if !matches!(mutation, Mutation::SingleGelu) {
        gelu(&mut b);
    }
    dense(&b, "mm.model.fc").into_iter().flatten().collect()
}

#[test]
fn llama4_vision_f64_oracle_and_mutations() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "oracle.gguf");
    projector(&mm, GgmlType::F32, &[], VIT_TENSORS)?;
    let img = image(S, S);
    let want = oracle(&img, Mutation::None);
    let limit = 1e-4 * reference::check::max_finite_f64(want.iter().map(|v| v.abs())).max(1.0);
    for dev in [Device::Cpu, Device::Gpu] {
        let vm = VisionModel::load(&mm, dev)?;
        let got: Vec<_> = vm.encode_tiles(std::slice::from_ref(&img))?[0].to_vec()?.into_iter().map(f64::from).collect();
        let diff = reference::check::max_abs_diff_f64(&got, &want);
        assert!(diff <= limit, "{dev:?}: {diff} > {limit}");
        for mutation in [Mutation::SwapAxes, Mutation::ShiftY, Mutation::RotateCls, Mutation::Shuffle, Mutation::SingleGelu] {
            assert!(reference::check::max_abs_diff_f64(&got, &oracle(&img, mutation)) > limit, "{dev:?}: {mutation:?} survived");
        }
    }
    Ok(())
}
