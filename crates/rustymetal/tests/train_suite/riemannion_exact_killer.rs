use reference::{fp, ops, reduce};
use rustymetal::optim::{Riemannion, RiemannionConfig, RiemannionTrace};
use rustymetal::{Array, Device};

#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

impl Mat {
    fn new(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f32) -> Self {
        Self {
            rows,
            cols,
            values: (0..rows)
                .flat_map(|i| (0..cols).map(move |j| (i, j)))
                .map(|(i, j)| f(i, j))
                .collect(),
        }
    }

    fn at(&self, i: usize, j: usize) -> f32 {
        self.values[i * self.cols + j]
    }
    fn t(&self) -> Self {
        Self::new(self.cols, self.rows, |i, j| self.at(j, i))
    }
    fn scaled(&self, c: f32) -> Self {
        Self::new(self.rows, self.cols, |i, j| ops::mul(self.at(i, j), c))
    }
    fn combine(&self, b: &Self, f: fn(f32, f32) -> f32) -> Self {
        Self::new(self.rows, self.cols, |i, j| f(self.at(i, j), b.at(i, j)))
    }
    fn mul(&self, b: &Self) -> Self {
        assert_eq!(self.cols, b.rows);
        Self::new(self.rows, b.cols, |i, j| {
            (0..self.cols).fold(0.0, |z, k| ops::fma(self.at(i, k), b.at(k, j), z))
        })
    }
    fn join(mats: &[&Self]) -> Self {
        let cols = mats.iter().map(|m| m.cols).sum();
        Self::new(mats[0].rows, cols, |i, mut j| {
            for m in mats {
                if j < m.cols {
                    return m.at(i, j);
                }
                j -= m.cols;
            }
            unreachable!()
        })
    }
    fn array(&self, dev: Device) -> Array {
        Array::from_slice(&self.values, &[self.rows, self.cols], dev).unwrap()
    }
    fn assert_bits(&self, x: &Array, label: &str) {
        assert_eq!(x.shape(), [self.rows, self.cols], "{label}");
        assert_eq!(self.bits(), x.to_bits().unwrap(), "{label}");
    }
    fn bits(&self) -> Vec<u32> {
        self.values.iter().map(|x| x.to_bits()).collect()
    }
}

fn norm2(xs: &[f32]) -> f32 {
    reduce::sum_row_f32(&xs.iter().map(|&v| ops::mul(v, v)).collect::<Vec<_>>())
}

fn col_norm(xs: &[f32]) -> (f32, Vec<f32>) {
    let max = reduce::max_row_f32(&xs.iter().map(|&v| fp::flush(v).abs()).collect::<Vec<_>>());
    if max == 0.0 {
        return (0.0, vec![0.0; xs.len()]);
    }
    let w: Vec<_> = xs.iter().map(|&v| ops::div(v, max)).collect();
    let s = ops::sqrt(norm2(&w));
    (
        ops::mul(max, s),
        w.iter().map(|&v| ops::div(v, s)).collect(),
    )
}

fn qr(x: &Mat, skip_pivot: bool) -> (Mat, Mat) {
    let mut cols = vec![vec![0.0; x.rows]; x.cols];
    let mut r = Mat::new(x.cols, x.cols, |_, _| 0.0);
    for j in 0..x.cols {
        let mut v: Vec<_> = (0..x.rows).map(|i| x.at(i, j)).collect();
        let n0 = col_norm(&v).0;
        for _ in 0..2 {
            for (i, q) in cols[..j].iter().enumerate() {
                if r.at(i, i) == 0.0 {
                    continue;
                }
                let products: Vec<_> = q.iter().zip(&v).map(|(&a, &b)| ops::mul(a, b)).collect();
                let c = reduce::sum_row_f32(&products);
                for (&a, b) in q.iter().zip(&mut v) {
                    *b = ops::sub(*b, ops::mul(a, c));
                }
                r.values[i * x.cols + j] = ops::add(r.at(i, j), c);
            }
        }
        let (n, q) = col_norm(&v);
        if n > 0.0 && n > ops::mul(n0, 1.0 / 4096.0) {
            cols[j] = q;
            r.values[j * x.cols + j] = n;
        } else {
            assert!(skip_pivot);
        }
    }
    (Mat::new(x.rows, x.cols, |i, j| cols[j][i]), r)
}

fn solve(r: &Mat, rhs: &Mat, transposed: bool) -> Mat {
    let mut x = rhs.clone();
    for j in 0..r.rows {
        let i = if transposed { j } else { r.rows - 1 - j };
        let known = if transposed { 0..i } else { i + 1..r.rows };
        for k in known {
            let coeff = if transposed { r.at(k, i) } else { r.at(i, k) };
            for c in 0..x.cols {
                x.values[i * x.cols + c] = ops::sub(x.at(i, c), ops::mul(coeff, x.at(k, c)));
            }
        }
        for c in 0..x.cols {
            x.values[i * x.cols + c] = ops::div(x.at(i, c), r.at(i, i));
        }
    }
    x
}

fn project(u: &Mat, v: &Mat, f: &Mat, e: &Mat) -> [Mat; 2] {
    let j = f.mul(&e.mul(v));
    [
        u.t().mul(f).mul(e),
        j.combine(&u.mul(&u.t().mul(&j)), ops::sub),
    ]
}

fn tangent(a: &Mat, b: &Mat, ga: &Mat, gb: &Mat) -> (Mat, Mat, [Mat; 2]) {
    let (u, l) = qr(b, false);
    let (v, r) = qr(&a.t(), false);
    let j = solve(&r, &gb.t(), true).t();
    let k = j.combine(&u.mul(&u.t().mul(&j)), ops::sub);
    (u, v, [solve(&l, ga, true), k])
}

fn orthographic(
    a: &Mat,
    b: &Mat,
    u: &Mat,
    v: &Mat,
    d: &[Mat; 2],
    eta: f32,
    decay: f32,
) -> [Mat; 2] {
    let f = Mat::join(&[b, u, &d[1]]);
    let e = Mat::join(&[
        &a.scaled(decay).t(),
        &d[0].scaled(-eta).t(),
        &v.scaled(-eta),
    ])
    .t();
    let b = f.mul(&e.mul(v));
    let (q, r) = qr(&u.t().mul(&b), false);
    let a = solve(&r, &q.t().mul(&u.t().mul(&f).mul(&e)), false);
    [a, b]
}

const ETA: f32 = 1.0 / 32.0;
const WD: f32 = 1.0 / 8.0;
const CLIP: f32 = 1.0 / 4.0;

fn fixture() -> [Mat; 3] {
    [
        Mat {
            rows: 2,
            cols: 4,
            values: vec![1., 0., 1., 0., 0., 1., 0., 2.],
        },
        Mat {
            rows: 3,
            cols: 2,
            values: vec![1., 0., 1., 1., 0., 1.],
        },
        Mat {
            rows: 3,
            cols: 4,
            values: vec![
                0.25, -0.5, 0.0625, 0.75, -0.375, 0.125, 0.5, -0.25, 0.5, 0.0625, -0.375, 0.125,
            ],
        },
    ]
}

#[test]
fn riemannion_exact_killer() {
    let _lock = crate::TELEMETRY_LOCK.lock().unwrap();
    for dev in [Device::Cpu, Device::Gpu] {
        let [mut a, mut b, d0] = fixture();
        let mut params = vec![a.array(dev), b.array(dev)];
        let cfg = RiemannionConfig {
            weight_decay: WD,
            grad_clip: Some(CLIP),
        };
        let mut opt = Riemannion::new(&params, ETA, cfg).unwrap();
        let mut m = [Mat::new(2, 4, |_, _| 0.0), Mat::new(3, 2, |_, _| 0.0)];
        for sign in [1.0, -1.0] {
            let d = d0.scaled(sign);
            let ga = b.t().mul(&d);
            let gb = d.mul(&a.t());
            let (u, v, g) = tangent(&a, &b, &ga, &gb);
            let n = ops::sqrt(ops::add(norm2(&g[0].values), norm2(&g[1].values)));
            let gc = g.clone().map(|p| {
                if n > CLIP {
                    p.scaled(ops::div(CLIP, n))
                } else {
                    p
                }
            });
            let beta = f32::from_bits(0x3f66_6666);
            let gm =
                std::array::from_fn::<_, 2, _>(|i| m[i].scaled(beta).combine(&gc[i], ops::add));
            let (qf, rf) = qr(&Mat::join(&[&u, &gm[1]]), true);
            let (qe, re) = qr(&Mat::join(&[&gm[0].t(), &v]), true);
            let c = rf.mul(&re.t());
            let h = reduce::max_row_f32(&c.values.iter().map(|v| v.abs()).collect::<Vec<_>>());
            let w = Mat::new(c.rows, c.cols, |i, j| ops::div(c.at(i, j), h));
            let s = ops::sqrt(norm2(&w.values));
            let mut x = Mat::new(w.rows, w.cols, |i, j| ops::div(w.at(i, j), s));
            let mut trace = RiemannionTrace::default();
            let grads = [ga.array(dev), gb.array(dev)];
            let mut resumed =
                Riemannion::from_state(&params, ETA, cfg, opt.steps(), opt.momentum().to_vec())
                    .unwrap();
            let new = opt.step_pairs_traced(&params, &grads, &mut trace).unwrap();
            let replay = resumed.step_pairs(&params, &grads).unwrap();
            assert_eq!(opt.steps(), resumed.steps());
            let gt = trace.projected.unwrap();
            let ct = trace.clipped.unwrap();
            let mt = trace.momentum.unwrap();
            for i in 0..2 {
                g[i].assert_bits(&gt[i], "gradient projection");
                gc[i].assert_bits(&ct[i], "clipped projection");
                gm[i].assert_bits(&mt[i], "momentum before orthogonalization");
            }
            assert_eq!(trace.ns_cores.len(), 5);
            for (i, core) in trace.ns_cores.iter().enumerate() {
                x = x
                    .scaled(1.5)
                    .combine(&x.mul(&x.t()).mul(&x).scaled(0.5), ops::sub);
                x.assert_bits(core, &format!("Newton–Schulz core {i}"));
            }
            let dir = project(&u, &v, &qf.mul(&x), &qe.t());
            let dt = trace.direction.unwrap();
            for i in 0..2 {
                dir[i].assert_bits(&dt[i], "orthogonal direction");
            }
            let [an, bn] =
                orthographic(&a, &b, &u, &v, &dir, ETA, ops::sub(1.0, ops::mul(ETA, WD)));
            m = project(
                &qr(&bn, false).0,
                &qr(&an.t(), false).0,
                &Mat::join(&[&u, &dir[1]]),
                &Mat::join(&[&dir[0].t(), &v]).t(),
            );
            an.assert_bits(&new[0], "A");
            bn.assert_bits(&new[1], "B");
            for i in 0..2 {
                m[i].assert_bits(&opt.momentum()[i], "transported momentum");
                m[i].assert_bits(&resumed.momentum()[i], "resumed momentum");
                assert_eq!(
                    new[i].to_bits().unwrap(),
                    replay[i].to_bits().unwrap(),
                    "resumed factor {i}"
                );
            }
            (a, b, params) = (an, bn, new);
        }
    }
}

#[test]
fn riemannion_exact_killer_global_clip_and_refusals() {
    for dev in [Device::Cpu, Device::Gpu] {
        let array = |x| Array::from_slice(&[x], &[1, 1], dev).unwrap();
        let params = [array(1.0), array(1.0), array(1.0), array(1.0)];
        let gs = [array(0.75), array(0.0), array(0.875), array(0.0)];
        let mut trace = RiemannionTrace {
            pair: 1,
            ..Default::default()
        };
        let cfg = RiemannionConfig {
            weight_decay: 0.0,
            grad_clip: Some(1.0),
        };
        let mut opt = Riemannion::new(&params, 0.0, cfg).unwrap();
        let zero_changes = opt.step_pairs_traced(&params, &gs, &mut trace).unwrap();
        let n = ops::sqrt(ops::add(ops::mul(0.75, 0.75), ops::mul(0.875, 0.875)));
        assert_eq!(
            trace.clipped.unwrap()[0].to_bits().unwrap(),
            [ops::mul(0.875, ops::div(1.0, n)).to_bits()]
        );
        for p in zero_changes {
            assert_eq!(p.to_bits().unwrap(), [1.0f32.to_bits()]);
        }
        let m = opt
            .momentum()
            .iter()
            .map(|m| m.to_bits().unwrap())
            .collect::<Vec<_>>();
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = opt
                .step_pairs(&params, &[array(x), array(0.0), array(0.0), array(0.0)])
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("riemannion step refused: non-finite input or intermediate")
            );
            assert_eq!(opt.steps(), 1);
            assert_eq!(
                m,
                opt.momentum()
                    .iter()
                    .map(|m| m.to_bits().unwrap())
                    .collect::<Vec<_>>()
            );
        }
        let p = &params[..2];
        let g = &[array(1.0), array(1.0)];
        let zero = Riemannion::new(&[array(1.0), array(0.0)], ETA, cfg);
        assert!(
            matches!(zero, Err(rustymetal::Error::InvalidArgument(s)) if s == "riemannion requires full-rank LoRA factors")
        );
        let mut decay = Riemannion::new(
            p,
            1.0,
            RiemannionConfig {
                weight_decay: 1.0,
                grad_clip: None,
            },
        )
        .unwrap();
        assert!(
            matches!(decay.step_pairs(p, g), Err(rustymetal::Error::Internal(s)) if s == "riemannion step refused: non-positive decay factor")
        );
        let mut chart = Riemannion::new(p, 1.0, RiemannionConfig::default()).unwrap();
        assert!(
            matches!(chart.step_pairs(p, g), Err(rustymetal::Error::Internal(s)) if s == "riemannion step refused: rank-deficient retraction")
        );
        let mut pure_decay = Riemannion::new(
            p,
            ETA,
            RiemannionConfig {
                weight_decay: WD,
                grad_clip: None,
            },
        )
        .unwrap();
        let z = [array(-0.0), array(f32::from_bits(1))];
        let next = pure_decay.step_pairs(p, &z).unwrap();
        assert_eq!(next[0].to_bits().unwrap(), [1.0f32.to_bits()]);
        assert_eq!(
            next[1].to_bits().unwrap(),
            [ops::sub(1.0, ops::mul(ETA, WD)).to_bits()]
        );
    }
}

#[test]
fn riemannion_exact_killer_retraction_slope_and_gauge() {
    let h = 1.0f32 / 1024.0;
    let [a, b, d] = fixture();
    for dev in [Device::Cpu, Device::Gpu] {
        let run = |a: &Mat, b: &Mat, d: &Mat, eta| {
            let params = [a.array(dev), b.array(dev)];
            let grads = [b.t().mul(d).array(dev), d.mul(&a.t()).array(dev)];
            let mut opt = Riemannion::new(&params, eta, RiemannionConfig::default()).unwrap();
            let mut trace = RiemannionTrace::default();
            let p = opt.step_pairs_traced(&params, &grads, &mut trace).unwrap();
            (
                p[1].try_matmul(&p[0]).unwrap().to_vec().unwrap(),
                trace.direction.unwrap(),
            )
        };
        let (plus, [hd, kd]) = run(&a, &b, &d, h);
        let (minus, _) = run(&a, &b, &d.scaled(-1.0), h);
        let (u, _) = qr(&b, false);
        let (v, _) = qr(&a.t(), false);
        let uh = u.array(dev).try_matmul(&hd).unwrap();
        let kv = kd.try_matmul(&v.t().array(dev)).unwrap();
        let target = uh
            .try_binary(&kv, rustymetal::BinaryOp::Add)
            .unwrap()
            .to_vec()
            .unwrap();
        for ((p, m), slope) in plus.iter().zip(&minus).zip(target) {
            let actual = ops::div(ops::sub(*p, *m), -2.0 * h);
            assert!((actual - slope).abs() <= 1.0f32.max(slope.abs()) / 1024.0);
        }
        let ag = Mat::new(2, 4, |i, j| ops::mul(a.at(i, j), [0.5, 2.0][i]));
        let bg = Mat::new(3, 2, |i, j| ops::mul(b.at(i, j), [2.0, 0.5][j]));
        let (gauged, _) = run(&ag, &bg, &d, h);
        assert_eq!(
            plus.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            gauged.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}
