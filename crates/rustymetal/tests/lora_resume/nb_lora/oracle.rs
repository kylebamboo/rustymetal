use super::*;
use reference::ops::{fma, mul, sub};
use rustymetal::{Array, grad::value_and_grad};

pub(super) fn leakage_bound(a_norm: f64, r: usize, k: usize, p: usize) -> f64 {
    let tol =
        reference::procrustes::ortho_tol_f32(k.max(p)) + 4.0 * D as f64 * f64::from(f32::EPSILON);
    a_norm * tol + 4.0 * k as f64 * ((r * D) as f64).sqrt() * f64::from(f32::MIN_POSITIVE)
}

fn k_chain(k: usize, a: impl Fn(usize) -> f32, b: impl Fn(usize) -> f32) -> f32 {
    (0..k).fold(0.0, |acc, i| fma(a(i), b(i), acc))
}

#[test]
fn exact_ftz_underflow_floor() {
    let k = D - 1;
    let mut u = [0.0; D];
    u[..2].copy_from_slice(&[0.6_f32, 0.8]);
    let u64 = u.map(f64::from);
    let q = reference::procrustes::householder_complement(&u64, D, 1).unwrap();
    let ns: Vec<_> = q.into_iter().map(|v| v as f32).collect();
    let mut a = vec![0.0; k];
    a[0] = 1.5 * f32::MIN_POSITIVE;
    let fold: Vec<_> = (0..D)
        .map(|d| k_chain(k, |i| a[i], |i| ns[d * k + i]))
        .collect();
    assert!(fold[0].is_normal());
    assert_eq!(fold[1], 0.0, "the second product flushes to zero");
    let leak = u64
        .iter()
        .zip(fold)
        .map(|(u, w)| u * f64::from(w))
        .sum::<f64>()
        .abs();
    let a_norm = f64::from(a[0]);
    assert!(
        leak > a_norm * 0.4,
        "exercise the leakage missed by the relative-only bound"
    );
    assert!(
        leak <= leakage_bound(a_norm, 1, k, 1),
        "underflow leakage {leak}"
    );
}

#[test]
fn weight_fold_order_and_a_vjp() {
    let case = Case::new(NullBasisMode::Complement);
    let (model, _) = case.setup(Device::Cpu, TrainingCheckpointSchedule::Interval(0));
    let mut layer = model
        .adapter
        .as_ref()
        .unwrap()
        .get(0, Module::Q)
        .unwrap()
        .clone();
    let basis = layer.null_basis().unwrap();
    let k = basis.shape()[1];
    let ns = basis.to_vec().unwrap();
    let mut rng = reference::rng::Rng::new(612);
    let a: Vec<_> = (0..k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let x: Vec<_> = (0..D)
        .map(|i| if i % 2 == 0 { 32.0 } else { -32.0 } + rng.uniform(-2.0, 2.0))
        .collect();
    let b = 0.6875;
    let base = 0.25;
    let folded: Vec<_> = (0..D)
        .map(|d| k_chain(k, |i| a[i], |i| ns[d * k + i]))
        .collect();
    let expected_h = k_chain(D, |d| x[d], |d| folded[d]);
    let projected: Vec<_> = (0..k)
        .map(|i| k_chain(D, |d| x[d], |d| ns[d * k + i]))
        .collect();
    let activation_h = k_chain(k, |i| projected[i], |i| a[i]);
    let output = |h| sub(base, fma(h, -b, 0.0));
    assert_ne!(
        output(expected_h).to_bits(),
        output(activation_h).to_bits(),
        "the oracle fixture must distinguish the two F32 associations"
    );

    let row = |v: &[f32]| Array::from_slice(v, &[1, v.len()], Device::Cpu).unwrap();
    let x_arr = row(&x);
    let base_arr = row(&[base]);
    layer.b = row(&[b]);
    layer.scale = 1.0;
    let eval = |a: &Array| {
        let mut layer = layer.clone();
        layer.a = a.clone();
        layer.apply(&x_arr, &base_arr)
    };
    let (value, grad) = value_and_grad(|params| eval(&params[0]), &[row(&a)]).unwrap();
    assert_eq!(
        value.to_bits().unwrap(),
        [output(expected_h).to_bits()],
        "forward at 0 ULP"
    );
    let grad_eff: Vec<_> = x.iter().map(|&v| mul(b, v)).collect();
    let expected_grad: Vec<_> = (0..k)
        .map(|i| k_chain(D, |d| grad_eff[d], |d| ns[d * k + i]).to_bits())
        .collect();
    assert_eq!(
        grad[0].to_bits().unwrap(),
        expected_grad,
        "fold VJP at 0 ULP"
    );

    let direction: Vec<_> = (0..k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let slope = grad[0]
        .to_vec()
        .unwrap()
        .iter()
        .zip(&direction)
        .map(|(&g, &v)| f64::from(g) * f64::from(v))
        .sum::<f64>();
    let eps = 1.0 / 256.0;
    let perturb = |step: f32| {
        let values: Vec<_> = a
            .iter()
            .zip(&direction)
            .map(|(&a, &v)| fma(step, v, a))
            .collect();
        f64::from(eval(&row(&values)).unwrap().to_vec().unwrap()[0])
    };
    let fd = (perturb(eps) - perturb(-eps)) / (2.0 * f64::from(eps));
    assert!(slope.abs() > 1.0, "nontrivial directional derivative");
    assert!(
        (fd - slope).abs() <= 1e-3 * slope.abs().max(1.0),
        "finite difference {fd}, VJP {slope}"
    );
}
