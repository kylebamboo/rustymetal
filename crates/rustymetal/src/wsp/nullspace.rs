//! T0 host `f64` column-sparse AlphaEdit null-space solver (Regime-1 smooth ridge and Regime-2
//! Woodbury with multi-round `K₁` folding) and `--kv-axioms` JSONL parser
//! (`docs/FP_CONTRACT_WSP.md` §12.2).

use super::low_rank::{MAX_LOW_RANK, decode_f64_hex_array};
use super::ops::{PullbackKind, effective_dir_f64};
use super::session::{TensorTarget, WeightEditSession};
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::{Error, Result};
use reference::cholesky::{CholeskyError, NB, PackedTileCholesky};
use std::path::Path;

/// Default null-space regularization weight `λ_null` (`1.0`, finite `>= 0`).
pub const DEFAULT_NULL_LAMBDA: f64 = 1.0;
/// Default absolute ridge regularization `λ₂` (`1e-2`, finite `> 0`).
pub const DEFAULT_RIDGE_LAMBDA: f64 = 1e-2;
/// Default prior-round committed-key weight `λ_prev` (`1.0`, finite `>= 0`).
pub const DEFAULT_PREV_LAMBDA: f64 = 1.0;

/// Validated null-space regularization hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NullSpaceHyperparams {
    pub lambda_null: f64,
    pub lambda2: f64,
    pub lambda_prev: f64,
}

impl Default for NullSpaceHyperparams {
    fn default() -> Self {
        Self {
            lambda_null: DEFAULT_NULL_LAMBDA,
            lambda2: DEFAULT_RIDGE_LAMBDA,
            lambda_prev: DEFAULT_PREV_LAMBDA,
        }
    }
}

impl NullSpaceHyperparams {
    pub fn validate(&self) -> Result<()> {
        if !self.lambda_null.is_finite() || self.lambda_null < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: lambda_null must be finite and >= 0, got {}",
                self.lambda_null
            )));
        }
        if !self.lambda2.is_finite() || self.lambda2 <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: lambda2 must be finite and > 0, got {}",
                self.lambda2
            )));
        }
        if !self.lambda_prev.is_finite() || self.lambda_prev < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: lambda_prev must be finite and >= 0, got {}",
                self.lambda_prev
            )));
        }
        Ok(())
    }
}

/// Fail-closed pre-down axiom target guard: refuses post-normed / `down_exps_scale` / post-shortconv
/// targets with the pinned refusal string.
pub fn check_predown_axiom_supported(model: &LlamaModel) -> Result<()> {
    if model.gemma4.is_some() || model.inkling2.is_some() {
        return Err(Error::Unsupported(
            "wsp-nullspace: axiom is pre-down output; post-norm and down_exps_scale targets are refused"
                .into(),
        ));
    }
    Ok(())
}

/// Project residual-space `d_raw` through `session`'s two-pass MGS (`project_candidate`) for
/// `(layer, target)` and apply the target's linear pullback (`effective_dir_f64`) **exactly once**.
///
/// Returns `(d_res_unit, u_eff)` where `d_res_unit` lives in residual coordinates (for column
/// localization and `session.commit_direction`) and `u_eff` lives in pre-post-norm weight-output
/// coordinates (for forming Regime-1 `AddLowRank` / `AddExpertLowRank` factors `U = u_eff`,
/// `V_{raw,C} = -α (u_effᵀ W[:, C])ᵀ`).
pub fn regime1_pullback_dir_t0(
    model: &LlamaModel,
    session: &WeightEditSession,
    layer: usize,
    target: TensorTarget,
    d_raw: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let d_res_unit = session.project_candidate(layer, target, d_raw)?;
    let pb = match target {
        TensorTarget::AttnOut => PullbackKind::AttnOut,
        TensorTarget::SharedDown => PullbackKind::DenseMlp,
        TensorTarget::ExpertDown(_) => {
            if model.gemma4.is_some() {
                PullbackKind::Gemma4MoeDown
            } else {
                PullbackKind::StandardMoeDown
            }
        }
    };
    let u_eff = effective_dir_f64(model, layer, pb, &d_res_unit)?;
    Ok((d_res_unit, u_eff))
}

fn map_chol_err(err: CholeskyError) -> Error {
    match err {
        CholeskyError::NotPositiveDefinite { index, diag } => Error::InvalidArgument(format!(
            "wsp-nullspace: Cholesky NotPositiveDefinite at pivot {index} (diag={diag:e})"
        )),
        other => Error::Internal(format!("wsp-nullspace: unexpected Cholesky error: {other}")),
    }
}

#[inline]
fn get_lower_tri(g: &PackedTileCholesky, i: usize, j: usize) -> f64 {
    debug_assert!(i >= j);
    let (bi, r) = (i / NB, i % NB);
    let (bj, c) = (j / NB, j % NB);
    g.tile(bi, bj)[r * NB + c]
}

#[inline]
fn set_lower_tri(g: &mut PackedTileCholesky, i: usize, j: usize, v: f64) {
    debug_assert!(i >= j);
    let (bi, r) = (i / NB, i % NB);
    let (bj, c) = (j / NB, j % NB);
    g.tile_mut(bi, bj)[r * NB + c] = v;
}

/// Extract the `|C| × |C|` lower-triangular principal submatrix `G_{C,C}` from a full `d_ff × d_ff`
/// `PackedTileCholesky` over sorted unique column indices `cols` (`None` clones full `G`).
pub fn extract_principal_submatrix_t0(
    gram: &PackedTileCholesky,
    cols: Option<&[u32]>,
) -> Result<PackedTileCholesky> {
    let d_ff = gram.dim();
    if d_ff == 0 {
        return Err(Error::InvalidArgument("wsp-nullspace: Gram dimension must be >= 1".into()));
    }
    let Some(c_slice) = cols else {
        return Ok(gram.clone());
    };
    if c_slice.is_empty() {
        return Err(Error::InvalidArgument("wsp-nullspace: cols must be non-empty".into()));
    }
    let mut prev: Option<u32> = None;
    for &c in c_slice {
        if (c as usize) >= d_ff {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: column {c} out of range for d_ff={d_ff}"
            )));
        }
        if let Some(p) = prev
            && c <= p
        {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: cols must be strictly ascending without duplicates (got {p} then {c})"
            )));
        }
        prev = Some(c);
    }
    let nc = c_slice.len();
    let mut sub = PackedTileCholesky::new_zeroed(nc);
    for (a, &ga_u32) in c_slice.iter().enumerate() {
        let ga = ga_u32 as usize;
        for (b, &gb_u32) in c_slice.iter().enumerate().take(a + 1) {
            let gb = gb_u32 as usize;
            let val = get_lower_tri(gram, ga, gb);
            set_lower_tri(&mut sub, a, b, val);
        }
    }
    Ok(sub)
}

/// Form and factor `C₀_{C,C} = λ_null G_{C,C} + λ_prev Σ k_{s,C} k_{s,C}ᵀ + λ₂ I_{|C|}` in T0
/// `f64` using absolute `λ₂ > 0` (never `apply_relative_damping_t0`).
pub fn prepare_and_factor_c0_t0(
    gram: &PackedTileCholesky,
    cols: Option<&[u32]>,
    committed_keys: &[Vec<f64>],
    hp: &NullSpaceHyperparams,
    n_threads: usize,
) -> Result<PackedTileCholesky> {
    hp.validate()?;
    let d_ff = gram.dim();
    let mut c0 = extract_principal_submatrix_t0(gram, cols)?;
    let nc = c0.dim();
    let nt = c0.num_tile_blocks();

    // 1. Scale lower-tri G_{C,C} by λ_null (0.0 legal).
    for bj in 0..nt {
        let jb = (nc - bj * NB).min(NB);
        for bi in bj..nt {
            let ib = (nc - bi * NB).min(NB);
            let tile = c0.tile_mut(bi, bj);
            for r in 0..ib {
                let c_lim = if bi == bj { r + 1 } else { jb };
                for c in 0..c_lim {
                    let v = tile[r * NB + c];
                    let scaled = if hp.lambda_null == 0.0 { 0.0_f64 } else { v * hp.lambda_null };
                    if !scaled.is_finite() {
                        return Err(Error::Format(format!(
                            "wsp-nullspace: non-finite scaled Gram value ({scaled})"
                        )));
                    }
                    tile[r * NB + c] = scaled;
                }
            }
        }
    }

    // 2. Fold guard-accepted prior-round K₁ vectors (in commit order, if λ_prev > 0.0).
    if hp.lambda_prev > 0.0 {
        for (ki, kvec) in committed_keys.iter().enumerate() {
            if kvec.len() != d_ff {
                return Err(Error::InvalidArgument(format!(
                    "wsp-nullspace: committed_keys[{ki}] len {} != d_ff {d_ff}",
                    kvec.len()
                )));
            }
            for bj in 0..nt {
                let jb = (nc - bj * NB).min(NB);
                for bi in bj..nt {
                    let ib = (nc - bi * NB).min(NB);
                    let tile = c0.tile_mut(bi, bj);
                    for r in 0..ib {
                        let ia = bi * NB + r;
                        let col_a = cols.map_or(ia, |cs| cs[ia] as usize);
                        let ka = kvec[col_a];
                        let c_lim = if bi == bj { r + 1 } else { jb };
                        for c in 0..c_lim {
                            let ib_idx = bj * NB + c;
                            let col_b = cols.map_or(ib_idx, |cs| cs[ib_idx] as usize);
                            let kb = kvec[col_b];
                            let next = tile[r * NB + c] + hp.lambda_prev * (ka * kb);
                            if !next.is_finite() {
                                return Err(Error::Format(format!(
                                    "wsp-nullspace: non-finite committed_keys fold ({next})"
                                )));
                            }
                            tile[r * NB + c] = next;
                        }
                    }
                }
            }
        }
    }

    // 3. Add absolute λ₂ > 0 to diagonal 0..nc (NEVER apply_relative_damping_t0).
    for b in 0..nt {
        let kb = (nc - b * NB).min(NB);
        let tile = c0.tile_mut(b, b);
        for r in 0..kb {
            let next = tile[r * NB + r] + hp.lambda2;
            if !next.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-nullspace: non-finite diagonal after lambda2 ({next})"
                )));
            }
            tile[r * NB + r] = next;
        }
    }

    // 4. Factor C₀ = L Lᵀ in-place (`0-ULP` across threads).
    c0.factorize_t0(n_threads, reference::ops::sqrt_f64)
        .map_err(map_chol_err)?;
    Ok(c0)
}

/// Solved low-rank factors `(U [rows, r], V [|C|, r])` representing `ΔW[:, C] = U Vᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankFactors {
    pub rank: usize,
    pub u_f64: Vec<f64>,
    pub v_f64: Vec<f64>,
}

/// Regime-1 smooth ridge projection (`Δ_des[:, C] = U_raw V_{raw,C}ᵀ`, `1 <= r <= 32`):
/// solves `C₀_{C,C} Y_C = V_{raw,C}` and returns `(U = U_raw, V = λ₂ Y_C)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_regime1_t0(
    c0_factored: &PackedTileCholesky,
    u_raw: &[f64],
    v_raw_c: &[f64],
    rows: usize,
    rank: usize,
    lambda2: f64,
    n_threads: usize,
) -> Result<LowRankFactors> {
    if rank == 0 || rank > MAX_LOW_RANK {
        return Err(Error::InvalidArgument(format!(
            "wsp-nullspace: rank r={rank} must be in 1..={MAX_LOW_RANK}"
        )));
    }
    if !lambda2.is_finite() || lambda2 <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "wsp-nullspace: lambda2 must be finite and > 0, got {lambda2}"
        )));
    }
    let nc = c0_factored.dim();
    if u_raw.len() != rows * rank || v_raw_c.len() != nc * rank {
        return Err(Error::InvalidArgument(
            "wsp-nullspace: Regime-1 factor dimension mismatch".into(),
        ));
    }
    if u_raw.iter().any(|x| !x.is_finite()) || v_raw_c.iter().any(|x| !x.is_finite()) {
        return Err(Error::Format("wsp-nullspace: non-finite Regime-1 inputs".into()));
    }
    // Build RHS [rank, nc] where row a is column a of v_raw_c.
    let mut rhs = vec![0.0_f64; rank * nc];
    for p in 0..nc {
        for a in 0..rank {
            rhs[a * nc + p] = v_raw_c[p * rank + a];
        }
    }
    c0_factored
        .solve_rhs_rows_in_place_t0(&mut rhs, rank, n_threads)
        .map_err(map_chol_err)?;

    let mut v_out = vec![0.0_f64; nc * rank];
    for p in 0..nc {
        for a in 0..rank {
            let val = lambda2 * rhs[a * nc + p];
            if !val.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-nullspace: non-finite Regime-1 solution ({val})"
                )));
            }
            v_out[p * rank + a] = val;
        }
    }
    Ok(LowRankFactors {
        rank,
        u_f64: u_raw.to_vec(),
        v_f64: v_out,
    })
}

/// Regime-2 Woodbury closed-form associative write (`W' K₁ ≈ V_*` with `ΔW[:, j] = 0` for `j ∉ C`,
/// `1 <= r <= 32`):
/// - `w_f32`: full `[rows, d_ff]` current weight matrix
/// - `k1`: full-width `[d_ff, rank]` keys (`k1[j * rank + a]`)
/// - `v_star`: target `[rows, rank]` outputs (`v_star[m * rank + a]`)
///   (if `is_delta == true`, `v_star` is already the residual `R = V_* - W K₁`!)
#[allow(clippy::too_many_arguments)]
pub fn solve_regime2_woodbury_t0(
    c0_factored: &PackedTileCholesky,
    w_f32: Option<&[f32]>,
    k1: &[f64],
    v_target_or_delta: &[f64],
    cols: Option<&[u32]>,
    rows: usize,
    d_ff: usize,
    rank: usize,
    n_threads: usize,
) -> Result<LowRankFactors> {
    if rank == 0 || rank > MAX_LOW_RANK {
        return Err(Error::InvalidArgument(format!(
            "wsp-nullspace: rank r={rank} must be in 1..={MAX_LOW_RANK}"
        )));
    }
    let nc = c0_factored.dim();
    let expected_nc = cols.map_or(d_ff, <[u32]>::len);
    if nc != expected_nc {
        return Err(Error::InvalidArgument(format!(
            "wsp-nullspace: C0 dim {nc} != |C| {expected_nc}"
        )));
    }
    if k1.len() != d_ff * rank || v_target_or_delta.len() != rows * rank {
        return Err(Error::InvalidArgument(
            "wsp-nullspace: Regime-2 K1 or V_* dimension mismatch".into(),
        ));
    }
    if k1.iter().any(|x| !x.is_finite()) || v_target_or_delta.iter().any(|x| !x.is_finite()) {
        return Err(Error::Format("wsp-nullspace: non-finite Regime-2 inputs".into()));
    }

    // 1. Residual R[m, a] = V_*[m, a] - Σ_{j=0..d_ff} f64(W[m, j]) * K1[j, a] (or direct δ if w_f32 is None).
    let mut residual = vec![0.0_f64; rows * rank];
    match w_f32 {
        Some(w) => {
            if w.len() != rows * d_ff {
                return Err(Error::InvalidArgument(
                    "wsp-nullspace: W matrix length mismatch".into(),
                ));
            }
            for m in 0..rows {
                let w_row = &w[m * d_ff..(m + 1) * d_ff];
                for a in 0..rank {
                    let mut wk = 0.0_f64;
                    for j in 0..d_ff {
                        wk += f64::from(w_row[j]) * k1[j * rank + a];
                    }
                    let r_val = v_target_or_delta[m * rank + a] - wk;
                    if !r_val.is_finite() {
                        return Err(Error::Format(format!(
                            "wsp-nullspace: non-finite residual ({r_val})"
                        )));
                    }
                    residual[m * rank + a] = r_val;
                }
            }
        }
        None => {
            residual.copy_from_slice(v_target_or_delta);
        }
    }

    // 2. Slice K_{1,C} and solve C₀_{C,C} Y_C = K_{1,C}.
    let mut k1_c = vec![0.0_f64; nc * rank];
    let mut y_rhs = vec![0.0_f64; rank * nc];
    for p in 0..nc {
        let j = cols.map_or(p, |cs| cs[p] as usize);
        for a in 0..rank {
            let kval = k1[j * rank + a];
            k1_c[p * rank + a] = kval;
            y_rhs[a * nc + p] = kval;
        }
    }
    c0_factored
        .solve_rhs_rows_in_place_t0(&mut y_rhs, rank, n_threads)
        .map_err(map_chol_err)?;

    // 3. Form S[a, b] = δ_{ab} + Σ_{p=0..|C|} K_{1,C}[p, a] * Y_C[p, b] (ascending p).
    let mut s_mat = PackedTileCholesky::new_zeroed(rank);
    for a in 0..rank {
        for b in 0..=a {
            let mut s = if a == b { 1.0_f64 } else { 0.0_f64 };
            for p in 0..nc {
                s += k1_c[p * rank + a] * y_rhs[b * nc + p];
            }
            if !s.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-nullspace: non-finite Woodbury S[{a},{b}] ({s})"
                )));
            }
            set_lower_tri(&mut s_mat, a, b, s);
        }
    }
    s_mat
        .factorize_t0(1, reference::ops::sqrt_f64)
        .map_err(map_chol_err)?;

    // 4. Solve S M = I_r.
    let mut m_mat = vec![0.0_f64; rank * rank];
    for a in 0..rank {
        m_mat[a * rank + a] = 1.0_f64;
    }
    s_mat
        .solve_rhs_rows_in_place_t0(&mut m_mat, rank, 1)
        .map_err(map_chol_err)?;

    // 5. U = R M ([rows, rank]), V = Y_C ([nc, rank]).
    let mut u_out = vec![0.0_f64; rows * rank];
    for m in 0..rows {
        for b in 0..rank {
            let mut acc = 0.0_f64;
            for a in 0..rank {
                acc += residual[m * rank + a] * m_mat[a * rank + b];
            }
            if !acc.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-nullspace: non-finite Woodbury U[{m},{b}] ({acc})"
                )));
            }
            u_out[m * rank + b] = acc;
        }
    }
    let mut v_out = vec![0.0_f64; nc * rank];
    for p in 0..nc {
        for a in 0..rank {
            let val = y_rhs[a * nc + p];
            if !val.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-nullspace: non-finite Woodbury V[{p},{a}] ({val})"
                )));
            }
            v_out[p * rank + a] = val;
        }
    }
    Ok(LowRankFactors { rank, u_f64: u_out, v_f64: v_out })
}

/// One Regime-2 associative key-value axiom record (`--kv-axioms` / `wsp implant --axioms`).
#[derive(Clone, Debug, PartialEq)]
pub struct KvAxiomRecord {
    pub prompt_tokens: Vec<u32>,
    pub key_pos: usize,
    pub target_prompt_tokens: Vec<u32>,
    pub target_pos: usize,
    pub layer: usize,
    pub expert: Option<usize>,
    pub v_delta_f64: Option<Vec<f64>>,
}

fn parse_u32_vec(doc: &Json, field: &str) -> Option<Vec<u32>> {
    let arr = doc.get(field)?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(u32::try_from(v.as_u64()?).ok()?);
    }
    Some(out)
}

/// Parse and validate a JSONL file of [`KvAxiomRecord`]s (`approved-spec.md` §2.2).
pub fn parse_kv_axioms_jsonl(text: &str, flag: &str, path: &Path) -> Result<Vec<KvAxiomRecord>> {
    let p = path.display();
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let n = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(doc) = json::parse(trimmed) else {
            return Err(Error::InvalidArgument(format!("{flag} {p} line {n}: malformed JSON")));
        };
        if doc.as_object().is_none() {
            return Err(Error::InvalidArgument(format!("{flag} {p} line {n}: malformed JSON")));
        }
        let Some(prompt_tokens) = parse_u32_vec(&doc, "prompt_tokens") else {
            return Err(Error::InvalidArgument(format!(
                "{flag} {p} line {n}: prompt_tokens must be a non-empty array of u32"
            )));
        };
        let Some(key_pos) = doc
            .get("key_pos")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&k| k < prompt_tokens.len())
        else {
            return Err(Error::InvalidArgument(format!(
                "{flag} {p} line {n}: key_pos must be < prompt_tokens.len()"
            )));
        };
        let Some(target_prompt_tokens) = parse_u32_vec(&doc, "target_prompt_tokens") else {
            return Err(Error::InvalidArgument(format!(
                "{flag} {p} line {n}: target_prompt_tokens must be a non-empty array of u32"
            )));
        };
        let Some(target_pos) = doc
            .get("target_pos")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&k| k < target_prompt_tokens.len())
        else {
            return Err(Error::InvalidArgument(format!(
                "{flag} {p} line {n}: target_pos must be < target_prompt_tokens.len()"
            )));
        };
        let Some(layer) = doc
            .get("layer")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
        else {
            return Err(Error::InvalidArgument(format!(
                "{flag} {p} line {n}: layer must be a non-negative integer"
            )));
        };
        let expert = match doc.get("expert") {
            None | Some(Json::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "{flag} {p} line {n}: expert must be an integer or null"
                        ))
                    })?,
            ),
        };
        let v_delta_f64 = match doc.get("v_delta_f64_bits_hex") {
            None | Some(Json::Null) => None,
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| {
                    Error::Format(format!(
                        "{flag} {p} line {n}: v_delta_f64_bits_hex must be an array"
                    ))
                })?;
                Some(decode_f64_hex_array(arr, &format!("{flag} {p} line {n} v_delta_f64_bits_hex"))?)
            }
        };
        out.push(KvAxiomRecord {
            prompt_tokens,
            key_pos,
            target_prompt_tokens,
            target_pos,
            layer,
            expert,
            v_delta_f64,
        });
    }
    if out.is_empty() {
        return Err(Error::InvalidArgument(format!("{flag} {p} contains no axioms")));
    }
    Ok(out)
}
