//! GLM-5.4 (`GlmLoop`) looped-core schedule, `loop_region_gate_1_{0,1}` arithmetic, gate tensor
//! alias resolution, and post-RoPE normalized Hadamard transform for the `glm_loop` indexer
//! (`0-ULP` GPU == CPU).

use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Separate RMSNorm epsilon for `loop_region_gate_1_{0,1}` (`2^-23`, matching upstream SGLang /
/// HF BF16 gate entry norm; distinct from decoder block `rms_norm_eps = 1e-5`).
pub const GATE_RMS_NORM_EPS: f32 = f32::from_bits(0x3400_0000);

/// Supported prefixes for loop gate tensor names (`3 prefixes x 2 base names = 6 aliases`).
pub const LOOP_GATE_PREFIXES: [&str; 3] = ["", "model.language_model.", "model."];

/// Configuration of the looped core in a GLM-5.4 (`GlmLoop`) decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm5LoopConfig {
    /// First physical layer index in the looped core (`26` on GLM-5.4).
    pub loop_start: usize,
    /// Exclusive end physical layer index in the looped core (`54` on GLM-5.4).
    pub loop_end: usize,
    /// Number of execution cycles through `loop_start..loop_end` (`2` on GLM-5.4; must be `>= 2`).
    pub loop_cycles: usize,
    /// Strict causal sliding-window size for Pass 2 Bank 2 (`128` on GLM-5.4; must be `>= 1`).
    pub loop_swa_window: usize,
    /// Apply upstream HF/SGLang BF16/activation-dtype rounding boundaries on gate RMSNorm output,
    /// biased logit, sigmoid, and unfused `sub`/`mul`/`add` blend steps (`true` by default).
    pub loop_gate_norm_cast_bf16: bool,
}

impl Glm5LoopConfig {
    /// Number of physical layers inside one loop cycle (`loop_end - loop_start`).
    pub fn core_len(&self) -> usize {
        self.loop_end.saturating_sub(self.loop_start)
    }

    /// Total logical KV cache slots (`num_layers + (loop_cycles - 1) * core_len`).
    pub fn cache_slots(&self, num_layers: usize) -> usize {
        num_layers + self.loop_cycles.saturating_sub(1) * self.core_len()
    }

    /// Validate looped-core configuration and optional gate count against all pinned invariants.
    pub fn validate(&self, num_layers: usize, hc_mult: usize, num_gates: Option<usize>) -> Result<()> {
        if self.loop_cycles < 2 {
            return Err(Error::InvalidArgument(format!(
                "Glm5LoopConfig: loop_cycles must be >= 2, got {}",
                self.loop_cycles
            )));
        }
        self.validate_common(num_layers, hc_mult, num_gates)
    }

    /// Runtime execution check allowing `--loop-passes 1..=P` reduced-pass inference.
    pub(crate) fn validate_exec(&self, num_layers: usize, hc_mult: usize, num_gates: usize) -> Result<()> {
        if self.loop_cycles == 0 {
            return Err(Error::InvalidArgument("Glm5LoopConfig: loop_cycles must be >= 1, got 0".into()));
        }
        self.validate_common(num_layers, hc_mult, Some(num_gates))
    }

    fn validate_common(&self, num_layers: usize, hc_mult: usize, num_gates: Option<usize>) -> Result<()> {
        if self.loop_start >= self.loop_end || self.loop_end > num_layers {
            return Err(Error::InvalidArgument(format!(
                "Glm5LoopConfig: invalid loop range [{}, {}) for {num_layers} layers",
                self.loop_start, self.loop_end
            )));
        }
        if self.loop_swa_window == 0 {
            return Err(Error::InvalidArgument(
                "Glm5LoopConfig: loop_swa_window must be >= 1".into(),
            ));
        }
        if hc_mult != 1 {
            return Err(Error::InvalidArgument(format!(
                "Glm5LoopConfig: looped execution requires hc_mult == 1, got {hc_mult}"
            )));
        }
        if let Some(found) = num_gates
            && found != self.loop_cycles
        {
            return Err(Error::InvalidArgument(format!(
                "Glm5LoopConfig: expected {} loop_region_gate weights, found {found}",
                self.loop_cycles
            )));
        }
        Ok(())
    }
}

/// Scalar per-token gate applied at each loop cycle exit (`loop_region_gate_1_{c}`).
#[derive(Clone, Debug)]
pub struct Glm5LoopGate {
    /// `[1, hidden_size]` unquantized float weight (`BF16`/`F32`).
    pub weight: Array,
    /// `[1]` unquantized float bias (`BF16`/`F32`).
    pub bias: Array,
}

/// One logical execution step in a `Glm5Next` / `GlmLoop` forward pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LoopStep {
    /// Physical layer index into `Glm5Extra::layers` (`0..num_layers`).
    pub phys_layer: usize,
    /// Logical KV cache slot index (`0..cache_slots`).
    pub slot: usize,
    /// Index within the looped core (`0..core_len`), `Some(j)` on loop passes only.
    pub core_idx: Option<usize>,
    /// True on the first layer of any loop cycle (snapshot immutable `x_prev` before this block).
    pub is_cycle_start: bool,
    /// True on Pass 1 (`c == 0`) of the looped core (records Pass-1 KV & Top-K snapshot).
    pub is_pass1: bool,
    /// True on Pass 2+ (`c >= 1`) of the looped core (skips indexer, runs Two-Bank Sparse MLA).
    pub is_pass2: bool,
    /// `Some(c)` on the last layer of cycle `c` (apply `loop_gates[c]` after this block).
    pub exit_gate_cycle: Option<usize>,
}

/// Build the logical execution schedule for `num_layers` physical blocks.
///
/// When `loop_cfg` is `None`, returns the identity `0..num_layers` schedule (`slot == phys_layer`).
/// When `Some(lc)`, returns `Prelude (0..loop_start)` -> `loop_cycles` passes over
/// `loop_start..loop_end` (`c == 0` Pass 1, `c >= 1` Pass 2+) -> `Coda (loop_end..num_layers)`.
pub fn exec_schedule(num_layers: usize, loop_cfg: Option<&Glm5LoopConfig>) -> Vec<LoopStep> {
    let Some(lc) = loop_cfg else {
        return (0..num_layers)
            .map(|i| LoopStep {
                phys_layer: i,
                slot: i,
                core_idx: None,
                is_cycle_start: false,
                is_pass1: false,
                is_pass2: false,
                exit_gate_cycle: None,
            })
            .collect();
    };
    let core_len = lc.core_len();
    let mut steps = Vec::with_capacity(lc.cache_slots(num_layers));
    for i in 0..lc.loop_start {
        steps.push(LoopStep {
            phys_layer: i,
            slot: i,
            core_idx: None,
            is_cycle_start: false,
            is_pass1: false,
            is_pass2: false,
            exit_gate_cycle: None,
        });
    }
    for c in 0..lc.loop_cycles {
        for j in 0..core_len {
            let slot = lc.loop_start + c * core_len + j;
            steps.push(LoopStep {
                phys_layer: lc.loop_start + j,
                slot,
                core_idx: Some(j),
                is_cycle_start: j == 0,
                is_pass1: c == 0,
                is_pass2: c >= 1,
                exit_gate_cycle: (j + 1 == core_len).then_some(c),
            });
        }
    }
    let coda_base = lc.loop_start + lc.loop_cycles * core_len;
    for (k, phys) in (lc.loop_end..num_layers).enumerate() {
        steps.push(LoopStep {
            phys_layer: phys,
            slot: coda_base + k,
            core_idx: None,
            is_cycle_start: false,
            is_pass1: false,
            is_pass2: false,
            exit_gate_cycle: None,
        });
    }
    steps
}

/// Recognize any of the 6 loop gate tensor aliases:
/// `{ "", "model.language_model.", "model." } x { "loop_region_gate_1_{c}", "loop_damp_gates.{c}" }.{weight,bias}`.
///
/// Returns `Some((cycle_index, is_weight))` on match.
pub fn parse_loop_gate_alias(name: &str) -> Option<(usize, bool)> {
    let (base, is_weight) = if let Some(b) = name.strip_suffix(".weight") {
        (b, true)
    } else {
        (name.strip_suffix(".bias")?, false)
    };
    for pre in LOOP_GATE_PREFIXES {
        let Some(rest) = base.strip_prefix(pre) else { continue };
        let c_str = rest
            .strip_prefix("loop_region_gate_1_")
            .or_else(|| rest.strip_prefix("loop_damp_gates."));
        if let Some(cs) = c_str
            && let Ok(c) = cs.parse::<usize>()
            && cs == c.to_string()
        {
            return Some((c, is_weight));
        }
    }
    None
}

/// Apply `loop_region_gate_1_{c}` to cycle-entry snapshot `x_prev` and cycle-exit state `h`
/// (`[B, T, hidden]`, `0-ULP` GPU == CPU).
///
/// When `norm_cast_act` is `true` (upstream HF/SGLang BF16-compatible default), applies weightless
/// functional RMSNorm with [`GATE_RMS_NORM_EPS`] (`2^-23`), rounds the RMSNorm output to
/// activation dtype `act`, accumulates the scalar `[1, hidden]` linear + `[1]` bias in `F32` and
/// rounds the biased logit to `act`, applies owned `F32` sigmoid and rounds `beta` to `act`, and
/// executes unfused `sub`, `mul`, `add` blend steps (`x_prev + beta * (h - x_prev)`) with each
/// step rounded to `act`. When `norm_cast_act` is `false`, keeps all intermediate steps in `F32`
/// and narrows once to `act`.
pub fn apply_loop_region_gate(
    x_prev: &Array,
    h: &Array,
    gate: &Glm5LoopGate,
    norm_cast_act: bool,
) -> Result<Array> {
    let &[b, t, d] = x_prev.shape() else {
        return Err(Error::InvalidArgument(format!(
            "apply_loop_region_gate: x_prev {:?} not 3-D [B, T, D]",
            x_prev.shape()
        )));
    };
    if h.shape() != [b, t, d] {
        return Err(Error::InvalidArgument(format!(
            "apply_loop_region_gate: h {:?} does not match x_prev {:?}",
            h.shape(),
            x_prev.shape()
        )));
    }
    if gate.weight.shape() != [1, d] {
        return Err(Error::InvalidArgument(format!(
            "GlmLoop: gate loop_region_gate.weight shape {:?}, expected [1, {d}]",
            gate.weight.shape()
        )));
    }
    if gate.bias.shape() != [1] {
        return Err(Error::InvalidArgument(format!(
            "apply_loop_region_gate: gate bias shape {:?}, expected [1]",
            gate.bias.shape()
        )));
    }
    let act = x_prev.dtype();
    let dev = x_prev.device();
    let ones = Array::from_slice(&vec![1.0f32; d], &[d], dev)?;
    let x_f32 = x_prev.try_astype(Dtype::F32)?;
    let norm_f32 = x_f32.try_rms_norm(&ones, GATE_RMS_NORM_EPS)?;
    let w_t = gate.weight.try_astype(Dtype::F32)?.try_transpose(&[1, 0])?; // [D, 1]
    let bias_f32 = gate.bias.try_astype(Dtype::F32)?.try_reshape(&[1, 1, 1])?;

    if norm_cast_act {
        // Upstream HF/SGLang BF16 boundaries: round RMSNorm output, biased logit, sigmoid, and
        // each unfused sub/mul/add blend result to `act`.
        let norm_act = if act != Dtype::F32 {
            norm_f32.try_astype(act)?.try_astype(Dtype::F32)?
        } else {
            norm_f32
        };
        let logit_f32 = norm_act.try_matmul(&w_t)?.try_binary(&bias_f32, BinaryOp::Add)?;
        let logit_r = if act != Dtype::F32 {
            logit_f32.try_astype(act)?.try_astype(Dtype::F32)?
        } else {
            logit_f32
        };
        let beta_f32 = super::mix::sigmoid_f32(&logit_r, dev)?;
        let beta_act = if act != Dtype::F32 { beta_f32.try_astype(act)? } else { beta_f32 };
        let h_act = if h.dtype() != act { h.try_astype(act)? } else { h.clone() };
        let diff = h_act.try_binary(x_prev, BinaryOp::Sub)?;
        let scaled = beta_act.try_binary(&diff, BinaryOp::Mul)?;
        x_prev.try_binary(&scaled, BinaryOp::Add)
    } else {
        let logit_f32 = norm_f32.try_matmul(&w_t)?.try_binary(&bias_f32, BinaryOp::Add)?;
        let beta_f32 = super::mix::sigmoid_f32(&logit_f32, dev)?;
        let h_f32 = h.try_astype(Dtype::F32)?;
        let diff = h_f32.try_binary(&x_f32, BinaryOp::Sub)?;
        let scaled = beta_f32.try_binary(&diff, BinaryOp::Mul)?;
        let out_f32 = x_f32.try_binary(&scaled, BinaryOp::Add)?;
        if act != Dtype::F32 { out_f32.try_astype(act) } else { Ok(out_f32) }
    }
}

/// Apply post-RoPE normalized Walsh-Hadamard transform to 4-D indexer `Q`/`K` (`[B, H, T, D]` F32):
///
/// 1. When `rope_traditional` is `true`, reorders the rotated `rope_dim` slice from interleaved
///    `(2j, 2j+1)` pairs to split-half `[even..., odd...]` to match upstream `modeling_glm_loop.py`
///    prior to the Hadamard butterfly.
/// 2. Runs the full-width radix-2 Walsh-Hadamard butterfly (`D` must be a power of 2) scaled by
///    `reference::ops::rsqrt(D as f32)` in `F32`.
/// 3. Applies an activation-dtype round-trip (`try_astype(act_dt) -> try_astype(F32)`).
pub fn apply_indexer_hadamard_4d(
    x: &Array,
    rope_dim: usize,
    rope_traditional: bool,
    rope_at_tail: bool,
    act_dt: Dtype,
) -> Result<Array> {
    let &[b, h, t, d] = x.shape() else {
        return Err(Error::InvalidArgument(format!(
            "apply_indexer_hadamard_4d: expected 4-D [B, H, T, D], got {:?}",
            x.shape()
        )));
    };
    if d == 0 || !d.is_power_of_two() {
        return Err(Error::InvalidArgument(format!(
            "apply_indexer_hadamard_4d: head_dim {d} must be a power of 2"
        )));
    }
    if rope_dim == 0 || rope_dim > d || !rope_dim.is_multiple_of(2) {
        return Err(Error::InvalidArgument(format!(
            "apply_indexer_hadamard_4d: invalid rope_dim={rope_dim} for head_dim={d}"
        )));
    }
    let mut cur = x.try_astype(Dtype::F32)?;
    if rope_traditional {
        let half = rope_dim / 2;
        let to_split_half = |pe: &Array| -> Result<Array> {
            pe.try_reshape(&[b, h, t, half, 2])?
                .try_transpose(&[0, 1, 2, 4, 3])?
                .try_reshape(&[b, h, t, rope_dim])
        };
        cur = if rope_dim == d {
            to_split_half(&cur)?
        } else if rope_at_tail {
            let split = d - rope_dim;
            let nope = cur.try_slice(3, 0, split)?;
            let pe = to_split_half(&cur.try_slice(3, split, d)?)?;
            Array::try_concatenate(&[&nope, &pe], 3)?
        } else {
            let pe = to_split_half(&cur.try_slice(3, 0, rope_dim)?)?;
            let nope = cur.try_slice(3, rope_dim, d)?;
            Array::try_concatenate(&[&pe, &nope], 3)?
        };
    }

    let mut step = 1usize;
    while step < d {
        let groups = d / (2 * step);
        let v = cur.try_reshape(&[b, h, t, groups, 2, step])?;
        let a = v.try_slice(4, 0, 1)?;
        let bb = v.try_slice(4, 1, 2)?;
        let sum = a.try_binary(&bb, BinaryOp::Add)?;
        let diff = a.try_binary(&bb, BinaryOp::Sub)?;
        cur = Array::try_concatenate(&[&sum, &diff], 4)?.try_reshape(&[b, h, t, d])?;
        step *= 2;
    }
    let inv_sqrt_d = Array::scalar(reference::ops::rsqrt(d as f32), cur.device())?;
    let scaled = cur.try_binary(&inv_sqrt_d, BinaryOp::Mul)?;
    if act_dt != Dtype::F32 {
        scaled.try_astype(act_dt)?.try_astype(Dtype::F32)
    } else {
        Ok(scaled)
    }
}

/// Look up paired Pass-1 `(kv_active, topk_idx)` snapshot at index `j` for Pass-2 slot `slot`,
/// failing closed with the pinned error message if either half is absent.
pub fn require_pass1_snapshot<'a>(
    kv_opt: Option<&'a Array>,
    topk_opt: Option<&'a Array>,
    slot: usize,
    j: usize,
) -> Result<(&'a Array, &'a Array)> {
    match (kv_opt, topk_opt) {
        (Some(kv), Some(ti)) => Ok((kv, ti)),
        _ => Err(Error::InvalidArgument(format!(
            "GlmLoop: Pass 2 slot {slot} missing Pass 1 KV snapshot for {j}"
        ))),
    }
}

/// Build dense causal index table `[B, T_q, T_kv]` (`0..T_kv` per query row) when a Pass-1 loop
/// layer has no indexer or share group so Pass 2 Two-Bank Sparse MLA attends all Pass-1 prefix rows.
pub(crate) fn full_prefix_indices(b: usize, tq: usize, tk: usize, dev: crate::Device) -> Result<Array> {
    let mut raw = Vec::with_capacity(b * tq * tk);
    for _ in 0..(b * tq) {
        for j in 0..tk {
            raw.push(j as u32);
        }
    }
    Array::from_indices(&raw, &[b, tq, tk], dev)
}

#[cfg(test)]
mod tests {
    use crate::kvcache::{KvCache, KvCacheConfig};

    #[test]
    fn commit_glm5_refuses_slot_count_mismatch_verbatim() {
        let mut cache = KvCache::new(7, KvCacheConfig::default());
        let err = cache
            .commit_glm5(vec![None; 5], vec![None; 5], vec![None; 5], vec![None; 5], 1)
            .unwrap_err();
        assert_eq!(err.to_string(), "invalid argument: commit_glm5: expected 7 cache slots, got 5");
    }

    #[test]
    fn physical_layer_for_slot_matches_exec_schedule_across_loop_cycles() {
        use super::{Glm5LoopConfig, exec_schedule};
        use crate::deepseek2::DeepSeek2Config;
        use crate::glm5::model::Glm5Config;

        let make_cfg = |loop_cfg| Glm5Config {
            mla: DeepSeek2Config {
                q_lora_rank: None, kv_lora_rank: 16, qk_nope_head_dim: 8, qk_rope_head_dim: 8,
                v_head_dim: 8, num_heads: 2, attn_scale: 0.25, rope_traditional: false,
                mistral4: false, exact_moe_down: false,
            },
            layer_types: Glm5Config::default_schedule(78, 4),
            hc_mult: 1, mhc_sinkhorn_iters: 20, index_num_heads: 0, index_head_dim: 0,
            index_rope_dim: 0, index_rope_traditional: false, index_rope_at_tail: false,
            index_k_norm_eps: 1e-6, index_weights_scale: 1.0, index_score_scale: 1.0,
            index_hadamard: false, index_topk: 0, index_kpool: 4,
            index_kpool_always_select_tail: false, index_share_for_mtp_iteration: false,
            index_share_groups: Vec::new(), kda_num_k_heads: 1, kda_num_v_heads: 1,
            kda_head_k_dim: 8, kda_head_v_dim: 8, kda_conv_kernel: 4, mla_nope: false,
            loop_cfg,
        };

        let n = 78usize;
        let unlooped = make_cfg(None);
        for step in exec_schedule(n, None) {
            assert_eq!(unlooped.physical_layer_for_slot(step.slot, n), step.phys_layer);
        }
        for loop_cycles in [1usize, 2, 3] {
            let lc = Glm5LoopConfig {
                loop_start: 26, loop_end: 54, loop_cycles, loop_swa_window: 128,
                loop_gate_norm_cast_bf16: true,
            };
            let cfg = make_cfg(Some(lc.clone()));
            let sched = exec_schedule(n, Some(&lc));
            assert_eq!(sched.len(), cfg.cache_slots(n));
            for step in &sched {
                assert_eq!(
                    cfg.physical_layer_for_slot(step.slot, n),
                    step.phys_layer,
                    "cycles={loop_cycles}, slot={}",
                    step.slot
                );
            }
        }
    }
}
