#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Multi-shard BF16 Gemma 4 safetensors residency under `--low-mem` (256 MiB pool):
//! `docs/FP_CONTRACT_GEMMA4.md` §5 Invariant 4. A synthetic 2-shard checkpoint (dense + 4E MoE)
//! loads with `weight_bytes_split().0 == 0` (all BF16 weights mapped, none copied), zero shard
//! heap copies in the allocator's owned counter, and releases everything on drop.
//!
//! Its own test binary: these assertions read the process-wide allocator counters, which other
//! tests running in parallel threads would disturb; the test takes `SERIAL`.

#[path = "support/gemma4_safetensors.rs"]
mod g4st;
#[path = "support/tmp_path.rs"]
mod tmp_path;

use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, LlamaModel, Projections};
use rustymetal::{Array, Device, Dtype, alloc};
use tmp_path::TmpPath;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Restores the previous allocator cache cap (the `--low-mem` flag is a 256 MiB pool).
struct CapGuard(usize);

impl Drop for CapGuard {
    fn drop(&mut self) {
        alloc::clear_cache();
        alloc::set_max_cached_bytes(self.0);
    }
}

fn arr_bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn ex_w(e: &Experts) -> Array {
    match e {
        Experts::Dense { w } => w.clone(),
        _ => panic!("expected dense experts"),
    }
}

#[test]
fn low_mem_multi_shard_bf16_gemma4_loads_with_zero_owned_weight_bytes() {
    let _g = SERIAL.lock().unwrap();
    let tmp = TmpPath::dir("rustymetal_gemma4_mem", "lowmem");
    g4st::write_checkpoint(&tmp);
    // Fixture byte totals before the baseline snapshot (`tensors()` allocates CPU arrays).
    let want_mapped = g4st::expected_mapped_bytes();
    let raw = g4st::raw_weight_bytes();
    assert_eq!(want_mapped, g4st::TENSOR_COUNT * g4st::PAGE_BUCKET);
    assert!(raw > 0 && raw <= want_mapped);
    alloc::clear_cache();
    let (owned0, mapped0, live0) = (alloc::owned_bytes(), alloc::mapped_bytes(), alloc::live_bytes());
    let prev = alloc::max_cached_bytes();
    let _cap = CapGuard(prev);
    alloc::set_max_cached_bytes(256 << 20);

    let mut per_dev: Vec<Vec<u32>> = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&tmp, dev).unwrap();
        assert_eq!(m.activation_dtype(), Dtype::BF16, "{dev:?}");
        assert!(m.is_dense_float(), "{dev:?}");
        assert_eq!(m.weight_kind_summary(), "bf16 dense", "{dev:?}");
        // owned == 0: every BF16 weight (and the F32 scale/router tensors) is a mapped view
        assert_eq!(m.weight_bytes_split(), (0, want_mapped), "{dev:?}");
        assert_eq!(alloc::owned_bytes(), owned0, "{dev:?}: shard bytes copied into anonymous memory");
        let mapped_delta = alloc::mapped_bytes() - mapped0;
        assert!(mapped_delta >= raw as isize, "{dev:?}: mapped delta {mapped_delta} < raw {raw}");
        for i in 0..g4st::L {
            let attn = m.layers[i].attn().unwrap();
            match &attn.qkv {
                Projections::Separate(ls) => {
                    assert_eq!(ls.len(), if i == 0 { 3 } else { 2 }, "{dev:?} layer {i} qkv");
                }
                _ => panic!("layer {i} qkv is not Separate ({dev:?})"),
            }
            match &m.layers[i].mlp {
                FeedForward::Dense(mlp) => match &mlp.gate_up {
                    Projections::Separate(ls) => assert_eq!(ls.len(), 2, "{dev:?} layer {i} gate_up"),
                    _ => panic!("layer {i} gate_up is not Separate ({dev:?})"),
                },
                _ => panic!("layer {i} FFN is not dense ({dev:?})"),
            }
            let moe = m.gemma4.as_ref().unwrap().layers[i].moe.as_ref().unwrap();
            let gate = ex_w(&moe.gate_exps);
            let up = ex_w(&moe.up_exps);
            let down = ex_w(&moe.down_exps);
            assert_eq!(gate.shape(), &[g4st::E, g4st::I_MOE, g4st::D]);
            assert_eq!(gate.strides(), &[2 * (g4st::I_MOE * g4st::D) as isize, g4st::D as isize, 1], "{dev:?} layer {i}");
            assert_eq!(up.strides(), gate.strides(), "{dev:?} layer {i}");
            assert_eq!(up.offset(), gate.offset() + g4st::I_MOE * g4st::D, "{dev:?} layer {i}");
            assert_eq!(down.shape(), &[g4st::E, g4st::D, g4st::I_MOE]);
            assert_eq!(down.strides(), &[(g4st::D * g4st::I_MOE) as isize, g4st::I_MOE as isize, 1], "{dev:?} layer {i}");
        }
        let logits = m.logits_from_hidden(&m.hidden_states(&g4st::TOKENS).unwrap()).unwrap();
        per_dev.push(arr_bits(&logits));
        drop(logits);
        drop(m);
        alloc::clear_cache();
        assert_eq!(alloc::live_bytes(), live0, "{dev:?}: live bytes not restored");
        assert_eq!(alloc::mapped_bytes(), mapped0, "{dev:?}: mapped windows held after drop");
        assert_eq!(alloc::owned_bytes(), owned0, "{dev:?}: owned bytes held after drop");
    }
    assert_eq!(per_dev[0], per_dev[1], "low-mem Gemma 4 logits GPU != CPU");
}
