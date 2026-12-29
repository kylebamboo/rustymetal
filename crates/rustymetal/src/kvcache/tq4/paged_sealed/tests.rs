use super::neon_route::route;
use crate::Result;
use crate::{Array, AttnImpl, Device, Dtype, ExecMode};
use crate::kvcache::{KvCache, KvCacheConfig, KvPlane, KvQuant, PagedKvPool, PagedSeq, SlotQkv};
use super::seal_tx::{RawLayer, SealedPool, zeros};
use crate::kvcache::tq4::dyadic::moments::{DyadicSummaryNode, Moments};
use crate::kvcache::tq4::dyadic::routing::walsh;
use super::dyadic_state::SparseParams;
use kernels::Context;
use kernels::metal::{MTLSize, xor_popcount};
use reference::rng::Rng;
use reference::tq4::CodeWidth;

const WIDTHS: [usize; 5] = [64, 80, 128, 256, 512];
const ROUTE: &str = "t1_tq4_paged_dyadic_route";
const SCORE: &str = "t1_tq4_paged_dyadic_score";
const FOLD: &str = "t1_tq4_paged_dyadic_fold";

fn rng_rows(rng: &mut Rng, heads: usize, len: usize, dim: usize, dt: Dtype) -> Result<Array> {
    let values: Vec<_> = (0..heads * len * dim).map(|_| rng.uniform(-0.3, 0.3)).collect();
    Array::from_slice(&values, &[1, heads, len, dim], Device::Gpu)?.try_astype(dt)
}

fn append(pool: &mut PagedKvPool, seq: &mut PagedSeq, q: &Array, k: &Array, v: &Array) -> Result<Array> {
    let mut seqs = [seq];
    let mut tx = pool.begin_batch_append(&mut seqs, &[q.shape()[2]])?;
    let out = tx.write_and_attend_layer(0, &[SlotQkv { q, k, v }], 0.125, AttnImpl::Exact, ExecMode::Fast)?;
    tx.commit_with_roots(&[&out[0]])?;
    Ok(out[0].clone())
}

fn sparse_v4_pool(dim: usize, pages: usize, config: crate::kvcache::DyadicSparseConfig) -> Result<SealedPool> {
    let mut pool = SealedPool::new(1, pages, 1, dim, (CodeWidth::Four, CodeWidth::Four))?;
    pool.set_sparse(SparseParams { config, amp: 1.0, rotary: 0,
        rope: Array::from_indices(&vec![0; 2 * dim], &[2 * dim], Device::Gpu)?,
        mask: Array::from_indices(&[0; 16], &[16], Device::Gpu)? })?;
    Ok(pool)
}

fn prefill_sparse_pool(pool: &mut SealedPool, table: &[u32], qkv: SlotQkv<'_>, pre: &(Array, Array), scale: f32) -> Result<RawLayer> {
    let (mut raw, fresh) = pool.write(0, &RawLayer::default(), table, 0, qkv, Some(pre), Dtype::F16)?;
    let out = pool.attend(0, &mut raw, fresh.as_ref(), table, 0, qkv.q, Some(&pre.0), scale, false, None)?;
    assert!(raw.forest.is_none(), "prefill must not build a forest");
    let roots: Vec<_> = std::iter::once(&out).chain(pool.arrays()).chain(raw.arrays()).collect();
    crate::eval(&roots)?;
    Ok(raw)
}

#[test]
fn paged_sealed_dense_matches_contiguous_through_raw_forks_and_replay() -> Result<()> {
    let mut rng = Rng::new(408);
    for (d, mode, dt, tol) in [
        (64, KvQuant::SealedTq4, Dtype::F32, 1e-4),
        (80, KvQuant::SealedTq4, Dtype::F32, 1e-4),
        (128, KvQuant::TqK4V2, Dtype::F16, 1e-3),
        (256, KvQuant::TqK3V2, Dtype::BF16, 1e-2),
        (512, KvQuant::TqK3V2, Dtype::F32, 1e-4),
    ] {
        let full = 16 + 64 * 3 + 9;
        let store = if dt == Dtype::F16 { Dtype::F16 } else { Dtype::BF16 };
        let k = rng_rows(&mut rng, 2, full, d, store)?;
        let v = rng_rows(&mut rng, 2, full, d, store)?;
        let q = rng_rows(&mut rng, 4, full, d, dt)?;
        let c = KvCache::new(1, KvCacheConfig { quant: Some(mode), ..Default::default() });
        let padded = super::seal_tx::padded_dim(d);
        let kv = c.append_kv_layer(0, &super::seal_tx::pad(&k, padded)?, &super::seal_tx::pad(&v, padded)?)?;
        let (KvPlane::Sealed(kp), KvPlane::Sealed(vp)) = &kv else {
            return Err(crate::Error::Internal("expected contiguous sealed fixture".into()));
        };
        let tiled_q = super::seal_tx::pad(&q, padded)?;
        let expected = super::super::sealed::attend(&tiled_q, kp, vp, 0, 0, 0.125, true, None)?.try_slice(3, 0, d)?;
        let mut pool = PagedKvPool::new_with_config(1, 32, 2, 64, d, store, Device::Gpu, Some(mode), false)?;
        pool.eval()?;
        let initial = pool.bucketed_bytes();
        let slice = |a: &Array, lo: usize, hi: usize| a.try_slice(2, lo, hi);
        let mut filler_a = pool.new_seq();
        let mut filler_b = pool.new_seq();
        for filler in [&mut filler_a, &mut filler_b] {
            append(&mut pool, filler, &slice(&q, 0, 80)?, &slice(&k, 0, 80)?, &slice(&v, 0, 80)?)?;
        }
        drop(filler_a);
        drop(filler_b);
        let mut source = pool.new_seq();
        let got = append(&mut pool, &mut source, &q, &k, &v)?;
        assert!(source.blocks().windows(2).any(|b| b[0] > b[1]));
        let error = reference::check::max_abs_diff(&got.to_vec()?, &expected.to_vec()?);
        assert!(error <= tol, "d={d} {mode:?}: {error}");
        for offset in [8, 80, 81, 115, 122, 143] {
            let mut live = pool.new_seq();
            append(&mut pool, &mut live, &slice(&q, 0, offset)?, &slice(&k, 0, offset)?, &slice(&v, 0, offset)?)?;
            let mut branch = live.fork()?;
            let replay = source.reusable_prefix(offset);
            if replay != offset {
                assert!(matches!(source.fork_prefix(offset), Err(crate::Error::Unsupported(m)) if m == super::ERR_REPLAY));
            }
            let mut reused = source.fork_prefix(replay)?;
            for (seq, start, from) in [(&mut branch, offset, live.blocks()), (&mut reused, replay, source.blocks())] {
                let out = append(&mut pool, seq, &slice(&q, start, full)?, &slice(&k, start, full)?, &slice(&v, start, full)?)?;
                assert!(reference::check::max_abs_diff(&out.to_vec()?, &slice(&expected, start, full)?.to_vec()?) <= tol,
                    "d={d} {mode:?}, offset={offset}, replay={replay}");
                assert_eq!(&seq.blocks()[..super::complete(start)], &from[..super::complete(start)]);
            }
            if offset > super::boundary(super::complete(offset)) {
                let b = super::complete(offset);
                assert_ne!(branch.blocks()[b], live.blocks()[b], "partial tail must get a new physical page");
            }
        }
        assert!(pool.owned_bytes() > 0);
        drop(source);
        assert_eq!(pool.owned_bytes(), 0);
        assert_eq!(pool.bucketed_bytes(), initial);
        assert_eq!(pool.num_free(), pool.num_blocks());
    }
    Ok(())
}

#[test]
fn paged_sealed_batch_retry_keeps_original_raw_tails() -> Result<()> {
    let mut rng = Rng::new(988);
    let mut pool = PagedKvPool::new_with_config(1, 16, 1, 64, 64, Dtype::F16, Device::Gpu,
        Some(KvQuant::SealedTq4), false)?;
    let first = rng_rows(&mut rng, 1, 50, 64, Dtype::F16)?;
    let next = rng_rows(&mut rng, 1, 41, 64, Dtype::F16)?;
    let mut a = pool.new_seq();
    let mut b = pool.new_seq();
    for seq in [&mut a, &mut b] {
        append(&mut pool, seq, &first, &first, &first)?;
    }
    let mut control = a.fork()?;
    let good = SlotQkv { q: &next, k: &next, v: &next };
    let mut refs = [&mut a, &mut b];
    let mut tx = pool.begin_batch_append(&mut refs, &[41; 2])?;
    let pre = [(next.clone(), next.clone()), (first.clone(), next.clone())];
    let err = tx.write_and_attend_pre_rope(0, &[good; 2], Some(&pre), 0.125, AttnImpl::Exact, ExecMode::Fast, None, None)
        .expect_err("second slot has an invalid pre-RoPE query");
    assert!(matches!(err, crate::Error::InvalidArgument(m) if m == "paged sealed KV pre-RoPE tensor shape or device mismatch"));
    let out = tx.write_and_attend_layer(0, &[good; 2], 0.125, AttnImpl::Exact, ExecMode::Fast)?;
    tx.commit_with_roots(&[&out[0], &out[1]])?;
    let expected = append(&mut pool, &mut control, &next, &next, &next)?.to_bits()?;
    assert_eq!(out[0].to_bits()?, expected);
    assert_eq!(out[1].to_bits()?, expected);
    assert_eq!((a.len(), b.len()), (91, 91));
    Ok(())
}

#[test]
fn paged_sealed_sparse_matches_contiguous_with_same_selected_page() -> Result<()> {
    use crate::kvcache::{DyadicLayerState, DyadicRope, DyadicSparseConfig};
    let d = 64;
    let count = 16 + 3 * 64 + 2;
    let mut rng = Rng::new(422);
    let q0: Vec<_> = (0..d).map(|_| ((rng.next_u64() % 31) as i32 - 15) as f32 / 32.0).collect();
    let k: Vec<_> = (0..count).flat_map(|pos| {
        let sign = if (80..144).contains(&pos) { 1.0 } else { -1.0 };
        q0.iter().map(move |x| x * sign)
    }).collect();
    // Keep the V mean and quantized reference exact by using a constant per sealed page.
    let v: Vec<_> = (0..count).flat_map(|i: usize| {
        std::iter::repeat_n((i.saturating_sub(16) / 64) as f32 / 8.0, d)
    }).collect();
    let k = Array::from_slice(&k, &[1, 1, count, d], Device::Gpu)?.try_astype(Dtype::F16)?;
    let v = Array::from_slice(&v, &[1, 1, count, d], Device::Gpu)?.try_astype(Dtype::F16)?;
    let q = Array::from_slice(&q0, &[1, 1, 1, d], Device::Gpu)?;
    let cfg = DyadicSparseConfig::new(1);
    let mut contiguous = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() });
    let pair = contiguous.append_kv_layer(0, &k, &v)?;
    contiguous.commit(vec![Some(pair)], vec![None], count);
    crate::eval(&contiguous.arrays())?;
    let mut oracle = DyadicLayerState::try_new(cfg, 0, 1, DyadicRope::try_new(d, Vec::new(), false)?)?;
    let expected = oracle.try_decode_metal(contiguous.planes(0).ok_or_else(|| crate::Error::Internal("missing oracle KV".into()))?,
        &q, (count - 1) as u32, 0.125, ExecMode::Fast)?;
    let mut pool = sparse_v4_pool(d, 5, cfg)?;
    let table = [3, 0, 2, 1];
    let seed = count - 1;
    let raw_k = k.try_slice(2, 0, seed)?;
    let raw_v = v.try_slice(2, 0, seed)?;
    let prefill_q = q.try_broadcast_to(&[1, 1, seed, d])?;
    let raw = prefill_sparse_pool(&mut pool, &table,
        SlotQkv { q: &prefill_q, k: &raw_k, v: &raw_v }, &(prefill_q.clone(), raw_k.clone()), 0.125)?;
    let raw_k = k.try_slice(2, seed, count)?;
    let raw_v = v.try_slice(2, seed, count)?;
    let pre = (q.clone(), raw_k.clone());
    let (mut next, fresh) = pool.write(0, &raw, &table, seed, SlotQkv { q: &q, k: &raw_k, v: &raw_v },
        Some(&pre), Dtype::F16)?;
    let got = pool.attend(0, &mut next, fresh.as_ref(), &table, seed, &q, Some(&pre.0), 0.125, false, None)?;
    let error = reference::check::max_abs_diff(&expected.to_vec()?, &got.to_vec()?);
    assert!(error <= 1e-4, "same selected block sparse error {error}");
    Ok(())
}

fn scalar(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).map(|(&a, &b)| (a ^ b).count_ones() as usize).sum()
}

#[test]
fn paged_neon_xor_counts_tails_and_widens_each_vector() {
    for dim in WIDTHS {
        let mut ones = vec![u32::MAX; dim.div_ceil(32)];
        mask_padding(&mut ones, dim);
        let zeros = vec![0; ones.len()];
        assert_eq!(xor_popcount(&zeros, &ones), dim);
        assert_eq!(xor_popcount(&ones, &ones), 0);
    }
}

#[test]
fn paged_neon_prefers_recent_ties_and_checks_page_table() -> Result<()> {
    let dims = [64, 1, 1];
    let queries = [0; 2];
    let sketches = [0; 12];
    let pages = [5, 4, 0, 1, 2, 3];
    assert_eq!(route(xor_popcount, dims, &queries, &sketches, &pages, 2)?, [4, 5]);
    assert_eq!(route(xor_popcount, dims, &queries, &sketches, &pages, 8)?, [0, 1, 2, 3, 4, 5]);
    assert!(route(xor_popcount, dims, &queries, &sketches, &pages, 0)?.is_empty());
    let error = route(xor_popcount, dims, &queries, &sketches, &[6], 1).expect_err("invalid page");
    assert!(matches!(error, crate::Error::InvalidArgument(message)
        if message == "paged dyadic router: invalid sketch or page-table shape"));
    Ok(())
}

fn mask_padding(words: &mut [u32], dim: usize) {
    let remainder = dim % 32;
    if remainder != 0 {
        words[dim / 32] &= (1 << remainder) - 1;
    }
}

#[test]
fn paged_metal_route_matches_neon_and_scalar_with_shuffled_pages() -> Result<()> {
    let ctx = Context::new()?;
    let score = ctx.pipeline(SCORE)?;
    let route_pipeline = ctx.pipeline(ROUTE)?;
    let heads = 2;
    let mut rng = Rng::new(173);
    for dim in WIDTHS {
        let words = dim.div_ceil(32);
        for (gqa, blocks) in [(1usize, 137usize), (2, 513), (4, 2049), (8, 4096)] {
            let queries: Vec<_> = (0..heads * gqa).flat_map(|_| random_sketch(&mut rng, dim)).collect();
            let mut sketches: Vec<_> = (0..4096 * heads).flat_map(|_| random_sketch(&mut rng, dim)).collect();
            let page_ids: Vec<_> = (0..blocks).map(|i| ((i * 1303 + 733) % 4096) as u32).collect();
            // More than k perfect matches force the tie-break across the top-k cutoff.
            for &page in page_ids.iter().step_by(3).take(47) {
                let base = page as usize * heads * words;
                let query_start = (gqa - 1) * words;
                sketches[base..base + words].copy_from_slice(&queries[query_start..query_start + words]);
            }
            let q = ctx.buffer(&queries)?;
            let s = ctx.buffer(&sketches)?;
            let table = ctx.buffer(&page_ids)?;
            let scratch = ctx.buffer(&vec![0u32; heads * blocks])?;
            for k in [0, 32, blocks] {
                let output = ctx.buffer(&vec![u32::MAX; (heads * k).max(1)])?;
                let cb = ctx.queue.command_buffer()?;
                let enc = cb.compute_encoder()?;
                enc.set_pipeline(&score);
                for (i, buf) in [&q, &s, &table, &scratch].into_iter().enumerate() {
                    enc.set_buffer(i, buf, 0);
                }
                let params = [dim, blocks, k, gqa, heads, 0, 0, 0].map(|n| n as u32);
                let bytes: Vec<_> = params.into_iter().flat_map(u32::to_ne_bytes).collect();
                enc.set_bytes(4, &bytes);
                enc.set_buffer(5, &table, 0);
                enc.set_buffer(6, &table, 0);
                enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(128));
                enc.set_pipeline(&route_pipeline);
                enc.set_buffer(0, &scratch, 0);
                enc.set_buffer(1, &output, 0);
                enc.set_bytes(2, &bytes);
                enc.set_buffer(3, &output, 0);
                enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(128));
                enc.end_encoding();
                cb.commit_and_wait()?;
                let mut got = vec![u32::MAX; heads * k];
                if k != 0 {
                    output.read(0, &mut got)?;
                }
                let dims = [dim, heads, gqa];
                let neon = route(xor_popcount, dims, &queries, &sketches, &page_ids, k)?;
                assert_eq!(neon, route(scalar, dims, &queries, &sketches, &page_ids, k)?);
                assert_eq!(got, neon, "d={dim}, gqa={gqa}, blocks={blocks}, k={k}");
            }
        }
    }
    Ok(())
}

fn random_sketch(rng: &mut Rng, dim: usize) -> Vec<u32> {
    let mut words: Vec<_> = (0..dim.div_ceil(32)).map(|_| rng.next_u64() as u32).collect();
    mask_padding(&mut words, dim);
    words
}

#[test]
fn paged_metal_query_signs_match_reference_and_zero_padding() -> Result<()> {
    let ctx = Context::new()?;
    let mut rng = Rng::new(301);
    for dim in WIDTHS {
        let rows = 8;
        let words = dim.div_ceil(32);
        let mut input: Vec<_> = (0..rows * dim).map(|_| rng.uniform(-1.0, 1.0)).collect();
        input[..dim].fill(-0.0);
        for (i, x) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].into_iter().enumerate() {
            input[(1 + i) * dim] = x; // masked
            input[(4 + i) * dim + 2] = x; // visible to Walsh
        }
        // A symmetric mask over the two channels of each chosen interleaved RoPE pair.
        let mask = [0x3333_3333u32; 16];
        let q = ctx.buffer(&input)?;
        let output = ctx.buffer(&vec![0u32; words * rows])?;
        let cb = ctx.queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        let pipeline = ctx.pipeline(&format!("t1_tq4_paged_dyadic_sign_d{dim}_f32"))?;
        enc.set_pipeline(&pipeline);
        enc.set_buffer(0, &q, 0);
        enc.set_buffer(1, &output, 0);
        let mask_bytes: Vec<_> = mask.into_iter().flat_map(u32::to_ne_bytes).collect();
        enc.set_bytes(2, &mask_bytes);
        enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(128));
        enc.end_encoding();
        cb.commit_and_wait()?;
        let mut got = vec![0u32; rows * words];
        output.read(0, &mut got)?;
        for (i, (row, signs)) in input.chunks_exact(dim).zip(got.chunks_exact(words)).enumerate() {
            let projected: Vec<_> = row.iter().enumerate().map(|(c, &x)| {
                if mask[c / 32] & (1 << (c % 32)) == 0 { x } else { 0.0 }
            }).collect();
            for (c, value) in walsh(&projected).into_iter().enumerate() {
                if i == 0 || !value.is_finite() || value.abs() > 1e-5 {
                    assert_eq!((signs[c / 32] >> (c % 32)) & 1, u32::from(value.is_finite() && value >= 0.0), "d={dim}, row={i}, c={c}");
                }
            }
            if dim % 32 != 0 {
                assert_eq!(signs[words - 1] >> (dim % 32), 0);
            }
        }
    }
    Ok(())
}

#[test]
fn paged_forest_folds_physical_headers_and_preserves_mass_after_selection() -> Result<()> {
    let ctx = Context::new()?;
    let pipeline = ctx.pipeline(FOLD)?;
    let pages = 37;
    let blocks = 31;
    let heads = 2;
    let table: Vec<_> = (0..blocks).map(|logical| ((logical * 23 + 7) % pages) as u32).collect();
    for dim in WIDTHS {
        let headers: Vec<_> = (0..pages * heads).flat_map(|page_head| {
            (0..2 * dim).map(move |col| {
                if col < dim { ((page_head ^ col) % 17) as f32 / 32.0 }
                else { ((page_head + col) % 11) as f32 / 16.0 }
            })
        }).collect();
        let mean_bits: Vec<u16> = (0..pages * heads * dim)
            .map(|i| if i % 5 == 0 { 0xc000 } else { 0x3c00 })
            .collect();
        let header_buf = ctx.buffer(&headers)?;
        let vmean_buf = ctx.buffer(&mean_bits)?;
        let table_buf = ctx.buffer(&table)?;
        let mut forest = vec![0f32; heads * 16 * 3 * dim];
        let mut prior = ctx.buffer(&forest)?;
        for (start, end) in [(0, 13), (13, blocks)] {
            let out = ctx.buffer(&forest)?;
            let cb = ctx.queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&pipeline);
            for (i, buf) in [&header_buf, &vmean_buf, &table_buf, &out].into_iter().enumerate() {
                enc.set_buffer(i, buf, if i == 2 { start * 4 } else { 0 });
            }
            let bytes: Vec<_> = [end - start, heads, dim, start].map(|n| n as u32)
                .into_iter().flat_map(u32::to_ne_bytes).collect();
            enc.set_bytes(4, &bytes);
            enc.set_buffer(5, &prior, 0);
            enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(128));
            enc.end_encoding();
            cb.commit_and_wait()?;
            prior = out;
        }
        prior.read(0, &mut forest)?;
        let leaf = |logical: usize, head: usize| {
            let page_head = table[logical] as usize * heads + head;
            let at = page_head * 2 * dim;
            Moments {
                mass: 64,
                position: (16 + 64 * logical) as f32 + 31.5,
                key: headers[at..at + dim].to_vec(),
                key_m2: headers[at + dim..at + 2 * dim].to_vec(),
                value: mean_bits[page_head * dim..(page_head + 1) * dim].iter()
                    .map(|&bits| reference::fp::f16_to_f32(bits)).collect(),
            }
        };
        let mut nodes = Vec::new();
        for logical in 0..blocks {
            DyadicSummaryNode::push_block(&mut nodes, logical, (0..heads).map(|h| leaf(logical, h)).collect());
        }
        for head in 0..heads {
            let mut residual_mass = 0;
            let mut selected_mass = 0;
            for node in &nodes {
                let at = (head * 16 + node.blocks.ilog2() as usize) * 3 * dim;
                let want = &node.heads[head];
                let got = Moments {
                    mass: want.mass,
                    position: want.position,
                    key: forest[at..at + dim].to_vec(),
                    key_m2: forest[at + dim..at + 2 * dim].to_vec(),
                    value: forest[at + 2 * dim..at + 3 * dim].to_vec(),
                };
                assert_eq!(got.key, want.key);
                assert_eq!(got.key_m2, want.key_m2);
                assert_eq!(got.value, want.value);
                let mut selected = Moments::empty(dim);
                let mut other = Moments::empty(dim);
                for b in node.start..node.start + node.blocks {
                    if b % 3 == 0 {
                        selected.merge(&leaf(b, head));
                    } else {
                        other.merge(&leaf(b, head));
                    }
                }
                selected_mass += selected.mass;
                if let Some(kept) = got.remainder(&selected) {
                    residual_mass += kept.mass;
                    assert!(reference::check::max_abs_diff(&kept.key, &other.key) < 1e-3);
                    assert!(reference::check::max_abs_diff(&kept.key_m2, &other.key_m2) < 1e-3);
                    assert!(reference::check::max_abs_diff(&kept.value, &other.value) < 1e-3);
                } else {
                    assert_eq!(other.mass, 0);
                }
            }
            let raw = 16 + 21;
            assert_eq!(raw + residual_mass + selected_mass, raw + blocks * 64);
        }
    }
    Ok(())
}

#[test]
fn paged_sealed_pipelines_do_not_spill_and_fit_threadgroup_memory() -> Result<()> {
    let ctx = Context::new()?;
    let lib = ctx.compile_domain_for(ROUTE)?;
    let names = [ROUTE, SCORE, FOLD, "t1_tq4_paged_dyadic_header"].map(str::to_owned).into_iter()
        .chain(WIDTHS.into_iter().flat_map(|dim| ["f32", "f16", "bf16"].map(|dt| format!("t1_tq4_paged_dyadic_sign_d{dim}_{dt}"))))
        .chain(["attend", "sparse"].into_iter().flat_map(|family| [64, 128, 256, 512].into_iter().flat_map(move |dim|
            ["f16", "bf16", "f32_kvf16", "f32_kvbf16"].map(|dt| format!("t1_tq4_paged_sealed_{family}_d{dim}_{dt}")))));
    let names: Vec<_> = names.collect();
    assert_eq!(names.len(), 51);
    for name in &names {
        let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(name)?)?;
        assert!(!flags.register_spill && !flags.thread_invariant_register_spill, "{name} spilled: {flags:?}");
        let pso = ctx.pipeline(name)?;
        assert!(pso.static_threadgroup_memory_length() <= 16 * 1024, "{name} SRAM");
        assert!(pso.max_total_threads_per_threadgroup() >= 128, "{name} threads");
    }
    Ok(())
}

#[test]
fn paged_sparse_yarn_summary_matches_direct_remaining_rows() -> Result<()> {
    use crate::kvcache::{DyadicDeltaMode, DyadicSparseConfig};
    use reference::{math::exp_f32, ops, rope::sin_cos_f64};
    let amp = 1.1f32;
    let theta = 0.009f32;
    let scale = 0.6f32;
    let trailing = 2;
    let offset = 16 + 4 * 64 + trailing - 1;
    let kept = 3 * 64;
    let table = [3, 0, 4, 2, 1];
    let q0 = [0.75f32, -0.5];
    let width = reference::tq4::CodeWidth::Four;
    let pre_key = |pos, col| {
        if (16..16 + kept).contains(&pos) && col < 2 {
            let r = (pos - 16) as f32;
            if col == 0 { 0.25 + (r % 13.0) / 7.0 } else { -0.5 + (r % 19.0) / 11.0 }
        } else {
            0.0
        }
    };
    let mut moment = Moments::empty(2);
    for pos in 16..16 + kept {
        moment.merge(&Moments {
            mass: 1, position: pos as f32, value: vec![0.25; 2],
            key: (0..2).map(|col| ops::mul(pre_key(pos, col), amp)).collect(),
            key_m2: vec![0.0; 2],
        });
    }
    let (sin, cos) = sin_cos_f64(f64::from((offset as f32 - moment.position) * theta));
    let [qa, qb] = q0.map(|x| x * amp);
    let qr = [qa * cos as f32 - qb * sin as f32, qb * cos as f32 + qa * sin as f32];
    let (numer, _) = sin_cos_f64(f64::from(0.5 * kept as f32 * theta));
    let (denom, _) = sin_cos_f64(f64::from(0.5 * theta));
    let gamma = (numer / (kept as f64 * denom)) as f32;
    let logit = scale * gamma * (qr[0] * moment.key[0] + qr[1] * moment.key[1]);
    let exact_mass = (16 + trailing) as f32;
    let selected_mass = 64.0f32;
    let base_summary_mass = kept as f32 * exp_f32(logit);
    let w0 = base_summary_mass / (exact_mass + base_summary_mass);
    let phase_add = 0.5 * (1.0 - gamma * gamma)
        * (moment.key[0] * moment.key[0] + moment.key[1] * moment.key[1]);
    for dim in WIDTHS {
        let prefill_q = zeros([1, 1, offset, dim], Dtype::F32)?;
        let mut query = vec![0.0f32; dim];
        query[..2].copy_from_slice(&q0);
        let q = Array::from_slice(&query, &[1, 1, 1, dim], Device::Gpu)?;
        let pre_keys: Vec<_> = (0..offset).flat_map(|i| (0..dim).map(move |c| pre_key(i, c))).collect();
        let pre_keys = Array::from_slice(&pre_keys, &[1, 1, offset, dim], Device::Gpu)?;
        let keys = zeros([1, 1, offset, dim], Dtype::F16)?;
        let v: Vec<_> = (0..offset).flat_map(|pos| {
            let value = if pos < 16 { 0.0 } else if pos < 16 + kept { 0.25 } else if pos < 16 + 4 * 64 { 0.75 } else { 0.0 };
            std::iter::repeat_n(value, dim)
        }).collect();
        let v = Array::from_slice(&v, &[1, 1, offset, dim], Device::Gpu)?.try_astype(Dtype::F16)?;
        let zero = zeros([1, 1, 1, dim], Dtype::F16)?;
        let mut rope = vec![0u32; 2 * super::seal_tx::padded_dim(dim)];
        rope[..4].copy_from_slice(&[1, (-theta).to_bits(), 0, theta.to_bits()]);
        for mode in [DyadicDeltaMode::Off, DyadicDeltaMode::DiagClamped, DyadicDeltaMode::PhaseSmooth] {
            let cfg = DyadicSparseConfig::new(1).with_delta_mode(mode);
            let mut pool = SealedPool::new(1, 5, 1, dim, (width, width))?;
            pool.set_sparse(super::dyadic_state::SparseParams {
                config: cfg, amp, rotary: 2,
                rope: Array::from_indices(&rope, &[rope.len()], Device::Gpu)?,
                // Ties select the newest page. Its values are distinct from
                // the three pages the shader must recover by downdating.
                mask: Array::from_indices(&[u32::MAX; 16], &[16], Device::Gpu)?,
            })?;
            let raw = prefill_sparse_pool(&mut pool, &table,
                SlotQkv { q: &prefill_q, k: &keys, v: &v }, &(prefill_q.clone(), pre_keys.clone()), scale)?;
            let pre = (q.clone(), zero.clone());
            let (mut next, fresh) = pool.write(0, &raw, &table, offset, SlotQkv { q: &q, k: &zero, v: &zero }, Some(&pre), Dtype::F16)?;
            let got = pool.attend(0, &mut next, fresh.as_ref(), &table, offset, &q, Some(&pre.0), scale, false, None)?.to_vec()?;
            let delta = match mode {
                DyadicDeltaMode::Off => 0.0,
                DyadicDeltaMode::DiagClamped => (0.5 * scale * scale * (0..2).map(|c| qr[c] * qr[c] * moment.key_m2[c] / kept as f32)
                    .sum::<f32>()).clamp(0.0, cfg.delta_max()),
                DyadicDeltaMode::PhaseSmooth => 0.5 * scale * scale * (0..2).map(|c| qr[c] * qr[c] * (moment.key_m2[c] / kept as f32 + phase_add))
                    .sum::<f32>() * w0 / (w0 + cfg.tau_mass()),
            };
            let summary_mass = kept as f32 * exp_f32(logit + delta);
            let want = (0.25 * summary_mass + 0.75 * selected_mass) / (exact_mass + summary_mass + selected_mass);
            assert!(got.iter().all(|&x| (x - want).abs() <= 1e-4), "d={dim} {mode:?}: got {}, want {want}", got[0]);
        }
    }
    Ok(())
}

#[test]
fn paged_tiled_attention_masks_future_poison_and_canonicalizes_visible_poison() -> Result<()> {
    for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut pool = PagedKvPool::new_with_config(1, 4, 1, 64, 64, Dtype::F16, Device::Gpu, Some(KvQuant::SealedTq4), false)?;
        let mut seq = pool.new_seq();
        let mut values = vec![0.0f32; 2 * 64];
        values[64] = poison;
        let values = Array::from_slice(&values, &[1, 1, 2, 64], Device::Gpu)?.try_astype(Dtype::F16)?;
        let q = zeros([1, 1, 2, 64], Dtype::F32)?;
        let k = q.try_astype(Dtype::F16)?;
        let bits = append(&mut pool, &mut seq, &q, &k, &values)?.to_bits()?;
        assert_eq!(&bits[..64], &[0u32; 64]);
        assert_eq!(&bits[64..], &[0x7fc0_0000; 64]);
    }
    Ok(())
}

#[test]
fn paged_raw_tail_donates_only_with_exclusive_ownership() -> Result<()> {
    let width = reference::tq4::CodeWidth::Four;
    let mut pool = SealedPool::new(1, 2, 1, 64, (width, width))?;
    let q = zeros([1, 1, 17, 64], Dtype::F16)?;
    let (raw, _) = pool.write(0, &RawLayer::default(), &[0], 0, SlotQkv { q: &q, k: &q, v: &q }, None, Dtype::F16)?;
    crate::eval(&raw.arrays().collect::<Vec<_>>())?;
    let storage = |layer: &RawLayer| {
        let pair = layer.tail.as_ref().expect("raw tail");
        std::sync::Arc::as_ptr(&pair.kv[0].storage().expect("ready raw tail"))
    };
    let original = storage(&raw);
    let single = q.try_slice(2, 0, 1)?;
    let qkv = SlotQkv { q: &single, k: &single, v: &single };
    let (next, _) = pool.write(0, &raw, &[0], 17, qkv, None, Dtype::F16)?;
    crate::eval(&next.arrays().collect::<Vec<_>>())?;
    assert_eq!(storage(&next), original);
    drop(next);

    let shared = raw.prefix(17);
    let (next, _) = pool.write(0, &raw, &[0], 17, qkv, None, Dtype::F16)?;
    crate::eval(&next.arrays().collect::<Vec<_>>())?;
    assert_ne!(storage(&next), storage(&shared));
    drop((raw, shared, next));
    assert_eq!(pool.owned_bytes(), 0);
    Ok(())
}

#[test]
fn paged_dyadic_metal_lru_route_matches_cpu_and_emits_deferred_prefetch() -> Result<()> {
    use super::lru_dual::{DEFAULT_COLD_ADMISSION_CAP, DualLruConfig, LayerDualLru, PI_MAX, PagePinTable, scale_free_z};
    let ctx = Context::new()?;
    let score = ctx.pipeline(SCORE)?;
    let route_pipeline = ctx.pipeline(ROUTE)?;
    let mut rng = Rng::new(777);
    let (gqa, blocks, k, kappa) = (2usize, 128usize, 16usize, 2usize);
    let (mut saw_deferred, mut saw_multihead_cap) = (false, false);
    for heads in [1usize, 4, 8] {
        for dim in WIDTHS {
            let words = dim.div_ceil(32);
            let queries: Vec<u32> = (0..heads * gqa).flat_map(|_| random_sketch(&mut rng, dim)).collect();
            let sketches: Vec<u32> = (0..256 * heads).flat_map(|_| random_sketch(&mut rng, dim)).collect();
            let page_ids: Vec<u32> = (0..blocks).map(|i| ((i * 7 + 3) % 256) as u32).collect();
            let cfg = DualLruConfig { gpu_pages: 48, kappa, ..DualLruConfig::default() };
            let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
            for &pid in page_ids.iter().step_by(2).take(48) {
                lru.insert_resident(pid);
            }
            let bitmap = lru.residency_bitmap(256);
            let z_per_head: Vec<Vec<f32>> = (0..heads).map(|h| {
                page_ids.iter().map(|&pid| {
                    let key_base = (pid as usize * heads + h) * words;
                    let key = &sketches[key_base..key_base + words];
                    let best = (0..gqa).map(|g| {
                        let q_base = (h * gqa + g) * words;
                        xor_popcount(&queries[q_base..q_base + words], key)
                    }).min().unwrap_or(dim);
                    scale_free_z(dim, best as u32)
                }).collect()
            }).collect();
            let z_refs: Vec<&[f32]> = z_per_head.iter().map(Vec::as_slice).collect();
            let q = ctx.buffer(&queries)?;
            let s = ctx.buffer(&sketches)?;
            let table = ctx.buffer(&page_ids)?;
            let scratch = ctx.buffer(&vec![0u32; 2 * heads * blocks])?;
            let bm_buf = ctx.buffer(&bitmap)?;
            let out_sel = ctx.buffer(&vec![u32::MAX; heads * k])?;
            let out_def = ctx.buffer(&vec![u32::MAX; heads * kappa])?;
            let params = [dim, blocks, k, gqa, heads, kappa, 3, 0].map(|n| n as u32);
            let pbytes: Vec<u8> = params.into_iter().flat_map(u32::to_ne_bytes).collect();
            for pi_val in [0.0f32, 0.5, 1.75, 2.0, PI_MAX] {
                lru.set_pi(pi_val);
                let cpu_dec = lru.select_step_multihead(&page_ids, &z_refs, k)?;
                if heads == 1 {
                    assert_eq!(lru.select_step(&page_ids, z_refs[0], k)?, cpu_dec);
                }
                let lam_buf = ctx.buffer(&[lru.lambda()])?;
                let cb = ctx.queue.command_buffer()?;
                let enc = cb.compute_encoder()?;
                enc.set_pipeline(&score);
                for (i, buf) in [&q, &s, &table, &scratch].into_iter().enumerate() { enc.set_buffer(i, buf, 0); }
                enc.set_bytes(4, &pbytes);
                enc.set_buffer(5, &bm_buf, 0);
                enc.set_buffer(6, &lam_buf, 0);
                enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(128));
                enc.set_pipeline(&route_pipeline);
                enc.set_buffer(0, &scratch, 0);
                enc.set_buffer(1, &out_sel, 0);
                enc.set_bytes(2, &pbytes);
                enc.set_buffer(3, &out_def, 0);
                enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(128));
                enc.end_encoding();
                cb.commit_and_wait()?;
                let (mut got_sel, mut got_def) = (vec![0u32; heads * k], vec![0u32; heads * kappa]);
                out_sel.read(0, &mut got_sel)?;
                out_def.read(0, &mut got_def)?;
                for &e in &got_def {
                    if e != u32::MAX {
                        assert_eq!(e & 0x8000_0000, 0, "packed deferred bit 31 must be clear: {e:#x}");
                        let agree = e >> 16;
                        let logical = e & 0xffff;
                        assert!((1..=(dim as u32 + 1)).contains(&agree), "packed agree out of range at d={dim}: {agree}");
                        assert!((logical as usize) < blocks, "packed logical out of range: {logical}");
                    }
                }
                let gpu_dec = lru.decision_from_gpu(&page_ids, heads, &got_sel, &got_def)?;
                assert_eq!(gpu_dec, cpu_dec, "LRU Metal vs CPU mismatch at hkv={heads}, d={dim}, pi={pi_val}");
                assert_eq!(gpu_dec.next_pi.to_bits(), cpu_dec.next_pi.to_bits());
                assert_eq!(gpu_dec.lambda_used.to_bits(), cpu_dec.lambda_used.to_bits());
                assert_eq!(gpu_dec.cold_faults.len(), (gpu_dec.misses as usize).min(DEFAULT_COLD_ADMISSION_CAP));
                if heads > 1 && gpu_dec.misses as usize > DEFAULT_COLD_ADMISSION_CAP {
                    saw_multihead_cap = true;
                }
                if !gpu_dec.deferred_prefetch.is_empty() { saw_deferred = true; }
            }
        }
    }
    assert!(saw_deferred, "expected non-empty packed deferred_prefetch across multi-head sweep");
    assert!(saw_multihead_cap, "expected a binding cold admission cap on a multi-head route");
    Ok(())
}

#[test]
fn paged_sparse_attends_capped_out_cold_page_with_native_v4() -> Result<()> {
    use super::lru_dual::{DualLruConfig, LayerDualLru, PagePinTable};
    use super::ops::SpillRouteArg;
    use crate::kvcache::DyadicSparseConfig;
    let (d, seed, top_k, kappa) = (64, 511, 6, 2);
    let table = [0, 1, 2, 3, 4, 5, 6, 7];
    let mut pool = sparse_v4_pool(d, table.len(), DyadicSparseConfig::new(top_k))?;
    // Equal pre-RoPE scores select pages 1..=6. Page 1 has zero mean V but nonzero exact attention.
    let mut values = vec![0.0f32; seed * d];
    let page = &mut values[80 * d..144 * d];
    page[..32 * d].fill(1.0);
    page[32 * d..].fill(-1.0);
    let pre = zeros([1, 1, seed, d], Dtype::F16)?;
    let values = Array::from_slice(&values, &[1, 1, seed, d], Device::Gpu)?.try_astype(Dtype::F16)?;
    let raw = prefill_sparse_pool(&mut pool, &table,
        SlotQkv { q: &pre, k: &values, v: &values }, &(pre.clone(), pre.clone()), 0.125)?;
    let mut lru = LayerDualLru::new(0, DualLruConfig { gpu_pages: 8, ..DualLruConfig::default() }, PagePinTable::default());
    let zero = zeros([1, 1, 1, d], Dtype::F16)?;
    let q = Array::from_slice(&[1.0; 64], &[1, 1, 1, d], Device::Gpu)?.try_astype(Dtype::F16)?;
    let (mut next, fresh) = pool.write(0, &raw, &table, seed, SlotQkv { q: &q, k: &zero, v: &zero },
        Some(&(zero.clone(), zero.clone())), Dtype::F16)?;
    let bitmap = Array::from_indices(&[0], &[1], Device::Gpu)?;
    let lambda = Array::from_slice(&[lru.lambda()], &[1], Device::Gpu)?;
    let selected = Array::from_indices(&[u32::MAX; 6], &[1, top_k], Device::Gpu)?;
    let deferred = Array::from_indices(&[u32::MAX; 2], &[1, kappa], Device::Gpu)?;
    let route = SpillRouteArg { residency_bitmap: &bitmap, lambda_per_layer: &lambda, kappa,
        selected_out: selected.clone(), deferred_out: deferred.clone() };
    let out = pool.attend(0, &mut next, fresh.as_ref(), &table, seed, &q, Some(&zero), 0.125, false, Some(route))?;
    let uncapped = pool.attend(0, &mut next, fresh.as_ref(), &table, seed, &q, Some(&zero), 0.125, false, None)?;
    let expected = uncapped.to_bits()?;
    assert_eq!(out.to_bits()?, expected);
    assert!(expected.iter().all(|&bits| (0x3800..0x7c00).contains(&bits)));
    let decision = lru.decision_from_gpu(&table[..7], 1, &selected.to_bits()?, &deferred.to_bits()?)?;
    assert_eq!(decision.selected, [1, 2, 3, 4, 5, 6]);
    assert_eq!(decision.cold_faults, [6, 5, 4, 3, 2]);
    assert!(decision.deferred_prefetch.is_empty());
    lru.commit_step_barrier(&table[..7], &decision, &[]);
    assert!(lru.resident_pages().is_empty());
    assert_eq!(pool.extract_page(0, table[1])?.v_width, CodeWidth::Four);
    Ok(())
}

#[test]
fn paged_sealed_v_width_2b_page_flag_decodes_at_zero_ulp() -> Result<()> {
    use reference::fp::CANONICAL_NAN_F16;
    let mut rng = Rng::new(4242);
    let q_init = rng_rows(&mut rng, 1, 80, 64, Dtype::F16)?;
    let k_init = rng_rows(&mut rng, 1, 80, 64, Dtype::F16)?;
    let v_init = rng_rows(&mut rng, 1, 80, 64, Dtype::F16)?;
    let q_dec = rng_rows(&mut rng, 1, 1, 64, Dtype::F16)?;
    let k_dec = rng_rows(&mut rng, 1, 1, 64, Dtype::F16)?;
    let v_dec = rng_rows(&mut rng, 1, 1, 64, Dtype::F16)?;

    // Native TqK4V2 pool produces the exact 2-bit V ground truth and 2-bit payload.
    let mut pool_2b = PagedKvPool::new_with_config(1, 4, 1, 64, 64, Dtype::F16, Device::Gpu, Some(KvQuant::TqK4V2), false)?;
    assert_eq!(pool_2b.sealed_page_flags(), Some((false, true)));
    assert!(pool_2b.sealed_page_v_width_2b(0, 0));
    let mut seq_ref = pool_2b.new_seq();
    let _ = append(&mut pool_2b, &mut seq_ref, &q_init, &k_init, &v_init)?;
    let pid_ref = seq_ref.blocks()[0];
    let raw_2b = pool_2b.extract_sealed_page(0, pid_ref)?;
    let mut bytes_2b = Vec::new();
    bytes_2b.extend_from_slice(&raw_2b.k_plane);
    for &w in &raw_2b.v_qs { bytes_2b.extend_from_slice(&w.to_le_bytes()); }
    for &m in &raw_2b.v_meta { bytes_2b.extend_from_slice(&m.to_le_bytes()); }
    for &m in &raw_2b.v_mean { bytes_2b.extend_from_slice(&m.to_le_bytes()); }
    let expected_2b_bits = append(&mut pool_2b, &mut seq_ref, &q_dec, &k_dec, &v_dec)?.to_bits()?;

    // SealedTq4 pool: seal 4-bit page 0, upload 2-bit V into pid0 via strided 4-of-8 scatter,
    // verify 0-ULP parity with native TqK4V2 (non-zero, differs from 4-bit), then verify NaN poison,
    // then recycle pid0 and re-seal 4-bit verifying PAGE_FLAG_V_WIDTH_2B clears and restores 4-bit parity.
    let mut pool = PagedKvPool::new_with_config(1, 4, 1, 64, 64, Dtype::F16, Device::Gpu, Some(KvQuant::SealedTq4), false)?;
    assert_eq!(pool.sealed_page_flags(), Some((false, false)));
    assert!(!pool.sealed_page_v_width_2b(0, 0));
    let mut seq = pool.new_seq();
    let _ = append(&mut pool, &mut seq, &q_init, &k_init, &v_init)?;
    let pid0 = seq.blocks()[0];
    let mut seq_4b = seq.fork_prefix(80)?;
    let out_4b_bits = append(&mut pool, &mut seq_4b, &q_dec, &k_dec, &v_dec)?.to_bits()?;
    drop(seq_4b);

    pool.upload_sealed_page(0, pid0, CodeWidth::Two, &bytes_2b)?;
    pool.flush_sealed_page_flags()?;
    assert!(pool.sealed_page_v_width_2b(0, pid0));
    let mut seq_2b = seq.fork_prefix(80)?;
    let got_2b_bits = append(&mut pool, &mut seq_2b, &q_dec, &k_dec, &v_dec)?.to_bits()?;
    assert_eq!(got_2b_bits, expected_2b_bits, "v_width_2b page flag must match native TqK4V2 at 0-ULP");
    assert_ne!(got_2b_bits, out_4b_bits, "non-zero 2-bit V decode must differ from 4-bit decode");
    drop(seq_2b);

    // Inject 0x0000 zero-block and CANONICAL_NAN_F16 poison into v_meta and verify NaN propagation.
    let mut poisoned = raw_2b.clone();
    poisoned.v_meta[0] = 0x0000;
    poisoned.v_meta[1] = CANONICAL_NAN_F16;
    let mut pbytes = Vec::new();
    pbytes.extend_from_slice(&poisoned.k_plane);
    for &w in &poisoned.v_qs { pbytes.extend_from_slice(&w.to_le_bytes()); }
    for &m in &poisoned.v_meta { pbytes.extend_from_slice(&m.to_le_bytes()); }
    for &m in &poisoned.v_mean { pbytes.extend_from_slice(&m.to_le_bytes()); }
    pool.upload_sealed_page(0, pid0, CodeWidth::Two, &pbytes)?;
    let mut seq_nan = seq.fork_prefix(80)?;
    let nan_out = append(&mut pool, &mut seq_nan, &q_dec, &k_dec, &v_dec)?.to_vec()?;
    assert!(nan_out.iter().any(|x| x.is_nan()), "CANONICAL_NAN_F16 in transcoded v_meta must poison output");
    drop((seq_nan, seq));

    // Recycle pid0 and re-seal fresh 4-bit K/V: PAGE_FLAG_V_WIDTH_2B must clear and match out_4b_bits!
    let mut seq_re = pool.new_seq();
    let _ = append(&mut pool, &mut seq_re, &q_init, &k_init, &v_init)?;
    assert_eq!(seq_re.blocks()[0], pid0, "recycled physical page 0 must be reallocated");
    assert!(!pool.sealed_page_v_width_2b(0, pid0), "re-sealing 4-bit page must clear PAGE_FLAG_V_WIDTH_2B");
    let out_re_bits = append(&mut pool, &mut seq_re, &q_dec, &k_dec, &v_dec)?.to_bits()?;
    assert_eq!(out_re_bits, out_4b_bits, "re-sealed 4-bit recycled page must match original 4-bit output at 0-ULP");
    Ok(())
}
