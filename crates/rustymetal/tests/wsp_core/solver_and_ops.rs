use crate::tmp_path::TmpPath;
use crate::{dense_down_bits, moe_down_bits, write_dense_bf16, write_moe_bf16};
use reference::cholesky::{NB, PackedTileCholesky};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::wsp::report::{parse_edits_json_v2, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, NullSpaceHyperparams, TargetKey, TensorTarget,
    WeightEditSession, check_predown_axiom_supported, check_write_slice_offset,
    extract_principal_submatrix_t0, prepare_and_factor_c0_t0, regime1_pullback_dir_t0,
    set_write_slice_test_hook_for_test, solve_regime1_t0, solve_regime2_woodbury_t0,
};
use rustymetal::{Device, Dtype};

fn make_spd_gram(dim: usize, seed: u64) -> PackedTileCholesky {
    let mut s = seed;
    let samples = dim + 6;
    let mut x = vec![0.0_f64; samples * dim];
    for v in &mut x {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = (((s >> 40) as f64) / ((1u64 << 24) as f64) - 0.5) * 0.8;
    }
    let mut g = PackedTileCholesky::new_zeroed(dim);
    let nt = g.num_tile_blocks();
    for t in 0..samples {
        let row = &x[t * dim..(t + 1) * dim];
        for bj in 0..nt {
            let jb = (dim - bj * NB).min(NB);
            for bi in bj..nt {
                let ib = (dim - bi * NB).min(NB);
                let tile = g.tile_mut(bi, bj);
                for r in 0..ib {
                    let c_lim = if bi == bj { r + 1 } else { jb };
                    for c in 0..c_lim {
                        tile[r * NB + c] += row[bi * NB + r] * row[bj * NB + c];
                    }
                }
            }
        }
    }
    g
}

fn scalar_solve_normal_eq(a_lower: &[f64], rhs: &[f64], n: usize, m_rows: usize) -> Vec<f64> {
    // Plain IEEE-754 scalar Cholesky L L^T = A and forward/backward solve on m_rows RHS rows.
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let mut d = a_lower[j * n + j];
        for p in 0..j {
            let v = l[j * n + p];
            d -= v * v;
        }
        let ljj = reference::ops::sqrt_f64(d);
        l[j * n + j] = ljj;
        for i in (j + 1)..n {
            let mut s = a_lower[i * n + j];
            for p in 0..j {
                s -= l[i * n + p] * l[j * n + p];
            }
            l[i * n + j] = s / ljj;
        }
    }
    let mut x = rhs.to_vec();
    for r in 0..m_rows {
        let row = &mut x[r * n..(r + 1) * n];
        for i in 0..n {
            let mut s = row[i];
            for p in 0..i {
                s -= l[i * n + p] * row[p];
            }
            row[i] = s / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = row[i];
            for p in ((i + 1)..n).rev() {
                s -= l[p * n + i] * row[p];
            }
            row[i] = s / l[i * n + i];
        }
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn scalar_solve_woodbury_same_schedule(
    a_lower: &[f64],
    w_f32: &[f32],
    k1: &[f64],
    v_star: &[f64],
    cols_c: &[u32],
    rows: usize,
    d_ff: usize,
    rank: usize,
) -> (Vec<f64>, Vec<f64>) {
    let nc = cols_c.len();
    let mut residual = vec![0.0_f64; rows * rank];
    for m in 0..rows {
        for a in 0..rank {
            let mut wk = 0.0_f64;
            for j in 0..d_ff {
                wk += f64::from(w_f32[m * d_ff + j]) * k1[j * rank + a];
            }
            residual[m * rank + a] = v_star[m * rank + a] - wk;
        }
    }
    let mut k1_c = vec![0.0_f64; nc * rank];
    let mut rhs_k = vec![0.0_f64; rank * nc];
    for p in 0..nc {
        let j = cols_c[p] as usize;
        for a in 0..rank {
            let kv = k1[j * rank + a];
            k1_c[p * rank + a] = kv;
            rhs_k[a * nc + p] = kv;
        }
    }
    let y_rows = scalar_solve_normal_eq(a_lower, &rhs_k, nc, rank);
    let mut s_lower = vec![0.0_f64; rank * rank];
    for a in 0..rank {
        for b in 0..=a {
            let mut s = if a == b { 1.0_f64 } else { 0.0_f64 };
            for p in 0..nc {
                s += k1_c[p * rank + a] * y_rows[b * nc + p];
            }
            s_lower[a * rank + b] = s;
        }
    }
    let mut eye = vec![0.0_f64; rank * rank];
    for a in 0..rank {
        eye[a * rank + a] = 1.0_f64;
    }
    let m_mat = scalar_solve_normal_eq(&s_lower, &eye, rank, rank);
    let mut u_out = vec![0.0_f64; rows * rank];
    for m in 0..rows {
        for b in 0..rank {
            let mut acc = 0.0_f64;
            for a in 0..rank {
                acc += residual[m * rank + a] * m_mat[a * rank + b];
            }
            u_out[m * rank + b] = acc;
        }
    }
    let mut v_out = vec![0.0_f64; nc * rank];
    for p in 0..nc {
        for a in 0..rank {
            v_out[p * rank + a] = y_rows[a * nc + p];
        }
    }
    (u_out, v_out)
}

#[test]
fn column_sparse_principal_submatrix_and_woodbury_0ulp_proof() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-colsparse", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 2, 16, 32, 0x2026_0001_0002_0003);
    let mut model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();

    let d_model = 16usize;
    let d_ff = 32usize;
    let cols_c: Vec<u32> = vec![2, 5, 11, 17, 29];
    let nc = cols_c.len();
    let rank = 3usize;
    let gram = make_spd_gram(d_ff, 0x9999);
    let hp = NullSpaceHyperparams { lambda_null: 1.5, lambda2: 0.05, lambda_prev: 0.75 };

    // 1. Multi-thread 0-ULP Cholesky + TRSM across n_threads in {1, 2, 4}.
    let c0_t1 = prepare_and_factor_c0_t0(&gram, Some(&cols_c), &[], &hp, 1).unwrap();
    let c0_t2 = prepare_and_factor_c0_t0(&gram, Some(&cols_c), &[], &hp, 2).unwrap();
    let c0_t4 = prepare_and_factor_c0_t0(&gram, Some(&cols_c), &[], &hp, 4).unwrap();
    assert_eq!(c0_t1.raw_tiles(), c0_t2.raw_tiles());
    assert_eq!(c0_t1.raw_tiles(), c0_t4.raw_tiles());

    // 2. Regime-1 exactness vs scalar reference.
    let u_raw: Vec<f64> = (0..d_model * rank).map(|i| ((i as f64) * 0.21).sin()).collect();
    let v_raw_c: Vec<f64> = (0..nc * rank).map(|i| ((i as f64) * 0.37).cos()).collect();
    let r1 = solve_regime1_t0(&c0_t1, &u_raw, &v_raw_c, d_model, rank, hp.lambda2, 2).unwrap();
    let sub = extract_principal_submatrix_t0(&gram, Some(&cols_c)).unwrap();
    let mut a_ref = vec![0.0_f64; nc * nc];
    for i in 0..nc {
        for j in 0..=i {
            let mut v = sub.tile(0, 0)[i * NB + j] * hp.lambda_null;
            if i == j {
                v += hp.lambda2;
            }
            a_ref[i * nc + j] = v;
        }
    }
    let mut rhs_r1 = vec![0.0_f64; rank * nc];
    for p in 0..nc {
        for a in 0..rank {
            rhs_r1[a * nc + p] = v_raw_c[p * rank + a];
        }
    }
    let y_scalar = scalar_solve_normal_eq(&a_ref, &rhs_r1, nc, rank);
    for p in 0..nc {
        for a in 0..rank {
            let want = hp.lambda2 * y_scalar[a * nc + p];
            assert_eq!(r1.v_f64[p * rank + a].to_bits(), want.to_bits(), "Regime-1 0-ULP match");
        }
    }

    // 3. Regime-2 Woodbury exactness vs direct scalar normal equation on C:
    //    ΔW_{:,C} (C₀_{C,C} + K_{1,C} K_{1,C}^T) = R K_{1,C}^T.
    let w_f32 = match &model.layers[0].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let k1: Vec<f64> = (0..d_ff * rank).map(|i| ((i as f64) * 0.17 + 0.3).sin()).collect();
    let v_star: Vec<f64> = (0..d_model * rank).map(|i| ((i as f64) * 0.29 - 0.1).cos()).collect();
    let r2 = solve_regime2_woodbury_t0(
        &c0_t1,
        Some(&w_f32),
        &k1,
        &v_star,
        Some(&cols_c),
        d_model,
        d_ff,
        rank,
        2,
    )
    .unwrap();

    // 3a. Same-schedule scalar IEEE-754 f64 Woodbury vs PackedTileCholesky Woodbury: 0-ULP!
    let (u_ref, v_ref) = scalar_solve_woodbury_same_schedule(
        &a_ref, &w_f32, &k1, &v_star, &cols_c, d_model, d_ff, rank,
    );
    assert_eq!(r2.u_f64.len(), u_ref.len());
    for (i, (&got, &want)) in r2.u_f64.iter().zip(&u_ref).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "same-schedule Woodbury U[{i}] 0-ULP");
    }
    assert_eq!(r2.v_f64.len(), v_ref.len());
    for (i, (&got, &want)) in r2.v_f64.iter().zip(&v_ref).enumerate() {
        assert_eq!(got.to_bits(), want.to_bits(), "same-schedule Woodbury V[{i}] 0-ULP");
    }

    // 3b. Separate algebraic identity check vs direct normal equation on C (bounded <= 1e-12 in f64;
    //     the two operation schedules are not generally bit-identical in IEEE-754 f64).
    let mut lhs_mat = a_ref.clone();
    for i in 0..nc {
        for j in 0..=i {
            let gi = cols_c[i] as usize;
            let gj = cols_c[j] as usize;
            let mut kk = 0.0_f64;
            for a in 0..rank {
                kk += k1[gi * rank + a] * k1[gj * rank + a];
            }
            lhs_mat[i * nc + j] += kk;
        }
    }
    let mut rhs_direct = vec![0.0_f64; d_model * nc];
    for m in 0..d_model {
        for a in 0..rank {
            let mut wk = 0.0_f64;
            for j in 0..d_ff {
                wk += f64::from(w_f32[m * d_ff + j]) * k1[j * rank + a];
            }
            let r_ma = v_star[m * rank + a] - wk;
            for p in 0..nc {
                rhs_direct[m * nc + p] += r_ma * k1[(cols_c[p] as usize) * rank + a];
            }
        }
    }
    let dw_direct = scalar_solve_normal_eq(&lhs_mat, &rhs_direct, nc, d_model);
    let mut max_err = 0.0_f64;
    for m in 0..d_model {
        for p in 0..nc {
            let mut dw_wb = 0.0_f64;
            for a in 0..rank {
                dw_wb += r2.u_f64[m * rank + a] * r2.v_f64[p * rank + a];
            }
            let d_ref = dw_direct[m * nc + p];
            assert!(dw_wb.is_finite() && d_ref.is_finite(), "non-finite Woodbury/direct value");
            let diff = (dw_wb - d_ref).abs();
            assert!(diff.is_finite());
            if diff > max_err {
                max_err = diff;
            }
        }
    }
    assert!(max_err <= 1e-12, "Woodbury vs direct normal eq max_err={max_err:e}");

    // 4. Apply column-sparse `AddLowRank`: verify j ∉ C stays 0-ULP bit-identical,
    //    `weights_edited_pct == rows * |C| * 100 / total`, and `undo_slice_bytes == 0`.
    let before = dense_down_bits(&model, 0);
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.snapshot();
    let op = EditOp::AddLowRank {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: Some(cols_c.clone()),
        rank: r2.rank,
        u_f64: r2.u_f64.clone(),
        v_f64: r2.v_f64.clone(),
    };
    sess.apply(&mut model, &op).unwrap();
    assert_eq!(sess.undo_slice_bytes(), 0, "column-sparse uses saved_cols, NOT RawSliceBits");
    assert_eq!(sess.unique_weights_edited(), (d_model * nc) as u64);
    let expected_pct = (d_model * nc) as f64 * 100.0 / (sess.total_model_params() as f64);
    assert_eq!(sess.weights_edited_pct().to_bits(), expected_pct.to_bits());

    let after = dense_down_bits(&model, 0);
    for m in 0..d_model {
        for j in 0..d_ff {
            if !cols_c.contains(&(j as u32)) {
                assert_eq!(after[m * d_ff + j], before[m * d_ff + j], "j={j} ∉ C must be 0-ULP identical");
            } else {
                let p = cols_c.iter().position(|&c| c as usize == j).unwrap();
                let mut delta = 0.0_f64;
                for a in 0..rank {
                    delta += r2.u_f64[m * rank + a] * r2.v_f64[p * rank + a];
                }
                let expected = Dtype::BF16.store((f64::from(Dtype::BF16.load(before[m * d_ff + j])) + delta) as f32);
                assert_eq!(after[m * d_ff + j], expected, "single-R_dt writeback match");
            }
        }
    }
    sess.rollback(&mut model).unwrap();
    assert_eq!(dense_down_bits(&model, 0), before, "LIFO column-sparse rollback 0-ULP");
}

#[test]
fn single_rdt_add_low_rank_edits_v3_replay_and_lifo_rollback() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-v3-replay", "work");
    let model_dir = work.join("moe");
    write_moe_bf16(&model_dir, 2, 16, 12, 4, 2, 0x3333_4444_5555_6666);

    let mut m1 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m1).unwrap();
    let orig_bits = moe_down_bits(&m1, 0);

    // Full-width opt-in `cols: None` (`--dense-nullspace`) on MoE expert 1 using RawSliceBits.
    let (rows, cols, rank) = (16usize, 12usize, 2usize);
    let u_f64: Vec<f64> = (0..rows * rank).map(|i| ((i as f64) * 0.11).sin() * 0.05).collect();
    let v_f64: Vec<f64> = (0..cols * rank).map(|i| ((i as f64) * 0.19).cos() * 0.05).collect();
    let op_exp = EditOp::AddExpertLowRank {
        layer: 0,
        target: ExpertTarget::MoeDown,
        expert: 1,
        cols: None,
        rank,
        u_f64: u_f64.clone(),
        v_f64: v_f64.clone(),
    };

    // 1. Test 8 GiB undo cap refusal (via test hook cap = 16 bytes).
    let mut sess_cap = WeightEditSession::new(&m1).unwrap();
    sess_cap.set_allow_routed_experts(true);
    sess_cap.set_undo_slice_cap_for_test(16);
    sess_cap.snapshot();
    let cap_err = crate::err_msg(sess_cap.apply(&mut m1, &op_exp).unwrap_err());
    assert_eq!(cap_err, "wsp: uncommitted RawSliceBits undo buffer would exceed 8 GiB residency cap");
    assert_eq!(moe_down_bits(&m1, 0), orig_bits);
    sess_cap.rollback(&mut m1).unwrap();

    // 2. Test write_slice_inplace offset overflow pinned string.
    let off_err = crate::err_msg(check_write_slice_offset(i64::MAX as u64, 1).unwrap_err());
    assert_eq!(off_err, "write_slice_inplace: element offset beyond i64::MAX");

    // 3. Apply mixed saved_cols + RawSliceBits + committed_keys inside snapshot, rollback 0-ULP!
    let mut sess = WeightEditSession::new(&m1).unwrap();
    sess.set_allow_routed_experts(true);
    let key = TargetKey::MoeDown(0, 1);
    sess.snapshot();
    sess.apply(
        &mut m1,
        &EditOp::ScaleExpertColumns {
            layer: 0,
            target: ExpertTarget::MoeDown,
            expert: 1,
            cols: vec![0, 3],
            scale: 0.5,
        },
    )
    .unwrap();
    sess.apply(&mut m1, &op_exp).unwrap();
    assert!(sess.undo_slice_bytes() >= rows * cols * 2);
    sess.push_committed_keys(key, vec![vec![1.0; cols]]).unwrap();
    assert_eq!(sess.committed_keys(key).len(), 1);
    sess.rollback(&mut m1).unwrap();
    assert_eq!(moe_down_bits(&m1, 0), orig_bits, "mixed saved_cols + RawSliceBits rollback 0-ULP");
    assert!(sess.committed_keys(key).is_empty(), "committed_keys_pushed unwound LIFO");
    assert_eq!(sess.undo_slice_bytes(), 0);

    // 4. Commit `AddExpertLowRank`, verify edits.json emits schema_version 3, replay 0-ULP on fresh W0!
    sess.snapshot();
    sess.apply(&mut m1, &op_exp).unwrap();
    sess.commit();
    assert_eq!(sess.undo_slice_bytes(), 0, "commit frees RawSliceBits immediately");
    let edits_v3 = sess.edits_json();
    assert!(edits_v3.contains("\"schema_version\":3"), "expected v3: {edits_v3}");

    let mut m2 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    assert!(matches!(replay_edits_json(&mut m2, Some(&model_dir), &edits_v3), Err(rustymetal::Error::Unsupported(_))));
    let _ = WeightEditSession::replay_edits_json_with_routed_experts(&mut m2, Some(&model_dir), &edits_v3, true).unwrap();
    assert_eq!(moe_down_bits(&m1, 0), moe_down_bits(&m2, 0), "edits.json v3 replay 0-ULP");

    // 5. Verify schema_version 2 refuses add_low_rank / add_expert_low_rank verbatim.
    let bad_v2 = edits_v3.replacen("\"schema_version\":3", "\"schema_version\":2", 1);
    let v2_err = crate::err_msg(parse_edits_json_v2(&bad_v2).unwrap_err());
    assert_eq!(v2_err, "edits.json ops[0]: add_low_rank requires schema_version 3");
}

#[test]
fn multi_round_k1_session_persistence_and_pinned_errors() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-k1-persist", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 2, 16, 24, 0x7777_8888_9999_aaaa);
    let state_path = work.join("session.json");

    let d_model = 16usize;
    let d_ff = 24usize;
    let gram = make_spd_gram(d_ff, 0x1234);
    let hp = NullSpaceHyperparams { lambda_null: 1.0, lambda2: 0.01, lambda_prev: 1.0 };
    let key = TargetKey::DenseMlp(0);
    let cols_c: Vec<u32> = vec![0, 3, 7, 15, 22];

    let k_round1: Vec<f64> = (0..d_ff).map(|j| ((j as f64) * 0.23 + 0.5).sin()).collect();
    let k_round2: Vec<f64> = (0..d_ff).map(|j| ((j as f64) * 0.31 - 0.2).cos()).collect();
    let v_delta1: Vec<f64> = (0..d_model).map(|m| ((m as f64) * 0.41).sin() * 0.05).collect();
    let v_delta2: Vec<f64> = (0..d_model).map(|m| ((m as f64) * 0.53).cos() * 0.05).collect();

    // Contiguous in-process 2-round session.
    let mut m_cont = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_cont).unwrap();
    let mut s_cont = WeightEditSession::new(&m_cont).unwrap();
    let c0_1 = prepare_and_factor_c0_t0(&gram, Some(&cols_c), s_cont.committed_keys(key), &hp, 1).unwrap();
    let f1 = solve_regime2_woodbury_t0(&c0_1, None, &k_round1, &v_delta1, Some(&cols_c), d_model, d_ff, 1, 1).unwrap();
    let op1 = EditOp::AddLowRank {
        layer: 0, target: ColumnTarget::DenseMlp, cols: Some(cols_c.clone()),
        rank: 1, u_f64: f1.u_f64, v_f64: f1.v_f64,
    };
    s_cont.apply(&mut m_cont, &op1).unwrap();
    s_cont.push_committed_keys(key, vec![k_round1.clone()]).unwrap();
    let c0_2 = prepare_and_factor_c0_t0(&gram, Some(&cols_c), s_cont.committed_keys(key), &hp, 1).unwrap();
    let f2 = solve_regime2_woodbury_t0(&c0_2, None, &k_round2, &v_delta2, Some(&cols_c), d_model, d_ff, 1, 1).unwrap();
    let op2 = EditOp::AddLowRank {
        layer: 0, target: ColumnTarget::DenseMlp, cols: Some(cols_c.clone()),
        rank: 1, u_f64: f2.u_f64, v_f64: f2.v_f64,
    };
    s_cont.apply(&mut m_cont, &op2).unwrap();
    s_cont.push_committed_keys(key, vec![k_round2.clone()]).unwrap();

    // Split across save_state -> load_state!
    let mut m_r1 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_r1).unwrap();
    let mut s_r1 = WeightEditSession::new(&m_r1).unwrap();
    s_r1.apply(&mut m_r1, &op1).unwrap();
    s_r1.push_committed_keys(key, vec![k_round1.clone()]).unwrap();
    s_r1.save_state(&m_r1, &state_path).unwrap();

    let mut m_r2 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let mut s_r2 = WeightEditSession::load_state(&mut m_r2, &state_path).unwrap();
    assert_eq!(s_r2.committed_keys(key).len(), 1);
    let c0_2_resumed = prepare_and_factor_c0_t0(&gram, Some(&cols_c), s_r2.committed_keys(key), &hp, 1).unwrap();
    assert_eq!(c0_2.raw_tiles(), c0_2_resumed.raw_tiles(), "resumed K1 folding 0-ULP");
    let f2_resumed = solve_regime2_woodbury_t0(&c0_2_resumed, None, &k_round2, &v_delta2, Some(&cols_c), d_model, d_ff, 1, 1).unwrap();
    let op2_resumed = EditOp::AddLowRank {
        layer: 0, target: ColumnTarget::DenseMlp, cols: Some(cols_c),
        rank: 1, u_f64: f2_resumed.u_f64, v_f64: f2_resumed.v_f64,
    };
    s_r2.apply(&mut m_r2, &op2_resumed).unwrap();
    assert_eq!(dense_down_bits(&m_cont, 0), dense_down_bits(&m_r2, 0), "2-round K1 resume 0-ULP");

    // Pinned error strings for lambdas, rank, and Cholesky NPD.
    assert_eq!(
        crate::err_msg(NullSpaceHyperparams { lambda_null: -0.1, lambda2: 0.01, lambda_prev: 0.0 }.validate().unwrap_err()),
        "wsp-nullspace: lambda_null must be finite and >= 0, got -0.1"
    );
    assert_eq!(
        crate::err_msg(NullSpaceHyperparams { lambda_null: 1.0, lambda2: 0.0, lambda_prev: 0.0 }.validate().unwrap_err()),
        "wsp-nullspace: lambda2 must be finite and > 0, got 0"
    );
    assert_eq!(
        crate::err_msg(NullSpaceHyperparams { lambda_null: 1.0, lambda2: 0.01, lambda_prev: -1.0 }.validate().unwrap_err()),
        "wsp-nullspace: lambda_prev must be finite and >= 0, got -1"
    );
    let rank_err = crate::err_msg(solve_regime1_t0(&c0_1, &[], &[], d_model, 33, 0.01, 1).unwrap_err());
    assert_eq!(rank_err, "wsp-nullspace: rank r=33 must be in 1..=32");
    let rank0_err = crate::err_msg(solve_regime1_t0(&c0_1, &[], &[], d_model, 0, 0.01, 1).unwrap_err());
    assert_eq!(rank0_err, "wsp-nullspace: rank r=0 must be in 1..=32");

    // Cholesky NPD pinned string.
    let mut bad_g = PackedTileCholesky::new_zeroed(4);
    bad_g.tile_mut(0, 0)[0] = -10.0;
    let npd_err = crate::err_msg(
        prepare_and_factor_c0_t0(
            &bad_g,
            None,
            &[],
            &NullSpaceHyperparams { lambda_null: 1.0, lambda2: 0.01, lambda_prev: 0.0 },
            1,
        )
        .unwrap_err(),
    );
    assert!(npd_err.starts_with("wsp-nullspace: Cholesky NotPositiveDefinite at pivot 0 (diag="), "got: {npd_err}");

    // Pre-down axiom guard pinned string on real Gemma 4 checkpoint (post-norm + down_exps_scale).
    check_predown_axiom_supported(&m_r2).unwrap();
    let g4_dir = work.join("gemma4");
    crate::gemma4_safetensors::write_checkpoint(&g4_dir);
    let g4_model = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    let predown_err = crate::err_msg(check_predown_axiom_supported(&g4_model).unwrap_err());
    assert_eq!(
        predown_err,
        "wsp-nullspace: axiom is pre-down output; post-norm and down_exps_scale targets are refused"
    );

    // PLE shard identity mismatch in session.json refused verbatim.
    let fake_ple_sha = "de".repeat(32);
    let raw_state = std::fs::read_to_string(&state_path).unwrap();
    let with_ple = raw_state.replacen(
        "\"ple_identity\":null",
        &format!(
            "\"ple_identity\":{{\"shard_header_sha256\":\"{fake_ple_sha}\",\"table_id\":0,\"rows\":44,\"cols\":32,\"format\":\"Q8_0\",\"ngram_size\":3,\"heads_per_ngram\":2}}"
        ),
        1,
    );
    let ple_state_path = work.join("session_ple_mismatch.json");
    std::fs::write(&ple_state_path, with_ple).unwrap();
    let mut m_ple = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let ple_mis = crate::err_msg(
        WeightEditSession::load_state(&mut m_ple, &ple_state_path)
            .err()
            .expect("expected PLE identity mismatch"),
    );
    assert_eq!(ple_mis, format!("WSP PLE shard identity mismatch (expected {fake_ple_sha}, got none)"));
}

#[test]
fn write_slice_mid_chunk_error_restores_weights_and_preserves_rollback_on_restore_fail() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-chunk-err", "work");
    let model_dir = work.join("moe");
    write_moe_bf16(&model_dir, 1, 16, 12, 2, 1, 0x7171_8282);
    let mut model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let orig_bits = moe_down_bits(&model, 0);

    let (rows, cols, rank) = (16usize, 12usize, 2usize);
    let u_f64: Vec<f64> = (0..rows * rank).map(|i| ((i as f64) * 0.13).sin() * 0.25).collect();
    let v_f64: Vec<f64> = (0..cols * rank).map(|i| ((i as f64) * 0.27).cos() * 0.25).collect();
    let op = EditOp::AddExpertLowRank {
        layer: 0,
        target: ExpertTarget::MoeDown,
        expert: 0,
        cols: None,
        rank,
        u_f64,
        v_f64,
    };

    // Case A: chunk 0 (64 elems) commits, chunk 1 fails, immediate restore succeeds ->
    // weights bit-exact original, zero ops logged, staged undo cleaned up.
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.set_allow_routed_experts(true);
    sess.snapshot();
    set_write_slice_test_hook_for_test(Some(64), Some(1), false);
    let err_a = sess.apply(&mut model, &op).unwrap_err();
    set_write_slice_test_hook_for_test(None, None, false);
    assert!(crate::err_msg(err_a).contains("injected failure on chunk 1"));
    assert_eq!(moe_down_bits(&model, 0), orig_bits, "chunk 0 restored 0-ULP on chunk 1 failure");
    assert_eq!(sess.edit_count(), 0, "failed op must not be logged");
    assert_eq!(sess.undo_slice_bytes(), 0, "clean restore releases staged undo");
    sess.rollback(&mut model).unwrap();

    // Case B: chunk 0 commits, chunk 1 fails, AND immediate restore ALSO fails ->
    // staged rollback entry is PRESERVED so explicit session.rollback() recovers 0-ULP!
    sess.snapshot();
    set_write_slice_test_hook_for_test(Some(64), Some(1), true);
    let err_b = sess.apply(&mut model, &op).unwrap_err();
    set_write_slice_test_hook_for_test(None, None, false);
    assert!(crate::err_msg(err_b).contains("injected failure on chunk 1"));
    assert_eq!(sess.edit_count(), 0, "failed op must not be logged");
    assert!(sess.undo_slice_bytes() >= rows * cols * 2, "rollback entry MUST be preserved");
    assert_ne!(moe_down_bits(&model, 0), orig_bits, "chunk 0 was mutated before restore failed");
    sess.rollback(&mut model).unwrap();
    assert_eq!(moe_down_bits(&model, 0), orig_bits, "session.rollback recovers 0-ULP original");
}

#[test]
fn regime1_pullback_mgs_protects_direction_on_nonuniform_gemma4_gains() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-g4-pullback", "work");
    let g4_dir = work.join("gemma4");
    crate::gemma4_safetensors::write_checkpoint(&g4_dir);
    let mut model = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();

    // Inject strongly nonuniform post_ffn_norm gains (including signed and zero-gain channels)
    // and a negative layer_output_scale on layer 0 before constructing the WeightEditSession.
    let d_model = model.config.hidden_size;
    let zero_ch = 3usize;
    let mut g_post_ffn = vec![1.0_f32; d_model];
    for (i, g) in g_post_ffn.iter_mut().enumerate() {
        *g = if i == zero_ch {
            0.0_f32
        } else if i % 3 == 0 {
            3.0_f32
        } else if i % 3 == 1 {
            -2.0_f32
        } else {
            0.5_f32
        };
    }
    let layer_scale = -1.5_f32;
    {
        let g4 = model.gemma4.as_mut().unwrap();
        let gl = &mut g4.layers[0];
        gl.post_ffn_norm.weight =
            rustymetal::Array::from_slice(&g_post_ffn, &[d_model], Device::Cpu)
                .unwrap()
                .astype(gl.post_ffn_norm.weight.dtype());
        gl.layer_output_scale = Some(
            rustymetal::Array::from_slice(&[layer_scale], &[1], Device::Cpu).unwrap(),
        );
    }
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();

    // Compute exact effective diagonal pullback gain P = diag(g_ffn * g1 * layer_scale).
    let g1_vals = model
        .gemma4
        .as_ref()
        .unwrap()
        .layers[0]
        .moe
        .as_ref()
        .unwrap()
        .post_ffw_norm_1
        .weight
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    let p_gain: Vec<f64> = g_post_ffn
        .iter()
        .zip(&g1_vals)
        .map(|(&a, &b)| (f64::from(a) * f64::from(b)) * f64::from(layer_scale))
        .collect();
    assert_eq!(p_gain[zero_ch], 0.0_f64);

    let mut sess = WeightEditSession::new(&model).unwrap();
    // Seed a protected residual-space direction d_prot with energy across both high- and low-gain channels.
    let d_prot: Vec<f64> = (0..d_model).map(|i| if i % 2 == 0 { 1.0 } else { -0.75 }).collect();
    sess.seed_protected_ffn_direction(0, &d_prot).unwrap();

    // Candidate residual direction with nonzero overlap before MGS and distinct channel weights.
    let d_raw: Vec<f64> = (0..d_model).map(|i| ((i as f64) * 0.43 + 0.2).cos()).collect();
    let (d_res_unit, u_eff) =
        regime1_pullback_dir_t0(&model, &sess, 0, TensorTarget::SharedDown, &d_raw).unwrap();
    assert_eq!(u_eff[zero_ch], 0.0_f64, "zero-gain channel must stay strictly 0.0 after pullback");

    // Verify finite-difference directional slope along d_prot through linearized P = diag(p_gain):
    //   slope(u) = (d_prot^T (P * ((W + eps * u v^T) k - W k))) / eps = (d_prot^T (P * u)) * (v^T k).
    let w_f32 = match &model.layers[0].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let d_ff = w_f32.len() / d_model;
    let cols_c: Vec<u32> = vec![0, 1, 2, 3];
    let gram = make_spd_gram(d_ff, 0x5555);
    let hp = NullSpaceHyperparams { lambda_null: 1.0, lambda2: 0.05, lambda_prev: 0.0 };
    let c0 = prepare_and_factor_c0_t0(&gram, Some(&cols_c), &[], &hp, 1).unwrap();
    let mut v_raw_c = vec![0.0_f64; cols_c.len()];
    for (p, &c) in cols_c.iter().enumerate() {
        let mut dot = 0.0_f64;
        for m in 0..d_model {
            dot += u_eff[m] * f64::from(w_f32[m * d_ff + c as usize]);
        }
        v_raw_c[p] = -dot;
    }
    let factors = solve_regime1_t0(&c0, &u_eff, &v_raw_c, d_model, 1, hp.lambda2, 1).unwrap();

    // Probe activation k with nonzero projection coefficient v^T k.
    let k_probe: Vec<f64> = (0..d_ff).map(|j| ((j as f64) * 0.19 + 0.5).sin()).collect();
    let mut vk = 0.0_f64;
    for (p, &c) in cols_c.iter().enumerate() {
        vk += factors.v_f64[p] * k_probe[c as usize];
    }
    assert!(vk.abs() > 1e-4, "probe must have non-trivial projection coefficient (got {vk:e})");

    // Finite-difference directional slope along d_prot with eps = 1e-3:
    let eps = 1e-3_f64;
    let residual_proj = |u_vec: &[f64], step: f64| -> f64 {
        let mut s = 0.0_f64;
        for m in 0..d_model {
            let mut z_m = 0.0_f64;
            for j in 0..d_ff {
                z_m += f64::from(w_f32[m * d_ff + j]) * k_probe[j];
            }
            z_m += step * u_vec[m] * vk;
            s += d_prot[m] * (p_gain[m] * z_m);
        }
        s
    };
    let exact_slope_pulled: f64 = d_prot
        .iter()
        .zip(&p_gain)
        .zip(&factors.u_f64)
        .map(|((&dp, &pg), &u)| dp * (pg * u) * vk)
        .sum();
    let fd_slope_pulled =
        (residual_proj(&factors.u_f64, eps) - residual_proj(&factors.u_f64, -eps)) / (2.0 * eps);
    let fd_slope_unpulled =
        (residual_proj(&d_res_unit, eps) - residual_proj(&d_res_unit, -eps)) / (2.0 * eps);
    assert!(
        (exact_slope_pulled / vk).abs() < 1e-14,
        "pulled-back Regime-1 exact protected slope must be ~0 (got={:e})",
        exact_slope_pulled / vk
    );
    assert!(
        (fd_slope_pulled / vk).abs() < 1e-7,
        "pulled-back Regime-1 central finite-difference protected slope must be ~0 (fd_slope/vk={:e})",
        fd_slope_pulled / vk
    );
    assert!(
        (fd_slope_unpulled / vk).abs() > 0.05,
        "unpulled residual direction should violate protected slope on nonuniform gains (got fd_slope/vk={:e})",
        fd_slope_unpulled / vk
    );
}
