use super::*;
use crate::Dtype;
use crate::sha256::sha256;

const W0: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

#[test]
fn subspace_bank_refuses_oversized_snapshot() -> Result<()> {
    let path = crate::tmp_path::TmpPath::new("subspace_bank", "oversized.safetensors");
    std::fs::File::create(&path)
        .and_then(|file| file.set_len(256 * 1024 * 1024 + 1))
        .map_err(|err| Error::Io(err.to_string()))?;
    assert!(matches!(
        BankSnapshot::open(&path, None, 2, 1),
        Err(Error::Format(message)) if message == "subspace bank: file exceeds 256 MiB"
    ));
    Ok(())
}

#[test]
fn subspace_composition_orders_ids_and_narrows_each_bf16_entry() -> Result<()> {
    use crate::steer::project_out_subspace;

    let device = Device::Cpu;
    let mut bank = test_bank(2, device, HookPoint::ReadoutPostNorm);
    let first = Array::from_slice(&[1.0f32, 0.0], &[2, 1], device)?;
    let second = Array::from_slice(&[0.6f32, 0.8], &[2, 1], device)?;
    bank.entries.get_mut(&2).unwrap().bases = vec![second.clone()];
    let input = Array::from_slice(&[1.007_812_5f32, -0.78125], &[1, 2], device)?.try_astype(Dtype::BF16)?;
    let overlay = bank.select(&[(2, -0.3), (1, 0.37)])?;
    let expected = project_out_subspace(&project_out_subspace(&input, &first, 0.37)?, &second, -0.3)?.to_bits()?;
    let reversed = project_out_subspace(&project_out_subspace(&input, &second, -0.3)?, &first, 0.37)?.to_bits()?;
    let wide = input.try_astype(Dtype::F32)?;
    let once = project_out_subspace(&project_out_subspace(&wide, &first, 0.37)?, &second, -0.3)?
        .try_astype(Dtype::BF16)?.to_bits()?;
    assert_ne!(expected, reversed);
    assert_ne!(expected, once);
    let _guard = overlay.override_readout()?;
    assert_eq!(apply_readout(&input, HookPoint::ReadoutPostNorm)?.to_bits()?, expected);
    Ok(())
}

fn snapshot(dtype: &str, coefficient: f32) -> Vec<u8> {
    let bits = coefficient.to_bits();
    let data = if dtype == "BF16" {
        [(bits >> 16) as u16, 0]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    } else {
        [bits, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let header = format!(
        r#"{{"__metadata__":{{"rustymetal.format":"{SUBSPACE_BANK_FORMAT}","w0_sha256":"{W0}","hidden_size":"2","hook_point":"readout_pre_norm","subspaces":"[{{\"id\":1,\"name\":\"first\",\"rank\":1,\"layers\":[],\"ortho_err_f64\":0}}]"}},"subspace.1.readout.U":{{"dtype":"{dtype}","shape":[2,1],"data_offsets":[0,{}]}}}}"#,
        data.len()
    );
    (header.len() as u64)
        .to_le_bytes()
        .into_iter()
        .chain(header.bytes())
        .chain(data)
        .collect()
}

#[test]
fn subspace_bank_checks_snapshot_w0_shape_and_f64_orthonormality() -> Result<()> {
    for dtype in ["F32", "BF16"] {
        let raw = snapshot(dtype, 1.0);
        let bank = SubspaceBank::from_snapshot(&raw, Some(W0), 2, 1, Device::Cpu)?;
        assert_eq!(bank.digest, sha256(&raw));
        assert_eq!(bank.entries[&1].bases[0].dtype(), crate::Dtype::F32);
        assert_eq!(bank.entries[&1].bases[0].to_bits()?, [1.0f32.to_bits(), 0]);
        assert!(matches!(
            SubspaceBank::from_snapshot(&raw, Some("wrong"), 2, 1, Device::Cpu),
            Err(Error::InvalidArgument(msg)) if msg == "subspace bank: W0Identity mismatch"
        ));
        assert!(matches!(
            SubspaceBank::from_snapshot(&raw, Some(W0), 3, 1, Device::Cpu),
            Err(Error::Format(msg)) if msg == "subspace bank: hidden_size mismatch"
        ));
        for bad in [0.5, f32::NAN] {
            assert!(
                SubspaceBank::from_snapshot(&snapshot(dtype, bad), Some(W0), 2, 1, Device::Cpu)
                    .is_err()
            );
        }
    }
    for (coefficient, accepted) in [(1.000_004, true), (1.000_006, false)] {
        let bank = SubspaceBank::from_snapshot(
            &snapshot("F32", coefficient),
            Some(W0),
            2,
            1,
            Device::Cpu,
        );
        assert_eq!(
            bank.is_ok(),
            accepted,
            "F64 Gram residual around ortho_tol_f32(1)"
        );
    }
    Ok(())
}

#[test]
fn subspace_overlay_off_zero_nodes_and_guard_restores_on_unwind() -> Result<()> {
    let bank = test_bank(2, Device::Cpu, HookPoint::ReadoutPreNorm);
    let active = bank.select(&[(1, 1.0)])?;
    let zero = bank.select(&[(1, 0.0), (2, -0.0)])?;
    let x = Array::from_slice(&[-0.0, f32::from_bits(1), 1.0, 2.0], &[2, 2], Device::Cpu)?;
    let want_active = super::super::project_out_subspace(&x, &bank.entries[&1].bases[0], 1.0)?;
    let _active = active.override_readout()?;
    assert_eq!(
        apply_readout(&x, HookPoint::ReadoutPreNorm)?.to_bits()?,
        want_active.to_bits()?
    );
    assert!(
        std::panic::catch_unwind(|| {
            let _zero = zero.override_readout().unwrap();
            let y = apply_readout(&x, HookPoint::ReadoutPreNorm).unwrap();
            assert_eq!(x.ptr_id(), y.ptr_id(), "zero-strength readout added a node");
            assert_eq!(x.to_bits().unwrap(), y.to_bits().unwrap());
            panic!("unwind the request");
        })
        .is_err()
    );
    assert_eq!(
        apply_readout(&x, HookPoint::ReadoutPreNorm)?.to_bits()?,
        want_active.to_bits()?
    );
    assert_eq!(active.kv_modifier_hash(), [0; 32]);
    assert_eq!(zero.kv_modifier_hash(), [0; 32]);
    Ok(())
}

#[test]
fn trunk_modifier_hash_is_canonical_and_execution_is_refused() -> Result<()> {
    let bank = test_bank(2, Device::Cpu, HookPoint::TrunkLayers);
    let a = bank.select(&[(1, 1.0), (2, 2.0)])?;
    let b = bank.select(&[(2, 2.0), (1, 1.0)])?;
    assert_ne!(a.kv_modifier_hash(), [0; 32]);
    assert_eq!(a.kv_modifier_hash(), b.kv_modifier_hash());
    assert_eq!(
        bank.select(&[(1, -0.0), (2, 2.0)])?.kv_modifier_hash(),
        bank.select(&[(2, 2.0)])?.kv_modifier_hash()
    );
    assert_ne!(
        a.kv_modifier_hash(),
        bank.select(&[(1, 1.0), (2, -2.0)])?.kv_modifier_hash()
    );
    assert!(
        matches!(a.override_readout(), Err(Error::Unsupported(msg)) if msg == "subspace: trunk execution is not supported")
    );
    Ok(())
}
