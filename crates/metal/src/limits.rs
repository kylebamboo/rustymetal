//! Limits shared by GPU command encoders and the CPU stub.

/// Maximum inline constant payload in bytes accepted by `ComputeEncoder::set_bytes`.
pub const MAX_INLINE_BYTES: usize = 4096;

#[track_caller]
pub(crate) fn assert_inline_bytes_len(len: usize) {
    assert!(
        len <= MAX_INLINE_BYTES,
        "set_bytes length {len} exceeds Metal {MAX_INLINE_BYTES}-byte inline limit"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::slot::{self, SlotTable};
    use crate::{Error, Result};

    #[test]
    fn set_bytes_inline_limit_preserves_panic() {
        for len in [4095, 4096] {
            assert_inline_bytes_len(len);
        }
        let Err(payload) = std::panic::catch_unwind(|| assert_inline_bytes_len(4097)) else {
            panic!("set_bytes accepted 4097 bytes");
        };
        assert_eq!(
            payload.downcast_ref::<String>().map(String::as_str),
            Some("set_bytes length 4097 exceeds Metal 4096-byte inline limit")
        );
    }

    #[test]
    fn cuda_slot_table_inline_limit_matches_public_limit() -> Result<()> {
        assert_eq!(MAX_INLINE_BYTES, 4096);
        assert_eq!(slot::MAX_INLINE_BYTES, MAX_INLINE_BYTES);
        let mut table = SlotTable::new();
        let bytes = [0; 4097];
        table.set_bytes(0, &bytes[..4095])?;
        table.set_bytes(0, &bytes[..4096])?;
        assert_eq!(
            table.set_bytes(0, &bytes),
            Err(Error::InvalidArgument(
                "inline slot length 4097 exceeds 4096-byte limit".into()
            ))
        );
        Ok(())
    }
}
