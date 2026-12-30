//! Canonical identity of the execution that produced a cacheable KV prefix.

use crate::serve::lora_set::AdapterSetKey;
use crate::sha256::Sha256;

const NAMESPACE_DOMAIN: &[u8] = b"rustymetal.radix_ns.v1\0";
const BLOCK_DOMAIN: &[u8] = b"rmx.kvblk.v1\0";
const ESCALATE_EXACT: u64 = 1;

/// Readout-only modifiers are deliberately excluded from this key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PrefixNamespace {
    loop_depth: u32,
    adapter: AdapterSetKey,
    kv_modifier_hash: [u8; 32],
    exec_flags: u64,
    digest: [u8; 32],
}

impl PrefixNamespace {
    pub(crate) fn new(
        loop_depth: u32,
        adapter: AdapterSetKey,
        kv_modifier_hash: [u8; 32],
        escalate_exact: bool,
    ) -> Self {
        let adapter = adapter.with_loop_depth(None);
        let exec_flags = if escalate_exact { ESCALATE_EXACT } else { 0 };
        let mut hash = Sha256::new();
        hash.update(NAMESPACE_DOMAIN);
        hash.update_u32_le(loop_depth);
        hash.update_u64_le(exec_flags);
        hash.update(&adapter.scope_hash());
        hash.update(&kv_modifier_hash);
        Self {
            loop_depth,
            adapter,
            kv_modifier_hash,
            exec_flags,
            digest: hash.finalize(),
        }
    }

    pub(crate) fn static_model(adapter: AdapterSetKey) -> Self {
        Self::new(0, adapter, [0; 32], false)
    }

    pub(crate) fn is_disk_cacheable(&self) -> bool {
        self.loop_depth == 0
            && self.adapter.is_static_model_key()
            && self.kv_modifier_hash == [0; 32]
            && self.exec_flags == 0
    }

    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Hash a full KV block, starting the chain at the namespace digest.
    pub(crate) fn block_key(parent: [u8; 32], tokens: &[u32]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(BLOCK_DOMAIN);
        hash.update(&parent);
        for &token in tokens {
            hash.update_u32_le(token);
        }
        hash.finalize()
    }
}

impl Default for PrefixNamespace {
    fn default() -> Self {
        Self::static_model(AdapterSetKey::default())
    }
}

impl crate::serve::engine::GenerationJob {
    pub(in crate::serve) fn prefix_namespace(&self) -> PrefixNamespace {
        let loop_depth = self
            .cache
            .loop_depth
            .map_or(0, |depth| u32::try_from(depth).unwrap_or(u32::MAX));
        PrefixNamespace::new(
            loop_depth,
            self.lora.clone(),
            self.cache.subspace.kv_modifier_hash(),
            self.cache.escalate_exact,
        )
    }
}

#[cfg(test)]
pub(crate) fn test_namespaces() -> [PrefixNamespace; 5] {
    use crate::serve::lora_set::{LoadedLora, LoraBank};
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nanbeige_tiny/model.gguf");
    let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)
        .unwrap()
        .load_model()
        .unwrap();
    let layers = (0..model.adapter_config().num_layers)
        .map(|_| Default::default())
        .collect();
    let lora = LoraBank::default();
    let adapter = crate::lora::LoraAdapter::from_lowrank_layers(&model, layers);
    lora.install(
        vec![LoadedLora {
            path: "test".into(),
            adapter: std::sync::Arc::new(adapter),
        }],
        vec![0.5],
    )
    .unwrap();
    let key = lora.request_key(&crate::json::Json::Null).unwrap();
    [
        PrefixNamespace::default(),
        PrefixNamespace::new(1, AdapterSetKey::default(), [0; 32], false),
        PrefixNamespace::static_model(key),
        PrefixNamespace::new(0, AdapterSetKey::default(), [8; 32], false),
        PrefixNamespace::new(0, AdapterSetKey::default(), [0; 32], true),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::format_hex;

    #[test]
    fn radix_namespace_and_chained_block_digest_match_canonical_bytes() {
        let base = PrefixNamespace::default();
        assert_eq!(
            format_hex(&base.digest()),
            "e6bc05ff174badb7dd2dc183e6d53fc82a86dc32986fcc4f40acd0a8ddcac84f"
        );
        let first = PrefixNamespace::block_key(base.digest(), &[1, 2]);
        assert_eq!(
            format_hex(&first),
            "c4d70cade15dac5c80c716678ff52158a6150dba4c15b7ba6f0a781204b3ec90"
        );
        let second = PrefixNamespace::block_key(first, &[3, 4]);
        assert_eq!(
            format_hex(&second),
            "a09019fd9346e011b04f2535237145b212575c7473ed73a82a6c993c1ef57b3e"
        );

        let patch = AdapterSetKey::from_lowrank([7; 32], [1.0f32.to_bits(); 3]);
        let patch_ns = PrefixNamespace::static_model(patch.clone());
        assert!(patch_ns.is_disk_cacheable());
        assert_ne!(base.digest(), patch_ns.digest());
        // Depth is encoded once, outside the adapter scope hash.
        assert_eq!(
            PrefixNamespace::new(3, patch.clone(), [0; 32], false),
            PrefixNamespace::new(3, patch.with_loop_depth(Some(3)), [0; 32], false)
        );
        let namespaces = test_namespaces();
        for (i, ns) in namespaces.iter().enumerate() {
            assert_eq!(ns.is_disk_cacheable(), i == 0);
            assert!(
                namespaces[..i]
                    .iter()
                    .all(|other| other.digest() != ns.digest())
            );
        }
    }
}
