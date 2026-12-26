use super::walk::{AllowedOutcome, SPARSE_ALLOWED_MAX};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const BUDGET: usize = 16 * 1024 * 1024;
const SPARSE_MAX: usize = 512;

pub(super) fn next_identity() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The interned DFA state identifies the whole set of parked PDA configurations, including their
/// caller stacks. Its namespace is the compiled grammar, whose identity is never a heap address.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(super) struct MaskKey {
    pub(super) trie: u64,
    pub(super) grammar: u64,
    pub(super) state: u32,
    pub(super) vocab_limit: usize,
}

#[derive(Clone)]
pub(super) enum CachedMask {
    Sparse(Arc<[u32]>),
    Bitset(Arc<[u64]>),
}

impl CachedMask {
    pub(super) fn from_walk(
        outcome: AllowedOutcome,
        sparse: &[u32],
        dense: &[u32],
    ) -> Option<Self> {
        let ids = match outcome {
            AllowedOutcome::DeadEnd => return Some(Self::Sparse(Arc::from([]))),
            AllowedOutcome::Forced(id) => return Some(Self::Sparse(Arc::from([id]))),
            AllowedOutcome::Sparse if sparse.len() <= SPARSE_MAX => {
                return Some(Self::Sparse(sparse.into()));
            }
            AllowedOutcome::Sparse => sparse,
            AllowedOutcome::Dense => {
                let words = dense.len().div_ceil(64);
                if words * size_of::<u64>() >= BUDGET {
                    return None;
                }
                return Some(Self::Bitset(
                    dense
                        .chunks(64)
                        .map(|bits| {
                            bits.iter()
                                .enumerate()
                                .fold(0, |word, (bit, &keep)| word | (u64::from(keep) << bit))
                        })
                        .collect(),
                ));
            }
        };
        let words = (*ids.last()? as usize / 64) + 1;
        if words * size_of::<u64>() >= BUDGET {
            return None;
        }
        let mut bits = vec![0; words];
        for &id in ids {
            bits[id as usize / 64] |= 1 << (id % 64);
        }
        Some(Self::Bitset(bits.into()))
    }

    pub(super) fn fill(
        &self,
        limit: usize,
        sparse: &mut Vec<u32>,
        dense: &mut Vec<u32>,
    ) -> AllowedOutcome {
        sparse.clear();
        match self {
            Self::Sparse(ids) => {
                sparse.extend_from_slice(ids);
                match **ids {
                    [] => AllowedOutcome::DeadEnd,
                    [id] => AllowedOutcome::Forced(id),
                    _ => AllowedOutcome::Sparse,
                }
            }
            Self::Bitset(bits) => {
                let count: usize = bits.iter().map(|word| word.count_ones() as usize).sum();
                if count > SPARSE_ALLOWED_MAX {
                    dense.resize(limit, 0);
                    dense.fill(0);
                }
                for (index, &word) in bits.iter().enumerate() {
                    let mut remaining = word;
                    while remaining != 0 {
                        let id = index * 64 + remaining.trailing_zeros() as usize;
                        remaining &= remaining - 1;
                        if count > SPARSE_ALLOWED_MAX {
                            dense[id] = 1;
                        } else {
                            sparse.push(id as u32);
                        }
                    }
                }
                if count > SPARSE_ALLOWED_MAX {
                    AllowedOutcome::Dense
                } else {
                    AllowedOutcome::Sparse
                }
            }
        }
    }

    fn bytes(&self) -> usize {
        let payload = match self {
            Self::Sparse(ids) => size_of_val(ids.as_ref()),
            Self::Bitset(bits) => size_of_val(bits.as_ref()),
        };
        // Include keys in both containers, the value, and allocation/hash table overhead.
        payload + 2 * size_of::<MaskKey>() + size_of::<Self>() + 64
    }
}

#[derive(Default)]
struct MaskCache {
    entries: HashMap<MaskKey, CachedMask>,
    order: VecDeque<MaskKey>,
    bytes: usize,
}

fn cache() -> &'static Mutex<MaskCache> {
    static CACHE: OnceLock<Mutex<MaskCache>> = OnceLock::new();
    CACHE.get_or_init(Mutex::default)
}

pub(super) fn get(key: MaskKey) -> Option<CachedMask> {
    cache().lock().ok()?.entries.get(&key).cloned()
}

pub(super) fn insert(key: MaskKey, mask: CachedMask) {
    let Ok(mut cache) = cache().lock() else {
        return;
    };
    let bytes = mask.bytes();
    if bytes > BUDGET || cache.entries.contains_key(&key) {
        return;
    }
    while cache.bytes + bytes > BUDGET {
        if let Some(old) = cache.order.pop_front()
            && let Some(value) = cache.entries.remove(&old)
        {
            cache.bytes -= value.bytes();
        }
    }
    cache.bytes += bytes;
    cache.order.push_back(key);
    cache.entries.insert(key, mask);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{ArrayValue, Header, Value};
    use crate::grammar::{VocabByteTrie, compile_gbnf};
    use crate::tokenizer::Tokenizer;

    #[test]
    fn full_pda_key_distinguishes_caller_stacks_and_vocabularies() -> crate::Result<()> {
        let tokens: Vec<String> = ["L", "R", "x", "}", "]", "}}Ċ", "]}Ċ", "<eos>"]
            .map(str::to_string)
            .into();
        let tok = Tokenizer::from_gguf_header(&Header {
            version: 3,
            alignment: 32,
            data_start: 32,
            tensors: Vec::new(),
            metadata: vec![
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Value::Array(ArrayValue::String(tokens)),
                ),
                (
                    "tokenizer.ggml.merges".into(),
                    Value::Array(ArrayValue::String(Vec::new())),
                ),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(7)),
            ],
        })?;
        let trie = VocabByteTrie::build(&tok, &[7], 8)?;
        let another_trie = VocabByteTrie::build(&tok, &[], 8)?;
        assert!(another_trie.id > trie.id);
        let root = compile_gbnf("root ::= \"L\" left | \"R\" right\nleft ::= item \"}\\n\"\nright ::= item \"]}\\n\"\nitem ::= \"x\" tail\ntail ::= \"}\" | \"\"\n")?.start_state()?;
        let left = root.step_bytes(b"Lx")?.unwrap();
        let right = root.step_bytes(b"Rx")?.unwrap();
        let mut ids = Vec::new();
        let mut dense = Vec::new();
        for state in [&left, &right, &left, &right] {
            let mut expected = vec![0; 8];
            state.fill_allowed_mask(&trie, &mut expected)?;
            assert_eq!(
                state.fill_allowed_sparse_or_mask(&trie, 8, &mut ids, &mut dense)?,
                AllowedOutcome::Sparse
            );
            assert_eq!(ids.contains(&5), std::ptr::eq(state, &left));
            assert_eq!(ids.contains(&6), std::ptr::eq(state, &right));
            for (id, &keep) in expected.iter().enumerate().take(8) {
                assert_eq!(ids.contains(&(id as u32)), keep != 0);
            }
        }
        Ok(())
    }

    #[test]
    fn mask_representation_boundary_and_byte_budget() {
        let small: Vec<u32> = (0..512).collect();
        let large: Vec<u32> = (0..513).collect();
        assert!(matches!(
            CachedMask::from_walk(AllowedOutcome::Sparse, &small, &[]),
            Some(CachedMask::Sparse(_))
        ));
        assert!(matches!(
            CachedMask::from_walk(AllowedOutcome::Sparse, &large, &[]),
            Some(CachedMask::Bitset(_))
        ));
        let grammar = next_identity();
        let mask = CachedMask::Bitset(vec![0; BUDGET / 16].into());
        for state in 0..4 {
            insert(
                MaskKey {
                    trie: grammar,
                    grammar,
                    state,
                    vocab_limit: BUDGET * 4,
                },
                mask.clone(),
            );
        }
        let cache = cache().lock().unwrap();
        assert!(cache.bytes <= BUDGET);
        assert!(!cache.entries.contains_key(&MaskKey {
            trie: grammar,
            grammar,
            state: 0,
            vocab_limit: BUDGET * 4
        }));
    }
}
