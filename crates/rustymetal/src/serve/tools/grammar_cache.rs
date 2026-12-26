//! Request-level tool grammar cache, including the activation mode and vocabulary scope.

use super::{ToolChoice, ToolDef, ToolFamily, compile_tool_grammar_with};
use crate::Result;
use crate::grammar::{Grammar, GrammarActivation, pda::WeakGrammar};
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Mutex, OnceLock};

type Compiled = Option<(Grammar, GrammarActivation)>;
type WeakCompiled = Option<(WeakGrammar, GrammarActivation)>;

#[derive(PartialEq, Eq)]
struct Key {
    vocab_hash: u64,
    family: ToolFamily,
    choice: ToolChoice,
    parallel: bool,
    tools: [u8; 32],
}

#[derive(Default)]
struct Cache {
    vocabularies: VecDeque<(u64, u64)>,
    grammars: VecDeque<(Key, WeakCompiled)>,
}

fn vocab_hash(tok: &Tokenizer, cache: &Mutex<Cache>) -> u64 {
    let id = tok.instance_id();
    if let Ok(cache) = cache.lock()
        && let Some((_, hash)) = cache.vocabularies.iter().find(|(known, _)| *known == id)
    {
        return *hash;
    }
    let mut hasher = DefaultHasher::new();
    tok.vocab_size().hash(&mut hasher);
    for id in 0..tok.vocab_size() as u32 {
        tok.id_to_token(id).hash(&mut hasher);
        tok.is_special_token(id).hash(&mut hasher);
    }
    let hash = hasher.finish();
    if let Ok(mut cache) = cache.lock() {
        cache.vocabularies.push_front((id, hash));
        cache.vocabularies.truncate(128);
    }
    hash
}

pub(in crate::serve) fn compile(
    tok: &Tokenizer,
    tools: &[ToolDef],
    choice: &ToolChoice,
    family: ToolFamily,
    parallel: bool,
) -> Result<Compiled> {
    if tools.is_empty() || *choice == ToolChoice::None {
        return Ok(None);
    }
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let cache = CACHE.get_or_init(Mutex::default);
    let mut tool_key = Vec::new();
    for tool in tools {
        let schema = tool.parameters.to_canonical_schema_string(false);
        tool_key.push(u8::from(tool.strict));
        for text in [tool.name.as_str(), schema.as_str()] {
            tool_key.extend_from_slice(&(text.len() as u64).to_le_bytes());
            tool_key.extend_from_slice(text.as_bytes());
        }
    }
    let key = Key {
        vocab_hash: vocab_hash(tok, cache),
        family,
        choice: choice.clone(),
        parallel,
        tools: crate::sha256::sha256(&tool_key),
    };
    if let Ok(mut cache) = cache.lock()
        && let Some(pos) = cache.grammars.iter().position(|(known, _)| *known == key)
        && let Some(entry) = cache.grammars.remove(pos)
    {
        match &entry.1 {
            None => {
                cache.grammars.push_front(entry);
                return Ok(None);
            }
            Some((weak, activation)) => {
                if let Some(grammar) = weak.upgrade() {
                    let activation = activation.clone();
                    cache.grammars.push_front(entry);
                    return Ok(Some((grammar, activation)));
                }
            }
        }
    }
    let compiled = compile_tool_grammar_with(tools, choice, family, parallel)?;
    if let Ok(mut cache) = cache.lock()
        && !cache.grammars.iter().any(|(known, _)| *known == key)
    {
        let weak = compiled
            .as_ref()
            .map(|(grammar, activation)| (grammar.downgrade(), activation.clone()));
        cache.grammars.push_front((key, weak));
        cache.grammars.truncate(crate::grammar::grammar_cache_cap());
    }
    Ok(compiled)
}
