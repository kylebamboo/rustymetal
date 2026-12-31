//! Strict PTX `.entry` parameter, directive, and statement-level body verification helper
//! module shared via `fast_verify.rs`.

use super::{CorePtxError, PtxToken};
use std::collections::{HashMap, VecDeque};

pub(super) type EntryLayoutBody<'a> = (Vec<(usize, usize)>, &'a [PtxToken]);

fn is_valid_ptx_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    let valid_start = first.is_ascii_alphabetic() || matches!(first, b'_' | b'$' | b'%');
    valid_start
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'%'))
}

fn parse_single_param(param_tokens: &[PtxToken]) -> Result<(usize, usize), CorePtxError> {
    if !matches!(param_tokens.first(), Some(PtxToken::Word(w)) if w == ".param") {
        return Err(CorePtxError::AbiMismatch(format!(
            "expected .param declaration, got {param_tokens:?}"
        )));
    }
    let mut explicit_align: Option<usize> = None;
    let mut ptr_seen = false;
    let mut space_seen = false;
    let mut vec_mult: Option<usize> = None;
    let mut elem_bytes: Option<usize> = None;
    let mut param_name_seen = false;
    let mut array_len: usize = 1;
    let mut array_seen = false;
    let mut j = 1usize;
    while j < param_tokens.len() {
        match &param_tokens[j] {
            PtxToken::Word(w) if w == ".align" => {
                if param_name_seen {
                    return Err(CorePtxError::AbiMismatch(".align after parameter name".into()));
                }
                if explicit_align.is_some() {
                    return Err(CorePtxError::AbiMismatch(
                        "duplicate .align modifier in PTX parameter".into(),
                    ));
                }
                let Some(PtxToken::Word(a_tok)) = param_tokens.get(j + 1) else {
                    return Err(CorePtxError::AbiMismatch("missing .align operand".into()));
                };
                let align = a_tok.parse::<usize>().map_err(|_| {
                    CorePtxError::AbiMismatch(format!("invalid .align value: {a_tok:?}"))
                })?;
                if align == 0 || !align.is_power_of_two() {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "non-power-of-two .align value: {align}"
                    )));
                }
                explicit_align = Some(align);
                j += 2;
            }
            PtxToken::Word(w) if w == ".ptr" => {
                if param_name_seen {
                    return Err(CorePtxError::AbiMismatch(format!("modifier {w:?} after param name")));
                }
                if ptr_seen {
                    return Err(CorePtxError::AbiMismatch("duplicate .ptr modifier in PTX parameter".into()));
                }
                ptr_seen = true;
                j += 1;
            }
            PtxToken::Word(w)
                if matches!(w.as_str(), ".global" | ".shared" | ".const" | ".local") =>
            {
                if param_name_seen {
                    return Err(CorePtxError::AbiMismatch(format!("modifier {w:?} after param name")));
                }
                if space_seen {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "duplicate state-space modifier {w:?} in PTX parameter"
                    )));
                }
                space_seen = true;
                j += 1;
            }
            PtxToken::Word(w) if w == ".v2" || w == ".v4" => {
                if param_name_seen {
                    return Err(CorePtxError::AbiMismatch(format!("vector {w:?} after param name")));
                }
                if vec_mult.is_some() {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "duplicate vector modifier {w:?} in PTX parameter"
                    )));
                }
                vec_mult = Some(if w == ".v2" { 2 } else { 4 });
                j += 1;
            }
            PtxToken::Word(w) if w.starts_with('.') => {
                if param_name_seen {
                    return Err(CorePtxError::AbiMismatch(format!("type {w:?} after param name")));
                }
                if elem_bytes.is_some() {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "duplicate storage type {w:?} in PTX parameter"
                    )));
                }
                match w.as_str() {
                    ".u8" | ".s8" | ".b8" => elem_bytes = Some(1),
                    ".u16" | ".s16" | ".b16" | ".f16" => elem_bytes = Some(2),
                    ".u32" | ".s32" | ".b32" | ".f32" => elem_bytes = Some(4),
                    ".u64" | ".s64" | ".b64" | ".f64" => elem_bytes = Some(8),
                    _ => {
                        return Err(CorePtxError::AbiMismatch(format!(
                            "unrecognized PTX parameter modifier/type: {w:?}"
                        )));
                    }
                }
                j += 1;
            }
            PtxToken::Word(w) if is_valid_ptx_ident(w) => {
                if param_name_seen {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "unexpected extra token {w:?} in PTX parameter declaration"
                    )));
                }
                param_name_seen = true;
                j += 1;
            }
            PtxToken::LBracket => {
                if !param_name_seen || array_seen {
                    return Err(CorePtxError::AbiMismatch("misplaced PTX array bound".into()));
                }
                let (Some(PtxToken::Word(len_tok)), Some(PtxToken::RBracket)) =
                    (param_tokens.get(j + 1), param_tokens.get(j + 2))
                else {
                    return Err(CorePtxError::AbiMismatch("malformed PTX array parameter".into()));
                };
                array_len = len_tok.parse::<usize>().map_err(|_| {
                    CorePtxError::AbiMismatch(format!("invalid array length: {len_tok:?}"))
                })?;
                if array_len == 0 {
                    return Err(CorePtxError::AbiMismatch("zero-length PTX array param".into()));
                }
                array_seen = true;
                j += 3;
            }
            other => {
                return Err(CorePtxError::AbiMismatch(format!(
                    "unexpected token {other:?} in PTX parameter declaration"
                )));
            }
        }
    }
    if !param_name_seen {
        return Err(CorePtxError::AbiMismatch(
            "PTX .param declaration missing parameter identifier name".into(),
        ));
    }
    let scalar = elem_bytes
        .ok_or_else(|| CorePtxError::AbiMismatch("cannot determine PTX param element width".into()))?;
    let unit = scalar
        .checked_mul(vec_mult.unwrap_or(1))
        .ok_or_else(|| CorePtxError::AbiMismatch("PTX vector parameter overflow".into()))?;
    let size = unit
        .checked_mul(array_len)
        .ok_or_else(|| CorePtxError::AbiMismatch("PTX array parameter size overflow".into()))?;
    let align = explicit_align.unwrap_or(unit);
    Ok((align, size))
}

fn parse_pos_int_list(
    tokens: &[PtxToken],
    cur: &mut usize,
    max_count: usize,
    dir: &str,
) -> Result<Vec<u32>, CorePtxError> {
    let mut vals = Vec::new();
    loop {
        let Some(PtxToken::Word(tok)) = tokens.get(*cur) else {
            return Err(CorePtxError::AbiMismatch(format!("missing integer operand for {dir}")));
        };
        let v = tok.parse::<u32>().map_err(|_| {
            CorePtxError::AbiMismatch(format!("invalid integer operand {tok:?} for {dir}"))
        })?;
        if v == 0 {
            return Err(CorePtxError::AbiMismatch(format!("zero operand for {dir}")));
        }
        vals.push(v);
        *cur += 1;
        if matches!(tokens.get(*cur), Some(PtxToken::Comma)) {
            if vals.len() >= max_count {
                return Err(CorePtxError::AbiMismatch(format!("too many operands for {dir}")));
            }
            *cur += 1;
        } else {
            break;
        }
    }
    Ok(vals)
}

/// Strictly parse entry performance-tuning directives between `)` and `{`/`;`, rejecting
/// `.reqnctapercluster` outside `cluster=1`, cluster directives, and any stray declaration.
fn parse_entry_directives(
    tokens: &[PtxToken],
    cur: &mut usize,
    entry: &str,
) -> Result<(), CorePtxError> {
    while *cur < tokens.len() && !matches!(tokens[*cur], PtxToken::LBrace | PtxToken::Semi) {
        let PtxToken::Word(dir) = &tokens[*cur] else {
            return Err(CorePtxError::AbiMismatch(format!(
                "unexpected token {:?} between {entry} parameter list and body",
                tokens[*cur]
            )));
        };
        *cur += 1;
        match dir.as_str() {
            ".maxntid" | ".reqntid" => {
                let _ = parse_pos_int_list(tokens, cur, 3, dir)?;
            }
            ".minnctapersm" | ".maxnreg" => {
                let _ = parse_pos_int_list(tokens, cur, 1, dir)?;
            }
            ".reqnctapercluster" => {
                let dims = parse_pos_int_list(tokens, cur, 3, dir)?;
                if dims.iter().any(|&d| d != 1) {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "entry {entry} .reqnctapercluster {dims:?} violates single-CTA cluster=1 contract"
                    )));
                }
            }
            ".explicitcluster" | ".blocksareclusters" | ".maxclusterrank" => {
                return Err(CorePtxError::AbiMismatch(format!(
                    "entry {entry} contains forbidden cluster directive {dir}"
                )));
            }
            _ => {
                return Err(CorePtxError::AbiMismatch(format!(
                    "unexpected directive/token {dir:?} before body of .entry {entry}"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn parse_entry_layout_and_body<'a>(
    tokens: &'a [PtxToken],
    expected_entry: &str,
) -> Result<EntryLayoutBody<'a>, CorePtxError> {
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut found: Option<EntryLayoutBody<'a>> = None;

    while i < tokens.len() {
        match &tokens[i] {
            PtxToken::LBrace => {
                depth += 1;
                i += 1;
            }
            PtxToken::RBrace => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            PtxToken::Word(w) if depth == 0 && w == ".entry" => {
                let Some(PtxToken::Word(name)) = tokens.get(i + 1) else {
                    return Err(CorePtxError::AbiMismatch("malformed .entry declaration".into()));
                };
                if name != expected_entry {
                    i += 2;
                    continue;
                }
                if !matches!(tokens.get(i + 2), Some(PtxToken::LParen)) {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "entry {expected_entry} missing '(' parameter list"
                    )));
                }
                let mut cur = i + 3;
                let mut layout = Vec::new();
                let mut running_offset = 0usize;
                if !matches!(tokens.get(cur), Some(PtxToken::RParen)) {
                    loop {
                        let p_start = cur;
                        while cur < tokens.len()
                            && !matches!(tokens[cur], PtxToken::Comma | PtxToken::RParen)
                        {
                            cur += 1;
                        }
                        if cur == p_start {
                            return Err(CorePtxError::AbiMismatch(format!(
                                "empty or dangling comma in {expected_entry} parameter list"
                            )));
                        }
                        let (align, size) = parse_single_param(&tokens[p_start..cur])?;
                        let offset = running_offset
                            .checked_next_multiple_of(align)
                            .ok_or_else(|| {
                                CorePtxError::AbiMismatch("PTX param offset overflow".into())
                            })?;
                        running_offset = offset.checked_add(size).ok_or_else(|| {
                            CorePtxError::AbiMismatch("PTX param end offset overflow".into())
                        })?;
                        layout.push((offset, size));
                        match tokens.get(cur) {
                            Some(PtxToken::Comma) => cur += 1,
                            Some(PtxToken::RParen) => break,
                            _ => {
                                return Err(CorePtxError::AbiMismatch(format!(
                                    "entry {expected_entry} has unterminated parameter list"
                                )));
                            }
                        }
                    }
                }
                cur += 1;
                parse_entry_directives(tokens, &mut cur, expected_entry)?;
                if matches!(tokens.get(cur), Some(PtxToken::Semi)) {
                    i = cur + 1;
                    continue;
                }
                if !matches!(tokens.get(cur), Some(PtxToken::LBrace)) {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "entry {expected_entry} missing '{{' body"
                    )));
                }
                let body_start = cur + 1;
                let mut body_depth = 1usize;
                let mut body_cur = body_start;
                while body_cur < tokens.len() && body_depth > 0 {
                    match tokens[body_cur] {
                        PtxToken::LBrace => body_depth += 1,
                        PtxToken::RBrace => body_depth -= 1,
                        _ => {}
                    }
                    body_cur += 1;
                }
                if body_depth != 0 {
                    return Err(CorePtxError::Malformed(format!(
                        "unterminated body for .entry {expected_entry}"
                    )));
                }
                let body_slice = &tokens[body_start..body_cur - 1];
                if found.is_some() {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "duplicate .entry definition for {expected_entry}"
                    )));
                }
                found = Some((layout, body_slice));
                i = body_cur;
            }
            _ => i += 1,
        }
    }

    found.ok_or_else(|| CorePtxError::AbiMismatch(format!("missing .entry {expected_entry}")))
}

enum BodyItem<'a> {
    Label(&'a str),
    Stmt(&'a [PtxToken]),
}

fn flatten_ptx_body<'a>(
    tokens: &'a [PtxToken],
    entry_symbol: &str,
    out: &mut Vec<BodyItem<'a>>,
) -> Result<(), CorePtxError> {
    let mut i = 0usize;
    while i < tokens.len() {
        if let PtxToken::Word(w) = &tokens[i]
            && let Some(label) = w.strip_suffix(':')
            && !label.is_empty()
        {
            out.push(BodyItem::Label(label));
            i += 1;
            continue;
        }
        if matches!(tokens[i], PtxToken::LBrace) {
            let start = i + 1;
            let mut depth = 1usize;
            let mut j = start;
            while j < tokens.len() && depth > 0 {
                match tokens[j] {
                    PtxToken::LBrace => depth += 1,
                    PtxToken::RBrace => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            if depth != 0 {
                return Err(CorePtxError::Malformed("unclosed nested '{' in PTX body".into()));
            }
            flatten_ptx_body(&tokens[start..j - 1], entry_symbol, out)?;
            i = j;
            continue;
        }
        if matches!(tokens[i], PtxToken::RBrace) {
            return Err(CorePtxError::Malformed("unmatched '}' in PTX body".into()));
        }
        if matches!(tokens[i], PtxToken::Semi) {
            i += 1;
            continue;
        }
        let stmt_start = i;
        let mut brace_depth = 0usize;
        while i < tokens.len() {
            match tokens[i] {
                PtxToken::LBrace => brace_depth += 1,
                PtxToken::RBrace => {
                    brace_depth = brace_depth.checked_sub(1).ok_or_else(|| {
                        CorePtxError::Malformed("unmatched '}' inside PTX statement".into())
                    })?;
                }
                PtxToken::Semi if brace_depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        if !matches!(tokens.get(i), Some(PtxToken::Semi)) {
            return Err(CorePtxError::Malformed(format!(
                "unterminated PTX statement in .entry {entry_symbol}"
            )));
        }
        let stmt = &tokens[stmt_start..i];
        i += 1;
        if !stmt.is_empty() {
            out.push(BodyItem::Stmt(stmt));
        }
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BlockAction {
    UnpredProxyFence,
    SharedStore,
    TargetMma,
}

enum StmtTerm<'a> {
    None,
    UncondRet,
    UncondBra(&'a str),
    CondBra(&'a str),
}

#[derive(Default)]
struct PtxBasicBlock<'a> {
    has_stmts: bool,
    actions: Vec<BlockAction>,
    fallthrough: Option<usize>,
    branch_label: Option<&'a str>,
}

fn classify_ptx_stmt<'a>(
    stmt: &'a [PtxToken],
    target_suffix: &str,
    entry_symbol: &str,
) -> Result<(Option<BlockAction>, StmtTerm<'a>), CorePtxError> {
    for tok in stmt {
        if let PtxToken::Word(w) = tok {
            let lower = w.to_ascii_lowercase();
            for forbidden in [
                "multicast",
                "cta_group::2",
                "cluster.sync",
                "barrier.cluster",
                "reqnctapercluster",
            ] {
                if lower.contains(forbidden) {
                    return Err(CorePtxError::AbiMismatch(format!(
                        "entry {entry_symbol} contains forbidden cluster/multicast token `{w}`"
                    )));
                }
            }
        }
    }
    let (is_predicated, op_idx) = match &stmt[0] {
        PtxToken::Word(w) if w.starts_with('@') => (true, 1usize),
        _ => (false, 0usize),
    };
    let Some(PtxToken::Word(op_raw)) = stmt.get(op_idx) else {
        return Ok((None, StmtTerm::None));
    };
    let op = op_raw.to_ascii_lowercase();
    let operands = &stmt[op_idx + 1..];

    match target_suffix {
        "sm_90a" if op.starts_with("tcgen05.") => {
            return Err(CorePtxError::AbiMismatch(format!(
                "sm_90a entry {entry_symbol} contains forbidden tcgen05 token `{op_raw}`"
            )));
        }
        "sm_100a" if op.starts_with("wgmma.") => {
            return Err(CorePtxError::AbiMismatch(format!(
                "sm_100a entry {entry_symbol} contains forbidden wgmma token `{op_raw}`"
            )));
        }
        "sm_120a" if op.starts_with("wgmma.") || op.starts_with("tcgen05.") => {
            return Err(CorePtxError::AbiMismatch(format!(
                "sm_120a entry {entry_symbol} contains forbidden cross-target token `{op_raw}`"
            )));
        }
        _ => {}
    }

    if op == "brx" || op.starts_with("brx.") {
        return Err(CorePtxError::AbiMismatch(format!(
            "entry {entry_symbol} contains unresolvable indirect branch `{op_raw}`"
        )));
    }
    if op == "bra" || op.starts_with("bra.") {
        let [PtxToken::Word(target_label)] = operands else {
            return Err(CorePtxError::AbiMismatch(format!(
                "entry {entry_symbol} has unresolvable branch operands for `{op_raw}`"
            )));
        };
        let term = if is_predicated {
            StmtTerm::CondBra(target_label.as_str())
        } else {
            StmtTerm::UncondBra(target_label.as_str())
        };
        return Ok((None, term));
    }
    if !is_predicated && (op == "ret" || op.starts_with("ret.") || op == "exit") {
        return Ok((None, StmtTerm::UncondRet));
    }

    if !is_predicated && op == "fence.proxy.async.shared::cta" && operands.is_empty() {
        return Ok((Some(BlockAction::UnpredProxyFence), StmtTerm::None));
    }

    // Any generic shared-memory or generic-space store (including predicated writes) invalidates
    // prior async-proxy ordering until a subsequent unpredicated `fence.proxy.async.shared::cta;`.
    let is_generic_shared_store = op.starts_with("st.")
        && !op.starts_with("st.async")
        && !op.contains(".global")
        && !op.contains(".local")
        && !op.contains(".param");
    if is_generic_shared_store {
        return Ok((Some(BlockAction::SharedStore), StmtTerm::None));
    }

    let has_brace_operands = operands.contains(&PtxToken::LBrace)
        && operands.contains(&PtxToken::RBrace)
        && operands.contains(&PtxToken::Comma);
    let has_bracket_operands = operands.contains(&PtxToken::LBracket)
        && operands.contains(&PtxToken::RBracket)
        && operands.contains(&PtxToken::Comma);
    let is_mma = match target_suffix {
        "sm_90a" => {
            (op == "wgmma.mma_async" || op.starts_with("wgmma.mma_async.")) && has_brace_operands
        }
        "sm_100a" => op.starts_with("tcgen05.mma.cta_group::1.") && has_bracket_operands,
        "sm_120a" => op.starts_with("mma.sync.") && has_brace_operands,
        _ => {
            return Err(CorePtxError::Malformed(format!(
                "unsupported Fast target suffix: {target_suffix:?}"
            )));
        }
    };
    let action = if is_mma { Some(BlockAction::TargetMma) } else { None };
    Ok((action, StmtTerm::None))
}

pub(super) fn verify_ptx_entry_body(
    target_suffix: &str,
    entry_symbol: &str,
    body_tokens: &[PtxToken],
    require_async_proxy_fence: bool,
) -> Result<(), CorePtxError> {
    let mut items = Vec::new();
    flatten_ptx_body(body_tokens, entry_symbol, &mut items)?;

    let mut blocks: Vec<PtxBasicBlock<'_>> = vec![PtxBasicBlock::default()];
    let mut label_to_block: HashMap<&str, usize> = HashMap::new();
    let mut cur = 0usize;
    let mut open_fallthrough = true;

    for item in items {
        match item {
            BodyItem::Label(name) => {
                if blocks[cur].has_stmts || !open_fallthrough {
                    let next = blocks.len();
                    if open_fallthrough {
                        blocks[cur].fallthrough = Some(next);
                    }
                    blocks.push(PtxBasicBlock::default());
                    cur = next;
                    open_fallthrough = true;
                }
                if label_to_block.insert(name, cur).is_some() {
                    return Err(CorePtxError::Malformed(format!(
                        "duplicate PTX label {name:?} in .entry {entry_symbol}"
                    )));
                }
            }
            BodyItem::Stmt(stmt) => {
                if !open_fallthrough {
                    let next = blocks.len();
                    blocks.push(PtxBasicBlock::default());
                    cur = next;
                    open_fallthrough = true;
                }
                let (action, term) = classify_ptx_stmt(stmt, target_suffix, entry_symbol)?;
                blocks[cur].has_stmts = true;
                if let Some(act) = action {
                    blocks[cur].actions.push(act);
                }
                match term {
                    StmtTerm::None => {}
                    StmtTerm::UncondRet => {
                        open_fallthrough = false;
                    }
                    StmtTerm::UncondBra(lbl) => {
                        blocks[cur].branch_label = Some(lbl);
                        open_fallthrough = false;
                    }
                    StmtTerm::CondBra(lbl) => {
                        blocks[cur].branch_label = Some(lbl);
                        let next = blocks.len();
                        blocks[cur].fallthrough = Some(next);
                        blocks.push(PtxBasicBlock::default());
                        cur = next;
                        open_fallthrough = true;
                    }
                }
            }
        }
    }

    // Resolve all branch targets strictly (fail closed on undefined labels).
    let mut branch_targets: Vec<Option<usize>> = vec![None; blocks.len()];
    for (idx, blk) in blocks.iter().enumerate() {
        if let Some(lbl) = blk.branch_label {
            let Some(&dst) = label_to_block.get(lbl) else {
                return Err(CorePtxError::AbiMismatch(format!(
                    "entry {entry_symbol} branches to undefined label {lbl:?}"
                )));
            };
            branch_targets[idx] = Some(dst);
        }
    }

    // 2-state forward reachability over (block_id, fenced) from (0, false).
    let need_fence = require_async_proxy_fence && matches!(target_suffix, "sm_90a" | "sm_100a");
    let mut visited = vec![[false; 2]; blocks.len()];
    let mut queue: VecDeque<(usize, bool)> = VecDeque::new();
    visited[0][0] = true;
    queue.push_back((0, false));
    let mut any_reachable_mma = false;

    while let Some((b_idx, mut fenced)) = queue.pop_front() {
        for &act in &blocks[b_idx].actions {
            match act {
                BlockAction::UnpredProxyFence => fenced = true,
                BlockAction::SharedStore => fenced = false,
                BlockAction::TargetMma => {
                    if need_fence && !fenced {
                        return Err(CorePtxError::AbiMismatch(format!(
                            "entry {entry_symbol} has reachable {target_suffix} async MMA not dominated by unpredicated fence.proxy.async.shared::cta after shared-memory writes"
                        )));
                    }
                    any_reachable_mma = true;
                }
            }
        }
        for next_opt in [blocks[b_idx].fallthrough, branch_targets[b_idx]] {
            if let Some(next) = next_opt
                && !visited[next][usize::from(fenced)]
            {
                visited[next][usize::from(fenced)] = true;
                queue.push_back((next, fenced));
            }
        }
    }

    if !any_reachable_mma {
        return Err(CorePtxError::AbiMismatch(format!(
            "entry {entry_symbol} missing reachable {target_suffix} MMA instruction statement"
        )));
    }
    Ok(())
}
