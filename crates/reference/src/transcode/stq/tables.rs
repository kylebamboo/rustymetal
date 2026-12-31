//! Sushi STQ five-table codebook registry, window rules, and stamp reconciliation.
//!
//! Pinned to `beamivalice/sushi` commit `0a692570748786dbfa4b176230b47bda1916ab97` (MIT),
//! `src/trellis_spec.zig` and `src/bento/codecs/stq_tensor.zig`. Contract: `docs/FP_CONTRACT_STQ.md`.

mod data;

use crate::transcode::TranscodeError;
use data::{
    PAIR1_V2_ROWS, PAIR1_W16_V1_ROWS, PAIR1_W18_V3_ROWS, SPEC1_W15_ROWS, SPEC1_W16_ROWS,
};

/// Minimum admitted even halfword count per `16 × 16` STQ subtile (`1.0 bpw`).
pub const STQ_MIN_N: u8 = 16;
/// Maximum admitted even halfword count per `16 × 16` STQ subtile (`8.0 bpw`).
pub const STQ_MAX_N: u8 = 128;
/// Binary16 bit pattern for the hash-mask rescale constant `4096.0f16` (`2^12`).
pub const STQ_HASH_MASK_SCALE_F16: u16 = 0x6c00;
/// Mixed `16+18` window split point: `n < 48 -> W16`, `n >= 48 -> W18`.
pub const STQ_MIXED_W18_MIN_N: u8 = 48;

/// Admitted STQ codebook family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqCodebook {
    Spec1,
    Pair1,
}

impl StqCodebook {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Spec1 => "spec1",
            Self::Pair1 => "pair1",
        }
    }
}

/// Admitted STQ named codebook table (`docs/FP_CONTRACT_STQ.md` §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqTable {
    Spec1W15,
    Spec1W16,
    Pair1W16V1,
    Pair1W18V3,
    Pair1V2,
}

impl StqTable {
    /// All five admitted STQ codebook tables in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Spec1W15,
        Self::Spec1W16,
        Self::Pair1W16V1,
        Self::Pair1W18V3,
        Self::Pair1V2,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Spec1W15 => "spec1-w15",
            Self::Spec1W16 => "spec1-w16",
            Self::Pair1W16V1 => "pair1-w16-v1",
            Self::Pair1W18V3 => "pair1-w18-v3",
            Self::Pair1V2 => "pair1-v2",
        }
    }

    pub const fn codebook(self) -> StqCodebook {
        match self {
            Self::Spec1W15 | Self::Spec1W16 => StqCodebook::Spec1,
            Self::Pair1W16V1 | Self::Pair1W18V3 | Self::Pair1V2 => StqCodebook::Pair1,
        }
    }

    /// Pinned first 8 lowercase hex characters of SHA-256 over canonical table rows.
    pub const fn digest(self) -> &'static str {
        match self {
            Self::Spec1W15 => "37f72431",
            Self::Spec1W16 => "a8acacfc",
            Self::Pair1W16V1 => "c089b4eb",
            Self::Pair1W18V3 => "9ed5fd49",
            Self::Pair1V2 => "8ce0c41f",
        }
    }

    /// Lowest even halfword count `n` present in this table.
    pub const fn n_lo(self) -> u8 {
        match self {
            Self::Spec1W15 | Self::Spec1W16 | Self::Pair1V2 => 16,
            Self::Pair1W16V1 => 24,
            Self::Pair1W18V3 => 32,
        }
    }

    /// Highest even halfword count `n` present in this table.
    pub const fn n_hi(self) -> u8 {
        match self {
            Self::Spec1W15 | Self::Spec1W16 => 128,
            Self::Pair1W16V1 => 64,
            Self::Pair1W18V3 | Self::Pair1V2 => 80,
        }
    }

    /// Number of even-`n` rows in this table.
    pub const fn row_count(self) -> usize {
        ((self.n_hi() - self.n_lo()) / 2 + 1) as usize
    }

    /// Number of canonical `u32` fields serialized per row for digest computation (`2` or `4`).
    pub const fn field_count(self) -> usize {
        match self.codebook() {
            StqCodebook::Spec1 => 2,
            StqCodebook::Pair1 => 4,
        }
    }

    /// Canonical `[c0, c1, c2, c3]` row fields for even `n` (only first `field_count()` used).
    pub const fn row_fields(self, n: u8) -> Option<[u32; 4]> {
        if (n & 1) != 0 || n < self.n_lo() || n > self.n_hi() {
            return None;
        }
        let idx = ((n - self.n_lo()) / 2) as usize;
        match self {
            Self::Spec1W15 => {
                let r = SPEC1_W15_ROWS[idx];
                Some([r.mult, r.mask, 0, 0])
            }
            Self::Spec1W16 => {
                let r = SPEC1_W16_ROWS[idx];
                Some([r.mult, r.mask, 0, 0])
            }
            Self::Pair1W16V1 => {
                let r = PAIR1_W16_V1_ROWS[idx];
                Some([r.mult, r.rot as u32, r.mask0, r.mask1])
            }
            Self::Pair1W18V3 => {
                let r = PAIR1_W18_V3_ROWS[idx];
                Some([r.mult, r.rot as u32, r.mask0, r.mask1])
            }
            Self::Pair1V2 => {
                let r = PAIR1_V2_ROWS[idx];
                Some([r.mult, r.rot as u32, r.mask0, r.mask1])
            }
        }
    }
}

/// Enclosing format scope governing `pair1-v2` admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqScope {
    Pack,
    Standalone,
}

/// Declared STQ codeword window specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqWindow {
    W15,
    W16,
    W18,
    W16_18,
}

impl StqWindow {
    pub const fn text(self) -> &'static str {
        match self {
            Self::W15 => "15",
            Self::W16 => "16",
            Self::W18 => "18",
            Self::W16_18 => "16+18",
        }
    }
}

/// Effective single codeword bit-width for one decoded tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectiveWindow {
    W15,
    W16,
    W18,
}

impl EffectiveWindow {
    pub const fn bits(self) -> u8 {
        match self {
            Self::W15 => 15,
            Self::W16 => 16,
            Self::W18 => 18,
        }
    }

    pub const fn mask(self) -> u32 {
        match self {
            Self::W15 => 0x7fff,
            Self::W16 => 0xffff,
            Self::W18 => 0x3_ffff,
        }
    }
}

/// One `SPEC1` hash-mask row `(mult, mask)` (scale is fixed at `4096.0f16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec1Row {
    pub mult: u32,
    pub mask: u32,
}

/// One `PAIR1` pair-codec row `(mult, rot, mask0, mask1)` (scale is fixed at `4096.0f16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair1Row {
    pub mult: u32,
    pub rot: u8,
    pub mask0: u32,
    pub mask1: u32,
}

/// Selected table row for codeword decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqCodebookRow {
    Spec1(Spec1Row),
    Pair1(Pair1Row),
}

/// Metadata stamp supplied for either a tensor or its enclosing shard/pack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StqStamp<'a> {
    pub codebook: Option<&'a str>,
    pub table: Option<&'a str>,
    pub digest: Option<&'a str>,
    pub window: Option<&'a str>,
    /// Explicitly refuse any unfolded / separate `g_scale` request.
    pub has_separate_global_scale: bool,
}

/// Fully validated STQ codebook identity, effective window, and pinned row constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedStqCodebook {
    pub codebook: StqCodebook,
    pub table: StqTable,
    pub declared_window: StqWindow,
    pub effective_window: EffectiveWindow,
    pub row: StqCodebookRow,
}

/// Validate even halfword count `n in 16..=128` at the layout boundary before any shift/mask math.
pub fn validate_n_halfwords(n_halfwords: u8) -> Result<u8, TranscodeError> {
    if (n_halfwords & 1) != 0 || !(STQ_MIN_N..=STQ_MAX_N).contains(&n_halfwords) {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ halfword count n={n_halfwords} must be even and in {STQ_MIN_N}..={STQ_MAX_N}"
        )));
    }
    Ok(n_halfwords)
}

fn parse_family(name: &str, allow_mixed: bool) -> Result<Option<StqCodebook>, TranscodeError> {
    match name {
        "spec1" => Ok(Some(StqCodebook::Spec1)),
        "pair1" => Ok(Some(StqCodebook::Pair1)),
        "mixed" if allow_mixed => Ok(None),
        _ => Err(TranscodeError::unsupported_stq_codebook(format!(
            "unsupported STQ codebook family `{name}`"
        ))),
    }
}

fn parse_table_name(name: &str) -> Result<StqTable, TranscodeError> {
    match name {
        "spec1-w15" => Ok(StqTable::Spec1W15),
        "spec1-w16" => Ok(StqTable::Spec1W16),
        "pair1-w16-v1" => Ok(StqTable::Pair1W16V1),
        "pair1-w18-v3" => Ok(StqTable::Pair1W18V3),
        "pair1-v2" => Ok(StqTable::Pair1V2),
        _ => Err(TranscodeError::unsupported_stq_codebook(format!(
            "unsupported or retired STQ codebook table `{name}`"
        ))),
    }
}

fn parse_window(name: &str) -> Result<StqWindow, TranscodeError> {
    match name {
        "15" => Ok(StqWindow::W15),
        "16" => Ok(StqWindow::W16),
        "18" => Ok(StqWindow::W18),
        "16+18" => Ok(StqWindow::W16_18),
        _ => Err(TranscodeError::unsupported_stq_codebook(format!(
            "unsupported STQ window `{name}`"
        ))),
    }
}

/// Select the pinned codebook row and effective window for an already-identified table.
pub fn select_row(
    table: StqTable,
    scope: StqScope,
    window: StqWindow,
    n_halfwords: u8,
) -> Result<(EffectiveWindow, StqCodebookRow), TranscodeError> {
    let n = validate_n_halfwords(n_halfwords)?;
    let eff = match table {
        StqTable::Spec1W15 => match window {
            StqWindow::W15 => EffectiveWindow::W15,
            _ => {
                return Err(TranscodeError::unsupported_stq_codebook(format!(
                    "spec1-w15 requires window 15, got {}",
                    window.text()
                )));
            }
        },
        StqTable::Spec1W16 => match window {
            StqWindow::W16 => EffectiveWindow::W16,
            _ => {
                return Err(TranscodeError::unsupported_stq_codebook(format!(
                    "spec1-w16 requires window 16, got {}",
                    window.text()
                )));
            }
        },
        StqTable::Pair1W16V1 => match window {
            StqWindow::W16 => EffectiveWindow::W16,
            _ => {
                return Err(TranscodeError::unsupported_stq_codebook(format!(
                    "pair1-w16-v1 admits window 16 only in Slice 1, got {}",
                    window.text()
                )));
            }
        },
        StqTable::Pair1W18V3 => match window {
            StqWindow::W18 => EffectiveWindow::W18,
            _ => {
                return Err(TranscodeError::unsupported_stq_codebook(format!(
                    "pair1-w18-v3 requires window 18, got {}",
                    window.text()
                )));
            }
        },
        StqTable::Pair1V2 => {
            if scope != StqScope::Standalone {
                return Err(TranscodeError::unsupported_stq_codebook(
                    "pair1-v2 is admitted in standalone scope only",
                ));
            }
            match window {
                StqWindow::W16 if n <= 46 => EffectiveWindow::W16,
                StqWindow::W18 if n >= 44 => EffectiveWindow::W18,
                StqWindow::W16_18 => {
                    if n < STQ_MIXED_W18_MIN_N {
                        EffectiveWindow::W16
                    } else {
                        EffectiveWindow::W18
                    }
                }
                _ => {
                    return Err(TranscodeError::unsupported_stq_codebook(format!(
                        "pair1-v2 does not admit window {} at n={n}",
                        window.text()
                    )));
                }
            }
        }
    };

    if n < table.n_lo() || n > table.n_hi() {
        return Err(TranscodeError::unsupported_stq_codebook(format!(
            "table {} has no row for n={n}",
            table.name()
        )));
    }
    let idx = ((n - table.n_lo()) / 2) as usize;
    let row = match table {
        StqTable::Spec1W15 => StqCodebookRow::Spec1(SPEC1_W15_ROWS[idx]),
        StqTable::Spec1W16 => StqCodebookRow::Spec1(SPEC1_W16_ROWS[idx]),
        StqTable::Pair1W16V1 => StqCodebookRow::Pair1(PAIR1_W16_V1_ROWS[idx]),
        StqTable::Pair1W18V3 => StqCodebookRow::Pair1(PAIR1_W18_V3_ROWS[idx]),
        StqTable::Pair1V2 => StqCodebookRow::Pair1(PAIR1_V2_ROWS[idx]),
    };
    Ok((eff, row))
}

fn check_pack_v3_stamp_side(
    table: StqTable,
    stamp_table: Option<&str>,
    stamp_digest: Option<&str>,
    side: &str,
) -> Result<(), TranscodeError> {
    let is_v3 = table == StqTable::Pair1W18V3;
    let named = stamp_table == Some(StqTable::Pair1W18V3.name());
    let stamped = stamp_digest == Some(StqTable::Pair1W18V3.digest());
    if named != is_v3 || stamped != is_v3 {
        return Err(TranscodeError::stq_codebook_table_mismatch(format!(
            "pair1-w18-v3 requires bidirectional table name and digest match on {side}"
        )));
    }
    Ok(())
}

/// Bidirectional pack-shard stamp guard for `pair1-w18-v3` (mirrors Sushi `Decode.checkShardTable`).
pub fn check_pack_shard_v3_stamp(
    table: StqTable,
    shard_table: Option<&str>,
    shard_digest: Option<&str>,
) -> Result<(), TranscodeError> {
    check_pack_v3_stamp_side(table, shard_table, shard_digest, "shard")
}

/// Reconcile tensor and enclosing stamps against the strict five-table STQ admission policy.
pub fn resolve_stq_codebook(
    scope: StqScope,
    n_halfwords: u8,
    tensor: StqStamp<'_>,
    enclosing: StqStamp<'_>,
) -> Result<ResolvedStqCodebook, TranscodeError> {
    if tensor.has_separate_global_scale || enclosing.has_separate_global_scale {
        return Err(TranscodeError::unsupported_separate_stq_global_scale(
            "STQ folds 1/g into suh; separate global scale is unsupported",
        ));
    }
    let n = validate_n_halfwords(n_halfwords)?;

    let t_cb = match tensor.codebook {
        Some(name) => parse_family(name, false)?,
        None => None,
    };
    let e_cb = match enclosing.codebook {
        Some(name) => parse_family(name, true)?,
        None => None,
    };
    if let (Some(a), Some(b)) = (t_cb, e_cb)
        && a != b
    {
        return Err(TranscodeError::stq_codebook_table_mismatch(format!(
            "conflicting tensor codebook `{}` and enclosing codebook `{}`",
            a.name(),
            b.name()
        )));
    }
    let codebook = t_cb.or(e_cb).ok_or_else(|| {
        TranscodeError::unsupported_stq_codebook("missing STQ codebook family stamp")
    })?;

    let t_table = tensor.table.map(parse_table_name).transpose()?;
    let e_table = enclosing.table.map(parse_table_name).transpose()?;
    if let (Some(a), Some(b)) = (t_table, e_table)
        && a != b
    {
        return Err(TranscodeError::stq_codebook_table_mismatch(format!(
            "conflicting tensor table `{}` and enclosing table `{}`",
            a.name(),
            b.name()
        )));
    }
    let explicit_table = t_table.or(e_table);

    if let (Some(d0), Some(d1)) = (tensor.digest, enclosing.digest)
        && d0 != d1
    {
        return Err(TranscodeError::stq_codebook_table_mismatch(format!(
            "conflicting tensor digest `{d0}` and enclosing digest `{d1}`"
        )));
    }

    // Reverse check: a v3 or v2 digest anywhere requires the matching explicit table identity.
    for d in [tensor.digest, enclosing.digest].into_iter().flatten() {
        if d == StqTable::Pair1W18V3.digest() && explicit_table != Some(StqTable::Pair1W18V3) {
            return Err(TranscodeError::stq_codebook_table_mismatch(
                "pair1-w18-v3 digest supplied with absent or mismatched table name",
            ));
        }
        if d == StqTable::Pair1V2.digest() && explicit_table != Some(StqTable::Pair1V2) {
            return Err(TranscodeError::stq_codebook_table_mismatch(
                "pair1-v2 digest supplied with absent or mismatched table name",
            ));
        }
    }

    let table = match explicit_table {
        Some(t) => {
            if t.codebook() != codebook {
                return Err(TranscodeError::stq_codebook_table_mismatch(format!(
                    "table `{}` does not belong to codebook `{}`",
                    t.name(),
                    codebook.name()
                )));
            }
            t
        }
        None => match codebook {
            StqCodebook::Spec1 => {
                return Err(TranscodeError::unsupported_stq_codebook(
                    "SPEC1 requires an explicit codebook table name",
                ));
            }
            StqCodebook::Pair1 => StqTable::Pair1W16V1,
        },
    };

    if table == StqTable::Pair1V2 && scope != StqScope::Standalone {
        return Err(TranscodeError::unsupported_stq_codebook(
            "pair1-v2 is admitted in standalone scope only",
        ));
    }

    // In Pack scope, enforce the bidirectional pair1-w18-v3 rule independently on BOTH
    // config/tensor and enclosing shard stamps (preserving Standalone and legacy W16 admission).
    if scope == StqScope::Pack {
        check_pack_v3_stamp_side(table, tensor.table, tensor.digest, "config/tensor")?;
        check_pack_shard_v3_stamp(table, enclosing.table, enclosing.digest)?;
    }

    // Verify every supplied digest and require a digest for mandatory-digest tables (v3, v2).
    let needs_digest = matches!(table, StqTable::Pair1W18V3 | StqTable::Pair1V2);
    if needs_digest && tensor.digest.is_none() && enclosing.digest.is_none() {
        return Err(TranscodeError::stq_codebook_table_mismatch(format!(
            "table `{}` requires pinned codebook digest `{}`",
            table.name(),
            table.digest()
        )));
    }
    for d in [tensor.digest, enclosing.digest].into_iter().flatten() {
        if d != table.digest() {
            return Err(TranscodeError::stq_codebook_table_mismatch(format!(
                "digest `{d}` does not match pinned `{}` for table `{}`",
                table.digest(),
                table.name()
            )));
        }
    }

    let t_win = tensor.window.map(parse_window).transpose()?;
    let e_win = enclosing.window.map(parse_window).transpose()?;
    let declared_window = match (t_win, e_win) {
        (Some(tw), Some(StqWindow::W16_18)) => {
            if table != StqTable::Pair1V2 {
                return Err(TranscodeError::unsupported_stq_codebook(format!(
                    "table `{}` does not admit mixed 16+18 window",
                    table.name()
                )));
            }
            let expected = if n < STQ_MIXED_W18_MIN_N { StqWindow::W16 } else { StqWindow::W18 };
            if tw != StqWindow::W16_18 && tw != expected {
                return Err(TranscodeError::stq_codebook_table_mismatch(format!(
                    "tensor window {} conflicts with enclosing 16+18 split at n={n}",
                    tw.text()
                )));
            }
            tw
        }
        (Some(tw), Some(ew)) if tw != ew => {
            return Err(TranscodeError::stq_codebook_table_mismatch(format!(
                "conflicting tensor window {} and enclosing window {}",
                tw.text(),
                ew.text()
            )));
        }
        (Some(tw), _) => tw,
        (None, Some(ew)) => ew,
        (None, None) => StqWindow::W16,
    };

    let (effective_window, row) = select_row(table, scope, declared_window, n)?;
    Ok(ResolvedStqCodebook { codebook, table, declared_window, effective_window, row })
}
