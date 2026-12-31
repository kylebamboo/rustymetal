//! EXL3 codebook selection and immutable `[u16; 65_536]` binary16 LUTs.
//!
//! Pinned to `turboderp-org/exllamav3` commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
//! (`exllamav3/exllamav3_ext/quant/codebook.cuh:69-102`).

use std::sync::OnceLock;

use super::trellis::Rate;
use crate::ops::half::{f16_add_rn, f16_fma_rn};
use crate::transcode::TranscodeError;

const THREEINST_MULT: u32 = 89_226_354;
const THREEINST_ADD: u32 = 64_248_484;
const MCG_MULT: u32 = 0xCBAC_1FED;
const MUL1_MULT: u32 = 0x83DC_D12D;
const TWO_HALF_MASK: u32 = 0x8fff_8fff;
const TWO_HALF_XOR: u32 = 0x3b60_3b60;
const MUL1_BASE_F16: u16 = 0x6400;
const MUL1_SCALE_F16: u16 = 0x1eee;
const MUL1_BIAS_F16: u16 = 0xc931;

/// Supported EXL3 codebooks (`docs/FP_CONTRACT_EXL3.md` §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    /// Default 3-instruction LCG codebook (no marker tensor present).
    ThreeInst,
    /// Multiplicative congruential generator codebook (`.mcg` marker present).
    Mcg,
    /// Irwin-Hall byte-sum FMA codebook (`.mul1` marker present; required for fractional rates).
    Mul1,
}

/// Codebook marker tensors observed on an EXL3 layer prefix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodebookMarkers {
    pub mcg: bool,
    pub mul1: bool,
    pub q4nx: bool,
    pub r4nx: bool,
    pub other_unsupported: bool,
}

/// Select and validate the EXL3 codebook against marker exclusivity and fractional-rate rules.
pub fn try_select_codebook(markers: CodebookMarkers, rate: Rate) -> Result<Codebook, TranscodeError> {
    if markers.q4nx || markers.r4nx || markers.other_unsupported {
        return Err(TranscodeError::unsupported_exl3_codebook(
            "unsupported EXL3 codebook marker present (.q4nx/.r4nx or unknown)",
        ));
    }
    if markers.mcg && markers.mul1 {
        return Err(TranscodeError::unsupported_exl3_codebook(
            "simultaneous .mcg and .mul1 EXL3 codebook markers",
        ));
    }
    let codebook = if markers.mul1 {
        Codebook::Mul1
    } else if markers.mcg {
        Codebook::Mcg
    } else {
        Codebook::ThreeInst
    };
    if rate.is_fractional() && codebook != Codebook::Mul1 {
        return Err(TranscodeError::unsupported_exl3_codebook(format!(
            "fractional EXL3 width {} requires Mul1 codebook, got {codebook:?}",
            rate.width()
        )));
    }
    Ok(codebook)
}

/// Evaluate one 16-bit trellis state under `codebook` using exact software binary16 arithmetic.
#[inline]
pub fn decode_state_value(codebook: Codebook, state: u16) -> u16 {
    let x = u32::from(state);
    match codebook {
        Codebook::ThreeInst => {
            let t = x.wrapping_mul(THREEINST_MULT).wrapping_add(THREEINST_ADD);
            let m = (t & TWO_HALF_MASK) ^ TWO_HALF_XOR;
            f16_add_rn(m as u16, (m >> 16) as u16)
        }
        Codebook::Mcg => {
            let t = x.wrapping_mul(MCG_MULT);
            let m = (t & TWO_HALF_MASK) ^ TWO_HALF_XOR;
            f16_add_rn(m as u16, (m >> 16) as u16)
        }
        Codebook::Mul1 => {
            let t = x.wrapping_mul(MUL1_MULT);
            let bsum = (t & 0xff) + ((t >> 8) & 0xff) + ((t >> 16) & 0xff) + ((t >> 24) & 0xff);
            let a = MUL1_BASE_F16.wrapping_add(bsum as u16);
            f16_fma_rn(a, MUL1_SCALE_F16, MUL1_BIAS_F16)
        }
    }
}

/// Build the full `65_536`-entry immutable binary16 LUT in ascending state order `0..=65535`.
pub fn build_lut(codebook: Codebook) -> Box<[u16; 65_536]> {
    let mut vec = Vec::with_capacity(65_536);
    for state in 0u32..65_536 {
        vec.push(decode_state_value(codebook, state as u16));
    }
    let boxed_slice = vec.into_boxed_slice();
    // Convert Box<[u16]> -> Box<[u16; 65_536]> without unwrap/expect.
    match boxed_slice.try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("pushed exactly 65_536 entries"),
    }
}

/// Return the lazily initialized process-wide immutable LUT for `codebook` (`128 KiB` each).
pub fn lut_for(codebook: Codebook) -> &'static [u16; 65_536] {
    static LUT_THREEINST: OnceLock<Box<[u16; 65_536]>> = OnceLock::new();
    static LUT_MCG: OnceLock<Box<[u16; 65_536]>> = OnceLock::new();
    static LUT_MUL1: OnceLock<Box<[u16; 65_536]>> = OnceLock::new();

    match codebook {
        Codebook::ThreeInst => LUT_THREEINST.get_or_init(|| build_lut(Codebook::ThreeInst)),
        Codebook::Mcg => LUT_MCG.get_or_init(|| build_lut(Codebook::Mcg)),
        Codebook::Mul1 => LUT_MUL1.get_or_init(|| build_lut(Codebook::Mul1)),
    }
}
