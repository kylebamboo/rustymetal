//! Typed wrappers over [`super::fast_verify`] for Fast PTX header/ABI/body validation and
//! entry-scoped native CUDA tool-report verification.
//!
//! Compiles unconditionally on macOS, Linux, and Windows with zero CUDA driver dependency.

use super::fast::FastArchTarget;
use super::fast_verify::{
    CorePtxError, CorePtxHeader, parse_ptx_header_core, validate_fast_ptx_core,
};
use super::fast_verify_native::verify_native_tool_report_core;

/// Parsed top-level PTX header metadata extracted from tokenized PTX text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedPtxHeader {
    pub version: (u32, u32),
    pub target: String,
    pub address_size: u32,
}

impl From<CorePtxHeader> for ParsedPtxHeader {
    fn from(h: CorePtxHeader) -> Self {
        Self { version: h.version, target: h.target, address_size: h.address_size }
    }
}

/// Specific PTX validation failure reasons for diagnostic attribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxValidationError {
    /// Malformed, truncated, non-UTF-8, missing/interior NUL, duplicate/out-of-order header directive.
    Malformed(String),
    /// Emitted `.target` does not match the exact required suffixed target (`sm_Xa`).
    TargetMismatch { actual: String, expected: &'static str },
    /// Emitted `.version` is strictly below the target row's minimum PTX ISA floor.
    VersionBelowFloor { actual: (u32, u32), required: (u32, u32) },
    /// Expected `.entry` symbol, parameter `(offset, size)` layout, target MMA body, or proxy fence failed.
    AbiMismatch(String),
}

impl From<CorePtxError> for PtxValidationError {
    fn from(e: CorePtxError) -> Self {
        match e {
            CorePtxError::Malformed(m) => Self::Malformed(m),
            CorePtxError::TargetMismatch { actual, expected } => {
                Self::TargetMismatch { actual, expected }
            }
            CorePtxError::VersionBelowFloor { actual, required } => {
                Self::VersionBelowFloor { actual, required }
            }
            CorePtxError::AbiMismatch(m) => Self::AbiMismatch(m),
        }
    }
}

impl core::fmt::Display for PtxValidationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Malformed(m) => write!(f, "malformed Fast PTX: {m}"),
            Self::TargetMismatch { actual, expected } => {
                write!(f, "emitted PTX .target {actual} does not match expected {expected}")
            }
            Self::VersionBelowFloor { actual, required } => write!(
                f,
                "emitted PTX .version {}.{} is below required {}.{}",
                actual.0, actual.1, required.0, required.1
            ),
            Self::AbiMismatch(m) => write!(f, "Fast PTX entry/ABI mismatch: {m}"),
        }
    }
}

/// Parse and validate the ordered unique `.version`, `.target`, and `.address_size` header
/// directives from NUL-terminated PTX bytes.
pub fn parse_ptx_header(ptx_bytes: &[u8]) -> Result<ParsedPtxHeader, PtxValidationError> {
    parse_ptx_header_core(ptx_bytes).map(ParsedPtxHeader::from).map_err(Into::into)
}

/// Strictly validate emitted Fast PTX bytes against target suffix, PTX ISA floor, real `.entry`
/// parameter `(offset, size)` layout (if provided), target instruction family inside the named
/// entry body, and (when `expected_param_layout.is_some()`) `fence.proxy.async.shared::cta` before
/// async MMA on `sm_90a`/`sm_100a`.
pub fn validate_fast_ptx(
    ptx_bytes: &[u8],
    expected_target: FastArchTarget,
    expected_entry: &str,
    expected_param_layout: Option<&[(usize, usize)]>,
) -> Result<ParsedPtxHeader, PtxValidationError> {
    let require_fence = expected_param_layout.is_some();
    validate_fast_ptx_core(
        ptx_bytes,
        expected_target.sm_target(),
        expected_target.min_ptx_version(),
        expected_entry,
        expected_param_layout,
        require_fence,
    )
    .map(ParsedPtxHeader::from)
    .map_err(Into::into)
}

/// Evidence collected from native CUDA build tools (`cuobjdump` / `nvdisasm`) for a suffixed CUBIN.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeToolReport<'a> {
    pub target: FastArchTarget,
    pub entry_symbol: &'a str,
    pub compiler_version: (i32, i32),
    pub cuobjdump_header_output: &'a str,
    pub disasm_output: &'a str,
}

/// Verify structured native tool inspection output for a suffixed Fast CUBIN before admitting it.
///
/// Enforces exact `arch = sm_Xa` (or numeric arch + structured accelerator flag), exact enclosing
/// `code for sm_Xa` when present, and target-family MMA mnemonics strictly inside `entry_symbol`'s
/// function body (rejecting `EXIT`-only stubs even when another function contains the opcode).
pub fn verify_native_tool_report(report: &NativeToolReport<'_>) -> Result<(), String> {
    verify_native_tool_report_core(
        report.target.sm_target(),
        report.target.min_compiler_version(),
        report.entry_symbol,
        report.compiler_version,
        report.cuobjdump_header_output,
        report.disasm_output,
    )
}
