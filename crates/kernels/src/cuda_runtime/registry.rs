use metal::Result;

pub(super) const CORE: usize = 0;
pub(super) const DOMAINS: &[&str] = &[
    "elementwise",
    "reduce",
    "norm",
    "rope",
    "matmul",
    "attention",
    "flash_attention",
    "probe",
    "gguf",
    "gguf_fp4",
    "gguf_qmv",
    "gguf_moe",
    "kv_tq4",
];

pub(super) fn owner(symbol: &str) -> Result<usize> {
    for (domain, exports) in EXPORTS.iter().enumerate() {
        if exports.binary_search(&symbol).is_ok() {
            return Ok(domain);
        }
    }
    Err(super::missing_function(symbol))
}

include!("exports.rs");

#[cfg(test)]
pub(super) const INVENTORY: &[&[&str]] = EXPORTS;
