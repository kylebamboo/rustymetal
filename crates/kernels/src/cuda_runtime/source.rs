use metal::{Error, Result};

include!(concat!(env!("OUT_DIR"), "/cuda_sources.rs"));

pub(crate) fn options(sm: (u32, u32)) -> metal::cuda::NvrtcCompileOptions {
    let mut options = metal::cuda::NvrtcCompileOptions::bit_exact(sm.0, sm.1);
    options
        .extra_flags
        .extend(["--std=c++17".into(), "-DRX_CUDA_EXACT=1".into()]);
    options
}

pub(crate) fn digest(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    metal::cuda::cache::sha256(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

pub(crate) fn flattened(domain: &str, prefix: &str) -> Result<String> {
    let mut out = prefix.to_owned();
    append(
        &format!("{domain}.cu"),
        FILES,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut out,
    )?;
    Ok(out)
}

pub(super) fn append<'a>(
    name: &str,
    files: &'a [(&'a str, &'a str)],
    active: &mut Vec<&'a str>,
    complete: &mut Vec<&'a str>,
    out: &mut String,
) -> Result<()> {
    let &(name, contents) = files
        .iter()
        .find(|(file, _)| *file == name)
        .ok_or_else(|| Error::Internal(format!("CUDA source is missing: {name}")))?;
    if active.contains(&name) {
        return Err(Error::Internal(format!(
            "CUDA source include cycle: {name}"
        )));
    }
    if complete.contains(&name) {
        return Ok(());
    }
    active.push(name);
    out.push_str(&format!("#line 1 \"{name}\"\n"));
    for (index, line) in contents.lines().enumerate() {
        let directive = line.trim();
        if let Some(include) = directive.strip_prefix("#include") {
            let header = include
                .trim()
                .strip_prefix('"')
                .and_then(|name| name.strip_suffix('"'))
                .filter(|name| {
                    name.ends_with(".cuh")
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"._".contains(&b))
                })
                .ok_or_else(|| {
                    Error::Internal(format!("unsupported CUDA include in {name}: {include}"))
                })?;
            append(header, files, active, complete, out)?;
            out.push_str(&format!("#line {} \"{name}\"\n", index + 2));
        } else {
            if directive != "#pragma once" {
                out.push_str(line);
            }
            out.push('\n');
        }
    }
    active.pop();
    complete.push(name);
    Ok(())
}

#[cfg(test)]
pub(super) const INVENTORY: &[(&str, &str)] = FILES;
