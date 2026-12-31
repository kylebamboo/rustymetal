//! Lazy CUDA compiler lookup. Keep candidate policy separate from the platform loaders.

use crate::{Error, Result, sys::fs::open_nofollow};
use std::cmp::Reverse;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

const BAD_OVERRIDE: &str =
    "cuda: RUSTYMETAL_NVRTC_LIB must be an absolute non-reparse regular file";
const MISSING_NVRTC: &str = "cuda: nvrtc64_120_0.dll (or libnvrtc.so.12) not found; install CUDA Toolkit or pip install 'rustymetal[cuda-nvrtc]'";
const PYTHON_DIRECTORY_LIMIT: usize = 16;

#[derive(Clone, Copy)]
pub(super) enum Platform {
    Linux,
    Windows,
}

impl Platform {
    pub(super) const NATIVE: Self = if cfg!(windows) {
        Self::Windows
    } else {
        Self::Linux
    };

    fn names(self) -> [&'static str; 2] {
        match self {
            Self::Linux => ["libnvrtc.so.13", "libnvrtc.so.12"],
            Self::Windows => ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"],
        }
    }

    fn toolkit_dir(self) -> &'static str {
        match self {
            Self::Linux => "lib64",
            Self::Windows => "bin",
        }
    }

    fn wheel_dirs(self, exe_dir: &Path) -> Vec<PathBuf> {
        match self {
            Self::Linux => exe_dir.parent().map_or_else(Vec::new, linux_wheel_dirs),
            Self::Windows => {
                let mut dirs = vec![exe_dir.join("nvidia").join("cuda_nvrtc").join("bin")];
                if let Some(parent) = exe_dir.parent() {
                    dirs.push(
                        parent
                            .join("Lib")
                            .join("site-packages")
                            .join("nvidia")
                            .join("cuda_nvrtc")
                            .join("bin"),
                    );
                }
                dirs
            }
        }
    }
}

fn linux_wheel_dirs(prefix: &Path) -> Vec<PathBuf> {
    let mut best = Vec::with_capacity(PYTHON_DIRECTORY_LIMIT);
    for (priority, root) in ["lib", "lib64"].into_iter().enumerate() {
        let Ok(entries) = fs::read_dir(prefix.join(root)) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(minor) = name.to_str().and_then(|name| name.strip_prefix("python3.")) else {
                continue;
            };
            if minor.is_empty() || !minor.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(minor) = minor.parse::<u32>() else {
                continue;
            };
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let item = (Reverse(minor), priority, entry.path());
            let index = best.partition_point(|current| current < &item);
            if index < PYTHON_DIRECTORY_LIMIT {
                if best.len() == PYTHON_DIRECTORY_LIMIT {
                    best.pop();
                }
                best.insert(index, item);
            }
        }
    }
    best.into_iter()
        .map(|(_, _, path)| path.join("site-packages/nvidia/cuda_nvrtc/lib"))
        .collect()
}

fn verified_file(path: &Path) -> Option<File> {
    if !path.is_absolute() || path.as_os_str().as_encoded_bytes().contains(&0) {
        return None;
    }
    let file = open_nofollow(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

pub(super) fn resolve<T>(
    platform: Platform,
    override_path: Option<&Path>,
    cuda_path: impl FnOnce() -> Option<PathBuf>,
    current_exe: impl FnOnce() -> Option<PathBuf>,
    mut load: impl FnMut(&Path) -> Option<T>,
) -> Result<T> {
    let missing = || Error::Unsupported(MISSING_NVRTC.into());
    if let Some(path) = override_path {
        let _verified =
            verified_file(path).ok_or_else(|| Error::InvalidArgument(BAD_OVERRIDE.into()))?;
        return load(path).ok_or_else(missing);
    }

    let mut try_dir = |dir: PathBuf| {
        platform.names().into_iter().find_map(|name| {
            let path = dir.join(name);
            let _verified = verified_file(&path)?;
            load(&path)
        })
    };
    if let Some(root) = cuda_path().filter(|path| path.is_absolute())
        && let Some(api) = try_dir(root.join(platform.toolkit_dir()))
    {
        return Ok(api);
    }
    if let Some(exe) = current_exe().filter(|path| path.is_absolute())
        && let Some(dir) = exe.parent()
        && let Some(api) = platform.wheel_dirs(dir).into_iter().find_map(try_dir)
    {
        return Ok(api);
    }
    platform
        .names()
        .into_iter()
        .find_map(|name| load(Path::new(name)))
        .ok_or_else(missing)
}

pub(super) fn cached_api<T>(
    cache: &OnceLock<Result<Arc<T>>>,
    init: impl FnOnce() -> Result<Arc<T>>,
) -> Result<&T> {
    match cache.get_or_init(init) {
        Ok(api) => Ok(api.as_ref()),
        Err(error) => Err(error.clone()),
    }
}

#[cfg(test)]
mod tests;
