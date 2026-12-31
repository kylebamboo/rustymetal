//! Bind model loader opens to a previously verified inventory.

use kernels::metal::sys::fs::{FileStamp, file_stamp, open_nofollow};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};

const INPUT_CHANGED: &str = "model input changed after provenance verification";
pub(crate) type InputStamps = BTreeMap<PathBuf, Option<FileStamp>>;

pub(crate) fn is_verified_input_change(error: &crate::Error) -> bool {
    matches!(error, crate::Error::Io(message) | crate::Error::Format(message)
        if message.ends_with(INPUT_CHANGED))
}

thread_local! {
    static EXPECTED: RefCell<Option<InputStamps>> = const { RefCell::new(None) };
}

pub(crate) fn with_verified_inputs<T>(files: &InputStamps, f: impl FnOnce() -> T) -> T {
    let _guard = Restore(EXPECTED.replace(Some(files.clone())));
    f()
}

pub(crate) fn verified_inputs_active() -> bool {
    EXPECTED.with_borrow(Option::is_some)
}

struct Restore(Option<InputStamps>);

impl Drop for Restore {
    fn drop(&mut self) {
        EXPECTED.replace(self.0.take());
    }
}

pub(crate) fn open_model_input(path: &Path) -> io::Result<File> {
    open_if_verified(path, |path| File::open(path))
}

pub(crate) fn open_if_verified(
    path: &Path,
    normal: impl FnOnce(&Path) -> io::Result<File>,
) -> io::Result<File> {
    let expected =
        EXPECTED.with_borrow(|files| files.as_ref().map(|files| files.get(path).copied()));
    let Some(expected) = expected else {
        return normal(path);
    };
    let stamp = match expected {
        Some(Some(stamp)) => stamp,
        Some(None)
            if std::fs::symlink_metadata(path)
                .is_err_and(|error| error.kind() == ErrorKind::NotFound) =>
        {
            return Err(io::Error::from(ErrorKind::NotFound));
        }
        _ => return Err(changed()),
    };
    let file = open_nofollow(path).map_err(|_| changed())?;
    check(&file, stamp)?;
    Ok(file)
}

pub(crate) fn read_model_input(path: &Path) -> io::Result<Vec<u8>> {
    read_input(path, None)
}

pub(crate) fn read_model_input_bounded(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    read_input(path, Some(max))
}

fn read_input(path: &Path, max: Option<u64>) -> io::Result<Vec<u8>> {
    let expected = EXPECTED.with_borrow(|files| {
        files
            .as_ref()
            .map(|files| files.get(path).copied().flatten())
    });
    if expected.is_none() && max.is_none() {
        return std::fs::read(path);
    }
    let expected = expected.flatten();
    let mut file = super::open_file_nonblocking(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "expected a regular file",
        ));
    }
    let too_large = || {
        io::Error::new(
            ErrorKind::InvalidData,
            "model metadata exceeds its byte limit",
        )
    };
    if max.is_some_and(|limit| metadata.len() > limit) {
        return Err(too_large());
    }
    let limit = max
        .unwrap_or(u64::MAX)
        .min(expected.map_or(u64::MAX, |stamp| stamp.len));
    let mut bytes = Vec::new();
    (&mut file)
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if let Some(stamp) = expected {
        check(&file, stamp)?;
        if bytes.len() as u64 != stamp.len {
            return Err(changed());
        }
    }
    if bytes.len() as u64 > limit {
        return Err(too_large());
    }
    Ok(bytes)
}

fn check(file: &File, stamp: FileStamp) -> io::Result<()> {
    if !file.metadata()?.is_file() || file_stamp(file)? != stamp {
        return Err(changed());
    }
    Ok(())
}

fn changed() -> io::Error {
    io::Error::new(ErrorKind::InvalidData, INPUT_CHANGED)
}
