//! Bind model loader opens to a previously verified inventory.

use kernels::metal::sys::fs::{FileStamp, file_stamp, open_nofollow};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};

pub(crate) const INPUT_CHANGED: &str = "model input changed after provenance verification";
pub(crate) type InputStamps = BTreeMap<PathBuf, Option<FileStamp>>;

thread_local! {
    static EXPECTED: RefCell<Option<InputStamps>> = const { RefCell::new(None) };
}

pub(crate) fn with_verified_inputs<T>(files: &InputStamps, f: impl FnOnce() -> T) -> T {
    let _guard = Restore(EXPECTED.replace(Some(files.clone())));
    f()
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
    let Some(Some(stamp)) = expected else {
        return Err(changed());
    };
    let file = open_nofollow(path).map_err(|_| changed())?;
    check(&file, stamp)?;
    Ok(file)
}

pub(crate) fn read_model_input(path: &Path) -> io::Result<Vec<u8>> {
    let expected =
        EXPECTED.with_borrow(|files| files.as_ref().map(|files| files.get(path).copied()));
    let Some(expected) = expected else {
        return std::fs::read(path);
    };
    if expected == Some(None) {
        return Err(io::Error::from(ErrorKind::NotFound));
    }
    let stamp = expected.flatten().ok_or_else(changed)?;
    let mut file = open_model_input(path)?;
    let mut bytes = Vec::new();
    (&mut file)
        .take(stamp.len.saturating_add(1))
        .read_to_end(&mut bytes)?;
    check(&file, stamp)?;
    if bytes.len() as u64 != stamp.len {
        return Err(changed());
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
