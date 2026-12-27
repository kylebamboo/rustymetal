use super::*;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

fn unreadable() -> Error {
    Error::InvalidArgument("video: input must be a readable regular file".into())
}

fn incomplete() -> Error {
    Error::Format("video: incomplete file read".into())
}

fn open_nonblocking(path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(kernels::metal::sys::O_NONBLOCK)
        .open(path)
}

fn open(path: &Path) -> Result<(File, u64)> {
    // Open nonblocking so metadata checks cannot hang on a FIFO or a symlink to one.
    let file = open_nonblocking(path).map_err(|_| unreadable())?;
    check_file(file)
}

fn check_file(file: File) -> Result<(File, u64)> {
    let meta = file.metadata().map_err(|_| unreadable())?;
    if !meta.is_file() {
        return Err(unreadable());
    }
    Ok((file, meta.len()))
}

fn read(mut file: impl Read, len: u64, prefix: &[u8]) -> Result<Vec<u8>> {
    let len = usize::try_from(len).unwrap_or(usize::MAX);
    let size_error = "video: encoded size exceeds 16777216 bytes";
    limit(len, MAX_ENCODED, size_error)?;
    let mut bytes = crate::image::try_filled(len, 0)?;
    bytes[..prefix.len()].copy_from_slice(prefix);
    file.read_exact(&mut bytes[prefix.len()..]).map_err(|err| {
        if err.kind() == ErrorKind::UnexpectedEof {
            incomplete()
        } else {
            unreadable()
        }
    })?;
    let mut tail = file.take((MAX_ENCODED + 1 - len) as u64);
    let extra = std::io::copy(&mut tail, &mut std::io::sink()).map_err(|_| unreadable())? as usize;
    if extra != 0 {
        limit(len + extra, MAX_ENCODED, size_error)?;
        return Err(incomplete());
    }
    Ok(bytes)
}

/// Read an AVI candidate from a regular file, with an inclusive 16 MiB ceiling.
pub fn read_regular_file_capped(path: &Path) -> Result<Vec<u8>> {
    let (file, len) = open(path)?;
    read(file, len, &[])
}

/// Sniff local frame-list inputs, retaining only an encoded-video candidate.
/// Probe and capped read use the same regular-file handle.
pub fn read_video_candidate(path: &Path) -> Result<Option<Vec<u8>>> {
    let avi_name = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("avi"));
    let file = match open_nonblocking(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound && !avi_name => return Ok(None),
        Err(_) => return Err(unreadable()),
    };
    let (mut file, len) = check_file(file)?;
    let mut prefix = [0; 16];
    let n = (len.min(prefix.len() as u64)) as usize;
    file.read_exact(&mut prefix[..n]).map_err(|err| {
        if err.kind() == ErrorKind::UnexpectedEof {
            incomplete()
        } else {
            unreadable()
        }
    })?;
    let p = &prefix[..n];
    let still = matches!(
        crate::image::detect(p),
        crate::image::Format::Jpeg
            | crate::image::Format::Png
            | crate::image::Format::Gif
            | crate::image::Format::Bmp
            | crate::image::Format::WebP
    );
    if still {
        return Ok(None);
    }
    let video = avi_name
        || (p.starts_with(b"RIFF") && matches!(p.get(8..12), Some(b"AVI " | b"AVIX")))
        || matches!(p.get(4..8), Some(b"ftyp" | b"moov" | b"mdat" | b"wide"))
        || p.starts_with(b"\x1a\x45\xdf\xa3")
        || p.starts_with(b"DKIF")
        || p.starts_with(b"\x00\x00\x00\x01")
        || p.starts_with(b"\x00\x00\x01")
        || p.starts_with(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11");
    if !video {
        return Ok(None);
    }
    read(file, len, p).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_file_reader_reports_size_and_extent_changes() {
        let max = vec![0; MAX_ENCODED + 1];
        assert_eq!(
            read(&b"CD"[..], 4, b"AB").ok().as_deref(),
            Some(&b"ABCD"[..])
        );
        assert_eq!(
            read(&max[..MAX_ENCODED], MAX_ENCODED as u64, &[])
                .map(|v| v.len())
                .ok(),
            Some(MAX_ENCODED)
        );
        for (input, observed) in [(max.as_slice(), MAX_ENCODED), (&[][..], MAX_ENCODED + 1)] {
            assert!(
                matches!(read(input, observed as u64, &[]), Err(Error::InvalidArgument(s)) if s == "video: encoded size exceeds 16777216 bytes")
            );
        }
        for (input, observed) in [(&b"XY"[..], 1), (&b"Y"[..], 2)] {
            assert!(
                matches!(read(input, observed, &[]), Err(Error::Format(s)) if s == "video: incomplete file read")
            );
        }
        assert!(
            matches!(read_regular_file_capped(Path::new(".")), Err(Error::InvalidArgument(s)) if s == "video: input must be a readable regular file")
        );
    }
}
