use super::*;
use crate::image::Format;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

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

/// Read an encoded video candidate from a regular file, with an inclusive 16 MiB ceiling.
pub fn read_regular_file_capped(path: &Path) -> Result<Vec<u8>> {
    let (file, len) = open(path)?;
    read(file, len, &[])
}

/// A local frame-list input classified from the same file that will supply its bytes.
#[doc(hidden)]
pub enum FrameInput {
    Encoded(Vec<u8>),
    Still(StillFrame),
}

/// Open still image or animated WebP with its original length and prefix retained.
#[doc(hidden)]
pub struct StillFrame {
    path: PathBuf,
    file: std::io::Result<File>,
    len: u64,
    prefix: [u8; 16],
    prefix_len: usize,
}

impl StillFrame {
    /// Read from the probed descriptor, preserving the observed prefix and extent.
    /// Still images keep their existing decoder limits.
    pub fn read(self) -> Result<Vec<u8>> {
        let file = self
            .file
            .map_err(|e| Error::Io(format!("{}: {e}", self.path.display())))?;
        let len = usize::try_from(self.len).map_err(|_| Error::Allocation { bytes: usize::MAX })?;
        let mut bytes = crate::image::try_filled(len, 0)?;
        bytes[..self.prefix_len].copy_from_slice(&self.prefix[..self.prefix_len]);
        file.take(self.len - self.prefix_len as u64)
            .read_exact(&mut bytes[self.prefix_len..])
            .map_err(|e| Error::Io(format!("{}: {e}", self.path.display())))?;
        Ok(bytes)
    }
}

/// Classify local frame-list inputs and consume encoded video before weight loading.
#[doc(hidden)]
pub fn probe_frame_input(path: &Path) -> Result<FrameInput> {
    probe_frame_input_with_encoded(path, true)
}

/// Classify a local frame-list entry, rejecting encoded video immediately after the 16-byte
/// prefix check or GIF/APNG stream probe when `allow_encoded` is false (multi-entry `--video-frames`).
#[doc(hidden)]
pub fn probe_frame_input_with_encoded(path: &Path, allow_encoded: bool) -> Result<FrameInput> {
    let avi_name = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("avi"));
    let file = match open_nonblocking(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound && !avi_name => {
            return Ok(FrameInput::Still(StillFrame {
                path: path.to_path_buf(),
                file: Err(e),
                len: 0,
                prefix: [0; 16],
                prefix_len: 0,
            }));
        }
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
    let format = crate::image::detect(p);
    let still = matches!(
        format,
        Format::Jpeg
            | Format::Png
            | Format::Gif
            | Format::Bmp
            | Format::WebP
    );
    let video = avi_name
        || (p.starts_with(b"RIFF") && matches!(p.get(8..12), Some(b"AVI " | b"AVIX")))
        || matches!(p.get(4..8), Some(b"ftyp" | b"moov" | b"mdat" | b"wide"))
        || p.starts_with(b"\x1a\x45\xdf\xa3")
        || p.starts_with(b"DKIF")
        || p.starts_with(b"\x00\x00\x00\x01")
        || p.starts_with(b"\x00\x00\x01")
        || p.starts_with(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11");
    let animated = matches!(format, Format::Gif | Format::Png)
        && probe_stream(&mut file, len, p, format)?;
    if animated || (video && !still) {
        if !allow_encoded {
            return Err(Error::InvalidArgument(
                "video: encoded video cannot be combined with additional --video-frames entries"
                    .into(),
            ));
        }
        return read(file, len, p).map(FrameInput::Encoded);
    }
    Ok(FrameInput::Still(StillFrame {
        path: path.to_path_buf(),
        file: Ok(file),
        len,
        prefix,
        prefix_len: n,
    }))
}

fn probe_stream(file: &mut File, len: u64, prefix: &[u8], format: Format) -> Result<bool> {
    let start = prefix.len() as u64;
    let mut rest = file.take(len - start);
    let mut chunk = [0; 8192];
    let (mut offset, mut size) = (0, 0);
    let mut failed = false;
    let bytes = std::iter::from_fn(|| {
        if offset == size {
            size = loop {
                match rest.read(&mut chunk) {
                    Ok(size) => break size,
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => {
                        failed = true;
                        return None;
                    }
                }
            };
            offset = 0;
        }
        if size == 0 {
            return None;
        }
        let byte = chunk[offset];
        offset += 1;
        Some(byte)
    });
    let stream = prefix.iter().copied().chain(bytes);
    let animated = match format {
        Format::Gif => is_animated_gif(stream),
        Format::Png => is_animated_png(stream),
        _ => false,
    };
    if failed {
        return Err(unreadable());
    }
    file.seek(SeekFrom::Start(start))
        .map_err(|_| unreadable())?;
    Ok(animated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_frame_probe_pins_descriptor_prefix_and_extent() -> Result<()> {
        use crate::tmp_path::TmpPath;
        use std::io::{Seek, SeekFrom, Write};
        let dir = TmpPath::dir("avi-frame-probe", "inputs");
        let path = dir.join("frame.data");
        let displaced = dir.join("original");
        let jpeg = include_bytes!("../../tests/fixtures/images/x_j_3x2_0.jpg");
        std::fs::write(&path, jpeg).expect("write jpeg");
        let FrameInput::Still(frame) = probe_frame_input(&path)? else {
            panic!("JPEG must be a still");
        };
        std::fs::rename(&path, &displaced).expect("replace path");
        let mut replacement = File::create(&path).expect("open replacement");
        replacement
            .write_all(b"RIFF\0\0\0\0AVI ")
            .expect("replace magic");
        replacement
            .set_len(MAX_ENCODED as u64 + 1)
            .expect("oversize replacement");
        let mut original = OpenOptions::new()
            .write(true)
            .open(&displaced)
            .expect("open original");
        original.seek(SeekFrom::Start(0)).expect("seek");
        original
            .write_all(b"RIFF\0\0\0\0AVI ")
            .expect("mutate prefix");
        original
            .set_len(MAX_ENCODED as u64 + 1)
            .expect("grow original");
        assert_eq!(frame.read()?, jpeg);
        assert!(
            matches!(probe_frame_input(&path), Err(Error::InvalidArgument(s))
                if s == "video: encoded size exceeds 16777216 bytes")
        );

        let missing = dir.join("missing.jpg");
        let FrameInput::Still(frame) = probe_frame_input(&missing)? else {
            panic!("missing still should defer its path error");
        };
        std::fs::write(&missing, jpeg).expect("create after probe");
        assert!(matches!(frame.read(), Err(Error::Io(s)) if s.contains("missing.jpg")));
        Ok(())
    }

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
