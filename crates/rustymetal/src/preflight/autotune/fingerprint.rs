//! Checkpoint cache identity from bounded headers and two weight samples.

use super::gguf_headers::{parse_gguf_split_shard1_parts, validate_gguf_split_meta};
use super::headers::{discover_safetensors_shards, read_regular_bounded_optional};
use super::profile_store::UNIFIED_PROFILE_SCHEMA_VERSION;
use crate::{Error, Result};
use std::fmt;
use std::fs::File;
use std::hash::{DefaultHasher, Hasher};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

const SAMPLE_BYTES: usize = 4096;
const CONFIG_MAX_BYTES: usize = 16 << 20;
const GGUF_HEADER_MAX_BYTES: usize = 64 << 20;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct CheckpointFingerprint([u64; 4]);

impl fmt::Display for CheckpointFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for value in self.0 {
            write!(f, "{value:016x}")?;
        }
        Ok(())
    }
}

/// Hardware and build identity included in the fingerprint and checked on profile load.
#[derive(Clone, Debug)]
pub struct CheckpointProfileIdentity {
    pub gpu_device_signature: String,
    pub rustymetal_git_sha: String,
}

impl CheckpointProfileIdentity {
    pub fn current(facts: &crate::preflight::Facts) -> Self {
        let os = kernels::metal::sys::sysctl_string(c"kern.osversion").unwrap_or_default();
        Self {
            gpu_device_signature: format!(
                "{};{};{};{}",
                facts.gpu,
                super::tune_profile::gpu_core_count(),
                super::wired_ram_bucket_gib(facts.effective_wired_limit().unwrap_or(0)),
                os,
            ),
            rustymetal_git_sha: env!("RUSTYMETAL_GIT_SHA").into(),
        }
    }
}

/// Hashes logical shard order, length and raw header bytes, and the first 4 KiB
/// of the outermost nonempty weight tensors. Work scales with headers and shard
/// count. The payload between the sampled windows is never scanned.
pub fn compute_checkpoint_fingerprint(
    path: &Path,
    identity: &CheckpointProfileIdentity,
) -> Result<CheckpointFingerprint> {
    let mut hash = profile_hash(identity);
    let mut samples = Samples::default();
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        hash.update_len_prefixed(b"GGUF");
        hash_gguf(path, &mut hash, &mut samples)?;
    } else {
        hash.update_len_prefixed(b"SafeTensors");
        let is_dir = path.is_dir();
        let dir = if is_dir {
            path
        } else {
            path.parent().unwrap_or(Path::new("."))
        };
        let config = read_regular_bounded_optional(&dir.join("config.json"), CONFIG_MAX_BYTES)?
            .ok_or_else(|| Error::Format(format!("{}: missing config.json", dir.display())))?;
        hash.update_len_prefixed(&config);
        let shards = if is_dir {
            discover_safetensors_shards(dir)?
        } else {
            vec![path.to_path_buf()]
        };
        hash.update_u64_le(shards.len() as u64);
        for shard in &shards {
            let mut file = open_checkpoint(shard)?;
            let len = file.metadata().map_err(|e| io(shard, e))?.len();
            let (start, tensors, _) = crate::safetensors::parse_header_from_fd(&mut file, shard)?;
            hash_header(&mut hash, &mut file, shard, len, start, start)?;
            samples.observe(
                file,
                shard,
                start,
                tensors.iter().filter(|t| t.begin < t.end).map(|t| {
                    (
                        t.begin,
                        t.end - t.begin,
                        t.name.ends_with(".weight") || t.shape.len() >= 2,
                    )
                }),
            );
        }
    }
    samples.hash_into(&mut hash)?;
    Ok(hash.finish())
}

fn profile_hash(identity: &CheckpointProfileIdentity) -> FingerprintHash {
    let mut hash = FingerprintHash::new();
    hash.update_len_prefixed(b"rustymetal checkpoint profile");
    hash.update_u64_le(UNIFIED_PROFILE_SCHEMA_VERSION);
    hash.update_len_prefixed(identity.gpu_device_signature.as_bytes());
    hash.update_len_prefixed(identity.rustymetal_git_sha.as_bytes());
    hash
}

pub(crate) fn fingerprint_from_gguf_plan(
    plan: &crate::gguf::GgufHeaderPlan, identity: &CheckpointProfileIdentity,
) -> Result<CheckpointFingerprint> {
    let mut hash = profile_hash(identity);
    let mut samples = Samples::default();
    hash.update_len_prefixed(b"GGUF");
    hash.update_u64_le(plan.fingerprint_shards().count() as u64);
    for (path, len, start, tensors) in plan.fingerprint_shards() {
        let file = open_checkpoint(path)?;
        if file.metadata().map_err(|e| io(path, e))?.len() != len {
            return Err(Error::Format(format!("{}: GGUF changed after header validation", path.display())));
        }
        hash_gguf_shard(path, file, len, start, tensors, &mut hash, &mut samples)?;
    }
    samples.hash_into(&mut hash)?;
    Ok(hash.finish())
}

fn hash_gguf(path: &Path, hash: &mut FingerprintHash, samples: &mut Samples) -> Result<()> {
    let mut file = open_checkpoint(path)?;
    let (head, len) = crate::gguf::parse_header_from_open_file(&mut file, path)?;
    let count = validate_gguf_split_meta(path, &head.metadata, head.tensors.is_empty())?;
    hash.update_u64_le(count as u64);
    hash_gguf_shard(path, file, len, head.data_start, &head.tensors, hash, samples)?;
    if count > 1 {
        let (dir, stem, ext) = parse_gguf_split_shard1_parts(path, count)?;
        for idx in 2..=count {
            let shard = dir.join(format!("{stem}-{idx:05}-of-{count:05}.{ext}"));
            file = open_checkpoint(&shard)?;
            let (head, len) = crate::gguf::parse_header_from_open_file(&mut file, &shard)?;
            hash_gguf_shard(&shard, file, len, head.data_start, &head.tensors, hash, samples)?;
        }
    }
    Ok(())
}

fn hash_gguf_shard(
    path: &Path,
    mut file: File,
    len: u64,
    data_start: usize,
    tensors: &[crate::gguf::TensorInfo],
    hash: &mut FingerprintHash,
    samples: &mut Samples,
) -> Result<()> {
    // The GGUF parser caps metadata and descriptors at 64 MiB. Any excess
    // before data_start is alignment padding.
    hash_header(
        hash,
        &mut file,
        path,
        len,
        data_start,
        data_start.min(GGUF_HEADER_MAX_BYTES),
    )?;
    samples.observe(
        file,
        path,
        data_start,
        tensors.iter().filter(|t| t.nbytes != 0).map(|t| {
            (
                t.offset,
                t.nbytes,
                t.name.ends_with(".weight") || t.dims.len() >= 2,
            )
        }),
    );
    Ok(())
}

fn open_checkpoint(path: &Path) -> Result<File> {
    crate::filemap::open_file_nonblocking(path).map_err(|e| io(path, e))
}

fn io(path: &Path, error: std::io::Error) -> Error {
    Error::Io(format!("{}: {error}", path.display()))
}

fn hash_header(
    hash: &mut FingerprintHash,
    file: &mut File,
    path: &Path,
    len: u64,
    start: usize,
    mut remaining: usize,
) -> Result<()> {
    hash.update_u64_le(len);
    hash.update_u64_le(start as u64);
    file.seek(SeekFrom::Start(0)).map_err(|e| io(path, e))?;
    let mut buffer = [0u8; 8192];
    while remaining > 0 {
        let n = remaining.min(buffer.len());
        file.read_exact(&mut buffer[..n]).map_err(|e| io(path, e))?;
        hash.update(&buffer[..n]);
        remaining -= n;
    }
    Ok(())
}

// Fixed, domain-separated std hashers. The fingerprint is an identity
// local to a build, so an algorithm change across toolchains causes a miss.
struct FingerprintHash([DefaultHasher; 4]);

impl FingerprintHash {
    fn new() -> Self {
        Self(std::array::from_fn(|i| {
            let mut hasher = DefaultHasher::new();
            hasher.write(&[i as u8]);
            hasher
        }))
    }

    fn update(&mut self, bytes: &[u8]) {
        for hasher in &mut self.0 {
            hasher.write(bytes);
        }
    }

    fn update_u64_le(&mut self, n: u64) {
        self.update(&n.to_le_bytes());
    }

    fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update_u64_le(bytes.len() as u64);
        self.update(bytes);
    }

    fn finish(self) -> CheckpointFingerprint {
        CheckpointFingerprint(self.0.map(|hasher| hasher.finish()))
    }
}

type Window = (usize, usize);
type SamplesInFile = (Arc<File>, std::path::PathBuf, Window);

#[derive(Default)]
struct Samples {
    first: Option<SamplesInFile>,
    last: Option<SamplesInFile>,
    first_weight: Option<SamplesInFile>,
    last_weight: Option<SamplesInFile>,
}

impl Samples {
    fn observe(
        &mut self,
        file: File,
        path: &Path,
        start: usize,
        ranges: impl Iterator<Item = (usize, usize, bool)>,
    ) {
        let mut first = None;
        let mut last = None;
        let mut first_weight = None;
        let mut last_weight = None;
        for (offset, len, weight) in ranges {
            let window = (start + offset, len.min(SAMPLE_BYTES));
            first.get_or_insert(window);
            last = Some(window);
            if weight {
                first_weight.get_or_insert(window);
                last_weight = Some(window);
            }
        }
        let file = Arc::new(file);
        let sample = |window| (Arc::clone(&file), path.to_path_buf(), window);
        if self.first.is_none() {
            self.first = first.map(sample);
        }
        if self.first_weight.is_none() {
            self.first_weight = first_weight.map(sample);
        }
        if let Some(window) = last_weight {
            self.last_weight = Some(sample(window));
        }
        if let Some(window) = last {
            self.last = Some(sample(window));
        }
    }

    fn hash_into(self, hash: &mut FingerprintHash) -> Result<()> {
        let mut sample = [0; SAMPLE_BYTES];
        for window in [
            self.first_weight.or(self.first),
            self.last_weight.or(self.last),
        ] {
            let (file, path, (offset, len)) =
                window.ok_or_else(|| Error::Format("checkpoint has no nonempty tensors".into()))?;
            let data = &mut sample[..len];
            kernels::metal::sys::fs::read_exact_at(&file, data, offset as u64)
                .map_err(|e| io(&path, e))?;
            hash.update_len_prefixed(data);
        }
        Ok(())
    }
}
