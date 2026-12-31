#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::super::darwin_nocache::{
    DarwinCacheCause, DarwinCacheOp, DarwinCachePolicy, DarwinOpenOps, DarwinScatterOpenError,
    open_darwin_scatter_backend_with,
};
use super::super::pread_pool::{PreadShard, PreadWorkerPool};
use super::super::{AlignedDiskRead, ScatterBackendKind, ScatterReadBackend};
use crate::fs_ops::{self, FileId, NOFOLLOW_REFUSAL_MSG};
use crate::posix_consts::{ERRNO_EINVAL, ERRNO_ENOTSUP, ERRNO_EPERM};
use crate::tmp_path::TmpPath;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Open(usize),
    Reopen(usize),
    NoCache(usize),
    ReadAhead(usize),
    StartPool(ScatterBackendKind),
}

struct RecordingOps {
    events: Vec<Event>,
    orig_fds: Vec<i32>,
    orig_ids: Vec<FileId>,
    reopened_fds: Vec<(usize, i32, FileId)>,
    final_fds: Vec<i32>,
    fail_nocache_idx: Option<(usize, i32)>,
    fail_rdahead_idx: Option<(usize, i32)>,
    fail_initial_open_idx: Option<usize>,
    fail_reopen_idx: Option<usize>,
    fail_file_id_on_reopen: Option<usize>,
    fail_pool_start_at_worker: Option<usize>,
    fail_worker_init_at: Option<(usize, i32)>,
    on_before_reopen: Option<Box<dyn FnMut(usize)>>,
    pool_starts: usize,
    partial_alive_counter: Option<Arc<AtomicUsize>>,
}

impl RecordingOps {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            orig_fds: Vec::new(),
            orig_ids: Vec::new(),
            reopened_fds: Vec::new(),
            final_fds: Vec::new(),
            fail_nocache_idx: None,
            fail_rdahead_idx: None,
            fail_initial_open_idx: None,
            fail_reopen_idx: None,
            fail_file_id_on_reopen: None,
            fail_pool_start_at_worker: None,
            fail_worker_init_at: None,
            on_before_reopen: None,
            pool_starts: 0,
            partial_alive_counter: None,
        }
    }
}

impl DarwinOpenOps for RecordingOps {
    fn open_nofollow(&mut self, shard_idx: usize, is_reopen: bool, path: &Path) -> io::Result<File> {
        if !is_reopen {
            self.events.push(Event::Open(shard_idx));
            if self.fail_initial_open_idx == Some(shard_idx) {
                return Err(io::Error::new(ErrorKind::PermissionDenied, "injected initial open failure"));
            }
            let f = fs_ops::open_nofollow(path)?;
            self.orig_fds.push(f.as_raw_fd());
            Ok(f)
        } else {
            if let Some(cb) = self.on_before_reopen.as_mut() {
                cb(shard_idx);
            }
            self.events.push(Event::Reopen(shard_idx));
            if self.fail_reopen_idx == Some(shard_idx) {
                return Err(io::Error::new(ErrorKind::NotFound, "injected reopen failure"));
            }
            let f = fs_ops::open_nofollow(path)?;
            // Original handle must still be open so the reopened fd cannot equal the live original fd.
            assert_ne!(
                f.as_raw_fd(),
                self.orig_fds[shard_idx],
                "original fd must stay live during verified reopen"
            );
            Ok(f)
        }
    }

    fn file_id(&mut self, shard_idx: usize, is_reopen: bool, file: &File) -> io::Result<FileId> {
        if is_reopen && self.fail_file_id_on_reopen == Some(shard_idx) {
            return Err(io::Error::other("injected file_id query failure"));
        }
        let id = fs_ops::file_id(file)?;
        if !is_reopen {
            self.orig_ids.push(id);
        } else {
            self.reopened_fds.push((shard_idx, file.as_raw_fd(), id));
        }
        Ok(id)
    }

    fn set_nocache(&mut self, shard_idx: usize, file: &File, enable: bool) -> io::Result<()> {
        self.events.push(Event::NoCache(shard_idx));
        if let Some((target, errno)) = self.fail_nocache_idx
            && target == shard_idx
        {
            return Err(io::Error::from_raw_os_error(errno));
        }
        crate::file_nocache::set_file_nocache_io(file, enable)
    }

    fn set_rdahead(&mut self, shard_idx: usize, file: &File, enable: bool) -> io::Result<()> {
        self.events.push(Event::ReadAhead(shard_idx));
        if let Some((target, errno)) = self.fail_rdahead_idx
            && target == shard_idx
        {
            return Err(io::Error::from_raw_os_error(errno));
        }
        crate::file_nocache::set_file_rdahead_io(file, enable)
    }

    fn start_pool(
        &mut self,
        kind: ScatterBackendKind,
        shards: Vec<PreadShard>,
    ) -> io::Result<Box<dyn ScatterReadBackend>> {
        self.pool_starts += 1;
        self.events.push(Event::StartPool(kind));
        self.final_fds = shards.iter().map(|s| s.file.as_raw_fd()).collect();
        if let Some(fail_at) = self.fail_pool_start_at_worker {
            let started = Arc::new(AtomicUsize::new(0));
            let started_c = Arc::clone(&started);
            self.partial_alive_counter = Some(started);
            let res = PreadWorkerPool::build_with_spawner(shards, kind, 4, true, move |id, task| {
                if id == fail_at {
                    return Err(io::Error::other("injected partial worker start failure"));
                }
                let s = Arc::clone(&started_c);
                std::thread::Builder::new().name(format!("rmx-test-w-{id}")).spawn(move || {
                    s.fetch_add(1, Ordering::AcqRel);
                    task();
                    s.fetch_sub(1, Ordering::AcqRel);
                })
            });
            return res.map(|p| Box::new(p) as Box<dyn ScatterReadBackend>);
        }
        if let Some((fail_worker_id, errno)) = self.fail_worker_init_at {
            let started = Arc::new(AtomicUsize::new(0));
            let started_c = Arc::clone(&started);
            self.partial_alive_counter = Some(started);
            let res = PreadWorkerPool::build_with_hooks(
                shards,
                kind,
                4,
                true,
                move |id, task| {
                    let s = Arc::clone(&started_c);
                    std::thread::Builder::new().name(format!("rmx-qos-err-{id}")).spawn(move || {
                        s.fetch_add(1, Ordering::AcqRel);
                        task();
                        s.fetch_sub(1, Ordering::AcqRel);
                    })
                },
                move |id| {
                    if id == fail_worker_id {
                        Err(io::Error::from_raw_os_error(errno))
                    } else {
                        Ok(())
                    }
                },
                None,
            );
            return res.map(|p| Box::new(p) as Box<dyn ScatterReadBackend>);
        }
        let pool = PreadWorkerPool::from_darwin_shards(shards, kind)?;
        Ok(Box::new(pool))
    }
}

pub(super) fn open_with_injected_nocache_failure(
    shard: &Path,
) -> (Box<dyn ScatterReadBackend>, Option<DarwinCacheCause>) {
    let mut ops = RecordingOps::new();
    ops.fail_nocache_idx = Some((0, ERRNO_ENOTSUP));
    open_darwin_scatter_backend_with(&[shard.to_path_buf()], DarwinCachePolicy::Preferred, &mut ops)
        .unwrap()
}

fn make_three_shards(dir: &Path) -> Vec<PathBuf> {
    (0..3)
        .map(|i| {
            let p = dir.join(format!("shard_{i}.bin"));
            std::fs::write(&p, vec![(0x30 + i) as u8; 4096]).unwrap();
            p
        })
        .collect()
}

#[test]
fn darwin_open_policy_preserves_second_shard_control_failure() {
    let dir = TmpPath::dir("rmx-darwin-policy-matrix", "work");
    let paths = make_three_shards(&dir);

    // 1. Full success on Preferred and Required: N1, R1, N2, R2, N3, R3, zero reopens, DarwinNocachePool, None.
    for policy in [DarwinCachePolicy::Preferred, DarwinCachePolicy::Required] {
        let mut ops = RecordingOps::new();
        let (backend, cause) = open_darwin_scatter_backend_with(&paths, policy, &mut ops).unwrap();
        assert_eq!(backend.kind(), ScatterBackendKind::DarwinNocachePool);
        assert!(cause.is_none());
        assert_eq!(
            ops.events,
            vec![
                Event::Open(0), Event::Open(1), Event::Open(2),
                Event::NoCache(0), Event::ReadAhead(0),
                Event::NoCache(1), Event::ReadAhead(1),
                Event::NoCache(2), Event::ReadAhead(2),
                Event::StartPool(ScatterBackendKind::DarwinNocachePool),
            ]
        );
        assert!(ops.reopened_fds.is_empty());
        assert_eq!(ops.final_fds, ops.orig_fds);
    }

    // 2. Disabled bypasses all controls & reopens even when refusal hooks are armed.
    for (nc_fail, ra_fail) in [(Some((1, ERRNO_ENOTSUP)), None), (None, Some((1, ERRNO_EINVAL)))] {
        let mut ops = RecordingOps::new();
        ops.fail_nocache_idx = nc_fail;
        ops.fail_rdahead_idx = ra_fail;
        let (backend, cause) =
            open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Disabled, &mut ops).unwrap();
        assert_eq!(backend.kind(), ScatterBackendKind::DarwinBufferedPool);
        assert!(cause.is_none());
        assert_eq!(
            ops.events,
            vec![
                Event::Open(0), Event::Open(1), Event::Open(2),
                Event::StartPool(ScatterBackendKind::DarwinBufferedPool),
            ]
        );
        assert!(ops.reopened_fds.is_empty());
        assert_eq!(ops.final_fds, ops.orig_fds);
    }

    // 3. Shard 2 F_NOCACHE refusal: Preferred reopens shard 1 ONLY; Required aborts immediately.
    let expected_nc_err = io::Error::from_raw_os_error(ERRNO_ENOTSUP);
    {
        let mut ops = RecordingOps::new();
        ops.fail_nocache_idx = Some((1, ERRNO_ENOTSUP));
        let (backend, cause) =
            open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops).unwrap();
        assert_eq!(backend.kind(), ScatterBackendKind::DarwinBufferedPool);
        let c = cause.expect("Preferred fallback must return DarwinCacheCause");
        assert_eq!(c.shard_idx, 1);
        assert_eq!(c.path, paths[1]);
        assert_eq!(c.op, DarwinCacheOp::NoCache);
        assert_eq!(c.error.raw_os_error(), expected_nc_err.raw_os_error());
        assert_eq!(c.error.to_string(), expected_nc_err.to_string());
        assert_eq!(
            ops.events,
            vec![
                Event::Open(0), Event::Open(1), Event::Open(2),
                Event::NoCache(0), Event::ReadAhead(0), Event::NoCache(1),
                Event::Reopen(0),
                Event::StartPool(ScatterBackendKind::DarwinBufferedPool),
            ]
        );
        assert_eq!(ops.reopened_fds.len(), 1);
        assert_eq!(ops.reopened_fds[0].0, 0);
        assert_eq!(ops.reopened_fds[0].2, ops.orig_ids[0]);
        assert_ne!(ops.final_fds[0], ops.orig_fds[0]);
        assert_eq!(ops.final_fds[1], ops.orig_fds[1], "failed N2 shard keeps original fd");
        assert_eq!(ops.final_fds[2], ops.orig_fds[2], "untouched shard 3 keeps original fd");
    }
    {
        let mut ops = RecordingOps::new();
        ops.fail_nocache_idx = Some((1, ERRNO_ENOTSUP));
        let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Required, &mut ops)
            .err()
            .unwrap();
        let DarwinScatterOpenError::CacheControlRefused(c) = err else {
            panic!("expected CacheControlRefused, got {err:?}");
        };
        assert_eq!(c.shard_idx, 1);
        assert_eq!(c.path, paths[1]);
        assert_eq!(c.op, DarwinCacheOp::NoCache);
        assert_eq!(c.error.raw_os_error(), expected_nc_err.raw_os_error());
        assert_eq!(c.error.to_string(), expected_nc_err.to_string());
        assert_eq!(ops.pool_starts, 0);
        assert!(ops.reopened_fds.is_empty());
        assert_eq!(
            ops.events,
            vec![
                Event::Open(0), Event::Open(1), Event::Open(2),
                Event::NoCache(0), Event::ReadAhead(0), Event::NoCache(1),
            ]
        );
    }

    // 4. Shard 2 F_RDAHEAD refusal (after F_NOCACHE succeeded on shard 2):
    // Preferred reopens shards 1 AND 2 in order; shard 3 stays untouched.
    let expected_ra_err = io::Error::from_raw_os_error(ERRNO_EINVAL);
    {
        let mut ops = RecordingOps::new();
        ops.fail_rdahead_idx = Some((1, ERRNO_EINVAL));
        let (backend, cause) =
            open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops).unwrap();
        assert_eq!(backend.kind(), ScatterBackendKind::DarwinBufferedPool);
        let c = cause.expect("Preferred fallback must return DarwinCacheCause");
        assert_eq!(c.shard_idx, 1);
        assert_eq!(c.path, paths[1]);
        assert_eq!(c.op, DarwinCacheOp::ReadAhead);
        assert_eq!(c.error.raw_os_error(), expected_ra_err.raw_os_error());
        assert_eq!(c.error.to_string(), expected_ra_err.to_string());
        assert_eq!(
            ops.events,
            vec![
                Event::Open(0), Event::Open(1), Event::Open(2),
                Event::NoCache(0), Event::ReadAhead(0),
                Event::NoCache(1), Event::ReadAhead(1),
                Event::Reopen(0), Event::Reopen(1),
                Event::StartPool(ScatterBackendKind::DarwinBufferedPool),
            ]
        );
        assert_eq!(ops.reopened_fds.len(), 2);
        assert_eq!(ops.reopened_fds[0].2, ops.orig_ids[0]);
        assert_eq!(ops.reopened_fds[1].2, ops.orig_ids[1]);
        assert_ne!(ops.final_fds[0], ops.orig_fds[0]);
        assert_ne!(ops.final_fds[1], ops.orig_fds[1]);
        assert_eq!(ops.final_fds[2], ops.orig_fds[2], "untouched shard 3 keeps original fd");

        // Verify live read succeeds on the buffered pool.
        let r = [AlignedDiskRead { file_idx: 1, flags_reserved: 0, aligned_len: 4096, aligned_offset: 0 }];
        let mut got = Vec::new();
        backend.read_scatter(&r, &mut |_, b| { got = b.to_vec(); Ok(()) }).unwrap();
        assert_eq!(got, vec![0x31u8; 4096]);
    }
    {
        let mut ops = RecordingOps::new();
        ops.fail_rdahead_idx = Some((1, ERRNO_EINVAL));
        let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Required, &mut ops)
            .err()
            .unwrap();
        let DarwinScatterOpenError::CacheControlRefused(c) = err else {
            panic!("expected CacheControlRefused, got {err:?}");
        };
        assert_eq!(c.shard_idx, 1);
        assert_eq!(c.path, paths[1]);
        assert_eq!(c.op, DarwinCacheOp::ReadAhead);
        assert_eq!(c.error.raw_os_error(), expected_ra_err.raw_os_error());
        assert_eq!(c.error.to_string(), expected_ra_err.to_string());
        assert_eq!(ops.pool_starts, 0);
        assert!(ops.reopened_fds.is_empty());
        assert_eq!(
            ops.events,
            vec![
                Event::Open(0), Event::Open(1), Event::Open(2),
                Event::NoCache(0), Event::ReadAhead(0),
                Event::NoCache(1), Event::ReadAhead(1),
            ]
        );
    }
}

#[test]
fn darwin_buffered_fallback_rejects_replaced_shard() {
    #[derive(Copy, Clone)]
    enum SwapKind {
        Symlink,
        Directory,
        DifferentFile,
    }
    for swap in [SwapKind::Symlink, SwapKind::Directory, SwapKind::DifferentFile] {
        let dir = TmpPath::dir("rmx-darwin-swap", "work");
        let paths = make_three_shards(&dir);
        let decoy = dir.join("decoy.bin");
        std::fs::write(&decoy, vec![0x99u8; 4096]).unwrap();

        let target = paths[1].clone();
        let decoy_c = decoy.clone();
        let mut ops = RecordingOps::new();
        ops.fail_rdahead_idx = Some((1, ERRNO_EINVAL));
        ops.on_before_reopen = Some(Box::new(move |idx| {
            if idx == 1 {
                std::fs::remove_file(&target).unwrap();
                match swap {
                    SwapKind::Symlink => std::os::unix::fs::symlink(&decoy_c, &target).unwrap(),
                    SwapKind::Directory => std::fs::create_dir(&target).unwrap(),
                    SwapKind::DifferentFile => std::fs::write(&target, vec![0x88u8; 4096]).unwrap(),
                }
            }
        }));

        let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops)
            .err()
            .unwrap();
        let DarwinScatterOpenError::Io(io_err) = err else {
            panic!("expected DarwinScatterOpenError::Io on swapped shard, got {err:?}");
        };
        assert_eq!(io_err.kind(), ErrorKind::InvalidInput);
        assert_eq!(io_err.to_string(), NOFOLLOW_REFUSAL_MSG);
        assert_eq!(ops.pool_starts, 0, "no worker pool may start after identity/swap refusal");
        if matches!(swap, SwapKind::DifferentFile) {
            assert_eq!(ops.reopened_fds.len(), 2, "different file must reach live file_id check");
            assert_ne!(ops.reopened_fds[1].2, ops.orig_ids[1]);
        }
    }
}

#[test]
fn darwin_open_policy_distinguishes_non_control_failures() {
    let dir = TmpPath::dir("rmx-darwin-nonctrl", "work");
    let paths = make_three_shards(&dir);

    // 1. Initial open failure.
    let mut ops = RecordingOps::new();
    ops.fail_initial_open_idx = Some(1);
    let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops)
        .err()
        .unwrap();
    assert!(matches!(err, DarwinScatterOpenError::Io(ref e) if e.kind() == ErrorKind::PermissionDenied));
    assert_eq!(ops.pool_starts, 0);

    // 2. Buffered reopen failure.
    let mut ops = RecordingOps::new();
    ops.fail_rdahead_idx = Some((1, ERRNO_EINVAL));
    ops.fail_reopen_idx = Some(1);
    let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops)
        .err()
        .unwrap();
    assert!(matches!(err, DarwinScatterOpenError::Io(ref e) if e.kind() == ErrorKind::NotFound));
    assert_eq!(ops.pool_starts, 0);

    // 3. Identity-query failure during reopen.
    let mut ops = RecordingOps::new();
    ops.fail_rdahead_idx = Some((1, ERRNO_EINVAL));
    ops.fail_file_id_on_reopen = Some(0);
    let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops)
        .err()
        .unwrap();
    assert!(matches!(err, DarwinScatterOpenError::Io(_)));
    assert_eq!(ops.pool_starts, 0);

    // 4. Partial worker-start failure joins already-started helpers cleanly and publishes no backend.
    let mut ops = RecordingOps::new();
    ops.fail_pool_start_at_worker = Some(2);
    let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops)
        .err()
        .unwrap();
    assert!(matches!(err, DarwinScatterOpenError::Io(_)));
    assert_eq!(ops.pool_starts, 1);
    let alive = ops.partial_alive_counter.expect("counter installed");
    assert_eq!(alive.load(Ordering::Acquire), 0, "started helpers must be joined on partial startup failure");

    // 5. Second-worker QoS/init failure after spawning returns Io with original errno, joins all
    // workers cleanly (`alive == 0`), and publishes no backend or reads.
    let mut ops = RecordingOps::new();
    ops.fail_worker_init_at = Some((1, ERRNO_EPERM));
    let err = open_darwin_scatter_backend_with(&paths, DarwinCachePolicy::Preferred, &mut ops)
        .err()
        .unwrap();
    let DarwinScatterOpenError::Io(io_err) = err else {
        panic!("expected DarwinScatterOpenError::Io on worker init failure, got {err:?}");
    };
    assert_eq!(io_err.raw_os_error(), Some(ERRNO_EPERM));
    assert_eq!(ops.pool_starts, 1);
    let alive = ops.partial_alive_counter.expect("counter installed");
    assert_eq!(alive.load(Ordering::Acquire), 0, "all spawned workers must be joined on init error");
}
