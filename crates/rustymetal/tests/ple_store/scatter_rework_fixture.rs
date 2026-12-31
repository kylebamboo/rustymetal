use metal::sys::scatter::{AlignedDiskRead, ScatterBackendKind, ScatterReadBackend};
use rustymetal::Dtype;
use rustymetal::offload::OffloadWeightFormat;
use rustymetal::ple_store::PleTensorDescriptor;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

pub(super) const SCATTER_WAIT: Duration = Duration::from_secs(10);
pub(super) const SCATTER_FRAGMENT_BYTES: usize = 8192;

pub(super) struct ScatterCallLog {
    pub(super) shard: Vec<u8>,
    pub(super) call_sizes: Arc<Mutex<Vec<usize>>>,
    pub(super) omit_after_decode: Mutex<Option<(u64, mpsc::Receiver<()>)>>,
}

impl ScatterReadBackend for ScatterCallLog {
    fn kind(&self) -> ScatterBackendKind {
        ScatterBackendKind::DarwinBufferedPool
    }

    fn shard_count(&self) -> usize {
        1
    }

    fn shard_len(&self, idx: usize) -> Option<u64> {
        (idx == 0).then_some(self.shard.len() as u64)
    }

    fn read_scatter(
        &self,
        reads: &[AlignedDiskRead],
        on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        self.call_sizes.lock().unwrap().push(reads.len());
        assert!(reads.len() <= 64, "scatter submitted {} reads", reads.len());
        for (index, read) in reads.iter().enumerate().rev() {
            let mut omit = self.omit_after_decode.lock().unwrap();
            if omit
                .as_ref()
                .is_some_and(|(offset, _)| *offset == read.aligned_offset)
            {
                let (_, decoded) = omit.take().unwrap();
                drop(omit);
                decoded
                    .recv_timeout(SCATTER_WAIT)
                    .expect("small row did not decode before the omission");
                continue;
            }
            drop(omit);
            let start = read.aligned_offset as usize;
            let end = (start + read.aligned_len as usize).min(self.shard.len());
            on_slot(index, &self.shard[start..end])?;
        }
        Ok(())
    }
}

pub(super) fn scatter_f32_desc(
    table_id: u16,
    data_offset: u64,
    rows: usize,
    cols: usize,
) -> PleTensorDescriptor {
    PleTensorDescriptor {
        table_id,
        tensor_name: format!("scatter_table_{table_id}"),
        shard_path: PathBuf::from("scatter-fixture.bin"),
        data_offset,
        rows,
        cols,
        row_bytes: cols * 4,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    }
}

pub(super) fn pause_scatter_hook() -> (
    impl Fn() + Send + Sync,
    mpsc::Receiver<()>,
    mpsc::Sender<()>,
) {
    let (entered, wait_entered) = mpsc::channel();
    let (release, wait_release) = mpsc::channel();
    let pause = Mutex::new(Some(wait_release));
    let hook = move || {
        let wait_release = pause.lock().unwrap().take();
        if let Some(wait_release) = wait_release {
            entered.send(()).expect("schedule observer dropped");
            wait_release
                .recv_timeout(SCATTER_WAIT)
                .expect("schedule hook was not released");
        }
    };
    (hook, wait_entered, release)
}
