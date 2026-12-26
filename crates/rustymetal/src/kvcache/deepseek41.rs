use crate::Array;

#[derive(Clone, Default)]
pub(crate) struct LayerState {
    pub raw: Option<Array>,
    pub compressed: Option<Array>,
    pub index: Option<Array>,
    pub pending: Option<(Array, Array)>,
}

#[derive(Clone)]
pub(crate) struct DeepSeek41KvState {
    pub layers: Vec<LayerState>,
    pub prev: Vec<u32>,
}

impl DeepSeek41KvState {
    pub(crate) fn new(layers: usize) -> Self {
        Self {
            layers: vec![LayerState::default(); layers],
            prev: Vec::new(),
        }
    }

    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers.iter().flat_map(|l| {
            let (v, s) = l.pending.as_ref().map_or((None, None), |(v, s)| (Some(v), Some(s)));
            [l.raw.as_ref(), l.compressed.as_ref(), l.index.as_ref(), v, s]
                .into_iter()
                .flatten()
        })
    }
}

pub(crate) const PERSIST_ERROR: &str = "deepseek41: KV persistence (write_state/read_state) unsupported (Slice 1)";

pub(crate) const SPEC_ERROR: &str = "--draft-model needs an attention-only target: hybrid/recurrent models (Qwen3.5/Qwen4, Inkling-2, GLM-5, DeepSeek-V4.1) cannot rewind rejected drafts";

impl super::KvCache {
    pub(crate) fn check_deepseek41(&self, expected: bool) -> crate::Result<()> {
        if self.deepseek41.is_some() == expected {
            return Ok(());
        }
        Err(crate::Error::InvalidArgument(
            "deepseek41: cache architecture mismatch".into(),
        ))
    }
}
