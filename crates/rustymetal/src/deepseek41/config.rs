use crate::rope::Scaling;

#[derive(Clone)]
pub(crate) struct Topology {
    pub window: usize,
    pub rope_dim: usize,
    pub compressed_base: f64,
    pub compressed_scaling: Scaling,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_top_k: usize,
    pub candidate: Option<Candidate>,
    pub hc: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub layers: Vec<Schedule>,
    pub image_id: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct Schedule {
    pub ratio: usize,
    pub kv: usize,
    pub index: usize,
    pub routed_clamp: f32,
    pub shared_clamp: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    pub source: usize,
    pub block: usize,
    pub top_k: usize,
}
