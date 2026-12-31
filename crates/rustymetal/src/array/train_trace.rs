//! Diagnostic-only producer scopes. Tags carry no graph handles and never participate in
//! primitive identity, fusion planning, or scheduling.
use super::{Array, AttnMask, Dtype, Prim, ViewKind};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

/// The guarded 3A/3B Fast BF16 buffers require 16-byte alignment, measured in elements.
pub(crate) const BF16_OFFSET_ALIGNMENT_ELEMS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Forward,
    Replay,
    Backward,
    Optimizer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Head {
    pub tied: bool,
    pub rows: (usize, usize),
    pub hidden: usize,
    pub vocab: usize,
    pub exact: bool,
    pub fast: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadOp {
    Projection,
    Post,
    Tail,
    HiddenGradient,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attention {
    pub layer: usize,
    pub mask: AttnMask,
    pub dim: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub batch: usize,
    pub dtype: Dtype,
    pub resident: bool,
    pub eligible: bool,
    pub scale_bits: u32,
    pub query: (usize, usize),
    pub keys: (usize, usize),
}

pub(crate) type AttentionRange = ((usize, usize), (usize, usize));

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Other,
    Unknown,
    Decoder(usize),
    Moe(usize),
    Head(Head, HeadOp),
    /// At least one eligible Exact tail contributed, with no exclusive tail owner.
    AmbiguousHeadTailJoin,
    AttentionForward(Attention),
    AttentionScores(Attention),
    AttentionValue(Attention),
    AttentionGqa(Attention),
    AttentionFold(Attention, Arc<[AttentionRange]>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tag {
    pub step: u64,
    pub phase: Phase,
    pub role: Role,
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Tag>>> = const { RefCell::new(None) };
}

/// A producer scope can only be restored on its originating thread.
pub(crate) struct Scope(Option<Option<Arc<Tag>>>, std::marker::PhantomData<Rc<()>>);

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(prev) = self.0.take() {
            CURRENT.with(|c| c.replace(prev));
        }
    }
}

pub(crate) fn current() -> Option<Arc<Tag>> {
    CURRENT.with(|c| c.borrow().clone())
}

pub(crate) fn owner() -> Option<u64> {
    CURRENT.with(|c| c.borrow().as_ref().map(|tag| tag.step))
}

impl Scope {
    fn enter(tag: Arc<Tag>) -> Self {
        Self(
            Some(CURRENT.with(|c| c.replace(Some(tag)))),
            std::marker::PhantomData,
        )
    }

    pub(crate) fn step(step: u64) -> Self {
        Self::enter(Arc::new(Tag {
            step,
            phase: Phase::Forward,
            role: Role::Other,
        }))
    }

    pub(crate) fn with(f: impl FnOnce(&mut Tag)) -> Self {
        let Some(mut tag) = current() else {
            return Self(None, std::marker::PhantomData);
        };
        f(Arc::make_mut(&mut tag));
        Self::enter(tag)
    }
}

pub(crate) fn phase(phase: Phase) -> Scope {
    Scope::with(|tag| {
        tag.phase = phase;
        tag.role = Role::Other;
    })
}

pub(crate) fn role(role: Role) -> Scope {
    Scope::with(|tag| tag.role = role)
}

pub(crate) fn derivative(node: &Array, prim: Prim, inputs: &[Array]) -> Scope {
    Scope::with(|tag| {
        tag.phase = Phase::Backward;
        tag.role = match node
            .0
            .train_trace
            .as_deref()
            .filter(|p| p.step == tag.step)
            .map(|p| &p.role)
        {
            Some(producer @ (Role::AttentionScores(a) | Role::AttentionValue(a))) => match prim {
                Prim::View
                    if matches!(node.view_kind(), Some(ViewKind::Broadcast))
                        && inputs
                            .first()
                            .is_some_and(|x| x.ndim() == 5 && x.shape()[2] == 1)
                        && node.ndim() == 5
                        && node.shape()[2] > 1
                        && node.strides()[2] == 0 =>
                {
                    Role::AttentionGqa(*a)
                }
                Prim::Matmul | Prim::Binary(_) | Prim::Softmax => {
                    // These are the score/softmax VJPs and the four gradient GEMMs.
                    // The matmul wrapper broadcasts operands before creating the GEMM;
                    // the corresponding View VJP above owns the GQA fold.
                    producer.clone()
                }
                _ => Role::Other,
            },
            Some(role) => role.clone(),
            None => Role::Unknown,
        };
    })
}
