use super::{AdamW, Riemannion};
use crate::{Array, Error, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptimizerKind {
    #[default]
    AdamW,
    Riemannion,
}

impl OptimizerKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdamW => "adamw",
            Self::Riemannion => "riemannion",
        }
    }
}

impl std::str::FromStr for OptimizerKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "adamw" => Ok(Self::AdamW),
            "riemannion" => Ok(Self::Riemannion),
            _ => Err(Error::InvalidArgument(
                "--optimizer expects adamw or riemannion".into(),
            )),
        }
    }
}

#[derive(Clone)]
pub enum TrainerOptimizer {
    AdamW(AdamW),
    Riemannion(Riemannion),
}

impl TrainerOptimizer {
    pub fn kind(&self) -> OptimizerKind {
        match self {
            Self::AdamW(_) => OptimizerKind::AdamW,
            Self::Riemannion(_) => OptimizerKind::Riemannion,
        }
    }

    pub fn adamw(&self) -> Option<&AdamW> {
        match self {
            Self::AdamW(o) => Some(o),
            Self::Riemannion(_) => None,
        }
    }

    pub fn adamw_mut(&mut self) -> Option<&mut AdamW> {
        match self {
            Self::AdamW(o) => Some(o),
            Self::Riemannion(_) => None,
        }
    }

    pub fn riemannion(&self) -> Option<&Riemannion> {
        match self {
            Self::AdamW(_) => None,
            Self::Riemannion(o) => Some(o),
        }
    }

    pub fn riemannion_mut(&mut self) -> Option<&mut Riemannion> {
        match self {
            Self::AdamW(_) => None,
            Self::Riemannion(o) => Some(o),
        }
    }

    pub fn lr(&self) -> f32 {
        match self {
            Self::AdamW(o) => o.lr,
            Self::Riemannion(o) => o.lr,
        }
    }

    pub fn set_lr(&mut self, lr: f32) {
        match self {
            Self::AdamW(o) => o.lr = lr,
            Self::Riemannion(o) => o.lr = lr,
        }
    }

    pub fn steps(&self) -> u32 {
        match self {
            Self::AdamW(o) => o.steps(),
            Self::Riemannion(o) => o.steps(),
        }
    }

    pub fn momentum(&self) -> &[Array] {
        match self {
            Self::AdamW(o) => o.moments().0,
            Self::Riemannion(o) => o.momentum(),
        }
    }

    pub fn state(&self) -> Vec<&Array> {
        match self {
            Self::AdamW(o) => o.state(),
            Self::Riemannion(o) => o.momentum().iter().collect(),
        }
    }

    pub(crate) fn stage_step(
        &self,
        params: &[Array],
        grads: &[Array],
    ) -> Result<(Self, Vec<Array>)> {
        let mut candidate = self.clone();
        let updated = match &mut candidate {
            Self::AdamW(o) => o.step(params, grads)?,
            Self::Riemannion(o) => o.step_pairs(params, grads)?,
        };
        Ok((candidate, updated))
    }
}
