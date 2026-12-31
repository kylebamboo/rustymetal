//! Tail-EMA configuration for the DPO trainer.

use super::{DpoTrainer, trainable};
use crate::lora::{EmaConfig, EmaState, UpdateFaultForTest};
use crate::nn::LlamaModel;
use crate::{Error, Result};

impl DpoTrainer {
    pub fn ema(&self) -> Option<&EmaState> {
        self.ema.as_ref()
    }
    pub fn enable_ema(&mut self, model: &LlamaModel, config: EmaConfig) -> Result<()> {
        self.no_pending()?;
        if self.dropout_step != 0 || self.opt.steps() != 0 {
            return Err(Error::InvalidArgument(
                "ema: cannot enable EMA after optimizer steps have completed".into(),
            ));
        }
        if self.ema.is_some() {
            return Err(Error::InvalidArgument(
                "ema: already enabled on this trainer".into(),
            ));
        }
        let t = trainable(model)?;
        self.ema = Some(EmaState::new_for_optimizer_params(
            config,
            &t.masters,
            self.opt.moments().0,
        )?);
        Ok(())
    }
    pub fn with_ema(mut self, model: &LlamaModel, config: EmaConfig) -> Result<Self> {
        self.enable_ema(model, config)?;
        Ok(self)
    }
    #[doc(hidden)]
    pub fn inject_update_fault_for_test(&mut self, fault: UpdateFaultForTest) {
        self.fault_for_test = Some(fault);
    }
}
