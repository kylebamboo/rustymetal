//! Host-only Exact sequence routes using borrowed C3 bank factor handles.

use super::{LoraAdapter, Module};
use crate::eval::step_control::SlotControl;
use crate::{Array, Device, Dtype, Error, Result};

const VERSION: u32 = 1;
pub(crate) const ROLES: usize = 3;
pub(crate) const INVALID_SEQUENCE_BANK: &str = "invalid sequence adapter bank";

pub(crate) struct SequenceBank<'a> {
    version: u32,
    generation: u32,
    width: u32,
    rows: u32,
    offsets: [u32; ROLES],
    roles: [usize; ROLES],
    routes: [SlotControl; ROLES],
    heads: [&'a LoraAdapter; 2],
}

impl<'a> SequenceBank<'a> {
    pub(crate) fn new(
        generation: u32,
        width: usize,
        roles: [usize; ROLES],
        heads: [&'a LoraAdapter; 2],
        layers: usize,
        device: Device,
    ) -> Result<Self> {
        let width = u32::try_from(width).map_err(|_| invalid())?;
        let rows = width
            .checked_mul(ROLES as u32)
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        let mut sorted = roles;
        sorted.sort_unstable();
        if sorted != [0, 1, 2]
            || heads
                .iter()
                .any(|head| !head.supports_dense_decode_bank() || head.layers.len() != layers)
        {
            return Err(invalid());
        }
        for head in heads {
            for layer in head.layers.iter().flatten().flatten() {
                let [rank, _] = *layer.a.shape() else {
                    return Err(invalid());
                };
                if rank == 0
                    || layer.b.ndim() != 2
                    || layer.b.shape()[1] != rank
                    || !layer.scale.is_finite()
                    || [&layer.a, &layer.b].iter().any(|a| {
                        a.device() != device
                            || a.dtype() != Dtype::F32
                            || u32::try_from(a.size()).is_err()
                    })
                {
                    return Err(invalid());
                }
            }
        }
        let mut routes = [SlotControl::default(); ROLES];
        for (&role, route) in roles.iter().zip(&mut routes) {
            if role < 2 {
                route
                    .set_lora_heads(&[(role as u16, 1.0)])
                    .map_err(|_| invalid())?;
            }
        }
        Ok(Self {
            version: VERSION,
            generation,
            width,
            rows,
            offsets: [0, width, 2 * width],
            roles,
            routes,
            heads,
        })
    }

    pub(crate) fn validate(&self, width: usize, generation: u32) -> Result<()> {
        if self.version != VERSION
            || self.generation != generation
            || self.width as usize != width
            || self.width.checked_mul(ROLES as u32) != Some(self.rows)
            || self.offsets != [0, self.width, 2 * self.width]
        {
            return Err(invalid());
        }
        Ok(())
    }

    pub(crate) fn check_model(&self, model: &crate::nn::LlamaModel) -> Result<()> {
        self.heads
            .iter()
            .try_for_each(|head| head.check_model(model).map_err(|_| invalid()))
    }

    pub(crate) fn offsets_by_role(&self) -> [usize; ROLES] {
        let mut offsets = [0; ROLES];
        for (&role, &offset) in self.roles.iter().zip(&self.offsets) {
            offsets[role] = offset as usize;
        }
        offsets
    }

    pub(crate) fn adapt(
        &self,
        layer: usize,
        module: Module,
        x: &Array,
        base: Array,
    ) -> Result<Array> {
        let [batch, width, _] = *x.shape() else {
            return Err(invalid());
        };
        if batch != ROLES
            || width != self.width as usize
            || base.ndim() != 3
            || base.shape()[..2] != x.shape()[..2]
            || base.device() != x.device()
        {
            return Err(invalid());
        }
        let heads = self.heads.map(|head| head.get(layer, module));
        if heads.iter().all(Option::is_none) {
            return Ok(base);
        }
        let mut parts = Vec::with_capacity(ROLES);
        for (row, route) in self.routes.iter().enumerate() {
            let view = base.try_slice(0, row, row + 1)?;
            let scale = route.lora_head_scale[0];
            if scale == 0.0 {
                parts.push(view);
                continue;
            }
            if scale.to_bits() != 1.0f32.to_bits() {
                return Err(invalid());
            }
            let head = heads
                .get(usize::from(route.lora_head_idx[0]))
                .ok_or_else(invalid)?;
            let out = if let Some(projection) = head {
                let x = x.try_slice(0, row, row + 1)?.try_astype(Dtype::F32)?;
                projection.apply(&x, &view)?
            } else {
                view
            };
            parts.push(out);
        }
        let refs: Vec<_> = parts.iter().collect();
        Array::try_concatenate(&refs, 0)
    }
}

pub(crate) fn invalid() -> Error {
    Error::InvalidArgument(INVALID_SEQUENCE_BANK.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::LoraLayer;

    #[test]
    fn true_rank_chain_and_inactive_routes_preserve_raw_bits() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&path, Device::Cpu)?.load_model()?;
        let devices = if cfg!(target_os = "macos") {
            &[Device::Cpu, Device::Gpu][..]
        } else {
            &[Device::Cpu][..]
        };
        for &device in devices {
            let a = Array::from_slice(&[1.0, 1.0, 1.0], &[1, 3], device)?;
            let make = |scale| -> Result<LoraAdapter> {
                let mut slots = std::array::from_fn(|_| None);
                slots[Module::Q.index()] = Some(LoraLayer::new(
                    a.clone(),
                    Array::from_slice(&[1.0, 1.0], &[2, 1], device)?,
                    scale,
                ));
                Ok(LoraAdapter::from_lowrank_layers(&model, vec![slots]))
            };
            let policy = make(1.0)?;
            let prm = make(0.0)?;
            let x = Array::from_slice(
                &[
                    16_777_216.0,
                    1.0,
                    -16_777_216.0,
                    16_777_216.0,
                    1.0,
                    -16_777_216.0,
                    f32::INFINITY,
                    1.0,
                    1.0,
                    f32::INFINITY,
                    1.0,
                    1.0,
                    f32::NAN,
                    0.0,
                    0.0,
                    f32::NAN,
                    0.0,
                    0.0,
                ],
                &[3, 2, 3],
                device,
            )?;
            let raw = [0x8000_0000, 0x7fc0_0123, 0x7fc0_0234, 0x8000_0000];
            let base = Array::from_slice(
                &[
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    f32::from_bits(raw[0]),
                    f32::from_bits(raw[1]),
                    f32::from_bits(raw[2]),
                    f32::from_bits(raw[3]),
                    f32::from_bits(raw[0]),
                    f32::from_bits(raw[1]),
                    f32::from_bits(raw[2]),
                    f32::from_bits(raw[3]),
                ],
                &[3, 2, 2],
                device,
            )?
            .try_transpose(&[0, 2, 1])?;
            let mut bank = SequenceBank::new(7, 2, [0, 1, 2], [&policy, &prm], 1, device)?;
            let out = bank.adapt(0, Module::Q, &x, base.clone())?.to_bits()?;
            assert_eq!(&out[..4], &[1.0f32.to_bits(); 4]);
            let stock = prm
                .get(0, Module::Q)
                .ok_or_else(invalid)?
                .apply(&x.try_slice(0, 1, 2)?, &base.try_slice(0, 1, 2)?)?
                .to_bits()?;
            assert!(stock.iter().all(|&bits| f32::from_bits(bits).is_nan()));
            assert_eq!(&out[4..8], stock);
            let expected = base.to_bits()?;
            assert_eq!(&out[8..], &expected[8..]);
            bank.routes[1].lora_head_scale[0] = -0.0;
            assert_eq!(
                &bank.adapt(0, Module::Q, &x, base.clone())?.to_bits()?[4..],
                &expected[4..]
            );
            assert_eq!(bank.adapt(0, Module::V, &x, base)?.to_bits()?, expected);
            assert!(bank.validate(2, 6).is_err());
        }
        Ok(())
    }
}
