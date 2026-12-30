//! Exact host gather for an untied GGUF token embedding.

#![deny(unsafe_code)]

use crate::filemap::PleSource;
use crate::offload::OffloadWeightFormat;
use crate::{Array, Device, Dtype, Error, GgufFormat, Result};

#[derive(Clone)]
pub(crate) struct HostEmbedTable {
    source: PleSource,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    row_bytes: usize,
    format: OffloadWeightFormat,
    scales: Vec<f32>,
}

impl HostEmbedTable {
    pub(crate) fn new(
        source: PleSource,
        rows: usize,
        cols: usize,
        format: OffloadWeightFormat,
        scales: Vec<f32>,
    ) -> Result<Self> {
        let invalid = || {
            Error::InvalidArgument(
                "invalid host token embedding dimensions, format, or range".into(),
            )
        };
        if rows == 0
            || !matches!(
                format,
                OffloadWeightFormat::Dense(Dtype::F32 | Dtype::F16 | Dtype::BF16)
                    | OffloadWeightFormat::Gguf(_)
            )
        {
            return Err(invalid());
        }
        let row_bytes = format.row_bytes(cols).ok_or_else(invalid)?;
        let bytes = rows.checked_mul(row_bytes).ok_or_else(invalid)?;
        let available = match &source {
            PleSource::Mapped(map, start) => map.as_bytes().len().checked_sub(*start),
            PleSource::Owned(raw) => Some(raw.len()),
        };
        if available.is_none_or(|len| bytes > len) {
            return Err(invalid());
        }
        if format == OffloadWeightFormat::Gguf(GgufFormat::NVFP4)
            && !(matches!(scales.len(), 1) || scales.len() == rows)
        {
            return Err(Error::InvalidArgument(
                "invalid host token embedding NVFP4 scales".into(),
            ));
        }
        Ok(Self {
            source,
            rows,
            cols,
            row_bytes,
            format,
            scales,
        })
    }

    pub(crate) fn dtype(&self) -> Dtype {
        match self.format {
            OffloadWeightFormat::Dense(dt) => dt,
            _ => Dtype::F32,
        }
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        match &self.source {
            PleSource::Owned(raw) => raw.len(),
            PleSource::Mapped(..) => 0,
        }
    }

    fn row(&self, tok: usize) -> &[u8] {
        let lo = tok * self.row_bytes;
        let hi = lo + self.row_bytes;
        match &self.source {
            PleSource::Mapped(map, start) => &map.as_bytes()[start + lo..start + hi],
            PleSource::Owned(raw) => &raw[lo..hi],
        }
    }

    pub(crate) fn forward(&self, tokens: &[u32], f32_out: bool, device: Device) -> Result<Array> {
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= self.rows) {
            return Err(Error::InvalidArgument(format!("token id {token} >= vocabulary size {}", self.rows)));
        }
        let count = tokens
            .len()
            .checked_mul(self.cols)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or_else(|| {
                Error::InvalidArgument("host token embedding output size overflows".into())
            })?;
        if tokens.len() >= 2
            && let PleSource::Mapped(map, start) = &self.source
        {
            let page = map.page_size();
            let mut pages = tokens
                .iter()
                .map(|&token| {
                    let lo = *start + token as usize * self.row_bytes;
                    let hi = (lo + self.row_bytes).div_ceil(page).saturating_mul(page);
                    (lo / page * page, hi)
                })
                .collect::<Vec<_>>();
            pages.sort_unstable();
            if let Some((&first, tail)) = pages.split_first() {
                let (mut begin, mut end) = first;
                for &(lo, hi) in tail {
                    if lo <= end {
                        end = end.max(hi);
                    } else {
                        map.advise_willneed(begin, end - begin);
                        (begin, end) = (lo, hi);
                    }
                }
                map.advise_willneed(begin, end - begin);
            }
        }
        let shape = [tokens.len(), self.cols];
        let dt = self.dtype();
        if !f32_out && matches!(dt, Dtype::F16 | Dtype::BF16) {
            let mut out = vec![0u16; count];
            self.fill(tokens, &mut out, |tok, dst| {
                for (o, &word) in dst.iter_mut().zip(self.row(tok).as_chunks::<2>().0) {
                    *o = u16::from_le_bytes(word);
                }
                Ok(())
            })?;
            return Array::from_bits16(&out, &shape, dt, device);
        }
        let mut out = vec![0.0f32; count];
        self.fill(tokens, &mut out, |tok, dst| {
            let row = self.row(tok);
            if self.format == OffloadWeightFormat::Dense(Dtype::F32) {
                for (o, &word) in dst.iter_mut().zip(row.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(word);
                }
                return Ok(());
            }
            let scale = self
                .scales
                .get(if self.scales.len() == 1 { 0 } else { tok })
                .copied();
            self.format.decode_row_f32(dst, row, scale)
        })?;
        Array::from_slice(&out, &shape, device)
    }

    fn fill<T: Send>(
        &self,
        tokens: &[u32],
        output: &mut [T],
        decode: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        let decode_rows = |tokens: &[u32], output: &mut [T]| {
            for (&tok, row) in tokens.iter().zip(output.chunks_exact_mut(self.cols)) {
                decode(tok as usize, row)?;
            }
            Ok(())
        };
        if tokens.len() < 16 {
            return decode_rows(tokens, output);
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16);
        let per_worker = tokens.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = tokens
                .chunks(per_worker)
                .zip(output.chunks_mut(per_worker * self.cols))
                .map(|(tokens, output)| scope.spawn(move || decode_rows(tokens, output)))
                .collect();
            let mut result = Ok(());
            for job in jobs {
                let done = job.join().unwrap_or_else(|_| {
                    Err(Error::Internal(
                        "host token embedding worker panicked".into(),
                    ))
                });
                result = result.and(done);
            }
            result
        })
    }
}
