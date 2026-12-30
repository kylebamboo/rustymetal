use crate::gguf_writer::TmpPath;
use crate::llama4_fixture::*;
use rustymetal::alloc::{clear_cache, owned_bytes, peak_owned_bytes, reset_peak};
use rustymetal::gguf::GgmlType;
use rustymetal::{Device, Result};

#[test]
fn llama4_mmproj_zero_leak() -> Result<()> {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("llama4-vision", "alloc");
    let (llm, mm) = (dir.join("host.gguf"), dir.join("mmproj.gguf"));
    host(&llm, None)?;
    projector(&mm, GgmlType::F32, &[], VIT_TENSORS)?;
    clear_cache();
    assert_eq!(owned_bytes(), 0);
    {
        let model = attached(&llm, &mm, Device::Gpu)?;
        let store = model.media.as_ref().unwrap();
        // Compare per-image peaks with the projector already resident in both cases.
        drop(store.encode_image(&image(S, S))?);
        let peak = |side, tokens| -> Result<isize> {
            clear_cache();
            let base = owned_bytes();
            reset_peak();
            let emb = store.encode_image(&image(side, side))?;
            assert_eq!(emb.n_tokens(), tokens);
            assert!(emb.embeds.is_evaluated());
            Ok(peak_owned_bytes() - base)
        };
        let single = peak(S, 5)?;
        let multi = peak(4 * S, 85)?;
        assert!(multi < 3 * single, "single tile {single} bytes, 16 tiles + thumbnail {multi} bytes");
    }
    clear_cache();
    assert_eq!(owned_bytes(), 0);
    Ok(())
}
