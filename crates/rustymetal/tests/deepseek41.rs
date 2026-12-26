#![forbid(unsafe_code)]

use std::sync::atomic::Ordering;

use rustymetal::{Device, Error, Result, alloc, gguf, gguf_write, live_nodes};

#[path = "support/deepseek41.rs"]
mod fixture;
#[path = "support/tmp_path.rs"]
mod tmp_path;

#[test]
fn deepseek41_loaded_models_are_exact_for_half_dtypes_and_release_all_storage() -> Result<()> {
    let path = fixture::fixture("deepseek41-leaks", None, |_| {})?;
    for device in [Device::Gpu, Device::Cpu] {
        let model = gguf::Gguf::open(&*path, device)?.load_model()?;
        let mut cache = model.new_cache();
        model.forward(&[1, 2, 3], &mut cache, false)?.eval()?;
        model.forward(&[4, 5], &mut cache, true)?.eval()?;
        assert!(cache.bytes() > 0);
    }

    for ty in [gguf::GgmlType::F16, gguf::GgmlType::BF16] {
        let path = fixture::fixture_dtype("deepseek41-half", ty, None, |_| {})?;
        let cpu = gguf::Gguf::open(&*path, Device::Cpu)?.load_model()?;
        let gpu = gguf::Gguf::open(&*path, Device::Gpu)?.load_model()?;
        assert_eq!(cpu.activation_dtype(), gpu.activation_dtype());
        assert_eq!(ty.dtype(), Some(gpu.activation_dtype()));
        assert_eq!(
            cpu.forward(&[1, 2, 3], &mut cpu.new_cache(), false)?.to_bits()?,
            gpu.forward(&[1, 2, 3], &mut gpu.new_cache(), false)?.to_bits()?,
        );
    }
    alloc::clear_cache();
    assert_eq!(live_nodes(), 0);
    assert_eq!(alloc::live_buffers(), 0);
    assert_eq!(alloc::cached_bytes(), 0);
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(Ordering::SeqCst), 0);
    Ok(())
}
