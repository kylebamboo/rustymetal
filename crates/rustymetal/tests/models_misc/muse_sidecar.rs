use super::{SynthMuseOpts, TmpPath, write_synth_muse_gguf};

#[path = "../support/sidecar.rs"]
mod sidecar;

#[test]
fn sidecar_muse_scale_softcap_bf16_export_reload_and_greedy_parity() -> rustymetal::Result<()> {
    let tmp = TmpPath::dir("rustymetal_muse", "sidecar");
    let path = tmp.join("muse.gguf");
    write_synth_muse_gguf(&path, &SynthMuseOpts::dense());
    sidecar::train_and_verify(
        &path,
        &tmp.join("draft"),
        rustymetal::hf_to_gguf::OutputQuant::Bf16,
        &[1, 2, 3, 4, 5, 6],
    )
}
