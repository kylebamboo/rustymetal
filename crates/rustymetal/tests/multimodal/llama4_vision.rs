use super::llama4_fixture::*;
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType as Ty, Value};
use rustymetal::image::RgbImage;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::mmproj::inspect_header;
use rustymetal::serve::chat::{ChatMessage, encode_chat_messages, encode_cli_chat_prompt};
use rustymetal::vision::{self, ProjectorKind, VisionModel};
use rustymetal::{Device, Dtype, Error, ExecMode, Result};

fn refused<T>(r: Result<T>, want: &str) {
    let err = r.err().expect("expected refusal");
    match err {
        Error::Format(s) | Error::Unsupported(s) | Error::InvalidArgument(s) => assert_eq!(s, want),
        other => panic!("unexpected error {other}"),
    }
}

#[test]
fn llama4_vision_exact_prefill_and_layout() -> Result<()> {
    let dir = TmpPath::dir("llama4-vision", "exact");
    let (llm, mm) = (dir.join("host.gguf"), dir.join("mmproj.gguf"));
    host(&llm, None)?;
    for ty in [Ty::F32, Ty::BF16, Ty::Q8_0] {
        projector(&mm, ty, &[], VIT_TENSORS)?;
        let mut cpu = Vec::new();
        for dev in [Device::Cpu, Device::Gpu] {
            let (mut model, tok) = load(&llm, dev)?;
            let mappings = rustymetal::weight_file_mappings_created();
            let store = vision::attach(&mut model, &tok, &mm, ExecMode::Exact, (None, None))?;
            assert_eq!(rustymetal::weight_file_mappings_created(), mappings);
            assert!(!store.is_vision_loaded());
            assert_eq!(store.vision_resident_bytes(), 0);
            let vm = VisionModel::load(&mm, dev)?;
            for (case, side) in [S, 2 * S].into_iter().enumerate() {
                let img = image(side, side);
                let direct = store.encode_image(&img)?;
                assert!(store.is_vision_loaded() && store.vision_resident_bytes() > 0);
                let (tw, th) = vm.config.target(side, side)?;
                assert_eq!((tw, th), (side, side));
                let n = vm.config.tokens_for(tw, th);
                assert_eq!((direct.nx, direct.ny), (if side == S { 5 } else { 25 }, 1));
                assert_eq!(direct.embeds.shape(), [n, D]);
                assert_eq!(direct.embeds.dtype(), Dtype::F32);
                let (mut pending, mut tokens) = store.prepare(&bmp(&img))?;
                assert_eq!(pending.image, img);
                assert_eq!(pending.thumbnail.is_some(), side > S);
                assert_eq!(tokens.len(), n);
                store.ensure(&mut pending)?;
                let actual = pending.entry.as_ref().unwrap().embeds.to_bits()?;
                assert_eq!(direct.embeds.to_bits()?, actual);

                let mut tiles = Vec::new();
                for y in (0..side).step_by(S) {
                    for x in (0..side).step_by(S) {
                        let mut pixels = Vec::new();
                        for yy in y..y + S {
                            let i = (yy * side + x) * 3;
                            pixels.extend_from_slice(&img.pixels[i..i + S * 3]);
                        }
                        tiles.push(RgbImage { width: S as u32, height: S as u32, pixels });
                    }
                }
                if let Some(thumb) = pending.thumbnail {
                    tiles.push(thumb);
                }
                let ts: Vec<_> = vm.encode_tiles(&tiles)?.iter().map(|a| a.to_bits().unwrap()).collect();
                let sep = |i| model.embed.forward(&[i], dev).unwrap().to_bits().unwrap();
                let (x, y, im) = (sep(7), sep(8), sep(9));
                let expected = if ts.len() == 1 {
                    [&im[..], &ts[0]].concat()
                } else {
                    [&ts[0][..], &x, &ts[1], &y, &ts[2], &x, &ts[3], &y, &im, &ts[4]].concat()
                };
                assert_eq!(actual, expected);
                tokens.insert(0, 0);
                tokens.extend([1, 2, 3]);
                let full = model.forward(&tokens, &mut model.new_cache(), false)?.to_bits()?;
                let mut cache = model.new_cache_with(KvCacheConfig { prefill_chunk: Some(3), ..Default::default() })?;
                assert_eq!(full, model.forward(&tokens, &mut cache, false)?.to_bits()?, "{ty:?} {dev:?}");
                if dev == Device::Cpu {
                    cpu.push((actual, full));
                } else {
                    assert_eq!((&actual, &full), (&cpu[case].0, &cpu[case].1), "{ty:?} {side}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn llama4_vision_config_and_tensor_refusals() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "refusals.gguf");
    for (key, val, msg) in [
        ("clip.vision.image_size", Value::U32(15), "mmproj: llama4 image_size 15 out of range 1..=2048 or not divisible by patch_size 4"),
        ("clip.vision.image_size", Value::U32(0), "mmproj: llama4 image_size 0 out of range 1..=2048 or not divisible by patch_size 4"),
        ("clip.vision.image_size", Value::U32(2052), "mmproj: llama4 image_size 2052 out of range 1..=2048 or not divisible by patch_size 4"),
        ("clip.vision.projector.scale_factor", Value::U32(3), "mmproj: llama4 grid_side 4 is not divisible by pixel_shuffle scale 3"),
        ("clip.vision.projector.scale_factor", Value::U32(0), "mmproj: llama4 grid_side 4 is not divisible by pixel_shuffle scale 0"),
        ("clip.vision.attention.head_count", Value::U32(16), "mmproj: llama4 head_dim 2 must be a positive multiple of 4 for 2D RoPE"),
        ("clip.vision.image_max_tiles", Value::U32(17), "mmproj: llama4 max_tiles 17 out of range 1..=16"),
        (
            "clip.vision.image_std",
            Value::Array(ArrayValue::F32(vec![0.0, 1.0, 1.0])),
            "mmproj: clip.vision.image_mean/image_std must be finite with std > 0",
        ),
        (
            "clip.vision.image_mean",
            Value::Array(ArrayValue::F32(vec![f32::NAN, 1.0, 1.0])),
            "mmproj: clip.vision.image_mean/image_std must be finite with std > 0",
        ),
        ("clip.use_silu", Value::Bool(true), "mmproj: clip.use_silu=true is not supported for llama4"),
        ("clip.use_gelu", Value::Bool(false), "mmproj: QuickGELU (clip.use_gelu=false) is not supported"),
    ] {
        projector(&mm, Ty::F32, &[(key, val)], VIT_TENSORS)?;
        refused(VisionModel::load(&mm, Device::Cpu), msg);
    }
    for &(name, want) in VIT_TENSORS {
        // The independent output width of mlp.1 / mlp.2 comes from their measured row count.
        let mut wrong = want.to_vec();
        *wrong.last_mut().unwrap() += 1;
        let mut tensors = VIT_TENSORS.to_vec();
        tensors.iter_mut().find(|(n, _)| *n == name).unwrap().1 = &wrong;
        projector(&mm, Ty::F32, &[], &tensors)?;
        refused(VisionModel::load(&mm, Device::Cpu), &format!("mmproj: {name} has shape {wrong:?}, expected {want:?}"));
    }
    projector(&mm, Ty::F32, &[], VIT_TENSORS)?;
    let mut vm = VisionModel::load(&mm, Device::Cpu)?;
    refused(vm.encode_sized(&image(S, S)), "mmproj: llama4 separator embeddings not attached (attach via vision::attach or call encode_tiles)");
    refused(
        vm.set_token_limits(Some(1), None),
        "--image-min-tokens is not supported by the llama4 projector (tiles use fixed image_size; use --image-max-tokens)",
    );
    refused(vm.set_token_limits(None, Some(4)), "--image-max-tokens (4) is below one llama4 tile (5 tokens)");
    vm.set_token_limits(None, Some(24))?;
    assert_eq!(vm.config.target(2 * S, 2 * S)?, (S, S));
    vm.set_token_limits(None, Some(25))?;
    assert_eq!(vm.config.target(2 * S, 2 * S)?, (2 * S, 2 * S));

    let mut large = vm.config.clone();
    large.patch_size = 128;
    large.size.align = 2048;
    large.size.min_pixels = 2048 * 2048;
    large.size.max_pixels = 16 * large.size.min_pixels;
    refused(large.target(8192, 8192), "llama4 image canvas 8192x8192 (67108864 pixels) exceeds MAX_PIXELS (33554432)");

    let mut flat = VIT_TENSORS.to_vec();
    flat[0].1 = &[D, 3 * P * P];
    projector(&mm, Ty::F32, &[], &flat)?;
    let vm = VisionModel::load(&mm, Device::Cpu)?;
    assert_eq!(vm.encode_tiles(&[image(S, S)])?[0].shape(), [4, D]);
    Ok(())
}

#[test]
fn llama4_vision_accepts_explicit_erf_gelu() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "erf-gelu.gguf");
    projector(&mm, Ty::F32, &[("clip.use_gelu", Value::Bool(false)), ("clip.use_gelu_erf", Value::Bool(true))], VIT_TENSORS)?;
    assert_eq!(inspect_header(&mm)?.vision_projector_type.as_deref(), Some("llama4"));
    VisionModel::load(&mm, Device::Cpu)?;
    Ok(())
}

#[test]
fn llama4_vision_header_refuses_unsupported_activations() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "activation-refusals.gguf");
    let quick_gelu_msg = "mmproj: QuickGELU (clip.use_gelu=false) is not supported";
    for (overrides, msg) in [
        (&[("clip.use_silu", Value::Bool(true))][..], "mmproj: clip.use_silu=true is not supported for llama4"),
        (&[("clip.use_gelu", Value::Bool(false))][..], quick_gelu_msg),
        (&[("clip.use_gelu", Value::Bool(false)), ("clip.use_gelu_erf", Value::Bool(false))][..], quick_gelu_msg),
    ] {
        projector(&mm, Ty::F32, overrides, &[])?;
        assert!(matches!(inspect_header(&mm), Err(Error::Unsupported(s)) if s == msg));
    }
    Ok(())
}

#[test]
fn llama4_vision_rejects_oversized_tile_metadata() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "oversized-tile.gguf");
    projector(&mm, Ty::F32, &[("clip.vision.image_size", Value::U32(1024))], &[])?;
    assert!(matches!(
        VisionModel::load(&mm, Device::Cpu),
        Err(Error::Format(s)) if s == "mmproj: one llama4 tile needs 16385 tokens, exceeding MAX_MEDIA_TOKENS (8192)"
    ));
    Ok(())
}

#[test]
fn llama4_vision_guards_invalid_manual_sizing() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "manual-sizing.gguf");
    projector(&mm, Ty::F32, &[], VIT_TENSORS)?;
    let vm = VisionModel::load(&mm, Device::Cpu)?;
    for (patch, merge) in [(0, vm.config.n_merge), (vm.config.patch_size, 0)] {
        let mut config = vm.config.clone();
        config.patch_size = patch;
        config.n_merge = merge;
        assert_eq!(config.tokens_for(S, S), 0);
    }
    let size = vm.config.size;
    for (align, min_pixels, max_pixels) in [(0, size.min_pixels, size.max_pixels), (size.align, 0, size.max_pixels), (size.align, size.min_pixels, size.min_pixels - 1)] {
        let mut config = vm.config.clone();
        config.size.align = align;
        config.size.min_pixels = min_pixels;
        config.size.max_pixels = max_pixels;
        assert!(matches!(config.target(S, S), Err(Error::InvalidArgument(s)) if s == "invalid llama4 image sizing rule"));
    }
    Ok(())
}

#[test]
fn llama4_vision_host_refusals_and_chat() -> Result<()> {
    let dir = TmpPath::dir("llama4-vision", "chat");
    let (llm, mm) = (dir.join("host.gguf"), dir.join("mmproj.gguf"));
    host(&llm, None)?;
    projector(&mm, Ty::F32, &[], VIT_TENSORS)?;
    let (mut model, tok) = load(&llm, Device::Cpu)?;
    let l4 = model.llama4.take();
    refused(
        vision::attach(&mut model, &tok, &mm, ExecMode::Exact, (None, None)),
        "--mmproj: a Llama4 projector does not belong to this model architecture",
    );
    model.llama4 = l4;
    let pixtral = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pixtral_tiny/mmproj.gguf");
    refused(
        vision::attach(&mut model, &tok, &pixtral, ExecMode::Exact, (None, None)),
        "--mmproj: a Pixtral projector does not belong to this model architecture",
    );
    refused(
        vision::load_store_for_encoder(&mm, Device::Cpu, ExecMode::Exact, (None, None), D, &tok),
        "--mmproj: a Llama4 projector is not supported on a bidirectional encoder model",
    );
    assert_eq!(rustymetal::mmproj::inspect_header(&mm)?.vision_projector_type.as_deref(), Some("llama4"));
    let meta = rustymetal::mmproj::read_model_metadata(&llm, D + 1);
    refused(
        rustymetal::mmproj::classify_and_validate(std::slice::from_ref(&mm.to_path_buf()), &meta, true),
        "--mmproj: vision projection_dim 32 != model hidden_size 33",
    );
    model.config.hidden_size = D + 1;
    refused(vision::attach(&mut model, &tok, &mm, ExecMode::Exact, (None, None)), "--mmproj: projector output width 32 != model hidden size 33");
    model.config.hidden_size = D;
    for t in VISION_TOKENS {
        let missing = dir.join("missing.gguf");
        host(&missing, Some(t))?;
        let (mut m, tok) = load(&missing, Device::Cpu)?;
        refused(vision::attach(&mut m, &tok, &mm, ExecMode::Exact, (None, None)), &format!("--mmproj: the tokenizer has no {t} token"));
        assert!(m.media.is_none());
    }
    let store = vision::attach(&mut model, &tok, &mm, ExecMode::Exact, (None, None))?;
    let (mut pending, ids) = store.prepare(&bmp(&image(S, S)))?;
    store.ensure(&mut pending)?;
    refused(model.hidden_states_batch(&[ids[0], 1], 2), "llama4: batched (b > 1) multimodal forward is not supported");

    let marker = ProjectorKind::Llama4.prompt_marker();
    let content = format!("{} {marker}", VISION_TOKENS.join(" "));
    let messages = [ChatMessage { role: "user".into(), content: content.clone(), reasoning: String::new(), cache_prefix_bytes: None }];
    let built_in = encode_chat_messages(&tok, &messages, false, false)?.tokens;
    let jinja = encode_cli_chat_prompt(&tok, false, None, &content, Some(rustymetal::tokenizer::jinja::presets::PRESET_LLAMA4), None)?.unwrap();
    for mut tokens in [built_in, jinja] {
        let media_ids: Vec<_> = VISION_TOKENS.iter().map(|t| tok.token_to_id(t).unwrap()).collect();
        assert_eq!(tokens.iter().copied().filter(|id| media_ids.contains(id)).collect::<Vec<_>>(), media_ids[..3]);
        rustymetal::serve::media::splice(&mut tokens, media_ids[1], std::slice::from_ref(&ids), &mut [])?;
        model.forward(&tokens, &mut model.new_cache(), true)?.eval()?;
    }
    Ok(())
}

#[path = "llama4_vision_oracle.rs"]
mod oracle;

#[test]
fn llama4_vision_fast_d88_uses_t2_attention() -> Result<()> {
    let mm = TmpPath::new("llama4-vision", "d88.gguf");
    let dims: Vec<Vec<_>> = VIT_TENSORS
        .iter()
        .map(|(_, dims)| {
            dims.iter()
                .map(|&d| match d {
                    D => 88,
                    v if v == 4 * D => 4 * 88,
                    v => v,
                })
                .collect()
        })
        .collect();
    let tensors: Vec<_> = VIT_TENSORS.iter().zip(&dims).map(|(&(name, _), dims)| (name, dims.as_slice())).collect();
    projector(
        &mm,
        Ty::F32,
        &[
            ("clip.vision.embedding_length", Value::U32(88)),
            ("clip.vision.attention.head_count", Value::U32(1)),
            ("clip.vision.feed_forward_length", Value::U32(88)),
            ("clip.vision.projection_dim", Value::U32(88)),
        ],
        &tensors,
    )?;
    let mut vm = VisionModel::load(&mm, Device::Gpu)?;
    vm.set_exec_mode(ExecMode::Fast);
    let _lock = crate::PROFILE_LOCK.lock().unwrap();
    let profile = crate::KernelProfileGuard::on();
    let rows = vm.encode_tiles(&[image(S, S)])?;
    assert_eq!(rows[0].shape(), [4, 88]);
    assert!(rows[0].to_vec()?.iter().all(|x| x.is_finite()));
    let stats = profile.drain();
    assert!(stats.iter().any(|(k, n, _)| k == "t1_flash_attn_t2_fallback" && *n == 1), "{stats:?}");
    assert!(!stats.iter().any(|(k, _, _)| k == "t1_flash_attn"), "{stats:?}");
    Ok(())
}

#[test]
fn llama4_vision_padding_thumbnail_and_tile_cap() -> Result<()> {
    let dir = TmpPath::dir("llama4-vision", "preprocess");
    let (llm, mm) = (dir.join("host.gguf"), dir.join("mmproj.gguf"));
    host(&llm, None)?;
    projector(&mm, Ty::F32, &[("clip.vision.image_max_tiles", Value::U32(2))], VIT_TENSORS)?;
    let model = attached(&llm, &mm, Device::Cpu)?;
    let store = model.media.as_ref().unwrap();
    let img = image(S + 3, S - 3);
    let (pending, ids) = store.prepare(&bmp(&img))?;
    assert_eq!((pending.image.width, pending.image.height), (2 * S as u32, S as u32));
    assert_eq!(ids.len(), 15);
    for (i, row) in pending.image.pixels.as_chunks::<{ 2 * S * 3 }>().0.iter().enumerate() {
        if i < img.height as usize {
            let bytes = img.width as usize * 3;
            assert_eq!(&row[..bytes], &img.pixels[i * bytes..(i + 1) * bytes]);
            assert!(row[bytes..].iter().all(|&v| v == 0));
        } else {
            assert!(row.iter().all(|&v| v == 0));
        }
    }
    use vision::preprocess::{Filter, resize};
    assert_eq!(pending.thumbnail.unwrap(), resize(&img, S, S, Filter::Bilinear)?);
    assert_eq!(store.config().unwrap().target(2 * S, 2 * S)?, (S, S));
    Ok(())
}
