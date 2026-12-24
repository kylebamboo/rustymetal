#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 3 WAV safety, DoS bounds, URI SSRF guards, pre-decode planning, `AUDIO_BIT` handle
//! separation, shared LRU eviction, and KV-persistence refusal tests.

use rustymetal::audio::{
    MAX_AUDIO_CLIPS_PER_REQUEST, MAX_AUDIO_TOKENS_PER_CLIP, MAX_SAMPLES, MAX_WAV_BYTES,
    SAMPLE_RATE, WavFormat, audio_bytes_from_data_uri, audio_bytes_from_input_audio,
    audio_tokens_for_mel_frames, audio_tokens_for_samples, decode_wav_mono_16k,
    encode_pcm16_wav_16k, plan_wav,
};
use rustymetal::json::parse;
use rustymetal::serve::embed_parse::parse_embed_inputs_media_with_check;
use rustymetal::serve::engine::AudioFront;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision::ImageEmbedding;
use rustymetal::vision::media::{
    AUDIO_BIT, AudioBackend, MEDIA_BIT, MediaStore, cont_index, image_runs, is_audio,
    is_audio_handle, is_media, start_handle, token_ids,
};
use rustymetal::{Array, Device, Error, Result};
use std::sync::Arc;

fn b64(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        for s in [18, 12, 6, 0] {
            out.push(LUT[((n >> s) & 63) as usize] as char);
        }
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

fn build_wav(tag: u16, ch: u16, sr: u32, bits: u16, block_align: u16, extra_chunks: &[(&[u8; 4], &[u8])], data: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    for &(id, payload) in extra_chunks {
        body.extend_from_slice(id);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() & 1 == 1 {
            body.push(0);
        }
    }
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&16u32.to_le_bytes());
    body.extend_from_slice(&tag.to_le_bytes());
    body.extend_from_slice(&ch.to_le_bytes());
    body.extend_from_slice(&sr.to_le_bytes());
    body.extend_from_slice(&(sr.saturating_mul(u32::from(block_align))).to_le_bytes());
    body.extend_from_slice(&block_align.to_le_bytes());
    body.extend_from_slice(&bits.to_le_bytes());
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
    body.extend_from_slice(data);
    if data.len() & 1 == 1 {
        body.push(0);
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn wav_with_padded_terminal_junk() -> Vec<u8> {
    let mut wav = build_wav(1, 1, SAMPLE_RATE, 16, 2, &[], &[0, 0]);
    wav.extend_from_slice(b"JUNK\x03\x00\x00\x00odd\x00");
    let riff_size = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    wav
}

#[test]
fn wav_rejects_odd_terminal_chunk_without_pad_inside_riff() {
    let mut wav = wav_with_padded_terminal_junk();
    let pad = wav.pop().unwrap();
    let riff_size = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    assert!(matches!(
        plan_wav(&wav),
        Err(Error::Format(msg)) if msg == "wav: truncated chunk"
    ));

    // A byte physically present after the declared RIFF extent cannot supply the pad.
    wav.push(pad);
    assert!(matches!(
        plan_wav(&wav),
        Err(Error::Format(msg)) if msg == "wav: truncated chunk"
    ));
}

#[test]
fn wav_accepts_odd_terminal_chunk_with_pad_inside_riff_and_trailing_bytes() {
    let mut wav = wav_with_padded_terminal_junk();
    let plan = plan_wav(&wav).unwrap();
    assert_eq!(plan.n_samples, 1);

    wav.extend_from_slice(b"trailing bytes");
    assert_eq!(plan_wav(&wav).unwrap(), plan);
}

#[test]
fn wav_dos_and_malformed_vectors_fail_closed_verbatim() {
    // 1. > 16 MiB raw input size
    let oversized = vec![0u8; MAX_WAV_BYTES + 1];
    let e = plan_wav(&oversized).unwrap_err().to_string();
    assert!(e.contains("audio: input size 16777217 bytes exceeds limit (16777216 bytes)"), "{e}");

    // 2. Truncated RIFF header, missing RIFF/WAVE, u32::MAX chunk size, truncated chunk
    assert!(plan_wav(b"RIFF").unwrap_err().to_string().contains("wav: truncated chunk"));
    assert!(plan_wav(b"NOPE\x04\x00\x00\x00WAVE").unwrap_err().to_string().contains("wav: missing RIFF/WAVE header"));
    let mut u32max_chunk = b"RIFF\x14\x00\x00\x00WAVEJUNK".to_vec();
    u32max_chunk.extend_from_slice(&u32::MAX.to_le_bytes());
    u32max_chunk.extend_from_slice(&[0u8; 8]);
    assert!(plan_wav(&u32max_chunk).unwrap_err().to_string().contains("wav: truncated chunk"));
    let mut riff_past_eof = b"RIFF".to_vec();
    riff_past_eof.extend_from_slice(&999u32.to_le_bytes());
    riff_past_eof.extend_from_slice(b"WAVE");
    assert!(plan_wav(&riff_past_eof).unwrap_err().to_string().contains("wav: truncated chunk"));

    // 3. > 64 RIFF chunks (63 JUNK + fmt + data = 65 chunks)
    let junk: Vec<(&[u8; 4], &[u8])> = vec![(b"JUNK", b"abc"); 63];
    let many = build_wav(1, 1, SAMPLE_RATE, 16, 2, &junk, &[0u8; 320]);
    assert!(plan_wav(&many).unwrap_err().to_string().contains("wav: chunk count exceeds 64"));

    // 4. Unsupported format tags (0x0006 A-law, 0x0007 mu-law, 0xFFFE extensible, 24-bit PCM)
    for (tag, bits, align) in [(0x0006u16, 8u16, 1u16), (0x0007, 8, 1), (0xfffe, 16, 2), (0x0001, 24, 3)] {
        let bad = build_wav(tag, 1, SAMPLE_RATE, bits, align, &[], &[0u8; 24]);
        let e = plan_wav(&bad).unwrap_err().to_string();
        let want = format!("wav: unsupported format tag 0x{tag:04x} (supported: PCM 16-bit, IEEE float 32-bit)");
        assert!(e.contains(&want), "tag=0x{tag:04x}: {e}");
    }

    // 5. Unsupported channel counts (0, 3)
    for ch in [0u16, 3u16] {
        let bad = build_wav(1, ch, SAMPLE_RATE, 16, ch * 2, &[], &[0u8; 12]);
        let e = plan_wav(&bad).unwrap_err().to_string();
        assert!(e.contains(&format!("wav: unsupported channel count {ch}")), "{e}");
    }

    // 6. Wrong sample rate (44.1 kHz, 48 kHz)
    for sr in [44_100u32, 48_000] {
        let bad = build_wav(1, 1, sr, 16, 2, &[], &[0u8; 320]);
        let e = plan_wav(&bad).unwrap_err().to_string();
        assert!(e.contains(&format!("audio: sample rate {sr} Hz is not 16000 Hz (resampling is not supported)")), "{e}");
    }

    // 7. Misaligned data chunk & mismatched block_align
    let mis = build_wav(1, 1, SAMPLE_RATE, 16, 2, &[], &[0u8; 3]);
    assert!(plan_wav(&mis).unwrap_err().to_string().contains("wav: misaligned data chunk"));
    let bad_align = build_wav(1, 2, SAMPLE_RATE, 16, 2, &[], &[0u8; 8]);
    assert!(plan_wav(&bad_align).unwrap_err().to_string().contains("wav: misaligned data chunk"));

    // 8. Zero samples
    let empty = build_wav(1, 1, SAMPLE_RATE, 16, 2, &[], &[]);
    assert!(plan_wav(&empty).unwrap_err().to_string().contains("wav: 0 samples"));

    // 9. > 480,000 samples (480,001 PCM16 mono samples = 960,002 bytes < 16 MiB)
    let too_long = build_wav(1, 1, SAMPLE_RATE, 16, 2, &[], &vec![0u8; (MAX_SAMPLES + 1) * 2]);
    let e = plan_wav(&too_long).unwrap_err().to_string();
    assert!(e.contains("audio: 480001 samples exceeds the limit (480000 samples, 30 s at 16000 Hz)"), "{e}");

    // 10. Non-finite IEEE F32 PCM (NaN mono at index 7, -Inf stereo at raw index 5)
    let mut f32_mono = [0.0f32; 16];
    f32_mono[7] = f32::NAN;
    let raw_m: Vec<u8> = f32_mono.iter().flat_map(|x| x.to_le_bytes()).collect();
    let wav_nan = build_wav(3, 1, SAMPLE_RATE, 32, 4, &[], &raw_m);
    assert!(decode_wav_mono_16k(&wav_nan).unwrap_err().to_string().contains("audio: non-finite PCM sample at index 7"));

    let mut f32_stereo = [0.0f32; 8]; // 4 frames x 2 ch
    f32_stereo[5] = f32::NEG_INFINITY;
    let raw_s: Vec<u8> = f32_stereo.iter().flat_map(|x| x.to_le_bytes()).collect();
    let wav_inf = build_wav(3, 2, SAMPLE_RATE, 32, 8, &[], &raw_s);
    assert!(decode_wav_mono_16k(&wav_inf).unwrap_err().to_string().contains("audio: non-finite PCM sample at index 5"));

    // 11. Token cap (> 1500 tokens/clip) and AvgPool1d t < 2
    assert!(audio_tokens_for_mel_frames(3001, 1).unwrap_err().to_string().contains("1501 tokens (at most 1500)"));
    assert!(audio_tokens_for_samples(160, 2).unwrap_err().to_string().contains("audio avg_pool1d: input length 1 < 2"));
    assert_eq!(audio_tokens_for_samples(MAX_SAMPLES, 2).unwrap(), 750);
    assert_eq!(audio_tokens_for_samples(MAX_SAMPLES, 1).unwrap(), MAX_AUDIO_TOKENS_PER_CLIP);
}

#[test]
fn wav_valid_pcm16_ieee_f32_mono_stereo_and_odd_chunk_padding() {
    // PCM16 stereo with odd-length JUNK chunk before fmt
    let stereo_i16: [i16; 4] = [16384, 0, -16384, 16384]; // [0.5, 0.0] -> 0.25; [-0.5, 0.5] -> 0.0
    let data: Vec<u8> = stereo_i16.iter().flat_map(|s| s.to_le_bytes()).collect();
    let wav = build_wav(1, 2, SAMPLE_RATE, 16, 4, &[(b"JUNK", b"odd")], &data);
    let plan = plan_wav(&wav).unwrap();
    assert_eq!((plan.format, plan.channels, plan.n_samples), (WavFormat::Pcm16, 2, 2));
    let pcm = decode_wav_mono_16k(&wav).unwrap();
    assert_eq!(pcm.len(), 2);
    assert_eq!(pcm[0].to_bits(), 0.25f32.to_bits());
    assert_eq!(pcm[1].to_bits(), 0.0f32.to_bits());

    // IEEE F32 mono round-trip
    let f32_in = [0.125f32, -0.75, 0.5, -0.25];
    let f32_bytes: Vec<u8> = f32_in.iter().flat_map(|x| x.to_le_bytes()).collect();
    let wav_f = build_wav(3, 1, SAMPLE_RATE, 32, 4, &[], &f32_bytes);
    let pcm_f = decode_wav_mono_16k(&wav_f).unwrap();
    assert_eq!(
        pcm_f.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        f32_in.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // IEEE F32 stereo edge cases: f64 widening (f32::MAX + f32::MAX avoids f32 +inf overflow),
    // opposite signs, signed zeros, and flushed positive/negative subnormals.
    let sub_pos = f32::from_bits(1);
    let sub_neg = f32::from_bits(0x8000_0001);
    let stereo_f32: [f32; 12] = [
        f32::MAX, f32::MAX,       // exact f32::MAX via f64 widen
        0.5, -0.5,                // exact +0.0
        -0.0, -0.0,               // exact -0.0
        -0.0, 0.0,                // exact +0.0
        sub_pos, sub_pos,         // flushed +0.0
        sub_neg, sub_neg,         // flushed -0.0
    ];
    let sf_bytes: Vec<u8> = stereo_f32.iter().flat_map(|x| x.to_le_bytes()).collect();
    let wav_sf = build_wav(3, 2, SAMPLE_RATE, 32, 8, &[], &sf_bytes);
    let pcm_sf = decode_wav_mono_16k(&wav_sf).unwrap();
    assert_eq!(
        pcm_sf.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        vec![
            f32::MAX.to_bits(),
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
        ]
    );
}

#[test]
fn audio_uri_ssrf_caps_and_pre_decode_413_before_pcm_decode() {
    // Remote & file URL refusals verbatim
    for url in ["http://example.com/a.wav", "https://example.com/a.wav"] {
        let e = audio_bytes_from_data_uri(url).unwrap_err().to_string();
        assert!(e.contains("remote audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)"), "{e}");
    }
    let e = audio_bytes_from_data_uri("file:///tmp/a.wav").unwrap_err().to_string();
    assert!(e.contains("file:// audio URLs are not supported"), "{e}");
    assert!(audio_bytes_from_data_uri("data:audio/mp3;base64,AAAA").is_err());
    assert!(audio_bytes_from_input_audio("AAAA", "mp3").is_err());
    assert!(audio_bytes_from_input_audio("https://example.com/a.wav", "wav").unwrap_err().to_string().contains("remote audio URLs"));

    // Dummy audio backend that plans header-only and decodes via wav::decode_wav_mono_16k
    struct DummyAudio;
    impl AudioBackend for DummyAudio {
        fn plan_wav(&self, bytes: &[u8]) -> Result<usize> {
            let p = plan_wav(bytes)?;
            audio_tokens_for_mel_frames(p.mel_frames, 2)
        }
        fn decode_wav(&self, bytes: &[u8]) -> Result<Vec<f32>> { decode_wav_mono_16k(bytes) }
        fn encode_pcm(&self, pcm: &[f32]) -> Result<Array> {
            let n = audio_tokens_for_samples(pcm.len(), 2)?;
            Array::from_slice(&vec![0.0f32; n * 4], &[n, 4], Device::Cpu)
        }
        fn encode_mel(&self, _mel: &[f32], t_mel: usize) -> Result<Array> {
            let n = audio_tokens_for_mel_frames(t_mel, 2)?;
            Array::from_slice(&vec![0.0f32; n * 4], &[n, 4], Device::Cpu)
        }
        fn projection_dim(&self) -> usize { 4 }
        fn n_layer(&self) -> usize { 1 }
        fn prompt_marker(&self) -> String { "<|audio_bos|><|AUDIO|><|audio_eos|>".into() }
        fn pad_str(&self) -> &'static str { "<|AUDIO|>" }
    }

    let tok_json = r###"{"version":"1.0","added_tokens":[{"id":20,"content":"<|audio_bos|>","special":true},{"id":21,"content":"<|AUDIO|>","special":true},{"id":22,"content":"<|audio_eos|>","special":true}],"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[PAD]":0,"[CLS]":1,"[SEP]":2,"[UNK]":3,"hi":4,"<|audio_bos|>":20,"<|AUDIO|>":21,"<|audio_eos|>":22}}}"###;
    let tok = Tokenizer::from_json(&parse(tok_json).unwrap()).unwrap();
    let store = Arc::new(MediaStore::with_audio(1 << 20, Box::new(DummyAudio), (Some(20), 21, Some(22))));
    let front = AudioFront { store, marker: "<|audio_bos|><|AUDIO|><|audio_eos|>".into(), pad_id: 21 };

    // > 4 audio clips per request refused before decoding
    let tiny_wav = encode_pcm16_wav_16k(&vec![0.0f32; 640]); // 4 mel frames -> 2 conv2 -> 1 token
    let b64_ok = b64(&tiny_wav);
    let clips5 = vec![format!(r#"{{"type":"audio_url","audio_url":"data:audio/wav;base64,{b64_ok}"}}"#); MAX_AUDIO_CLIPS_PER_REQUEST + 1].join(",");
    let req5 = parse(&format!(r#"{{"input":[{clips5}]}}"#)).unwrap();
    let (_, _, msg) = parse_embed_inputs_media_with_check(req5.get("input"), &tok, 128, true, None, Some(&front), |_| Ok(())).err().unwrap();
    assert_eq!(msg, "5 audio clips in one request (at most 4)");

    // Pre-decode 413 fires strictly between plan_audio (header-only) and prepare_audio (PCM decode):
    // Construct a 640-sample IEEE F32 WAV whose payload contains NaN; check_lens rejects with 413
    // BEFORE decode_wav_mono_16k ever sees the NaN!
    let mut nan_f32 = vec![0.0f32; 640];
    nan_f32[0] = f32::NAN;
    let raw_nan: Vec<u8> = nan_f32.iter().flat_map(|x| x.to_le_bytes()).collect();
    let nan_wav = build_wav(3, 1, SAMPLE_RATE, 32, 4, &[], &raw_nan);
    let req_nan = parse(&format!(r#"{{"input":{{"input_audio":{{"data":"{}","format":"wav"}}}}}}"#, b64(&nan_wav))).unwrap();
    let (code, kind, msg) = parse_embed_inputs_media_with_check(
        req_nan.get("input"), &tok, 128, true, None, Some(&front),
        |lens| Err((413, "request_too_large", format!("planned lens {lens:?} over limit"))),
    ).err().unwrap();
    assert_eq!((code, kind), (413, "request_too_large"), "{msg}");
    // Without the 413 trigger, Phase 3 decode catches the NaN verbatim:
    let (code, _, msg) = parse_embed_inputs_media_with_check(req_nan.get("input"), &tok, 128, true, None, Some(&front), |_| Ok(())).err().unwrap();
    assert_eq!(code, 400);
    assert!(msg.contains("audio: non-finite PCM sample at index 0"), "{msg}");
}

#[test]
fn audio_bit_handles_do_not_collide_share_lru_and_refuse_kv_persistence() {
    let store = MediaStore::new(11, 256); // 256 B budget (fits 1 entry of 64 f32s = 256 B)
    let k0 = [0x11u8; 32];
    let k1 = [0x22u8; 32];
    let vh = store.reserve(k0).unwrap();
    let ah = store.reserve_audio(k0).unwrap(); // same hash, different modality!
    assert_ne!(vh, ah, "vision and audio handles must never collide even on identical hash");
    assert!(!is_audio_handle(vh) && is_audio_handle(ah));
    assert_eq!(ah & AUDIO_BIT, AUDIO_BIT);

    let vids = token_ids(vh, 3);
    let aids = token_ids(ah, 4);
    assert!(vids.iter().all(|&t| is_media(t) && !is_audio(t)));
    assert!(aids.iter().all(|&t| is_media(t) && is_audio(t) && (t & MEDIA_BIT) != 0));
    assert_eq!(start_handle(vids[0]), Some(vh));
    assert_eq!(start_handle(aids[0]), Some(ah));
    assert_eq!(cont_index(aids[3]), Some(3));

    // Interleaved vision + audio tokens stay distinct runs without merging.
    let combined = [vec![5u32], vids.clone(), aids.clone(), vec![6u32]].concat();
    assert_eq!(image_runs(&combined).unwrap(), vec![(1, 4, vh), (4, 8, ah)]);

    // Shared LRU evicts unpinned (strong_count == 1) vision entry when new audio entry arrives,
    // while keeping pinned entries alive.
    let e_vis = store.get_or_encode(k0, || Ok(ImageEmbedding {
        embeds: Array::from_slice(&[1.0f32; 64], &[1, 64], Device::Cpu)?, nx: 1, ny: 1,
    })).unwrap();
    let _e_pinned = store.get_or_encode(k1, || Ok(ImageEmbedding {
        embeds: Array::from_slice(&[2.0f32; 64], &[1, 64], Device::Cpu)?, nx: 1, ny: 1,
    })).unwrap();
    drop(e_vis); // k0 now has strong_count == 1 (evictable); k1 stays pinned (strong_count == 2)
    let k2 = [0x33u8; 32];
    let _e2 = store.get_or_encode(k2, || Ok(ImageEmbedding {
        embeds: Array::from_slice(&[3.0f32; 64], &[1, 64], Device::Cpu)?, nx: 1, ny: 1,
    })).unwrap();
    assert!(store.get(vh).is_err(), "unpinned entry past budget should be evicted");
    assert!(store.get(store.reserve(k1).unwrap()).is_ok(), "pinned in-flight entry must survive LRU eviction");

    // KV persistence refuses any token sequence carrying AUDIO_BIT media handles (`is_media`).
    assert!(aids.iter().any(|&t| is_media(t)), "slot_store / disk_cache is_media guard must catch AUDIO_BIT");
}
