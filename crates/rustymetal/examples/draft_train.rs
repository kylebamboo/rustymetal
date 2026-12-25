//! Train a sidecar draft head against a frozen target.

use rustymetal::hf_to_gguf::{OutputQuant, save_draft_head};
use rustymetal::mtp::sidecar::train::TrainOptions;
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, Result};
use std::io::{BufRead, BufReader};
use std::path::Path;

const HELP: &str = "usage: rustymetal draft-train --model TARGET --data JSONL --out DIR [OPTIONS]

  --model TARGET             Frozen teacher, safetensors directory or GGUF
  --data JSONL               Each row has text or a prompt/response pair
  --out DIR                  New sidecar output directory
  --wsp-patch FILE           Patch the teacher before capture
  --allow-routed-experts     Permit routed expert edits from the patch
  --adapter DIR              Attach an adapter to the frozen teacher
  --shortlist-k N            Frequency shortlist size (default 16384, 0 disables)
  --top-k N                  Teacher KL support (default 64)
  --steps N                  Training steps (default 100)
  --lr RATE                  AdamW learning rate (default 3e-4)
  --quant-out FORMAT         q8_0, q4_k or bf16 (default q8_0)
  --cpu                      Train on the CPU
";

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let mut args = args.into_iter();
    let (mut model, mut data, mut out, mut wsp, mut adapter) = (None, None, None, None, None);
    let mut opts = TrainOptions::default();
    let mut quant = OutputQuant::Q8;
    let mut device = Device::Gpu;
    let mut routed = false;
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(flag, val)| (flag, Some(val)));
        let mut value = || {
            inline
                .map(str::to_owned)
                .or_else(|| args.next())
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("draft-train: {flag} requires a value"))
                })
        };
        match flag {
            "--help" | "-h" => {
                print!("{HELP}");
                return Ok(());
            }
            "--model" => model = Some(value()?),
            "--data" => data = Some(value()?),
            "--out" => out = Some(value()?),
            "--adapter" => adapter = Some(value()?),
            "--cpu" => device = Device::Cpu,
            "--shortlist-k" => opts.shortlist_k = number(flag, &value()?)?,
            "--top-k" => opts.top_k = number(flag, &value()?)?,
            "--steps" => opts.steps = number(flag, &value()?)?,
            "--lr" => opts.lr = number(flag, &value()?)?,
            "--quant-out" => {
                quant = match value()?.as_str() {
                    "q8_0" => OutputQuant::Q8,
                    "q4_k" => OutputQuant::Q4K,
                    "bf16" => OutputQuant::Bf16,
                    _ => {
                        return Err(Error::InvalidArgument(
                            "draft-train: --quant-out must be q8_0, q4_k or bf16".into(),
                        ));
                    }
                }
            }
            _ => match rustymetal::serve::config::models_config_field(flag) {
                Some("wsp_patch") => wsp = Some(value()?),
                Some("wsp_allow_routed_experts") => routed = true,
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "draft-train: unknown flag {flag}"
                    )));
                }
            },
        }
    }
    let (Some(model), Some(data), Some(out)) = (model, data, out) else {
        return Err(Error::InvalidArgument(
            "draft-train: --model, --data and --out are required".into(),
        ));
    };
    if routed && wsp.is_none() {
        return Err(Error::InvalidArgument(
            "draft-train: --allow-routed-experts requires --wsp-patch".into(),
        ));
    }
    let path = Path::new(&model);
    let (tok, mut target) = if path.is_dir() {
        (
            Tokenizer::from_file(path.join("tokenizer.json"))?,
            LlamaModel::load(path, device)?,
        )
    } else {
        let file = rustymetal::gguf::Gguf::open(path, device)?;
        (
            Tokenizer::from_gguf(&file)?,
            file.load_model_with(rustymetal::gguf::GgufLoadOptions {
                f32_residual: false,
                skip_mtp: true,
            })?,
        )
    };
    if let Some(wsp) = wsp {
        rustymetal::wsp::apply_draft_target_patch(
            &mut target,
            path,
            Path::new(&wsp),
            adapter.as_deref().map(Path::new),
            routed,
        )?;
    } else if let Some(adapter) = adapter {
        rustymetal::lora::LoraAdapter::load_into(adapter, &mut target)?;
    }
    let file = std::fs::File::open(&data).map_err(|e| Error::Io(format!("read {data}: {e}")))?;
    let mut sequences = Vec::new();
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| Error::Io(format!("read {data}: {e}")))?;
        if line.trim().is_empty() {
            continue;
        }
        let row = rustymetal::json::parse(&line)?;
        let get = |k| row.get(k).and_then(rustymetal::json::Json::as_str);
        let text = match (get("text"), get("prompt"), get("response")) {
            (Some(s), _, _) => s.to_owned(),
            (_, Some(prompt), Some(response)) => format!("{prompt}\n{response}"),
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "draft-train: {data}:{} expected text or prompt and response",
                    i + 1
                )));
            }
        };
        sequences.push(tok.encode(&text, true)?);
    }
    let checkpoint = rustymetal::lora::train_draft_head(
        &target,
        rustymetal::mtp::pruned_head_tokenizer_sha256(&tok),
        &sequences,
        opts,
    )?;
    save_draft_head(Path::new(&out), &checkpoint, quant)
}

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value
        .parse()
        .map_err(|_| Error::InvalidArgument(format!("draft-train: invalid {flag} value {value:?}")))
}
