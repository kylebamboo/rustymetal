#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GGUF: the header parser (every value type, malformed files: truncation at every byte,
//! random corruption, absurd counts), tensors as arrays and raw blocks, and Llama/Qwen2/Qwen3
//! checkpoints written as GGUF == the same weights as safetensors (logits bit for bit, GPU
//! and CPU).

#[path = "../support/gguf_writer.rs"]
pub(crate) mod gguf_writer;

use gguf_writer::{Md, T, TmpPath, build, put_str, strs, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::gguf::{self, ArrayValue, Gguf, GgmlType, Value};
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, Device, Error, safetensors};
use std::path::Path;

mod header;
mod models;
mod quantised;

mod gguf_tokenizer;
mod gguf_write_and_safetensors_boundaries;
mod tokenizer;
mod tokenizer_load_boundaries;
