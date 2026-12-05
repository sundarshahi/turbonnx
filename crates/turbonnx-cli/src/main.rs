//! `turbonnx`: the M1 CLI over `turbonnx-onnx`.
//!
//! Four subcommands: `info` (inspect a model, never errors on an
//! unsupported op -- it's the one place to go look for them), `run` (feed
//! `.pb` tensors through the model, write its outputs as `.pb` files),
//! `bench` (time the model against seeded random inputs), and `fetch`
//! (download a safetensors model, or a slice of its first layers, from the
//! Hugging Face hub). Every failure prints `error: <message>` to stderr and
//! exits non-zero; nothing in this file panics.
//!
//! Exit codes: 0 ok; 1 a runtime or model error (for `info` too, when the
//! model can't be read or decoded; for `fetch`, any network, disk or repo
//! error); 2 a usage error, which clap reports itself (an unknown flag, a
//! malformed `--input`, `--dims` or `--layers`); 3 an unsupported op, for
//! `run` and `bench` only -- `info` lists unsupported ops instead of failing
//! on them.

mod bench;
mod fetch;
mod info;
mod run;

use std::collections::HashMap;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use turbonnx_onnx::TurbonnxError;

#[derive(Parser)]
#[command(name = "turbonnx", version, about = "A pure-Rust ONNX runtime CLI")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a model: IR version, opsets, inputs/outputs, op histogram,
    /// and any unsupported ops. An unsupported op is listed, not an error.
    Info {
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Run a model against `.pb` tensor inputs and write each output as
    /// `<out>/<output_name>.pb`.
    Run {
        model: PathBuf,
        /// `name=file.pb`, repeatable.
        #[arg(long = "input", value_name = "NAME=FILE", value_parser = run::parse_input)]
        inputs: Vec<(String, PathBuf)>,
        #[arg(long, default_value = ".")]
        out: PathBuf,
    },
    /// Time a model against seeded uniform-[0,1) inputs.
    Bench {
        model: PathBuf,
        /// `dim_param=value,...`, required for every dynamic dim the
        /// model has.
        #[arg(long, value_parser = bench::parse_dims)]
        dims: Option<HashMap<String, i64>>,
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
        iters: u32,
        #[arg(long, default_value_t = 3)]
        warmup: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Download a safetensors model from the Hugging Face hub into
    /// `$TURBONNX_HOME/models/<repo>`, or `<repo>-L<N>` with `--layers`.
    /// Interrupted downloads resume on the next run. Reads `HF_TOKEN`.
    Fetch {
        /// `owner/name`, e.g. `Qwen/Qwen3-0.6B`.
        repo: String,
        #[arg(long, default_value = "main")]
        revision: String,
        /// Keep only decoder layers `0..N` (plus embeddings, norms and head).
        #[arg(long, value_name = "0..N", value_parser = fetch::parse_layers, conflicts_with = "no_weights")]
        layers: Option<std::ops::Range<usize>>,
        /// Only the config, generation config and tokenizer files.
        #[arg(long)]
        no_weights: bool,
        /// Destination directory (default under `$TURBONNX_HOME/models`).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// This crate's own error type: just enough to pick the right exit code.
/// A `TurbonnxError::Unsupported` becomes `Unsupported` (exit 3, `run`/
/// `bench` only); everything else -- I/O, a malformed model, a dim the
/// model needs that `--dims` doesn't give -- becomes `Runtime` (exit 1).
pub(crate) enum CliError {
    Runtime(String),
    Unsupported(String),
}

impl From<TurbonnxError> for CliError {
    fn from(e: TurbonnxError) -> Self {
        if let TurbonnxError::Unsupported { .. } = &e {
            CliError::Unsupported(e.to_string())
        } else {
            CliError::Runtime(e.to_string())
        }
    }
}

fn main() {
    // `Cli::parse()` already handles `--help`/`--version` (exit 0) and any
    // clap usage error (exit 2) itself.
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Info { model, json } => info::info_cmd(&model, json),
        Command::Run { model, inputs, out } => run::run_cmd(&model, &inputs, &out),
        Command::Bench {
            model,
            dims,
            iters,
            warmup,
            seed,
            json,
        } => bench::bench_cmd(&model, dims.unwrap_or_default(), iters, warmup, seed, json),
        Command::Fetch {
            repo,
            revision,
            layers,
            no_weights,
            out,
        } => fetch::fetch_cmd(&repo, &revision, layers, no_weights, out),
    };
    match result {
        Ok(()) => {}
        Err(CliError::Runtime(msg)) => {
            eprintln!("error: {msg}");
            std::process::exit(1);
        }
        Err(CliError::Unsupported(msg)) => {
            eprintln!("error: {msg}");
            std::process::exit(3);
        }
    }
}
