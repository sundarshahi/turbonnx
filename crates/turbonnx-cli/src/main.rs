//! `turbonnx`: the CLI over `turbonnx-onnx` and `turbonnx-llm`.
//!
//! ONNX subcommands: `info` (inspect a model, never errors on an
//! unsupported op -- it's the one place to go look for them), `run` (feed
//! `.pb` tensors through the model, write its outputs as `.pb` files) and
//! `bench` (time the model against seeded random inputs or a fixture's,
//! with an optional per-op profile and peak RSS). LLM subcommands:
//! `fetch` (download a safetensors model, or a slice of its first layers,
//! from the Hugging Face hub), `generate`, `chat` and `verify` (compare every
//! layer with a `tools/llm_oracle.py dump`). `isa` reports the detected and
//! effective ISA levels (`TURBONNX_ISA`). Every failure prints
//! `error: <message>` to stderr and exits non-zero; nothing in this file
//! panics.
//!
//! Exit codes: 0 ok; 1 a runtime or model error (for `info` too, when the
//! model can't be read or decoded; for `fetch`, any network, disk or repo
//! error; for `verify`, any layer off the bar); 2 a usage error, which clap
//! reports itself (an unknown flag, a malformed `--input`, `--dims` or
//! `--layers`); 3 an unsupported op (`run`, `bench`) or an unsupported model
//! piece (`generate`, `chat`, `verify`) -- `info` lists unsupported ops
//! instead of failing on them.

mod bench;
mod fetch;
mod info;
mod llm;
mod run;

use std::collections::HashMap;
use std::path::PathBuf;

use clap::{CommandFactory, Parser, Subcommand};
use turbonnx_onnx::TurbonnxError;

#[derive(Parser)]
#[command(
    name = "turbonnx",
    version,
    about = "A pure-Rust ONNX runtime and LLM decoder CLI"
)]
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
    /// Time a model against seeded uniform-[0,1) inputs (or a fixture's
    /// `input_*.pb` with `--inputs`). The peak RSS it reports is the
    /// process's `ru_maxrss`; on Linux a process started straight from a
    /// large parent (fork, then exec) starts from that parent's high-water
    /// mark, so start bench from a small shell there to measure its own.
    ///
    /// Given a safetensors model directory instead, it times one forward of m
    /// tokens after `--context` cached positions, for each m in `--rows`,
    /// interleaved, and prints each m's median and its ratio to the first m's.
    Bench {
        model: PathBuf,
        /// Model directory only: the token counts of one forward call
        /// [default: 1,2,4,8,16].
        #[arg(long, value_delimiter = ',', num_args = 1, value_parser = clap::value_parser!(u32).range(1..))]
        rows: Option<Vec<u32>>,
        /// Model directory only: the cached positions each forward follows
        /// [default: 512].
        #[arg(long)]
        context: Option<usize>,
        /// Model directory only: time forwards that return the logits of every row, as a
        /// `generate --lookup` verify step does, instead of the last row's.
        #[arg(long)]
        all_logits: bool,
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
        /// A `test_data_set_*` dir: feed its `input_<i>.pb` to the i-th
        /// graph input instead of noise. `--dims` only sizes noise, so the
        /// two conflict.
        #[arg(long, value_name = "DIR", conflicts_with = "dims")]
        inputs: Option<PathBuf>,
        /// Add a per-op-type table: nodes, median total ms, % of the run
        /// (with `--json`, also `node_profile`: each node's median ms).
        /// The run totals then include the profiler's own per-node cost (two
        /// clock reads and two name copies, under 0.01% on the fixture
        /// models); time a tiny model without `--profile` for an exact total.
        #[arg(long)]
        profile: bool,
        /// Build the session with `SessionOptions::prefer_speed(true)`:
        /// faster convolutions for more resident memory.
        #[arg(long)]
        prefer_speed: bool,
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
    /// Generate text from a local safetensors model directory. Stops at any
    /// end-of-sequence token, after `--max-tokens`, or at the model's
    /// `max_position_embeddings`.
    /// Samples as the model's `generation_config.json` asks (greedy when it
    /// does not sample, or has no such file); `--greedy` forces a plain argmax.
    Generate {
        model: PathBuf,
        /// Raw prompt text, encoded with the tokenizer's special tokens.
        #[arg(long, required_unless_present = "chat", conflicts_with = "chat")]
        prompt: Option<String>,
        /// One user message, rendered through the model's chat template.
        #[arg(long)]
        chat: Option<String>,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[command(flatten)]
        sampling: Sampling,
        #[command(flatten)]
        controls: Controls,
        /// Keep the prompt's computed keys and values in FILE: read when it exists (only the
        /// part of the prompt that differs from the cached one runs), written after the run.
        /// A FILE from another model's weights, config or tokenizer, or a damaged one, exits 1.
        #[arg(long, value_name = "FILE")]
        prompt_cache: Option<PathBuf>,
        /// Prompt lookup: after each token, check up to K (1 to 15) tokens copied from the
        /// prompt or the reply so far in the same forward, and take the ones the model itself
        /// would have chosen. Faster when the reply repeats its input (copying, editing,
        /// extraction); the output is a plain greedy run's. Greedy only: with sampling it exits 1.
        #[arg(long, value_name = "K", value_parser = clap::value_parser!(u32).range(1..=turbonnx_llm::MAX_DRAFT as i64))]
        lookup: Option<u32>,
        /// Print `{prompt_ids, ids, text, stop, stop_reason, reused, ttft_ms, decode_ms, lookup}`
        /// instead of streaming text. `stop` is `eos`, `max_tokens`, `max_position` or
        /// `stop_string`; `stop_reason` is the stop string that ended generation, else null;
        /// `reused` counts the prompt tokens the prompt cache already held; `ttft_ms` is the time
        /// from the loaded model to the first token (null when none), `decode_ms` from the first
        /// token to the last; `lookup` (null without `--lookup`) is `{k, drafted, accepted,
        /// acceptance, verifies, cool_downs}`: draft tokens compared with the model's choice and
        /// those accepted, their ratio (null when none were compared), forwards that carried a
        /// draft, and times too few accepts paused drafting.
        #[arg(long)]
        json: bool,
    },
    /// Chat with a local model through its chat template: one user turn per
    /// line; blank lines are skipped and end of input (Ctrl-D) quits.
    /// Samples as `generate` does.
    Chat {
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[command(flatten)]
        sampling: Sampling,
        #[command(flatten)]
        controls: Controls,
        /// Keep the prompt's computed keys and values in FILE: read when it exists (only the
        /// part of the prompt that differs from the cached one runs), written after the run.
        /// A FILE from another model's weights, config or tokenizer, or a damaged one, exits 1.
        #[arg(long, value_name = "FILE")]
        prompt_cache: Option<PathBuf>,
        /// Prompt lookup, as `generate --lookup`: each reply is a plain greedy run's. Greedy
        /// only: with sampling it exits 1.
        #[arg(long, value_name = "K", value_parser = clap::value_parser!(u32).range(1..=turbonnx_llm::MAX_DRAFT as i64))]
        lookup: Option<u32>,
        /// Print each turn as `generate --json`'s object, one per line, instead of streaming the
        /// reply; no `> ` prompt is printed, and a turn that fails prints nothing on stdout, only
        /// its error on stderr.
        #[arg(long)]
        json: bool,
    },
    /// Compare every layer of a local model with an oracle dump from
    /// `tools/llm_oracle.py dump`; exits 1 if any layer misses the bar.
    Verify {
        model: PathBuf,
        #[arg(long)]
        oracle: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Print the ISA level this CPU has (its features, and those present that
    /// no kernel uses) and the level the kernels run at, which
    /// `TURBONNX_ISA=scalar|neon|dotprod|i8mm` caps; exits 1 on a bad value.
    Isa,
}

/// Sampling flags. A flag left out takes the model's `generation_config.json` value when that
/// file samples (`"do_sample": true`), with transformers' defaults (temperature 1, top-k 50,
/// top-p 1) for values the file leaves out; else greedy's: temperature 0, every token kept.
#[derive(clap::Args)]
struct Sampling {
    /// Divides the logits before the draw; 0 is greedy (a plain argmax). [default: the model's
    /// generation_config.json, else 0]
    #[arg(long)]
    temperature: Option<f32>,
    /// Keep only the k most likely tokens; 0 keeps every token. [default: the model's
    /// generation_config.json (50 when it samples but sets none), else 0]
    #[arg(long)]
    top_k: Option<usize>,
    /// Keep the fewest most likely tokens whose probabilities sum to p; 1 keeps every token.
    /// [default: the model's generation_config.json, else 1]
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Plain argmax, whatever generation_config.json says.
    #[arg(long, conflicts_with_all = ["temperature", "top_k", "top_p"])]
    greedy: bool,
}

impl Sampling {
    fn config(&self, model: &std::path::Path) -> Result<turbonnx_llm::SamplerConfig, CliError> {
        let all_given = self.temperature.is_some() && self.top_k.is_some() && self.top_p.is_some();
        let file = if self.greedy || all_given {
            turbonnx_llm::SamplerConfig::GREEDY
        } else {
            turbonnx_llm::SamplerConfig::from_model_dir(model)?
        };
        Ok(turbonnx_llm::SamplerConfig {
            temperature: self.temperature.unwrap_or(file.temperature),
            top_k: self.top_k.unwrap_or(file.top_k),
            top_p: self.top_p.unwrap_or(file.top_p),
            min_p: self.min_p,
            repetition_penalty: 1.0,
            seed: self.seed,
        })
    }
}

/// Chat-template variables and tools, a thinking budget and stop strings.
#[derive(clap::Args)]
struct Controls {
    /// A chat-template variable (repeatable), as `apply_chat_template(..., NAME=VALUE)`: the
    /// value is read as JSON (`false`, `512`, `["a"]`), Python's `True`, `False` and `None` as
    /// `true`, `false` and `null`, and anything else as a string. `enable_thinking=false` (or
    /// `False`) turns Qwen3's thinking off; `reasoning_effort=high` is gpt-oss's and Granite's
    /// knob.
    #[arg(long = "template-arg", value_name = "NAME=VALUE", value_parser = llm::parse_template_arg)]
    template_args: Vec<(String, serde_json::Value)>,
    /// A JSON file with the tools the chat template shows the model: an array of tool schemas,
    /// as transformers' `tools`.
    #[arg(long, value_name = "FILE")]
    tools: Option<PathBuf>,
    /// After N tokens of thinking, force the model family's own end of thinking (for Qwen3,
    /// Qwen's documented early-stop text) so that it answers. Qwen3, Granite, Seed-OSS and
    /// Gemma 4; other families exit 3.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    think_budget: Option<u32>,
    /// Stop once the generated text holds TEXT, which then ends the output (repeatable).
    #[arg(long = "stop", value_name = "TEXT")]
    stops: Vec<String>,
}

impl Controls {
    fn load(self) -> Result<llm::Controls, CliError> {
        Ok(llm::Controls {
            template_args: self.template_args.into_iter().collect(),
            tools: self.tools.as_deref().map(llm::read_tools).transpose()?,
            think_budget: self.think_budget.map(|n| n as usize),
            stops: self.stops,
        })
    }
}

/// This crate's own error type: just enough to pick the right exit code.
/// A `TurbonnxError::Unsupported` becomes `Unsupported` (exit 3, in every
/// command but `fetch`, which reports all errors as `Runtime`); everything
/// else -- I/O, a malformed model, a dim the model needs that `--dims`
/// doesn't give -- becomes `Runtime` (exit 1).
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

/// `turbonnx isa`: `detected: <level> (<features>; unused: <features>)`, then
/// `effective: <level>`.
fn isa_cmd() -> Result<(), CliError> {
    use turbonnx_onnx::isa;
    isa::check_env().map_err(|e| CliError::Runtime(e.to_string()))?;
    let d = isa::detected();
    let mut detail = [("neon", d.neon), ("dotprod", d.dotprod), ("i8mm", d.i8mm)]
        .into_iter()
        .filter_map(|(name, on)| on.then_some(name))
        .collect::<Vec<_>>()
        .join(" ");
    let unused = isa::unused_detected();
    if !unused.is_empty() {
        detail += &format!("; unused: {}", unused.join(" "));
    }
    let detail = if detail.is_empty() {
        String::new()
    } else {
        format!(" ({detail})")
    };
    println!("detected: {}{detail}", d.level().name());
    println!("effective: {}", isa::caps().level().name());
    Ok(())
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
            rows,
            context,
            all_logits,
            dims,
            iters,
            warmup,
            seed,
            json,
            inputs,
            profile,
            prefer_speed,
        } => {
            let dir = model.is_dir();
            let (misplaced, applies) = if dir {
                let onnx_only = [
                    ("--dims", dims.is_some()),
                    ("--inputs", inputs.is_some()),
                    ("--profile", profile),
                    ("--prefer-speed", prefer_speed),
                ];
                (onnx_only.into_iter().find(|f| f.1), "an .onnx file")
            } else {
                let dir_only = [
                    ("--rows", rows.is_some()),
                    ("--context", context.is_some()),
                    ("--all-logits", all_logits),
                ];
                (dir_only.into_iter().find(|f| f.1), "a model directory")
            };
            if let Some((flag, _)) = misplaced {
                let msg = format!("{flag} applies only to {applies}, and {model:?} is not one");
                // built, so the subcommand's usage line carries the `turbonnx bench` name.
                let mut cli = Cli::command();
                cli.build();
                let kind = clap::error::ErrorKind::ArgumentConflict;
                match cli.find_subcommand_mut("bench") {
                    Some(bench) => bench.error(kind, msg).exit(),
                    None => cli.error(kind, msg).exit(),
                }
            }
            if dir {
                bench::rows_cmd(
                    &model,
                    &rows.map_or_else(
                        || vec![1, 2, 4, 8, 16],
                        |r| r.into_iter().map(|m| m as usize).collect(),
                    ),
                    context.unwrap_or(512),
                    bench::RowsArgs {
                        iters,
                        warmup,
                        seed,
                        json,
                        all_logits,
                    },
                )
            } else {
                bench::bench_cmd(
                    &model,
                    bench::BenchArgs {
                        dims_map: dims.unwrap_or_default(),
                        iters,
                        warmup,
                        seed,
                        json,
                        inputs,
                        profile,
                        prefer_speed,
                    },
                )
            }
        }
        Command::Fetch {
            repo,
            revision,
            layers,
            no_weights,
            out,
        } => fetch::fetch_cmd(&repo, &revision, layers, no_weights, out),
        Command::Generate {
            model,
            prompt,
            chat,
            max_tokens,
            sampling,
            controls,
            prompt_cache,
            lookup,
            json,
        } => controls.load().and_then(|controls| {
            let sampler = sampling.config(&model)?;
            llm::generate_cmd(
                &model,
                llm::GenerateArgs {
                    prompt: prompt.as_deref(),
                    chat: chat.as_deref(),
                    max_tokens,
                    sampler,
                    json,
                    controls,
                    prompt_cache: prompt_cache.as_deref(),
                    lookup: lookup.map_or(0, |k| k as usize),
                },
            )
        }),
        Command::Chat {
            model,
            max_tokens,
            sampling,
            controls,
            prompt_cache,
            lookup,
            json,
        } => controls.load().and_then(|controls| {
            let sampler = sampling.config(&model)?;
            llm::chat_cmd(
                &model,
                max_tokens,
                sampler,
                controls,
                prompt_cache.as_deref(),
                lookup.map_or(0, |k| k as usize),
                json,
            )
        }),
        Command::Verify {
            model,
            oracle,
            json,
        } => llm::verify_cmd(&model, &oracle, json),
        Command::Isa => isa_cmd(),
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

#[cfg(test)]
mod tests {
    use super::Sampling;
    use turbonnx_llm::SamplerConfig;

    fn sampling(temperature: Option<f32>, top_k: Option<usize>, top_p: Option<f32>) -> Sampling {
        Sampling {
            temperature,
            top_k,
            top_p,
            min_p: 0.0,
            seed: 0,
            greedy: false,
        }
    }

    /// Each given flag overrides only its own field of the file's sampling, `--greedy` ignores
    /// the file, and a file every flag overrides is not read at all.
    #[test]
    fn sampling_flags_override_generation_config_one_by_one() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("generation_config.json");
        let config = r#"{"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95}"#;
        std::fs::write(&file, config).unwrap();
        let cfg = |s: Sampling| s.config(dir.path()).ok().unwrap();
        let from_file = SamplerConfig {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            ..SamplerConfig::GREEDY
        };
        assert_eq!(cfg(sampling(None, None, None)), from_file);
        let top_k_5 = SamplerConfig {
            top_k: 5,
            ..from_file
        };
        assert_eq!(cfg(sampling(None, Some(5), None)), top_k_5);
        let greedy = Sampling {
            greedy: true,
            ..sampling(None, None, None)
        };
        assert_eq!(cfg(greedy), SamplerConfig::GREEDY);

        std::fs::write(&file, r#"{"do_sample": true, "top_k": "many"}"#).unwrap();
        assert!(sampling(None, None, None).config(dir.path()).is_err());
        let all = SamplerConfig {
            temperature: 0.7,
            top_k: 3,
            top_p: 0.5,
            ..SamplerConfig::GREEDY
        };
        assert_eq!(cfg(sampling(Some(0.7), Some(3), Some(0.5))), all);
    }
}
