//! The config-driven decoder for the L1 dense families: embeddings, pre-norm attention and
//! gated MLP blocks with each family's extras (q/k/v norms, k = v, sandwich norms, multipliers,
//! layer scalars, softcapping), a KV cache, and greedy or sampled generation.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::Path;

use rayon::prelude::*;
use sha2::{Digest, Sha256};
use turbonnx_core::{DType, Tensor};
use turbonnx_cpu::{
    AttnOpts, GEMM_SMALL_OUTPUTS, RopeLayout, RopeTable, attention, gelu_erf, gelu_tanh,
    matmul_f32, matvec_f32, rms_norm, rope_apply, silu,
};

use crate::config::{Activation, LayerSpec, ModelSpec, spec_from_config};
use crate::lookup::{Lookup, LookupStats, MAX_DRAFT};
use crate::{ChatTemplate, ModelFingerprint, Result, Sampler, Tokenizer, TurbonnxError, Weights};

/// Rows of the output head widened to f32 at a time (2 MiB at hidden 1024): of 512 to 4096,
/// Qwen3-0.6B decoded fastest at 512 (G1 Task 9e). Above `GEMM_SMALL_OUTPUTS`, for
/// `head_logits`' bits.
const HEAD_CHUNK: usize = 512;

/// Called with each oracle capture point: `embed`, `layer.<i>`, `final_norm` (each token-major
/// `[T, hidden]`) and `logits` (`[vocab]` for the last position).
pub type Hook<'a> = &'a mut dyn FnMut(&str, &[f32]);

fn shape_err(msg: String) -> TurbonnxError {
    TurbonnxError::Shape(msg)
}

fn zeros(a: usize, b: usize) -> Result<Vec<f32>> {
    let n = a
        .checked_mul(b)
        .ok_or_else(|| shape_err(format!("{a} x {b} values overflow")))?;
    Ok(vec![0f32; n])
}

struct Linear {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    n_out: usize,
    n_in: usize,
}

/// Most rows a forward keeps a single-row product's bits for: the token before a draft and
/// [`MAX_DRAFT`] draft tokens.
const VERIFY_ROWS: usize = MAX_DRAFT + 1;
// every verify width runs on `matmul_f32`'s multi-row kernel when the shape allows.
const _: () = assert!(VERIFY_ROWS <= turbonnx_cpu::GEMM_ROWS_MAX);

/// Whether a product of `m` rows (`k` inputs, `n` outputs) runs one row at a time so that each
/// row has a single-row product's bits. On aarch64 `matmul_f32` gives 2 to 16 rows those bits
/// itself when `multi_row_kernel_takes`; other shapes go to gemm's multi-row path, which sums
/// in another order, and are small. Elsewhere nothing is kept (x86_64's gemm sums 1 row and
/// many rows in different orders at every size).
fn per_row(m: usize, n: usize, k: usize) -> bool {
    cfg!(target_arch = "aarch64")
        && (2..=VERIFY_ROWS).contains(&m)
        && n > 0
        && k > 0
        && !turbonnx_cpu::multi_row_kernel_takes(m, n, k)
}

impl Linear {
    fn apply(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let mut out = zeros(rows, self.n_out)?;
        if per_row(rows, self.n_out, self.n_in) {
            for (x, o) in x
                .chunks_exact(self.n_in)
                .zip(out.chunks_exact_mut(self.n_out))
            {
                matmul_f32(x, &self.w, 1, self.n_in, self.n_out, o)?;
            }
        } else {
            matmul_f32(x, &self.w, rows, self.n_in, self.n_out, &mut out)?;
        }
        if let Some(b) = &self.b {
            for row in out.chunks_exact_mut(self.n_out) {
                for (o, &bias) in row.iter_mut().zip(b) {
                    *o += bias;
                }
            }
        }
        Ok(out)
    }

    /// Splits a fused `[sum(rows), n_in]` projection into consecutive row blocks.
    fn split(w: Vec<f32>, n_in: usize, rows: &[usize]) -> Vec<Linear> {
        let mut rest = w.as_slice();
        rows.iter()
            .map(|&n_out| {
                let (head, tail) = rest.split_at(n_out * n_in);
                rest = tail;
                Linear {
                    w: head.to_vec(),
                    b: None,
                    n_out,
                    n_in,
                }
            })
            .collect()
    }
}

struct Layer {
    spec: LayerSpec,
    rope: RopeTable,
    input_norm: Vec<f32>,
    /// Gemma 4's post_attention_layernorm, on the attention output.
    attn_out_norm: Option<Vec<f32>>,
    /// The norm before the MLP: post_attention_layernorm (Llama style) or
    /// pre_feedforward_layernorm (Gemma 4).
    mlp_in_norm: Vec<f32>,
    /// Gemma 4's post_feedforward_layernorm, on the MLP output.
    mlp_out_norm: Option<Vec<f32>>,
    q: Linear,
    k: Linear,
    /// `None` when v is k_proj's output (k = v).
    v: Option<Linear>,
    o: Linear,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    gate: Linear,
    up: Linear,
    down: Linear,
    scalar: Option<f32>,
}

pub struct Decoder {
    spec: ModelSpec,
    /// The load error is kept: only what needs the tokenizer gives it.
    tokenizer: Result<Tokenizer>,
    chat_template: Option<ChatTemplate>,
    // ponytail: the embeddings and an untied head stay in their stored dtype (mmapped) and are
    // widened per use: one row per token for the lookup, HEAD_CHUNK rows at a time for the
    // logits, so a large vocabulary costs its bf16 bytes, not 2x. That widening is redone per
    // token (V x H conversions beside the V x H matvec); K1's bf16 kernels drop it.
    embed: Tensor,
    /// `None` when tied to the embeddings.
    lm_head: Option<Tensor>,
    norm: Vec<f32>,
    layers: Vec<Layer>,
}

/// Contiguous `[positions, kv_heads, head_dim]` keys and values per layer, and the ids they
/// were computed from. Sliding-window layers keep every position; the window is applied when
/// attending.
// ponytail: f32 rows, 2 x layers x kv_heads x head_dim x 4 bytes per position (224 KiB for
// Qwen3-0.6B, about 9 GB at its 40,960 positions), and sliding layers keep positions their
// window no longer sees; K1's cache drops both.
#[derive(Clone)]
pub struct KvCache {
    pub(crate) k: Vec<Vec<f32>>,
    pub(crate) v: Vec<Vec<f32>>,
    /// `(n_kv_heads, head_dim)` per layer: the shape of the model the cache was built for.
    pub(crate) shape: Vec<(usize, usize)>,
    pub(crate) ids: Vec<u32>,
}

impl KvCache {
    pub fn new(model: &Decoder) -> KvCache {
        let shape = model.cache_shape();
        KvCache {
            k: vec![Vec::new(); shape.len()],
            v: vec![Vec::new(); shape.len()],
            shape,
            ids: Vec::new(),
        }
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Positions the cache holds room for without reallocating.
    pub fn capacity(&self) -> usize {
        self.k
            .iter()
            .chain(&self.v)
            .zip(self.shape.iter().chain(&self.shape))
            .map(|(rows, &(heads, dim))| rows.capacity() / (heads * dim).max(1))
            .min()
            .unwrap_or(0)
    }

    /// The token ids whose keys and values the cache holds, in position order.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Drops every position from `len` on; a longer `len` changes nothing.
    pub fn truncate(&mut self, len: usize) {
        // Also trims keys and values a failed forward appended past the ids.
        let len = len.min(self.ids.len());
        for ((k, v), &(heads, dim)) in self.k.iter_mut().zip(&mut self.v).zip(&self.shape) {
            k.truncate(len * heads * dim);
            v.truncate(len * heads * dim);
        }
        self.ids.truncate(len);
    }

    /// Room for `positions` in total, allocated once instead of by doubling. A failed
    /// allocation is left to the growth that follows.
    fn reserve(&mut self, positions: usize) {
        let more = positions.saturating_sub(self.ids.len());
        for ((k, v), &(heads, dim)) in self.k.iter_mut().zip(&mut self.v).zip(&self.shape) {
            if let Some(n) = more.checked_mul(heads * dim) {
                let _ = k.try_reserve_exact(n);
                let _ = v.try_reserve_exact(n);
            }
        }
    }

    /// Writes the cache as a prompt cache file of the model `fp` names: the magic `TNXKVC\r\n`, the
    /// format version, the turbonnx version that computed the keys and values (a length byte
    /// and the text), `fp`, the layer count and each layer's `(kv_heads, head_dim)`, the id
    /// count, the ids, each layer's keys then values (f32, so a load gives back the same bits),
    /// and a sha256 of all of that. Integers are little-endian u32, the id count u64.
    pub fn save(&self, w: &mut impl Write, fp: &ModelFingerprint) -> Result<()> {
        let u32_of = |n: usize| {
            u32::try_from(n).map_err(|_| shape_err(format!("{n} does not fit a prompt cache")))
        };
        let mut w = Hashing {
            io: w,
            sha: Sha256::new(),
            read: 0,
        };
        w.put(CACHE_MAGIC)?;
        w.put(&CACHE_VERSION.to_le_bytes())?;
        w.put(&[ENGINE.len() as u8])?;
        w.put(ENGINE.as_bytes())?;
        w.put(&fp.0)?;
        w.put(&u32_of(self.shape.len())?.to_le_bytes())?;
        for &(heads, dim) in &self.shape {
            w.put(&u32_of(heads)?.to_le_bytes())?;
            w.put(&u32_of(dim)?.to_le_bytes())?;
        }
        let n = self.ids.len();
        w.put(&(n as u64).to_le_bytes())?;
        let mut buf = Vec::with_capacity(CHUNK_VALUES * 4);
        for chunk in self.ids.chunks(CHUNK_VALUES) {
            buf.clear();
            buf.extend(chunk.iter().flat_map(|id| id.to_le_bytes()));
            w.put(&buf)?;
        }
        for ((k, v), &(heads, dim)) in self.k.iter().zip(&self.v).zip(&self.shape) {
            let row = mul(n, mul(heads, dim)?)?;
            for rows in [k, v] {
                let rows = rows
                    .get(..row)
                    .ok_or_else(|| shape_err("the KV cache holds fewer rows than ids".into()))?;
                for chunk in rows.chunks(CHUNK_VALUES) {
                    buf.clear();
                    buf.extend(chunk.iter().flat_map(|x| x.to_le_bytes()));
                    w.put(&buf)?;
                }
            }
        }
        let sum = w.sha.finalize();
        w.io.write_all(&sum)?;
        Ok(())
    }

    /// Reads a cache [`KvCache::save`] wrote for `model`, whose fingerprint is `fp`, from a
    /// stream of unknown length. A file from another turbonnx version, for another model or of
    /// another shape, more ids than the model has positions, an id outside the vocabulary, a
    /// short or longer file, or any changed byte (the sha256 at its end) is an error. Rows are
    /// reserved as their bytes arrive, so memory follows the bytes actually read.
    pub fn load(model: &Decoder, r: &mut impl Read, fp: &ModelFingerprint) -> Result<KvCache> {
        let spec = &model.spec;
        let (max, vocab) = (spec.max_position_embeddings, spec.vocab_size);
        Self::read(model.cache_shape(), max, vocab, r, None, fp)
    }

    /// [`KvCache::load`] from a file, from its current position: the length the header gives
    /// is checked against the file's before anything is reserved, and then rows are reserved
    /// whole.
    pub fn load_file(
        model: &Decoder,
        file: &mut std::fs::File,
        fp: &ModelFingerprint,
    ) -> Result<KvCache> {
        use std::io::Seek;
        let len = file
            .metadata()?
            .len()
            .saturating_sub(file.stream_position()?);
        let spec = &model.spec;
        let (max, vocab) = (spec.max_position_embeddings, spec.vocab_size);
        let mut r = std::io::BufReader::new(file);
        Self::read(model.cache_shape(), max, vocab, &mut r, Some(len), fp)
    }

    /// The loader. `len` is the stream's length when known.
    pub(crate) fn read(
        shape: Vec<(usize, usize)>,
        max_positions: usize,
        vocab: usize,
        r: &mut impl Read,
        len: Option<u64>,
        fp: &ModelFingerprint,
    ) -> Result<KvCache> {
        let bad = |why: String| TurbonnxError::Model(format!("prompt cache: {why}"));
        let mut r = Hashing {
            io: r,
            sha: Sha256::new(),
            read: 0,
        };
        let mut magic = [0u8; 8];
        r.take(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Err(bad("not a turbonnx prompt cache file".into()));
        }
        // ponytail: any other turbonnx version is refused, even one whose forward is unchanged;
        // reuse across releases is not worth silently wrong keys and values.
        let other = |by: String| {
            bad(format!(
                "written by {by}, this is turbonnx {ENGINE} (format {CACHE_VERSION}); caches do \
                 not carry over between versions, delete the file"
            ))
        };
        // the format first: an older one has no engine text where this one reads it.
        let version = r.u32()?;
        if version != CACHE_VERSION {
            return Err(other(format!("another turbonnx (format {version})")));
        }
        let mut engine = [0u8; 1];
        r.take(&mut engine)?;
        let mut engine = vec![0u8; usize::from(engine[0])];
        r.take(&mut engine)?;
        if engine != ENGINE.as_bytes() {
            let by = String::from_utf8_lossy(&engine);
            return Err(other(format!(
                "turbonnx {} (format {version})",
                by.escape_debug()
            )));
        }
        let mut file_fp = [0u8; 32];
        r.take(&mut file_fp)?;
        if file_fp != fp.0 {
            return Err(bad(
                "written for another model (its weights, config or tokenizer differ)".into(),
            ));
        }
        let layers = r.u32()? as usize;
        if layers != shape.len() {
            return Err(bad(format!(
                "{layers} layers, the model has {}",
                shape.len()
            )));
        }
        for (i, &want) in shape.iter().enumerate() {
            let got = (r.u32()? as usize, r.u32()? as usize);
            if got != want {
                return Err(bad(format!(
                    "layer {i} has (kv heads, head_dim) {got:?}, the model {want:?}"
                )));
            }
        }
        let n = r.u64()?;
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= max_positions)
            .ok_or_else(|| {
                bad(format!(
                    "{n} ids, past the model's {max_positions} positions"
                ))
            })?;
        // the whole file's length, from the header, before anything is reserved.
        let expected = (|| {
            let n = u64::try_from(n).ok()?;
            let mut total = r.read.checked_add(n.checked_mul(4)?)?;
            for &(heads, dim) in &shape {
                let layer = n.checked_mul(u64::try_from(heads).ok()?)?;
                let layer = layer
                    .checked_mul(u64::try_from(dim).ok()?)?
                    .checked_mul(8)?;
                total = total.checked_add(layer)?;
            }
            total.checked_add(32)
        })()
        .ok_or_else(|| bad("the header gives a file too large to address".into()))?;
        if let Some(len) = len
            && expected != len
        {
            return Err(bad(format!(
                "the header gives a file of {expected} bytes, the file holds {len}"
            )));
        }
        let whole = len.is_some();
        let mut ids = Vec::new();
        r.values(n, &mut ids, u32::from_le_bytes, whole)?;
        if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(bad(format!("id {id} is outside the vocabulary of {vocab}")));
        }
        let mut cache = KvCache {
            k: Vec::with_capacity(shape.len()),
            v: Vec::with_capacity(shape.len()),
            shape,
            ids,
        };
        for &(heads, dim) in &cache.shape {
            let row = mul(n, mul(heads, dim)?)?;
            for out in [&mut cache.k, &mut cache.v] {
                let mut rows = Vec::new();
                r.values(row, &mut rows, f32::from_le_bytes, whole)?;
                out.push(rows);
            }
        }
        let sum = r.sha.finalize();
        let mut stored = [0u8; 32];
        r.io.read_exact(&mut stored).map_err(eof)?;
        if stored[..] != sum[..] {
            return Err(bad("checksum mismatch: the file is damaged".into()));
        }
        if r.io.read(&mut [0u8; 1])? != 0 {
            return Err(bad("bytes after the end of the cache".into()));
        }
        Ok(cache)
    }
}

/// The first bytes of a prompt cache file.
pub const CACHE_MAGIC: &[u8; 8] = b"TNXKVC\r\n";
const CACHE_VERSION: u32 = 2;
/// The turbonnx version whose forward computed a cache's keys and values.
const ENGINE: &str = env!("CARGO_PKG_VERSION");
/// Values converted per write or read (256 KiB).
const CHUNK_VALUES: usize = 1 << 16;

fn eof(e: std::io::Error) -> TurbonnxError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        TurbonnxError::Model("prompt cache: the file is truncated".into())
    } else {
        e.into()
    }
}

/// A reader or writer that hashes every byte passed through it; `read` counts those read.
struct Hashing<'a, T> {
    io: &'a mut T,
    sha: Sha256,
    read: u64,
}

impl<T: Write> Hashing<'_, T> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.sha.update(bytes);
        Ok(self.io.write_all(bytes)?)
    }
}

impl<T: Read> Hashing<'_, T> {
    fn take(&mut self, out: &mut [u8]) -> Result<()> {
        self.io.read_exact(out).map_err(eof)?;
        self.sha.update(&*out);
        self.read = self.read.saturating_add(out.len() as u64);
        Ok(())
    }

    fn u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.take(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.take(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Appends `n` 4-byte values to `out`: reserved up front with `try_reserve_exact` when
    /// `whole` (the stream's length was checked), else a chunk at a time as bytes arrive.
    fn values<V>(
        &mut self,
        n: usize,
        out: &mut Vec<V>,
        conv: fn([u8; 4]) -> V,
        whole: bool,
    ) -> Result<()> {
        let reserve = |out: &mut Vec<V>, k: usize| {
            out.try_reserve(k)
                .map_err(|e| shape_err(format!("prompt cache: {n} values: {e}")))
        };
        if whole {
            out.try_reserve_exact(n)
                .map_err(|e| shape_err(format!("prompt cache: {n} values: {e}")))?;
        }
        let mut buf = vec![0u8; n.min(CHUNK_VALUES) * 4];
        let mut left = n;
        while left > 0 {
            let len = left.min(CHUNK_VALUES);
            if !whole {
                reserve(out, len)?;
            }
            let bytes = &mut buf[..len * 4];
            self.take(bytes)?;
            out.extend(bytes.as_chunks::<4>().0.iter().map(|b| conv(*b)));
            left -= len;
        }
        Ok(())
    }
}

/// Why generation ended.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stop {
    /// An end-of-sequence id, kept as the last token.
    Eos,
    /// `max_new_tokens` were generated.
    MaxTokens,
    /// The next token would sit past `max_position_embeddings`.
    MaxPosition,
    /// The decoded text holds this stop string; the token that completed it is the last.
    String(String),
}

impl Stop {
    pub fn as_str(&self) -> &'static str {
        match self {
            Stop::Eos => "eos",
            Stop::MaxTokens => "max_tokens",
            Stop::MaxPosition => "max_position",
            Stop::String(_) => "stop_string",
        }
    }
}

/// What generation does after a sampled token, as a control hook decides.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Control {
    Continue,
    /// Append these ids as if generated, then go on after them. They run together with the
    /// sampled token as one multi-row forward, as a prompt does.
    Force(Vec<u32>),
    Stop(Stop),
}

/// Generated tokens (without the prompt), why they ended, and how many prompt tokens were
/// served from the cache instead of being run again.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    pub ids: Vec<u32>,
    pub stop: Stop,
    pub reused: usize,
    /// What prompt lookup did, when it was on.
    pub lookup: Option<LookupStats>,
}

impl Generation {
    /// The generated ids decoded without end-of-sequence ids or skipped special tokens, cut
    /// after the stop string when one ended generation: the last token can decode past it.
    pub fn text(&self, tok: &Tokenizer) -> Result<String> {
        let ids: Vec<u32> = (self.ids.iter().copied())
            .filter(|id| !tok.eos_ids.contains(id))
            .collect();
        let mut text = tok.decode(&ids, true)?;
        if let Stop::String(s) = &self.stop
            && let Some(i) = text.find(s.as_str())
        {
            text.truncate(i + s.len());
        }
        Ok(text)
    }
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F16 | DType::BF16 | DType::F64)
}

/// `n` for a tensor under `<prefix>layers.<n>.`.
fn layer_index(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)
        .and_then(|r| r.strip_prefix("layers."))
        .and_then(|r| r.split('.').next())
        .and_then(|n| n.parse::<usize>().ok())
}

/// `layer <n>` for a tensor under `<prefix>layers.<n>.`, else `config`.
fn place(name: &str, prefix: &str) -> String {
    layer_index(name, prefix).map_or_else(|| "config".to_string(), |n| format!("layer {n}"))
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| shape_err(format!("{a} x {b} overflows")))
}

struct Loader<'a> {
    weights: &'a Weights,
    prefix: &'static str,
    used: BTreeSet<String>,
}

impl Loader<'_> {
    /// A float tensor of exactly `shape`, marked as consumed.
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self.weights.get(name)?;
        if !is_float(t.dtype()) {
            return Err(TurbonnxError::Unsupported(format!(
                "unsupported: dtype {:?} of tensor {name} in {}",
                t.dtype(),
                place(name, self.prefix)
            )));
        }
        if t.shape() != shape {
            return Err(shape_err(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                t.shape()
            )));
        }
        self.used.insert(name.to_string());
        Ok(t)
    }

    // ponytail: every other weight is widened to f32 at load: bf16/f16 checkpoints take 2x their
    // stored bytes (4x a future int8 one) and the whole model stays resident; K1 adds bf16/quant
    // kernels that read stored dtypes.
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.tensor(name, shape)?.to_f32_vec()
    }

    fn linear(&mut self, base: &str, n_out: usize, n_in: usize, bias: bool) -> Result<Linear> {
        Ok(Linear {
            w: self.f32(&format!("{base}.weight"), &[n_out, n_in])?,
            b: if bias {
                Some(self.f32(&format!("{base}.bias"), &[n_out])?)
            } else {
                None
            },
            n_out,
            n_in,
        })
    }
}

/// Widens `out.len()` elements of `t`, starting at element `start`, to f32.
fn widen(t: &Tensor, start: usize, out: &mut [f32]) -> Result<()> {
    let size = t.dtype().size_of();
    let range = start.checked_mul(size).zip(
        start
            .checked_add(out.len())
            .and_then(|e| e.checked_mul(size)),
    );
    let bytes = range
        .and_then(|(a, b)| t.bytes().get(a..b))
        .ok_or_else(|| shape_err(format!("rows past the end of a {:?} tensor", t.shape())))?;
    match t.dtype() {
        DType::F32 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*b);
            }
        }
        DType::BF16 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = half::bf16::from_le_bytes(*b).to_f32();
            }
        }
        DType::F16 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = half::f16::from_le_bytes(*b).to_f32();
            }
        }
        DType::F64 => {
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
                *o = f64::from_le_bytes(*b) as f32;
            }
        }
        other => {
            return Err(TurbonnxError::Unsupported(format!(
                "unsupported: dtype {other:?} in weights"
            )));
        }
    }
    Ok(())
}

thread_local! {
    /// The head rows this thread widened last, kept so the next token widens into them without
    /// zero-filling a fresh buffer.
    // ponytail: up to (HEAD_CHUNK + GEMM_SMALL_OUTPUTS) x hidden f32 per pool thread for the
    // life of the thread (3 MiB at hidden 1024, 15 MiB at 5120); K1's bf16 kernels drop it.
    static HEAD_ROWS: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
}

/// `x[m, h] . table[vocab, h]^T` (the output head, `[m, vocab]`), widened HEAD_CHUNK rows at a
/// time, one rayon task per chunk, each chunk widened once for all m rows. A last chunk of
/// `GEMM_SMALL_OUTPUTS` rows or fewer joins the one before it, so every chunk takes gemm's
/// matrix-vector path, as one product over the whole table would: each logit of a single row
/// has that product's bits at any thread count. On aarch64 each of 2 to 16 rows has them too:
/// a chunk's product runs on `matmul_f32`'s multi-row kernel, or one row at a time (`per_row`).
fn head_logits(table: &Tensor, x: &[f32], vocab: usize) -> Result<Vec<f32>> {
    let h = table.shape().get(1).copied().unwrap_or(0);
    if h == 0 || x.is_empty() || !x.len().is_multiple_of(h) || vocab == 0 {
        return Err(shape_err(format!(
            "output head: {} values are not rows of a {:?} table",
            x.len(),
            table.shape()
        )));
    }
    let m = x.len() / h;
    let mut logits = zeros(m, vocab)?;
    let mut lens = Vec::with_capacity(vocab / HEAD_CHUNK + 1);
    let mut rest = vocab;
    while rest > 0 {
        let len = if rest <= HEAD_CHUNK + GEMM_SMALL_OUTPUTS {
            rest
        } else {
            HEAD_CHUNK
        };
        lens.push(len);
        rest -= len;
    }
    // each chunk's start and its slice of every row.
    let mut chunks: Vec<(usize, Vec<&mut [f32]>)> = (lens.iter())
        .scan(0, |start, &len| {
            *start += len;
            Some((*start - len, Vec::with_capacity(m)))
        })
        .collect();
    for mut row in logits.chunks_exact_mut(vocab) {
        for (chunk, &len) in chunks.iter_mut().zip(&lens) {
            let (out, next) = row.split_at_mut(len);
            chunk.1.push(out);
            row = next;
        }
    }
    chunks.into_par_iter().try_for_each(|(start, mut outs)| {
        HEAD_ROWS.with(|cell| {
            let mut rows = cell.take();
            let len = outs[0].len();
            let need = len * h;
            let done = rows
                .try_reserve_exact(need.saturating_sub(rows.len()))
                .map_err(|e| shape_err(format!("output head rows: {e}")))
                .and_then(|()| {
                    if rows.len() < need {
                        rows.resize(need, 0.0);
                    }
                    widen(table, start * h, &mut rows[..need])?;
                    let w = &rows[..need];
                    if m == 1 || per_row(m, len, h) {
                        for (x, out) in x.chunks_exact(h).zip(outs.iter_mut()) {
                            matvec_f32(x, w, out)?;
                        }
                        return Ok(());
                    }
                    let mut block = zeros(m, len)?;
                    matmul_f32(x, w, m, h, len, &mut block)?;
                    for (out, b) in outs.iter_mut().zip(block.chunks_exact(len)) {
                        out.copy_from_slice(b);
                    }
                    Ok(())
                });
            cell.set(rows);
            done
        })
    })?;
    Ok(logits)
}

impl Decoder {
    /// Reads `config.json`, the safetensors weights, the tokenizer and (when the model has one)
    /// the chat template. Every tensor must be consumed by the spec, except the multimodal
    /// globals a text-only decoder skips on purpose. A tokenizer that fails to load fails only
    /// [`Decoder::tokenizer`] and generation, so a model is still verified on ids. A bad
    /// `TURBONNX_ISA` value is an error here, as it is when an ONNX session is built.
    pub fn load(dir: &Path) -> Result<Decoder> {
        turbonnx_cpu::isa::check_env().map_err(|e| TurbonnxError::Model(e.to_string()))?;
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| crate::path_error(&path, e))?;
        let config: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| TurbonnxError::Model(format!("config.json: {e}")))?;
        let spec = spec_from_config(&config)?;
        let weights = Weights::open(dir)?;
        let tokenizer = Tokenizer::from_dir(dir);
        let chat_template = match ChatTemplate::from_dir(dir) {
            Ok(t) => Some(t),
            Err(TurbonnxError::Model(m)) if m.starts_with("no chat template") => None,
            Err(e) => return Err(e),
        };

        let p = spec.prefix;
        let mut has_layer = vec![false; spec.layers.len()];
        for i in weights
            .names()
            .into_iter()
            .filter_map(|n| layer_index(n, p))
        {
            if let Some(seen) = has_layer.get_mut(i) {
                *seen = true;
            }
        }
        if let Some(i) = has_layer.iter().position(|&seen| !seen) {
            return Err(TurbonnxError::Model(format!(
                "config.json: num_hidden_layers is {}, but the weights hold no tensors for layer {i}",
                spec.layers.len()
            )));
        }
        let (h, v) = (spec.hidden_size, spec.vocab_size);
        let mut ld = Loader {
            weights: &weights,
            prefix: p,
            used: BTreeSet::new(),
        };
        let embed = ld.tensor(&format!("{p}embed_tokens.weight"), &[v, h])?;
        let norm = ld.f32(&format!("{p}norm.weight"), &[h])?;
        let lm_head = if spec.tie_word_embeddings {
            // A tied checkpoint may still store the head; it must then be the embeddings.
            if let Ok(head) = weights.get("lm_head.weight") {
                if head.dtype() != embed.dtype()
                    || head.shape() != embed.shape()
                    || head.bytes() != embed.bytes()
                {
                    return Err(TurbonnxError::Unsupported(
                        "unsupported: tensor lm_head.weight that differs from the tied embeddings in config"
                            .to_string(),
                    ));
                }
                ld.used.insert("lm_head.weight".to_string());
            }
            None
        } else {
            Some(ld.tensor("lm_head.weight", &[v, h])?)
        };
        let layers = spec
            .layers
            .iter()
            .enumerate()
            .map(|(i, ls)| load_layer(&mut ld, &spec, i, ls))
            .collect::<Result<Vec<_>>>()?;

        for name in weights.names() {
            if !ld.used.contains(name) && !spec.skipped_prefixes.iter().any(|s| name.starts_with(s))
            {
                return Err(TurbonnxError::Unsupported(format!(
                    "unsupported: tensor {name} in {}",
                    place(name, p)
                )));
            }
        }
        Ok(Decoder {
            spec,
            tokenizer,
            chat_template,
            embed,
            lm_head,
            norm,
            layers,
        })
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// The tokenizer, or the error loading it gave.
    pub fn tokenizer(&self) -> Result<&Tokenizer> {
        self.tokenizer.as_ref().map_err(|e| match e {
            TurbonnxError::Io(e) => TurbonnxError::Io(std::io::Error::new(e.kind(), e.to_string())),
            TurbonnxError::Model(m) => TurbonnxError::Model(m.clone()),
            TurbonnxError::Unsupported(m) => TurbonnxError::Unsupported(m.clone()),
            TurbonnxError::Shape(m) => TurbonnxError::Shape(m.clone()),
            TurbonnxError::Type(m) => TurbonnxError::Type(m.clone()),
            TurbonnxError::Network(m) => TurbonnxError::Network(m.clone()),
            other => TurbonnxError::Model(other.to_string()),
        })
    }

    /// `None` when the model ships no chat template.
    pub fn chat_template(&self) -> Option<&ChatTemplate> {
        self.chat_template.as_ref()
    }

    fn cache_shape(&self) -> Vec<(usize, usize)> {
        self.layers
            .iter()
            .map(|l| (l.spec.n_kv_heads, l.spec.head_dim))
            .collect()
    }

    /// Runs `ids` at the positions after what `cache` holds, appends their keys and values,
    /// and returns the logits of the last position. On error the cache is left as it was.
    pub fn forward(
        &self,
        ids: &[u32],
        cache: &mut KvCache,
        hooks: Option<Hook>,
    ) -> Result<Vec<f32>> {
        self.forward_from(ids, cache, ids.len().saturating_sub(1), hooks)
    }

    /// `forward` that returns the logits of every position from `ids[from]` on, row after row
    /// (`[ids.len() - from, vocab]`), as a speculative verify step needs. On aarch64, for up to
    /// 16 ids, each row's logits, keys and values have the bits that running the ids one
    /// `forward` at a time gives.
    pub fn forward_rows(&self, ids: &[u32], cache: &mut KvCache, from: usize) -> Result<Vec<f32>> {
        self.forward_from(ids, cache, from, None)
    }

    fn forward_from(
        &self,
        ids: &[u32],
        cache: &mut KvCache,
        from: usize,
        mut hooks: Option<Hook>,
    ) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Err(shape_err("forward needs at least one token".into()));
        }
        if from >= ids.len() {
            return Err(shape_err(format!(
                "logits from row {from} of a forward of {} tokens",
                ids.len()
            )));
        }
        if cache.shape != self.cache_shape() {
            return Err(shape_err(format!(
                "the KV cache was built for another model: (kv heads, head_dim) per layer {:?}, this model {:?}",
                cache.shape,
                self.cache_shape()
            )));
        }
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= self.spec.vocab_size) {
            return Err(TurbonnxError::Model(format!(
                "token id {bad} is outside the vocabulary of {}",
                self.spec.vocab_size
            )));
        }
        let pos = cache.len();
        if pos
            .checked_add(ids.len())
            .is_none_or(|e| e > self.spec.max_position_embeddings)
        {
            return Err(shape_err(format!(
                "{} token{} after position {pos} would pass max_position_embeddings {}",
                ids.len(),
                if ids.len() == 1 { "" } else { "s" },
                self.spec.max_position_embeddings
            )));
        }
        match self.run(ids, cache, pos, from, &mut hooks) {
            Ok(logits) => {
                cache.ids.extend_from_slice(ids);
                Ok(logits)
            }
            Err(e) => {
                cache.truncate(pos);
                Err(e)
            }
        }
    }

    fn run(
        &self,
        ids: &[u32],
        cache: &mut KvCache,
        pos: usize,
        from: usize,
        hooks: &mut Option<Hook>,
    ) -> Result<Vec<f32>> {
        let mut emit = |name: &str, v: &[f32]| {
            if let Some(h) = hooks {
                h(name, v);
            }
        };
        let (t, h) = (ids.len(), self.spec.hidden_size);
        let eps = self.spec.rms_norm_eps;
        let mut x = zeros(t, h)?;
        for (row, &id) in x.chunks_exact_mut(h).zip(ids) {
            widen(&self.embed, id as usize * h, row)?;
        }
        if let Some(s) = self.spec.embed_scale {
            x.iter_mut().for_each(|v| *v *= s);
        }
        emit("embed", &x);
        let positions: Vec<usize> = (pos..pos + t).collect();
        for (i, layer) in self.layers.iter().enumerate() {
            x = self.layer(layer, i, x, &positions, cache)?;
            emit(&format!("layer.{i}"), &x);
        }
        let mut normed = zeros(t, h)?;
        rms_norm(&x, &self.norm, eps, false, &mut normed)?;
        emit("final_norm", &normed);
        let mut logits = self.head(&normed[from * h..])?;
        if let Some(s) = self.spec.logits_scaling {
            logits.iter_mut().for_each(|v| *v /= s);
        }
        if let Some(cap) = self.spec.final_logit_softcap {
            logits.iter_mut().for_each(|v| *v = (*v / cap).tanh() * cap);
        }
        emit("logits", &logits);
        // The config's numbers are all finite in f32, so this only trips on weights that
        // overflow; the sampler must never see it.
        if let Some(i) = logits.iter().position(|v| !v.is_finite()) {
            return Err(TurbonnxError::Model(format!(
                "forward produced non-finite logits (first at token {}: {})",
                i % self.spec.vocab_size,
                logits[i]
            )));
        }
        Ok(logits)
    }

    fn norm(&self, x: &[f32], w: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; x.len()];
        rms_norm(x, w, self.spec.rms_norm_eps, false, &mut out)?;
        Ok(out)
    }

    fn residual(&self, x: &mut [f32], y: &[f32]) {
        match self.spec.residual_multiplier {
            Some(m) => x.iter_mut().zip(y).for_each(|(a, &b)| *a += b * m),
            None => x.iter_mut().zip(y).for_each(|(a, &b)| *a += b),
        }
    }

    fn layer(
        &self,
        l: &Layer,
        i: usize,
        mut x: Vec<f32>,
        positions: &[usize],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let t = positions.len();
        let normed = self.norm(&x, &l.input_norm)?;
        let mut a = self.attention(l, i, &normed, positions, cache)?;
        if let Some(w) = &l.attn_out_norm {
            a = self.norm(&a, w)?;
        }
        self.residual(&mut x, &a);

        let normed = self.norm(&x, &l.mlp_in_norm)?;
        let mut gate = l.gate.apply(&normed, t)?;
        let up = l.up.apply(&normed, t)?;
        match self.spec.activation {
            Activation::Silu => silu(&mut gate),
            Activation::GeluTanh => gelu_tanh(&mut gate),
            Activation::GeluErf => gelu_erf(&mut gate),
        }
        gate.iter_mut().zip(&up).for_each(|(g, &u)| *g *= u);
        let mut m = l.down.apply(&gate, t)?;
        if let Some(w) = &l.mlp_out_norm {
            m = self.norm(&m, w)?;
        }
        self.residual(&mut x, &m);
        if let Some(s) = l.scalar {
            x.iter_mut().for_each(|v| *v *= s);
        }
        Ok(x)
    }

    fn attention(
        &self,
        l: &Layer,
        i: usize,
        x: &[f32],
        positions: &[usize],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let (t, s) = (positions.len(), &l.spec);
        let mut q = l.q.apply(x, t)?;
        let mut k = l.k.apply(x, t)?;
        let mut v = match &l.v {
            Some(v) => v.apply(x, t)?,
            None => k.clone(),
        };
        if let Some(w) = &l.q_norm {
            q = self.norm(&q, w)?;
        }
        if let Some(w) = &l.k_norm {
            k = self.norm(&k, w)?;
        }
        if s.v_norm {
            v = self.norm(&v, &vec![1.0; s.head_dim])?;
        }
        rope_apply(&mut q, positions, &l.rope)?;
        rope_apply(&mut k, positions, &l.rope)?;
        cache.k[i].extend_from_slice(&k);
        cache.v[i].extend_from_slice(&v);
        let o = attention(
            &q,
            &cache.k[i],
            &cache.v[i],
            positions[0],
            &AttnOpts {
                n_heads: self.spec.n_heads,
                n_kv_heads: s.n_kv_heads,
                head_dim: s.head_dim,
                scale: s.attn_scale,
                window: s.window,
                softcap: None,
                sinks: None,
            },
        )?;
        l.o.apply(&o, t)
    }

    /// Logits for each row of `x`, HEAD_CHUNK vocabulary rows per task.
    fn head(&self, x: &[f32]) -> Result<Vec<f32>> {
        let table = self.lm_head.as_ref().unwrap_or(&self.embed);
        head_logits(table, x, self.spec.vocab_size)
    }

    /// Generates up to `max_new_tokens` after `prompt`, stopping after any end-of-sequence id
    /// (which is kept) or before a token past `max_position_embeddings`. `on_token` sees each
    /// token as it is chosen.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<Generation> {
        let mut cache = KvCache::new(self);
        self.generate_with_cache(prompt, max_new_tokens, sampler, &mut cache, on_token)
    }

    /// `generate` that keeps `cache` across calls, as a chat does turn after turn: the positions
    /// whose ids equal the start of `prompt` are kept, the rest are rolled back, and only the
    /// new prompt tokens run. Afterwards the cache holds `prompt` and every generated token but
    /// the last.
    pub fn generate_with_cache(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        cache: &mut KvCache,
        on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<Generation> {
        let go_on = |_: &[u32]| Ok(Control::Continue);
        self.generate_controlled(prompt, max_new_tokens, sampler, cache, go_on, on_token)
    }

    /// `generate_with_cache` with a control hook, called with the ids generated so far after
    /// each sampled token that is not end-of-sequence. `Control::Force` appends ids, which are
    /// passed to `on_token` but not themselves shown to the hook. They count towards
    /// `max_new_tokens` and must fit the model's context: they are cut to both, and when the
    /// context cuts them generation ends there with `Stop::MaxPosition`. When generation ends
    /// right after forced ids, the cache lacks them as it lacks the last token.
    pub fn generate_controlled(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        cache: &mut KvCache,
        control: impl FnMut(&[u32]) -> Result<Control>,
        on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<Generation> {
        self.generate_lookup(prompt, max_new_tokens, sampler, cache, 0, control, on_token)
    }

    /// `generate_controlled` with prompt lookup: after each token, up to `lookup` (at most
    /// [`MAX_DRAFT`]) tokens that followed the latest earlier occurrence of the text's last 3, 2
    /// or 1 tokens are verified in the same forward, and the ones greedy decoding would have
    /// chosen are taken at once. Greedy only: any other sampler setting is an error. The
    /// draft's length adapts, and drafting stops when too few drafts are accepted. The hook and
    /// `on_token` see the taken tokens in order, as in a plain run, and the cache ends as a plain
    /// run's would. On aarch64 each row of a verify step has a plain step's bits, so the ids are
    /// a plain greedy run's; elsewhere a near-tie can go another way (x86_64's gemm sums one row
    /// and several rows in different orders).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_lookup(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        cache: &mut KvCache,
        lookup: usize,
        control: impl FnMut(&[u32]) -> Result<Control>,
        on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<Generation> {
        if lookup > MAX_DRAFT {
            return Err(TurbonnxError::Model(format!(
                "prompt lookup drafts at most {MAX_DRAFT} tokens, not {lookup}"
            )));
        }
        if lookup > 0 && !sampler.is_greedy() {
            return Err(TurbonnxError::Model(
                "prompt lookup needs greedy decoding: temperature 0 and no top-k, top-p, min-p \
                 or repetition penalty"
                    .into(),
            ));
        }
        let eos_ids = &self.tokenizer()?.eos_ids;
        let run = Run {
            max_pos: self.spec.max_position_embeddings,
            eos_ids,
            lookup,
        };
        let forward = |ids: &[u32], cache: &mut KvCache, from| self.forward_rows(ids, cache, from);
        run.generate(
            forward,
            prompt,
            max_new_tokens,
            sampler,
            cache,
            control,
            on_token,
        )
    }
}

/// The generation loop's model-independent settings.
pub(crate) struct Run<'a> {
    pub max_pos: usize,
    pub eos_ids: &'a [u32],
    /// Most draft tokens per step; 0 drafts none.
    pub lookup: usize,
}

impl Run<'_> {
    /// The generation loop over `forward` (`Decoder::forward_rows`'s contract).
    ///
    /// Each forward runs `next` (the sampled token and any forced ids, which the cache lacks)
    /// and then a draft; its rows give the logits after the last of `next` and after each
    /// draft token. A draft token equal to the token sampled there is taken without a forward,
    /// as its keys and values are already in the cache; the first that differs (or the row
    /// after the last draft token) gives the next token as sampled, and the cache is cut back
    /// to the positions taken before the next forward and before returning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate(
        &self,
        mut forward: impl FnMut(&[u32], &mut KvCache, usize) -> Result<Vec<f32>>,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        cache: &mut KvCache,
        mut control: impl FnMut(&[u32]) -> Result<Control>,
        mut on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<Generation> {
        let max_pos = self.max_pos;
        // At least one prompt token runs, for the logits of the first new token.
        let reused = cache
            .ids
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt.len().saturating_sub(1));
        let mut out = Generation {
            ids: Vec::new(),
            stop: Stop::MaxTokens,
            reused,
            lookup: (self.lookup > 0).then(LookupStats::default),
        };
        if max_new_tokens == 0 {
            return Ok(out);
        }
        cache.truncate(reused);
        cache.reserve(prompt.len().saturating_add(max_new_tokens).min(max_pos));
        let mut history = prompt.to_vec();
        let from = prompt.len().saturating_sub(reused + 1);
        let mut rows = forward(&prompt[reused..], cache, from)?;
        let vocab = rows.len();
        let mut spec = Lookup::new(self.lookup);
        // the draft the rows were verified against, and the row the next token comes from.
        let (mut draft, mut at) = (Vec::new(), 0);
        let mut next = Vec::new();
        let mut past_context = false;
        // a closure, so an error from `on_token`, the hook or a forward still cuts the cache.
        let stop = (|| -> Result<Stop> {
            Ok(loop {
                let token = sampler.sample(&rows[at * vocab..][..vocab], &history);
                history.push(token);
                out.ids.push(token);
                next.clear();
                next.push(token);
                let hit = draft.get(at) == Some(&token);
                if at < draft.len() {
                    spec.compared(hit);
                }
                on_token(token)?;
                if self.eos_ids.contains(&token) {
                    break Stop::Eos;
                }
                match control(&out.ids)? {
                    Control::Continue => {}
                    Control::Stop(stop) => break stop,
                    Control::Force(mut ids) => {
                        // positions left after the sampled token's.
                        let room = max_pos.saturating_sub(history.len());
                        past_context = ids.len() > room;
                        ids.truncate((max_new_tokens - out.ids.len()).min(room));
                        for &id in &ids {
                            on_token(id)?;
                        }
                        history.extend_from_slice(&ids);
                        out.ids.extend_from_slice(&ids);
                        next.extend(ids);
                    }
                }
                if out.ids.len() == max_new_tokens {
                    break Stop::MaxTokens;
                }
                if past_context || history.len() > max_pos {
                    break Stop::MaxPosition;
                }
                if hit && next.len() == 1 {
                    at += 1;
                    continue;
                }
                if !draft.is_empty() {
                    spec.adapt(at + usize::from(hit) == draft.len());
                }
                // forced ids cancel what is left of the draft.
                cache.truncate(history.len() - next.len());
                let limit = (VERIFY_ROWS.saturating_sub(next.len()))
                    .min(max_new_tokens - out.ids.len() - 1)
                    .min(max_pos - history.len());
                draft = spec.draft(&history, limit);
                if !draft.is_empty() {
                    spec.stats.verifies += 1;
                }
                let ids = [&next[..], &draft[..]].concat();
                rows = forward(&ids, cache, next.len() - 1)?;
                at = 0;
            })
        })();
        // nothing past the last token is kept, as in a plain run, even on an error.
        cache.truncate(history.len() - next.len());
        out.stop = stop?;
        if let Some(stats) = &mut out.lookup {
            *stats = spec.stats;
        }
        Ok(out)
    }
}

fn load_layer(ld: &mut Loader, spec: &ModelSpec, i: usize, ls: &LayerSpec) -> Result<Layer> {
    let base = format!("{}layers.{i}.", spec.prefix);
    let (h, inter) = (spec.hidden_size, spec.intermediate_size);
    let q_out = mul(spec.n_heads, ls.head_dim)?;
    let kv_out = mul(ls.n_kv_heads, ls.head_dim)?;
    let attn = format!("{base}self_attn.");
    let mlp = format!("{base}mlp.");

    let (q, k, v, gate, up) = if spec.fused_qkv_gate_up {
        let qkv_out = mul(2, kv_out)?
            .checked_add(q_out)
            .ok_or_else(|| shape_err("qkv rows overflow".into()))?;
        let qkv = ld.f32(&format!("{attn}qkv_proj.weight"), &[qkv_out, h])?;
        let [q, k, v] = <[Linear; 3]>::try_from(Linear::split(qkv, h, &[q_out, kv_out, kv_out]))
            .map_err(|_| shape_err("qkv split".into()))?;
        let gate_up = ld.f32(&format!("{mlp}gate_up_proj.weight"), &[mul(2, inter)?, h])?;
        let [gate, up] = <[Linear; 2]>::try_from(Linear::split(gate_up, h, &[inter, inter]))
            .map_err(|_| shape_err("gate_up split".into()))?;
        (q, k, Some(v), gate, up)
    } else {
        let ab = spec.attention_bias;
        let v = if ls.k_eq_v {
            None
        } else {
            Some(ld.linear(&format!("{attn}v_proj"), kv_out, h, ab)?)
        };
        (
            ld.linear(&format!("{attn}q_proj"), q_out, h, ab)?,
            ld.linear(&format!("{attn}k_proj"), kv_out, h, ab)?,
            v,
            ld.linear(&format!("{mlp}gate_proj"), inter, h, spec.mlp_bias)?,
            ld.linear(&format!("{mlp}up_proj"), inter, h, spec.mlp_bias)?,
        )
    };
    let o = ld.linear(&format!("{attn}o_proj"), h, q_out, spec.attention_out_bias)?;
    let down = ld.linear(&format!("{mlp}down_proj"), h, inter, spec.mlp_bias)?;
    let head_norm = |ld: &mut Loader, name: &str| -> Result<Option<Vec<f32>>> {
        if ls.qk_norm {
            Ok(Some(
                ld.f32(&format!("{attn}{name}.weight"), &[ls.head_dim])?,
            ))
        } else {
            Ok(None)
        }
    };
    let q_norm = head_norm(ld, "q_norm")?;
    let k_norm = head_norm(ld, "k_norm")?;
    let input_norm = ld.f32(&format!("{base}input_layernorm.weight"), &[h])?;
    let post_attention = ld.f32(&format!("{base}post_attention_layernorm.weight"), &[h])?;
    let (attn_out_norm, mlp_in_norm, mlp_out_norm) = if spec.sandwich_norms {
        (
            Some(post_attention),
            ld.f32(&format!("{base}pre_feedforward_layernorm.weight"), &[h])?,
            Some(ld.f32(&format!("{base}post_feedforward_layernorm.weight"), &[h])?),
        )
    } else {
        (None, post_attention, None)
    };
    let scalar = if ls.layer_scalar {
        Some(ld.f32(&format!("{base}layer_scalar"), &[1])?[0])
    } else {
        None
    };
    let rope = RopeTable::new(
        ls.rope,
        ls.head_dim,
        ls.rotary_dim,
        ls.rope_theta,
        spec.max_position_embeddings,
        RopeLayout::NeoX,
    )?;
    Ok(Layer {
        spec: ls.clone(),
        rope,
        input_norm,
        attn_out_norm,
        mlp_in_norm,
        mlp_out_norm,
        q,
        k,
        v,
        o,
        q_norm,
        k_norm,
        gate,
        up,
        down,
        scalar,
    })
}

#[cfg(test)]
mod tests {
    use turbonnx_core::{DType, Storage, Tensor};

    /// A header whose id count gives a file far larger than the one read is refused, from a
    /// file, before anything is reserved: the error is the length one, not an allocation or a
    /// truncation found after reserving a layer of rows.
    #[test]
    fn a_prompt_cache_header_longer_than_its_file_is_refused_before_reserving() {
        let shape = vec![(1024, 1024); 4];
        let fp = crate::ModelFingerprint([1; 32]);
        let empty = super::KvCache {
            k: vec![Vec::new(); 4],
            v: vec![Vec::new(); 4],
            shape: shape.clone(),
            ids: Vec::new(),
        };
        let mut bytes = Vec::new();
        empty.save(&mut bytes, &fp).unwrap();
        let at = bytes.len() - 32 - 8;
        let n: u64 = 1 << 24;
        bytes[at..at + 8].copy_from_slice(&n.to_le_bytes());
        let len = Some(bytes.len() as u64);
        let max = usize::MAX;
        let got = super::KvCache::read(shape, max, 16, &mut bytes.as_slice(), len, &fp);
        match got {
            Err(crate::TurbonnxError::Model(m)) => assert!(
                m.contains(&format!("the file holds {}", bytes.len())),
                "{m}"
            ),
            other => panic!(
                "expected the length refused, got {:?}",
                other.map(|c| c.len())
            ),
        }
    }

    /// A header whose implied length is past u64 is refused as soon as it is read, from a
    /// stream of unknown length as from a file.
    #[test]
    fn a_prompt_cache_header_too_large_to_address_is_refused_from_a_stream() {
        let shape = vec![(1024, 1024)];
        let fp = crate::ModelFingerprint([1; 32]);
        let empty = super::KvCache {
            k: vec![Vec::new()],
            v: vec![Vec::new()],
            shape: shape.clone(),
            ids: Vec::new(),
        };
        let mut bytes = Vec::new();
        empty.save(&mut bytes, &fp).unwrap();
        let at = bytes.len() - 32 - 8;
        let n: u64 = 1 << 44;
        bytes[at..at + 8].copy_from_slice(&n.to_le_bytes());
        for len in [None, Some(bytes.len() as u64)] {
            let (shape, max) = (shape.clone(), usize::MAX);
            match super::KvCache::read(shape, max, 16, &mut bytes.as_slice(), len, &fp) {
                Err(crate::TurbonnxError::Model(m)) => {
                    assert!(m.contains("too large to address"), "{len:?}: {m}")
                }
                other => panic!(
                    "{len:?}: expected refused, got {:?}",
                    other.map(|c| c.len())
                ),
            }
        }
    }

    /// The chunked head gives each logit the bits one product over the whole widened table
    /// gives, at 1, 2 and 8 threads, for vocabularies whose last chunk is joined to the one
    /// before it (a tail of 1 or 256 rows) or kept (257 rows), and one below a chunk.
    #[test]
    fn head_logits_match_one_product_over_the_table() {
        let h = 99;
        let mut s = 1u32;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let x: Vec<f32> = (0..h).map(|_| next()).collect();
        let chunk = super::HEAD_CHUNK;
        let small = turbonnx_cpu::GEMM_SMALL_OUTPUTS;
        for vocab in [300, chunk * 3 + 1, chunk * 3 + small, chunk * 3 + small + 1] {
            let bytes: Vec<u8> = (0..vocab * h)
                .flat_map(|_| half::bf16::from_f32(next()).to_le_bytes())
                .collect();
            let table = Tensor::new(DType::BF16, vec![vocab, h], Storage::Owned(bytes)).unwrap();
            let wide = table.to_f32_vec().unwrap();
            let mut want = vec![0f32; vocab];
            turbonnx_cpu::matmul_f32(&x, &wide, 1, h, vocab, &mut want).unwrap();
            for threads in [1, 2, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let got = pool
                    .install(|| super::head_logits(&table, &x, vocab))
                    .unwrap();
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "vocab {vocab}, {threads} threads");
            }
            // no rows: an error, not a panic.
            assert!(super::head_logits(&table, &[], vocab).is_err());
        }
    }

    use super::{Control, Generation, KvCache, Run, Stop};
    use crate::{Result, Sampler, SamplerConfig};
    use std::cell::{Cell, RefCell};

    const FAKE_VOCAB: usize = 40;
    const FAKE_EOS: u32 = 39;

    /// One forward of the fake: the draft tokens it carried and the tokens emitted before it.
    #[derive(Debug, Clone, Copy)]
    struct Step {
        draft: usize,
        emitted: usize,
    }

    /// What a generation over the fake gave: the result (an empty one on an error, kept in
    /// `err`), the cache's ids, every id `on_token` saw, every id list the hook saw, and the
    /// forwards.
    struct Seen {
        g: Generation,
        err: Option<String>,
        cache: Vec<u32>,
        tokens: Vec<u32>,
        hooks: Vec<Vec<u32>>,
        steps: Vec<Step>,
    }

    /// The generation loop over a fake model whose token after a context is `next(context)`
    /// (one-hot logits) and whose cache holds only ids, greedy.
    fn fake(
        next: &dyn Fn(&[u32]) -> u32,
        prompt: &[u32],
        max_new: usize,
        max_pos: usize,
        lookup: usize,
        control: &mut dyn FnMut(&[u32]) -> Result<Control>,
    ) -> Seen {
        let emitted = Cell::new(0);
        let steps = RefCell::new(Vec::new());
        let forward = |ids: &[u32], cache: &mut KvCache, from: usize| -> Result<Vec<f32>> {
            assert!(
                cache.ids.len() + ids.len() <= max_pos,
                "a forward past max_pos"
            );
            steps.borrow_mut().push(Step {
                draft: ids.len() - from - 1,
                emitted: emitted.get(),
            });
            let mut ctx = cache.ids.clone();
            let mut rows = Vec::new();
            for (j, &id) in ids.iter().enumerate() {
                ctx.push(id);
                if j >= from {
                    let mut row = vec![0f32; FAKE_VOCAB];
                    row[next(&ctx) as usize] = 1.0;
                    rows.extend(row);
                }
            }
            cache.ids.extend_from_slice(ids);
            Ok(rows)
        };
        let mut cache = KvCache {
            k: Vec::new(),
            v: Vec::new(),
            shape: Vec::new(),
            ids: Vec::new(),
        };
        let (mut tokens, mut hooks) = (Vec::new(), Vec::new());
        let run = Run {
            max_pos,
            eos_ids: &[FAKE_EOS],
            lookup,
        };
        let mut sampler = Sampler::new(SamplerConfig::GREEDY).unwrap();
        let g = run
            .generate(
                forward,
                prompt,
                max_new,
                &mut sampler,
                &mut cache,
                |ids| {
                    hooks.push(ids.to_vec());
                    control(ids)
                },
                |id| {
                    emitted.set(emitted.get() + 1);
                    tokens.push(id);
                    Ok(())
                },
            )
            .map_err(|e| e.to_string());
        let empty = Generation {
            ids: Vec::new(),
            stop: Stop::MaxTokens,
            reused: 0,
            lookup: None,
        };
        let (g, err) = g.map_or_else(|e| (empty, Some(e)), |g| (g, None));
        Seen {
            g,
            err,
            cache: cache.ids,
            tokens,
            hooks,
            steps: steps.into_inner(),
        }
    }

    /// The prompt `1 2 .. 20` copied over and over, except that every 11th position goes
    /// elsewhere, which no draft foresees.
    fn copying(ctx: &[u32]) -> u32 {
        let last = *ctx.last().unwrap();
        if ctx.len().is_multiple_of(11) {
            (last * 7 + 3) % 20 + 1
        } else {
            last % 20 + 1
        }
    }

    /// Ids 1 to 8 from a hash of the whole context: drafts find matches but rarely the token.
    fn noisy(ctx: &[u32]) -> u32 {
        let h = ctx.iter().fold(0x9E37_79B9u32, |h, &t| {
            (h ^ t).wrapping_mul(0x85EB_CA6B).rotate_left(13)
        });
        h % 8 + 1
    }

    const PROMPT: [u32; 20] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    ];

    /// Asserts that `lookup` and a plain run give the same ids, stop, cache ids, `on_token`
    /// stream and hook calls; returns the lookup run.
    fn same_as_plain(
        next: &dyn Fn(&[u32]) -> u32,
        max_new: usize,
        max_pos: usize,
        control: &dyn Fn(&[u32]) -> Result<Control>,
        what: &str,
    ) -> Seen {
        let plain = fake(next, &PROMPT, max_new, max_pos, 0, &mut |ids| control(ids));
        let spec = fake(next, &PROMPT, max_new, max_pos, 15, &mut |ids| control(ids));
        assert_eq!(
            (&spec.g.ids, &spec.g.stop),
            (&plain.g.ids, &plain.g.stop),
            "{what}"
        );
        assert_eq!(spec.err, plain.err, "{what}: error");
        assert_eq!(spec.cache, plain.cache, "{what}: cache ids");
        assert_eq!(spec.tokens, plain.tokens, "{what}: on_token");
        assert_eq!(spec.hooks, plain.hooks, "{what}: hook");
        assert!(plain.steps.iter().all(|s| s.draft == 0), "{what}");
        assert_eq!(plain.g.lookup, None);
        // the hook sees each sampled token but an end-of-sequence id, and no forced one.
        let eos = usize::from(spec.g.stop == Stop::Eos);
        let forced = spec.tokens.len() - spec.hooks.len() - eos;
        if plain.err.is_none() && forced == 0 {
            // every compared draft token is counted, and only those.
            let stats = spec.g.lookup.unwrap();
            assert_eq!(stats.drafted, compared(&spec), "{what}: {stats:?}");
        }
        spec
    }

    /// The draft tokens a run without forced ids compared: per verify step, the tokens its
    /// rows gave (one per row read) up to the draft's length.
    fn compared(s: &Seen) -> usize {
        let ends = (s.steps.iter().skip(1))
            .map(|st| st.emitted)
            .chain([s.tokens.len()]);
        (s.steps.iter().zip(ends))
            .map(|(st, end)| (end - st.emitted).min(st.draft))
            .sum()
    }

    /// Each verify step's (draft length, accepted count): the tokens emitted before the next
    /// forward, less the one the rows gave after the draft or at a miss.
    fn verifies(s: &Seen) -> Vec<(usize, usize)> {
        (s.steps.windows(2))
            .filter(|w| w[0].draft > 0)
            .map(|w| (w[0].draft, w[1].emitted - w[0].emitted - 1))
            .collect()
    }

    /// Bar (i): with lookup on, the ids, the cache and what the hook and `on_token` see equal a
    /// plain greedy run's, over a fake model, across misses, full accepts (k growing past 1)
    /// and the floor turning drafting off; at every max_new_tokens and context length, and
    /// with an end-of-sequence id inside an accepted run.
    #[test]
    fn lookup_gives_a_plain_greedy_runs_ids_and_cache() {
        let go = |_: &[u32]| Ok(Control::Continue);
        let s = same_as_plain(&copying, 120, 400, &go, "copying");
        let v = verifies(&s);
        assert!(
            v.iter().any(|&(d, a)| a == d && d > 2),
            "no full accept past k 2: {v:?}"
        );
        assert!(v.iter().any(|&(d, a)| a < d), "no miss: {v:?}");
        let stats = s.g.lookup.unwrap();
        assert!(
            stats.cool_downs == 0 && stats.accepted > stats.drafted / 2,
            "{stats:?}"
        );
        // the last verify step has no forward after it to count from.
        assert!(stats.accepted >= v.iter().map(|x| x.1).sum::<usize>());

        let s = same_as_plain(&noisy, 120, 400, &go, "noisy");
        let stats = s.g.lookup.unwrap();
        assert!(stats.cool_downs > 0 && stats.drafted >= 16, "{stats:?}");
        let verifies = s.steps.iter().filter(|st| st.draft > 0).count();
        assert!(
            verifies * 2 < s.steps.len(),
            "drafting went on: {:?}",
            s.steps
        );

        for max_new in 1..=45 {
            for max_pos in [PROMPT.len() + 1, PROMPT.len() + 9, PROMPT.len() + 23, 400] {
                let what = format!("max_new {max_new}, max_pos {max_pos}");
                same_as_plain(&copying, max_new, max_pos, &go, &what);
            }
        }
        for eos_at in 24..40 {
            let next = |ctx: &[u32]| {
                if ctx.len() == eos_at {
                    FAKE_EOS
                } else {
                    copying(ctx)
                }
            };
            let s = same_as_plain(&next, 60, 400, &go, &format!("eos at {eos_at}"));
            assert_eq!(s.g.stop, Stop::Eos);
        }
    }

    /// Text that turns to copying late is speculated again: noise first pauses drafting (a run
    /// of plain steps as long as the cool-down), and after the switch to copying the prompt a
    /// verify step accepts 3 draft tokens or more, all as a plain run.
    #[test]
    fn copying_that_starts_late_is_speculated_again() {
        let switch = PROMPT.len() + 120;
        let late = move |ctx: &[u32]| {
            if ctx.len() < switch {
                noisy(ctx)
            } else {
                ctx.last().unwrap() % 20 + 1
            }
        };
        let go = |_: &[u32]| Ok(Control::Continue);
        let s = same_as_plain(&late, 240, 400, &go, "late copying");
        assert!(s.g.lookup.unwrap().cool_downs > 0, "{:?}", s.g.lookup);
        let pause = (s.steps)
            .chunk_by(|a, b| a.draft == 0 && b.draft == 0)
            .map(<[Step]>::len)
            .max()
            .unwrap();
        assert!(pause >= 64, "no cool-down: {:?}", s.steps);
        assert!(long_accept(&s) >= 120, "{:?}", s.steps);
    }

    /// An error from `on_token` or the hook inside an accepted run still leaves the cache a
    /// plain run's: the draft rows past the last token taken are cut.
    #[test]
    fn an_error_inside_an_accepted_run_leaves_a_plain_runs_cache() {
        let go = |_: &[u32]| Ok(Control::Continue);
        let at = long_accept(&same_as_plain(&copying, 120, 400, &go, "copying")) + 2;
        let fail = move |ids: &[u32]| {
            if ids.len() == at {
                Err(crate::TurbonnxError::Model("hook failed".into()))
            } else {
                Ok(Control::Continue)
            }
        };
        let s = same_as_plain(&copying, 120, 400, &fail, "hook error");
        assert!(s.err.unwrap().contains("hook failed"));
        assert_eq!(s.cache.len(), PROMPT.len() + at - 1);
    }

    /// A verify step that accepted at least 3 draft tokens: the tokens emitted before it.
    fn long_accept(s: &Seen) -> usize {
        let i = (s.steps.windows(2))
            .position(|w| w[0].draft >= 3 && w[1].emitted - w[0].emitted > 3)
            .unwrap();
        s.steps[i].emitted
    }

    /// Task 9f: a hook `Stop` on the second token of an accepted run ends generation there,
    /// with nothing after it emitted or cached; forced ids there cancel the rest of the draft.
    /// Both as a plain run.
    #[test]
    fn a_stop_or_forced_ids_inside_an_accepted_run_act_as_in_a_plain_run() {
        let go = |_: &[u32]| Ok(Control::Continue);
        let at = long_accept(&same_as_plain(&copying, 120, 400, &go, "copying")) + 2;
        let stop = move |ids: &[u32]| {
            Ok(if ids.len() == at {
                Control::Stop(Stop::String("x".into()))
            } else {
                Control::Continue
            })
        };
        let s = same_as_plain(&copying, 120, 400, &stop, "stop");
        assert_eq!(s.g.ids.len(), at);
        assert_eq!(s.tokens.len(), at);
        assert_eq!(s.cache.len(), PROMPT.len() + at - 1);

        let force = move |ids: &[u32]| {
            Ok(if ids.len() == at {
                Control::Force(vec![33, 34])
            } else {
                Control::Continue
            })
        };
        let s = same_as_plain(&copying, 120, 400, &force, "force");
        assert_eq!(s.g.ids[at..at + 2], [33, 34]);
        // a forward follows the forced ids at once: the rest of the draft is dropped.
        assert!(
            s.steps.iter().any(|st| st.emitted == at + 2),
            "{:?}",
            s.steps
        );
    }
}
