// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/upsamplebase.h,
// onnxruntime/core/providers/cpu/tensor/upsample.cc. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Resize (opsets 10-19) and GridSample (opsets 16-22, 2-D).
//!
//! Resize follows `Upsample<T>::Compute`: resolve the roi, then either
//! `scales` (output = floor(scale * input)) or `sizes` (scale = output /
//! input), then `BaseCompute`: an empty output returns at once, an output
//! shaped like the input is a plain copy, and everything else goes to the
//! nearest / linear / cubic kernel in the sibling files. Every coordinate
//! is computed in `f32` in ORT's order, so results match ORT's numbers.

mod cubic;
mod grid_sample;
mod linear;
mod nearest;

pub(crate) use grid_sample::{grid_sample, grid_sample_static_unsupported};

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};

use super::{Node, checked_product, norm_axis};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Nearest,
    Linear,
    Cubic,
}

/// `ResizeCoordinateTransformationMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Transform {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    TfHalfPixelForNn,
    AlignCorners,
    Asymmetric,
    TfCropAndResize,
}

impl Transform {
    fn parse(name: &str) -> Result<Transform> {
        Ok(match name {
            "half_pixel" => Transform::HalfPixel,
            "half_pixel_symmetric" => Transform::HalfPixelSymmetric,
            "pytorch_half_pixel" => Transform::PytorchHalfPixel,
            "tf_half_pixel_for_nn" => Transform::TfHalfPixelForNn,
            "align_corners" => Transform::AlignCorners,
            "asymmetric" => Transform::Asymmetric,
            "tf_crop_and_resize" => Transform::TfCropAndResize,
            other => {
                return Err(TurbonnxError::Model(format!(
                    "Resize: coordinate_transformation_mode {other:?} is not supported"
                )));
            }
        })
    }

    /// `GetOriginalCoordinateFromResizedCoordinate`: the input coordinate
    /// output index `x` samples. The `f64` steps are where ORT's C++ mixes
    /// in a `double` literal.
    fn original(self, x: f32, scale: f32, len_out: f32, len_in: f32, start: f32, end: f32) -> f32 {
        match self {
            Transform::HalfPixel => ((x + 0.5) / scale) - 0.5,
            Transform::HalfPixelSymmetric => {
                let output_width = scale * len_in;
                let adjustment = len_out / output_width;
                let center = len_in / 2.0;
                let offset = center * (1.0 - adjustment);
                (f64::from(offset) + (f64::from(x) + 0.5) / f64::from(scale) - 0.5) as f32
            }
            Transform::PytorchHalfPixel => {
                if len_out > 1.0 {
                    (x + 0.5) / scale - 0.5
                } else {
                    0.0
                }
            }
            Transform::TfHalfPixelForNn => (x + 0.5) / scale,
            Transform::AlignCorners => {
                if len_out == 1.0 {
                    0.0
                } else {
                    x * (len_in - 1.0) / (len_out - 1.0)
                }
            }
            Transform::Asymmetric => x / scale,
            Transform::TfCropAndResize => {
                if len_out > 1.0 {
                    // arm64 ORT contracts `start * (len_in - 1) + q` into
                    // one fused multiply-add.
                    start.mul_add(
                        len_in - 1.0,
                        (x * (end - start) * (len_in - 1.0)) / (len_out - 1.0),
                    )
                } else {
                    (0.5 * f64::from(start + end) * f64::from(len_in - 1.0)) as f32
                }
            }
        }
    }
}

/// `ResizeNearestMode`; `Simple` is the opset-10 rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NearestMode {
    Simple,
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

/// `kNearestModeEps`: a coordinate this close to `.5` counts as a tie.
const NEAREST_MODE_EPS: f32 = 1e-6;

impl NearestMode {
    fn parse(name: &str) -> Result<NearestMode> {
        Ok(match name {
            "round_prefer_floor" => NearestMode::RoundPreferFloor,
            "round_prefer_ceil" => NearestMode::RoundPreferCeil,
            "floor" => NearestMode::Floor,
            "ceil" => NearestMode::Ceil,
            other => {
                return Err(TurbonnxError::Model(format!(
                    "Resize: nearest_mode {other:?} is not supported"
                )));
            }
        })
    }

    /// `GetNearestPixelFromOriginal`. `as i64` saturates and sends NaN to
    /// 0, as ORT's cast does on arm64; the caller clamps into the axis.
    fn pixel(self, x: f32, downsample: bool) -> i64 {
        let tie = || (x - x.floor() - 0.5).abs() <= NEAREST_MODE_EPS;
        let v = match self {
            NearestMode::Simple => {
                if downsample {
                    x.ceil()
                } else {
                    x.trunc()
                }
            }
            NearestMode::RoundPreferFloor if tie() => x.floor(),
            NearestMode::RoundPreferCeil if tie() => x.ceil(),
            NearestMode::RoundPreferFloor | NearestMode::RoundPreferCeil => x.round(),
            NearestMode::Floor => x.floor(),
            NearestMode::Ceil => x.ceil(),
        };
        v as i64
    }
}

/// Resize's element types (ORT registers f32, i32, i8 and u8).
trait Elem: Copy + Send + Sync + 'static {
    fn to_f32(self) -> f32;
    /// ORT's `static_cast<T>(float)` as it behaves on the pinned build:
    /// f32 -> i32 saturates (NaN -> 0) and the 8-bit types keep the low
    /// byte of that i32 (300.0 -> 44 for both i8 and u8).
    fn from_f32(v: f32) -> Self;
}

impl Elem for f32 {
    fn to_f32(self) -> f32 {
        self
    }
    fn from_f32(v: f32) -> f32 {
        v
    }
}

impl Elem for i32 {
    fn to_f32(self) -> f32 {
        self as f32
    }
    fn from_f32(v: f32) -> i32 {
        v as i32
    }
}

impl Elem for i8 {
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
    fn from_f32(v: f32) -> i8 {
        v as i32 as i8
    }
}

impl Elem for u8 {
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
    fn from_f32(v: f32) -> u8 {
        v as i32 as u8
    }
}

/// Everything a kernel needs to map output positions back to the input.
struct Geometry<'a> {
    in_dims: &'a [usize],
    out_dims: &'a [usize],
    scales: &'a [f32],
    /// `[starts.., ends..]`, `2 * rank` long.
    roi: &'a [f32],
    transform: Transform,
    extrapolation_value: f32,
}

impl Geometry<'_> {
    /// The input coordinate output index `i` on `axis` samples; a unit
    /// scale maps one-to-one without the transform (and its roi).
    fn source(&self, axis: usize, i: usize) -> f32 {
        let scale = self.scales[axis];
        if scale == 1.0 {
            return i as f32;
        }
        let rank = self.in_dims.len();
        self.transform.original(
            i as f32,
            scale,
            self.out_dims[axis] as f32,
            self.in_dims[axis] as f32,
            self.roi[axis],
            self.roi[rank + axis],
        )
    }

    /// tf_crop_and_resize writes `extrapolation_value` where the source
    /// coordinate leaves `[0, len - 1]`.
    fn outside(&self, axis: usize, v: f32) -> bool {
        self.transform == Transform::TfCropAndResize
            && (v < 0.0 || v > self.in_dims[axis].saturating_sub(1) as f32)
    }

    /// The batch/channel axes a kernel carries through unresampled must
    /// keep their length. Their scale is 1, so they do -- unless `sizes`
    /// asked for a length whose ratio only rounds to 1.0f (dims past
    /// 2^24), where ORT would read or write past its buffers.
    fn check_kept(&self, axes: &[usize]) -> Result<()> {
        if axes.iter().any(|&a| self.in_dims[a] != self.out_dims[a]) {
            return Err(TurbonnxError::Shape(format!(
                "Resize: output dims {:?} must keep input dims {:?} on axes {axes:?}",
                self.out_dims, self.in_dims
            )));
        }
        Ok(())
    }

    /// The `N * C` planes of an NCHW-style kernel.
    fn planes(&self) -> Result<usize> {
        self.check_kept(&[0, 1])?;
        checked_product("Resize", &self.in_dims[..2])
    }
}

fn dtype_err(x: &Tensor) -> TurbonnxError {
    TurbonnxError::Type(format!(
        "Resize: input type {:?} is not supported (f32, i32, i8, u8)",
        x.dtype()
    ))
}

/// `a`'s elements in row-major order, borrowed when already contiguous.
fn row_major<T: Clone>(a: &ArrayD<T>) -> Cow<'_, [T]> {
    match a.as_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(a.iter().cloned().collect()),
    }
}

fn unsupported(node: &Node, what: &str) -> TurbonnxError {
    TurbonnxError::Unsupported {
        op: format!("Resize ({what})"),
        domain: node.proto.domain.clone(),
        opset: node.opset,
    }
}

struct Attrs {
    mode: Mode,
    antialias: bool,
    /// `keep_aspect_ratio_policy` is something other than `stretch`.
    keeps_aspect: bool,
    axes: Vec<i64>,
    extrapolation_value: f32,
    transform: Transform,
    nearest_mode: NearestMode,
    cubic_coeff_a: f32,
    exclude_outside: bool,
}

/// The `UpsampleBase` constructor's attribute parsing, in its order.
fn parse_attrs(node: &Node) -> Result<Attrs> {
    let mode_name = node.attr_s("mode").unwrap_or_else(|| "nearest".to_string());
    let mode = match mode_name.as_str() {
        "nearest" => Mode::Nearest,
        "linear" => Mode::Linear,
        "cubic" => Mode::Cubic,
        other => {
            return Err(TurbonnxError::Model(format!(
                "Resize: mode {other:?} is not supported (nearest, linear, cubic)"
            )));
        }
    };
    let mut antialias = false;
    let mut keeps_aspect = false;
    let mut axes = Vec::new();
    if node.opset >= 18 {
        antialias = node.attr_i("antialias").unwrap_or(0) != 0;
        if antialias && mode == Mode::Nearest {
            return Err(TurbonnxError::Model(
                "Resize: antialias needs mode linear or cubic".to_string(),
            ));
        }
        let policy = node
            .attr_s("keep_aspect_ratio_policy")
            .unwrap_or_else(|| "stretch".to_string());
        keeps_aspect = match policy.as_str() {
            "stretch" => false,
            "not_larger" | "not_smaller" => true,
            other => {
                return Err(TurbonnxError::Model(format!(
                    "Resize: keep_aspect_ratio_policy {other:?} is not supported"
                )));
            }
        };
        axes = node.attr_ints("axes").unwrap_or_default();
    }
    let extrapolation_value = node.attr_f("extrapolation_value").unwrap_or(0.0);
    let transform = if node.opset > 10 {
        Transform::parse(
            node.attr_s("coordinate_transformation_mode")
                .as_deref()
                .unwrap_or("half_pixel"),
        )?
    } else {
        Transform::Asymmetric
    };
    let nearest_mode = if mode == Mode::Nearest && node.opset >= 11 {
        NearestMode::parse(
            node.attr_s("nearest_mode")
                .as_deref()
                .unwrap_or("round_prefer_floor"),
        )?
    } else {
        NearestMode::Simple
    };
    let cubic_coeff_a = node.attr_f("cubic_coeff_a").unwrap_or(-0.75);
    let exclude_outside = node.attr_i("exclude_outside").unwrap_or(0) != 0;
    if exclude_outside && mode != Mode::Cubic && !(antialias && mode == Mode::Linear) {
        return Err(TurbonnxError::Model(format!(
            "Resize: exclude_outside needs mode cubic (or linear with antialias), got {mode_name}"
        )));
    }
    Ok(Attrs {
        mode,
        antialias,
        keeps_aspect,
        axes,
        extrapolation_value,
        transform,
        nearest_mode,
        cubic_coeff_a,
        exclude_outside,
    })
}

/// `ValidateAndNormalizeAxes`.
fn normalize_axes(axes: &[i64], rank: usize) -> Result<Vec<usize>> {
    let mut seen = vec![false; rank];
    let mut out = Vec::with_capacity(axes.len());
    for &a in axes {
        let n = norm_axis(a, rank)?;
        if seen[n] {
            return Err(TurbonnxError::Model(format!(
                "Resize: axes {axes:?} repeat axis {n}"
            )));
        }
        seen[n] = true;
        out.push(n);
    }
    Ok(out)
}

fn f32_data<'t>(t: &'t Tensor, what: &str) -> Result<Cow<'t, [f32]>> {
    match t {
        Tensor::F32(a) => Ok(row_major(a)),
        other => Err(TurbonnxError::Type(format!(
            "Resize: {what} must be float, got {:?}",
            other.dtype()
        ))),
    }
}

/// The roi (`Compute` + `ComputeROIWithAxes`): read only for
/// tf_crop_and_resize, else (or when absent) the full image `[0.., 1..]`.
fn resolve_roi(
    attrs: &Attrs,
    roi_input: Option<&Tensor>,
    rank: usize,
    axes: Option<&[usize]>,
) -> Result<Vec<f32>> {
    let mut roi = match roi_input {
        Some(t) if attrs.transform == Transform::TfCropAndResize => {
            // ORT reads the data (and so checks its type) only when there
            // is any.
            if t.is_empty() {
                Vec::new()
            } else {
                f32_data(t, "roi")?.into_owned()
            }
        }
        _ => {
            let mut full = vec![0.0f32; rank];
            full.extend(std::iter::repeat_n(1.0f32, rank));
            full
        }
    };
    if let Some(axes) = axes {
        let per_axis = roi.len() == 2 * axes.len();
        if !per_axis && roi.len() != 2 * rank {
            return Err(TurbonnxError::Shape(format!(
                "Resize: roi has {} values, expected 2 * rank ({}) or 2 * len(axes) ({})",
                roi.len(),
                2 * rank,
                2 * axes.len()
            )));
        }
        if per_axis {
            let mut full = vec![0.0f32; rank];
            full.extend(std::iter::repeat_n(1.0f32, rank));
            for (i, &a) in axes.iter().enumerate() {
                full[a] = roi[i];
                full[rank + a] = roi[axes.len() + i];
            }
            roi = full;
        }
    }
    Ok(roi)
}

/// `ScalesValidation`: finite, positive, and a layout the mode's kernels
/// handle.
fn validate_scales(scales: &[f32], mode: Mode) -> Result<()> {
    if let Some(s) = scales.iter().find(|s| !s.is_finite() || **s <= 0.0) {
        return Err(TurbonnxError::Shape(format!(
            "Resize: scale {s} must be finite and greater than 0"
        )));
    }
    let ok = match (mode, scales) {
        (Mode::Nearest, _) => true,
        (Mode::Linear, [_, _] | [_, _, _]) => true,
        (Mode::Linear, [s0, s1, _, s3]) => *s0 == 1.0 && (*s1 == 1.0 || *s3 == 1.0),
        (Mode::Linear, [s0, s1, _, _, _]) => *s0 == 1.0 && *s1 == 1.0,
        (Mode::Cubic, [_, _]) => true,
        (Mode::Cubic, [s0, s1, s2, s3]) => {
            *s0 == 1.0 && (*s1 == 1.0 || (*s3 == 1.0 && *s1 >= 1.0 && *s2 >= 1.0))
        }
        _ => false,
    };
    if !ok {
        return Err(TurbonnxError::Shape(format!(
            "Resize: {mode:?} mode does not support scales {scales:?} (linear: 2-D, 3-D, \
             4-D with the outer two or outer and inner scales 1, 5-D with the outer two \
             scales 1; cubic: 2-D, 4-D with the outer two scales 1)"
        )));
    }
    Ok(())
}

/// Output dims and per-axis scales from `scales` or `sizes`.
fn resolve_output(
    node: &Node,
    attrs: &Attrs,
    inputs: &[Option<&Tensor>],
    in_dims: &[usize],
    axes: Option<&[usize]>,
) -> Result<(Vec<usize>, Vec<f32>)> {
    let rank = in_dims.len();
    let (scales_idx, sizes_idx) = if node.opset > 10 {
        (2, Some(3))
    } else {
        (1, None)
    };
    let scales_t = inputs.get(scales_idx).copied().flatten();
    let sizes_t = sizes_idx.and_then(|i| inputs.get(i).copied().flatten());

    if let Some(st) = scales_t.filter(|t| !t.is_empty()) {
        if sizes_t.is_some() {
            return Err(TurbonnxError::Model(
                "Resize: only one of scales or sizes may be given".to_string(),
            ));
        }
        let data = f32_data(st, "scales")?;
        let scales = match axes {
            None if data.len() != rank => {
                return Err(TurbonnxError::Shape(format!(
                    "Resize: scales has {} values for a rank-{rank} input",
                    data.len()
                )));
            }
            None => data.into_owned(),
            Some(axes) if data.len() != axes.len() => {
                return Err(TurbonnxError::Shape(format!(
                    "Resize: scales has {} values for {} axes",
                    data.len(),
                    axes.len()
                )));
            }
            Some(axes) => {
                let mut full = vec![1.0f32; rank];
                for (&a, &s) in axes.iter().zip(data.iter()) {
                    full[a] = s;
                }
                full
            }
        };
        validate_scales(&scales, attrs.mode)?;
        // `ComputeOutputShape`: floor(scale * dim) in f32; `as i64`
        // saturates a huge product, which the size checks then reject.
        let out_dims = scales
            .iter()
            .zip(in_dims)
            .map(|(&s, &d)| dim_from_i64((s * d as f32).floor() as i64))
            .collect::<Result<Vec<_>>>()?;
        return Ok((out_dims, scales));
    }

    let Some(sz) = sizes_t.filter(|t| !t.is_empty()) else {
        return Err(TurbonnxError::Model(
            "Resize: either scales or sizes must be given".to_string(),
        ));
    };
    let sizes = match sz {
        Tensor::I64(_) => sz.as_i64_vec()?,
        other => {
            return Err(TurbonnxError::Type(format!(
                "Resize: sizes must be int64, got {:?}",
                other.dtype()
            )));
        }
    };
    if sizes.len() > rank {
        return Err(TurbonnxError::Shape(format!(
            "Resize: sizes has {} values for a rank-{rank} input",
            sizes.len()
        )));
    }
    // `ParseSizesData`: without axes, sizes fill a prefix and the rest
    // stays 0 (then fails the scale check below unless that dim is 0).
    let mut out_dims: Vec<i64> = vec![0; rank];
    match axes {
        None => out_dims[..sizes.len()].copy_from_slice(&sizes),
        Some(axes) => {
            if sizes.len() != axes.len() {
                return Err(TurbonnxError::Shape(format!(
                    "Resize: sizes has {} values for {} axes",
                    sizes.len(),
                    axes.len()
                )));
            }
            for (o, &d) in out_dims.iter_mut().zip(in_dims) {
                *o = i64::try_from(d).unwrap_or(i64::MAX);
            }
            for (&a, &s) in axes.iter().zip(&sizes) {
                out_dims[a] = s;
            }
        }
    }
    // `ParseScalesDataAndAdjustOutputSize`.
    let mut scales = vec![1.0f32; rank];
    for ((s, &o), &d) in scales.iter_mut().zip(&out_dims).zip(in_dims) {
        if d == 0 {
            if o != 0 {
                return Err(TurbonnxError::Shape(format!(
                    "Resize: an input dim of 0 cannot become {o}"
                )));
            }
        } else {
            *s = o as f32 / d as f32;
        }
    }
    if attrs.keeps_aspect {
        // ponytail: not_larger / not_smaller are not implemented; the M1
        // models all stretch. Port `AdjustOutputSizeAsPolicy` to add them.
        return Err(unsupported(node, "keep_aspect_ratio_policy"));
    }
    validate_scales(&scales, attrs.mode)?;
    let out_dims = out_dims
        .into_iter()
        .map(dim_from_i64)
        .collect::<Result<Vec<_>>>()?;
    Ok((out_dims, scales))
}

fn dim_from_i64(d: i64) -> Result<usize> {
    usize::try_from(d)
        .map_err(|_| TurbonnxError::Shape(format!("Resize: output dim {d} is negative")))
}

/// The output buffer: an all-elements-written `Vec` becomes an array of
/// `out_dims`.
fn shaped<T>(out_dims: &[usize], data: Vec<T>) -> ArrayD<T> {
    ArrayD::from_shape_vec(IxDyn(out_dims), data).expect("kernel fills every output element")
}

/// The `Unsupported` cases `resize` would hit that the node alone decides
/// (see `ops::check_node`). A malformed attribute is left to `resize`'s
/// own `Err(Model)`.
pub(crate) fn static_unsupported(node: &Node) -> Option<TurbonnxError> {
    if node.opset < 10 {
        return Some(TurbonnxError::Unsupported {
            op: "Resize".to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        });
    }
    let attrs = parse_attrs(node).ok()?;
    if attrs.antialias {
        return Some(unsupported(node, "antialias"));
    }
    // The policy only applies when `sizes` (input 3) is given.
    if attrs.keeps_aspect && node.proto.input.get(3).is_some_and(|s| !s.is_empty()) {
        return Some(unsupported(node, "keep_aspect_ratio_policy"));
    }
    None
}

/// The element count `resize` would make, worked out as it does but
/// without running it; `None` wherever `resize` would fail first.
pub(crate) fn output_elems(node: &Node, inputs: &[Option<&Tensor>]) -> Option<usize> {
    let in_dims = Node::input(inputs, 0).ok()?.shape();
    if in_dims.is_empty() {
        return None;
    }
    let attrs = parse_attrs(node).ok()?;
    let axes = if attrs.axes.is_empty() {
        None
    } else {
        Some(normalize_axes(&attrs.axes, in_dims.len()).ok()?)
    };
    let (out_dims, _) = resolve_output(node, &attrs, inputs, in_dims, axes.as_deref()).ok()?;
    out_dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

pub(crate) fn resize(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    if node.opset < 10 {
        return Err(TurbonnxError::Unsupported {
            op: "Resize".to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        });
    }
    let x = Node::input(inputs, 0)?;
    if !matches!(
        x,
        Tensor::F32(_) | Tensor::I32(_) | Tensor::I8(_) | Tensor::U8(_)
    ) {
        return Err(dtype_err(x));
    }
    let attrs = parse_attrs(node)?;
    if attrs.antialias {
        // ponytail: antialias is not ported (no M1 model sets it); port
        // `upsample_antialias.h` to add it.
        return Err(unsupported(node, "antialias"));
    }
    let in_dims = x.shape();
    let rank = in_dims.len();
    if rank == 0 {
        return Err(TurbonnxError::Shape(
            "Resize: input must have at least one dimension".to_string(),
        ));
    }
    let axes = if attrs.axes.is_empty() {
        None
    } else {
        Some(normalize_axes(&attrs.axes, rank)?)
    };
    let roi_input = if node.opset > 10 {
        inputs.get(1).copied().flatten()
    } else {
        None
    };
    let roi = resolve_roi(&attrs, roi_input, rank, axes.as_deref())?;
    let (out_dims, scales) = resolve_output(node, &attrs, inputs, in_dims, axes.as_deref())?;

    // `BaseCompute`.
    let out_len = checked_product("Resize", &out_dims)?;
    if out_len == 0 {
        return Ok(vec![match x {
            Tensor::F32(_) => Tensor::F32(shaped(&out_dims, Vec::new())),
            Tensor::I32(_) => Tensor::I32(shaped(&out_dims, Vec::new())),
            Tensor::I8(_) => Tensor::I8(shaped(&out_dims, Vec::new())),
            Tensor::U8(_) => Tensor::U8(shaped(&out_dims, Vec::new())),
            other => return Err(dtype_err(other)),
        }]);
    }
    if roi.len() != 2 * rank {
        return Err(TurbonnxError::Shape(format!(
            "Resize: roi has {} values, expected 2 * rank ({})",
            roi.len(),
            2 * rank
        )));
    }
    if out_dims == in_dims {
        return Ok(vec![crate::ops::arena::clone_tensor(x)]);
    }

    let g = Geometry {
        in_dims,
        out_dims: &out_dims,
        scales: &scales,
        roi: &roi,
        transform: attrs.transform,
        extrapolation_value: attrs.extrapolation_value,
    };
    macro_rules! per_type {
        ($a:ident => $body:expr) => {
            match x {
                Tensor::F32($a) => Tensor::F32(shaped(&out_dims, $body)),
                Tensor::I32($a) => Tensor::I32(shaped(&out_dims, $body)),
                Tensor::I8($a) => Tensor::I8(shaped(&out_dims, $body)),
                Tensor::U8($a) => Tensor::U8(shaped(&out_dims, $body)),
                other => return Err(dtype_err(other)),
            }
        };
    }
    let y = match attrs.mode {
        Mode::Nearest => {
            per_type!(a => nearest::resize(&row_major(a), &g, attrs.nearest_mode)?)
        }
        Mode::Linear => match x {
            Tensor::I8(a) => Tensor::I8(shaped(&out_dims, linear::resize_8bit(&row_major(a), &g)?)),
            Tensor::U8(a) => Tensor::U8(shaped(&out_dims, linear::resize_8bit(&row_major(a), &g)?)),
            _ => per_type!(a => linear::resize(&row_major(a), &g)?),
        },
        Mode::Cubic => match x {
            Tensor::F32(a) => Tensor::F32(shaped(
                &out_dims,
                cubic::resize(
                    node,
                    &row_major(a),
                    &g,
                    attrs.cubic_coeff_a,
                    attrs.exclude_outside,
                )?,
            )),
            other => {
                return Err(TurbonnxError::Type(format!(
                    "Resize: cubic mode needs float input, got {:?}",
                    other.dtype()
                )));
            }
        },
    };
    Ok(vec![y])
}
