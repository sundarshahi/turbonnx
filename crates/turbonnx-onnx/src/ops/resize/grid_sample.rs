// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/grid_sample.cc,
// onnxruntime/core/providers/cpu/tensor/grid_sample.h. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! GridSample on 4-D inputs: bilinear and nearest, with zeros, border or
//! reflection padding.

use std::ops::{Add, Div, Mul, Sub};

use rayon::prelude::*;

use super::{row_major, shaped};
use crate::error::{Result, TurbonnxError};
use crate::ops::{Node, checked_product, try_filled_vec, try_reserved_vec};
use crate::tensor::Tensor;

/// The float types ORT's GridSample kernel is instantiated for.
trait GsFloat:
    'static
    + Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    const TWO: Self;
    fn from_f32(v: f32) -> Self;
    fn from_i64(v: i64) -> Self;
    /// Truncates toward zero; saturates out-of-range values and maps NaN
    /// to 0 (callers only pass values already known to be in range).
    fn to_i64(self) -> i64;
    fn floor(self) -> Self;
    fn round_ties_even(self) -> Self;
    fn is_finite(self) -> bool;
    /// `self * a + b` with one rounding.
    fn mul_add(self, a: Self, b: Self) -> Self;
}

macro_rules! gs_float {
    ($t:ty) => {
        impl GsFloat for $t {
            const ZERO: $t = 0.0;
            const ONE: $t = 1.0;
            const TWO: $t = 2.0;
            fn from_f32(v: f32) -> $t {
                v as $t
            }
            fn from_i64(v: i64) -> $t {
                v as $t
            }
            fn to_i64(self) -> i64 {
                self as i64
            }
            fn floor(self) -> $t {
                <$t>::floor(self)
            }
            fn round_ties_even(self) -> $t {
                <$t>::round_ties_even(self)
            }
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
            fn mul_add(self, a: $t, b: $t) -> $t {
                <$t>::mul_add(self, a, b)
            }
        }
    };
}
gs_float!(f32);
gs_float!(f64);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Padding {
    Zeros,
    Border,
    Reflection,
}

/// `GsDenormalize`: a grid value in `[-1, 1]` to an image coordinate.
/// `(n + 1) * len - 1` is one fused multiply-add in ORT's arm64 build, as
/// is `GsReflect`'s remainder below; for a far grid value (1e10) the
/// unfused form lands on a different pixel.
fn denormalize<T: GsFloat>(n: T, len: i64, align_corners: bool) -> T {
    if align_corners {
        (n + T::ONE) / T::TWO * T::from_i64(len - 1)
    } else {
        (n + T::ONE).mul_add(T::from_i64(len), T::ZERO - T::ONE) / T::TWO
    }
}

/// `GsReflect`: folds `x` back into `[lo, hi]` by mirroring at the
/// borders; non-finite input gives `lo`. ORT also returns `lo` for an
/// empty range (a 1-pixel axis under align_corners) to dodge a C++
/// division by zero; here that division gives inf, `as i64` saturates, and
/// the caller's clamp lands on the same single pixel.
fn reflect<T: GsFloat>(x: T, lo: T, hi: T) -> T {
    if !x.is_finite() {
        return lo;
    }
    let range = hi - lo;
    // `dx - n * range` is one fused multiply-subtract in ORT's arm64
    // build; far from the image (|x| ~ 1e10) the unfused form rounds to a
    // different remainder and so a different pixel.
    let remainder = |dx: T| {
        let n = (dx / range).to_i64();
        (n, (T::ZERO - T::from_i64(n)).mul_add(range, dx))
    };
    if x < lo {
        let (n, r) = remainder(lo - x);
        if n % 2 == 0 { lo + r } else { hi - r }
    } else if x > hi {
        let (n, r) = remainder(x - hi);
        if n % 2 == 0 { hi - r } else { lo + r }
    } else {
        x
    }
}

/// `IsSafeForInt64Conversion`: finite and within 2^62.
fn safe_for_i64<T: GsFloat>(v: T) -> bool {
    let bound = T::from_i64(1 << 62);
    v.is_finite() && v >= T::ZERO - bound && v <= bound
}

/// One image plane plus the padding rule (`PixelAtGrid`).
struct Plane<'a, T> {
    data: &'a [T],
    h: i64,
    w: i64,
    padding: Padding,
    /// `[x_min, y_min, x_max, y_max]`, the reflection borders.
    border: [T; 4],
}

impl<T: GsFloat> Plane<'_, T> {
    fn at(&self, r: i64, c: i64) -> T {
        let (r, c) = match self.padding {
            Padding::Zeros => {
                if !(0..self.h).contains(&r) || !(0..self.w).contains(&c) {
                    return T::ZERO;
                }
                (r, c)
            }
            Padding::Border => (r.clamp(0, self.h - 1), c.clamp(0, self.w - 1)),
            Padding::Reflection => {
                let c = reflect(T::from_i64(c), self.border[0], self.border[2]).to_i64();
                let r = reflect(T::from_i64(r), self.border[1], self.border[3]).to_i64();
                (r.clamp(0, self.h - 1), c.clamp(0, self.w - 1))
            }
        };
        // Bounded: `r` and `c` are inside the plane here, so the flat index
        // is non-negative and below `h * w`.
        self.data[usize::try_from(r * self.w + c).unwrap_or(0)]
    }
}

struct Params {
    linear: bool,
    padding: Padding,
    align_corners: bool,
}

/// Every `(n, c)` plane is an independent output, so planes run on rayon
/// threads. An image's grid points are mapped to coordinates once and
/// shared by its channels; each output keeps its arithmetic.
fn sample<T: GsFloat + Send + Sync>(
    x: &[T],
    x_dims: &[usize],
    grid: &[T],
    out_hw: (usize, usize),
    p: &Params,
) -> Result<Vec<T>> {
    let (n, c) = (x_dims[0], x_dims[1]);
    let (h_in, w_in) = (x_dims[2], x_dims[3]);
    // Bounded: real tensor dims fit i64.
    let (h, w) = (h_in as i64, w_in as i64);
    let (x_min, x_max, y_min, y_max) = if p.align_corners {
        (0.0, w_in as f32 - 1.0, 0.0, h_in as f32 - 1.0)
    } else {
        (-0.5, w_in as f32 - 0.5, -0.5, h_in as f32 - 0.5)
    };
    let border = [x_min, y_min, x_max, y_max].map(T::from_f32);
    let points = checked_product("GridSample", &[out_hw.0, out_hw.1])?;
    let out_len = checked_product("GridSample", &[n, c, points])?;
    if out_len == 0 {
        return Ok(Vec::new());
    }
    // Bounded: the grid holds exactly `n * points * 2` values and the
    // input `n * c * h_in * w_in`, with every factor >= 1 here.
    let in_plane = h_in * w_in;
    let mut coords = try_reserved_vec("GridSample", n * points)?;
    coords.extend(grid.as_chunks::<2>().0.iter().map(|&[nx, ny]| {
        let mut gx = denormalize(nx, w, p.align_corners);
        let mut gy = denormalize(ny, h, p.align_corners);
        if !safe_for_i64(gx) {
            gx = border[0];
        }
        if !safe_for_i64(gy) {
            gy = border[1];
        }
        (gx, gy)
    }));
    let one = |i: usize, (dst, data): (&mut [T], &[T])| {
        let plane = Plane {
            data,
            h,
            w,
            padding: p.padding,
            border,
        };
        let image = i / c;
        for (v, &(gx, gy)) in dst
            .iter_mut()
            .zip(&coords[image * points..(image + 1) * points])
        {
            *v = if p.linear {
                bilinear(&plane, gx, gy, p)
            } else {
                plane.at(gy.round_ties_even().to_i64(), gx.round_ties_even().to_i64())
            };
        }
    };
    let mut y = try_filled_vec("GridSample", out_len, T::ZERO)?;
    // ~5-10 ns an output value.
    let planes = out_len / points.max(1);
    let parts = turbonnx_cpu::par::parts(out_len, turbonnx_cpu::par::Work::Elements, planes);
    if parts > 1 {
        y.par_chunks_mut(points)
            .zip(x.par_chunks_exact(in_plane))
            .enumerate()
            .with_min_len(planes.div_ceil(parts))
            .for_each(|(i, pair)| one(i, pair));
    } else {
        y.chunks_mut(points)
            .zip(x.chunks_exact(in_plane))
            .enumerate()
            .for_each(|(i, pair)| one(i, pair));
    }
    Ok(y)
}

fn bilinear<T: GsFloat>(plane: &Plane<T>, x: T, y: T, p: &Params) -> T {
    // Bounded: `x` and `y` are within 2^62, so the floors and `+ 1` fit.
    let (x1, y1) = (x.floor().to_i64(), y.floor().to_i64());
    let (x2, y2) = (x1 + 1, y1 + 1);
    let [p11, p12, p21, p22] = if x1 >= 0 && y1 >= 0 && x2 < plane.w && y2 < plane.h {
        // All four inside: no padding rule applies. Bounded: the corners
        // are within the plane, so the indices are below `h * w`.
        let i = (y1 * plane.w + x1) as usize;
        let w = plane.w as usize;
        [
            plane.data[i],
            plane.data[i + 1],
            plane.data[i + w],
            plane.data[i + w + 1],
        ]
    } else {
        [
            plane.at(y1, x1),
            plane.at(y1, x2),
            plane.at(y2, x1),
            plane.at(y2, x2),
        ]
    };
    let dx2 = T::from_i64(x2) - x;
    let dx1 = x - T::from_i64(x1);
    let dy2 = T::from_i64(y2) - y;
    let dy1 = y - T::from_i64(y1);
    if p.padding == Padding::Zeros && !p.align_corners {
        // `TryRunBilinearZerosFastPath2D`'s weights and sum order.
        (dy2 * dx2) * p11 + (dy2 * dx1) * p12 + (dy1 * dx2) * p21 + (dy1 * dx1) * p22
    } else {
        dy2 * (dx2 * p11 + dx1 * p12) + dy1 * (dx2 * p21 + dx1 * p22)
    }
}

fn unsupported(node: &Node, what: &str) -> TurbonnxError {
    TurbonnxError::Unsupported {
        op: format!("GridSample ({what})"),
        domain: node.proto.domain.clone(),
        opset: node.opset,
    }
}

/// `(default, linear, cubic)` mode names: opset 20 renamed them.
fn mode_names(opset: i64) -> (&'static str, &'static str, &'static str) {
    if opset >= 20 {
        ("linear", "linear", "cubic")
    } else {
        ("bilinear", "bilinear", "bicubic")
    }
}

/// The `Unsupported` cases `grid_sample` would hit that the node alone
/// decides (see `ops::check_node`).
pub(crate) fn grid_sample_static_unsupported(node: &Node) -> Option<TurbonnxError> {
    if node.opset < 16 {
        return Some(TurbonnxError::Unsupported {
            op: "GridSample".to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        });
    }
    let (_, _, cubic_name) = mode_names(node.opset);
    (node.attr_s("mode").as_deref() == Some(cubic_name)).then(|| unsupported(node, "cubic"))
}

pub(crate) fn grid_sample(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    if node.opset < 16 {
        return Err(TurbonnxError::Unsupported {
            op: "GridSample".to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        });
    }
    let x = Node::input(inputs, 0)?;
    let grid = Node::input(inputs, 1)?;
    // ORT's CPU provider registers f32 from opset 16 and f64 from 20, with
    // the grid always the input's type.
    let type_err = || {
        TurbonnxError::Type(format!(
            "GridSample: input {:?} with grid {:?} is not supported at opset {}",
            x.dtype(),
            grid.dtype(),
            node.opset
        ))
    };
    let f64_ok = node.opset >= 20;
    match (x, grid) {
        (Tensor::F32(_), Tensor::F32(_)) => {}
        (Tensor::F64(_), Tensor::F64(_)) if f64_ok => {}
        _ => return Err(type_err()),
    }

    let (default_mode, linear_name, cubic_name) = mode_names(node.opset);
    let mode = node
        .attr_s("mode")
        .unwrap_or_else(|| default_mode.to_string());
    let linear = if mode == linear_name {
        true
    } else if mode == "nearest" {
        false
    } else if mode == cubic_name {
        // ponytail: cubic is not ported (no M1 model uses it); port
        // `GsBicubicInterpolate` to add it.
        return Err(unsupported(node, "cubic"));
    } else {
        return Err(TurbonnxError::Model(format!(
            "GridSample: mode {mode:?} is not supported, expected {linear_name}, nearest or {cubic_name}"
        )));
    };
    let padding = match node.attr_s("padding_mode").as_deref().unwrap_or("zeros") {
        "zeros" => Padding::Zeros,
        "border" => Padding::Border,
        "reflection" => Padding::Reflection,
        other => {
            return Err(TurbonnxError::Model(format!(
                "GridSample: padding_mode {other:?} is not supported, expected zeros, border or reflection"
            )));
        }
    };
    let align_corners = node.attr_i("align_corners").unwrap_or(0) != 0;

    let (x_dims, g_dims) = (x.shape(), grid.shape());
    let shape_err = |msg: String| Err(TurbonnxError::Shape(format!("GridSample: {msg}")));
    let data_dims = x_dims.len().saturating_sub(2);
    if x_dims.len() < 2 || g_dims.len() != x_dims.len() {
        return shape_err(format!(
            "grid {g_dims:?} must have the input's rank, input is {x_dims:?}"
        ));
    }
    if g_dims[g_dims.len() - 1] != data_dims {
        return shape_err(format!(
            "grid {g_dims:?} must end in {data_dims} for input {x_dims:?}"
        ));
    }
    if x_dims.len() != 4 && x_dims.len() != 5 {
        return shape_err(format!("input {x_dims:?} must be 4-D or 5-D"));
    }
    if x_dims[2..].contains(&0) {
        return shape_err(format!("input {x_dims:?} has an empty spatial dim"));
    }
    if g_dims[0] != x_dims[0] {
        return shape_err(format!(
            "grid batch {} does not match input batch {}",
            g_dims[0], x_dims[0]
        ));
    }
    if x_dims.len() == 5 {
        // ponytail: volumetric sampling is not ported (no M1 model uses
        // it); port `PixelAtGrid3D` and the 3-D loops to add it.
        return Err(unsupported(node, "5-D"));
    }

    let out_hw = (g_dims[1], g_dims[2]);
    let out_dims = [x_dims[0], x_dims[1], out_hw.0, out_hw.1];
    let p = Params {
        linear,
        padding,
        align_corners,
    };
    Ok(vec![match (x, grid) {
        (Tensor::F32(a), Tensor::F32(g)) => Tensor::F32(shaped(
            &out_dims,
            sample(&row_major(a), x_dims, &row_major(g), out_hw, &p)?,
        )),
        (Tensor::F64(a), Tensor::F64(g)) if f64_ok => Tensor::F64(shaped(
            &out_dims,
            sample(&row_major(a), x_dims, &row_major(g), out_hw, &p)?,
        )),
        _ => return Err(type_err()),
    }])
}
