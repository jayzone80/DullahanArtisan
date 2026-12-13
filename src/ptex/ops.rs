use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use crate::ptex::buffer::{
    hash_2d_f32, hsl_to_rgb, rgb_to_hsl, wrap_coord, Buf, ColorBuf, GrayBuf, Rng, WrapMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeKind {
    Disc,
    Box,
    Paraboloid,
    Cone,
    Pyramid,
    Blade,
}

impl ShapeKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "disc" | "circle" | "sphere" => Some(ShapeKind::Disc),
            "box" | "rect" | "square" => Some(ShapeKind::Box),
            "paraboloid" | "dome" | "bell" => Some(ShapeKind::Paraboloid),
            "cone" | "spike" => Some(ShapeKind::Cone),
            "pyramid" | "diamond" => Some(ShapeKind::Pyramid),
            "blade" | "grass" | "leaf" => Some(ShapeKind::Blade),
            _ => None,
        }
    }
}

pub fn gen_shape(
    w: usize,
    h: usize,
    kind: ShapeKind,
    sx: f32,
    sy: f32,
    cx: f32,
    cy: f32,
    bevel: f32,
    rot_deg: f32,
    curve: f32,
    wrap: WrapMode,
) -> GrayBuf {
    let rad = rot_deg.to_radians();
    let (sr, cr) = rad.sin_cos();
    let hw = (sx * 0.5).max(1e-4);
    let hh = (sy * 0.5).max(1e-4);
    let bev = bevel.max(1e-4);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    GrayBuf::from_fn(w, h, |x, y| {
        let mut px = (x as f32 + 0.5) * inv_w - cx;
        let mut py = (y as f32 + 0.5) * inv_h - cy;
        if wrap.wrap_x() {
            px -= px.round();
        }
        if wrap.wrap_y() {
            py -= py.round();
        }
        let rx = px * cr + py * sr;
        let ry = -px * sr + py * cr;

        match kind {
            ShapeKind::Disc => {
                let r = ((rx / hw).powi(2) + (ry / hh).powi(2)).sqrt();
                let d = 1.0 - r;
                (d / bev).clamp(0.0, 1.0)
            }
            ShapeKind::Paraboloid => {
                let r2 = (rx / hw).powi(2) + (ry / hh).powi(2);
                (1.0 - r2).clamp(0.0, 1.0)
            }
            ShapeKind::Cone => {
                let r = ((rx / hw).powi(2) + (ry / hh).powi(2)).sqrt();
                (1.0 - r).clamp(0.0, 1.0)
            }
            ShapeKind::Box => {
                let dx = hw - rx.abs();
                let dy = hh - ry.abs();
                let d = dx.min(dy);
                (d / bev).clamp(0.0, 1.0)
            }
            ShapeKind::Pyramid => {
                let nx = 1.0 - (rx.abs() / hw);
                let ny = 1.0 - (ry.abs() / hh);
                nx.min(ny).clamp(0.0, 1.0)
            }
            ShapeKind::Blade => {
                // Tapered, optionally arched grass blade / leaf pointing -Y (up in image)
                let t = (0.5 - ry / (2.0 * hh)).clamp(0.0, 1.0); // 0 at base, 1 at tip
                if ry.abs() > hh {
                    return 0.0;
                }
                let bend = curve * t * t * hw * 2.5;
                let cx = rx - bend;
                // Wide near base, tapers smoothly to sharp tip
                let width_t = hw * (1.0 - t * t).powf(0.75) * (0.35 + 0.65 * (t * 4.0).min(1.0));
                if width_t <= 1e-5 {
                    return 0.0;
                }
                let profile = 1.0 - (cx.abs() / width_t);
                if profile <= 0.0 {
                    return 0.0;
                }
                // Central ridge + longitudinal taper
                let ridge = profile.powf(0.65);
                let base_fade = (t * 6.0).min(1.0);
                let tip_fade = ((1.0 - t) * 5.0).min(1.0);
                (ridge * base_fade * tip_fade * (0.45 + 0.55 * t)).clamp(0.0, 1.0)
            }
        }
    })
}

pub fn gen_gradient(w: usize, h: usize, angle_deg: f32, freq: f32, radial: bool, wave: bool) -> GrayBuf {
    let rad = angle_deg.to_radians();
    let (sy, cx) = rad.sin_cos();
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let f = freq.max(1.0);

    GrayBuf::from_fn(w, h, |x, y| {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;
        let t = if radial {
            let dx = u - 0.5;
            let dy = v - 0.5;
            (1.0 - (dx * dx + dy * dy).sqrt() * 2.0).clamp(0.0, 1.0)
        } else {
            // For axis-aligned periodic angles (0, 90, 180, 270), projection wraps seamlessly
            let p = (u * cx + v * sy) * f;
            if wave {
                0.5 + 0.5 * (p * TAU).sin()
            } else {
                p.rem_euclid(1.0)
            }
        };
        if radial && wave {
            0.5 + 0.5 * (t * f * TAU).sin()
        } else {
            t.clamp(0.0, 1.0)
        }
    })
}

/// Staggered tile/brick/plank grid generator. Returns `(height, cell_id)`.
pub fn gen_tile_grid(
    w: usize,
    h: usize,
    rows: usize,
    cols: usize,
    stagger: f32,
    gap: f32,
    bevel: f32,
    rand_h: f32,
    tilt: f32,
    seed: u64,
    wrap: WrapMode,
) -> (GrayBuf, GrayBuf) {
    let rows = rows.max(1);
    let cols = cols.max(1);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let gap_x = (gap * cols as f32 * 0.5).clamp(0.0, 0.45);
    let gap_y = (gap * rows as f32 * 0.5).clamp(0.0, 0.45);
    let bev_x = (bevel * cols as f32).max(1e-4);
    let bev_y = (bevel * rows as f32).max(1e-4);

    let mut height_data = vec![0.0f32; w * h];
    let mut id_data = vec![0.0f32; w * h];

    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        let fy = v * rows as f32;
        let ri = (fy.floor() as i32).rem_euclid(rows as i32);
        let ly = fy - fy.floor();

        let row_shift = if ri % 2 != 0 { stagger } else { 0.0 };
        for x in 0..w {
            let u = (x as f32 + 0.5) * inv_w;
            let fx = u * cols as f32 + row_shift;
            let ci = if wrap.wrap_x() {
                (fx.floor() as i32).rem_euclid(cols as i32)
            } else {
                fx.floor() as i32
            };
            let lx = fx - fx.floor();

            let dx = (lx - gap_x).min((1.0 - gap_x) - lx);
            let dy = (ly - gap_y).min((1.0 - gap_y) - ly);

            let idx = y * w + x;
            let cid = hash_2d_f32(ci, ri, seed ^ 0x517C_C1B7);
            if dx <= 0.0 || dy <= 0.0 {
                height_data[idx] = 0.0;
                id_data[idx] = 0.0;
            } else {
                let bx = (dx / bev_x).clamp(0.0, 1.0);
                let by = (dy / bev_y).clamp(0.0, 1.0);
                let b = bx.min(by);
                let h_rand = 1.0 - rand_h * hash_2d_f32(ci, ri, seed ^ 0x7A11_1234);
                let tx = (hash_2d_f32(ci, ri, seed ^ 0x9B22_3344) - 0.5) * 2.0 * tilt;
                let ty = (hash_2d_f32(ci, ri, seed ^ 0xAC33_4455) - 0.5) * 2.0 * tilt;
                let slope = (lx - 0.5) * tx + (ly - 0.5) * ty;
                height_data[idx] = (b * h_rand + slope).clamp(0.0, 1.0);
                id_data[idx] = cid.max(0.01);
            }
        }
    }

    (
        GrayBuf {
            w,
            h,
            data: height_data,
        },
        GrayBuf {
            w,
            h,
            data: id_data,
        },
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplatterMode {
    Max,
    Add,
    Over,
}

impl SplatterMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "max" => Some(SplatterMode::Max),
            "add" => Some(SplatterMode::Add),
            "over" | "alpha" => Some(SplatterMode::Over),
            _ => None,
        }
    }
}

pub struct SplatterParams {
    pub count: usize,
    pub scale_min: f32,
    pub scale_max: f32,
    pub aspect: f32,
    pub rot_min: f32,
    pub rot_max: f32,
    pub h_min: f32,
    pub h_max: f32,
    pub mode: SplatterMode,
    pub seed: u64,
}

/// Toroidally wrapped procedural stamp scatter (Substance Tile Random / Splatter).
/// Returns `(height, stamp_id)`.
pub fn op_splatter(
    stamp: &GrayBuf,
    mask: Option<&GrayBuf>,
    w: usize,
    h: usize,
    p: &SplatterParams,
    wrap: WrapMode,
) -> (GrayBuf, GrayBuf) {
    let mut out = vec![0.0f32; w * h];
    let mut ids = vec![0.0f32; w * h];
    let mut rng = Rng::new(p.seed);
    let count = p.count.clamp(1, 20_000);

    // Stratified jittered grid placement avoids giant bald patches while feeling organic
    let grid_n = (count as f32).sqrt().ceil().max(1.0) as usize;
    let total_cells = grid_n * grid_n;
    let mut order: Vec<usize> = (0..total_cells).collect();
    // Fisher-Yates shuffle for unbiased subset + random layering order
    for i in (1..order.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        order.swap(i, j);
    }

    for &cell in order.iter().take(count) {
        let gx = cell % grid_n;
        let gy = cell / grid_n;
        let cx = (gx as f32 + rng.f32()) / grid_n as f32;
        let cy = (gy as f32 + rng.f32()) / grid_n as f32;

        if let Some(m) = mask {
            let mv = m.sample_bilinear(cx, cy, wrap);
            if rng.f32() > mv {
                continue;
            }
        }

        let sc = rng.range(p.scale_min, p.scale_max).max(0.005);
        let sx = sc;
        let sy = (sc * p.aspect).max(0.005);
        let rot = rng.range(p.rot_min, p.rot_max).to_radians();
        let (sr, cr) = rot.sin_cos();
        let h_scale = rng.range(p.h_min, p.h_max);
        let stamp_id = rng.range(0.05, 1.0);

        // Bounding radius in UV
        let rad_u = 0.5 * (sx * cr.abs() + sy * sr.abs());
        let rad_v = 0.5 * (sx * sr.abs() + sy * cr.abs());
        let px0 = ((cx - rad_u) * w as f32).floor() as i32;
        let px1 = ((cx + rad_u) * w as f32).ceil() as i32;
        let py0 = ((cy - rad_v) * h as f32).floor() as i32;
        let py1 = ((cy + rad_v) * h as f32).ceil() as i32;

        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        let inv_sx = 1.0 / sx;
        let inv_sy = 1.0 / sy;

        for py in py0..=py1 {
            if !wrap.wrap_y() && (py < 0 || py >= h as i32) {
                continue;
            }
            let wy = wrap_coord(py, h, wrap.wrap_y());
            let dv = (py as f32 + 0.5) * inv_h - cy;
            for px in px0..=px1 {
                if !wrap.wrap_x() && (px < 0 || px >= w as i32) {
                    continue;
                }
                let wx = wrap_coord(px, w, wrap.wrap_x());
                let du = (px as f32 + 0.5) * inv_w - cx;

                let lu = (du * cr + dv * sr) * inv_sx + 0.5;
                let lv = (-du * sr + dv * cr) * inv_sy + 0.5;
                if lu < 0.0 || lu > 1.0 || lv < 0.0 || lv > 1.0 {
                    continue;
                }

                let sv = stamp.sample_bilinear(lu, lv, WrapMode::None);
                if sv <= 1e-4 {
                    continue;
                }
                let val = sv * h_scale;
                let idx = wy * w + wx;
                match p.mode {
                    SplatterMode::Max => {
                        if val > out[idx] {
                            out[idx] = val;
                            ids[idx] = stamp_id;
                        }
                    }
                    SplatterMode::Add => {
                        out[idx] = (out[idx] + val).clamp(0.0, 1.0);
                        if sv > 0.15 {
                            ids[idx] = stamp_id;
                        }
                    }
                    SplatterMode::Over => {
                        let a = (sv * 2.5).clamp(0.0, 1.0);
                        out[idx] = out[idx] * (1.0 - a) + val * a;
                        if a > 0.35 {
                            ids[idx] = stamp_id;
                        }
                    }
                }
            }
        }
    }

    (
        GrayBuf { w, h, data: out },
        GrayBuf { w, h, data: ids },
    )
}

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let rad = (sigma * 2.6).ceil().clamp(1.0, 64.0) as i32;
    let mut k = Vec::with_capacity((rad * 2 + 1) as usize);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma).max(1e-6);
    let mut sum = 0.0f32;
    for i in -rad..=rad {
        let w = (-(i * i) as f32 * inv2s2).exp();
        k.push(w);
        sum += w;
    }
    let inv = 1.0 / sum.max(1e-6);
    for w in &mut k {
        *w *= inv;
    }
    k
}

/// Separable Gaussian blur (or directional 1D blur when `aniso > 0`).
pub fn op_blur_gray(
    src: &GrayBuf,
    radius_px: f32,
    aniso: f32,
    angle_deg: f32,
    wrap: WrapMode,
) -> GrayBuf {
    if radius_px <= 0.15 {
        return src.clone();
    }
    let w = src.w;
    let h = src.h;
    if aniso > 0.01 {
        // Directional 1D Gaussian blur along `angle_deg`
        let k = gaussian_kernel(radius_px);
        let rad = (k.len() / 2) as i32;
        let a = angle_deg.to_radians();
        let (dy, dx) = a.sin_cos();
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        return GrayBuf::from_fn(w, h, |x, y| {
            let mut acc = 0.0f32;
            for (ki, &kw) in k.iter().enumerate() {
                let off = (ki as i32 - rad) as f32;
                let u = (x as f32 + 0.5 + dx * off) * inv_w;
                let v = (y as f32 + 0.5 + dy * off) * inv_h;
                acc += src.sample_bilinear(u, v, wrap) * kw;
            }
            acc
        });
    }

    let k = gaussian_kernel(radius_px);
    let rad = (k.len() / 2) as i32;
    let tmp = GrayBuf::from_fn(w, h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = 0.0f32;
        for (ki, &kw) in k.iter().enumerate() {
            acc += src.get_wrapped(ix + ki as i32 - rad, iy, wrap) * kw;
        }
        acc
    });
    GrayBuf::from_fn(w, h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = 0.0f32;
        for (ki, &kw) in k.iter().enumerate() {
            acc += tmp.get_wrapped(ix, iy + ki as i32 - rad, wrap) * kw;
        }
        acc
    })
}

pub fn op_blur_color(
    src: &ColorBuf,
    radius_px: f32,
    aniso: f32,
    angle_deg: f32,
    wrap: WrapMode,
) -> ColorBuf {
    if radius_px <= 0.15 {
        return src.clone();
    }
    let w = src.w;
    let h = src.h;
    if aniso > 0.01 {
        let k = gaussian_kernel(radius_px);
        let rad = (k.len() / 2) as i32;
        let a = angle_deg.to_radians();
        let (dy, dx) = a.sin_cos();
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        return ColorBuf::from_fn(w, h, |x, y| {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in k.iter().enumerate() {
                let off = (ki as i32 - rad) as f32;
                let s = src.sample_bilinear(
                    (x as f32 + 0.5 + dx * off) * inv_w,
                    (y as f32 + 0.5 + dy * off) * inv_h,
                    wrap,
                );
                acc[0] += s[0] * kw;
                acc[1] += s[1] * kw;
                acc[2] += s[2] * kw;
            }
            acc
        });
    }

    let k = gaussian_kernel(radius_px);
    let rad = (k.len() / 2) as i32;
    let tmp = ColorBuf::from_fn(w, h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = [0.0f32; 3];
        for (ki, &kw) in k.iter().enumerate() {
            let s = src.get_wrapped(ix + ki as i32 - rad, iy, wrap);
            acc[0] += s[0] * kw;
            acc[1] += s[1] * kw;
            acc[2] += s[2] * kw;
        }
        acc
    });
    ColorBuf::from_fn(w, h, |x, y| {
        let ix = x as i32;
        let iy = y as i32;
        let mut acc = [0.0f32; 3];
        for (ki, &kw) in k.iter().enumerate() {
            let s = tmp.get_wrapped(ix, iy + ki as i32 - rad, wrap);
            acc[0] += s[0] * kw;
            acc[1] += s[1] * kw;
            acc[2] += s[2] * kw;
        }
        acc
    })
}

/// Gradient-based warp: displaces UVs along the UV-space gradient of `guide`
/// (resolution-independent and clamped to `±|strength|` UV per axis).
pub fn op_warp(src: &Buf, guide: &GrayBuf, strength: f32, wrap: WrapMode) -> Buf {
    let w = guide.w;
    let h = guide.h;
    let wf = w as f32;
    let hf = h as f32;
    let inv_w = 1.0 / wf;
    let inv_h = 1.0 / hf;
    let max_d = strength.abs();
    let k = 0.04 * strength;

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let (gx, gy) = guide.gradient(x, y, wrap);
            let du = (gx * wf * k).clamp(-max_d, max_d);
            let dv = (gy * hf * k).clamp(-max_d, max_d);
            let u = (x as f32 + 0.5) * inv_w + du;
            let v = (y as f32 + 0.5) * inv_h + dv;
            g.sample_bilinear(u, v, wrap)
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let (gx, gy) = guide.gradient(x, y, wrap);
            let du = (gx * wf * k).clamp(-max_d, max_d);
            let dv = (gy * hf * k).clamp(-max_d, max_d);
            let u = (x as f32 + 0.5) * inv_w + du;
            let v = (y as f32 + 0.5) * inv_h + dv;
            c.sample_bilinear(u, v, wrap)
        })),
    }
}

/// Directional warp: displaces UVs along `angle_deg` scaled by `(guide - 0.5) * strength`.
pub fn op_dir_warp(
    src: &Buf,
    guide: &GrayBuf,
    strength: f32,
    angle_deg: f32,
    wrap: WrapMode,
) -> Buf {
    let w = guide.w;
    let h = guide.h;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let rad = angle_deg.to_radians();
    let (sy, cx) = rad.sin_cos();

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let disp = (guide.get(x, y) - 0.5) * strength;
            let u = (x as f32 + 0.5) * inv_w + cx * disp;
            let v = (y as f32 + 0.5) * inv_h + sy * disp;
            g.sample_bilinear(u, v, wrap)
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let disp = (guide.get(x, y) - 0.5) * strength;
            let u = (x as f32 + 0.5) * inv_w + cx * disp;
            let v = (y as f32 + 0.5) * inv_h + sy * disp;
            c.sample_bilinear(u, v, wrap)
        })),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlopeBlurMode {
    Min,
    Max,
    Avg,
}

impl SlopeBlurMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "min" | "erode" | "chip" => Some(SlopeBlurMode::Min),
            "max" | "dilate" => Some(SlopeBlurMode::Max),
            "avg" | "blur" | "mean" => Some(SlopeBlurMode::Avg),
            _ => None,
        }
    }
}

/// Substance Designer's signature Slope Blur: iteratively advects samples along the
/// normalized gradient of `slope`, taking `min`, `max`, or `avg` across `samples` steps.
pub fn op_slope_blur(
    src: &Buf,
    slope: &GrayBuf,
    strength: f32,
    samples: usize,
    mode: SlopeBlurMode,
    wrap: WrapMode,
) -> Buf {
    let w = slope.w;
    let h = slope.h;
    let n_samples = samples.clamp(1, 32);
    let step_uv = strength / n_samples as f32;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    // Precompute normalized gradient field of `slope` for fast inner stepping
    let mut grad_x = vec![0.0f32; w * h];
    let mut grad_y = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (gx, gy) = slope.gradient(x, y, wrap);
            let len = (gx * gx + gy * gy).sqrt();
            let idx = y * w + x;
            if len > 1e-6 {
                // Keep subtle proportionality for very flat areas, clamp steep areas to unit
                let mag = (len * 18.0).min(1.0);
                grad_x[idx] = (gx / len) * mag;
                grad_y[idx] = (gy / len) * mag;
            }
        }
    }

    let sample_grad = |u: f32, v: f32| -> (f32, f32) {
        let ix = wrap_coord((u * w as f32).floor() as i32, w, wrap.wrap_x());
        let iy = wrap_coord((v * h as f32).floor() as i32, h, wrap.wrap_y());
        let idx = iy * w + ix;
        (grad_x[idx], grad_y[idx])
    };

    match src {
        Buf::Gray(g) => Buf::Gray(GrayBuf::from_fn(w, h, |x, y| {
            let mut u = (x as f32 + 0.5) * inv_w;
            let mut v = (y as f32 + 0.5) * inv_h;
            let mut acc = g.get(x, y);
            let mut sum = acc;
            for _ in 0..n_samples {
                let (gx, gy) = sample_grad(u, v);
                u += gx * step_uv;
                v += gy * step_uv;
                let s = g.sample_bilinear(u, v, wrap);
                match mode {
                    SlopeBlurMode::Min => acc = acc.min(s),
                    SlopeBlurMode::Max => acc = acc.max(s),
                    SlopeBlurMode::Avg => sum += s,
                }
            }
            if mode == SlopeBlurMode::Avg {
                sum / (n_samples as f32 + 1.0)
            } else {
                acc
            }
        })),
        Buf::Color(c) => Buf::Color(ColorBuf::from_fn(w, h, |x, y| {
            let mut u = (x as f32 + 0.5) * inv_w;
            let mut v = (y as f32 + 0.5) * inv_h;
            let mut acc = c.get(x, y);
            let mut sum = acc;
            for _ in 0..n_samples {
                let (gx, gy) = sample_grad(u, v);
                u += gx * step_uv;
                v += gy * step_uv;
                let s = c.sample_bilinear(u, v, wrap);
                match mode {
                    SlopeBlurMode::Min => {
                        for k in 0..3 {
                            acc[k] = acc[k].min(s[k]);
                        }
                    }
                    SlopeBlurMode::Max => {
                        for k in 0..3 {
                            acc[k] = acc[k].max(s[k]);
                        }
                    }
                    SlopeBlurMode::Avg => {
                        for k in 0..3 {
                            sum[k] += s[k];
                        }
                    }
                }
            }
            if mode == SlopeBlurMode::Avg {
                let inv = 1.0 / (n_samples as f32 + 1.0);
                [sum[0] * inv, sum[1] * inv, sum[2] * inv]
            } else {
                acc
            }
        })),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloodFillMode {
    Id,
    GradX,
    GradY,
    RandGrad,
    Size,
}

impl FloodFillMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "id" | "random" | "lum" => Some(FloodFillMode::Id),
            "grad_x" | "gx" => Some(FloodFillMode::GradX),
            "grad_y" | "gy" => Some(FloodFillMode::GradY),
            "rand_grad" | "angle" | "slope" => Some(FloodFillMode::RandGrad),
            "size" | "area" => Some(FloodFillMode::Size),
            _ => None,
        }
    }
}

/// Periodic connected-component flood fill on foreground islands (`mask >= thresh`).
pub fn op_flood_fill(
    mask: &GrayBuf,
    thresh: f32,
    mode: FloodFillMode,
    seed: u64,
    wrap: WrapMode,
) -> GrayBuf {
    let w = mask.w;
    let h = mask.h;
    let n = w * h;
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut fg = vec![false; n];
    for i in 0..n {
        fg[i] = mask.data[i] >= thresh;
    }

    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }
    fn unite(parent: &mut [u32], a: u32, b: u32) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb as usize] = ra;
            } else {
                parent[ra as usize] = rb;
            }
        }
    }

    // 4-connected union pass (including periodic seam edges!)
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !fg[idx] {
                continue;
            }
            if x + 1 < w && fg[idx + 1] {
                unite(&mut parent, idx as u32, (idx + 1) as u32);
            }
            if y + 1 < h && fg[idx + w] {
                unite(&mut parent, idx as u32, (idx + w) as u32);
            }
        }
    }
    if wrap.wrap_x() && w > 1 {
        for y in 0..h {
            let a = y * w;
            let b = y * w + (w - 1);
            if fg[a] && fg[b] {
                unite(&mut parent, a as u32, b as u32);
            }
        }
    }
    if wrap.wrap_y() && h > 1 {
        for x in 0..w {
            let a = x;
            let b = (h - 1) * w + x;
            if fg[a] && fg[b] {
                unite(&mut parent, a as u32, b as u32);
            }
        }
    }

    // Gather per-island stats with periodic-aware circular mean centroid
    struct Island {
        count: u32,
        sin_x: f64,
        cos_x: f64,
        sin_y: f64,
        cos_y: f64,
        min_dx: f32,
        max_dx: f32,
        min_dy: f32,
        max_dy: f32,
        cx: f32,
        cy: f32,
        rand_id: f32,
        rand_ang: f32,
    }

    let mut islands: HashMap<u32, Island> = HashMap::new();
    let mut roots = vec![u32::MAX; n];
    for y in 0..h {
        let ay = (y as f64 / h as f64) * (TAU as f64);
        let (sy, cy) = ay.sin_cos();
        for x in 0..w {
            let idx = y * w + x;
            if !fg[idx] {
                continue;
            }
            let r = find(&mut parent, idx as u32);
            roots[idx] = r;
            let ax = (x as f64 / w as f64) * (TAU as f64);
            let (sx, cx) = ax.sin_cos();
            let entry = islands.entry(r).or_insert_with(|| {
                let rx = (r as usize % w) as i32;
                let ry = (r as usize / w) as i32;
                Island {
                    count: 0,
                    sin_x: 0.0,
                    cos_x: 0.0,
                    sin_y: 0.0,
                    cos_y: 0.0,
                    min_dx: f32::INFINITY,
                    max_dx: f32::NEG_INFINITY,
                    min_dy: f32::INFINITY,
                    max_dy: f32::NEG_INFINITY,
                    cx: 0.0,
                    cy: 0.0,
                    rand_id: hash_2d_f32(rx, ry, seed ^ 0xF100_D111).max(0.02),
                    rand_ang: hash_2d_f32(rx, ry, seed ^ 0xF100_D222) * TAU,
                }
            });
            entry.count += 1;
            entry.sin_x += sx;
            entry.cos_x += cx;
            entry.sin_y += sy;
            entry.cos_y += cy;
        }
    }

    let max_area = islands
        .values()
        .map(|is| is.count)
        .max()
        .unwrap_or(1)
        .max(1) as f32;

    if matches!(
        mode,
        FloodFillMode::GradX | FloodFillMode::GradY | FloodFillMode::RandGrad
    ) {
        for is in islands.values_mut() {
            let ang_x = is.sin_x.atan2(is.cos_x).rem_euclid(TAU as f64);
            let ang_y = is.sin_y.atan2(is.cos_y).rem_euclid(TAU as f64);
            is.cx = (ang_x / TAU as f64) as f32;
            is.cy = (ang_y / TAU as f64) as f32;
        }
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        for y in 0..h {
            let v = y as f32 * inv_h;
            for x in 0..w {
                let idx = y * w + x;
                let r = roots[idx];
                if r == u32::MAX {
                    continue;
                }
                let u = x as f32 * inv_w;
                let is = islands.get_mut(&r).unwrap();
                let mut dx = u - is.cx;
                let mut dy = v - is.cy;
                if wrap.wrap_x() {
                    if dx > 0.5 {
                        dx -= 1.0;
                    } else if dx < -0.5 {
                        dx += 1.0;
                    }
                }
                if wrap.wrap_y() {
                    if dy > 0.5 {
                        dy -= 1.0;
                    } else if dy < -0.5 {
                        dy += 1.0;
                    }
                }
                is.min_dx = is.min_dx.min(dx);
                is.max_dx = is.max_dx.max(dx);
                is.min_dy = is.min_dy.min(dy);
                is.max_dy = is.max_dy.max(dy);
            }
        }
    }

    let mut out = vec![0.0f32; n];
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    for y in 0..h {
        let v = y as f32 * inv_h;
        for x in 0..w {
            let idx = y * w + x;
            let r = roots[idx];
            if r == u32::MAX {
                continue;
            }
            let is = &islands[&r];
            out[idx] = match mode {
                FloodFillMode::Id => is.rand_id,
                FloodFillMode::Size => (is.count as f32 / max_area).clamp(0.0, 1.0),
                FloodFillMode::GradX | FloodFillMode::GradY | FloodFillMode::RandGrad => {
                    let mut dx = x as f32 * inv_w - is.cx;
                    let mut dy = v - is.cy;
                    if wrap.wrap_x() {
                        if dx > 0.5 {
                            dx -= 1.0;
                        } else if dx < -0.5 {
                            dx += 1.0;
                        }
                    }
                    if wrap.wrap_y() {
                        if dy > 0.5 {
                            dy -= 1.0;
                        } else if dy < -0.5 {
                            dy += 1.0;
                        }
                    }
                    let nx = (dx - is.min_dx) / (is.max_dx - is.min_dx).max(1e-5);
                    let ny = (dy - is.min_dy) / (is.max_dy - is.min_dy).max(1e-5);
                    match mode {
                        FloodFillMode::GradX => nx.clamp(0.0, 1.0),
                        FloodFillMode::GradY => ny.clamp(0.0, 1.0),
                        FloodFillMode::RandGrad => {
                            let (sa, ca) = is.rand_ang.sin_cos();
                            ((nx - 0.5) * ca + (ny - 0.5) * sa + 0.5).clamp(0.0, 1.0)
                        }
                        _ => 0.0,
                    }
                }
            };
        }
    }

    GrayBuf { w, h, data: out }
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher O(n)).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        loop {
            let r = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[r] + (r * r) as f32)) / (2.0 * (q as f32 - r as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        out[q] = d * d + f[v[k]];
    }
}

/// Exact periodic 2D Euclidean distance transform from foreground (`mask >= thresh`),
/// normalized to `[0, 1]` over `max_dist` UV units (or inverted inside foreground if `inside=true`).
pub fn op_distance(
    mask: &GrayBuf,
    thresh: f32,
    max_dist_uv: f32,
    inside: bool,
    wrap: WrapMode,
) -> GrayBuf {
    let w = mask.w;
    let h = mask.h;
    const INF: f32 = 1e20;
    // Periodically pad by half-dimension when wrapping so cross-seam distances are exact
    let pad_x = if wrap.wrap_x() { w / 2 } else { 0 };
    let pad_y = if wrap.wrap_y() { h / 2 } else { 0 };
    let pw = w + 2 * pad_x;
    let ph = h + 2 * pad_y;

    let mut grid = vec![INF; pw * ph];
    for py in 0..ph {
        let sy = wrap_coord(py as i32 - pad_y as i32, h, wrap.wrap_y());
        for px in 0..pw {
            let sx = wrap_coord(px as i32 - pad_x as i32, w, wrap.wrap_x());
            let is_fg = mask.get(sx, sy) >= thresh;
            let is_seed = if inside { !is_fg } else { is_fg };
            if is_seed {
                grid[py * pw + px] = 0.0;
            }
        }
    }

    // Pass 1: columns
    let mut f = vec![0.0f32; ph.max(pw)];
    let mut d = vec![0.0f32; ph.max(pw)];
    let mut v = vec![0usize; ph.max(pw)];
    let mut z = vec![0.0f32; ph.max(pw) + 1];

    for x in 0..pw {
        for y in 0..ph {
            f[y] = grid[y * pw + x];
        }
        edt_1d(&f[..ph], &mut d[..ph], &mut v[..ph], &mut z[..=ph]);
        for y in 0..ph {
            grid[y * pw + x] = d[y];
        }
    }

    // Pass 2: rows (only need rows inside `[pad_y .. pad_y + h]`)
    let max_px = (max_dist_uv * w.max(h) as f32).max(1.0);
    let inv_max = 1.0 / max_px;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let py = y + pad_y;
        let row_off = py * pw;
        f[..pw].copy_from_slice(&grid[row_off..row_off + pw]);
        edt_1d(&f[..pw], &mut d[..pw], &mut v[..pw], &mut z[..=pw]);
        for x in 0..w {
            let dist = d[x + pad_x].sqrt();
            let norm = (dist * inv_max).clamp(0.0, 1.0);
            out[y * w + x] = if inside { norm } else { 1.0 - norm };
        }
    }

    GrayBuf { w, h, data: out }
}

pub fn op_quantize(src: &GrayBuf, steps: f32, smooth: f32) -> GrayBuf {
    let s = steps.max(2.0);
    let sm = smooth.clamp(0.0, 0.5);
    let data = src
        .data
        .iter()
        .map(|&v| {
            let x = v.clamp(0.0, 1.0) * s;
            let i = x.floor();
            let f = x - i;
            let q = if sm > 1e-4 {
                let t = ((f - (1.0 - sm)) / sm).clamp(0.0, 1.0);
                let st = t * t * (3.0 - 2.0 * t);
                (i + st) / s
            } else {
                i / (s - 1.0)
            };
            q.clamp(0.0, 1.0)
        })
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_transform(
    src: &Buf,
    tile_x: f32,
    tile_y: f32,
    off_x: f32,
    off_y: f32,
    rot_deg: f32,
    wrap: WrapMode,
) -> Buf {
    let rad = rot_deg.to_radians();
    let (sr, cr) = rad.sin_cos();
    match src {
        Buf::Gray(g) => {
            let inv_w = 1.0 / g.w as f32;
            let inv_h = 1.0 / g.h as f32;
            Buf::Gray(GrayBuf::from_fn(g.w, g.h, |x, y| {
                let u = (x as f32 + 0.5) * inv_w - 0.5;
                let v = (y as f32 + 0.5) * inv_h - 0.5;
                let ru = (u * cr + v * sr) * tile_x + 0.5 + off_x;
                let rv = (-u * sr + v * cr) * tile_y + 0.5 + off_y;
                g.sample_bilinear(ru, rv, wrap)
            }))
        }
        Buf::Color(c) => {
            let inv_w = 1.0 / c.w as f32;
            let inv_h = 1.0 / c.h as f32;
            Buf::Color(ColorBuf::from_fn(c.w, c.h, |x, y| {
                let u = (x as f32 + 0.5) * inv_w - 0.5;
                let v = (y as f32 + 0.5) * inv_h - 0.5;
                let ru = (u * cr + v * sr) * tile_x + 0.5 + off_x;
                let rv = (-u * sr + v * cr) * tile_y + 0.5 + off_y;
                c.sample_bilinear(ru, rv, wrap)
            }))
        }
    }
}

pub fn op_levels(
    src: &GrayBuf,
    in_lo: f32,
    in_hi: f32,
    out_lo: f32,
    out_hi: f32,
    gamma: f32,
) -> GrayBuf {
    let inv_span = 1.0 / (in_hi - in_lo).abs().max(1e-6);
    let rev = in_hi < in_lo;
    let g = gamma.max(0.05);
    let data = src
        .data
        .iter()
        .map(|&v| {
            let mut t = if rev {
                (in_lo - v) * inv_span
            } else {
                (v - in_lo) * inv_span
            };
            t = t.clamp(0.0, 1.0).powf(g);
            (out_lo + (out_hi - out_lo) * t).clamp(0.0, 1.0)
        })
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_auto_levels(src: &GrayBuf) -> GrayBuf {
    let (lo, hi) = src.min_max();
    if (hi - lo).abs() < 1e-6 {
        return src.clone();
    }
    op_levels(src, lo, hi, 0.0, 1.0, 1.0)
}

/// Substance Histogram Scan: isolates a threshold band controlled by `position` and `contrast`.
pub fn op_hist_scan(src: &GrayBuf, position: f32, contrast: f32) -> GrayBuf {
    let pos = position.clamp(0.0, 1.0);
    let c = contrast.clamp(0.0, 0.999);
    let half_w = 0.5 * (1.0 - c);
    // Remap so pos=0 -> all black, pos=1 -> all white, pos=0.5 -> threshold at 0.5
    let center = 1.0 - pos;
    let lo = center - half_w;
    let hi = center + half_w;
    let inv = 1.0 / (hi - lo).max(1e-5);
    let data = src
        .data
        .iter()
        .map(|&v| ((v - lo) * inv).clamp(0.0, 1.0))
        .collect();
    GrayBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_invert(src: &GrayBuf) -> GrayBuf {
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect(),
    }
}

pub fn op_pow(src: &GrayBuf, exp: f32) -> GrayBuf {
    let e = exp.max(1e-4);
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| v.clamp(0.0, 1.0).powf(e)).collect(),
    }
}

pub fn op_clamp(src: &GrayBuf, lo: f32, hi: f32) -> GrayBuf {
    GrayBuf {
        w: src.w,
        h: src.h,
        data: src.data.iter().map(|&v| v.clamp(lo, hi)).collect(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOp {
    Copy,
    Add,
    Sub,
    Mul,
    Screen,
    Max,
    Min,
    Overlay,
    SoftLight,
}

impl BlendOp {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "copy" | "over" | "normal" => Some(BlendOp::Copy),
            "add" | "plus" => Some(BlendOp::Add),
            "sub" | "subtract" | "minus" => Some(BlendOp::Sub),
            "mul" | "multiply" => Some(BlendOp::Mul),
            "screen" => Some(BlendOp::Screen),
            "max" | "lighten" => Some(BlendOp::Max),
            "min" | "darken" => Some(BlendOp::Min),
            "overlay" => Some(BlendOp::Overlay),
            "soft_light" | "softlight" => Some(BlendOp::SoftLight),
            _ => None,
        }
    }

    #[inline]
    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            BlendOp::Copy => b,
            BlendOp::Add => (a + b).clamp(0.0, 1.0),
            BlendOp::Sub => (a - b).clamp(0.0, 1.0),
            BlendOp::Mul => (a * b).clamp(0.0, 1.0),
            BlendOp::Screen => (1.0 - (1.0 - a) * (1.0 - b)).clamp(0.0, 1.0),
            BlendOp::Max => a.max(b),
            BlendOp::Min => a.min(b),
            BlendOp::Overlay => {
                if a < 0.5 {
                    (2.0 * a * b).clamp(0.0, 1.0)
                } else {
                    (1.0 - 2.0 * (1.0 - a) * (1.0 - b)).clamp(0.0, 1.0)
                }
            }
            BlendOp::SoftLight => ((1.0 - 2.0 * b) * a * a + 2.0 * b * a).clamp(0.0, 1.0),
        }
    }
}

pub fn op_blend(
    a: &Buf,
    b: &Buf,
    mode: BlendOp,
    strength: f32,
    mask: Option<&GrayBuf>,
) -> Buf {
    let str_c = strength.clamp(0.0, 1.0);
    match (a, b) {
        (Buf::Gray(ga), Buf::Gray(gb)) => {
            let mut data = Vec::with_capacity(ga.data.len());
            for i in 0..ga.data.len() {
                let w = mask.map(|m| m.data[i]).unwrap_or(1.0) * str_c;
                let va = ga.data[i];
                let vb = mode.apply(va, gb.data[i]);
                data.push((va + (vb - va) * w).clamp(0.0, 1.0));
            }
            Buf::Gray(GrayBuf {
                w: ga.w,
                h: ga.h,
                data,
            })
        }
        _ => {
            let ca = a.to_color();
            let cb = b.to_color();
            let mut data = Vec::with_capacity(ca.data.len());
            for i in 0..ca.data.len() {
                let w = mask.map(|m| m.data[i]).unwrap_or(1.0) * str_c;
                let va = ca.data[i];
                let mut out = [0.0f32; 3];
                for c in 0..3 {
                    let vb = mode.apply(va[c], cb.data[i][c]);
                    out[c] = (va[c] + (vb - va[c]) * w).clamp(0.0, 1.0);
                }
                data.push(out);
            }
            Buf::Color(ColorBuf {
                w: ca.w,
                h: ca.h,
                data,
            })
        }
    }
}

/// Substance Height Blend: blends two heightmaps (`a` = bottom, `b` = top) using `offset`
/// and `contrast`, returning `(blended_height, top_mask)` where `top_mask` is `1.0` where `b` wins.
pub fn op_height_blend(
    a: &GrayBuf,
    b: &GrayBuf,
    offset: f32,
    contrast: f32,
) -> (GrayBuf, GrayBuf) {
    let n = a.data.len();
    let mut h_out = Vec::with_capacity(n);
    let mut m_out = Vec::with_capacity(n);
    // Higher contrast => tighter transition band
    let band = (1.0 - contrast.clamp(0.0, 0.995)).max(0.005) * 0.5;
    let inv_band = 1.0 / (2.0 * band);

    for i in 0..n {
        let ha = a.data[i];
        let hb = (b.data[i] + offset).clamp(0.0, 1.0);
        let diff = hb - ha;
        let t = ((diff + band) * inv_band).clamp(0.0, 1.0);
        // Smoothstep mask for clean transitions
        let mask = t * t * (3.0 - 2.0 * t);
        let h = ha * (1.0 - mask) + hb * mask;
        h_out.push(h.clamp(0.0, 1.0));
        m_out.push(mask);
    }
    (
        GrayBuf {
            w: a.w,
            h: a.h,
            data: h_out,
        },
        GrayBuf {
            w: a.w,
            h: a.h,
            data: m_out,
        },
    )
}

pub fn op_mix(a: &Buf, b: &Buf, by: &GrayBuf) -> Buf {
    match (a, b) {
        (Buf::Gray(ga), Buf::Gray(gb)) => {
            let mut data = Vec::with_capacity(ga.data.len());
            for i in 0..ga.data.len() {
                let t = by.data[i].clamp(0.0, 1.0);
                data.push(ga.data[i] + (gb.data[i] - ga.data[i]) * t);
            }
            Buf::Gray(GrayBuf {
                w: ga.w,
                h: ga.h,
                data,
            })
        }
        _ => {
            let ca = a.to_color();
            let cb = b.to_color();
            let mut data = Vec::with_capacity(ca.data.len());
            for i in 0..ca.data.len() {
                let t = by.data[i].clamp(0.0, 1.0);
                let va = ca.data[i];
                let vb = cb.data[i];
                data.push([
                    va[0] + (vb[0] - va[0]) * t,
                    va[1] + (vb[1] - va[1]) * t,
                    va[2] + (vb[2] - va[2]) * t,
                ]);
            }
            Buf::Color(ColorBuf {
                w: ca.w,
                h: ca.h,
                data,
            })
        }
    }
}

/// Multi-stop Gradient Map (`stops` sorted by position in `0..=1`, colors in linear RGB).
pub fn op_grad_map(src: &GrayBuf, stops: &[(f32, [f32; 3])]) -> ColorBuf {
    let mut data = Vec::with_capacity(src.data.len());
    if stops.is_empty() {
        return ColorBuf::new(src.w, src.h, [0.5, 0.5, 0.5]);
    }
    if stops.len() == 1 {
        return ColorBuf::new(src.w, src.h, stops[0].1);
    }

    for &v in &src.data {
        let t = v.clamp(0.0, 1.0);
        if t <= stops[0].0 {
            data.push(stops[0].1);
            continue;
        }
        let last = stops.len() - 1;
        if t >= stops[last].0 {
            data.push(stops[last].1);
            continue;
        }
        let mut col = stops[last].1;
        for w in stops.windows(2) {
            let (p0, c0) = w[0];
            let (p1, c1) = w[1];
            if t >= p0 && t <= p1 {
                let f = ((t - p0) / (p1 - p0).max(1e-6)).clamp(0.0, 1.0);
                col = [
                    c0[0] + (c1[0] - c0[0]) * f,
                    c0[1] + (c1[1] - c0[1]) * f,
                    c0[2] + (c1[2] - c0[2]) * f,
                ];
                break;
            }
        }
        data.push(col);
    }

    ColorBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

pub fn op_hsl(src: &ColorBuf, h_shift: f32, s_mul: f32, l_mul: f32) -> ColorBuf {
    let data = src
        .data
        .iter()
        .map(|&lin| {
            // Adjust in perceptual gamma-2.2 space so lightness/saturation match artist intuition
            let srgb = [
                lin[0].clamp(0.0, 1.0).powf(1.0 / 2.2),
                lin[1].clamp(0.0, 1.0).powf(1.0 / 2.2),
                lin[2].clamp(0.0, 1.0).powf(1.0 / 2.2),
            ];
            let mut hsl = rgb_to_hsl(srgb);
            hsl[0] = (hsl[0] + h_shift).rem_euclid(1.0);
            hsl[1] = (hsl[1] * s_mul).clamp(0.0, 1.0);
            hsl[2] = (hsl[2] * l_mul).clamp(0.0, 1.0);
            let out_srgb = hsl_to_rgb(hsl);
            [
                out_srgb[0].powf(2.2),
                out_srgb[1].powf(2.2),
                out_srgb[2].powf(2.2),
            ]
        })
        .collect();
    ColorBuf {
        w: src.w,
        h: src.h,
        data,
    }
}

// Keep PI referenced cleanly if needed by callers
#[allow(dead_code)]
const _PI_REF: f32 = PI;
