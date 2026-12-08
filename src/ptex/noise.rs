use std::f32::consts::TAU;

use crate::ptex::buffer::{hash_2d, hash_2d_f32, GrayBuf, WrapMode};

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn grad_dot(ix: i32, iy: i32, dx: f32, dy: f32, seed: u64) -> f32 {
    let h = hash_2d(ix, iy, seed);
    let ang = ((h & 0xFFFF) as f32) * (TAU / 65536.0);
    let (sy, cx) = ang.sin_cos();
    cx * dx + sy * dy
}

/// Exact periodic 2D gradient (Perlin) noise in `0..=1`.
/// When `wrap` is active on an axis, coordinates wrap modulo `px`/`py` (integer `>= 1`).
#[inline]
pub fn sample_perlin_periodic(
    u: f32,
    v: f32,
    px: i32,
    py: i32,
    wrap: WrapMode,
    seed: u64,
) -> f32 {
    let fx = u * px as f32;
    let fy = v * py as f32;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let dx = fx - x0 as f32;
    let dy = fy - y0 as f32;

    let (ix0, ix1) = if wrap.wrap_x() {
        (x0.rem_euclid(px), (x0 + 1).rem_euclid(px))
    } else {
        (x0, x0 + 1)
    };
    let (iy0, iy1) = if wrap.wrap_y() {
        (y0.rem_euclid(py), (y0 + 1).rem_euclid(py))
    } else {
        (y0, y0 + 1)
    };

    let n00 = grad_dot(ix0, iy0, dx, dy, seed);
    let n10 = grad_dot(ix1, iy0, dx - 1.0, dy, seed);
    let n01 = grad_dot(ix0, iy1, dx, dy - 1.0, seed);
    let n11 = grad_dot(ix1, iy1, dx - 1.0, dy - 1.0, seed);

    let ux = fade(dx);
    let uy = fade(dy);
    let nx0 = lerp(n00, n10, ux);
    let nx1 = lerp(n01, n11, ux);
    // Gradient noise is roughly in [-0.707, 0.707]; map to [0, 1]
    (lerp(nx0, nx1, uy) * 0.7071 + 0.5).clamp(0.0, 1.0)
}

pub fn gen_fbm(
    w: usize,
    h: usize,
    scale_x: f32,
    scale_y: f32,
    octaves: usize,
    lacunarity: f32,
    gain: f32,
    ridged: bool,
    seed: u64,
    wrap: WrapMode,
) -> GrayBuf {
    let base_px = scale_x.round().max(1.0) as i32;
    let base_py = scale_y.round().max(1.0) as i32;
    let octs = octaves.clamp(1, 12);
    let lac = lacunarity.round().max(1.0) as i32;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    GrayBuf::from_fn(w, h, |x, y| {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;
        let mut amp = 1.0f32;
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        let mut px = base_px;
        let mut py = base_py;
        for o in 0..octs {
            let n = sample_perlin_periodic(u, v, px, py, wrap, seed.wrapping_add(o as u64 * 997));
            let val = if ridged {
                let r = 1.0 - (n * 2.0 - 1.0).abs();
                r * r
            } else {
                n
            };
            sum += val * amp;
            norm += amp;
            amp *= gain;
            px = px.saturating_mul(lac).max(1);
            py = py.saturating_mul(lac).max(1);
        }
        (sum / norm.max(1e-6)).clamp(0.0, 1.0)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoronoiMode {
    F1,
    F2,
    F2MinusF1,
    Edge,
    Id,
}

impl VoronoiMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f1" | "dist" => Some(VoronoiMode::F1),
            "f2" => Some(VoronoiMode::F2),
            "f2_minus_f1" | "f2-f1" | "cells" => Some(VoronoiMode::F2MinusF1),
            "edge" | "edges" | "border" | "crack" | "cracks" => Some(VoronoiMode::Edge),
            "id" | "cell_id" | "random" => Some(VoronoiMode::Id),
            _ => None,
        }
    }
}

/// Periodic 2D Voronoi / Worley noise supporting exact Voronoi bisector `Edge` distance.
pub fn gen_voronoi(
    w: usize,
    h: usize,
    scale_x: f32,
    scale_y: f32,
    jitter: f32,
    mode: VoronoiMode,
    seed: u64,
    wrap: WrapMode,
) -> GrayBuf {
    let px = scale_x.round().max(1.0) as i32;
    let py = scale_y.round().max(1.0) as i32;
    let jit = jitter.clamp(0.0, 1.0);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    let cell_pt = |cx: i32, cy: i32| -> (f32, f32, u64) {
        let wx = if wrap.wrap_x() { cx.rem_euclid(px) } else { cx };
        let wy = if wrap.wrap_y() { cy.rem_euclid(py) } else { cy };
        let rx = hash_2d_f32(wx, wy, seed ^ 0xA11C_E551);
        let ry = hash_2d_f32(wx, wy, seed ^ 0xB22D_F662);
        let id = hash_2d(wx, wy, seed ^ 0xC33E_0773);
        let ox = 0.5 + (rx - 0.5) * jit;
        let oy = 0.5 + (ry - 0.5) * jit;
        (ox, oy, id)
    };

    GrayBuf::from_fn(w, h, |x, y| {
        let fx = (x as f32 + 0.5) * inv_w * px as f32;
        let fy = (y as f32 + 0.5) * inv_h * py as f32;
        let ix = fx.floor() as i32;
        let iy = fy.floor() as i32;
        let lx = fx - ix as f32;
        let ly = fy - iy as f32;

        let mut d1_sq = f32::INFINITY;
        let mut d2_sq = f32::INFINITY;
        let mut best_rx = 0.0f32;
        let mut best_ry = 0.0f32;
        let mut best_ox = 0i32;
        let mut best_oy = 0i32;
        let mut best_id = 0u64;

        for oy in -1..=1 {
            for ox in -1..=1 {
                let (ptx, pty, id) = cell_pt(ix + ox, iy + oy);
                let rx = ox as f32 + ptx - lx;
                let ry = oy as f32 + pty - ly;
                let d2 = rx * rx + ry * ry;
                if d2 < d1_sq {
                    d2_sq = d1_sq;
                    d1_sq = d2;
                    best_rx = rx;
                    best_ry = ry;
                    best_ox = ox;
                    best_oy = oy;
                    best_id = id;
                } else if d2 < d2_sq {
                    d2_sq = d2;
                }
            }
        }

        match mode {
            VoronoiMode::F1 => d1_sq.sqrt().clamp(0.0, 1.0),
            VoronoiMode::F2 => d2_sq.sqrt().clamp(0.0, 1.0),
            VoronoiMode::F2MinusF1 => (d2_sq.sqrt() - d1_sq.sqrt()).clamp(0.0, 1.0),
            VoronoiMode::Id => ((best_id >> 40) as f32) * (1.0 / 16_777_216.0),
            VoronoiMode::Edge => {
                // Exact distance to closest Voronoi cell boundary (Inigo Quilez 2-pass)
                let mut md = 8.0f32;
                for oy in (best_oy - 1)..=(best_oy + 1) {
                    for ox in (best_ox - 1)..=(best_ox + 1) {
                        if ox == best_ox && oy == best_oy {
                            continue;
                        }
                        let (ptx, pty, _) = cell_pt(ix + ox, iy + oy);
                        let rx = ox as f32 + ptx - lx;
                        let ry = oy as f32 + pty - ly;
                        let diff_x = rx - best_rx;
                        let diff_y = ry - best_ry;
                        let len = (diff_x * diff_x + diff_y * diff_y).sqrt();
                        if len > 1e-5 {
                            let mid_x = 0.5 * (best_rx + rx);
                            let mid_y = 0.5 * (best_ry + ry);
                            let d = (mid_x * diff_x + mid_y * diff_y) / len;
                            if d < md {
                                md = d;
                            }
                        }
                    }
                }
                md.clamp(0.0, 1.0)
            }
        }
    })
}
