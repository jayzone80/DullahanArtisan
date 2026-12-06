/// Zero-dependency spline evaluation & arc-length sampling for 2D/3D procedural curves:
/// - Centripetal Catmull-Rom (alpha = 0.5, cusp- and self-intersection-free)
/// - Chaikin corner-cutting subdivision
/// - Piecewise cubic Bezier (with smooth B-spline fallback)
/// Supports per-vertex `!` sharp-corner pin markers on both open and closed curves.

use crate::common::math::{Vec2, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveMode {
    None,
    Catmull,
    Chaikin,
    Bezier,
}

impl CurveMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "lin" | "linear" | "0" | "off" => Some(Self::None),
            "catmull" | "catmullrom" | "cr" | "spline" | "smooth" => Some(Self::Catmull),
            "chaikin" | "corner" => Some(Self::Chaikin),
            "bezier" | "cubic" => Some(Self::Bezier),
            _ => None,
        }
    }
}

/// Evaluate centripetal Catmull-Rom (`alpha = 0.5`) over 4 points `(p0, p1, p2, p3)` at `u in [0, 1]`
/// between `p1` and `p2` (Barry & Goldman pyramidal evaluation).
fn catmull_rom_3d(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let dt01 = (p1 - p0).len().sqrt().max(1e-4);
    let dt12 = (p2 - p1).len().sqrt().max(1e-4);
    let dt23 = (p3 - p2).len().sqrt().max(1e-4);

    let t0 = 0.0f32;
    let t1 = dt01;
    let t2 = t1 + dt12;
    let t3 = t2 + dt23;
    let t = t1 + u.clamp(0.0, 1.0) * (t2 - t1);

    let lerp_t = |a: Vec3, b: Vec3, ta: f32, tb: f32| -> Vec3 {
        let denom = (tb - ta).max(1e-6);
        let w = (t - ta) / denom;
        a + (b - a) * w
    };

    let a1 = lerp_t(p0, p1, t0, t1);
    let a2 = lerp_t(p1, p2, t1, t2);
    let a3 = lerp_t(p2, p3, t2, t3);
    let b1 = lerp_t(a1, a2, t0, t2);
    let b2 = lerp_t(a2, a3, t1, t3);
    lerp_t(b1, b2, t1, t2)
}

/// Evaluate scalar values along the same centripetal parameterization defined by 3D positions.
fn catmull_rom_scalar(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    u: f32,
) -> f32 {
    let dt01 = (p1 - p0).len().sqrt().max(1e-4);
    let dt12 = (p2 - p1).len().sqrt().max(1e-4);
    let dt23 = (p3 - p2).len().sqrt().max(1e-4);

    let t0 = 0.0f32;
    let t1 = dt01;
    let t2 = t1 + dt12;
    let t3 = t2 + dt23;
    let t = t1 + u.clamp(0.0, 1.0) * (t2 - t1);

    let lerp_t = |a: f32, b: f32, ta: f32, tb: f32| -> f32 {
        let denom = (tb - ta).max(1e-6);
        a + (b - a) * ((t - ta) / denom)
    };

    let a1 = lerp_t(v0, v1, t0, t1);
    let a2 = lerp_t(v1, v2, t1, t2);
    let a3 = lerp_t(v2, v3, t2, t3);
    let b1 = lerp_t(a1, a2, t0, t2);
    let b2 = lerp_t(a2, a3, t1, t3);
    lerp_t(b1, b2, t1, t2)
}

fn eval_cubic_bezier_3d(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let inv = 1.0 - u;
    let inv2 = inv * inv;
    let u2 = u * u;
    p0 * (inv2 * inv) + p1 * (3.0 * inv2 * u) + p2 * (3.0 * inv * u2) + p3 * (u2 * u)
}

/// Subdivide a 3D polyline (open or closed) according to `mode`, `sub` subdivisions per segment,
/// and per-vertex `pinned` sharp-corner flags (`!` marker).
pub fn eval_curve_3d(
    pts: &[Vec3],
    pinned: &[bool],
    mode: CurveMode,
    sub: usize,
    closed: bool,
) -> Vec<Vec3> {
    let n = pts.len();
    if mode == CurveMode::None || n < 3 || sub <= 1 {
        return pts.to_vec();
    }
    let is_pin = |i: usize| pinned.get(i).copied().unwrap_or(false);
    let sub = sub.clamp(2, 32);

    match mode {
        CurveMode::None => pts.to_vec(),
        CurveMode::Catmull => {
            let segs = if closed { n } else { n - 1 };
            let mut out = Vec::with_capacity(segs * sub + 1);
            for i in 0..segs {
                let i1 = i;
                let i2 = (i + 1) % n;
                let p1 = pts[i1];
                let p2 = pts[i2];
                let pin1 = is_pin(i1);
                let pin2 = is_pin(i2);

                if pin1 && pin2 {
                    out.push(p1);
                    continue;
                }

                let p0 = if pin1 {
                    p1 - (p2 - p1)
                } else if closed {
                    pts[(i + n - 1) % n]
                } else if i == 0 {
                    p1 - (p2 - p1)
                } else {
                    pts[i - 1]
                };
                let p3 = if pin2 {
                    p2 + (p2 - p1)
                } else if closed {
                    pts[(i + 2) % n]
                } else if i + 2 >= n {
                    p2 + (p2 - p1)
                } else {
                    pts[i + 2]
                };

                for s in 0..sub {
                    let u = s as f32 / sub as f32;
                    out.push(catmull_rom_3d(p0, p1, p2, p3, u));
                }
            }
            if !closed {
                out.push(pts[n - 1]);
            }
            out
        }
        CurveMode::Chaikin => {
            let iters = match sub {
                0..=2 => 1,
                3..=4 => 2,
                5..=8 => 3,
                _ => 4,
            };
            let mut cur: Vec<(Vec3, bool)> = pts
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    let pin = is_pin(i) || (!closed && (i == 0 || i + 1 == n));
                    (p, pin)
                })
                .collect();
            for _ in 0..iters {
                let m = cur.len();
                let mut next = Vec::with_capacity(m * 2);
                if closed {
                    for i in 0..m {
                        let (p_prev, _) = cur[(i + m - 1) % m];
                        let (p_curr, pin) = cur[i];
                        let (p_next, _) = cur[(i + 1) % m];
                        if pin {
                            next.push((p_curr, true));
                        } else {
                            next.push((p_curr * 0.75 + p_prev * 0.25, false));
                            next.push((p_curr * 0.75 + p_next * 0.25, false));
                        }
                    }
                } else {
                    for i in 0..m {
                        let (p_curr, pin) = cur[i];
                        if i == 0 || i + 1 == m || pin {
                            next.push((p_curr, true));
                        } else {
                            let (p_prev, _) = cur[i - 1];
                            let (p_next, _) = cur[i + 1];
                            next.push((p_curr * 0.75 + p_prev * 0.25, false));
                            next.push((p_curr * 0.75 + p_next * 0.25, false));
                        }
                    }
                }
                cur = next;
            }
            cur.into_iter().map(|(p, _)| p).collect()
        }
        CurveMode::Bezier => {
            if !closed && n >= 4 && (n - 1) % 3 == 0 {
                // Exact chained cubic Bezier segments: (P0, C1, C2, P3), (P3, C4, C5, P6), ...
                let segs = (n - 1) / 3;
                let mut out = Vec::with_capacity(segs * sub + 1);
                for seg in 0..segs {
                    let b = seg * 3;
                    for s in 0..sub {
                        let u = s as f32 / sub as f32;
                        out.push(eval_cubic_bezier_3d(pts[b], pts[b + 1], pts[b + 2], pts[b + 3], u));
                    }
                }
                out.push(pts[n - 1]);
                out
            } else if closed && n >= 6 && n % 3 == 0 {
                let segs = n / 3;
                let mut out = Vec::with_capacity(segs * sub);
                for seg in 0..segs {
                    let b = seg * 3;
                    let p3 = pts[(b + 3) % n];
                    for s in 0..sub {
                        let u = s as f32 / sub as f32;
                        out.push(eval_cubic_bezier_3d(pts[b], pts[b + 1], pts[b + 2], p3, u));
                    }
                }
                out
            } else {
                // Smooth quadratic B-spline / midpoint Bezier through control polygon (respects `!` pins!)
                let segs = if closed { n } else { n - 1 };
                let mut out = Vec::with_capacity(segs * sub + 1);
                if !closed {
                    out.push(pts[0]);
                }
                for i in 0..segs {
                    let p_prev = if closed {
                        pts[(i + n - 1) % n]
                    } else if i == 0 {
                        pts[0]
                    } else {
                        pts[i - 1]
                    };
                    let p_curr = pts[i];
                    let p_next = if closed {
                        pts[(i + 1) % n]
                    } else if i + 1 < n {
                        pts[i + 1]
                    } else {
                        pts[n - 1]
                    };
                    if is_pin(i) || (!closed && (i == 0 || i + 1 == n)) {
                        if closed || i > 0 {
                            out.push(p_curr);
                        }
                        continue;
                    }
                    let m0 = (p_prev + p_curr) * 0.5;
                    let m1 = (p_curr + p_next) * 0.5;
                    for s in 0..sub {
                        let u = s as f32 / sub as f32;
                        let inv = 1.0 - u;
                        let p = m0 * (inv * inv) + p_curr * (2.0 * inv * u) + m1 * (u * u);
                        out.push(p);
                    }
                }
                if !closed {
                    out.push(pts[n - 1]);
                }
                out
            }
        }
    }
}

/// Subdivide a 2D polyline (open or closed) according to `mode`, `sub`, and `!` sharp-corner pins.
pub fn eval_curve_2d(
    pts: &[Vec2],
    pinned: &[bool],
    mode: CurveMode,
    sub: usize,
    closed: bool,
) -> Vec<Vec2> {
    let pts3: Vec<Vec3> = pts.iter().map(|p| Vec3::new(p.x, p.y, 0.0)).collect();
    eval_curve_3d(&pts3, pinned, mode, sub, closed)
        .into_iter()
        .map(|p| Vec2::new(p.x, p.y))
        .collect()
}

/// Station record for sweeping/lofting splines that carry per-station scalar attributes
/// `(pos, sx, sy, twist_deg)` plus the source control-station index `src_idx` for sticky material switches.
#[derive(Debug, Clone, Copy)]
pub struct CurveStation {
    pub pos: Vec3,
    pub sx: f32,
    pub sy: f32,
    pub twist_deg: f32,
    pub src_idx: usize,
}

/// Smoothly subdivide a sequence of 3D stations `(pos, sx, sy, twist_deg)` along an open curve.
pub fn eval_stations_3d(
    stations: &[CurveStation],
    pinned: &[bool],
    mode: CurveMode,
    sub: usize,
) -> Vec<CurveStation> {
    let n = stations.len();
    if mode == CurveMode::None || n < 3 || sub <= 1 {
        return stations.to_vec();
    }
    let sub = sub.clamp(2, 32);
    let is_pin = |i: usize| pinned.get(i).copied().unwrap_or(false);

    match mode {
        CurveMode::None => stations.to_vec(),
        CurveMode::Catmull => {
            let mut out = Vec::with_capacity((n - 1) * sub + 1);
            for i in 0..(n - 1) {
                let s1 = stations[i];
                let s2 = stations[i + 1];
                let pin1 = is_pin(i);
                let pin2 = is_pin(i + 1);
                let s0 = if pin1 || i == 0 {
                    CurveStation {
                        pos: s1.pos - (s2.pos - s1.pos),
                        sx: s1.sx - (s2.sx - s1.sx),
                        sy: s1.sy - (s2.sy - s1.sy),
                        twist_deg: s1.twist_deg - (s2.twist_deg - s1.twist_deg),
                        src_idx: s1.src_idx,
                    }
                } else {
                    stations[i - 1]
                };
                let s3 = if pin2 || i + 2 >= n {
                    CurveStation {
                        pos: s2.pos + (s2.pos - s1.pos),
                        sx: s2.sx + (s2.sx - s1.sx),
                        sy: s2.sy + (s2.sy - s1.sy),
                        twist_deg: s2.twist_deg + (s2.twist_deg - s1.twist_deg),
                        src_idx: s2.src_idx,
                    }
                } else {
                    stations[i + 2]
                };

                for k in 0..sub {
                    let u = k as f32 / sub as f32;
                    let (pos, sx, sy, tw) = if pin1 && pin2 {
                        (
                            s1.pos.lerp(s2.pos, u),
                            s1.sx + (s2.sx - s1.sx) * u,
                            s1.sy + (s2.sy - s1.sy) * u,
                            s1.twist_deg + (s2.twist_deg - s1.twist_deg) * u,
                        )
                    } else {
                        (
                            catmull_rom_3d(s0.pos, s1.pos, s2.pos, s3.pos, u),
                            catmull_rom_scalar(s0.pos, s1.pos, s2.pos, s3.pos, s0.sx, s1.sx, s2.sx, s3.sx, u),
                            catmull_rom_scalar(s0.pos, s1.pos, s2.pos, s3.pos, s0.sy, s1.sy, s2.sy, s3.sy, u),
                            catmull_rom_scalar(
                                s0.pos,
                                s1.pos,
                                s2.pos,
                                s3.pos,
                                s0.twist_deg,
                                s1.twist_deg,
                                s2.twist_deg,
                                s3.twist_deg,
                                u,
                            ),
                        )
                    };
                    out.push(CurveStation {
                        pos,
                        sx: sx.max(0.0),
                        sy: sy.max(0.0),
                        twist_deg: tw,
                        src_idx: s1.src_idx,
                    });
                }
            }
            out.push(stations[n - 1]);
            out
        }
        CurveMode::Chaikin | CurveMode::Bezier => {
            let pts: Vec<Vec3> = stations.iter().map(|s| s.pos).collect();
            let sub_pts = eval_curve_3d(&pts, pinned, mode, sub, false);
            // Interpolate sx, sy, twist & src_idx smoothly by normalized arc length along control polyline
            let ctrl_arc = cumulative_arc_lengths(&pts);
            let ctrl_total = ctrl_arc.last().copied().unwrap_or(1.0).max(1e-6);
            let sub_arc = cumulative_arc_lengths(&sub_pts);
            let sub_total = sub_arc.last().copied().unwrap_or(1.0).max(1e-6);

            sub_pts
                .into_iter()
                .enumerate()
                .map(|(k, pos)| {
                    let frac = (sub_arc[k] / sub_total).clamp(0.0, 1.0);
                    let target_d = frac * ctrl_total;
                    let mut seg = 0usize;
                    while seg + 1 < n - 1 && ctrl_arc[seg + 1] < target_d {
                        seg += 1;
                    }
                    let d0 = ctrl_arc[seg];
                    let d1 = ctrl_arc[seg + 1];
                    let u = if (d1 - d0).abs() > 1e-6 {
                        ((target_d - d0) / (d1 - d0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let a = stations[seg];
                    let b = stations[seg + 1];
                    CurveStation {
                        pos,
                        sx: (a.sx + (b.sx - a.sx) * u).max(0.0),
                        sy: (a.sy + (b.sy - a.sy) * u).max(0.0),
                        twist_deg: a.twist_deg + (b.twist_deg - a.twist_deg) * u,
                        src_idx: a.src_idx,
                    }
                })
                .collect()
        }
    }
}

pub fn cumulative_arc_lengths(pts: &[Vec3]) -> Vec<f32> {
    let mut arc = Vec::with_capacity(pts.len());
    let mut sum = 0.0f32;
    for (i, &p) in pts.iter().enumerate() {
        if i > 0 {
            sum += (p - pts[i - 1]).len();
        }
        arc.push(sum);
    }
    arc
}

/// Sample `count` evenly spaced points (by arc length) and Rotation-Minimizing (Bishop) frames
/// `(pos, right, up, tangent)` along a 3D Catmull-Rom curve.
pub fn sample_curve_frames_arc_length(
    ctrl_pts: &[Vec3],
    pinned: &[bool],
    count: usize,
) -> Vec<(Vec3, Vec3, Vec3, Vec3)> {
    if ctrl_pts.is_empty() || count == 0 {
        return Vec::new();
    }
    if ctrl_pts.len() == 1 {
        return vec![(ctrl_pts[0], Vec3::X, Vec3::Y, Vec3::Z); count];
    }
    let dense = if ctrl_pts.len() >= 3 {
        eval_curve_3d(ctrl_pts, pinned, CurveMode::Catmull, 16, false)
    } else {
        ctrl_pts.to_vec()
    };
    let arcs = cumulative_arc_lengths(&dense);
    let total = arcs.last().copied().unwrap_or(0.0);
    if total < 1e-6 {
        return vec![(dense[0], Vec3::X, Vec3::Y, Vec3::Z); count];
    }

    let mut sampled_pos = Vec::with_capacity(count);
    let mut sampled_tan = Vec::with_capacity(count);
    for i in 0..count {
        let u = if count == 1 {
            0.5
        } else {
            i as f32 / (count - 1) as f32
        };
        let target = u * total;
        let mut seg = 0usize;
        while seg + 1 < dense.len() - 1 && arcs[seg + 1] < target {
            seg += 1;
        }
        let d0 = arcs[seg];
        let d1 = arcs[seg + 1];
        let frac = if (d1 - d0).abs() > 1e-6 {
            ((target - d0) / (d1 - d0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = dense[seg].lerp(dense[seg + 1], frac);
        let tan = (dense[seg + 1] - dense[seg]).normalized();
        sampled_pos.push(pos);
        sampled_tan.push(if tan.len_sq() > 0.5 { tan } else { Vec3::Z });
    }

    // Parallel-transport (Bishop) frames along sampled tangents so local +Z aligns with tangent
    let t0 = sampled_tan[0];
    let up_ref = if t0.dot(Vec3::Y).abs() < 0.92 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let mut right = up_ref.cross(t0).normalized();
    let mut up = t0.cross(right).normalized();

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let ti = sampled_tan[i];
        if i > 0 {
            let t_prev = sampled_tan[i - 1];
            let axis = t_prev.cross(ti);
            let sin_a = axis.len();
            if sin_a > 1e-6 {
                let k = axis / sin_a;
                let cos_a = t_prev.dot(ti).clamp(-1.0, 1.0);
                let ang = sin_a.atan2(cos_a);
                let (s, c) = ang.sin_cos();
                right = (right * c + k.cross(right) * s + k * (k.dot(right) * (1.0 - c))).normalized();
            }
            right = (right - ti * right.dot(ti)).normalized();
            up = ti.cross(right).normalized();
        }
        out.push((sampled_pos[i], right, up, ti));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centripetal_catmull_and_pin_markers_preserve_corners() {
        let pts = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let pinned = vec![true, true, false, false];
        let smooth = eval_curve_2d(&pts, &pinned, CurveMode::Catmull, 4, true);
        // Pinned segment 0->1 emits 1 vertex (pt 0); segments 1->2, 2->3, 3->0 emit 4 each => 13 verts
        assert_eq!(smooth.len(), 13);
        assert!((smooth[0] - pts[0]).len() < 1e-5);
        assert!((smooth[1] - pts[1]).len() < 1e-5);

        let chk = eval_curve_2d(&pts, &pinned, CurveMode::Chaikin, 4, true);
        assert!(chk.len() > pts.len());
        assert!((chk[0] - pts[0]).len() < 1e-5);
    }
}
