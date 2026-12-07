//! Free-Form Deformation (FFD) 3D lattice supporting trilinear (`linear`) and clamped
//! cubic B-spline (`bspline`) interpolation in displacement form (guaranteeing exact
//! identity when undeformed).

use std::collections::BTreeSet;

use crate::common::math::{Aabb, Mat4, Vec3};
use crate::mesh::geom::Mesh;

const EPS: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatticeInterp {
    Linear,
    BSpline,
}

impl LatticeInterp {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "linear" | "lin" => Ok(Self::Linear),
            "bspline" | "b-spline" | "spline" | "cubic" => Ok(Self::BSpline),
            other => Err(format!("unknown lattice interp '{other}' (use bspline|linear)")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum LatticeIndex {
    All,
    Single(usize),
    Range(usize, usize),
}

#[derive(Debug, Clone, Copy)]
pub struct LatticeSel {
    pub u: LatticeIndex,
    pub v: LatticeIndex,
    pub w: LatticeIndex,
}

#[derive(Debug, Clone, Copy)]
pub enum LatticePivot {
    Center,
    Origin,
    Point(Vec3),
}

#[derive(Debug, Clone)]
pub enum LatticeEdit {
    Move {
        sel: LatticeSel,
        delta: Vec3,
    },
    Scale {
        sel: LatticeSel,
        factor: Vec3,
        pivot: LatticePivot,
    },
    Rotate {
        sel: LatticeSel,
        rot_deg: Vec3,
        pivot: LatticePivot,
    },
    Align {
        sel: LatticeSel,
        axis: char,
        value: f32,
    },
}

#[derive(Debug, Clone)]
pub struct Lattice {
    pub res: [usize; 3],
    pub interp: LatticeInterp,
    pub min: Vec3,
    pub max: Vec3,
    pub rest_points: Vec<Vec3>,
    pub deformed_points: Vec<Vec3>,
}

impl Lattice {
    pub fn from_aabb(
        res: [usize; 3],
        interp: LatticeInterp,
        bounds: Aabb,
        pad: f32,
    ) -> Result<Self, String> {
        if res[0] < 2 || res[1] < 2 || res[2] < 2 {
            return Err(format!(
                "lattice resolution must be at least 2,2,2 (got {},{},{})",
                res[0], res[1], res[2]
            ));
        }
        if !bounds.is_valid() {
            return Err("lattice has no vertices to fit".into());
        }
        let min = bounds.min - Vec3::splat(pad);
        let max = bounds.max + Vec3::splat(pad);
        let gu = rest_abscissae(res[0], interp);
        let gv = rest_abscissae(res[1], interp);
        let gw = rest_abscissae(res[2], interp);

        let mut rest_points = Vec::with_capacity(res[0] * res[1] * res[2]);
        for &u in &gu {
            for &v in &gv {
                for &w in &gw {
                    rest_points.push(Vec3::new(
                        min.x + (max.x - min.x) * (u as f32),
                        min.y + (max.y - min.y) * (v as f32),
                        min.z + (max.z - min.z) * (w as f32),
                    ));
                }
            }
        }
        let deformed_points = rest_points.clone();
        Ok(Self {
            res,
            interp,
            min,
            max,
            rest_points,
            deformed_points,
        })
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.res[1] + j) * self.res[2] + k
    }

    fn select_points(&self, sel: &LatticeSel) -> Result<BTreeSet<usize>, String> {
        let us = expand_index(sel.u, self.res[0], "u")?;
        let vs = expand_index(sel.v, self.res[1], "v")?;
        let ws = expand_index(sel.w, self.res[2], "w")?;
        let mut out = BTreeSet::new();
        for &i in &us {
            for &j in &vs {
                for &k in &ws {
                    out.insert(self.idx(i, j, k));
                }
            }
        }
        Ok(out)
    }

    fn resolve_pivot(&self, indices: &BTreeSet<usize>, pivot: LatticePivot) -> Vec3 {
        match pivot {
            LatticePivot::Origin => Vec3::ZERO,
            LatticePivot::Point(p) => p,
            LatticePivot::Center => {
                if indices.is_empty() {
                    return Vec3::ZERO;
                }
                let mut sum = Vec3::ZERO;
                for &idx in indices {
                    sum = sum + self.deformed_points[idx];
                }
                sum / (indices.len() as f32)
            }
        }
    }

    pub fn apply_edits(&mut self, edits: &[LatticeEdit]) -> Result<(), String> {
        for edit in edits {
            match edit {
                LatticeEdit::Move { sel, delta } => {
                    for idx in self.select_points(sel)? {
                        self.deformed_points[idx] = self.deformed_points[idx] + *delta;
                    }
                }
                LatticeEdit::Scale { sel, factor, pivot } => {
                    let indices = self.select_points(sel)?;
                    let piv = self.resolve_pivot(&indices, *pivot);
                    for idx in indices {
                        let rel = self.deformed_points[idx] - piv;
                        self.deformed_points[idx] = piv + rel.mul_elem(*factor);
                    }
                }
                LatticeEdit::Rotate { sel, rot_deg, pivot } => {
                    let indices = self.select_points(sel)?;
                    let piv = self.resolve_pivot(&indices, *pivot);
                    let m = Mat4::from_trs(Vec3::ZERO, *rot_deg, Vec3::ONE);
                    for idx in indices {
                        let rel = self.deformed_points[idx] - piv;
                        self.deformed_points[idx] = piv + m.transform_point(rel);
                    }
                }
                LatticeEdit::Align { sel, axis, value } => {
                    for idx in self.select_points(sel)? {
                        let p = &mut self.deformed_points[idx];
                        match axis {
                            'x' => p.x = *value,
                            'y' => p.y = *value,
                            _ => p.z = *value,
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluate deformed position for point `p` in displacement form (exact identity when undeformed).
    pub fn deform_point(&self, p: Vec3) -> Vec3 {
        let any_delta = self
            .rest_points
            .iter()
            .zip(self.deformed_points.iter())
            .any(|(r, d)| (*d - *r).len_sq() > 1e-12);
        if !any_delta {
            return p;
        }
        let size = self.max - self.min;
        let u = if size.x.abs() > 1e-7 {
            ((p.x - self.min.x) / size.x).clamp(0.0, 1.0) as f64
        } else {
            0.5
        };
        let v = if size.y.abs() > 1e-7 {
            ((p.y - self.min.y) / size.y).clamp(0.0, 1.0) as f64
        } else {
            0.5
        };
        let w = if size.z.abs() > 1e-7 {
            ((p.z - self.min.z) / size.z).clamp(0.0, 1.0) as f64
        } else {
            0.5
        };

        let bu = basis_weights(self.res[0], self.interp, u);
        let bv = basis_weights(self.res[1], self.interp, v);
        let bw = basis_weights(self.res[2], self.interp, w);

        let mut disp = Vec3::ZERO;
        for (i, &wu) in bu.iter().enumerate() {
            if wu == 0.0 {
                continue;
            }
            for (j, &wv) in bv.iter().enumerate() {
                if wv == 0.0 {
                    continue;
                }
                let wuv = wu * wv;
                for (k, &ww) in bw.iter().enumerate() {
                    if ww == 0.0 {
                        continue;
                    }
                    let idx = self.idx(i, j, k);
                    let dp = self.deformed_points[idx] - self.rest_points[idx];
                    disp = disp + dp * ((wuv * ww) as f32);
                }
            }
        }
        p + disp
    }

    /// Deform all triangles in `mesh` (optionally limited to triangles matching `tag_ids`).
    pub fn deform_mesh(&self, mesh: &mut Mesh, tag_ids: Option<&[u16]>, smooth_hint: bool) {
        if mesh.tris.is_empty() {
            return;
        }
        let mut any_smooth = smooth_hint;
        for t in &mut mesh.tris {
            if let Some(ids) = tag_ids {
                let matched = t.part_tag.map(|id| ids.contains(&id)).unwrap_or(false);
                if !matched {
                    continue;
                }
            }
            if !any_smooth
                && (t.na.dot(t.face_normal) < 0.998
                    || t.nb.dot(t.face_normal) < 0.998
                    || t.nc.dot(t.face_normal) < 0.998)
            {
                any_smooth = true;
            }
            t.a = self.deform_point(t.a);
            t.b = self.deform_point(t.b);
            t.c = self.deform_point(t.c);
            let fn_v = (t.b - t.a).cross(t.c - t.a).normalized();
            if fn_v.len_sq() > 0.5 {
                t.face_normal = fn_v;
                t.na = fn_v;
                t.nb = fn_v;
                t.nc = fn_v;
            }
        }
        if any_smooth {
            mesh.compute_smooth_normals();
        }
    }
}

/// Parse a lattice index selector `[u,v,w]` or `u,v,w` where each component is `*`, `i`, or `a..b`.
pub fn parse_lattice_sel(s: &str) -> Result<LatticeSel, String> {
    let trimmed = s.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .unwrap_or(trimmed);
    let parts: Vec<&str> = inner.split(',').collect();
    if parts.len() != 3 {
        return Err(format!(
            "lattice selector expects [u,v,w] (each *, i, or a..b), got '{s}'"
        ));
    }
    let parse_part = |p: &str| -> Result<LatticeIndex, String> {
        let p = p.trim();
        if p == "*" || p.eq_ignore_ascii_case("all") {
            return Ok(LatticeIndex::All);
        }
        if let Some((a, b)) = p.split_once("..") {
            let ia: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("bad lattice range start '{a}'"))?;
            let ib: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("bad lattice range end '{b}'"))?;
            return Ok(LatticeIndex::Range(ia, ib));
        }
        let i: usize = p
            .parse()
            .map_err(|_| format!("bad lattice index '{p}'"))?;
        Ok(LatticeIndex::Single(i))
    };
    Ok(LatticeSel {
        u: parse_part(parts[0])?,
        v: parse_part(parts[1])?,
        w: parse_part(parts[2])?,
    })
}

fn expand_index(idx: LatticeIndex, limit: usize, axis: &str) -> Result<Vec<usize>, String> {
    match idx {
        LatticeIndex::All => Ok((0..limit).collect()),
        LatticeIndex::Single(i) => {
            if i >= limit {
                return Err(format!(
                    "lattice index {axis}={i} out of bounds (resolution is {limit})"
                ));
            }
            Ok(vec![i])
        }
        LatticeIndex::Range(a, b) => {
            if a > b || b >= limit {
                return Err(format!(
                    "lattice range {axis}={a}..{b} out of bounds (resolution is {limit})"
                ));
            }
            Ok((a..=b).collect())
        }
    }
}

fn clamped_knots(n: usize, p: usize) -> Vec<f64> {
    let m = n + p + 1;
    let mut knots = vec![0.0; m];
    let interior = n - p;
    for (idx, k) in knots.iter_mut().enumerate() {
        if idx <= p {
            *k = 0.0;
        } else if idx >= n {
            *k = 1.0;
        } else {
            *k = (idx - p) as f64 / (interior as f64);
        }
    }
    knots
}

fn rest_abscissae(n: usize, interp: LatticeInterp) -> Vec<f64> {
    match interp {
        LatticeInterp::Linear => (0..n).map(|i| i as f64 / ((n - 1) as f64)).collect(),
        LatticeInterp::BSpline => {
            let p = 3.min(n - 1);
            let knots = clamped_knots(n, p);
            (0..n)
                .map(|i| {
                    let sum: f64 = knots[i + 1..=i + p].iter().sum();
                    sum / (p as f64)
                })
                .collect()
        }
    }
}

fn basis_weights(n: usize, interp: LatticeInterp, t: f64) -> Vec<f64> {
    let t = t.clamp(0.0, 1.0);
    match interp {
        LatticeInterp::Linear => {
            let mut w = vec![0.0; n];
            let scaled = t * ((n - 1) as f64);
            let i0 = (scaled.floor() as usize).min(n - 2);
            let frac = scaled - (i0 as f64);
            w[i0] = 1.0 - frac;
            w[i0 + 1] = frac;
            w
        }
        LatticeInterp::BSpline => {
            let p = 3.min(n - 1);
            let knots = clamped_knots(n, p);
            let mut b = vec![0.0; n];
            if (t - 1.0).abs() <= EPS {
                b[n - 1] = 1.0;
            } else {
                for i in 0..n {
                    if t >= knots[i] && t < knots[i + 1] {
                        b[i] = 1.0;
                    }
                }
            }
            for d in 1..=p {
                let mut next = vec![0.0; n];
                for i in 0..n {
                    let denom1 = knots[i + d] - knots[i];
                    let term1 = if denom1 > EPS {
                        ((t - knots[i]) / denom1) * b[i]
                    } else {
                        0.0
                    };
                    let term2 = if i + 1 < n {
                        let denom2 = knots[i + d + 1] - knots[i + 1];
                        if denom2 > EPS {
                            ((knots[i + d + 1] - t) / denom2) * b[i + 1]
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    next[i] = term1 + term2;
                }
                b = next;
            }
            b
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undeformed_bspline_and_linear_lattice_are_identity() {
        let bb = Aabb {
            min: Vec3::new(-1.0, 0.0, -2.0),
            max: Vec3::new(1.0, 2.0, 2.0),
        };
        for interp in [LatticeInterp::Linear, LatticeInterp::BSpline] {
            let lat = Lattice::from_aabb([3, 3, 4], interp, bb, 0.0).unwrap();
            let p = Vec3::new(0.37, 1.15, -0.62);
            assert!((lat.deform_point(p) - p).len() < 1e-6);
        }
    }

    #[test]
    fn bspline_lattice_smoothly_tapers_top_slice() {
        let bb = Aabb {
            min: Vec3::new(-1.0, 0.0, -1.0),
            max: Vec3::new(1.0, 2.0, 1.0),
        };
        let mut lat = Lattice::from_aabb([3, 3, 3], LatticeInterp::BSpline, bb, 0.0).unwrap();
        let sel = parse_lattice_sel("[*,2,*]").unwrap();
        lat.apply_edits(&[LatticeEdit::Scale {
            sel,
            factor: Vec3::new(0.5, 1.0, 1.0),
            pivot: LatticePivot::Center,
        }])
        .unwrap();
        // Bottom corner stays at x=1.0, top corner narrows to x=0.5, mid-height smoothly in between
        let bot = lat.deform_point(Vec3::new(1.0, 0.0, 0.0));
        let mid = lat.deform_point(Vec3::new(1.0, 1.0, 0.0));
        let top = lat.deform_point(Vec3::new(1.0, 2.0, 0.0));
        assert!((bot.x - 1.0).abs() < 1e-4, "bot.x={}", bot.x);
        assert!(mid.x < 0.95 && mid.x > 0.60, "mid.x={}", mid.x);
        assert!((top.x - 0.5).abs() < 1e-4, "top.x={}", top.x);
    }
}
