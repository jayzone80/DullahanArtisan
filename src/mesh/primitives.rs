use std::collections::HashMap;
use std::f32::consts::TAU;

use crate::common::math::{Rng, Vec2, Vec3};
use crate::mesh::geom::Mesh;
use crate::mesh::palette::ResolvedMat;

#[derive(Debug, Clone, Default)]
pub struct FaceMats {
    pub map: HashMap<String, ResolvedMat>,
}

impl FaceMats {
    pub fn pick(&self, default: ResolvedMat, keys: &[&str]) -> ResolvedMat {
        for &k in keys {
            if let Some(&m) = self.map.get(k) {
                return m;
            }
        }
        default
    }
}

/// Box centered at origin with optional top taper, top shear offset, and 1-segment chamfered bevel.
pub fn build_box(
    size: Vec3,
    taper: Vec2,
    top_offset: Vec2,
    bevel: f32,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    let hx = size.x.abs() * 0.5;
    let hy = size.y.abs() * 0.5;
    let hz = size.z.abs() * 0.5;
    if hx < 1e-6 || hy < 1e-6 || hz < 1e-6 {
        return m;
    }

    let warp = |p: Vec3| -> Vec3 {
        let u = (p.y + hy) / (2.0 * hy);
        let sx = 1.0 + (taper.x - 1.0) * u;
        let sz = 1.0 + (taper.y - 1.0) * u;
        Vec3::new(p.x * sx + top_offset.x * u, p.y, p.z * sz + top_offset.y * u)
    };

    let m_top = fc.pick(mat, &["t", "top"]);
    let m_bot = fc.pick(mat, &["b", "bot", "bottom"]);
    let m_front = fc.pick(mat, &["f", "front", "s", "sides"]);
    let m_back = fc.pick(mat, &["k", "back", "s", "sides"]);
    let m_right = fc.pick(mat, &["r", "right", "s", "sides"]);
    let m_left = fc.pick(mat, &["l", "left", "s", "sides"]);

    let b = bevel.max(0.0).min(hx.min(hy).min(hz) * 0.45);
    if b <= 1e-5 {
        let p = |sx: f32, sy: f32, sz: f32| warp(Vec3::new(sx * hx, sy * hy, sz * hz));
        m.add_quad(p(-1.0, -1.0, 1.0), p(1.0, -1.0, 1.0), p(1.0, 1.0, 1.0), p(-1.0, 1.0, 1.0), m_front);
        m.add_quad(p(1.0, -1.0, -1.0), p(-1.0, -1.0, -1.0), p(-1.0, 1.0, -1.0), p(1.0, 1.0, -1.0), m_back);
        m.add_quad(p(1.0, -1.0, 1.0), p(1.0, -1.0, -1.0), p(1.0, 1.0, -1.0), p(1.0, 1.0, 1.0), m_right);
        m.add_quad(p(-1.0, -1.0, -1.0), p(-1.0, -1.0, 1.0), p(-1.0, 1.0, 1.0), p(-1.0, 1.0, -1.0), m_left);
        m.add_quad(p(-1.0, 1.0, 1.0), p(1.0, 1.0, 1.0), p(1.0, 1.0, -1.0), p(-1.0, 1.0, -1.0), m_top);
        m.add_quad(p(-1.0, -1.0, -1.0), p(1.0, -1.0, -1.0), p(1.0, -1.0, 1.0), p(-1.0, -1.0, 1.0), m_bot);
        return m;
    }

    // Watertight 26-face chamfered box: 6 inset faces + 12 edge bevel quads + 8 corner tris
    let ix = hx - b;
    let iy = hy - b;
    let iz = hz - b;
    let vx = |sx: f32, sy: f32, sz: f32| warp(Vec3::new(sx * hx, sy * iy, sz * iz));
    let vy = |sx: f32, sy: f32, sz: f32| warp(Vec3::new(sx * ix, sy * hy, sz * iz));
    let vz = |sx: f32, sy: f32, sz: f32| warp(Vec3::new(sx * ix, sy * iy, sz * hz));

    // 6 main faces
    m.add_quad(vz(-1.0, -1.0, 1.0), vz(1.0, -1.0, 1.0), vz(1.0, 1.0, 1.0), vz(-1.0, 1.0, 1.0), m_front);
    m.add_quad(vz(1.0, -1.0, -1.0), vz(-1.0, -1.0, -1.0), vz(-1.0, 1.0, -1.0), vz(1.0, 1.0, -1.0), m_back);
    m.add_quad(vx(1.0, -1.0, 1.0), vx(1.0, -1.0, -1.0), vx(1.0, 1.0, -1.0), vx(1.0, 1.0, 1.0), m_right);
    m.add_quad(vx(-1.0, -1.0, -1.0), vx(-1.0, -1.0, 1.0), vx(-1.0, 1.0, 1.0), vx(-1.0, 1.0, -1.0), m_left);
    m.add_quad(vy(-1.0, 1.0, 1.0), vy(1.0, 1.0, 1.0), vy(1.0, 1.0, -1.0), vy(-1.0, 1.0, -1.0), m_top);
    m.add_quad(vy(-1.0, -1.0, -1.0), vy(1.0, -1.0, -1.0), vy(1.0, -1.0, 1.0), vy(-1.0, -1.0, 1.0), m_bot);

    // 4 vertical edges (along Y, bridging X and Z faces)
    m.add_quad(vz(1.0, -1.0, 1.0), vx(1.0, -1.0, 1.0), vx(1.0, 1.0, 1.0), vz(1.0, 1.0, 1.0), m_front);
    m.add_quad(vx(1.0, -1.0, -1.0), vz(1.0, -1.0, -1.0), vz(1.0, 1.0, -1.0), vx(1.0, 1.0, -1.0), m_back);
    m.add_quad(vz(-1.0, -1.0, -1.0), vx(-1.0, -1.0, -1.0), vx(-1.0, 1.0, -1.0), vz(-1.0, 1.0, -1.0), m_back);
    m.add_quad(vx(-1.0, -1.0, 1.0), vz(-1.0, -1.0, 1.0), vz(-1.0, 1.0, 1.0), vx(-1.0, 1.0, 1.0), m_front);

    // 4 top horizontal edges
    m.add_quad(vz(-1.0, 1.0, 1.0), vz(1.0, 1.0, 1.0), vy(1.0, 1.0, 1.0), vy(-1.0, 1.0, 1.0), m_top);
    m.add_quad(vz(1.0, 1.0, -1.0), vz(-1.0, 1.0, -1.0), vy(-1.0, 1.0, -1.0), vy(1.0, 1.0, -1.0), m_top);
    m.add_quad(vx(1.0, 1.0, 1.0), vx(1.0, 1.0, -1.0), vy(1.0, 1.0, -1.0), vy(1.0, 1.0, 1.0), m_top);
    m.add_quad(vx(-1.0, 1.0, -1.0), vx(-1.0, 1.0, 1.0), vy(-1.0, 1.0, 1.0), vy(-1.0, 1.0, -1.0), m_top);

    // 4 bottom horizontal edges
    m.add_quad(vy(-1.0, -1.0, 1.0), vy(1.0, -1.0, 1.0), vz(1.0, -1.0, 1.0), vz(-1.0, -1.0, 1.0), m_bot);
    m.add_quad(vy(1.0, -1.0, -1.0), vy(-1.0, -1.0, -1.0), vz(-1.0, -1.0, -1.0), vz(1.0, -1.0, -1.0), m_bot);
    m.add_quad(vy(1.0, -1.0, 1.0), vy(1.0, -1.0, -1.0), vx(1.0, -1.0, -1.0), vx(1.0, -1.0, 1.0), m_bot);
    m.add_quad(vy(-1.0, -1.0, -1.0), vy(-1.0, -1.0, 1.0), vx(-1.0, -1.0, 1.0), vx(-1.0, -1.0, -1.0), m_bot);

    // 8 corner bevel triangles (oriented strictly outward using corner normal dot test)
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let pa = vx(sx, sy, sz);
                let pb = vy(sx, sy, sz);
                let pc = vz(sx, sy, sz);
                let out_dir = Vec3::new(sx, sy, sz);
                let c_mat = if sy > 0.0 { m_top } else { m_bot };
                if (pb - pa).cross(pc - pa).dot(out_dir) >= 0.0 {
                    m.add_tri(pa, pb, pc, c_mat);
                } else {
                    m.add_tri(pa, pc, pb, c_mat);
                }
            }
        }
    }

    m
}

/// Cylinder / tapered frustum / cone (rt=0) with optional rim bevels and open ends.
pub fn build_cylinder(
    rb: f32,
    rt: f32,
    height: f32,
    segments: u32,
    capped: bool,
    bevel: f32,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let seg = segments.max(3);
    let hh = height.abs() * 0.5;
    let rb = rb.max(0.0);
    let rt = rt.max(0.0);
    if hh < 1e-6 || (rb < 1e-6 && rt < 1e-6) {
        return Mesh::new();
    }
    let mut profile = Vec::new();
    let max_b = (hh * 0.45).min(if rb > 1e-5 { rb * 0.45 } else { hh }).min(if rt > 1e-5 { rt * 0.45 } else { hh });
    let b = bevel.max(0.0).min(max_b);
    if b > 1e-5 && rb > 1e-5 && rt > 1e-5 {
        profile.push((rb - b, -hh));
        profile.push((rb, -hh + b));
        profile.push((rt, hh - b));
        profile.push((rt - b, hh));
    } else {
        profile.push((rb, -hh));
        profile.push((rt, hh));
    }
    build_lathe(&profile, seg, capped, mat, fc)
}

/// Tapered or uniform rounded capsule centered at origin, exact end-to-end height `height`.
pub fn build_capsule(rb: f32, rt: f32, height: f32, segments: u32, rings: u32, mat: ResolvedMat) -> Mesh {
    let seg = segments.max(4);
    let rings = rings.max(2);
    let rb = rb.max(1e-4);
    let rt = rt.max(1e-4);
    let h = height.max(rb + rt + 1e-4);
    let hh = h * 0.5;
    let yb_center = -hh + rb;
    let yt_center = hh - rt;

    let mut profile = Vec::new();
    // Bottom hemisphere: angle -PI/2 -> 0
    for i in 0..=rings {
        let t = i as f32 / rings as f32;
        let a = -std::f32::consts::FRAC_PI_2 * (1.0 - t);
        profile.push((rb * a.cos(), yb_center + rb * a.sin()));
    }
    // Top hemisphere: angle 0 -> +PI/2
    for i in 0..=rings {
        let t = i as f32 / rings as f32;
        let a = std::f32::consts::FRAC_PI_2 * t;
        profile.push((rt * a.cos(), yt_center + rt * a.sin()));
    }
    build_lathe(&profile, seg, false, mat, &FaceMats::default())
}

/// Right-triangular wedge centered at origin (vertical back at -Z, slope descending toward +Z).
pub fn build_wedge(size: Vec3, mat: ResolvedMat, fc: &FaceMats) -> Mesh {
    let mut m = Mesh::new();
    let hx = size.x.abs() * 0.5;
    let hy = size.y.abs() * 0.5;
    let hz = size.z.abs() * 0.5;
    if hx < 1e-6 || hy < 1e-6 || hz < 1e-6 {
        return m;
    }

    let b_bl = Vec3::new(-hx, -hy, -hz);
    let b_br = Vec3::new(hx, -hy, -hz);
    let b_tr = Vec3::new(hx, hy, -hz);
    let b_tl = Vec3::new(-hx, hy, -hz);
    let f_bl = Vec3::new(-hx, -hy, hz);
    let f_br = Vec3::new(hx, -hy, hz);

    let m_slope = fc.pick(mat, &["sl", "slope", "t", "top"]);
    let m_back = fc.pick(mat, &["k", "back", "s", "sides"]);
    let m_bot = fc.pick(mat, &["b", "bot", "bottom"]);
    let m_left = fc.pick(mat, &["l", "left", "s", "sides"]);
    let m_right = fc.pick(mat, &["r", "right", "s", "sides"]);

    m.add_quad(b_br, b_bl, b_tl, b_tr, m_back); // -Z back
    m.add_quad(b_bl, b_br, f_br, f_bl, m_bot);  // -Y bottom
    m.add_quad(f_bl, f_br, b_tr, b_tl, m_slope); // +Y/+Z slope
    m.add_tri(b_bl, f_bl, b_tl, m_left);         // -X left
    m.add_tri(f_br, b_br, b_tr, m_right);        // +X right
    m
}

/// Rectangular (sides==4) or N-sided pyramid centered at origin with optional apex offset.
pub fn build_pyramid(
    size: Vec3,
    sides: u32,
    top_offset: Vec2,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    let hx = size.x.abs() * 0.5;
    let hy = size.y.abs() * 0.5;
    let hz = size.z.abs() * 0.5;
    if hx < 1e-6 || hy < 1e-6 || hz < 1e-6 {
        return m;
    }
    let apex = Vec3::new(top_offset.x, hy, top_offset.y);
    let m_bot = fc.pick(mat, &["b", "bot", "bottom"]);
    let m_side = fc.pick(mat, &["s", "sides", "t", "top"]);

    if sides == 4 {
        let p0 = Vec3::new(-hx, -hy, hz);
        let p1 = Vec3::new(hx, -hy, hz);
        let p2 = Vec3::new(hx, -hy, -hz);
        let p3 = Vec3::new(-hx, -hy, -hz);
        m.add_tri(p0, p1, apex, fc.pick(m_side, &["f", "front"]));
        m.add_tri(p1, p2, apex, fc.pick(m_side, &["r", "right"]));
        m.add_tri(p2, p3, apex, fc.pick(m_side, &["k", "back"]));
        m.add_tri(p3, p0, apex, fc.pick(m_side, &["l", "left"]));
        m.add_quad(p3, p2, p1, p0, m_bot);
    } else {
        let n = sides.max(3) as usize;
        let mut ring = Vec::with_capacity(n);
        for i in 0..n {
            let a = TAU * (i as f32) / (n as f32);
            ring.push(Vec3::new(hx * a.cos(), -hy, -hz * a.sin()));
        }
        let center_b = Vec3::new(0.0, -hy, 0.0);
        for i in 0..n {
            let j = (i + 1) % n;
            m.add_tri(ring[i], ring[j], apex, m_side);
            m.add_tri(center_b, ring[j], ring[i], m_bot);
        }
    }
    m
}

/// Subdivided icosphere with watertight indexed radial jitter and optional multi-color palette ramp.
pub fn build_icosphere(
    radius: f32,
    subdivisions: u32,
    jitter: f32,
    seed: u64,
    mat: ResolvedMat,
    variants: &[ResolvedMat],
) -> Mesh {
    let t = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut verts: Vec<Vec3> = vec![
        Vec3::new(-1.0, t, 0.0), Vec3::new(1.0, t, 0.0), Vec3::new(-1.0, -t, 0.0), Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t), Vec3::new(0.0, 1.0, t), Vec3::new(0.0, -1.0, -t), Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0), Vec3::new(t, 0.0, 1.0), Vec3::new(-t, 0.0, -1.0), Vec3::new(-t, 0.0, 1.0),
    ]
    .into_iter()
    .map(|v| v.normalized())
    .collect();

    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];

    let sub = subdivisions.min(4);
    for _ in 0..sub {
        let mut cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        let mut mid = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = cache.get(&key) {
                return idx;
            }
            let v = (verts[a] + verts[b]).normalized();
            let idx = verts.len();
            verts.push(v);
            cache.insert(key, idx);
            idx
        };
        for [a, b, c] in faces {
            let ab = mid(a, b, &mut verts);
            let bc = mid(b, c, &mut verts);
            let ca = mid(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        faces = next;
    }

    // Apply radial jitter to unique indexed vertices BEFORE triangle emission => 100% watertight!
    let mut rng = Rng::new(seed);
    for v in &mut verts {
        let scale = if jitter.abs() > 1e-6 {
            radius * (1.0 + rng.signed_f32() * jitter)
        } else {
            radius
        };
        *v = *v * scale;
    }

    let mut m = Mesh::new();
    for [a, b, c] in faces {
        let chosen = if variants.is_empty() {
            mat
        } else {
            variants[rng.usize(variants.len())]
        };
        m.add_tri(verts[a], verts[b], verts[c], chosen);
    }
    m
}

/// Torus centered at origin in XZ plane (axis = Y).
pub fn build_torus(major_r: f32, tube_r: f32, segments: u32, tube_segments: u32, mat: ResolvedMat) -> Mesh {
    let mut m = Mesh::new();
    let seg = segments.max(3) as usize;
    let tseg = tube_segments.max(3) as usize;
    let mut grid = vec![Vec3::ZERO; seg * tseg];

    for i in 0..seg {
        let u = TAU * i as f32 / seg as f32;
        let (su, cu) = u.sin_cos();
        let rad_dir = Vec3::new(cu, 0.0, -su);
        for j in 0..tseg {
            let v = TAU * j as f32 / tseg as f32;
            let (sv, cv) = v.sin_cos();
            let r = major_r + tube_r * cv;
            grid[i * tseg + j] = rad_dir * r + Vec3::new(0.0, tube_r * sv, 0.0);
        }
    }

    for i in 0..seg {
        let inx = (i + 1) % seg;
        for j in 0..tseg {
            let jnx = (j + 1) % tseg;
            let a = grid[i * tseg + j];
            let b = grid[inx * tseg + j];
            let c = grid[inx * tseg + jnx];
            let d = grid[i * tseg + jnx];
            m.add_quad(a, b, c, d, mat);
        }
    }
    m
}

#[derive(Debug, Clone)]
pub struct PrismHole {
    pub pts: Vec<Vec2>,
    pub mat: Option<ResolvedMat>,
}

/// Extrude any simple 2D polygon along Z (from -depth/2 to +depth/2) with auto-CCW,
/// ear-clipping triangulation, and optional 1-segment chamfered bevel.
pub fn build_prism(
    points_in: &[Vec2],
    depth: f32,
    bevel: f32,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    build_prism_with_holes(points_in, &[], depth, bevel, 1, mat, fc)
}

/// Extrude a 2D polygon along Z (from -depth/2 to +depth/2) with optional 2D holes
/// (supporting both strictly interior holes and boundary-touching arch/notch cutouts)
/// and optional multi-segment rounded bevels (`bseg=1..4`).
pub fn build_prism_with_holes(
    points_in: &[Vec2],
    holes_in: &[PrismHole],
    depth: f32,
    bevel: f32,
    bseg: u32,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    if points_in.len() < 3 || depth.abs() < 1e-6 {
        return m;
    }
    let mut outer_pts = dedup_ring_2d(points_in);
    if outer_pts.len() < 3 {
        return m;
    }
    if signed_area_2d(&outer_pts) < 0.0 {
        outer_pts.reverse();
    }

    let hd = depth.abs() * 0.5;
    let m_front = fc.pick(mat, &["f", "front", "t", "top"]);
    let m_back = fc.pick(mat, &["k", "back", "b", "bot", "bottom"]);
    let m_side = fc.pick(mat, &["s", "sides"]);

    // Track per-edge material on the outer boundary so boundary-touching arch cutouts adopt hole_mat
    let mut outer_edges: Vec<(Vec2, ResolvedMat, bool)> = outer_pts
        .into_iter()
        .map(|p| (p, m_side, false))
        .collect();
    let mut interior_holes: Vec<(Vec<Vec2>, ResolvedMat, bool)> = Vec::new();

    for h in holes_in {
        let mut hpts = dedup_ring_2d(&h.pts);
        if hpts.len() < 3 {
            continue;
        }
        // Orient hole CW (negative signed area)
        if signed_area_2d(&hpts) > 0.0 {
            hpts.reverse();
        }
        let h_explicit = h.mat.is_some();
        let h_mat = h.mat.unwrap_or(m_side);
        if let Some(spliced) = splice_boundary_touching_hole(&outer_edges, &hpts, h_mat, h_explicit) {
            outer_edges = spliced;
        } else {
            interior_holes.push((hpts, h_mat, h_explicit));
        }
    }

    let outer_loop: Vec<Vec2> = outer_edges.iter().map(|e| e.0).collect();
    let outer_edge_mats: Vec<(ResolvedMat, bool)> = outer_edges.iter().map(|e| (e.1, e.2)).collect();

    let b = bevel.max(0.0).min(hd * 0.48);
    let bseg = bseg.clamp(1, 4) as usize;

    // Helper to triangulate a 2D cap (outer CCW loop + CW interior holes) and emit +Z / -Z faces
    let emit_caps = |m: &mut Mesh, cap_outer: &[Vec2], cap_holes: &[Vec<Vec2>]| {
        if cap_outer.len() < 3 {
            return;
        }
        let mut combined_pts: Vec<Vec2> = Vec::new();
        let mut outer_idx: Vec<usize> = Vec::with_capacity(cap_outer.len());
        for &p in cap_outer {
            outer_idx.push(combined_pts.len());
            combined_pts.push(p);
        }
        let mut hole_idx_list: Vec<Vec<usize>> = Vec::with_capacity(cap_holes.len());
        for h in cap_holes {
            if h.len() < 3 {
                continue;
            }
            let mut hi = Vec::with_capacity(h.len());
            for &p in h {
                hi.push(combined_pts.len());
                combined_pts.push(p);
            }
            hole_idx_list.push(hi);
        }
        // Sort holes by descending max X (Eberly bridge rule)
        hole_idx_list.sort_by(|a, b| {
            let ma = a.iter().map(|&i| combined_pts[i].x).fold(f32::NEG_INFINITY, f32::max);
            let mb = b.iter().map(|&i| combined_pts[i].x).fold(f32::NEG_INFINITY, f32::max);
            mb.total_cmp(&ma)
        });
        for hi in hole_idx_list {
            if let Some(bridged) = bridge_hole_2d(&outer_idx, &hi, &combined_pts) {
                outer_idx = bridged;
            }
        }
        let tris = ear_clip_2d_indexed(&outer_idx, &combined_pts);
        for [i0, i1, i2] in tris {
            let p0 = combined_pts[i0];
            let p1 = combined_pts[i1];
            let p2 = combined_pts[i2];
            m.add_tri(
                Vec3::new(p0.x, p0.y, hd),
                Vec3::new(p1.x, p1.y, hd),
                Vec3::new(p2.x, p2.y, hd),
                m_front,
            );
            m.add_tri(
                Vec3::new(p0.x, p0.y, -hd),
                Vec3::new(p2.x, p2.y, -hd),
                Vec3::new(p1.x, p1.y, -hd),
                m_back,
            );
        }
    };

    if b <= 1e-5 {
        let hole_loops: Vec<Vec<Vec2>> = interior_holes.iter().map(|h| h.0.clone()).collect();
        emit_caps(&mut m, &outer_loop, &hole_loops);
        // Outer walls
        let n = outer_loop.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let a = Vec3::new(outer_loop[i].x, outer_loop[i].y, -hd);
            let b0 = Vec3::new(outer_loop[j].x, outer_loop[j].y, -hd);
            let c = Vec3::new(outer_loop[j].x, outer_loop[j].y, hd);
            let d = Vec3::new(outer_loop[i].x, outer_loop[i].y, hd);
            m.add_quad(a, b0, c, d, outer_edge_mats[i].0);
        }
        // Interior hole walls (CW loop -> same quad order naturally points inward into the hole!)
        for (hpts, hmat, _) in &interior_holes {
            let hn = hpts.len();
            for i in 0..hn {
                let j = (i + 1) % hn;
                let a = Vec3::new(hpts[i].x, hpts[i].y, -hd);
                let b0 = Vec3::new(hpts[j].x, hpts[j].y, -hd);
                let c = Vec3::new(hpts[j].x, hpts[j].y, hd);
                let d = Vec3::new(hpts[i].x, hpts[i].y, hd);
                m.add_quad(a, b0, c, d, *hmat);
            }
        }
        return m;
    }

    // Multi-segment quarter-circle rounded bevel (bseg=1 -> crisp chamfer; bseg=2..4 -> rounded fillet)
    let build_bevel_rings = |pts: &[Vec2], expected_sign: f32| -> (Vec<Vec<Vec2>>, Vec<f32>) {
        // Safely scale bevel down if loop is too narrow to inset without flipping orientation
        let mut b_eff = b;
        for _ in 0..5 {
            let test = inset_polygon_2d(pts, b_eff);
            if signed_area_2d(&test) * expected_sign > 1e-8 {
                break;
            }
            b_eff *= 0.5;
        }
        let mut rings = Vec::with_capacity(bseg + 1);
        let mut zs = Vec::with_capacity(bseg + 1);
        for k in 0..=bseg {
            let theta = std::f32::consts::FRAC_PI_2 * (k as f32 / bseg as f32);
            let ins = b_eff * (1.0 - theta.cos());
            let z = (hd - b) + b * theta.sin();
            rings.push(if k == 0 {
                pts.to_vec()
            } else {
                inset_polygon_2d(pts, ins)
            });
            zs.push(z);
        }
        (rings, zs)
    };

    let (outer_rings, zs) = build_bevel_rings(&outer_loop, 1.0);
    let mut hole_rings_all: Vec<(Vec<Vec<Vec2>>, ResolvedMat, bool)> = Vec::with_capacity(interior_holes.len());
    let mut cap_holes: Vec<Vec<Vec2>> = Vec::with_capacity(interior_holes.len());
    for (hpts, hmat, hexp) in &interior_holes {
        let (hrings, _) = build_bevel_rings(hpts, -1.0);
        cap_holes.push(hrings[bseg].clone());
        hole_rings_all.push((hrings, *hmat, *hexp));
    }

    // Front & back flat caps between final inset outer ring and final inset hole rings
    emit_caps(&mut m, &outer_rings[bseg], &cap_holes);

    // Outer main side band + front/back multi-segment bevel strips
    let z_inner = zs[0];
    let n = outer_loop.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let (edge_mat, is_hole_edge) = outer_edge_mats[i];
        let o0_b = Vec3::new(outer_rings[0][i].x, outer_rings[0][i].y, -z_inner);
        let o1_b = Vec3::new(outer_rings[0][j].x, outer_rings[0][j].y, -z_inner);
        let o1_f = Vec3::new(outer_rings[0][j].x, outer_rings[0][j].y, z_inner);
        let o0_f = Vec3::new(outer_rings[0][i].x, outer_rings[0][i].y, z_inner);
        m.add_quad(o0_b, o1_b, o1_f, o0_f, edge_mat);

        let f_bev_mat = if is_hole_edge { edge_mat } else { m_front };
        let b_bev_mat = if is_hole_edge { edge_mat } else { m_back };
        for k in 0..bseg {
            let r0 = &outer_rings[k];
            let r1 = &outer_rings[k + 1];
            let z0 = zs[k];
            let z1 = zs[k + 1];
            m.add_quad(
                Vec3::new(r0[i].x, r0[i].y, z0),
                Vec3::new(r0[j].x, r0[j].y, z0),
                Vec3::new(r1[j].x, r1[j].y, z1),
                Vec3::new(r1[i].x, r1[i].y, z1),
                f_bev_mat,
            );
            m.add_quad(
                Vec3::new(r1[i].x, r1[i].y, -z1),
                Vec3::new(r1[j].x, r1[j].y, -z1),
                Vec3::new(r0[j].x, r0[j].y, -z0),
                Vec3::new(r0[i].x, r0[i].y, -z0),
                b_bev_mat,
            );
        }
    }

    // Interior hole side walls + front/back multi-segment bevel strips
    for (hrings, hmat, hexp) in &hole_rings_all {
        let hn = hrings[0].len();
        let f_bev_mat = if *hexp { *hmat } else { m_front };
        let b_bev_mat = if *hexp { *hmat } else { m_back };
        for i in 0..hn {
            let j = (i + 1) % hn;
            let o0_b = Vec3::new(hrings[0][i].x, hrings[0][i].y, -z_inner);
            let o1_b = Vec3::new(hrings[0][j].x, hrings[0][j].y, -z_inner);
            let o1_f = Vec3::new(hrings[0][j].x, hrings[0][j].y, z_inner);
            let o0_f = Vec3::new(hrings[0][i].x, hrings[0][i].y, z_inner);
            m.add_quad(o0_b, o1_b, o1_f, o0_f, *hmat);

            for k in 0..bseg {
                let r0 = &hrings[k];
                let r1 = &hrings[k + 1];
                let z0 = zs[k];
                let z1 = zs[k + 1];
                m.add_quad(
                    Vec3::new(r0[i].x, r0[i].y, z0),
                    Vec3::new(r0[j].x, r0[j].y, z0),
                    Vec3::new(r1[j].x, r1[j].y, z1),
                    Vec3::new(r1[i].x, r1[i].y, z1),
                    f_bev_mat,
                );
                m.add_quad(
                    Vec3::new(r1[i].x, r1[i].y, -z1),
                    Vec3::new(r1[j].x, r1[j].y, -z1),
                    Vec3::new(r0[j].x, r0[j].y, -z0),
                    Vec3::new(r0[i].x, r0[i].y, -z0),
                    b_bev_mat,
                );
            }
        }
    }
    m
}

fn dedup_ring_2d(pts: &[Vec2]) -> Vec<Vec2> {
    let mut out: Vec<Vec2> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(&last) = out.last() {
            if (p - last).len() < 1e-5 {
                continue;
            }
        }
        out.push(p);
    }
    while out.len() >= 2 && (out[0] - *out.last().unwrap()).len() < 1e-5 {
        out.pop();
    }
    out
}

/// If a CW hole has an edge lying collinearly (in opposite direction) along an edge of the CCW outer loop
/// (e.g. an open-bottom archway or side notch), splice the hole directly into the outer boundary so the
/// cutout opens cleanly with no bottom membrane while tagging carved edges with `hole_mat`.
fn splice_boundary_touching_hole(
    outer: &[(Vec2, ResolvedMat, bool)],
    hole: &[Vec2],
    hole_mat: ResolvedMat,
    hole_explicit: bool,
) -> Option<Vec<(Vec2, ResolvedMat, bool)>> {
    let on = outer.len();
    let hn = hole.len();
    const TOL: f32 = 1e-3;
    for oi in 0..on {
        let oj = (oi + 1) % on;
        let a = outer[oi].0;
        let b = outer[oj].0;
        let ab = b - a;
        let ab_len = ab.len();
        if ab_len < 1e-5 {
            continue;
        }
        let ab_dir = ab * (1.0 / ab_len);
        for hi in 0..hn {
            let hj = (hi + 1) % hn;
            let p0 = hole[hi];
            let p1 = hole[hj];
            let d0 = (p0 - a).perp_dot(ab_dir).abs();
            let d1 = (p1 - a).perp_dot(ab_dir).abs();
            if d0 > TOL || d1 > TOL {
                continue;
            }
            let t0 = (p0 - a).dot(ab_dir) / ab_len;
            let t1 = (p1 - a).dot(ab_dir) / ab_len;
            // Hole is CW so a shared edge runs opposite to outer's CCW edge: t1 < t0, both in [0, 1]
            if t1 < t0 - 1e-4 && t1 >= -1e-3 && t0 <= 1.0 + 1e-3 {
                let mut res: Vec<(Vec2, ResolvedMat, bool)> = Vec::with_capacity(on + hn);
                let orig_mat = outer[oi].1;
                let orig_exp = outer[oi].2;
                for k in 0..=oi {
                    res.push(outer[k]);
                }
                // Walk hole starting at `hj` (at t1, closer to `a`) around to `hi` (at t0, closer to `b`)
                // Edge from `a` to `hole[hj]` keeps `orig_mat`; hole edges get `hole_mat`; edge from `hole[hi]` to `b` keeps `orig_mat`.
                for step in 0..hn {
                    let idx = (hj + step) % hn;
                    let pt = hole[idx];
                    let is_last = step + 1 == hn;
                    if step == 0 && (pt - a).len() < TOL {
                        // Replace outer[oi]'s edge mat directly with hole_mat
                        if let Some(last) = res.last_mut() {
                            last.1 = hole_mat;
                            last.2 = hole_explicit;
                        }
                        continue;
                    }
                    let (emat, eexp) = if is_last {
                        (orig_mat, orig_exp)
                    } else {
                        (hole_mat, hole_explicit)
                    };
                    if let Some(&(prev_p, _, _)) = res.last() {
                        if (pt - prev_p).len() < 1e-5 {
                            continue;
                        }
                    }
                    res.push((pt, emat, eexp));
                }
                for k in (oi + 1)..on {
                    if let Some(&(prev_p, _, _)) = res.last() {
                        if (outer[k].0 - prev_p).len() < 1e-5 {
                            if let Some(last) = res.last_mut() {
                                last.1 = outer[k].1;
                                last.2 = outer[k].2;
                            }
                            continue;
                        }
                    }
                    res.push(outer[k]);
                }
                while res.len() >= 2 && (res[0].0 - res.last().unwrap().0).len() < 1e-5 {
                    res.pop();
                }
                return Some(res);
            }
        }
    }
    None
}

fn bridge_hole_2d(outer: &[usize], hole: &[usize], pts: &[Vec2]) -> Option<Vec<usize>> {
    let mut h_idx = 0usize;
    let mut m_pt = pts[hole[0]];
    for (i, &vi) in hole.iter().enumerate().skip(1) {
        let p = pts[vi];
        if p.x > m_pt.x || ((p.x - m_pt.x).abs() < 1e-7 && p.y > m_pt.y) {
            h_idx = i;
            m_pt = p;
        }
    }
    let on = outer.len();
    let mut best_ix = f32::INFINITY;
    let mut hit_edge: Option<(usize, usize)> = None;
    let mut exact_vert: Option<usize> = None;

    for i in 0..on {
        let j = (i + 1) % on;
        let a = pts[outer[i]];
        let b = pts[outer[j]];
        if (a.y - m_pt.y).abs() < 1e-7 && a.x >= m_pt.x - 1e-7 && a.x < best_ix {
            best_ix = a.x;
            exact_vert = Some(i);
            hit_edge = Some((i, j));
        }
        let straddles = (a.y <= m_pt.y && b.y > m_pt.y) || (b.y <= m_pt.y && a.y > m_pt.y);
        if straddles {
            let dy = b.y - a.y;
            if dy.abs() > 1e-10 {
                let ix = a.x + (m_pt.y - a.y) / dy * (b.x - a.x);
                if ix >= m_pt.x - 1e-7 && ix < best_ix {
                    best_ix = ix;
                    exact_vert = None;
                    hit_edge = Some((i, j));
                }
            }
        }
    }

    let (ei, ej) = hit_edge?;
    let p_idx = if let Some(vi) = exact_vert {
        vi
    } else {
        let i_pt = Vec2::new(best_ix, m_pt.y);
        let pa = pts[outer[ei]];
        let pb = pts[outer[ej]];
        let mut cand_idx = if pa.x >= pb.x { ei } else { ej };
        let p_pt = pts[outer[cand_idx]];
        let tri_area = (i_pt - m_pt).perp_dot(p_pt - m_pt);
        let (t0, t1, t2) = if tri_area >= 0.0 {
            (m_pt, i_pt, p_pt)
        } else {
            (m_pt, p_pt, i_pt)
        };
        let mut best_slope = f32::INFINITY;
        let mut best_dist = f32::INFINITY;
        let mut found = false;
        for k in 0..on {
            if k == cand_idx {
                continue;
            }
            let r_pt = pts[outer[k]];
            if (r_pt - p_pt).len() < 1e-7 || (r_pt - m_pt).len() < 1e-7 {
                continue;
            }
            let prev_pt = pts[outer[(k + on - 1) % on]];
            let next_pt = pts[outer[(k + 1) % on]];
            if (r_pt - prev_pt).perp_dot(next_pt - r_pt) >= -1e-7 {
                continue;
            }
            if tri_area.abs() > 1e-10 && point_in_tri_2d(r_pt, t0, t1, t2) {
                let slope = (r_pt.y - m_pt.y).abs() / (r_pt.x - m_pt.x).max(1e-9);
                let dist = (r_pt - m_pt).len();
                if !found || slope < best_slope - 1e-6 || ((slope - best_slope).abs() <= 1e-6 && dist < best_dist) {
                    found = true;
                    best_slope = slope;
                    best_dist = dist;
                    cand_idx = k;
                }
            }
        }
        cand_idx
    };

    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=p_idx]);
    merged.extend_from_slice(&hole[h_idx..]);
    merged.extend_from_slice(&hole[..=h_idx]);
    merged.extend_from_slice(&outer[p_idx..]);
    Some(merged)
}

pub(crate) fn ear_clip_2d_indexed(poly: &[usize], pts: &[Vec2]) -> Vec<[usize; 3]> {
    let mut idx = poly.to_vec();
    let mut tris = Vec::new();
    let mut guard = 0usize;
    let max_iter = idx.len() * idx.len() + 32;
    while idx.len() > 3 && guard < max_iter {
        guard += 1;
        let m = idx.len();
        let mut removed_spike = false;
        for k in 0..m {
            let prev = idx[(k + m - 1) % m];
            let curr = idx[k];
            let next = idx[(k + 1) % m];
            if prev == next || curr == next {
                idx.remove(k);
                removed_spike = true;
                break;
            }
        }
        if removed_spike {
            continue;
        }
        let mut best_k: Option<usize> = None;
        let mut best_q = -1.0f32;
        for k in 0..m {
            let i0 = idx[(k + m - 1) % m];
            let i1 = idx[k];
            let i2 = idx[(k + 1) % m];
            let (a, b, c) = (pts[i0], pts[i1], pts[i2]);
            let area2 = (b - a).perp_dot(c - a);
            if area2 <= 1e-8 {
                continue;
            }
            let mut any_inside = false;
            for &other in &idx {
                if other == i0 || other == i1 || other == i2 {
                    continue;
                }
                let po = pts[other];
                if (po - a).len() < 1e-6 || (po - b).len() < 1e-6 || (po - c).len() < 1e-6 {
                    continue;
                }
                if point_in_tri_2d(po, a, b, c) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                let d0 = b - a;
                let d1 = c - b;
                let d2 = a - c;
                let denom = d0.dot(d0) + d1.dot(d1) + d2.dot(d2);
                let q = area2 / denom.max(1e-12);
                if q > best_q {
                    best_q = q;
                    best_k = Some(k);
                }
            }
        }
        if let Some(k) = best_k {
            let i0 = idx[(k + m - 1) % m];
            let i1 = idx[k];
            let i2 = idx[(k + 1) % m];
            tris.push([i0, i1, i2]);
            idx.remove(k);
        } else {
            let mut removed_col = false;
            for k in 0..m {
                let i0 = idx[(k + m - 1) % m];
                let i1 = idx[k];
                let i2 = idx[(k + 1) % m];
                let (a, b, c) = (pts[i0], pts[i1], pts[i2]);
                if (b - a).perp_dot(c - a).abs() <= 1e-7 && (b - a).dot(c - b) >= -1e-7 {
                    idx.remove(k);
                    removed_col = true;
                    break;
                }
            }
            if !removed_col {
                break;
            }
        }
    }
    if idx.len() == 3 {
        let (a, b, c) = (pts[idx[0]], pts[idx[1]], pts[idx[2]]);
        if (b - a).perp_dot(c - a) > 1e-8 {
            tris.push([idx[0], idx[1], idx[2]]);
        }
    }
    tris
}

fn signed_area_2d(pts: &[Vec2]) -> f32 {
    let mut a = 0.0f32;
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        a += pts[i].perp_dot(pts[j]);
    }
    0.5 * a
}

fn inset_polygon_2d(pts: &[Vec2], amount: f32) -> Vec<Vec2> {
    let n = pts.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let e0 = (curr - prev).normalized();
        let e1 = (next - curr).normalized();
        // Inward normal for CCW polygon is (-ey, ex)
        let n0 = Vec2::new(-e0.y, e0.x);
        let n1 = Vec2::new(-e1.y, e1.x);
        let bis = n0 + n1;
        let bl = bis.len();
        if bl < 1e-5 {
            out.push(curr + n0 * amount);
        } else {
            let bn = bis * (1.0 / bl);
            let denom = bn.dot(n0).max(0.35); // clamp sharp miter
            out.push(curr + bn * (amount / denom));
        }
    }
    out
}

fn point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c0 = (b - a).perp_dot(p - a);
    let c1 = (c - b).perp_dot(p - b);
    let c2 = (a - c).perp_dot(p - c);
    c0 >= -1e-6 && c1 >= -1e-6 && c2 >= -1e-6
}

fn ear_clip_2d(pts: &[Vec2]) -> Vec<[usize; 3]> {
    let idx: Vec<usize> = (0..pts.len()).collect();
    ear_clip_2d_indexed(&idx, pts)
}

/// Sweep an arbitrary 2D cross-section polygon (closed or open) along a 3D station curve
/// using Rotation-Minimizing (Bishop) frames, optional per-station scale/twist, and ear-clipped caps.
pub fn build_sweep(
    profile_in: &[Vec2],
    stations: &[crate::mesh::curves::CurveStation],
    closed_profile: bool,
    capped: bool,
    double_sided: bool,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    if profile_in.len() < 2 || stations.len() < 2 {
        return m;
    }
    let mut prof = if closed_profile {
        let mut p = dedup_ring_2d(profile_in);
        if p.len() < 3 {
            return m;
        }
        if signed_area_2d(&p) < 0.0 {
            p.reverse();
        }
        p
    } else {
        profile_in.to_vec()
    };
    let pn = prof.len();
    let n = stations.len();
    let m_side = fc.pick(mat, &["s", "sides"]);
    let m_front = fc.pick(mat, &["f", "front", "t", "top"]);
    let m_back = fc.pick(mat, &["k", "back", "b", "bot", "bottom"]);

    // Smooth path tangents
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            stations[1].pos - stations[0].pos
        } else if i == n - 1 {
            stations[n - 1].pos - stations[n - 2].pos
        } else {
            stations[i + 1].pos - stations[i - 1].pos
        };
        let tn = t.normalized();
        tangents.push(if tn.len_sq() > 0.5 { tn } else { Vec3::Z });
    }

    // World-aligned initial frame (right × up = tangent)
    let t0 = tangents[0];
    let mut right = if t0.dot(Vec3::X).abs() < 0.92 {
        let up_tmp = t0.cross(Vec3::X).normalized();
        up_tmp.cross(t0).normalized()
    } else {
        let up_tmp = t0.cross(Vec3::Z).normalized();
        up_tmp.cross(t0).normalized()
    };
    let mut up = t0.cross(right).normalized();
    if right.cross(up).dot(t0) < 0.0 {
        up = -up;
    }

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n);
    for i in 0..n {
        let ti = tangents[i];
        if i > 0 {
            let t_prev = tangents[i - 1];
            let axis = t_prev.cross(ti);
            let sin_a = axis.len();
            if sin_a > 1e-6 {
                let k = axis / sin_a;
                let cos_a = t_prev.dot(ti).clamp(-1.0, 1.0);
                let ang = sin_a.atan2(cos_a);
                right = rodrigues(right, k, ang).normalized();
            }
            right = (right - ti * right.dot(ti)).normalized();
            up = ti.cross(right).normalized();
            if right.cross(up).dot(ti) < 0.0 {
                up = -up;
            }
        }
        let st = stations[i];
        let (stw, ctw) = st.twist_deg.to_radians().sin_cos();
        let r_ax = right * ctw + up * stw;
        let u_ax = -right * stw + up * ctw;
        let mut ring = Vec::with_capacity(pn);
        for &p in &prof {
            ring.push(st.pos + r_ax * (p.x * st.sx) + u_ax * (p.y * st.sy));
        }
        rings.push(ring);
    }

    let seg_cnt = if closed_profile { pn } else { pn - 1 };
    for i in 0..(n - 1) {
        for s in 0..seg_cnt {
            let sn = (s + 1) % pn;
            let a = rings[i][s];
            let b = rings[i][sn];
            let c = rings[i + 1][sn];
            let d = rings[i + 1][s];
            m.add_quad(a, b, c, d, m_side);
            if !closed_profile && double_sided {
                let fn_v = (b - a).cross(c - a).normalized();
                let off = fn_v * -0.001;
                m.add_quad(b + off, a + off, d + off, c + off, m_back);
            }
        }
    }

    if capped && closed_profile {
        let cap_tris = ear_clip_2d(&prof);
        let st0 = stations[0];
        if st0.sx.abs() > 1e-5 && st0.sy.abs() > 1e-5 {
            for [i0, i1, i2] in &cap_tris {
                // Start cap normal along -tangent
                m.add_tri(rings[0][*i0], rings[0][*i2], rings[0][*i1], m_back);
            }
        }
        let st_last = stations[n - 1];
        if st_last.sx.abs() > 1e-5 && st_last.sy.abs() > 1e-5 {
            for [i0, i1, i2] in &cap_tris {
                // End cap normal along +tangent
                m.add_tri(rings[n - 1][*i0], rings[n - 1][*i1], rings[n - 1][*i2], m_front);
            }
        }
    }
    let _ = &mut prof;
    m
}

#[derive(Debug, Clone)]
pub struct SkinBand {
    pub strip_start: usize,
    pub strip_end: usize,
    pub ring_start: Option<usize>,
    pub ring_end: Option<usize>,
    pub mat: ResolvedMat,
}

fn resample_ring_3d(pts: &[Vec3], target_n: usize, closed: bool) -> Vec<Vec3> {
    if pts.len() == target_n || pts.len() < 2 || target_n < 2 {
        return pts.to_vec();
    }
    let mut work = pts.to_vec();
    if closed {
        work.push(pts[0]);
    }
    let arcs = crate::mesh::curves::cumulative_arc_lengths(&work);
    let total = arcs.last().copied().unwrap_or(0.0);
    if total < 1e-6 {
        return vec![pts[0]; target_n];
    }
    let mut out = Vec::with_capacity(target_n);
    for i in 0..target_n {
        let u = if closed {
            i as f32 / target_n as f32
        } else {
            i as f32 / (target_n - 1) as f32
        };
        let target = u * total;
        let mut seg = 0usize;
        while seg + 1 < work.len() - 1 && arcs[seg + 1] < target {
            seg += 1;
        }
        let d0 = arcs[seg];
        let d1 = arcs[seg + 1];
        let frac = if (d1 - d0).abs() > 1e-6 {
            ((target - d0) / (d1 - d0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(work[seg].lerp(work[seg + 1], frac));
    }
    out
}

/// Multi-station polygon loft (`skin ... end`) connecting arbitrary 3D cross-section rings
/// with automatic ring resampling, outward-winding verification, per-band material assignment,
/// and optional ear-clipped end caps (supporting both full closed rings and `m=x` half-profiles).
pub fn build_skin(
    rings_in: &[Vec<Vec3>],
    closed_ring: bool,
    mirror_x_half: bool,
    capped: bool,
    bands: &[SkinBand],
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    if rings_in.len() < 2 {
        return m;
    }
    let target_n = rings_in.iter().map(|r| r.len()).max().unwrap_or(0);
    if target_n < 2 {
        return m;
    }
    let rings: Vec<Vec<Vec3>> = rings_in
        .iter()
        .map(|r| resample_ring_3d(r, target_n, closed_ring))
        .collect();
    let rn = rings.len();
    let strip_cnt = if closed_ring { target_n } else { target_n - 1 };

    let m_side = fc.pick(mat, &["s", "sides"]);
    let m_front = fc.pick(mat, &["f", "front", "t", "top"]);
    let m_back = fc.pick(mat, &["k", "back", "b", "bot", "bottom"]);

    // Compute interior reference centroid for automatic outward-winding orientation
    let mut center = Vec3::ZERO;
    let mut cnt = 0usize;
    for ring in &rings {
        for &p in ring {
            center = center + p;
            cnt += 1;
        }
    }
    if cnt > 0 {
        center = center / (cnt as f32);
    }
    if mirror_x_half {
        center.x = 0.0;
    }

    let mut orient_score = 0.0f32;
    for r in 0..(rn - 1) {
        for s in 0..strip_cnt {
            let sn = (s + 1) % target_n;
            let a = rings[r][s];
            let b = rings[r][sn];
            let c = rings[r + 1][sn];
            let d = rings[r + 1][s];
            let qc = (a + b + c + d) * 0.25;
            let qn = (b - a).cross(c - a) + (c - a).cross(d - a);
            orient_score += (qc - center).dot(qn);
        }
    }
    let flip = orient_score < 0.0;

    let pick_strip_mat = |ring_i: usize, strip_i: usize| -> ResolvedMat {
        let mut chosen = m_side;
        for b in bands {
            if strip_i >= b.strip_start && strip_i < b.strip_end {
                let r_ok = match (b.ring_start, b.ring_end) {
                    (Some(rs), Some(re)) => ring_i >= rs && ring_i < re,
                    (Some(rs), None) => ring_i >= rs,
                    _ => true,
                };
                if r_ok {
                    chosen = b.mat;
                }
            }
        }
        chosen
    };

    for r in 0..(rn - 1) {
        for s in 0..strip_cnt {
            let sn = (s + 1) % target_n;
            let a = rings[r][s];
            let b = rings[r][sn];
            let c = rings[r + 1][sn];
            let d = rings[r + 1][s];
            let sm = pick_strip_mat(r, s);
            if flip {
                m.add_quad(a, d, c, b, sm);
            } else {
                m.add_quad(a, b, c, d, sm);
            }
        }
    }

    if capped && target_n >= 3 {
        let ring_center = |ring: &[Vec3]| -> Vec3 {
            let mut c = Vec3::ZERO;
            for &p in ring {
                c = c + p;
            }
            c / (ring.len() as f32)
        };
        let c_first = ring_center(&rings[0]);
        let c_last = ring_center(&rings[rn - 1]);
        let loft_dir = (c_last - c_first).normalized();
        let loft_dir = if loft_dir.len_sq() > 0.5 { loft_dir } else { Vec3::Z };

        let emit_cap = |m: &mut Mesh, ring: &[Vec3], want_dir: Vec3, cap_mat: ResolvedMat| {
            let mut clean: Vec<Vec3> = Vec::with_capacity(ring.len());
            for &p in ring {
                if let Some(&last) = clean.last() {
                    if (p - last).len() < 1e-5 {
                        continue;
                    }
                }
                clean.push(p);
            }
            while clean.len() >= 2 && (clean[0] - *clean.last().unwrap()).len() < 1e-5 {
                clean.pop();
            }
            if clean.len() < 3 {
                return;
            }
            let origin = clean[0];
            let ref_v = if want_dir.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
            let u_ax = ref_v.cross(want_dir).normalized();
            let v_ax = want_dir.cross(u_ax).normalized();
            let mut pts2d: Vec<Vec2> = clean
                .iter()
                .map(|&p| {
                    let r = p - origin;
                    Vec2::new(r.dot(u_ax), r.dot(v_ax))
                })
                .collect();
            let mut verts = clean;
            if signed_area_2d(&pts2d) < 0.0 {
                pts2d.reverse();
                verts.reverse();
            }
            let tris = ear_clip_2d(&pts2d);
            for [i0, i1, i2] in tris {
                let a = verts[i0];
                let mut b = verts[i1];
                let mut c = verts[i2];
                if (b - a).cross(c - a).dot(want_dir) < 0.0 {
                    std::mem::swap(&mut b, &mut c);
                }
                m.add_tri(a, b, c, cap_mat);
            }
        };

        emit_cap(&mut m, &rings[0], -loft_dir, m_back);
        emit_cap(&mut m, &rings[rn - 1], loft_dir, m_front);
    }

    m
}

/// Revolve a 2D `(radius, y)` profile around Y. Auto-orders bottom-to-top for outward CCW winding.
pub fn build_lathe(
    profile_in: &[(f32, f32)],
    segments: u32,
    capped: bool,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    if profile_in.len() < 2 {
        return m;
    }
    let mut prof = profile_in.to_vec();
    if prof.first().unwrap().1 > prof.last().unwrap().1 {
        prof.reverse();
    }
    let seg = segments.max(3) as usize;
    let m_top = fc.pick(mat, &["t", "top"]);
    let m_bot = fc.pick(mat, &["b", "bot", "bottom"]);
    let m_side = fc.pick(mat, &["s", "sides"]);

    let pt = |r: f32, y: f32, i: usize| -> Vec3 {
        let a = TAU * (i as f32) / (seg as f32);
        Vec3::new(r * a.cos(), y, -r * a.sin())
    };

    for w in prof.windows(2) {
        let (r0, y0) = (w[0].0.max(0.0), w[0].1);
        let (r1, y1) = (w[1].0.max(0.0), w[1].1);
        if (r0 - r1).abs() < 1e-6 && (y0 - y1).abs() < 1e-6 {
            continue;
        }
        for i in 0..seg {
            let j = (i + 1) % seg;
            if r0 < 1e-5 && r1 >= 1e-5 {
                let p0 = Vec3::new(0.0, y0, 0.0);
                m.add_tri(p0, pt(r1, y1, j), pt(r1, y1, i), m_side);
            } else if r1 < 1e-5 && r0 >= 1e-5 {
                let p1 = Vec3::new(0.0, y1, 0.0);
                m.add_tri(pt(r0, y0, i), pt(r0, y0, j), p1, m_side);
            } else if r0 >= 1e-5 && r1 >= 1e-5 {
                m.add_quad(
                    pt(r0, y0, i),
                    pt(r0, y0, j),
                    pt(r1, y1, j),
                    pt(r1, y1, i),
                    m_side,
                );
            }
        }
    }

    if capped {
        let (rb, yb) = prof[0];
        if rb > 1e-5 {
            let c = Vec3::new(0.0, yb, 0.0);
            for i in 0..seg {
                let j = (i + 1) % seg;
                m.add_tri(c, pt(rb, yb, j), pt(rb, yb, i), m_bot);
            }
        }
        let (rt, yt) = *prof.last().unwrap();
        if rt > 1e-5 {
            let c = Vec3::new(0.0, yt, 0.0);
            for i in 0..seg {
                let j = (i + 1) % seg;
                m.add_tri(c, pt(rt, yt, i), pt(rt, yt, j), m_top);
            }
        }
    }
    m
}

/// Sweep circular cross-sections along a 3D polyline using parallel-transport (Bishop) frames.
/// When 2 radii `[r0, r1]` are supplied for >2 points, interpolates smoothly by arc length from `r0` to `r1`.
pub fn build_tube(
    points: &[Vec3],
    radii: &[f32],
    segments: u32,
    capped: bool,
    mat: ResolvedMat,
) -> Mesh {
    if points.len() < 2 {
        return Mesh::new();
    }
    let interp_two = radii.len() == 2 && points.len() > 2;
    let arcs = if interp_two {
        crate::mesh::curves::cumulative_arc_lengths(points)
    } else {
        Vec::new()
    };
    let total_arc = arcs.last().copied().unwrap_or(1.0).max(1e-6);

    let sections: Vec<LoftSection> = points
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let r = if interp_two {
                let u = (arcs[i] / total_arc).clamp(0.0, 1.0);
                radii[0] + (radii[1] - radii[0]) * u
            } else {
                radii.get(i).copied().unwrap_or_else(|| *radii.last().unwrap_or(&0.1))
            };
            LoftSection {
                pos: p,
                rx: r,
                ry: r,
                twist_deg: 0.0,
                mat: Some(mat),
            }
        })
        .collect();
    build_loft(&sections, segments, 0.0, capped, mat)
}

#[derive(Debug, Clone, Copy)]
pub struct LoftSection {
    pub pos: Vec3,
    pub rx: f32,
    pub ry: f32,
    pub twist_deg: f32,
    pub mat: Option<ResolvedMat>,
}

/// Sweep elliptical cross-sections along a 3D spine with world-aligned initial frame,
/// parallel transport, optional twist, zero-radius tips, and sticky per-section colors.
pub fn build_loft(
    sections: &[LoftSection],
    segments: u32,
    phase_deg: f32,
    capped: bool,
    default_mat: ResolvedMat,
) -> Mesh {
    let mut m = Mesh::new();
    if sections.len() < 2 {
        return m;
    }
    let seg = segments.max(3) as usize;
    let n = sections.len();

    // Compute smooth tangents along spine
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            sections[1].pos - sections[0].pos
        } else if i == n - 1 {
            sections[n - 1].pos - sections[n - 2].pos
        } else {
            sections[i + 1].pos - sections[i - 1].pos
        };
        let tn = t.normalized();
        tangents.push(if tn.len_sq() > 0.5 { tn } else { Vec3::Y });
    }

    // World-aligned initial frame: try X as right axis so width aligns with +X
    let t0 = tangents[0];
    let mut right = if t0.dot(Vec3::X).abs() < 0.92 {
        let up_tmp = t0.cross(Vec3::X).normalized();
        up_tmp.cross(t0).normalized()
    } else {
        let up_tmp = t0.cross(Vec3::Z).normalized();
        up_tmp.cross(t0).normalized()
    };
    let mut up = t0.cross(right).normalized();

    // Ensure (right, up, tangent) is right-handed: right × up == tangent
    if right.cross(up).dot(t0) < 0.0 {
        up = -up;
    }

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n);
    let phase = phase_deg.to_radians();

    for i in 0..n {
        let ti = tangents[i];
        if i > 0 {
            // Parallel transport (Bishop frame) from tangents[i-1] to ti
            let t_prev = tangents[i - 1];
            let axis = t_prev.cross(ti);
            let sin_a = axis.len();
            if sin_a > 1e-6 {
                let k = axis / sin_a;
                let cos_a = t_prev.dot(ti).clamp(-1.0, 1.0);
                let ang = sin_a.atan2(cos_a);
                right = rodrigues(right, k, ang).normalized();
            }
            // Re-orthogonalize
            right = (right - ti * right.dot(ti)).normalized();
            up = ti.cross(right).normalized();
            if right.cross(up).dot(ti) < 0.0 {
                up = -up;
            }
        }

        let sec = sections[i];
        let tw = sec.twist_deg.to_radians();
        let (st, ct) = tw.sin_cos();
        let r_axis = right * ct + up * st;
        let u_axis = -right * st + up * ct;

        let mut ring = Vec::with_capacity(seg);
        for s in 0..seg {
            let a = phase + TAU * (s as f32) / (seg as f32);
            let p = sec.pos + r_axis * (sec.rx * a.cos()) + u_axis * (sec.ry * a.sin());
            ring.push(p);
        }
        rings.push(ring);
    }

    let mut cur_mat = sections[0].mat.unwrap_or(default_mat);
    for i in 0..(n - 1) {
        if let Some(sm) = sections[i].mat {
            cur_mat = sm;
        }
        let r0_zero = sections[i].rx.abs() < 1e-5 && sections[i].ry.abs() < 1e-5;
        let r1_zero = sections[i + 1].rx.abs() < 1e-5 && sections[i + 1].ry.abs() < 1e-5;
        for s in 0..seg {
            let sn = (s + 1) % seg;
            // Ring goes CCW around +tangent: (r_i[s], r_i[sn], r_{i+1}[sn], r_{i+1}[s])?
            // Check: along ring s->sn is +up at a=0 (r_axis = +right). Along spine i->i+1 is +tangent.
            // Outward normal at a=0 is +right. We need (b-a) × (d-a) = +right.
            // tangent × up = -right! up × tangent = +right!
            // So (r_i[s], r_i[sn], r_{i+1}[sn], r_{i+1}[s]) has (b-a)=+up, (d-a)=+tangent => (+up) × (+tangent) = +right! OUTWARD!
            if r0_zero && !r1_zero {
                m.add_tri(sections[i].pos, rings[i + 1][sn], rings[i + 1][s], cur_mat);
            } else if r1_zero && !r0_zero {
                m.add_tri(rings[i][s], rings[i][sn], sections[i + 1].pos, cur_mat);
            } else if !r0_zero && !r1_zero {
                m.add_quad(
                    rings[i][s],
                    rings[i][sn],
                    rings[i + 1][sn],
                    rings[i + 1][s],
                    cur_mat,
                );
            }
        }
    }

    if capped {
        let start_mat = sections[0].mat.unwrap_or(default_mat);
        if sections[0].rx.abs() > 1e-5 || sections[0].ry.abs() > 1e-5 {
            for s in 0..seg {
                let sn = (s + 1) % seg;
                // Cap normal should point along -tangent
                m.add_tri(sections[0].pos, rings[0][sn], rings[0][s], start_mat);
            }
        }
        let end_mat = sections[n - 1].mat.unwrap_or(cur_mat);
        if sections[n - 1].rx.abs() > 1e-5 || sections[n - 1].ry.abs() > 1e-5 {
            for s in 0..seg {
                let sn = (s + 1) % seg;
                // Cap normal should point along +tangent
                m.add_tri(sections[n - 1].pos, rings[n - 1][s], rings[n - 1][sn], end_mat);
            }
        }
    }
    m
}

fn rodrigues(v: Vec3, k: Vec3, theta: f32) -> Vec3 {
    let (s, c) = theta.sin_cos();
    v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c))
}

/// Subdivided XZ terrain/cargo plane with seeded height jitter, optional smooth dome mound,
/// edge pinning, randomized quad diagonals, multi-color ramp, and optional watertight skirt thickness.
#[allow(clippy::too_many_arguments)]
pub fn build_noisy_plane(
    size_xz: Vec2,
    sub_x: u32,
    sub_z: u32,
    jitter: f32,
    mound: f32,
    edge_pin: bool,
    thickness: f32,
    seed: u64,
    mat: ResolvedMat,
    variants: &[ResolvedMat],
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    let nx = sub_x.max(1) as usize;
    let nz = sub_z.max(1) as usize;
    let hx = size_xz.x.abs() * 0.5;
    let hz = size_xz.y.abs() * 0.5;
    if hx < 1e-6 || hz < 1e-6 {
        return m;
    }

    let mut rng = Rng::new(seed);
    let mut grid = vec![Vec3::ZERO; (nx + 1) * (nz + 1)];

    for iz in 0..=nz {
        let vz = iz as f32 / nz as f32;
        let z = -hz + vz * (2.0 * hz);
        for ix in 0..=nx {
            let ux = ix as f32 / nx as f32;
            let x = -hx + ux * (2.0 * hx);
            let on_edge = ix == 0 || ix == nx || iz == 0 || iz == nz;
            let falloff = (std::f32::consts::PI * ux).sin() * (std::f32::consts::PI * vz).sin();
            let mut y = mound * falloff;
            if !edge_pin || !on_edge {
                let w = if edge_pin { falloff.sqrt() } else { 1.0 };
                y += rng.signed_f32() * jitter * w;
            }
            grid[iz * (nx + 1) + ix] = Vec3::new(x, y, z);
        }
    }

    let pick_top = |rng: &mut Rng| -> ResolvedMat {
        if !variants.is_empty() {
            variants[rng.usize(variants.len())]
        } else {
            fc.pick(mat, &["t", "top"])
        }
    };

    for iz in 0..nz {
        for ix in 0..nx {
            // Grid indices: p00=(-x,-z), p10=(+x,-z), p11=(+x,+z), p01=(-x,+z)
            // For +Y outward normal: (p01 - p00) = +Z, (p10 - p00) = +X; (+Z) × (+X) = +Y!
            let p00 = grid[iz * (nx + 1) + ix];
            let p10 = grid[iz * (nx + 1) + (ix + 1)];
            let p11 = grid[(iz + 1) * (nx + 1) + (ix + 1)];
            let p01 = grid[(iz + 1) * (nx + 1) + ix];
            let m0 = pick_top(&mut rng);
            let m1 = pick_top(&mut rng);
            if (rng.next_u64() & 1) == 0 {
                m.add_tri(p00, p01, p11, m0);
                m.add_tri(p00, p11, p10, m1);
            } else {
                m.add_tri(p00, p01, p10, m0);
                m.add_tri(p10, p01, p11, m1);
            }
        }
    }

    if thickness > 1e-5 {
        let y_bot = -thickness;
        let m_side = fc.pick(mat, &["s", "sides"]);
        let m_bot = fc.pick(mat, &["b", "bot", "bottom"]);
        // Front (+Z) edge
        for ix in 0..nx {
            let t0 = grid[nz * (nx + 1) + ix];
            let t1 = grid[nz * (nx + 1) + ix + 1];
            let b0 = Vec3::new(t0.x, y_bot, t0.z);
            let b1 = Vec3::new(t1.x, y_bot, t1.z);
            m.add_quad(b0, b1, t1, t0, m_side);
        }
        // Back (-Z) edge
        for ix in 0..nx {
            let t0 = grid[ix];
            let t1 = grid[ix + 1];
            let b0 = Vec3::new(t0.x, y_bot, t0.z);
            let b1 = Vec3::new(t1.x, y_bot, t1.z);
            m.add_quad(b1, b0, t0, t1, m_side);
        }
        // Right (+X) edge
        for iz in 0..nz {
            let t0 = grid[(iz + 1) * (nx + 1) + nx];
            let t1 = grid[iz * (nx + 1) + nx];
            let b0 = Vec3::new(t0.x, y_bot, t0.z);
            let b1 = Vec3::new(t1.x, y_bot, t1.z);
            m.add_quad(b0, b1, t1, t0, m_side);
        }
        // Left (-X) edge
        for iz in 0..nz {
            let t0 = grid[iz * (nx + 1)];
            let t1 = grid[(iz + 1) * (nx + 1)];
            let b0 = Vec3::new(t0.x, y_bot, t0.z);
            let b1 = Vec3::new(t1.x, y_bot, t1.z);
            m.add_quad(b0, b1, t1, t0, m_side);
        }
        // Flat bottom closing slab (-Y outward)
        let c00 = Vec3::new(-hx, y_bot, -hz);
        let c10 = Vec3::new(hx, y_bot, -hz);
        let c11 = Vec3::new(hx, y_bot, hz);
        let c01 = Vec3::new(-hx, y_bot, hz);
        m.add_quad(c00, c10, c11, c01, m_bot);
    }

    m
}

/// Tapered curved ribbon / foliage blade rising along +Y from `y=0..h`, curving toward +Z by `curve`.
/// When `double_sided` is true, emits front and reversed back faces separated by `±offset` along the
/// local blade normal to satisfy backface culling with zero Z-fighting.
pub fn build_ribbon(
    w0: f32,
    w1: f32,
    height: f32,
    curve: f32,
    segments: u32,
    double_sided: bool,
    offset: f32,
    mat: ResolvedMat,
    fc: &FaceMats,
) -> Mesh {
    let mut m = Mesh::new();
    let seg = segments.max(1) as usize;
    let h = height.abs();
    let hw0 = w0.abs() * 0.5;
    let hw1 = w1.abs() * 0.5;
    if h < 1e-6 || (hw0 < 1e-6 && hw1 < 1e-6) {
        return m;
    }
    let m_front = fc.pick(mat, &["f", "front", "t", "top"]);
    let m_back = fc.pick(mat, &["k", "back", "b", "bot", "bottom"]);
    let off = if double_sided { offset.abs().max(1e-4) } else { 0.0 };

    // Spine along Y in [0, h] with quadratic forward droop z(u) = curve * u^2
    let mut left_f = Vec::with_capacity(seg + 1);
    let mut right_f = Vec::with_capacity(seg + 1);
    let mut left_b = Vec::with_capacity(seg + 1);
    let mut right_b = Vec::with_capacity(seg + 1);
    let mut half_w = Vec::with_capacity(seg + 1);

    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let y = h * u;
        let z = curve * u * u;
        let hw = hw0 + (hw1 - hw0) * u;
        // Tangent along spine is (0, h, 2*curve*u); front normal (right=+X, up=tangent) = tangent × X = (0, 2*curve*u, -h)?
        // Wait: at u=0 (flat vertical ribbon), front face faces +Z: (right - left) = +X, (top - bot) = +Y => X × Y = +Z!
        // So normal = X × tangent = (0, -dz/du, dy/du) = (0, -2*curve*u, h) normalized!
        let n = Vec3::new(0.0, -2.0 * curve * u, h).normalized();
        let shift_f = n * off;
        let shift_b = -shift_f;
        left_f.push(Vec3::new(-hw, y, z) + shift_f);
        right_f.push(Vec3::new(hw, y, z) + shift_f);
        left_b.push(Vec3::new(-hw, y, z) + shift_b);
        right_b.push(Vec3::new(hw, y, z) + shift_b);
        half_w.push(hw);
    }

    for i in 0..seg {
        let w_bot = half_w[i];
        let w_top = half_w[i + 1];
        if w_top < 1e-5 && w_bot >= 1e-5 {
            // Pointed tip triangle
            let tip_f = (left_f[i + 1] + right_f[i + 1]) * 0.5;
            m.add_tri(left_f[i], right_f[i], tip_f, m_front);
            if double_sided {
                let tip_b = (left_b[i + 1] + right_b[i + 1]) * 0.5;
                m.add_tri(right_b[i], left_b[i], tip_b, m_back);
            }
        } else if w_bot < 1e-5 && w_top >= 1e-5 {
            let tip_f = (left_f[i] + right_f[i]) * 0.5;
            m.add_tri(tip_f, right_f[i + 1], left_f[i + 1], m_front);
            if double_sided {
                let tip_b = (left_b[i] + right_b[i]) * 0.5;
                m.add_tri(tip_b, left_b[i + 1], right_b[i + 1], m_back);
            }
        } else if w_bot >= 1e-5 && w_top >= 1e-5 {
            m.add_quad(left_f[i], right_f[i], right_f[i + 1], left_f[i + 1], m_front);
            if double_sided {
                m.add_quad(right_b[i], left_b[i], left_b[i + 1], right_b[i + 1], m_back);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_mat() -> ResolvedMat {
        ResolvedMat {
            uv: Vec2::new(0.5, 0.5),
            is_translucent: false,
            swatch_id: None,
        }
    }

    /// Every triangle of a closed convex solid must satisfy dot(tri_centroid - interior, normal) > 0.
    fn assert_outward_convex(mesh: &Mesh, name: &str) {
        assert!(!mesh.tris.is_empty(), "{name} has no triangles");
        let mut interior = Vec3::ZERO;
        for t in &mesh.tris {
            interior = interior + (t.a + t.b + t.c) * (1.0 / 3.0);
        }
        interior = interior / (mesh.tris.len() as f32);
        for (i, t) in mesh.tris.iter().enumerate() {
            let c = (t.a + t.b + t.c) * (1.0 / 3.0);
            assert!(
                (c - interior).dot(t.face_normal) > 0.0,
                "{name} tri {i} inverted! centroid={c:?} interior={interior:?} normal={:?}",
                t.face_normal
            );
        }
    }

    #[test]
    fn primitive_winding_checks() {
        let mat = dummy_mat();
        let fc = FaceMats::default();
        assert_outward_convex(&build_box(Vec3::ONE, Vec2::new(1.0, 1.0), Vec2::ZERO, 0.0, mat, &fc), "box");
        assert_outward_convex(&build_box(Vec3::ONE, Vec2::new(1.0, 1.0), Vec2::ZERO, 0.12, mat, &fc), "bevel_box");
        assert_outward_convex(&build_cylinder(0.5, 0.4, 1.0, 12, true, 0.05, mat, &fc), "bevel_cyl");
        assert_outward_convex(&build_cylinder(0.5, 0.0, 1.0, 12, true, 0.0, mat, &fc), "cone");
        assert_outward_convex(&build_capsule(0.25, 0.2, 1.0, 10, 4, mat), "capsule");
        assert_outward_convex(&build_wedge(Vec3::ONE, mat, &fc), "wedge");
        assert_outward_convex(&build_pyramid(Vec3::ONE, 4, Vec2::ZERO, mat, &fc), "pyramid4");
        assert_outward_convex(&build_pyramid(Vec3::ONE, 6, Vec2::ZERO, mat, &fc), "pyramid6");
        assert_outward_convex(&build_icosphere(1.0, 2, 0.15, 42, mat, &[]), "icosphere");
        let sq = vec![Vec2::new(-1.0, -1.0), Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0)];
        assert_outward_convex(&build_prism(&sq, 1.0, 0.1, mat, &fc), "bevel_prism");
        let loft = vec![
            LoftSection { pos: Vec3::new(0.0, -1.0, 0.0), rx: 0.4, ry: 0.3, twist_deg: 0.0, mat: None },
            LoftSection { pos: Vec3::new(0.0, 0.0, 0.0), rx: 0.6, ry: 0.5, twist_deg: 10.0, mat: None },
            LoftSection { pos: Vec3::new(0.0, 1.0, 0.0), rx: 0.3, ry: 0.25, twist_deg: 20.0, mat: None },
        ];
        assert_outward_convex(&build_loft(&loft, 10, 0.0, true, mat), "loft");
    }
}
