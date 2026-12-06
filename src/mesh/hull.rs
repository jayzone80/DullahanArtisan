/// Zero-dependency 3D incremental Convex Hull (outward CCW, watertight)
/// with coplanar face merging and optional uniform convex-polyhedron chamfer beveling (`bev=`).

use std::collections::{HashMap, HashSet};

use crate::common::math::{Vec2, Vec3};
use crate::mesh::csg::simplify_coplanar_mesh;
use crate::mesh::geom::Mesh;
use crate::mesh::palette::ResolvedMat;

#[derive(Clone, Copy)]
struct HullFace {
    v: [usize; 3],
    n: Vec3,
    d: f32,
}

impl HullFace {
    fn from_verts(pts: &[Vec3], a: usize, b: usize, c: usize, interior: Vec3) -> Option<Self> {
        let pa = pts[a];
        let pb = pts[b];
        let pc = pts[c];
        let mut cr = (pb - pa).cross(pc - pa);
        let len = cr.len();
        if len < 1e-10 {
            return None;
        }
        let mut v = [a, b, c];
        if cr.dot(pa - interior) < 0.0 {
            v.swap(1, 2);
            cr = -cr;
        }
        let n = cr / len;
        Some(Self { v, n, d: n.dot(pa) })
    }
}

/// Build a watertight, outward-CCW 3D convex hull around `points_in`,
/// with optional chamfer `bevel > 0`.
pub fn build_convex_hull(points_in: &[Vec3], bevel: f32, mat: ResolvedMat) -> Mesh {
    // 1. Deduplicate points within 1e-5
    let mut pts: Vec<Vec3> = Vec::with_capacity(points_in.len());
    for &p in points_in {
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            continue;
        }
        if !pts.iter().any(|&q| (q - p).len_sq() < 1e-10) {
            pts.push(p);
        }
    }
    if pts.len() < 4 {
        return Mesh::new();
    }

    // 2. Pick 4 maximally separated non-coplanar points for the initial tetrahedron
    let mut extremes = [0usize; 6];
    for i in 1..pts.len() {
        if pts[i].x < pts[extremes[0]].x { extremes[0] = i; }
        if pts[i].x > pts[extremes[1]].x { extremes[1] = i; }
        if pts[i].y < pts[extremes[2]].y { extremes[2] = i; }
        if pts[i].y > pts[extremes[3]].y { extremes[3] = i; }
        if pts[i].z < pts[extremes[4]].z { extremes[4] = i; }
        if pts[i].z > pts[extremes[5]].z { extremes[5] = i; }
    }
    let mut i0 = extremes[0];
    let mut i1 = extremes[1];
    let mut best_d2 = -1.0f32;
    for &a in &extremes {
        for &b in &extremes {
            let d2 = (pts[b] - pts[a]).len_sq();
            if d2 > best_d2 {
                best_d2 = d2;
                i0 = a;
                i1 = b;
            }
        }
    }
    if best_d2 < 1e-10 {
        return Mesh::new();
    }

    let line_dir = (pts[i1] - pts[i0]).normalized();
    let mut i2 = i0;
    let mut best_line = -1.0f32;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let d2 = (p - pts[i0]).cross(line_dir).len_sq();
        if d2 > best_line {
            best_line = d2;
            i2 = i;
        }
    }
    if best_line < 1e-10 {
        return Mesh::new();
    }

    let plane_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalized();
    let mut i3 = i0;
    let mut best_plane = -1.0f32;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let d = (p - pts[i0]).dot(plane_n).abs();
        if d > best_plane {
            best_plane = d;
            i3 = i;
        }
    }
    if best_plane < 1e-6 {
        return Mesh::new();
    }

    let interior = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    let mut faces: Vec<HullFace> = Vec::new();
    for [a, b, c] in [[i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]] {
        if let Some(f) = HullFace::from_verts(&pts, a, b, c, interior) {
            faces.push(f);
        }
    }

    // 3. Sort remaining points farthest-first from interior for fast incremental hull expansion
    let mut remaining: Vec<usize> = (0..pts.len())
        .filter(|&i| i != i0 && i != i1 && i != i2 && i != i3)
        .collect();
    remaining.sort_by(|&a, &b| {
        let da = (pts[a] - interior).len_sq();
        let db = (pts[b] - interior).len_sq();
        db.total_cmp(&da)
    });

    // Scale visibility tolerance to point cloud size
    let cloud_scale = best_d2.sqrt().max(1.0);
    let vis_eps = 1e-5 * cloud_scale;

    for pi in remaining {
        let p = pts[pi];
        let mut vis_indices: Vec<usize> = Vec::new();
        for (fi, f) in faces.iter().enumerate() {
            if f.n.dot(p) - f.d > vis_eps {
                vis_indices.push(fi);
            }
        }
        if vis_indices.is_empty() {
            continue;
        }

        let mut vis_edges: HashSet<(usize, usize)> = HashSet::with_capacity(vis_indices.len() * 3);
        let mut vis_set: HashSet<usize> = HashSet::with_capacity(vis_indices.len());
        for &fi in &vis_indices {
            vis_set.insert(fi);
            let f = faces[fi];
            vis_edges.insert((f.v[0], f.v[1]));
            vis_edges.insert((f.v[1], f.v[2]));
            vis_edges.insert((f.v[2], f.v[0]));
        }

        // Horizon edges are directed edges (u -> v) of visible faces whose reverse (v -> u) is NOT visible
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for &(u, v) in &vis_edges {
            if !vis_edges.contains(&(v, u)) {
                horizon.push((u, v));
            }
        }

        let mut next_faces: Vec<HullFace> = Vec::with_capacity(faces.len() - vis_indices.len() + horizon.len());
        for (fi, f) in faces.into_iter().enumerate() {
            if !vis_set.contains(&fi) {
                next_faces.push(f);
            }
        }
        for (u, v) in horizon {
            if let Some(nf) = HullFace::from_verts(&pts, u, v, pi, interior) {
                next_faces.push(nf);
            }
        }
        faces = next_faces;
    }

    if bevel > 1e-5 {
        if let Some(beveled) = build_beveled_convex_faces(&pts, &faces, bevel, mat) {
            return beveled;
        }
    }

    let mut raw = Mesh::new();
    for f in &faces {
        raw.add_tri(pts[f.v[0]], pts[f.v[1]], pts[f.v[2]], mat);
    }
    simplify_coplanar_mesh(&raw, 1e-4)
}

/// Group coplanar convex hull triangles into convex polygon faces, inset each face by `bevel`,
/// and stitch faces + edge bevel quads + vertex corner caps into a watertight beveled polyhedron.
fn build_beveled_convex_faces(
    pts: &[Vec3],
    faces: &[HullFace],
    bevel: f32,
    mat: ResolvedMat,
) -> Option<Mesh> {
    if faces.len() < 4 {
        return None;
    }
    // 1. Cluster coplanar hull triangles into convex polygonal faces
    struct Poly {
        n: Vec3,
        d: f32,
        tris: Vec<usize>,
    }
    let mut polys: Vec<Poly> = Vec::new();
    for (fi, f) in faces.iter().enumerate() {
        let mut found = None;
        for (pi, p) in polys.iter().enumerate() {
            if f.n.dot(p.n) > 0.9995 && (p.n.dot(pts[f.v[0]]) - p.d).abs() < 2e-4 {
                found = Some(pi);
                break;
            }
        }
        if let Some(pi) = found {
            polys[pi].tris.push(fi);
        } else {
            polys.push(Poly { n: f.n, d: f.d, tris: vec![fi] });
        }
    }

    // 2. Extract ordered CCW vertex loop for each convex face
    struct ConvexFace {
        n: Vec3,
        origin: Vec3,
        u_ax: Vec3,
        v_ax: Vec3,
        loop_v: Vec<usize>,
        pts2d: Vec<Vec2>,
        inradius: f32,
    }
    let mut cfaces: Vec<ConvexFace> = Vec::with_capacity(polys.len());
    for p in &polys {
        let mut edge_set: HashSet<(usize, usize)> = HashSet::new();
        for &fi in &p.tris {
            let f = faces[fi];
            for (u, v) in [(f.v[0], f.v[1]), (f.v[1], f.v[2]), (f.v[2], f.v[0])] {
                if !edge_set.remove(&(v, u)) {
                    edge_set.insert((u, v));
                }
            }
        }
        let mut next_map: HashMap<usize, usize> = HashMap::with_capacity(edge_set.len());
        let mut start = usize::MAX;
        for &(u, v) in &edge_set {
            next_map.insert(u, v);
            start = start.min(u);
        }
        if start == usize::MAX {
            return None;
        }
        let mut loop_v = Vec::with_capacity(next_map.len());
        let mut cur = start;
        for _ in 0..=next_map.len() {
            loop_v.push(cur);
            cur = *next_map.get(&cur)?;
            if cur == start {
                break;
            }
        }
        if cur != start || loop_v.len() < 3 {
            return None;
        }

        let origin = pts[loop_v[0]];
        let ref_v = if p.n.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
        let u_ax = ref_v.cross(p.n).normalized();
        let v_ax = p.n.cross(u_ax).normalized();
        let pts2d: Vec<Vec2> = loop_v
            .iter()
            .map(|&vi| {
                let r = pts[vi] - origin;
                Vec2::new(r.dot(u_ax), r.dot(v_ax))
            })
            .collect();
        let mut c2 = Vec2::ZERO;
        for &q in &pts2d {
            c2 = c2 + q;
        }
        c2 = c2 * (1.0 / pts2d.len() as f32);
        let mut min_dist = f32::INFINITY;
        for k in 0..pts2d.len() {
            let a = pts2d[k];
            let b = pts2d[(k + 1) % pts2d.len()];
            let e = (b - a).normalized();
            let dist = (c2 - a).perp_dot(e).abs();
            min_dist = min_dist.min(dist);
        }
        cfaces.push(ConvexFace {
            n: p.n,
            origin,
            u_ax,
            v_ax,
            loop_v,
            pts2d,
            inradius: min_dist,
        });
    }

    let global_min_inradius = cfaces.iter().map(|f| f.inradius).fold(f32::INFINITY, f32::min);
    if !global_min_inradius.is_finite() || global_min_inradius < 1e-4 {
        return None;
    }
    let b_eff = bevel.min(global_min_inradius * 0.35);

    // 3. Inset every convex face by `b_eff` in its own plane
    let mut inset_map: HashMap<(usize, usize), Vec3> = HashMap::new(); // (face_idx, vert_idx) -> 3D inset point
    let mut directed_edge_face: HashMap<(usize, usize), usize> = HashMap::new();
    let mut vert_faces: HashMap<usize, Vec<usize>> = HashMap::new();

    let mut m = Mesh::new();
    for (fi, cf) in cfaces.iter().enumerate() {
        let n = cf.pts2d.len();
        let mut inset3d: Vec<Vec3> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = cf.pts2d[(i + n - 1) % n];
            let curr = cf.pts2d[i];
            let next = cf.pts2d[(i + 1) % n];
            let e0 = (curr - prev).normalized();
            let e1 = (next - curr).normalized();
            let n0 = Vec2::new(-e0.y, e0.x);
            let n1 = Vec2::new(-e1.y, e1.x);
            let bis = n0 + n1;
            let bl = bis.len();
            let p2 = if bl < 1e-5 {
                curr + n0 * b_eff
            } else {
                let bn = bis * (1.0 / bl);
                let denom = bn.dot(n0).max(0.35);
                curr + bn * (b_eff / denom)
            };
            let p3 = cf.origin + cf.u_ax * p2.x + cf.v_ax * p2.y;
            let vi = cf.loop_v[i];
            inset_map.insert((fi, vi), p3);
            inset3d.push(p3);
            let vj = cf.loop_v[(i + 1) % n];
            directed_edge_face.insert((vi, vj), fi);
            vert_faces.entry(vi).or_default().push(fi);
        }
        // Emit convex inset main face (fan from vertex 0)
        for k in 1..(n - 1) {
            m.add_tri(inset3d[0], inset3d[k], inset3d[k + 1], mat);
        }
    }

    // 4. Emit chamfer quads along every shared hull edge
    let mut visited_edges: HashSet<(usize, usize)> = HashSet::new();
    for (&(u, v), &f1) in &directed_edge_face {
        let key = if u < v { (u, v) } else { (v, u) };
        if !visited_edges.insert(key) {
            continue;
        }
        let Some(&f2) = directed_edge_face.get(&(v, u)) else {
            continue;
        };
        let p_f1_u = *inset_map.get(&(f1, u))?;
        let p_f1_v = *inset_map.get(&(f1, v))?;
        let p_f2_u = *inset_map.get(&(f2, u))?;
        let p_f2_v = *inset_map.get(&(f2, v))?;
        let want_n = (cfaces[f1].n + cfaces[f2].n).normalized();
        if (p_f2_u - p_f1_u).cross(p_f2_v - p_f1_u).dot(want_n) >= 0.0 {
            m.add_quad(p_f1_u, p_f2_u, p_f2_v, p_f1_v, mat);
        } else {
            m.add_quad(p_f1_u, p_f1_v, p_f2_v, p_f2_u, mat);
        }
    }

    // 5. Emit convex corner caps at every original hull vertex
    for (&vi, flist) in &vert_faces {
        if flist.len() < 3 {
            continue;
        }
        let mut avg_n = Vec3::ZERO;
        let mut corner_pts: Vec<Vec3> = Vec::with_capacity(flist.len());
        for &fi in flist {
            avg_n = avg_n + cfaces[fi].n;
            corner_pts.push(*inset_map.get(&(fi, vi))?);
        }
        let n_v = avg_n.normalized();
        if n_v.len_sq() < 0.5 {
            continue;
        }
        let mut center = Vec3::ZERO;
        for &p in &corner_pts {
            center = center + p;
        }
        center = center / (corner_pts.len() as f32);
        let ref_v = if n_v.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
        let u_ax = ref_v.cross(n_v).normalized();
        let v_ax = n_v.cross(u_ax).normalized();
        corner_pts.sort_by(|&a, &b| {
            let ra = a - center;
            let rb = b - center;
            let aa = ra.dot(v_ax).atan2(ra.dot(u_ax));
            let ab = rb.dot(v_ax).atan2(rb.dot(u_ax));
            aa.total_cmp(&ab)
        });
        for k in 1..(corner_pts.len() - 1) {
            let a = corner_pts[0];
            let mut b = corner_pts[k];
            let mut c = corner_pts[k + 1];
            if (b - a).cross(c - a).dot(n_v) < 0.0 {
                std::mem::swap(&mut b, &mut c);
            }
            m.add_tri(a, b, c, mat);
        }
    }

    if m.tris.is_empty() { None } else { Some(m) }
}
