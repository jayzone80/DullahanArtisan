/// Zero-dependency Catmull-Clark polygonal subdivision surface with quad reconstruction
/// and sharp/semi-sharp crease preservation (`crease=mat`, `crease=<deg>`, and open boundaries).

use std::collections::{HashMap, HashSet};

use crate::common::math::{Vec2, Vec3};
use crate::mesh::geom::{Mesh, Triangle};

#[derive(Debug, Clone, Copy, Default)]
pub struct CreaseSpec {
    /// Crease edges separating different palette materials / UVs.
    pub material: bool,
    /// Optional dihedral angle threshold in degrees above which edges remain creased.
    pub angle_deg: Option<f32>,
}

#[derive(Clone, Copy)]
struct FaceMeta {
    uv: Vec2,
    is_translucent: bool,
    tex_id: Option<u16>,
    swatch_id: Option<u16>,
    rigid_bone: Option<u16>,
    part_tag: Option<u16>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MatKey {
    uv_x: i32,
    uv_y: i32,
    translucent: bool,
    tex_id: Option<u16>,
    swatch_id: Option<u16>,
}

impl FaceMeta {
    fn key(self) -> MatKey {
        if self.tex_id.is_some() || self.swatch_id.is_some() {
            MatKey {
                uv_x: 0,
                uv_y: 0,
                translucent: self.is_translucent,
                tex_id: self.tex_id,
                swatch_id: self.swatch_id,
            }
        } else {
            MatKey {
                uv_x: (self.uv.x * 10000.0).round() as i32,
                uv_y: (self.uv.y * 10000.0).round() as i32,
                translucent: self.is_translucent,
                tex_id: None,
                swatch_id: None,
            }
        }
    }
}

#[derive(Clone)]
struct PolyFace {
    verts: Vec<usize>,
    uvs: Vec<Vec2>,
    meta: FaceMeta,
}

#[inline]
fn norm_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn face_normal(verts: &[Vec3], f: &[usize]) -> Vec3 {
    if f.len() < 3 {
        return Vec3::Y;
    }
    // Newell's method handles both triangles and slightly non-planar quads cleanly
    let mut n = Vec3::ZERO;
    let m = f.len();
    for i in 0..m {
        let a = verts[f[i]];
        let b = verts[f[(i + 1) % m]];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    let nn = n.normalized();
    if nn.len_sq() > 0.5 { nn } else { Vec3::Y }
}

fn try_merge_tri_pair(
    t0: [usize; 3],
    uv0: [Vec2; 3],
    t1: [usize; 3],
    uv1: [Vec2; 3],
    verts: &[Vec3],
    n0: Vec3,
) -> Option<(Vec<usize>, Vec<Vec2>)> {
    // Find shared opposite directed edge (u -> v in t0, v -> u in t1)
    for i in 0..3 {
        let u = t0[i];
        let v = t0[(i + 1) % 3];
        let opp0 = t0[(i + 2) % 3];
        let uv_u = uv0[i];
        let uv_v = uv0[(i + 1) % 3];
        let uv_o0 = uv0[(i + 2) % 3];
        for j in 0..3 {
            if t1[j] == v && t1[(j + 1) % 3] == u {
                let opp1 = t1[(j + 2) % 3];
                if opp0 == opp1 {
                    return None;
                }
                let uv_o1 = uv1[(j + 2) % 3];
                // Candidate CCW quad: (u, opp1, v, opp0)
                let q = [u, opp1, v, opp0];
                // Verify strict convexity relative to n0
                for k in 0..4 {
                    let a = verts[q[k]];
                    let b = verts[q[(k + 1) % 4]];
                    let c = verts[q[(k + 2) % 4]];
                    if (b - a).cross(c - b).dot(n0) <= 1e-8 {
                        return None;
                    }
                }
                return Some((q.to_vec(), vec![uv_u, uv_o1, uv_v, uv_o0]));
            }
        }
    }
    None
}

/// Apply `levels` (`1..=3`) iterations of Catmull-Clark subdivision to `mesh` in place,
/// reconstructing quads before subdivision and preserving open boundaries plus requested creases.
pub fn apply_catmull_clark(mesh: &mut Mesh, levels: u32, crease: CreaseSpec, smooth: bool) {
    let levels = levels.min(3);
    if levels == 0 || mesh.tris.is_empty() {
        return;
    }

    // 1. Spatial-hash vertex welding
    let eps = 1e-4f32;
    let eps_sq = eps * eps;
    let mut verts: Vec<Vec3> = Vec::with_capacity(mesh.tris.len());
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    let mut weld = |p: Vec3| -> (usize, Vec3) {
        let cx = (p.x / eps).floor() as i32;
        let cy = (p.y / eps).floor() as i32;
        let cz = (p.z / eps).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &vi in bucket {
                            if (verts[vi] - p).len_sq() <= eps_sq {
                                return (vi, verts[vi]);
                            }
                        }
                    }
                }
            }
        }
        let idx = verts.len();
        verts.push(p);
        grid.entry((cx, cy, cz)).or_default().push(idx);
        (idx, p)
    };

    struct ITri {
        v: [usize; 3],
        uv: [Vec2; 3],
        n: Vec3,
        meta: FaceMeta,
    }
    let mut itris: Vec<ITri> = Vec::with_capacity(mesh.tris.len());
    for t in &mesh.tris {
        let (ia, pa) = weld(t.a);
        let (ib, pb) = weld(t.b);
        let (ic, pc) = weld(t.c);
        if ia == ib || ib == ic || ic == ia {
            continue;
        }
        let n = (pb - pa).cross(pc - pa).normalized();
        if n.len_sq() < 0.5 {
            continue;
        }
        itris.push(ITri {
            v: [ia, ib, ic],
            uv: [t.uv, t.uv_b, t.uv_c],
            n,
            meta: FaceMeta {
                uv: t.uv,
                is_translucent: t.is_translucent,
                tex_id: t.tex_id,
                swatch_id: t.swatch_id,
                rigid_bone: t.rigid_bone,
                part_tag: t.part_tag,
            },
        });
    }
    if itris.is_empty() {
        return;
    }

    // Match any explicit vertex pins (`mesh.pinned_verts`, e.g. `!u:v` on `skin` rings) to welded vertex IDs
    let mut pinned_verts: HashSet<usize> = HashSet::new();
    if !mesh.pinned_verts.is_empty() {
        let pin_eps_sq = (eps * 2.5) * (eps * 2.5);
        for &pp in &mesh.pinned_verts {
            let cx = (pp.x / eps).floor() as i32;
            let cy = (pp.y / eps).floor() as i32;
            let cz = (pp.z / eps).floor() as i32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &vi in bucket {
                                if (verts[vi] - pp).len_sq() <= pin_eps_sq {
                                    pinned_verts.insert(vi);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Reconstruct same-material convex quads from triangle pairs (consecutive `add_quad` pairs first).
    // Uses a relaxed normal-agreement threshold (> 0.75, ~41 deg) so slightly warped/bilinear quads on curved
    // `skin`, `sweep`, `lof`, and `lat` meshes reconstruct cleanly into true 4-vertex quads instead of triangles!
    let mut used = vec![false; itris.len()];
    let mut faces: Vec<PolyFace> = Vec::with_capacity(itris.len());
    let mut i = 0usize;
    while i + 1 < itris.len() {
        if !used[i]
            && !used[i + 1]
            && itris[i].meta.key() == itris[i + 1].meta.key()
            && itris[i].n.dot(itris[i + 1].n) > 0.75
        {
            let n_avg = (itris[i].n + itris[i + 1].n).normalized();
            if let Some((q, quvs)) = try_merge_tri_pair(
                itris[i].v,
                itris[i].uv,
                itris[i + 1].v,
                itris[i + 1].uv,
                &verts,
                n_avg,
            ) {
                used[i] = true;
                used[i + 1] = true;
                faces.push(PolyFace { verts: q, uvs: quvs, meta: itris[i].meta });
                i += 2;
                continue;
            }
        }
        i += 1;
    }

    // Pair remaining adjacent same-material triangles via half-edge map
    let mut he_map: HashMap<(usize, usize), usize> = HashMap::new();
    for (ti, t) in itris.iter().enumerate() {
        if used[ti] {
            continue;
        }
        for k in 0..3 {
            he_map.entry((t.v[k], t.v[(k + 1) % 3])).or_insert(ti);
        }
    }
    for ti in 0..itris.len() {
        if used[ti] {
            continue;
        }
        let mut merged = false;
        for k in 0..3 {
            let u = itris[ti].v[k];
            let v = itris[ti].v[(k + 1) % 3];
            if let Some(&ni) = he_map.get(&(v, u)) {
                if ni != ti
                    && !used[ni]
                    && itris[ti].meta.key() == itris[ni].meta.key()
                    && itris[ti].n.dot(itris[ni].n) > 0.75
                {
                    let n_avg = (itris[ti].n + itris[ni].n).normalized();
                    if let Some((q, quvs)) = try_merge_tri_pair(
                        itris[ti].v,
                        itris[ti].uv,
                        itris[ni].v,
                        itris[ni].uv,
                        &verts,
                        n_avg,
                    ) {
                        used[ti] = true;
                        used[ni] = true;
                        faces.push(PolyFace { verts: q, uvs: quvs, meta: itris[ti].meta });
                        merged = true;
                        break;
                    }
                }
            }
        }
        if !merged {
            used[ti] = true;
            faces.push(PolyFace {
                verts: itris[ti].v.to_vec(),
                uvs: itris[ti].uv.to_vec(),
                meta: itris[ti].meta,
            });
        }
    }

    // 3. Detect initial creased edges (open boundaries + optional material seams + optional dihedral angle)
    let mut edge_faces_init: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let f_normals: Vec<Vec3> = faces.iter().map(|f| face_normal(&verts, &f.verts)).collect();
    for (fi, f) in faces.iter().enumerate() {
        let m = f.verts.len();
        for k in 0..m {
            let e = norm_edge(f.verts[k], f.verts[(k + 1) % m]);
            edge_faces_init.entry(e).or_default().push(fi);
        }
    }
    let cos_thresh = crease.angle_deg.map(|d| d.clamp(1.0, 179.0).to_radians().cos());
    let mut creased: HashSet<(usize, usize)> = HashSet::new();
    for (e, flist) in &edge_faces_init {
        if flist.len() != 2 {
            creased.insert(*e);
            continue;
        }
        let f0 = flist[0];
        let f1 = flist[1];
        if crease.material && faces[f0].meta.key() != faces[f1].meta.key() {
            creased.insert(*e);
            continue;
        }
        if let Some(ct) = cos_thresh {
            if f_normals[f0].dot(f_normals[f1]) < ct {
                creased.insert(*e);
            }
        }
    }

    // 4. Catmull-Clark iterations
    for _ in 0..levels {
        let v_cnt = verts.len();
        let f_cnt = faces.len();

        // Face points
        let mut face_pts: Vec<Vec3> = Vec::with_capacity(f_cnt);
        for f in &faces {
            let mut sum = Vec3::ZERO;
            for &vi in &f.verts {
                sum = sum + verts[vi];
            }
            face_pts.push(sum / (f.verts.len() as f32));
        }

        // Edge topology & vertex adjacency
        let mut edge_id_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut edge_faces: Vec<Vec<usize>> = Vec::new();
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); v_cnt];
        let mut vert_edges: Vec<Vec<usize>> = vec![Vec::new(); v_cnt];

        for (fi, f) in faces.iter().enumerate() {
            let m = f.verts.len();
            for k in 0..m {
                let va = f.verts[k];
                let vb = f.verts[(k + 1) % m];
                vert_faces[va].push(fi);
                let e = norm_edge(va, vb);
                let ei = *edge_id_map.entry(e).or_insert_with(|| {
                    let id = edges.len();
                    edges.push(e);
                    edge_faces.push(Vec::new());
                    vert_edges[e.0].push(id);
                    vert_edges[e.1].push(id);
                    id
                });
                edge_faces[ei].push(fi);
            }
        }

        // Edge points
        let e_cnt = edges.len();
        let mut edge_pts: Vec<Vec3> = Vec::with_capacity(e_cnt);
        let mut edge_is_creased: Vec<bool> = Vec::with_capacity(e_cnt);
        for (ei, &(u, v)) in edges.iter().enumerate() {
            let is_c = creased.contains(&(u, v)) || edge_faces[ei].len() != 2;
            edge_is_creased.push(is_c);
            let mid = (verts[u] + verts[v]) * 0.5;
            if is_c {
                edge_pts.push(mid);
            } else {
                let f0 = face_pts[edge_faces[ei][0]];
                let f1 = face_pts[edge_faces[ei][1]];
                edge_pts.push((verts[u] + verts[v] + f0 + f1) * 0.25);
            }
        }

        // Updated original vertex points (Hoppe/DeRose crease, dart & sharp-corner turn-angle rules)
        let mut new_verts: Vec<Vec3> = Vec::with_capacity(v_cnt + f_cnt + e_cnt);
        for vi in 0..v_cnt {
            let p = verts[vi];
            let mut c_neighbors: Vec<usize> = Vec::new();
            for &ei in &vert_edges[vi] {
                if edge_is_creased[ei] {
                    let (a, b) = edges[ei];
                    c_neighbors.push(if a == vi { b } else { a });
                }
            }
            if pinned_verts.contains(&vi) || c_neighbors.len() >= 3 || vert_faces[vi].is_empty() {
                // Explicit `!` pin or >=3 creased edges -> Corner vertex (pin position)
                new_verts.push(p);
            } else if c_neighbors.len() == 2 {
                let u0 = verts[c_neighbors[0]];
                let u1 = verts[c_neighbors[1]];
                let d0 = (u0 - p).normalized();
                let d1 = (u1 - p).normalized();
                // Sharp corner turn-angle rule:
                // Straight/gently curving seam (interior angle > 120 deg -> dot < -0.5) => smooth crease (1/8, 3/4, 1/8).
                // Sharp turn (interior angle <= 120 deg -> dot >= -0.5, e.g. 90 deg patch corner) => pin corner!
                if d0.len_sq() > 0.5 && d1.len_sq() > 0.5 && d0.dot(d1) >= -0.5 {
                    new_verts.push(p);
                } else {
                    new_verts.push(p * 0.75 + (u0 + u1) * 0.125);
                }
            } else {
                // 0 or 1 creased edges (smooth interior or crease dart) -> standard Catmull-Clark smooth rule
                let nf = vert_faces[vi].len();
                let ne = vert_edges[vi].len();
                if nf >= 3 && nf == ne {
                    let n = nf as f32;
                    let mut q_sum = Vec3::ZERO;
                    for &fi in &vert_faces[vi] {
                        q_sum = q_sum + face_pts[fi];
                    }
                    let q = q_sum / n;
                    let mut r_sum = Vec3::ZERO;
                    for &ei in &vert_edges[vi] {
                        let (a, b) = edges[ei];
                        r_sum = r_sum + (verts[a] + verts[b]) * 0.5;
                    }
                    let r = r_sum / n;
                    new_verts.push((q + r * 2.0 + p * (n - 3.0)) / n);
                } else {
                    new_verts.push(p);
                }
            }
        }
        let face_base = new_verts.len();
        new_verts.extend_from_slice(&face_pts);
        let edge_base = new_verts.len();
        new_verts.extend_from_slice(&edge_pts);

        // Emit subdivided child quads (interpolating per-corner UVs cleanly) and propagate creases onto split child edges
        let mut next_faces: Vec<PolyFace> = Vec::with_capacity(f_cnt * 4);
        let mut next_creased: HashSet<(usize, usize)> = HashSet::new();
        for (fi, f) in faces.iter().enumerate() {
            let m = f.verts.len();
            let fp_idx = face_base + fi;
            let mut uv_sum = Vec2::ZERO;
            for &u in &f.uvs {
                uv_sum = Vec2::new(uv_sum.x + u.x, uv_sum.y + u.y);
            }
            let fp_uv = Vec2::new(uv_sum.x / m as f32, uv_sum.y / m as f32);
            for k in 0..m {
                let v_curr = f.verts[k];
                let v_next = f.verts[(k + 1) % m];
                let v_prev = f.verts[(k + m - 1) % m];
                let uv_curr = f.uvs[k];
                let uv_next = f.uvs[(k + 1) % m];
                let uv_prev = f.uvs[(k + m - 1) % m];
                let uv_en = Vec2::new((uv_curr.x + uv_next.x) * 0.5, (uv_curr.y + uv_next.y) * 0.5);
                let uv_ep = Vec2::new((uv_prev.x + uv_curr.x) * 0.5, (uv_prev.y + uv_curr.y) * 0.5);
                let en_id = edge_id_map[&norm_edge(v_curr, v_next)];
                let ep_id = edge_id_map[&norm_edge(v_prev, v_curr)];
                let en_v = edge_base + en_id;
                let ep_v = edge_base + ep_id;
                next_faces.push(PolyFace {
                    verts: vec![v_curr, en_v, fp_idx, ep_v],
                    uvs: vec![uv_curr, uv_en, fp_uv, uv_ep],
                    meta: f.meta,
                });
                if edge_is_creased[en_id] {
                    next_creased.insert(norm_edge(v_curr, en_v));
                }
                if edge_is_creased[ep_id] {
                    next_creased.insert(norm_edge(ep_v, v_curr));
                }
            }
        }

        verts = new_verts;
        faces = next_faces;
        creased = next_creased;
    }

    // 5. Triangulate final quads cleanly along the shorter diagonal
    let mut out_tris: Vec<Triangle> = Vec::with_capacity(faces.len() * 2);
    for f in &faces {
        if f.verts.len() == 4 {
            let a = verts[f.verts[0]];
            let b = verts[f.verts[1]];
            let c = verts[f.verts[2]];
            let d = verts[f.verts[3]];
            let ua = f.uvs[0];
            let ub = f.uvs[1];
            let uc = f.uvs[2];
            let ud = f.uvs[3];
            let d_ac = (c - a).len_sq();
            let d_bd = (d - b).len_sq();
            let pairs = if d_ac <= d_bd {
                [((a, ua), (b, ub), (c, uc)), ((a, ua), (c, uc), (d, ud))]
            } else {
                [((a, ua), (b, ub), (d, ud)), ((b, ub), (c, uc), (d, ud))]
            };
            for ((p0, u0), (p1, u1), (p2, u2)) in pairs {
                let cr = (p1 - p0).cross(p2 - p0);
                let l = cr.len();
                if l < 1e-10 {
                    continue;
                }
                let n = cr / l;
                out_tris.push(Triangle {
                    a: p0,
                    b: p1,
                    c: p2,
                    na: n,
                    nb: n,
                    nc: n,
                    face_normal: n,
                    uv: u0,
                    uv_b: u1,
                    uv_c: u2,
                    is_translucent: f.meta.is_translucent,
                    tex_id: f.meta.tex_id,
                    swatch_id: f.meta.swatch_id,
                    rigid_bone: f.meta.rigid_bone,
                    part_tag: f.meta.part_tag,
                    ao: [1.0; 3],
                });
            }
        } else if f.verts.len() >= 3 {
            let p0 = verts[f.verts[0]];
            let u0 = f.uvs[0];
            for k in 1..(f.verts.len() - 1) {
                let p1 = verts[f.verts[k]];
                let p2 = verts[f.verts[k + 1]];
                let u1 = f.uvs[k];
                let u2 = f.uvs[k + 1];
                let cr = (p1 - p0).cross(p2 - p0);
                let l = cr.len();
                if l < 1e-10 {
                    continue;
                }
                let n = cr / l;
                out_tris.push(Triangle {
                    a: p0,
                    b: p1,
                    c: p2,
                    na: n,
                    nb: n,
                    nc: n,
                    face_normal: n,
                    uv: u0,
                    uv_b: u1,
                    uv_c: u2,
                    is_translucent: f.meta.is_translucent,
                    tex_id: f.meta.tex_id,
                    swatch_id: f.meta.swatch_id,
                    rigid_bone: f.meta.rigid_bone,
                    part_tag: f.meta.part_tag,
                    ao: [1.0; 3],
                });
            }
        }
    }

    mesh.tris = out_tris;
    if smooth {
        mesh.compute_smooth_normals();
    }
}
