//! Seam- and crease-preserving Garland-Heckbert QEM mesh decimator for `.mdl` Auto-LODs
//! (`--lod 0.5,0.25` and `--tris N`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::common::math::{Vec2, Vec3};
use crate::mesh::geom::{ChildNodeMesh, Mesh, TexMaterial, Triangle};

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Self {
        Self([
            a * a * weight,
            a * b * weight,
            a * c * weight,
            a * d * weight,
            b * b * weight,
            b * c * weight,
            b * d * weight,
            c * c * weight,
            c * d * weight,
            d * d * weight,
        ])
    }

    fn add(&self, o: &Self) -> Self {
        let mut r = [0.0; 10];
        for i in 0..10 {
            r[i] = self.0[i] + o.0[i];
        }
        Self(r)
    }

    fn eval(&self, p: Vec3) -> f64 {
        let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
        let q = &self.0;
        (q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9])
            .max(0.0)
    }

    /// Solve 3x3 linear system A * p = -b for optimal collapse vertex, returning `None` if singular.
    fn solve_optimal(&self) -> Option<Vec3> {
        let q = &self.0;
        let a00 = q[0];
        let a01 = q[1];
        let a02 = q[2];
        let a11 = q[4];
        let a12 = q[5];
        let a22 = q[7];
        let b0 = -q[3];
        let b1 = -q[6];
        let b2 = -q[8];

        let det = a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02);
        if det.abs() < 1e-10 {
            return None;
        }
        let inv = 1.0 / det;
        let x = (b0 * (a11 * a22 - a12 * a12)
            - a01 * (b1 * a22 - a12 * b2)
            + a02 * (b1 * a12 - a11 * b2))
            * inv;
        let y = (a00 * (b1 * a22 - a12 * b2)
            - b0 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * b2 - b1 * a02))
            * inv;
        let z = (a00 * (a11 * b2 - b1 * a12)
            - a01 * (a01 * b2 - b1 * a02)
            + b0 * (a01 * a12 - a11 * a02))
            * inv;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            Some(Vec3::new(x as f32, y as f32, z as f32))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct CollapseCand {
    cost: f64,
    u: usize,
    v: usize,
    u_ver: u32,
    v_ver: u32,
    target: Vec3,
    t_blend: f32, // 0 = old u, 1 = old v
}

impl PartialEq for CollapseCand {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for CollapseCand {}
impl PartialOrd for CollapseCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CollapseCand {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MatKey {
    tex_id: Option<u16>,
    swatch_id: Option<u16>,
    translucent: bool,
    pal_u: i32,
    pal_v: i32,
}

#[derive(Clone)]
struct DecTri {
    v: [usize; 3],
    uv: [Vec2; 3],
    ao: [f32; 3],
    is_translucent: bool,
    tex_id: Option<u16>,
    swatch_id: Option<u16>,
    rigid_bone: Option<u16>,
    part_tag: Option<u16>,
    mat_key: MatKey,
    was_smooth: bool,
    alive: bool,
}

fn mat_key_of(t: &Triangle) -> MatKey {
    if let Some(tid) = t.tex_id {
        MatKey {
            tex_id: Some(tid),
            swatch_id: None,
            translucent: t.is_translucent,
            pal_u: 0,
            pal_v: 0,
        }
    } else if let Some(sid) = t.swatch_id {
        MatKey {
            tex_id: None,
            swatch_id: Some(sid),
            translucent: t.is_translucent,
            pal_u: 0,
            pal_v: 0,
        }
    } else {
        MatKey {
            tex_id: None,
            swatch_id: None,
            translucent: t.is_translucent,
            pal_u: (t.uv.x * 1000.0).round() as i32,
            pal_v: (t.uv.y * 1000.0).round() as i32,
        }
    }
}

/// Decimate a triangle slice to at most `target_tris` triangles while preserving material seams,
/// open borders, sharp architectural corners, and clamped SVG decal quads.
pub fn decimate_triangles(
    src: &[Triangle],
    textures: &[TexMaterial],
    target_tris: usize,
) -> Vec<Triangle> {
    if src.len() <= target_tris.max(4) || src.len() <= 4 {
        return src.to_vec();
    }

    // 1. Weld vertices by quantized position
    let mut verts: Vec<Vec3> = Vec::new();
    let mut vmap: HashMap<(i32, i32, i32), usize> = HashMap::new();
    let mut weld = |p: Vec3| -> usize {
        let key = (
            (p.x * 10000.0).round() as i32,
            (p.y * 10000.0).round() as i32,
            (p.z * 10000.0).round() as i32,
        );
        if let Some(&id) = vmap.get(&key) {
            id
        } else {
            let id = verts.len();
            verts.push(p);
            vmap.insert(key, id);
            id
        }
    };

    let mut dtris: Vec<DecTri> = Vec::with_capacity(src.len());
    for t in src {
        let va = weld(t.a);
        let vb = weld(t.b);
        let vc = weld(t.c);
        if va == vb || vb == vc || vc == va {
            continue;
        }
        let smooth_flag = t.na.dot(t.face_normal) < 0.998
            || t.nb.dot(t.face_normal) < 0.998
            || t.nc.dot(t.face_normal) < 0.998;
        dtris.push(DecTri {
            v: [va, vb, vc],
            uv: [t.uv, t.uv_b, t.uv_c],
            ao: t.ao,
            is_translucent: t.is_translucent,
            tex_id: t.tex_id,
            swatch_id: t.swatch_id,
            rigid_bone: t.rigid_bone,
            part_tag: t.part_tag,
            mat_key: mat_key_of(t),
            was_smooth: smooth_flag,
            alive: true,
        });
    }

    let n_verts = verts.len();
    if dtris.len() <= target_tris || n_verts < 4 {
        return src.to_vec();
    }

    // 2. Build vertex->tri adjacency and edge->tri map
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut locked: Vec<bool> = vec![false; n_verts];
    let mut v_mats: Vec<HashSet<MatKey>> = vec![HashSet::new(); n_verts];

    for (ti, dt) in dtris.iter().enumerate() {
        let is_decal = dt
            .tex_id
            .and_then(|id| textures.get(id as usize))
            .map(|tm| tm.clamp_uv)
            .unwrap_or(false);
        for k in 0..3 {
            let vi = dt.v[k];
            v_tris[vi].push(ti);
            v_mats[vi].insert(dt.mat_key);
            if is_decal {
                locked[vi] = true;
            }
            let a = dt.v[k];
            let b = dt.v[(k + 1) % 3];
            let ek = if a < b { (a, b) } else { (b, a) };
            edge_tris.entry(ek).or_default().push(ti);
        }
    }

    // Pin vertices at 3+ material junctions so multi-color corners stay exact
    for vi in 0..n_verts {
        if v_mats[vi].len() >= 3 {
            locked[vi] = true;
        }
    }

    // 3. Accumulate area-weighted plane quadrics + boundary/seam/crease constraint planes
    let mut quadrics: Vec<Quadric> = vec![Quadric::default(); n_verts];
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(dtris.len());
    for dt in &dtris {
        let pa = verts[dt.v[0]];
        let pb = verts[dt.v[1]];
        let pc = verts[dt.v[2]];
        let cr = (pb - pa).cross(pc - pa);
        let len = cr.len();
        if len < 1e-10 {
            tri_normals.push(Vec3::Y);
            continue;
        }
        let n = cr / len;
        let area = (len * 0.5) as f64;
        let d = -(n.x as f64 * pa.x as f64 + n.y as f64 * pa.y as f64 + n.z as f64 * pa.z as f64);
        let q = Quadric::from_plane(n.x as f64, n.y as f64, n.z as f64, d, area.max(1e-6));
        for &vi in &dt.v {
            quadrics[vi] = quadrics[vi].add(&q);
        }
        tri_normals.push(n);
    }

    let mut is_seam_vert: Vec<bool> = vec![false; n_verts];
    for (&(a, b), inc) in &edge_tris {
        let pa = verts[a];
        let pb = verts[b];
        let evec = pb - pa;
        let elen = evec.len() as f64;
        if elen < 1e-8 {
            continue;
        }
        let is_open = inc.len() == 1;
        let is_mat_seam = inc.len() >= 2
            && inc.iter().any(|&ti| dtris[ti].mat_key != dtris[inc[0]].mat_key);
        let is_uv_seam = inc.len() == 2 && dtris[inc[0]].tex_id.is_some() && {
            let t0 = &dtris[inc[0]];
            let t1 = &dtris[inc[1]];
            let uv_at = |t: &DecTri, vid: usize| -> Vec2 {
                if t.v[0] == vid {
                    t.uv[0]
                } else if t.v[1] == vid {
                    t.uv[1]
                } else {
                    t.uv[2]
                }
            };
            (uv_at(t0, a) - uv_at(t1, a)).len() > 1e-3
                || (uv_at(t0, b) - uv_at(t1, b)).len() > 1e-3
        };
        let is_crease = inc.len() == 2 && tri_normals[inc[0]].dot(tri_normals[inc[1]]) < 0.65;

        let pen_weight = if is_open {
            14.0 * elen
        } else if is_mat_seam || is_uv_seam {
            18.0 * elen
        } else if is_crease {
            2.5 * elen
        } else {
            0.0
        };
        if pen_weight > 0.0 {
            if is_open || is_mat_seam || is_uv_seam {
                is_seam_vert[a] = true;
                is_seam_vert[b] = true;
            }
            for &ti in inc {
                let fn_v = tri_normals[ti];
                let pn = evec.cross(fn_v).normalized();
                if pn.len_sq() > 0.5 {
                    let d = -(pn.x as f64 * pa.x as f64
                        + pn.y as f64 * pa.y as f64
                        + pn.z as f64 * pa.z as f64);
                    let pq = Quadric::from_plane(pn.x as f64, pn.y as f64, pn.z as f64, d, pen_weight);
                    quadrics[a] = quadrics[a].add(&pq);
                    quadrics[b] = quadrics[b].add(&pq);
                }
            }
        }
    }

    // 4. Priority queue of edge collapse candidates
    let mut v_ver: Vec<u32> = vec![0; n_verts];
    let mut v_alive: Vec<bool> = vec![true; n_verts];
    let mut heap: BinaryHeap<CollapseCand> = BinaryHeap::new();

    let eval_cand = |u: usize,
                     v: usize,
                     verts: &[Vec3],
                     quadrics: &[Quadric],
                     locked: &[bool],
                     is_seam_vert: &[bool],
                     v_mats: &[HashSet<MatKey>],
                     v_ver: &[u32]|
     -> Option<CollapseCand> {
        if u == v || (locked[u] && locked[v]) {
            return None;
        }
        // Prevent collapsing across two incompatible material sets
        let mats_u = &v_mats[u];
        let mats_v = &v_mats[v];
        let u_sub_v = mats_u.is_subset(mats_v);
        let v_sub_u = mats_v.is_subset(mats_u);
        if !u_sub_v && !v_sub_u {
            return None;
        }

        let pu = verts[u];
        let pv = verts[v];
        let q = quadrics[u].add(&quadrics[v]);
        let elen = (pv - pu).len();

        let (best_p, best_t, mut best_cost) = if locked[u] || (is_seam_vert[u] && !is_seam_vert[v]) || (!u_sub_v && v_sub_u) {
            (pu, 0.0f32, q.eval(pu))
        } else if locked[v] || (is_seam_vert[v] && !is_seam_vert[u]) || (u_sub_v && !v_sub_u) {
            (pv, 1.0f32, q.eval(pv))
        } else {
            let mid = (pu + pv) * 0.5;
            let mut bp = mid;
            let mut bt = 0.5f32;
            let mut bc = q.eval(mid);
            let cu = q.eval(pu);
            if cu < bc {
                bc = cu;
                bp = pu;
                bt = 0.0;
            }
            let cv = q.eval(pv);
            if cv < bc {
                bc = cv;
                bp = pv;
                bt = 1.0;
            }
            if let Some(opt) = q.solve_optimal() {
                if (opt - mid).len() <= elen.max(0.01) * 1.5 {
                    let co = q.eval(opt);
                    if co < bc {
                        bc = co;
                        bp = opt;
                        let denom = (pv - pu).len_sq();
                        bt = if denom > 1e-12 {
                            ((opt - pu).dot(pv - pu) / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                    }
                }
            }
            (bp, bt, bc)
        };

        // Tiny length bias prefers collapsing tiny slivers first on flat coplanar areas
        best_cost += (elen as f64) * 1e-7;
        Some(CollapseCand {
            cost: best_cost,
            u,
            v,
            u_ver: v_ver[u],
            v_ver: v_ver[v],
            target: best_p,
            t_blend: best_t,
        })
    };

    for &(a, b) in edge_tris.keys() {
        if let Some(c) = eval_cand(a, b, &verts, &quadrics, &locked, &is_seam_vert, &v_mats, &v_ver) {
            heap.push(c);
        }
    }

    let mut alive_tris = dtris.len();
    let max_pops = dtris.len() * 12;
    let mut pops = 0usize;

    while alive_tris > target_tris && pops < max_pops {
        let Some(cand) = heap.pop() else {
            break;
        };
        pops += 1;
        let (u, v) = (cand.u, cand.v);
        if !v_alive[u] || !v_alive[v] || v_ver[u] != cand.u_ver || v_ver[v] != cand.v_ver {
            continue;
        }

        // Verify no surviving triangle incident to u or v flips normal or becomes degenerate
        let mut would_flip = false;
        for &vi in &[u, v] {
            for &ti in &v_tris[vi] {
                let dt = &dtris[ti];
                if !dt.alive {
                    continue;
                }
                let has_u = dt.v[0] == u || dt.v[1] == u || dt.v[2] == u;
                let has_v = dt.v[0] == v || dt.v[1] == v || dt.v[2] == v;
                if has_u && has_v {
                    continue; // will be removed
                }
                let oa = verts[dt.v[0]];
                let ob = verts[dt.v[1]];
                let oc = verts[dt.v[2]];
                let old_n = (ob - oa).cross(oc - oa).normalized();
                let na = if dt.v[0] == u || dt.v[0] == v { cand.target } else { oa };
                let nb = if dt.v[1] == u || dt.v[1] == v { cand.target } else { ob };
                let nc = if dt.v[2] == u || dt.v[2] == v { cand.target } else { oc };
                let new_cr = (nb - na).cross(nc - na);
                let new_len = new_cr.len();
                if new_len < 1e-10 {
                    would_flip = true;
                    break;
                }
                let new_n = new_cr / new_len;
                if old_n.len_sq() > 0.5 && old_n.dot(new_n) < 0.2 {
                    would_flip = true;
                    break;
                }
            }
            if would_flip {
                break;
            }
        }
        if would_flip {
            continue;
        }

        // Capture shared triangle UV/AO interpolation info before mutating
        let mut shared_uv_interp: HashMap<MatKey, (Vec2, Vec2)> = HashMap::new();
        let mut shared_ao: Option<(f32, f32)> = None;
        for &ti in &v_tris[u] {
            let dt = &dtris[ti];
            if !dt.alive {
                continue;
            }
            let iu = dt.v.iter().position(|&x| x == u);
            let iv = dt.v.iter().position(|&x| x == v);
            if let (Some(ku), Some(kv)) = (iu, iv) {
                shared_uv_interp.entry(dt.mat_key).or_insert((dt.uv[ku], dt.uv[kv]));
                if shared_ao.is_none() {
                    shared_ao = Some((dt.ao[ku], dt.ao[kv]));
                }
            }
        }

        // Apply collapse: merge v into u at cand.target
        verts[u] = cand.target;
        quadrics[u] = quadrics[u].add(&quadrics[v]);
        locked[u] = locked[u] || locked[v];
        is_seam_vert[u] = is_seam_vert[u] || is_seam_vert[v];
        let mv: Vec<MatKey> = v_mats[v].iter().copied().collect();
        for mk in mv {
            v_mats[u].insert(mk);
        }
        v_alive[v] = false;
        v_ver[u] = v_ver[u].wrapping_add(1);
        v_ver[v] = v_ver[v].wrapping_add(1);

        let moved_tris = std::mem::take(&mut v_tris[v]);
        for ti in moved_tris {
            let dt = &mut dtris[ti];
            if !dt.alive {
                continue;
            }
            let mut has_u = false;
            for k in 0..3 {
                if dt.v[k] == u {
                    has_u = true;
                }
            }
            if has_u {
                dt.alive = false;
                alive_tris = alive_tris.saturating_sub(1);
                continue;
            }
            for k in 0..3 {
                if dt.v[k] == v {
                    dt.v[k] = u;
                    if let Some((ao_u, ao_v)) = shared_ao {
                        dt.ao[k] = ao_u + (ao_v - ao_u) * cand.t_blend;
                    }
                    if dt.tex_id.is_some() {
                        if let Some(&(uv_u, uv_v)) = shared_uv_interp.get(&dt.mat_key) {
                            dt.uv[k] = Vec2::new(
                                uv_u.x + (uv_v.x - uv_u.x) * cand.t_blend,
                                uv_u.y + (uv_v.y - uv_u.y) * cand.t_blend,
                            );
                        }
                    }
                }
            }
            v_tris[u].push(ti);
        }

        // Also update interpolated UV/AO on surviving triangles originally touching u
        for &ti in &v_tris[u] {
            let dt = &mut dtris[ti];
            if !dt.alive {
                continue;
            }
            if dt.v[0] == dt.v[1] || dt.v[1] == dt.v[2] || dt.v[2] == dt.v[0] {
                dt.alive = false;
                alive_tris = alive_tris.saturating_sub(1);
                continue;
            }
            for k in 0..3 {
                if dt.v[k] == u {
                    if let Some((ao_u, ao_v)) = shared_ao {
                        dt.ao[k] = ao_u + (ao_v - ao_u) * cand.t_blend;
                    }
                    if dt.tex_id.is_some() {
                        if let Some(&(uv_u, uv_v)) = shared_uv_interp.get(&dt.mat_key) {
                            dt.uv[k] = Vec2::new(
                                uv_u.x + (uv_v.x - uv_u.x) * cand.t_blend,
                                uv_u.y + (uv_v.y - uv_u.y) * cand.t_blend,
                            );
                        }
                    }
                }
            }
        }
        v_tris[u].retain(|&ti| dtris[ti].alive);

        // Re-evaluate edges incident to u
        let mut neighbors: HashSet<usize> = HashSet::new();
        for &ti in &v_tris[u] {
            for &nv in &dtris[ti].v {
                if nv != u && v_alive[nv] {
                    neighbors.insert(nv);
                }
            }
        }
        for nb in neighbors {
            let (a, b) = if u < nb { (u, nb) } else { (nb, u) };
            if let Some(nc) =
                eval_cand(a, b, &verts, &quadrics, &locked, &is_seam_vert, &v_mats, &v_ver)
            {
                heap.push(nc);
            }
        }
    }

    // 5. Rebuild Triangles + crease-aware smooth normals for originally smooth triangles
    let mut out = Vec::with_capacity(alive_tris);
    let mut smooth_buckets: HashMap<(usize, MatKey), Vec<(Vec3, Vec3)>> = HashMap::new();
    for dt in &dtris {
        if !dt.alive {
            continue;
        }
        let a = verts[dt.v[0]];
        let b = verts[dt.v[1]];
        let c = verts[dt.v[2]];
        let cr = (b - a).cross(c - a);
        let l = cr.len();
        if l < 1e-10 {
            continue;
        }
        let n = cr / l;
        if dt.was_smooth {
            for &vi in &dt.v {
                smooth_buckets.entry((vi, dt.mat_key)).or_default().push((cr, n));
            }
        }
    }

    const COS_CREASE: f32 = 0.25;
    for dt in &dtris {
        if !dt.alive {
            continue;
        }
        let a = verts[dt.v[0]];
        let b = verts[dt.v[1]];
        let c = verts[dt.v[2]];
        let cr = (b - a).cross(c - a);
        let l = cr.len();
        if l < 1e-10 {
            continue;
        }
        let face_n = cr / l;
        let pick_n = |vi: usize| -> Vec3 {
            if !dt.was_smooth {
                return face_n;
            }
            let mut sum = Vec3::ZERO;
            if let Some(entries) = smooth_buckets.get(&(vi, dt.mat_key)) {
                for &(w, no) in entries {
                    if no.dot(face_n) >= COS_CREASE {
                        sum = sum + w;
                    }
                }
            }
            let sn = sum.normalized();
            if sn.len_sq() > 0.5 && sn.dot(face_n) > 0.0 {
                sn
            } else {
                face_n
            }
        };
        out.push(Triangle {
            a,
            b,
            c,
            na: pick_n(dt.v[0]),
            nb: pick_n(dt.v[1]),
            nc: pick_n(dt.v[2]),
            face_normal: face_n,
            uv: dt.uv[0],
            uv_b: dt.uv[1],
            uv_c: dt.uv[2],
            is_translucent: dt.is_translucent,
            tex_id: dt.tex_id,
            swatch_id: dt.swatch_id,
            rigid_bone: dt.rigid_bone,
            part_tag: dt.part_tag,
            ao: dt.ao,
        });
    }
    out
}

fn decimate_node_recursive(node: &mut ChildNodeMesh, textures: &[TexMaterial], ratio: f32) {
    if !node.tris.is_empty() {
        let target = ((node.tris.len() as f32 * ratio).round() as usize).max(4);
        node.tris = decimate_triangles(&node.tris, textures, target);
    }
    for ch in &mut node.children {
        decimate_node_recursive(ch, textures, ratio);
    }
}

/// Produce a decimated LOD copy of `mesh` targeting `target_tris` total visual triangles.
/// Preserves hierarchy, sockets, colliders, materials, and baked AO; clears morph targets
/// (whose delta arrays are indexed 1-to-1 with LOD0 triangles).
pub fn decimate_mesh_lod(mesh: &Mesh, target_tris: usize) -> Mesh {
    let total = mesh.total_visual_tris();
    if total <= target_tris.max(4) || total == 0 {
        return mesh.clone();
    }
    let ratio = (target_tris as f32 / total as f32).clamp(0.02, 1.0);
    let mut out = mesh.clone();
    out.morphs.clear();
    if !out.tris.is_empty() {
        let root_target = ((out.tris.len() as f32 * ratio).round() as usize).max(4);
        out.tris = decimate_triangles(&out.tris, &out.textures, root_target);
    }
    for node in &mut out.nodes {
        decimate_node_recursive(node, &out.textures, ratio);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::palette::ResolvedMat;
    use crate::mesh::primitives::build_icosphere;

    #[test]
    fn qem_decimator_reduces_high_poly_sphere_cleanly() {
        let mat = ResolvedMat { uv: Vec2::new(0.25, 0.25), is_translucent: false, swatch_id: None };
        let mut m = build_icosphere(1.0, 3, 0.0, 1, mat, &[]);
        m.compute_smooth_normals();
        let orig_tris = m.tris.len();
        assert!(orig_tris >= 1200, "expected >=1200 tris, got {orig_tris}");
        let lod = decimate_mesh_lod(&m, 300);
        assert!(
            lod.tris.len() <= 340 && lod.tris.len() >= 150,
            "expected ~300 tris, got {}",
            lod.tris.len()
        );
        // Verify outward normals are preserved
        for t in &lod.tris {
            let cent = (t.a + t.b + t.c) * (1.0 / 3.0);
            assert!(t.face_normal.dot(cent) > 0.0, "inverted triangle after QEM decimation");
        }
    }
}
