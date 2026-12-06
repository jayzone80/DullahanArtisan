/// Exact zero-dependency BSP-tree CSG boolean operations (`union`, `subtract`, `intersect`)
/// for crisp low-poly hard-surface modeling with per-triangle palette UV preservation
/// and post-CSG coplanar face merge + clean re-triangulation.

use std::collections::{HashMap, HashSet};

use crate::common::math::{Aabb, Vec2, Vec3};
use crate::mesh::geom::{Mesh, Triangle};

const EPS: f32 = 1e-4;

#[derive(Clone, Copy)]
struct Plane {
    normal: Vec3,
    w: f32,
}

enum SplitResult {
    CoplanarFront(Polygon),
    CoplanarBack(Polygon),
    Front(Polygon),
    Back(Polygon),
    Split(Option<Polygon>, Option<Polygon>),
}

impl Plane {
    fn from_points(a: Vec3, b: Vec3, c: Vec3) -> Option<Self> {
        let n = (b - a).cross(c - a);
        let len = n.len();
        if len < 1e-8 {
            return None;
        }
        let normal = n / len;
        Some(Self { normal, w: normal.dot(a) })
    }

    fn flip(&mut self) {
        self.normal = -self.normal;
        self.w = -self.w;
    }

    fn split_polygon(&self, poly: Polygon) -> SplitResult {
        const COPLANAR: u8 = 0;
        const FRONT: u8 = 1;
        const BACK: u8 = 2;
        const SPANNING: u8 = 3;

        let mut poly_type = 0u8;
        let mut types = Vec::with_capacity(poly.verts.len());
        for &v in &poly.verts {
            let t = self.normal.dot(v) - self.w;
            let vt = if t < -EPS {
                BACK
            } else if t > EPS {
                FRONT
            } else {
                COPLANAR
            };
            poly_type |= vt;
            types.push(vt);
        }

        match poly_type {
            COPLANAR => {
                if self.normal.dot(poly.plane.normal) > 0.0 {
                    SplitResult::CoplanarFront(poly)
                } else {
                    SplitResult::CoplanarBack(poly)
                }
            }
            FRONT => SplitResult::Front(poly),
            BACK => SplitResult::Back(poly),
            _ => {
                let mut f_verts: Vec<Vec3> = Vec::with_capacity(poly.verts.len() + 1);
                let mut b_verts: Vec<Vec3> = Vec::with_capacity(poly.verts.len() + 1);
                let n = poly.verts.len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    let ti = types[i];
                    let tj = types[j];
                    let vi = poly.verts[i];
                    let vj = poly.verts[j];
                    if ti != BACK {
                        push_vert(&mut f_verts, vi);
                    }
                    if ti != FRONT {
                        push_vert(&mut b_verts, vi);
                    }
                    if (ti | tj) == SPANNING {
                        let denom = self.normal.dot(vj - vi);
                        if denom.abs() > 1e-10 {
                            let t = ((self.w - self.normal.dot(vi)) / denom).clamp(0.0, 1.0);
                            let mid = vi.lerp(vj, t);
                            push_vert(&mut f_verts, mid);
                            push_vert(&mut b_verts, mid);
                        }
                    }
                }
                clean_ring(&mut f_verts);
                clean_ring(&mut b_verts);
                let fp = if f_verts.len() >= 3 {
                    Some(Polygon {
                        verts: f_verts,
                        plane: poly.plane,
                        uv: poly.uv,
                        is_translucent: poly.is_translucent,
                        tex_id: poly.tex_id,
                        swatch_id: poly.swatch_id,
                    })
                } else {
                    None
                };
                let bp = if b_verts.len() >= 3 {
                    Some(Polygon {
                        verts: b_verts,
                        plane: poly.plane,
                        uv: poly.uv,
                        is_translucent: poly.is_translucent,
                        tex_id: poly.tex_id,
                        swatch_id: poly.swatch_id,
                    })
                } else {
                    None
                };
                SplitResult::Split(fp, bp)
            }
        }
    }
}

fn push_vert(list: &mut Vec<Vec3>, v: Vec3) {
    if let Some(&last) = list.last() {
        if (v - last).len_sq() < 1e-10 {
            return;
        }
    }
    list.push(v);
}

fn clean_ring(list: &mut Vec<Vec3>) {
    while list.len() >= 2 && (list[0] - *list.last().unwrap()).len_sq() < 1e-10 {
        list.pop();
    }
}

#[derive(Clone)]
struct Polygon {
    verts: Vec<Vec3>,
    plane: Plane,
    uv: Vec2,
    is_translucent: bool,
    tex_id: Option<u16>,
    swatch_id: Option<u16>,
}

impl Polygon {
    fn flip(&mut self) {
        self.verts.reverse();
        self.plane.flip();
    }
}

struct BspNode {
    plane: Option<Plane>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
    polygons: Vec<Polygon>,
}

impl BspNode {
    fn new() -> Self {
        Self { plane: None, front: None, back: None, polygons: Vec::new() }
    }

    fn from_polygons(polys: Vec<Polygon>) -> Self {
        let mut node = Self::new();
        node.build(polys, 0);
        node
    }

    fn invert(&mut self) {
        for p in &mut self.polygons {
            p.flip();
        }
        if let Some(ref mut pl) = self.plane {
            pl.flip();
        }
        if let Some(ref mut f) = self.front {
            f.invert();
        }
        if let Some(ref mut b) = self.back {
            b.invert();
        }
        std::mem::swap(&mut self.front, &mut self.back);
    }

    fn clip_polygons(&self, polygons: Vec<Polygon>) -> Vec<Polygon> {
        let Some(plane) = self.plane else {
            return polygons;
        };
        let mut front = Vec::new();
        let mut back = Vec::new();
        for poly in polygons {
            match plane.split_polygon(poly) {
                SplitResult::CoplanarFront(p) | SplitResult::Front(p) => front.push(p),
                SplitResult::CoplanarBack(p) | SplitResult::Back(p) => back.push(p),
                SplitResult::Split(fp, bp) => {
                    if let Some(p) = fp {
                        front.push(p);
                    }
                    if let Some(p) = bp {
                        back.push(p);
                    }
                }
            }
        }
        if let Some(ref f) = self.front {
            front = f.clip_polygons(front);
        }
        if let Some(ref b) = self.back {
            back = b.clip_polygons(back);
        } else {
            back.clear();
        }
        front.extend(back);
        front
    }

    fn clip_to(&mut self, other: &BspNode) {
        let polys = std::mem::take(&mut self.polygons);
        self.polygons = other.clip_polygons(polys);
        if let Some(ref mut f) = self.front {
            f.clip_to(other);
        }
        if let Some(ref mut b) = self.back {
            b.clip_to(other);
        }
    }

    fn all_polygons(&self, out: &mut Vec<Polygon>) {
        out.extend(self.polygons.iter().cloned());
        if let Some(ref f) = self.front {
            f.all_polygons(out);
        }
        if let Some(ref b) = self.back {
            b.all_polygons(out);
        }
    }

    fn build(&mut self, polygons: Vec<Polygon>, depth: usize) {
        if polygons.is_empty() {
            return;
        }
        if depth > 64 {
            self.polygons.extend(polygons);
            return;
        }
        if self.plane.is_none() {
            // Pick a balanced splitting plane from up to 8 evenly spaced candidates
            let chosen = choose_split_plane(&polygons);
            self.plane = Some(chosen);
        }
        let plane = self.plane.unwrap();
        let mut front = Vec::new();
        let mut back = Vec::new();
        for poly in polygons {
            match plane.split_polygon(poly) {
                SplitResult::CoplanarFront(p) | SplitResult::CoplanarBack(p) => self.polygons.push(p),
                SplitResult::Front(p) => front.push(p),
                SplitResult::Back(p) => back.push(p),
                SplitResult::Split(fp, bp) => {
                    if let Some(p) = fp {
                        front.push(p);
                    }
                    if let Some(p) = bp {
                        back.push(p);
                    }
                }
            }
        }
        if !front.is_empty() {
            self.front
                .get_or_insert_with(|| Box::new(BspNode::new()))
                .build(front, depth + 1);
        }
        if !back.is_empty() {
            self.back
                .get_or_insert_with(|| Box::new(BspNode::new()))
                .build(back, depth + 1);
        }
    }
}

fn choose_split_plane(polygons: &[Polygon]) -> Plane {
    if polygons.len() <= 4 {
        return polygons[0].plane;
    }
    let samples = polygons.len().min(8);
    let step = (polygons.len() / samples).max(1);
    let check_step = (polygons.len() / 24).max(1);
    let mut best_plane = polygons[0].plane;
    let mut best_score = i64::MAX;

    for s in 0..samples {
        let cand = polygons[(s * step) % polygons.len()].plane;
        let mut f_cnt = 0i64;
        let mut b_cnt = 0i64;
        let mut splits = 0i64;
        let mut idx = 0usize;
        while idx < polygons.len() {
            let p = &polygons[idx];
            let mut has_f = false;
            let mut has_b = false;
            for &v in &p.verts {
                let d = cand.normal.dot(v) - cand.w;
                if d > EPS {
                    has_f = true;
                } else if d < -EPS {
                    has_b = true;
                }
            }
            if has_f && has_b {
                splits += 1;
            } else if has_f {
                f_cnt += 1;
            } else if has_b {
                b_cnt += 1;
            }
            idx += check_step;
        }
        let score = (f_cnt - b_cnt).abs() + splits * 4;
        if score < best_score {
            best_score = score;
            best_plane = cand;
        }
    }
    best_plane
}

fn mesh_to_polygons(mesh: &Mesh) -> Vec<Polygon> {
    let mut polys = Vec::with_capacity(mesh.tris.len());
    for t in &mesh.tris {
        if let Some(plane) = Plane::from_points(t.a, t.b, t.c) {
            polys.push(Polygon {
                verts: vec![t.a, t.b, t.c],
                plane,
                uv: t.uv,
                is_translucent: t.is_translucent,
                tex_id: t.tex_id,
                swatch_id: t.swatch_id,
            });
        }
    }
    polys
}

fn polygons_to_mesh(polys: Vec<Polygon>) -> Mesh {
    let mut out = Mesh::new();
    for p in polys {
        if p.verts.len() < 3 {
            continue;
        }
        let v0 = p.verts[0];
        for i in 1..p.verts.len() - 1 {
            let mut v1 = p.verts[i];
            let mut v2 = p.verts[i + 1];
            let mut cross = (v1 - v0).cross(v2 - v0);
            let area2 = cross.len();
            if area2 < 1e-8 {
                continue;
            }
            if cross.dot(p.plane.normal) < 0.0 {
                std::mem::swap(&mut v1, &mut v2);
                cross = -cross;
            }
            let n = cross / area2;
            out.tris.push(Triangle {
                a: v0,
                b: v1,
                c: v2,
                na: n,
                nb: n,
                nc: n,
                face_normal: n,
                uv: p.uv,
                uv_b: p.uv,
                uv_c: p.uv,
                is_translucent: p.is_translucent,
                tex_id: p.tex_id,
                swatch_id: p.swatch_id,
                rigid_bone: None,
                part_tag: None,
                ao: [1.0; 3],
            });
        }
    }
    out
}

fn aabbs_overlap(a: Aabb, b: Aabb) -> bool {
    if !a.is_valid() || !b.is_valid() {
        return false;
    }
    let pad = EPS * 2.0;
    a.min.x <= b.max.x + pad
        && a.max.x >= b.min.x - pad
        && a.min.y <= b.max.y + pad
        && a.max.y >= b.min.y - pad
        && a.min.z <= b.max.z + pad
        && a.max.z >= b.min.z - pad
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsgOp {
    Union,
    Subtract,
    Intersect,
}

pub fn apply_csg(a_mesh: &Mesh, b_mesh: &Mesh, op: CsgOp) -> Mesh {
    if a_mesh.tris.is_empty() {
        return match op {
            CsgOp::Union => b_mesh.clone(),
            CsgOp::Subtract | CsgOp::Intersect => Mesh::new(),
        };
    }
    if b_mesh.tris.is_empty() {
        return match op {
            CsgOp::Union | CsgOp::Subtract => a_mesh.clone(),
            CsgOp::Intersect => Mesh::new(),
        };
    }

    let bb_a = a_mesh.compute_bounds();
    let bb_b = b_mesh.compute_bounds();
    if !aabbs_overlap(bb_a, bb_b) {
        return match op {
            CsgOp::Union => {
                let mut m = a_mesh.clone();
                m.tris.extend_from_slice(&b_mesh.tris);
                m
            }
            CsgOp::Subtract => a_mesh.clone(),
            CsgOp::Intersect => Mesh::new(),
        };
    }

    let mut a = BspNode::from_polygons(mesh_to_polygons(a_mesh));
    let mut b = BspNode::from_polygons(mesh_to_polygons(b_mesh));

    match op {
        CsgOp::Union => {
            a.clip_to(&b);
            b.clip_to(&a);
            b.invert();
            b.clip_to(&a);
            b.invert();
            let mut bp = Vec::new();
            b.all_polygons(&mut bp);
            a.build(bp, 0);
        }
        CsgOp::Subtract => {
            a.invert();
            a.clip_to(&b);
            b.clip_to(&a);
            b.invert();
            b.clip_to(&a);
            b.invert();
            let mut bp = Vec::new();
            b.all_polygons(&mut bp);
            a.build(bp, 0);
            a.invert();
        }
        CsgOp::Intersect => {
            a.invert();
            b.clip_to(&a);
            b.invert();
            a.clip_to(&b);
            b.clip_to(&a);
            let mut bp = Vec::new();
            b.all_polygons(&mut bp);
            a.build(bp, 0);
            a.invert();
        }
    }

    let mut out_polys = Vec::new();
    a.all_polygons(&mut out_polys);
    polygons_to_mesh(out_polys)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MatKey {
    uv_x: i32,
    uv_y: i32,
    translucent: bool,
    tex_id: Option<u16>,
    swatch_id: Option<u16>,
}

struct WTri {
    v: [usize; 3],
    n: Vec3,
    area: f32,
    mat: MatKey,
    orig_idx: usize,
}

struct PlaneGroup {
    n: Vec3,
    d: f32,
    origin: Vec3,
    u_ax: Vec3,
    v_ax: Vec3,
    mat: MatKey,
    sample_tri: usize,
    tris: Vec<usize>,
    total_area: f32,
}

/// Post-CSG coplanar face merge and clean re-triangulation pass.
/// Welds nearby vertices within `weld_eps`, groups coplanar triangles sharing the same
/// material/swatch, cancels internal BSP split edges (including coplanar T-junctions),
/// removes globally collinear boundary vertices without creating T-junctions, bridges
/// holes into outer loops, and re-triangulates cleanly with quality-scored ear clipping.
/// Any patch whose re-triangulation fails area or topology verification seamlessly falls
/// back to its original triangles so geometry is never corrupted.
pub fn simplify_coplanar_mesh(mesh: &Mesh, weld_eps: f32) -> Mesh {
    if mesh.tris.len() <= 2 {
        return mesh.clone();
    }
    let eps = weld_eps.clamp(1e-6, 1e-2);
    let eps_sq = eps * eps;
    let plane_eps = (eps * 2.5).max(2.5e-4);

    // 1. Spatial-hash vertex welding (checks 27 neighbor cells to prevent grid-boundary misses)
    let mut verts: Vec<Vec3> = Vec::with_capacity(mesh.tris.len());
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    let mut weld_point = |p: Vec3| -> (usize, Vec3) {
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

    let mut wtris: Vec<WTri> = Vec::with_capacity(mesh.tris.len());
    for (orig_idx, t) in mesh.tris.iter().enumerate() {
        let (ia, pa) = weld_point(t.a);
        let (ib, pb) = weld_point(t.b);
        let (ic, pc) = weld_point(t.c);
        if ia == ib || ib == ic || ic == ia {
            continue;
        }
        let cross = (pb - pa).cross(pc - pa);
        let area2 = cross.len();
        if area2 < 1e-10 {
            continue;
        }
        let n = cross / area2;
        let mk = if t.tex_id.is_some() || t.swatch_id.is_some() {
            MatKey {
                uv_x: 0,
                uv_y: 0,
                translucent: t.is_translucent,
                tex_id: t.tex_id,
                swatch_id: t.swatch_id,
            }
        } else {
            MatKey {
                uv_x: (t.uv.x * 10000.0).round() as i32,
                uv_y: (t.uv.y * 10000.0).round() as i32,
                translucent: t.is_translucent,
                tex_id: None,
                swatch_id: None,
            }
        };
        wtris.push(WTri {
            v: [ia, ib, ic],
            n,
            area: area2 * 0.5,
            mat: mk,
            orig_idx,
        });
    }
    if wtris.is_empty() {
        return mesh.clone();
    }

    // 2. Group coplanar triangles sharing the same plane + material (seed from largest area first)
    let mut order: Vec<usize> = (0..wtris.len()).collect();
    order.sort_by(|&a, &b| wtris[b].area.total_cmp(&wtris[a].area));

    let mut groups: Vec<PlaneGroup> = Vec::new();
    let mut normal_buckets: HashMap<(MatKey, i32, i32, i32), Vec<usize>> = HashMap::new();
    const COS_COPLANAR: f32 = 0.99985; // ~1.0 deg: merges flat BSP fragments, preserves curved facets

    for &ti in &order {
        let wt = &wtris[ti];
        let mut assigned: Option<usize> = None;
        {
            let nx = (wt.n.x * 16.0).round() as i32;
            let ny = (wt.n.y * 16.0).round() as i32;
            let nz = (wt.n.z * 16.0).round() as i32;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(cands) = normal_buckets.get(&(wt.mat, nx + dx, ny + dy, nz + dz)) {
                            for &gi in cands {
                                let g = &groups[gi];
                                if wt.n.dot(g.n) >= COS_COPLANAR
                                    && (g.n.dot(verts[wt.v[0]]) - g.d).abs() <= plane_eps
                                    && (g.n.dot(verts[wt.v[1]]) - g.d).abs() <= plane_eps
                                    && (g.n.dot(verts[wt.v[2]]) - g.d).abs() <= plane_eps
                                {
                                    assigned = Some(gi);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(gi) = assigned {
            groups[gi].tris.push(ti);
            groups[gi].total_area += wt.area;
        } else {
            let gi = groups.len();
            let n = wt.n;
            let origin = verts[wt.v[0]];
            let d = n.dot(origin);
            let ref_v = if n.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
            let u_ax = ref_v.cross(n).normalized();
            let v_ax = n.cross(u_ax).normalized();
            groups.push(PlaneGroup {
                n,
                d,
                origin,
                u_ax,
                v_ax,
                mat: wt.mat,
                sample_tri: wt.orig_idx,
                tris: vec![ti],
                total_area: wt.area,
            });
            {
                let nx = (n.x * 16.0).round() as i32;
                let ny = (n.y * 16.0).round() as i32;
                let nz = (n.z * 16.0).round() as i32;
                normal_buckets
                    .entry((wt.mat, nx, ny, nz))
                    .or_default()
                    .push(gi);
            }
        }
    }

    // 3. Extract boundary loops for every coplanar plane group (cancelling exact + T-junction edges)
    struct GroupLoops {
        loops: Option<Vec<Vec<usize>>>,
    }
    let mut group_loops: Vec<GroupLoops> = Vec::with_capacity(groups.len());
    for g in &groups {
        if g.tris.len() <= 1 || g.mat.tex_id.is_some() {
            // Single-triangle group: its single boundary loop is just its 3 vertices
            let wt = &wtris[g.tris[0]];
            group_loops.push(GroupLoops {
                loops: Some(vec![vec![wt.v[0], wt.v[1], wt.v[2]]]),
            });
            continue;
        }
        let loops = extract_plane_boundary_loops(g, &wtris, &verts, eps);
        group_loops.push(GroupLoops { loops });
    }

    // 4. Identify globally collinear boundary vertices (removable ONLY if collinear on EVERY touching group!)
    //    This removes spurious BSP split vertices on straight creases with ZERO T-junctions.
    let mut v_pinned = vec![false; verts.len()];
    let mut v_seen = vec![false; verts.len()];
    let mut v_dir: Vec<Option<Vec3>> = vec![None; verts.len()];
    let col_dist_eps = (eps * 0.5).max(5e-5);

    for (gi, gl) in group_loops.iter().enumerate() {
        let Some(ref loops) = gl.loops else {
            // If a group failed loop extraction and will fall back to raw tris, pin all its vertices!
            for &ti in &groups[gi].tris {
                for &v in &wtris[ti].v {
                    v_pinned[v] = true;
                }
            }
            continue;
        };
        for lp in loops {
            let m = lp.len();
            if m < 3 {
                for &v in lp {
                    v_pinned[v] = true;
                }
                continue;
            }
            // Pin any vertex appearing multiple times in the same loop (pinch vertex)
            let mut local_seen: HashSet<usize> = HashSet::with_capacity(m);
            for &v in lp {
                if !local_seen.insert(v) {
                    v_pinned[v] = true;
                }
            }
            for i in 0..m {
                let prev = lp[(i + m - 1) % m];
                let curr = lp[i];
                let next = lp[(i + 1) % m];
                v_seen[curr] = true;
                if v_pinned[curr] {
                    continue;
                }
                let e_in = verts[curr] - verts[prev];
                let e_out = verts[next] - verts[curr];
                let l_in = e_in.len();
                let l_out = e_out.len();
                if l_in < 1e-8 || l_out < 1e-8 {
                    continue;
                }
                let d_in = e_in / l_in;
                let d_out = e_out / l_out;
                if d_in.dot(d_out) < 0.9999 {
                    v_pinned[curr] = true;
                    continue;
                }
                let span = verts[next] - verts[prev];
                let span_l = span.len();
                if span_l < 1e-8 || e_in.cross(span).len() / span_l > col_dist_eps {
                    v_pinned[curr] = true;
                    continue;
                }
                // All incident loops must run along the same undirected line through `curr`
                if let Some(ref_d) = v_dir[curr] {
                    if d_in.dot(ref_d).abs() < 0.9999 {
                        v_pinned[curr] = true;
                    }
                } else {
                    v_dir[curr] = Some(d_in);
                }
            }
        }
    }

    let removable: Vec<bool> = (0..verts.len())
        .map(|v| v_seen[v] && !v_pinned[v])
        .collect();

    // 5. Re-triangulate each coplanar group cleanly, with strict area & winding fallback guard
    let mut out = Mesh::new();
    out.part_bounds = mesh.part_bounds.clone();
    out.colliders = mesh.colliders.clone();
    out.nodes = mesh.nodes.clone();
    out.sockets = mesh.sockets.clone();
    out.actions = mesh.actions.clone();
    out.bones = mesh.bones.clone();
    out.morphs = mesh.morphs.clone();
    out.tag_names = mesh.tag_names.clone();
    out.textures = mesh.textures.clone();

    for (gi, g) in groups.iter().enumerate() {
        let mut simplified_tris: Option<Vec<[usize; 3]>> = None;
        if g.tris.len() > 1 && g.mat.tex_id.is_none() {
            if let Some(ref raw_loops) = group_loops[gi].loops {
                // Strip globally removable collinear vertices from each loop
                let mut cleaned_loops: Vec<Vec<usize>> = Vec::with_capacity(raw_loops.len());
                let mut loops_ok = true;
                for lp in raw_loops {
                    let mut cl: Vec<usize> = lp.iter().copied().filter(|&v| !removable[v]).collect();
                    // Deduplicate consecutive identical vertices
                    cl.dedup();
                    while cl.len() >= 2 && cl[0] == *cl.last().unwrap() {
                        cl.pop();
                    }
                    if cl.len() < 3 {
                        loops_ok = false;
                        break;
                    }
                    cleaned_loops.push(cl);
                }
                if loops_ok {
                    if let Some(tris_idx) = triangulate_plane_loops(g, &cleaned_loops, &verts) {
                        // Self-verification: exact outward orientation, area match, and non-increasing tri count
                        if !tris_idx.is_empty() && tris_idx.len() <= g.tris.len() {
                            let mut new_area = 0.0f32;
                            let mut valid = true;
                            for &[ia, ib, ic] in &tris_idx {
                                let cr = (verts[ib] - verts[ia]).cross(verts[ic] - verts[ia]);
                                let a2 = cr.len();
                                if a2 < 1e-10 || cr.dot(g.n) <= 0.0 {
                                    valid = false;
                                    break;
                                }
                                new_area += a2 * 0.5;
                            }
                            if valid && (new_area - g.total_area).abs() <= g.total_area * 0.01 + 1e-5 {
                                simplified_tris = Some(tris_idx);
                            }
                        }
                    }
                }
            }
        }

        if let Some(tris_idx) = simplified_tris {
            let tmpl = &mesh.tris[g.sample_tri];
            for [ia, ib, ic] in tris_idx {
                let a = verts[ia];
                let b = verts[ib];
                let c = verts[ic];
                let n = (b - a).cross(c - a).normalized();
                out.tris.push(Triangle {
                    a,
                    b,
                    c,
                    na: n,
                    nb: n,
                    nc: n,
                    face_normal: n,
                    uv: tmpl.uv,
                    uv_b: tmpl.uv,
                    uv_c: tmpl.uv,
                    is_translucent: tmpl.is_translucent,
                    tex_id: tmpl.tex_id,
                    swatch_id: tmpl.swatch_id,
                    rigid_bone: tmpl.rigid_bone,
                    part_tag: tmpl.part_tag,
                    ao: [1.0; 3],
                });
            }
        } else {
            // Fallback: emit original triangles unchanged
            for &ti in &g.tris {
                out.tris.push(mesh.tris[wtris[ti].orig_idx]);
            }
        }
    }

    out
}

#[inline]
fn project_2d(p: Vec3, origin: Vec3, u_ax: Vec3, v_ax: Vec3) -> Vec2 {
    let rel = p - origin;
    Vec2::new(rel.dot(u_ax), rel.dot(v_ax))
}

fn signed_area_loop_2d(lp: &[usize], pts2d: &HashMap<usize, Vec2>) -> f32 {
    let n = lp.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0f32;
    for i in 0..n {
        let p0 = pts2d[&lp[i]];
        let p1 = pts2d[&lp[(i + 1) % n]];
        a += p0.perp_dot(p1);
    }
    0.5 * a
}

fn cancel_half_edges(edges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut counts: HashMap<(usize, usize), usize> = HashMap::with_capacity(edges.len());
    for &(u, v) in edges {
        if u == v {
            continue;
        }
        if let Some(rev) = counts.get_mut(&(v, u)) {
            if *rev > 0 {
                *rev -= 1;
                if *rev == 0 {
                    counts.remove(&(v, u));
                }
                continue;
            }
        }
        *counts.entry((u, v)).or_insert(0) += 1;
    }
    let mut out = Vec::with_capacity(counts.len());
    for ((u, v), cnt) in counts {
        for _ in 0..cnt {
            out.push((u, v));
        }
    }
    out
}

fn extract_plane_boundary_loops(
    g: &PlaneGroup,
    wtris: &[WTri],
    verts: &[Vec3],
    eps: f32,
) -> Option<Vec<Vec<usize>>> {
    // Gather directed half-edges and unique vertices in this plane group
    let mut raw_edges = Vec::with_capacity(g.tris.len() * 3);
    let mut vset: HashSet<usize> = HashSet::with_capacity(g.tris.len() * 2);
    for &ti in &g.tris {
        let [a, b, c] = wtris[ti].v;
        raw_edges.push((a, b));
        raw_edges.push((b, c));
        raw_edges.push((c, a));
        vset.insert(a);
        vset.insert(b);
        vset.insert(c);
    }

    // Pass A: cancel exact opposite interior edges in O(E)
    let mut rem = cancel_half_edges(&raw_edges);
    if rem.is_empty() {
        return None;
    }

    // Project group vertices to 2D on the plane
    let mut pts2d: HashMap<usize, Vec2> = HashMap::with_capacity(vset.len());
    let mut vlist: Vec<(usize, Vec2)> = Vec::with_capacity(vset.len());
    for &vi in &vset {
        let p2 = project_2d(verts[vi], g.origin, g.u_ax, g.v_ax);
        pts2d.insert(vi, p2);
        vlist.push((vi, p2));
    }

    // Pass B: split any remaining edge that passes through another vertex of this plane group (resolves BSP T-junctions!)
    let t_eps = (eps * 1.5).max(1.5e-4);
    let t_eps_sq = t_eps * t_eps;
    let mut split_edges = Vec::with_capacity(rem.len());
    let mut any_split = false;
    for &(u, v) in &rem {
        let pu = pts2d[&u];
        let pv = pts2d[&v];
        let d = pv - pu;
        let len_sq = d.x * d.x + d.y * d.y;
        if len_sq < 1e-12 {
            continue;
        }
        let min_x = pu.x.min(pv.x) - t_eps;
        let max_x = pu.x.max(pv.x) + t_eps;
        let min_y = pu.y.min(pv.y) - t_eps;
        let max_y = pu.y.max(pv.y) + t_eps;

        let mut mids: Vec<(f32, usize)> = Vec::new();
        for &(w, pw) in &vlist {
            if w == u || w == v {
                continue;
            }
            if pw.x < min_x || pw.x > max_x || pw.y < min_y || pw.y > max_y {
                continue;
            }
            let r = pw - pu;
            let t = (r.x * d.x + r.y * d.y) / len_sq;
            if t <= 1e-4 || t >= 1.0 - 1e-4 {
                continue;
            }
            let proj = Vec2::new(pu.x + d.x * t, pu.y + d.y * t);
            let diff = pw - proj;
            if diff.x * diff.x + diff.y * diff.y <= t_eps_sq {
                mids.push((t, w));
            }
        }
        if mids.is_empty() {
            split_edges.push((u, v));
        } else {
            any_split = true;
            mids.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut prev = u;
            for (_, w) in mids {
                split_edges.push((prev, w));
                prev = w;
            }
            split_edges.push((prev, v));
        }
    }
    if any_split {
        rem = cancel_half_edges(&split_edges);
    }
    if rem.is_empty() {
        return None;
    }

    // Verify Eulerian balance (in_deg == out_deg at every boundary vertex)
    let mut out_adj: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut in_deg: HashMap<usize, usize> = HashMap::new();
    for &(u, v) in &rem {
        out_adj.entry(u).or_default().push(v);
        *in_deg.entry(v).or_insert(0) += 1;
    }
    for (&v, outs) in &out_adj {
        if in_deg.get(&v).copied().unwrap_or(0) != outs.len() {
            return None;
        }
    }
    if in_deg.len() != out_adj.len() {
        return None;
    }

    // Trace closed directed loops (using sharpest right-turn disambiguation at pinch vertices)
    let mut loops: Vec<Vec<usize>> = Vec::new();
    let mut start_keys: Vec<usize> = out_adj.keys().copied().collect();
    start_keys.sort_unstable();

    for start in start_keys {
        while let Some(next_v) = out_adj.get_mut(&start).and_then(|list| {
            if list.is_empty() {
                None
            } else {
                Some(list.remove(0))
            }
        }) {
            let mut lp = vec![start];
            let mut prev = start;
            let mut curr = next_v;
            let mut guard = 0usize;
            let max_steps = rem.len() + 2;
            while curr != start && guard < max_steps {
                guard += 1;
                lp.push(curr);
                let Some(cands) = out_adj.get_mut(&curr) else {
                    return None;
                };
                if cands.is_empty() {
                    return None;
                }
                let chosen_idx = if cands.len() == 1 {
                    0
                } else {
                    // Pick candidate making the smallest positive turn (keeps interior to the left)
                    let p_prev = pts2d[&prev];
                    let p_curr = pts2d[&curr];
                    let in_ang = (p_prev.y - p_curr.y).atan2(p_prev.x - p_curr.x);
                    let mut best_i = 0usize;
                    let mut best_ang = f32::INFINITY;
                    for (ci, &cand) in cands.iter().enumerate() {
                        let p_next = pts2d[&cand];
                        let out_ang = (p_next.y - p_curr.y).atan2(p_next.x - p_curr.x);
                        let mut turn = out_ang - in_ang;
                        while turn <= 0.0 {
                            turn += std::f32::consts::TAU;
                        }
                        if turn < best_ang {
                            best_ang = turn;
                            best_i = ci;
                        }
                    }
                    best_i
                };
                let nxt = cands.remove(chosen_idx);
                prev = curr;
                curr = nxt;
            }
            if curr != start || lp.len() < 3 {
                return None;
            }
            if signed_area_loop_2d(&lp, &pts2d).abs() > 1e-10 {
                loops.push(lp);
            }
        }
    }

    if loops.is_empty() {
        None
    } else {
        Some(loops)
    }
}

fn point_in_poly_2d(p: Vec2, poly: &[usize], pts2d: &HashMap<usize, Vec2>) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = pts2d[&poly[i]];
        let pj = pts2d[&poly[j]];
        if ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_in_tri_2d_inclusive(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c0 = (b - a).perp_dot(p - a);
    let c1 = (c - b).perp_dot(p - b);
    let c2 = (a - c).perp_dot(p - c);
    c0 >= -1e-7 && c1 >= -1e-7 && c2 >= -1e-7
}

fn bridge_hole_into_outer(
    outer: &[usize],
    hole: &[usize],
    pts2d: &HashMap<usize, Vec2>,
) -> Option<Vec<usize>> {
    // Find rightmost vertex M of the hole
    let mut h_idx = 0usize;
    let mut m_pt = pts2d[&hole[0]];
    for (i, &vi) in hole.iter().enumerate().skip(1) {
        let p = pts2d[&vi];
        if p.x > m_pt.x || ((p.x - m_pt.x).abs() < 1e-7 && p.y > m_pt.y) {
            h_idx = i;
            m_pt = p;
        }
    }

    // If hole shares exact vertex with outer, splice directly
    if let Some(o_idx) = outer.iter().position(|&v| v == hole[h_idx]) {
        let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
        merged.extend_from_slice(&outer[..=o_idx]);
        merged.extend_from_slice(&hole[h_idx..]);
        merged.extend_from_slice(&hole[..=h_idx]);
        merged.extend_from_slice(&outer[o_idx..]);
        return Some(merged);
    }

    // Shoot horizontal ray +X from M against outer polygon edges
    let on = outer.len();
    let mut best_ix = f32::INFINITY;
    let mut hit_edge: Option<(usize, usize)> = None;
    let mut exact_vert: Option<usize> = None;

    for i in 0..on {
        let j = (i + 1) % on;
        let a = pts2d[&outer[i]];
        let b = pts2d[&outer[j]];
        // Check exact vertex hit
        if (a.y - m_pt.y).abs() < 1e-7 && a.x >= m_pt.x - 1e-7 {
            if a.x < best_ix {
                best_ix = a.x;
                exact_vert = Some(i);
                hit_edge = Some((i, j));
            }
        }
        // Check edge crossing M.y (outer is CCW so interior is on the left; edges going upward cross to the right)
        let straddles = (a.y <= m_pt.y && b.y > m_pt.y) || (b.y <= m_pt.y && a.y > m_pt.y);
        if straddles {
            let dy = b.y - a.y;
            if dy.abs() > 1e-10 {
                let t = (m_pt.y - a.y) / dy;
                let ix = a.x + t * (b.x - a.x);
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
        let pa = pts2d[&outer[ei]];
        let pb = pts2d[&outer[ej]];
        let mut cand_idx = if pa.x >= pb.x { ei } else { ej };
        let mut p_pt = pts2d[&outer[cand_idx]];

        // Check if any reflex vertex of `outer` lies inside triangle (M, I, P)
        let mut best_slope = f32::INFINITY;
        let mut best_dist = f32::INFINITY;
        let mut found_reflex = false;
        let tri_area = (i_pt - m_pt).perp_dot(p_pt - m_pt);
        let (t0, t1, t2) = if tri_area >= 0.0 {
            (m_pt, i_pt, p_pt)
        } else {
            (m_pt, p_pt, i_pt)
        };

        for k in 0..on {
            if k == cand_idx {
                continue;
            }
            let r_pt = pts2d[&outer[k]];
            if (r_pt - p_pt).len() < 1e-7 || (r_pt - m_pt).len() < 1e-7 {
                continue;
            }
            let prev_pt = pts2d[&outer[(k + on - 1) % on]];
            let next_pt = pts2d[&outer[(k + 1) % on]];
            // Reflex vertex in CCW outer polygon has cross < 0
            if (r_pt - prev_pt).perp_dot(next_pt - r_pt) >= -1e-7 {
                continue;
            }
            if tri_area.abs() > 1e-10 && point_in_tri_2d_inclusive(r_pt, t0, t1, t2) {
                let dx = (r_pt.x - m_pt.x).max(1e-9);
                let slope = (r_pt.y - m_pt.y).abs() / dx;
                let dist = (r_pt - m_pt).len();
                if !found_reflex
                    || slope < best_slope - 1e-6
                    || ((slope - best_slope).abs() <= 1e-6 && dist < best_dist)
                {
                    found_reflex = true;
                    best_slope = slope;
                    best_dist = dist;
                    cand_idx = k;
                    p_pt = r_pt;
                }
            }
        }
        let _ = p_pt;
        cand_idx
    };

    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    merged.extend_from_slice(&outer[..=p_idx]);
    merged.extend_from_slice(&hole[h_idx..]);
    merged.extend_from_slice(&hole[..=h_idx]);
    merged.extend_from_slice(&outer[p_idx..]);
    Some(merged)
}

fn ear_clip_polygon_2d(poly: &[usize], pts2d: &HashMap<usize, Vec2>) -> Option<Vec<[usize; 3]>> {
    if poly.len() < 3 {
        return None;
    }
    let mut idx: Vec<usize> = poly.to_vec();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(idx.len().saturating_sub(2));
    let mut guard = 0usize;
    let max_iter = idx.len() * idx.len() + 32;

    while idx.len() > 3 && guard < max_iter {
        guard += 1;
        let m = idx.len();

        // Remove immediate zero-length backtrack spikes from bridge edges (`a -> b -> a`)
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

        // Find highest-quality valid convex ear
        let mut best_k: Option<usize> = None;
        let mut best_q = -1.0f32;
        for k in 0..m {
            let i0 = idx[(k + m - 1) % m];
            let i1 = idx[k];
            let i2 = idx[(k + 1) % m];
            let a = pts2d[&i0];
            let b = pts2d[&i1];
            let c = pts2d[&i2];
            let area2 = (b - a).perp_dot(c - a);
            if area2 <= 1e-10 {
                continue;
            }
            let mut blocked = false;
            for &other in &idx {
                if other == i0 || other == i1 || other == i2 {
                    continue;
                }
                let po = pts2d[&other];
                // Skip duplicate bridge vertex coordinates matching the ear corners
                if (po - a).len() < 1e-7 || (po - b).len() < 1e-7 || (po - c).len() < 1e-7 {
                    continue;
                }
                if point_in_tri_2d_inclusive(po, a, b, c) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                let d0 = b - a;
                let d1 = c - b;
                let d2 = a - c;
                let denom = (d0.x * d0.x + d0.y * d0.y)
                    + (d1.x * d1.x + d1.y * d1.y)
                    + (d2.x * d2.x + d2.y * d2.y);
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
            // Try removing a collinear vertex (area2 ~ 0) so bridged polygons can progress
            let mut removed_col = false;
            for k in 0..m {
                let i0 = idx[(k + m - 1) % m];
                let i1 = idx[k];
                let i2 = idx[(k + 1) % m];
                let a = pts2d[&i0];
                let b = pts2d[&i1];
                let c = pts2d[&i2];
                if (b - a).perp_dot(c - a).abs() <= 1e-9 && (b - a).dot(c - b) >= -1e-9 {
                    idx.remove(k);
                    removed_col = true;
                    break;
                }
            }
            if !removed_col {
                return None;
            }
        }
    }

    if idx.len() == 3 {
        let a = pts2d[&idx[0]];
        let b = pts2d[&idx[1]];
        let c = pts2d[&idx[2]];
        if (b - a).perp_dot(c - a) > 1e-10 {
            tris.push([idx[0], idx[1], idx[2]]);
        }
    }
    if tris.is_empty() {
        None
    } else {
        Some(tris)
    }
}

fn triangulate_plane_loops(
    g: &PlaneGroup,
    loops: &[Vec<usize>],
    verts: &[Vec3],
) -> Option<Vec<[usize; 3]>> {
    let mut pts2d: HashMap<usize, Vec2> = HashMap::new();
    for lp in loops {
        for &vi in lp {
            pts2d
                .entry(vi)
                .or_insert_with(|| project_2d(verts[vi], g.origin, g.u_ax, g.v_ax));
        }
    }

    let mut outers: Vec<(Vec<usize>, f32)> = Vec::new();
    let mut holes: Vec<Vec<usize>> = Vec::new();
    for lp in loops {
        let area = signed_area_loop_2d(lp, &pts2d);
        if area > 1e-10 {
            outers.push((lp.clone(), area));
        } else if area < -1e-10 {
            holes.push(lp.clone());
        }
    }
    if outers.is_empty() {
        return None;
    }

    // Assign each hole to its smallest enclosing outer loop
    let mut outer_holes: Vec<Vec<Vec<usize>>> = vec![Vec::new(); outers.len()];
    for h in holes {
        let mut best_oi: Option<usize> = None;
        let mut best_area = f32::INFINITY;
        // Pick a test point on the hole: prefer a vertex not shared with outer, or slightly nudged edge midpoint
        let p0 = pts2d[&h[0]];
        let p1 = pts2d[&h[1]];
        let mid = (p0 + p1) * 0.5;
        let edge_dir = (p1 - p0).normalized();
        // Hole is CW so outward (into parent outer polygon) is (-ey, ex)
        let probe = mid + Vec2::new(-edge_dir.y, edge_dir.x) * 1e-4;
        for (oi, (olp, oarea)) in outers.iter().enumerate() {
            let contains = point_in_poly_2d(probe, olp, &pts2d) || point_in_poly_2d(p0, olp, &pts2d);
            if contains && *oarea < best_area {
                best_area = *oarea;
                best_oi = Some(oi);
            }
        }
        let oi = best_oi?;
        outer_holes[oi].push(h);
    }

    let mut all_tris: Vec<[usize; 3]> = Vec::new();
    for (oi, (mut outer, _)) in outers.into_iter().enumerate() {
        let mut hs = std::mem::take(&mut outer_holes[oi]);
        // Sort holes by descending max X (Eberly's rule)
        hs.sort_by(|a, b| {
            let max_a = a.iter().map(|v| pts2d[v].x).fold(f32::NEG_INFINITY, f32::max);
            let max_b = b.iter().map(|v| pts2d[v].x).fold(f32::NEG_INFINITY, f32::max);
            max_b.total_cmp(&max_a)
        });
        for h in hs {
            outer = bridge_hole_into_outer(&outer, &h, &pts2d)?;
        }
        let tris = ear_clip_polygon_2d(&outer, &pts2d)?;
        all_tris.extend(tris);
    }

    Some(all_tris)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::palette::ResolvedMat;
    use crate::mesh::primitives::{build_box, FaceMats};

    #[test]
    fn csg_subtract_preserves_cutter_material() {
        let mat_a = ResolvedMat { uv: Vec2::new(0.1, 0.1), is_translucent: false, swatch_id: None };
        let mat_b = ResolvedMat { uv: Vec2::new(0.8, 0.8), is_translucent: false, swatch_id: None };
        let mut a = build_box(Vec3::new(2.0, 2.0, 2.0), Vec2::new(1.0, 1.0), Vec2::ZERO, 0.0, mat_a, &FaceMats::default());
        let mut b = build_box(Vec3::new(1.0, 1.0, 3.0), Vec2::new(1.0, 1.0), Vec2::ZERO, 0.0, mat_b, &FaceMats::default());
        a.translate(Vec3::new(0.0, 1.0, 0.0));
        b.translate(Vec3::new(0.0, 1.2, 0.0));

        let res = apply_csg(&a, &b, CsgOp::Subtract);
        assert!(res.tris.len() > 12);
        let has_a = res.tris.iter().any(|t| (t.uv.x - 0.1).abs() < 1e-4);
        let has_b = res.tris.iter().any(|t| (t.uv.x - 0.8).abs() < 1e-4);
        assert!(has_a && has_b, "expected both outer body and carved inner cutter materials");
    }
}
