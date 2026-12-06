//! BVH-accelerated baked per-vertex Ambient Occlusion (AO) for `.mdl` meshes.
//!
//! Traces cosine-weighted hemisphere rays from each welded `(position, normal)` vertex
//! against all opaque geometry in the flattened scene (root + child nodes) and writes
//! `[ao_a, ao_b, ao_c]` into `Triangle::ao` for glTF `COLOR_0` export & software PBR preview.

use std::collections::HashMap;

use crate::common::math::{Aabb, Mat4, Vec3};
use crate::mesh::geom::{ChildNodeMesh, Mesh, Triangle};

#[derive(Debug, Clone, Copy)]
pub struct AoOptions {
    /// Number of cosine-weighted hemisphere rays per unique vertex (default 24).
    pub samples: usize,
    /// Max occlusion ray distance in world units (`<= 0.0` = auto from scene diagonal).
    pub radius: f32,
    /// Occlusion strength multiplier in `[0.0..1.5]` (default `0.68`).
    pub strength: f32,
    /// Minimum AO floor in `[0.05..0.95]` so deep crevices keep readable color (default `0.24`).
    pub min_ao: f32,
}

impl Default for AoOptions {
    fn default() -> Self {
        Self {
            samples: 24,
            radius: 0.0, // auto
            strength: 0.68,
            min_ao: 0.24,
        }
    }
}

#[derive(Clone, Copy)]
struct OccTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    centroid: Vec3,
    bounds: Aabb,
}

#[derive(Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    first: u32,
    count: u32, // >0 = leaf, 0 = internal (left = first, right = first + 1)
}

struct SceneBvh {
    tris: Vec<OccTri>,
    nodes: Vec<BvhNode>,
}

impl SceneBvh {
    fn build(mut tris: Vec<OccTri>) -> Self {
        let mut nodes = Vec::with_capacity(tris.len().max(1) * 2);
        if tris.is_empty() {
            return Self { tris, nodes };
        }
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            first: 0,
            count: tris.len() as u32,
        });
        Self::subdivide(&mut tris, &mut nodes, 0, 0);
        Self { tris, nodes }
    }

    fn compute_bounds(tris: &[OccTri]) -> Aabb {
        let mut bb = Aabb::empty();
        for t in tris {
            bb.expand_aabb(&t.bounds);
        }
        bb
    }

    fn subdivide(tris: &mut [OccTri], nodes: &mut Vec<BvhNode>, node_idx: usize, depth: usize) {
        let first = nodes[node_idx].first as usize;
        let count = nodes[node_idx].count as usize;
        let bounds = Self::compute_bounds(&tris[first..first + count]);
        nodes[node_idx].bounds = bounds;

        if count <= 8 || depth >= 28 {
            return;
        }
        let mut cbb = Aabb::empty();
        for t in &tris[first..first + count] {
            cbb.expand(t.centroid);
        }
        let ext = cbb.size();
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let axis_val = |v: Vec3| match axis {
            0 => v.x,
            1 => v.y,
            _ => v.z,
        };
        let ext_a = axis_val(ext);
        if ext_a < 1e-6 {
            return;
        }
        let mid = 0.5 * (axis_val(cbb.min) + axis_val(cbb.max));

        // Partition in place around centroid midpoint
        let slice = &mut tris[first..first + count];
        let mut i = 0usize;
        let mut j = slice.len();
        while i < j {
            if axis_val(slice[i].centroid) < mid {
                i += 1;
            } else {
                j -= 1;
                slice.swap(i, j);
            }
        }
        let left_count = if i == 0 || i == count { count / 2 } else { i };
        let right_count = count - left_count;

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            first: first as u32,
            count: left_count as u32,
        });
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            first: (first + left_count) as u32,
            count: right_count as u32,
        });
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;

        Self::subdivide(tris, nodes, left_idx, depth + 1);
        Self::subdivide(tris, nodes, left_idx + 1, depth + 1);
    }

    #[inline]
    fn ray_aabb(orig: Vec3, inv_dir: Vec3, bb: &Aabb, t_min: f32, t_max: f32) -> bool {
        let tx1 = (bb.min.x - orig.x) * inv_dir.x;
        let tx2 = (bb.max.x - orig.x) * inv_dir.x;
        let mut tmin = tx1.min(tx2).max(t_min);
        let mut tmax = tx1.max(tx2).min(t_max);

        let ty1 = (bb.min.y - orig.y) * inv_dir.y;
        let ty2 = (bb.max.y - orig.y) * inv_dir.y;
        tmin = tmin.max(ty1.min(ty2));
        tmax = tmax.min(ty1.max(ty2));

        let tz1 = (bb.min.z - orig.z) * inv_dir.z;
        let tz2 = (bb.max.z - orig.z) * inv_dir.z;
        tmin = tmin.max(tz1.min(tz2));
        tmax = tmax.min(tz1.max(tz2));

        tmax >= tmin
    }

    /// Return closest hit distance in `(t_min, max_dist)` if any opaque triangle occludes the ray.
    fn trace_closest(&self, orig: Vec3, dir: Vec3, t_min: f32, max_dist: f32) -> Option<f32> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        let mut best_t = max_dist;
        let mut hit = false;
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp]];
            if !Self::ray_aabb(orig, inv_dir, &n.bounds, t_min, best_t) {
                continue;
            }
            if n.count > 0 {
                let start = n.first as usize;
                let end = start + n.count as usize;
                for t in &self.tris[start..end] {
                    let h = dir.cross(t.e2);
                    let a = t.e1.dot(h);
                    if a.abs() < 1e-8 {
                        continue;
                    }
                    let f = 1.0 / a;
                    let s = orig - t.a;
                    let u = f * s.dot(h);
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = s.cross(t.e1);
                    let v = f * dir.dot(q);
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let dist = f * t.e2.dot(q);
                    if dist > t_min && dist < best_t {
                        best_t = dist;
                        hit = true;
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = n.first as usize;
                stack[sp + 1] = n.first as usize + 1;
                sp += 2;
            }
        }
        if hit { Some(best_t) } else { None }
    }
}

fn collect_occluders(tris: &[Triangle], xform: Mat4, out: &mut Vec<OccTri>) {
    for t in tris {
        if t.is_translucent {
            continue;
        }
        let a = xform.transform_point(t.a);
        let b = xform.transform_point(t.b);
        let c = xform.transform_point(t.c);
        let e1 = b - a;
        let e2 = c - a;
        if e1.cross(e2).len_sq() < 1e-12 {
            continue;
        }
        let mut bb = Aabb::empty();
        bb.expand(a);
        bb.expand(b);
        bb.expand(c);
        out.push(OccTri {
            a,
            e1,
            e2,
            centroid: (a + b + c) * (1.0 / 3.0),
            bounds: bb,
        });
    }
}

fn collect_node_occluders(node: &ChildNodeMesh, parent: Mat4, out: &mut Vec<OccTri>) {
    let mat = parent.mul(Mat4::from_trs(node.translation, node.rotation_deg, node.scale));
    collect_occluders(&node.tris, mat, out);
    for ch in &node.children {
        collect_node_occluders(ch, mat, out);
    }
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

#[inline]
fn hash_vertex(p: Vec3, n: Vec3) -> f32 {
    let mut h = ((p.x * 1000.0).round() as i32 as u32).wrapping_mul(73856093)
        ^ ((p.y * 1000.0).round() as i32 as u32).wrapping_mul(19349663)
        ^ ((p.z * 1000.0).round() as i32 as u32).wrapping_mul(83492791)
        ^ ((n.x * 200.0).round() as i32 as u32).wrapping_mul(2654435761);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

fn eval_vertex_ao(
    bvh: &SceneBvh,
    pos: Vec3,
    normal: Vec3,
    inward_bias: Vec3,
    samples: usize,
    radius: f32,
    strength: f32,
    min_ao: f32,
) -> f32 {
    let n = normal.normalized();
    if n.len_sq() < 0.5 {
        return 1.0;
    }
    let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t_vec = up.cross(n).normalized();
    let b_vec = n.cross(t_vec).normalized();
    let eps = (radius * 0.005).clamp(2e-4, 0.015);
    let bias_dir = if inward_bias.len_sq() > 1e-8 {
        inward_bias.normalized()
    } else {
        Vec3::ZERO
    };
    // Slight normal + averaged inward-face offset prevents coplanar rays at perpendicular
    // floor/wall contact edges from starting at t=0 and punching through the contact plane.
    let orig = pos + n * eps + bias_dir * (eps * 0.85);
    let jitter = hash_vertex(pos, n);

    let mut occ = 0.0f32;
    let inv_s = 1.0 / samples.max(1) as f32;
    for i in 0..samples {
        // Cosine-weighted hemisphere via Hammersley (u1 = angle, u2 = sin^2 theta)
        let u1 = (i as f32 + 0.5) * inv_s;
        let u2 = radical_inverse_vdc(i as u32);
        let r = (u2 * 0.96).sqrt(); // stay slightly above grazing horizon to prevent coplanar acne
        let phi = std::f32::consts::TAU * (u1 + jitter);
        let (sp, cp) = phi.sin_cos();
        let lx = r * cp;
        let ly = r * sp;
        let lz = (1.0 - r * r).max(0.04).sqrt();
        let dir = (t_vec * lx + b_vec * ly + n * lz).normalized();

        if let Some(hit_t) = bvh.trace_closest(orig, dir, eps * 0.25, radius) {
            let falloff = (1.0 - (hit_t / radius).clamp(0.0, 1.0)).powf(1.35);
            occ += falloff;
        }
    }
    let avg_occ = (occ * inv_s).clamp(0.0, 1.0);
    (1.0 - strength * avg_occ).clamp(min_ao, 1.0)
}

fn quant_key(p: Vec3, n: Vec3) -> (i32, i32, i32, i32, i32, i32) {
    (
        (p.x * 2000.0).round() as i32,
        (p.y * 2000.0).round() as i32,
        (p.z * 2000.0).round() as i32,
        (n.x * 64.0).round() as i32,
        (n.y * 64.0).round() as i32,
        (n.z * 64.0).round() as i32,
    )
}

fn accumulate_inward_bias(
    tris: &[Triangle],
    xform: Mat4,
    inward: &mut HashMap<(i32, i32, i32, i32, i32, i32), Vec3>,
) {
    for t in tris {
        if t.is_translucent {
            continue;
        }
        let pa = xform.transform_point(t.a);
        let pb = xform.transform_point(t.b);
        let pc = xform.transform_point(t.c);
        let cent = (pa + pb + pc) * (1.0 / 3.0);
        let pts = [
            (pa, xform.transform_normal(t.na).normalized()),
            (pb, xform.transform_normal(t.nb).normalized()),
            (pc, xform.transform_normal(t.nc).normalized()),
        ];
        for (p, n) in pts {
            let dir = (cent - p).normalized();
            if dir.len_sq() > 0.5 {
                let key = quant_key(p, n);
                inward
                    .entry(key)
                    .and_modify(|v| *v = *v + dir)
                    .or_insert(dir);
            }
        }
    }
}

fn accumulate_node_inward_bias(
    node: &ChildNodeMesh,
    parent: Mat4,
    inward: &mut HashMap<(i32, i32, i32, i32, i32, i32), Vec3>,
) {
    let mat = parent.mul(Mat4::from_trs(node.translation, node.rotation_deg, node.scale));
    accumulate_inward_bias(&node.tris, mat, inward);
    for ch in &node.children {
        accumulate_node_inward_bias(ch, mat, inward);
    }
}

#[allow(clippy::too_many_arguments)]
fn bake_tris(
    tris: &mut [Triangle],
    xform: Mat4,
    bvh: &SceneBvh,
    inward: &HashMap<(i32, i32, i32, i32, i32, i32), Vec3>,
    cache: &mut HashMap<(i32, i32, i32, i32, i32, i32), f32>,
    samples: usize,
    radius: f32,
    strength: f32,
    min_ao: f32,
) {
    for t in tris.iter_mut() {
        if t.is_translucent {
            t.ao = [1.0; 3];
            continue;
        }
        let pts = [
            (xform.transform_point(t.a), xform.transform_normal(t.na).normalized()),
            (xform.transform_point(t.b), xform.transform_normal(t.nb).normalized()),
            (xform.transform_point(t.c), xform.transform_normal(t.nc).normalized()),
        ];
        for (k, (p, n)) in pts.into_iter().enumerate() {
            let key = quant_key(p, n);
            let bias = inward.get(&key).copied().unwrap_or(Vec3::ZERO);
            let val = *cache.entry(key).or_insert_with(|| {
                eval_vertex_ao(bvh, p, n, bias, samples, radius, strength, min_ao)
            });
            t.ao[k] = val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bake_node_recursive(
    node: &mut ChildNodeMesh,
    parent: Mat4,
    bvh: &SceneBvh,
    inward: &HashMap<(i32, i32, i32, i32, i32, i32), Vec3>,
    cache: &mut HashMap<(i32, i32, i32, i32, i32, i32), f32>,
    samples: usize,
    radius: f32,
    strength: f32,
    min_ao: f32,
) {
    let mat = parent.mul(Mat4::from_trs(node.translation, node.rotation_deg, node.scale));
    bake_tris(&mut node.tris, mat, bvh, inward, cache, samples, radius, strength, min_ao);
    for ch in &mut node.children {
        bake_node_recursive(ch, mat, bvh, inward, cache, samples, radius, strength, min_ao);
    }
}

/// Bake per-vertex ambient occlusion across the entire `mesh` (root + child nodes)
/// using a fast flat AABB BVH over all opaque triangles.
pub fn bake_mesh_ao(mesh: &mut Mesh, opts: &AoOptions) {
    let mut occ_tris = Vec::with_capacity(mesh.total_visual_tris());
    collect_occluders(&mesh.tris, Mat4::IDENTITY, &mut occ_tris);
    for node in &mesh.nodes {
        collect_node_occluders(node, Mat4::IDENTITY, &mut occ_tris);
    }
    if occ_tris.is_empty() {
        mesh.has_baked_ao = true;
        return;
    }

    let bb = mesh.compute_bounds();
    let diag = if bb.is_valid() { bb.size().len() } else { 2.0 };
    let radius = if opts.radius > 1e-4 {
        opts.radius
    } else {
        (diag * 0.16).clamp(0.30, 1.80)
    };
    let samples = opts.samples.clamp(4, 128);
    let strength = opts.strength.clamp(0.0, 1.5);
    let min_ao = opts.min_ao.clamp(0.05, 0.95);

    let bvh = SceneBvh::build(occ_tris);
    let mut inward: HashMap<(i32, i32, i32, i32, i32, i32), Vec3> = HashMap::new();
    accumulate_inward_bias(&mesh.tris, Mat4::IDENTITY, &mut inward);
    for node in &mesh.nodes {
        accumulate_node_inward_bias(node, Mat4::IDENTITY, &mut inward);
    }
    let mut cache: HashMap<(i32, i32, i32, i32, i32, i32), f32> = HashMap::new();

    bake_tris(
        &mut mesh.tris,
        Mat4::IDENTITY,
        &bvh,
        &inward,
        &mut cache,
        samples,
        radius,
        strength,
        min_ao,
    );
    for node in &mut mesh.nodes {
        bake_node_recursive(
            node,
            Mat4::IDENTITY,
            &bvh,
            &inward,
            &mut cache,
            samples,
            radius,
            strength,
            min_ao,
        );
    }
    mesh.has_baked_ao = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::math::Vec2;
    use crate::mesh::palette::ResolvedMat;
    use crate::mesh::primitives::{build_box, FaceMats};

    #[test]
    fn concave_corner_gets_darker_ao_than_exposed_roof() {
        let mat = ResolvedMat { uv: Vec2::new(0.5, 0.5), is_translucent: false, swatch_id: None };
        let mut m = Mesh::new();
        // Floor slab + vertical back wall forming an L-shaped interior corner at y=0.2, z=0.0
        let mut floor = build_box(Vec3::new(4.0, 0.2, 4.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 0.0), 0.0, mat, &FaceMats::default());
        floor.translate(Vec3::new(0.0, 0.1, 0.0));
        let mut wall = build_box(Vec3::new(2.0, 2.0, 0.2), Vec2::new(1.0, 1.0), Vec2::new(0.0, 0.0), 0.0, mat, &FaceMats::default());
        wall.translate(Vec3::new(0.0, 1.2, -0.5));
        // Subdivide floor along Z so there are vertices right at the wall base (z=-0.4) and far out (z=+1.8)
        m.append_transformed(&floor, Mat4::IDENTITY, None);
        m.append_transformed(&wall, Mat4::IDENTITY, None);

        bake_mesh_ao(&mut m, &AoOptions { samples: 32, radius: 1.5, strength: 0.85, min_ao: 0.15 });
        assert!(m.has_baked_ao);

        // Compare AO on bottom of wall facing +Z (touching floor at y=0.2) vs top of wall (y=2.2)
        let mut corner_ao = Vec::new();
        let mut top_ao = Vec::new();
        for t in &m.tris {
            for (p, &a) in [(t.a, &t.ao[0]), (t.b, &t.ao[1]), (t.c, &t.ao[2])] {
                if t.face_normal.z > 0.9 && p.y < 0.3 {
                    corner_ao.push(a);
                }
                if t.face_normal.y > 0.9 && p.y > 2.1 {
                    top_ao.push(a);
                }
            }
        }
        assert!(!corner_ao.is_empty() && !top_ao.is_empty());
        let avg_corner = corner_ao.iter().sum::<f32>() / corner_ao.len() as f32;
        let avg_top = top_ao.iter().sum::<f32>() / top_ao.len() as f32;
        assert!(
            avg_corner < avg_top - 0.12,
            "expected corner AO ({avg_corner:.3}) noticeably darker than exposed top ({avg_top:.3})"
        );
    }
}
