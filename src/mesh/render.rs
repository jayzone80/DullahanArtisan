use crate::common::font::Canvas;
use crate::common::math::{linear_to_srgb, srgb_to_linear, Aabb, Vec2, Vec3};
use crate::common::png::encode_rgba;
use crate::mesh::anim::{compute_action_bounds, evaluate_pose, AnimAction};
use crate::mesh::geom::{Mesh, TexAlphaMode, Triangle};
use crate::mesh::palette::Palette;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderMode {
    Shaded,
    Matcap,
    Orientation,
    Normals,
    Silhouette,
}

impl RenderMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "shaded" | "pbr" => Ok(Self::Shaded),
            "matcap" | "studio" => Ok(Self::Matcap),
            "orientation" | "backface" | "winding" => Ok(Self::Orientation),
            "normals" | "normal" => Ok(Self::Normals),
            "silhouette" | "sil" => Ok(Self::Silhouette),
            other => Err(format!(
                "unknown --mode '{other}' (valid: shaded, matcap, orientation, normals, silhouette)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareMode {
    SideBySide,
    Overlay,
    Silhouette,
    Contour,
    Wireframe,
    Grid,
}

impl CompareMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "side-by-side" | "side_by_side" | "sbs" => Ok(Self::SideBySide),
            "overlay" => Ok(Self::Overlay),
            "silhouette" | "sil" => Ok(Self::Silhouette),
            "contour" | "edges" | "edge" => Ok(Self::Contour),
            "wire" | "wireframe" => Ok(Self::Wireframe),
            "grid" | "coords" => Ok(Self::Grid),
            other => Err(format!(
                "unknown --compare '{other}' (valid: side-by-side, overlay, silhouette, contour, wire, grid)"
            )),
        }
    }
}

/// Valid vertical field-of-view bounds (degrees) shared across camera projection and PnP solving.
pub const FOV_MIN_DEG: f32 = 3.0;
pub const FOV_MAX_DEG: f32 = 120.0;
const PNP_FREE_FOV_MIN: f32 = 3.0;
const PNP_FREE_FOV_MAX: f32 = 90.0;

#[derive(Debug, Clone)]
pub struct FitLandmark {
    pub label: String,
    pub world: Vec3,
    /// Target normalized 2D reference coordinates in `[0..1]` (`u` left->right, `v` top->bottom).
    pub uv: [f32; 2],
    /// When true, this landmark is excluded from the camera solve and only reported/drawn as a check pin.
    pub verify_only: bool,
}

#[derive(Debug, Clone)]
pub struct FitLandmarkResidual {
    pub label: String,
    pub world: Vec3,
    pub target_uv: [f32; 2],
    pub proj_uv: [f32; 2],
    pub err_px: f32,
    pub verify_only: bool,
}

#[derive(Debug, Clone)]
pub struct PnpSolveResult {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    /// Whether roll was solved (`fit_roll`) or kept at the initial camera's.
    pub roll_free: bool,
    pub fov_deg: f32,
    pub fov_locked: bool,
    pub target: Vec3,
    pub distance: f32,
    pub offset: [f32; 2],
    pub rmse_px: f32,
    pub max_err_px: f32,
    pub verify_rmse_px: Option<f32>,
    pub warnings: Vec<String>,
    pub residuals: Vec<FitLandmarkResidual>,
}

#[derive(Debug, Clone)]
pub struct ProbePoint {
    pub label: String,
    pub world: Vec3,
}

#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub label: String,
    pub world: Vec3,
    pub uv: Option<[f32; 2]>,
    pub px: Option<[f32; 2]>,
    pub depth: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct ColorPickStop {
    pub uv: [f32; 2],
    pub px: [u32; 2],
    pub srgb: [u8; 3],
    pub hex: String,
    /// `[hue 0..360, sat 0..100, val 0..100]`
    pub hsv: [f32; 3],
    /// RMS per-channel sRGB spread across the full patch (`0..255`; high values warn of seams/edges).
    pub std_rgb: f32,
    pub patch_size: u32,
}

#[derive(Debug, Clone)]
pub struct ColorPickResult {
    pub label: String,
    pub stops: Vec<ColorPickStop>,
    /// Ready-to-paste `.pal` hex string (`#rrggbb` or `#c0>#c1>...`).
    pub pal_hex: String,
}

#[derive(Debug, Clone)]
pub struct RefImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    /// Camera roll about the view axis (degrees); positive turns the camera clockwise as seen
    /// from behind it, so the picture's content turns counter-clockwise. 0 = level.
    pub roll_deg: f32,
    pub fov_deg: f32,
    pub fill: f32,
    pub ortho: bool,
    pub target: Option<Vec3>,
    pub distance: Option<f32>,
    pub offset: [f32; 2],
    pub mode: RenderMode,
    pub wireframe: bool,
    pub show_colliders: bool,
    pub show_bones: bool,
    pub show_sockets: bool,
    pub show_lattice: bool,
    pub hud: bool,
    pub bg: [u8; 4],
    pub focus_bounds: Option<Aabb>,
    pub only_parts: Vec<String>,
    pub hide_parts: Vec<String>,
    pub ref_image: Option<RefImage>,
    pub compare_mode: CompareMode,
    pub overlay_opacity: f32,
    /// Optional normalized crop rectangle `[u0, v0, u1, v1]` in `[0..1]` for zoomed reference/grid QA.
    pub crop: Option<[f32; 4]>,
    pub fit_pins: Vec<FitLandmarkResidual>,
    pub probe_pins: Vec<ProbeResult>,
    pub pick_pins: Vec<ColorPickResult>,
    pub label: Option<String>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            yaw_deg: 35.0,
            pitch_deg: 24.0,
            roll_deg: 0.0,
            fov_deg: 35.0,
            fill: 0.88,
            ortho: false,
            target: None,
            distance: None,
            offset: [0.0, 0.0],
            mode: RenderMode::Shaded,
            wireframe: false,
            show_colliders: false,
            show_bones: false,
            show_sockets: false,
            show_lattice: false,
            hud: false,
            bg: [212, 221, 232, 255],
            focus_bounds: None,
            only_parts: Vec::new(),
            hide_parts: Vec::new(),
            ref_image: None,
            compare_mode: CompareMode::SideBySide,
            overlay_opacity: 0.55,
            crop: None,
            fit_pins: Vec::new(),
            probe_pins: Vec::new(),
            pick_pins: Vec::new(),
            label: None,
        }
    }
}

#[derive(Clone, Copy)]
struct Camera {
    pos: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3, // points from camera toward scene
    ortho: bool,
    tan_half_y: f32,
    tan_half_x: f32,
    ortho_half_x: f32,
    ortho_half_y: f32,
    near: f32,
}

impl Camera {
    #[inline]
    fn project(&self, p: Vec3, w: f32, h: f32) -> Option<(f32, f32, f32)> {
        let rel = p - self.pos;
        let x = rel.dot(self.right);
        let y = rel.dot(self.up);
        let z = rel.dot(self.forward);
        if self.ortho {
            let ndc_x = x / self.ortho_half_x;
            let ndc_y = y / self.ortho_half_y;
            let sx = (ndc_x * 0.5 + 0.5) * w;
            let sy = (0.5 - ndc_y * 0.5) * h;
            Some((sx, sy, z))
        } else {
            if z <= self.near {
                return None;
            }
            let ndc_x = x / (z * self.tan_half_x);
            let ndc_y = y / (z * self.tan_half_y);
            let sx = (ndc_x * 0.5 + 0.5) * w;
            let sy = (0.5 - ndc_y * 0.5) * h;
            Some((sx, sy, z))
        }
    }
}

fn build_camera_basis(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> (Vec3, Vec3, Vec3) {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.clamp(-89.0, 89.0).to_radians();
    // Orbit offset direction FROM target TO camera: yaw=0 -> +Z front
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let to_cam = Vec3::new(cp * sy, sp, cp * cy).normalized();
    let forward = -to_cam;
    let right = forward.cross(Vec3::Y).normalized();
    let up = right.cross(forward).normalized();
    if roll_deg == 0.0 {
        return (right, up, forward);
    }
    // Roll about the view axis: positive tips the camera's up towards its right (clockwise
    // as seen from behind the camera)
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    let rolled_right = (right * cr - up * sr).normalized();
    let rolled_up = (right * sr + up * cr).normalized();
    (rolled_right, rolled_up, forward)
}

fn solve_auto_camera(mesh: &Mesh, opts: &RenderOptions) -> Camera {
    let (right, up, forward) = build_camera_basis(opts.yaw_deg, opts.pitch_deg, opts.roll_deg);
    let aspect = (opts.width as f32 / opts.height.max(1) as f32).max(0.1);
    let fill = opts.fill.clamp(0.15, 0.96);

    // Gather framing points: either the focused part's 8 AABB corners or all mesh vertices
    let mut pts: Vec<Vec3> = Vec::new();
    if let Some(fb) = opts.focus_bounds {
        for x in [fb.min.x, fb.max.x] {
            for y in [fb.min.y, fb.max.y] {
                for z in [fb.min.z, fb.max.z] {
                    pts.push(Vec3::new(x, y, z));
                }
            }
        }
    } else {
        pts.reserve(mesh.tris.len() * 3);
        for t in &mesh.tris {
            pts.push(t.a);
            pts.push(t.b);
            pts.push(t.c);
        }
    }

    let bb = opts.focus_bounds.unwrap_or_else(|| mesh.compute_bounds());
    let center = opts
        .target
        .unwrap_or_else(|| if bb.is_valid() { bb.center() } else { Vec3::ZERO });
    let radius = if bb.is_valid() {
        (bb.size().len() * 0.5).max(0.05)
    } else {
        1.0
    };

    // Explicit manual distance override (used for exact reference camera matching & saved cameras)
    if let Some(dist) = opts.distance {
        let d = dist.max(0.05);
        let tan_half_y = (opts.fov_deg.clamp(FOV_MIN_DEG, FOV_MAX_DEG).to_radians() * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;
        if opts.ortho {
            let half_y = d * tan_half_y;
            let half_x = half_y * aspect;
            let ox = -opts.offset[0] * half_x;
            let oy = -opts.offset[1] * half_y;
            let cam_pos = center + right * ox + up * oy - forward * (d.max(radius * 3.0));
            return Camera {
                pos: cam_pos,
                right,
                up,
                forward,
                ortho: true,
                tan_half_y: 1.0,
                tan_half_x: aspect,
                ortho_half_x: half_x,
                ortho_half_y: half_y,
                near: -1e6,
            };
        } else {
            let ox = -opts.offset[0] * d * tan_half_x;
            let oy = -opts.offset[1] * d * tan_half_y;
            let cam_pos = center + right * ox + up * oy - forward * d;
            return Camera {
                pos: cam_pos,
                right,
                up,
                forward,
                ortho: false,
                tan_half_y,
                tan_half_x,
                ortho_half_x: 1.0,
                ortho_half_y: 1.0,
                near: 0.01,
            };
        }
    }

    // Project framing points relative to center into camera basis
    let local: Vec<Vec3> = pts
        .iter()
        .map(|&p| {
            let r = p - center;
            Vec3::new(r.dot(right), r.dot(up), r.dot(forward))
        })
        .collect();

    if opts.ortho {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for v in &local {
            min_x = min_x.min(v.x);
            max_x = max_x.max(v.x);
            min_y = min_y.min(v.y);
            max_y = max_y.max(v.y);
        }
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let span_x = (max_x - min_x).max(0.05);
        let span_y = (max_y - min_y).max(0.05);
        let half_y = (span_y * 0.5 / fill).max(span_x * 0.5 / (fill * aspect));
        let half_x = half_y * aspect;
        let cam_pos = center
            + right * (cx - opts.offset[0] * half_x)
            + up * (cy - opts.offset[1] * half_y)
            - forward * (radius * 4.0);
        return Camera {
            pos: cam_pos,
            right,
            up,
            forward,
            ortho: true,
            tan_half_y: 1.0,
            tan_half_x: aspect,
            ortho_half_x: half_x,
            ortho_half_y: half_y,
            near: -1e6,
        };
    }

    let tan_half_y = (opts.fov_deg.clamp(FOV_MIN_DEG, FOV_MAX_DEG).to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;
    let min_z = local.iter().map(|v| v.z).fold(f32::INFINITY, f32::min);
    let mut ox = 0.0f32;
    let mut oy = 0.0f32;
    let mut d = radius * 3.0;

    // Alternate binary search on distance `d` and view-plane offset `(ox, oy)` for pixel-exact framing
    for _ in 0..6 {
        let mut lo = (-min_z).max(0.0) + radius * 0.05 + 0.02;
        let mut hi = lo + radius * 160.0 + 20.0;
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            let mut min_nx = f32::INFINITY;
            let mut max_nx = f32::NEG_INFINITY;
            let mut min_ny = f32::INFINITY;
            let mut max_ny = f32::NEG_INFINITY;
            for v in &local {
                let z = v.z + mid;
                let nx = (v.x - ox) / (z * tan_half_x);
                let ny = (v.y - oy) / (z * tan_half_y);
                min_nx = min_nx.min(nx);
                max_nx = max_nx.max(nx);
                min_ny = min_ny.min(ny);
                max_ny = max_ny.max(ny);
            }
            let span = ((max_nx - min_nx) * 0.5).max((max_ny - min_ny) * 0.5);
            if span > fill {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        d = hi;

        // Recenter view-plane offset
        let mut min_nx = f32::INFINITY;
        let mut max_nx = f32::NEG_INFINITY;
        let mut min_ny = f32::INFINITY;
        let mut max_ny = f32::NEG_INFINITY;
        for v in &local {
            let z = v.z + d;
            let nx = (v.x - ox) / (z * tan_half_x);
            let ny = (v.y - oy) / (z * tan_half_y);
            min_nx = min_nx.min(nx);
            max_nx = max_nx.max(nx);
            min_ny = min_ny.min(ny);
            max_ny = max_ny.max(ny);
        }
        let avg_z = d;
        ox += 0.5 * (min_nx + max_nx) * avg_z * tan_half_x;
        oy += 0.5 * (min_ny + max_ny) * avg_z * tan_half_y;
    }

    let cam_pos = center
        + right * (ox - opts.offset[0] * d * tan_half_x)
        + up * (oy - opts.offset[1] * d * tan_half_y)
        - forward * d;
    Camera {
        pos: cam_pos,
        right,
        up,
        forward,
        ortho: false,
        tan_half_y,
        tan_half_x,
        ortho_half_x: 1.0,
        ortho_half_y: 1.0,
        near: 0.01,
    }
}

struct ShadowMap {
    size: usize,
    depth: Vec<f32>,
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    dir: Vec3, // light direction FROM light TOWARD scene
    half_extent: f32,
}

impl ShadowMap {
    fn build(mesh: &Mesh, light_from_dir: Vec3, size: usize) -> Self {
        let dir = (-light_from_dir).normalized();
        let right = dir.cross(Vec3::Y).normalized();
        let up = right.cross(dir).normalized();
        let bb = mesh.compute_bounds();
        let center = if bb.is_valid() { bb.center() } else { Vec3::ZERO };
        let rad = if bb.is_valid() {
            (bb.size().len() * 0.55).max(0.25)
        } else {
            1.0
        };
        let origin = center - dir * (rad * 2.5);
        let mut sm = Self {
            size,
            depth: vec![f32::INFINITY; size * size],
            origin,
            right,
            up,
            dir,
            half_extent: rad * 1.25,
        };
        let s_f = size as f32;
        for t in &mesh.tris {
            if t.is_translucent {
                continue; // Light passes through translucent glass/water into interiors
            }
            let p0 = sm.project(t.a, s_f);
            let p1 = sm.project(t.b, s_f);
            let p2 = sm.project(t.c, s_f);
            rasterize_depth(&mut sm.depth, size, p0, p1, p2);
        }
        sm
    }

    #[inline]
    fn project(&self, p: Vec3, s_f: f32) -> (f32, f32, f32) {
        let rel = p - self.origin;
        let u = (rel.dot(self.right) / self.half_extent * 0.5 + 0.5) * s_f;
        let v = (0.5 - rel.dot(self.up) / self.half_extent * 0.5) * s_f;
        let z = rel.dot(self.dir);
        (u, v, z)
    }

    /// 3x3 PCF soft shadow factor in [0.0 (shadowed), 1.0 (lit)].
    #[inline]
    fn sample_pcf(&self, p: Vec3, normal: Vec3) -> f32 {
        let bias = self.half_extent * 0.008;
        let (u, v, z) = self.project(p + normal * bias, self.size as f32);
        let ix = u.floor() as i32;
        let iy = v.floor() as i32;
        let s = self.size as i32;
        let mut lit = 0.0f32;
        for dy in -1..=1 {
            let py = (iy + dy).clamp(0, s - 1) as usize;
            for dx in -1..=1 {
                let px = (ix + dx).clamp(0, s - 1) as usize;
                if z <= self.depth[py * self.size + px] + bias * 1.4 {
                    lit += 1.0;
                }
            }
        }
        lit / 9.0
    }
}

fn rasterize_depth(depth: &mut [f32], size: usize, p0: (f32, f32, f32), p1: (f32, f32, f32), p2: (f32, f32, f32)) {
    let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as usize;
    let max_x = p0.0.max(p1.0).max(p2.0).ceil().min((size - 1) as f32) as usize;
    let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as usize;
    let max_y = p0.1.max(p1.1).max(p2.1).ceil().min((size - 1) as f32) as usize;
    let area = edge_fn(p0.0, p0.1, p1.0, p1.1, p2.0, p2.1);
    if area.abs() < 1e-5 {
        return;
    }
    let inv_area = 1.0 / area;
    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = edge_fn(p1.0, p1.1, p2.0, p2.1, px, py) * inv_area;
            let w1 = edge_fn(p2.0, p2.1, p0.0, p0.1, px, py) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                let idx = y * size + x;
                if z < depth[idx] {
                    depth[idx] = z;
                }
            }
        }
    }
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_pbr(
    world_pos: Vec3,
    normal: Vec3,
    cam_pos: Vec3,
    uv: Vec2,
    v_ao: f32,
    tri: &Triangle,
    mesh_textures: &[crate::mesh::geom::TexMaterial],
    palette: &Palette,
    shadow: &ShadowMap,
    key_dir: Vec3,
    fill_dir: Vec3,
) -> ([f32; 3], f32) {
    let base_n = normal.normalized();
    let (albedo, alpha, ao, rough, metal, emissive, n) = if let Some(tid) = tri.tex_id {
        if let Some(tm) = mesh_textures.get(tid as usize) {
            let bc = tm.sample_basecolor_bilinear(uv.x, uv.y);
            let alpha_out = match tm.alpha_mode {
                TexAlphaMode::Opaque => 1.0,
                TexAlphaMode::Blend => bc[3],
                TexAlphaMode::Mask(cutoff) => {
                    if bc[3] < cutoff {
                        return ([0.0, 0.0, 0.0], 0.0);
                    }
                    1.0
                }
            };
            let orm = if tm.orm_rgb.is_some() {
                tm.sample_orm_bilinear(uv.x, uv.y)
            } else {
                [1.0, tm.roughness, tm.metallic]
            };
            let alb = Vec3::new(
                srgb_to_linear(bc[0]),
                srgb_to_linear(bc[1]),
                srgb_to_linear(bc[2]),
            );
            let final_n = if let Some(tn) = tm.sample_normal_bilinear(uv.x, uv.y) {
                let (t_vec, sign) = tri.compute_tangent(base_n);
                let b_vec = base_n.cross(t_vec) * sign;
                (t_vec * tn.x + b_vec * tn.y + base_n * tn.z).normalized()
            } else {
                base_n
            };
            let em = if tm.emissive_strength > 1e-4 {
                alb * tm.emissive_strength.min(2.2)
            } else {
                Vec3::ZERO
            };
            (alb, alpha_out, orm[0], orm[1].clamp(0.06, 1.0), orm[2].clamp(0.0, 1.0), em, final_n)
        } else {
            (Vec3::splat(0.5), 1.0, 1.0, 0.85, 0.0, Vec3::ZERO, base_n)
        }
    } else if palette.has_gradients() {
        let bc = palette.sample_basecolor_bilinear(uv);
        let orm = palette.sample_orm_bilinear(uv);
        let em = palette.sample_emissive_linear_bilinear(uv);
        (
            Vec3::new(
                srgb_to_linear(bc[0]),
                srgb_to_linear(bc[1]),
                srgb_to_linear(bc[2]),
            ),
            bc[3],
            orm[0],
            orm[1].clamp(0.06, 1.0),
            orm[2].clamp(0.0, 1.0),
            Vec3::new(em[0], em[1], em[2]),
            base_n,
        )
    } else {
        let bc = palette.sample_basecolor_nearest(uv);
        let orm = palette.sample_orm_nearest(uv);
        let em = palette.sample_emissive_linear(uv);
        (
            Vec3::new(
                srgb_to_linear(bc[0] as f32 / 255.0),
                srgb_to_linear(bc[1] as f32 / 255.0),
                srgb_to_linear(bc[2] as f32 / 255.0),
            ),
            bc[3] as f32 / 255.0,
            orm[0],
            orm[1].clamp(0.06, 1.0),
            orm[2].clamp(0.0, 1.0),
            Vec3::new(em[0], em[1], em[2]),
            base_n,
        )
    };

    let v_ao = v_ao.clamp(0.05, 1.0);
    let eff_ao = ao * v_ao;
    let v = (cam_pos - world_pos).normalized();

    // Bright sunlit studio hemisphere ambient modulated by combined material + baked vertex AO
    let sky = Vec3::new(0.46, 0.51, 0.60);
    let ground = Vec3::new(0.22, 0.21, 0.20);
    let hemi = ground.lerp(sky, n.y * 0.5 + 0.5) * eff_ao;

    // Warm sunlit key + cool sky fill (direct contact crevice shading mirrors glTF COLOR_0 * albedo)
    let n_dot_l = n.dot(key_dir).max(0.0);
    let sh = if n_dot_l > 0.0 {
        0.52 + 0.48 * shadow.sample_pcf(world_pos, n)
    } else {
        0.52
    };
    let direct_ao = 0.40 + 0.60 * v_ao;
    let key_col = Vec3::new(1.06, 1.01, 0.94) * (n_dot_l * sh * direct_ao);
    let fill_col = Vec3::new(0.28, 0.34, 0.44) * (n.dot(fill_dir).max(0.0) * direct_ao);

    let diffuse_color = albedo * (1.0 - metal * 0.82);
    let mut color = diffuse_color.mul_elem(hemi + key_col + fill_col);

    // Per-pixel Blinn-Phong specular (eliminates diagonal seams across coplanar quads)
    let h_key = (key_dir + v).normalized();
    let shininess = (2.0 / (rough * rough).max(0.004) - 2.0).clamp(6.0, 256.0);
    let spec_n = n.dot(h_key).max(0.0).powf(shininess);
    let spec_strength = (1.0 - rough * 0.78) * (0.34 + 0.66 * metal) * (0.28 + 0.72 * sh) * (0.5 + 0.5 * v_ao);
    let spec_tint = Vec3::ONE.lerp(albedo, metal);
    color = color + spec_tint * (spec_n * spec_strength);

    // Subtle crisp Fresnel rim for silhouette separation
    let rim = (1.0 - n.dot(v).abs()).powf(3.2) * (0.08 + 0.16 * (1.0 - rough)) * (0.5 + 0.5 * v_ao);
    color = color + Vec3::new(0.55, 0.62, 0.74) * rim;

    // Metallic studio environment reflection
    if metal > 0.05 {
        let refl_y = (n * (2.0 * n.dot(v)) - v).y * 0.5 + 0.5;
        let env = ground.lerp(Vec3::new(0.76, 0.82, 0.92), refl_y.clamp(0.0, 1.0));
        color = color + albedo.mul_elem(env) * (metal * (1.0 - rough * 0.55) * 0.52 * eff_ao);
    }

    // Self-lit emissive (never attenuated by AO)
    color = color + emissive * 1.2;

    // Gentle highlight compression preserving true vibrant palette colors
    let tone = |x: f32| linear_to_srgb(x / (1.0 + x * 0.14));
    ([tone(color.x), tone(color.y), tone(color.z)], alpha)
}

/// Procedural glossy studio clay matcap (exposes smooth-normal pinching, ripples & mirror seams starkly).
#[inline]
fn shade_matcap_mode(world_n: Vec3, cam: &Camera) -> [f32; 3] {
    let wn = world_n.normalized();
    let nx = wn.dot(cam.right);
    let ny = wn.dot(cam.up);
    let nz = -wn.dot(cam.forward);
    let key = (nx * 0.36 + ny * 0.68 + nz * 0.64).max(0.0);
    let hemi = (ny * 0.5 + 0.5).clamp(0.0, 1.0);
    let horizon = (-((ny * 6.0) * (ny * 6.0))).exp();
    let top_box = (-((nx - 0.26) * 3.8).powi(2) - ((ny - 0.54) * 3.8).powi(2)).exp() * 0.85;
    let left_strip = (-((nx + 0.66) * 5.2).powi(2) - (ny * 1.5).powi(2)).exp() * 0.36;
    let fresnel = (1.0 - nz.max(0.0)).powf(2.6);
    let base = 0.045 + 0.24 * key + 0.08 * hemi + 0.14 * horizon;
    let r = (base * 1.03 + 0.62 * top_box + 0.14 * left_strip + 0.14 * fresnel).clamp(0.0, 1.0);
    let g = (base * 0.99 + 0.60 * top_box + 0.19 * left_strip + 0.17 * fresnel).clamp(0.0, 1.0);
    let b = (base * 0.96 + 0.58 * top_box + 0.26 * left_strip + 0.22 * fresnel).clamp(0.0, 1.0);
    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

#[inline]
fn shade_orientation_mode(world_n: Vec3, is_back: bool, key_dir: Vec3) -> [f32; 3] {
    if is_back {
        [0.92, 0.13, 0.13]
    } else {
        let ndl = world_n.normalized().dot(key_dir).max(0.0);
        let g = (0.43 + 0.43 * ndl).clamp(0.0, 1.0);
        [g * 0.5 + 0.18, g * 0.5 + 0.26, g]
    }
}

#[inline]
fn shade_normals_mode(world_n: Vec3) -> [f32; 3] {
    let n = world_n.normalized();
    [
        (n.x * 0.5 + 0.5).clamp(0.0, 1.0),
        (n.y * 0.5 + 0.5).clamp(0.0, 1.0),
        (n.z * 0.5 + 0.5).clamp(0.0, 1.0),
    ]
}

/// Filter triangles by `--only` / `--hide` part tags (matching `@part` tag names).
pub fn filter_mesh_by_tags(mesh: &Mesh, only: &[String], hide: &[String]) -> Mesh {
    if only.is_empty() && hide.is_empty() {
        return mesh.clone();
    }
    let only_lc: Vec<String> = only
        .iter()
        .map(|s| s.trim().strip_prefix('@').unwrap_or(s.trim()).to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let hide_lc: Vec<String> = hide
        .iter()
        .map(|s| s.trim().strip_prefix('@').unwrap_or(s.trim()).to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let keep_tag = |tag_id: Option<u16>| -> bool {
        let name = tag_id
            .and_then(|id| mesh.tag_names.get(id as usize))
            .map(|s| s.to_ascii_lowercase());
        if !only_lc.is_empty() {
            match &name {
                Some(n) if only_lc.iter().any(|o| o == n) => {}
                _ => return false,
            }
        }
        if !hide_lc.is_empty() {
            if let Some(n) = &name {
                if hide_lc.iter().any(|h| h == n) {
                    return false;
                }
            }
        }
        true
    };
    let mut out = mesh.clone();
    out.tris = mesh
        .tris
        .iter()
        .copied()
        .filter(|t| keep_tag(t.part_tag))
        .collect();
    out
}

#[inline]
fn pack_surf_id(tri: &Triangle) -> u64 {
    let part = tri.part_tag.map(|v| v as u64 + 1).unwrap_or(0);
    let swatch = tri.swatch_id.map(|v| v as u64 + 1).unwrap_or(0);
    let tex = tri.tex_id.map(|v| v as u64 + 1).unwrap_or(0);
    1u64 | (part << 1) | (swatch << 18) | (tex << 35)
}

struct CompareGbuf {
    fg_mask: Vec<bool>,
    depth_min: Vec<f32>,
    depth_max: Vec<f32>,
    normals: Vec<Vec3>,
    surf_id: Vec<u64>,
    cam: Camera,
}

/// Render a single view of `mesh` into a raw RGBA `Canvas`.
pub fn render_view_canvas(mesh: &Mesh, palette: &Palette, opts: &RenderOptions) -> Canvas {
    let crop = opts.crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    if opts.compare_mode == CompareMode::Grid {
        if let Some(ref ref_img) = opts.ref_image {
            let w = opts.width.max(32) as usize;
            let h = opts.height.max(32) as usize;
            let mut out = resize_rgba_bilinear_crop(ref_img, w, h, crop);
            draw_ref_grid(&mut out, crop);
            if !opts.fit_pins.is_empty() {
                draw_fit_pins(&mut out, &opts.fit_pins, 0, w, h, crop);
            }
            if !opts.probe_pins.is_empty() {
                draw_probe_pins(&mut out, &opts.probe_pins, 0, w, h, crop);
            }
            if !opts.pick_pins.is_empty() {
                draw_pick_pins(&mut out, &opts.pick_pins, 0, w, h, crop, ref_img);
            }
            return out;
        }
    }
    let (mut canvas, gbuf) = render_view_canvas_with_gbuf(mesh, palette, opts);
    if let Some(ref ref_img) = opts.ref_image {
        let mut out = apply_reference_compare(
            &canvas,
            &gbuf,
            mesh,
            ref_img,
            opts.compare_mode,
            opts.overlay_opacity,
        );
        let w = canvas.width;
        let h = canvas.height;
        if let Some(c) = opts.crop {
            if opts.compare_mode != CompareMode::SideBySide {
                out = crop_canvas_bilinear(&out, w, h, c);
            }
        }
        let pin_crop = if opts.compare_mode == CompareMode::SideBySide {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            crop
        };
        if !opts.fit_pins.is_empty() {
            if opts.compare_mode == CompareMode::SideBySide {
                draw_fit_pins(&mut out, &opts.fit_pins, 0, w, h, pin_crop);
                draw_fit_pins(&mut out, &opts.fit_pins, w as i32, w, h, pin_crop);
            } else {
                draw_fit_pins(&mut out, &opts.fit_pins, 0, w, h, pin_crop);
            }
        }
        if !opts.probe_pins.is_empty() {
            if opts.compare_mode == CompareMode::SideBySide {
                draw_probe_pins(&mut out, &opts.probe_pins, 0, w, h, pin_crop);
                draw_probe_pins(&mut out, &opts.probe_pins, w as i32, w, h, pin_crop);
            } else {
                draw_probe_pins(&mut out, &opts.probe_pins, 0, w, h, pin_crop);
            }
        }
        if !opts.pick_pins.is_empty() {
            draw_pick_pins(&mut out, &opts.pick_pins, 0, w, h, pin_crop, ref_img);
        }
        out
    } else {
        if let Some(c) = opts.crop {
            let w = canvas.width;
            let h = canvas.height;
            canvas = crop_canvas_bilinear(&canvas, w, h, c);
        }
        if !opts.probe_pins.is_empty() {
            let w = canvas.width;
            let h = canvas.height;
            draw_probe_pins(&mut canvas, &opts.probe_pins, 0, w, h, crop);
        }
        canvas
    }
}

/// Render a single view of `mesh` returning `(canvas, CompareGbuf)`.
fn render_view_canvas_with_gbuf(
    mesh: &Mesh,
    palette: &Palette,
    opts: &RenderOptions,
) -> (Canvas, CompareGbuf) {
    let w = opts.width.max(32) as usize;
    let h = opts.height.max(32) as usize;
    let ss = 2usize; // 2x2 SSAA
    let sw = w * ss;
    let sh = h * ss;

    let cam = solve_auto_camera(mesh, opts);
    // Key light positioned front-upper-right relative to camera orbit so every turntable face is well-lit
    let key_dir = (cam.right * 0.55 + cam.up * 0.72 - cam.forward * 0.42).normalized();
    let fill_dir = (-cam.right * 0.7 + cam.up * 0.25 - cam.forward * 0.4).normalized();
    let shadow = if opts.mode == RenderMode::Shaded {
        ShadowMap::build(mesh, key_dir, 1024)
    } else {
        ShadowMap {
            size: 1,
            depth: vec![f32::INFINITY],
            origin: Vec3::ZERO,
            right: Vec3::X,
            up: Vec3::Y,
            dir: Vec3::Z,
            half_extent: 1.0,
        }
    };

    // Clean studio gradient background (or pure white for Silhouette mode)
    let need_contour_gbuf = opts.ref_image.is_some() && opts.compare_mode == CompareMode::Contour;
    let need_wire_gbuf = opts.ref_image.is_some() && opts.compare_mode == CompareMode::Wireframe;
    let mut color_buf = vec![0.0f32; sw * sh * 3];
    let mut depth_buf = vec![f32::INFINITY; sw * sh];
    let mut hit_buf = vec![false; sw * sh];
    let mut norm_buf = if need_contour_gbuf {
        vec![Vec3::ZERO; sw * sh]
    } else {
        Vec::new()
    };
    let mut surf_buf = if need_contour_gbuf {
        vec![0u64; sw * sh]
    } else {
        Vec::new()
    };
    let (bg_top, bg_bot) = if opts.mode == RenderMode::Silhouette {
        ([1.0f32, 1.0, 1.0], [1.0f32, 1.0, 1.0])
    } else if opts.mode == RenderMode::Matcap && opts.bg == RenderOptions::default().bg {
        // Dark charcoal-slate studio viewport backdrop so bright clay highlights pop cleanly
        ([0.16f32, 0.19, 0.24], [0.10f32, 0.12, 0.16])
    } else {
        (
            [
                (opts.bg[0] as f32 / 255.0 * 1.04).min(1.0),
                (opts.bg[1] as f32 / 255.0 * 1.04).min(1.0),
                (opts.bg[2] as f32 / 255.0 * 1.04).min(1.0),
            ],
            [
                opts.bg[0] as f32 / 255.0 * 0.92,
                opts.bg[1] as f32 / 255.0 * 0.92,
                opts.bg[2] as f32 / 255.0 * 0.92,
            ],
        )
    };
    for y in 0..sh {
        let t = y as f32 / (sh - 1).max(1) as f32;
        let r = bg_top[0] + (bg_bot[0] - bg_top[0]) * t;
        let g = bg_top[1] + (bg_bot[1] - bg_top[1]) * t;
        let b = bg_top[2] + (bg_bot[2] - bg_top[2]) * t;
        for x in 0..sw {
            let p = (y * sw + x) * 3;
            color_buf[p] = r;
            color_buf[p + 1] = g;
            color_buf[p + 2] = b;
        }
    }

    // Optional subtle ground grid on Y = 0 when HUD is enabled (skipped in Silhouette mode)
    if opts.hud && opts.mode != RenderMode::Silhouette {
        draw_ground_grid(&mut color_buf, &mut depth_buf, sw, sh, &cam, mesh);
    }

    // Pre-project opaque triangles
    struct ProjTri<'a> {
        tri: &'a Triangle,
        s0: (f32, f32, f32),
        s1: (f32, f32, f32),
        s2: (f32, f32, f32),
        min_x: usize,
        max_x: usize,
        min_y: usize,
        max_y: usize,
        inv_area: f32,
        avg_z: f32,
        is_back: bool,
    }

    let sw_f = sw as f32;
    let sh_f = sh as f32;
    let mut opaque_tris: Vec<ProjTri<'_>> = Vec::new();
    let mut blend_tris: Vec<ProjTri<'_>> = Vec::new();
    let allow_backfaces = opts.mode == RenderMode::Orientation;
    let mode = opts.mode;

    for tri in &mesh.tris {
        let (Some(s0), Some(s1), Some(s2)) = (
            cam.project(tri.a, sw_f, sh_f),
            cam.project(tri.b, sw_f, sh_f),
            cam.project(tri.c, sw_f, sh_f),
        ) else {
            continue;
        };
        // edge_fn computes (p-a)x(b-a); in screen-Y-down coords, outward CCW triangles have area > 0.
        let area = edge_fn(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1);
        let is_back = area < 0.0;
        if allow_backfaces {
            if area.abs() <= 1e-4 {
                continue;
            }
        } else if area <= 1e-4 {
            continue; // Strict backface culling exposes winding errors immediately!
        }
        let min_x = s0.0.min(s1.0).min(s2.0).floor().max(0.0) as usize;
        let max_x = s0.0.max(s1.0).max(s2.0).ceil().min((sw - 1) as f32) as usize;
        let min_y = s0.1.min(s1.1).min(s2.1).floor().max(0.0) as usize;
        let max_y = s0.1.max(s1.1).max(s2.1).ceil().min((sh - 1) as f32) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let pt = ProjTri {
            tri,
            s0,
            s1,
            s2,
            min_x,
            max_x,
            min_y,
            max_y,
            inv_area: 1.0 / area,
            avg_z: (s0.2 + s1.2 + s2.2) * (1.0 / 3.0),
            is_back,
        };
        if tri.is_translucent && mode == RenderMode::Shaded {
            blend_tris.push(pt);
        } else {
            opaque_tris.push(pt);
        }
    }

    // Multi-threaded scanline band rasterization for opaque triangles
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .max(1);
    let band_rows = (sh + threads - 1) / threads;

    std::thread::scope(|scope| {
        let mut color_rest = color_buf.as_mut_slice();
        let mut depth_rest = depth_buf.as_mut_slice();
        let mut hit_rest = hit_buf.as_mut_slice();
        let mut norm_rest = norm_buf.as_mut_slice();
        let mut surf_rest = surf_buf.as_mut_slice();
        let mut y_start = 0usize;

        while y_start < sh {
            let rows = band_rows.min(sh - y_start);
            let y_end = y_start + rows;
            let (c_band, c_tail) = color_rest.split_at_mut(rows * sw * 3);
            let (d_band, d_tail) = depth_rest.split_at_mut(rows * sw);
            let (h_band, h_tail) = hit_rest.split_at_mut(rows * sw);
            let (n_band, n_tail) = if need_contour_gbuf {
                norm_rest.split_at_mut(rows * sw)
            } else {
                (&mut [][..], &mut [][..])
            };
            let (s_band, s_tail) = if need_contour_gbuf {
                surf_rest.split_at_mut(rows * sw)
            } else {
                (&mut [][..], &mut [][..])
            };
            color_rest = c_tail;
            depth_rest = d_tail;
            hit_rest = h_tail;
            norm_rest = n_tail;
            surf_rest = s_tail;

            let opaque_ref = &opaque_tris;
            let cam_ref = &cam;
            let shadow_ref = &shadow;

            let tex_ref = mesh.textures.as_slice();
            scope.spawn(move || {
                for pt in opaque_ref {
                    if pt.max_y < y_start || pt.min_y >= y_end {
                        continue;
                    }
                    let y0 = pt.min_y.max(y_start);
                    let y1 = pt.max_y.min(y_end - 1);
                    let inv_z0 = if cam_ref.ortho { 1.0 } else { 1.0 / pt.s0.2 };
                    let inv_z1 = if cam_ref.ortho { 1.0 } else { 1.0 / pt.s1.2 };
                    let inv_z2 = if cam_ref.ortho { 1.0 } else { 1.0 / pt.s2.2 };
                    let surf_key = if need_contour_gbuf { pack_surf_id(pt.tri) } else { 0 };

                    for y in y0..=y1 {
                        let py = y as f32 + 0.5;
                        let local_y = y - y_start;
                        for x in pt.min_x..=pt.max_x {
                            let px = x as f32 + 0.5;
                            let w0 = edge_fn(pt.s1.0, pt.s1.1, pt.s2.0, pt.s2.1, px, py) * pt.inv_area;
                            if w0 < 0.0 {
                                continue;
                            }
                            let w1 = edge_fn(pt.s2.0, pt.s2.1, pt.s0.0, pt.s0.1, px, py) * pt.inv_area;
                            if w1 < 0.0 {
                                continue;
                            }
                            let w2 = 1.0 - w0 - w1;
                            if w2 < 0.0 {
                                continue;
                            }
                            let (z, b0, b1, b2) = if cam_ref.ortho {
                                (w0 * pt.s0.2 + w1 * pt.s1.2 + w2 * pt.s2.2, w0, w1, w2)
                            } else {
                                let iz = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2;
                                let z = 1.0 / iz;
                                (z, w0 * inv_z0 * z, w1 * inv_z1 * z, w2 * inv_z2 * z)
                            };
                            let idx = local_y * sw + x;
                            if z < d_band[idx] {
                                let wp = pt.tri.a * b0 + pt.tri.b * b1 + pt.tri.c * b2;
                                let wn = pt.tri.na * b0 + pt.tri.nb * b1 + pt.tri.nc * b2;
                                let (rgb, alpha) = match mode {
                                    RenderMode::Shaded => {
                                        let wuv = Vec2::new(
                                            pt.tri.uv.x * b0 + pt.tri.uv_b.x * b1 + pt.tri.uv_c.x * b2,
                                            pt.tri.uv.y * b0 + pt.tri.uv_b.y * b1 + pt.tri.uv_c.y * b2,
                                        );
                                        let w_ao = pt.tri.ao[0] * b0 + pt.tri.ao[1] * b1 + pt.tri.ao[2] * b2;
                                        shade_pbr(
                                            wp, wn, cam_ref.pos, wuv, w_ao, pt.tri, tex_ref, palette, shadow_ref, key_dir, fill_dir,
                                        )
                                    }
                                    RenderMode::Matcap => (shade_matcap_mode(wn, cam_ref), 1.0),
                                    RenderMode::Orientation => (shade_orientation_mode(wn, pt.is_back, key_dir), 1.0),
                                    RenderMode::Normals => (shade_normals_mode(wn), 1.0),
                                    RenderMode::Silhouette => ([0.05, 0.05, 0.07], 1.0),
                                };
                                if alpha >= 0.5 {
                                    d_band[idx] = z;
                                    h_band[idx] = true;
                                    if need_contour_gbuf {
                                        n_band[idx] = wn.normalized();
                                        s_band[idx] = surf_key;
                                    }
                                    let p = idx * 3;
                                    c_band[p] = rgb[0];
                                    c_band[p + 1] = rgb[1];
                                    c_band[p + 2] = rgb[2];
                                }
                            }
                        }
                    }
                }
            });

            y_start = y_end;
        }
    });

    // Translucent pass: sort back-to-front by view depth, depth-test without depth-write
    let mut front_depth = if need_contour_gbuf && !blend_tris.is_empty() {
        depth_buf.clone()
    } else {
        Vec::new()
    };
    blend_tris.sort_by(|a, b| b.avg_z.total_cmp(&a.avg_z));
    for pt in &blend_tris {
        let inv_z0 = if cam.ortho { 1.0 } else { 1.0 / pt.s0.2 };
        let inv_z1 = if cam.ortho { 1.0 } else { 1.0 / pt.s1.2 };
        let inv_z2 = if cam.ortho { 1.0 } else { 1.0 / pt.s2.2 };
        let surf_key = if need_contour_gbuf { pack_surf_id(pt.tri) } else { 0 };
        for y in pt.min_y..=pt.max_y {
            let py = y as f32 + 0.5;
            for x in pt.min_x..=pt.max_x {
                let px = x as f32 + 0.5;
                let w0 = edge_fn(pt.s1.0, pt.s1.1, pt.s2.0, pt.s2.1, px, py) * pt.inv_area;
                let w1 = edge_fn(pt.s2.0, pt.s2.1, pt.s0.0, pt.s0.1, px, py) * pt.inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let (z, b0, b1, b2) = if cam.ortho {
                    (w0 * pt.s0.2 + w1 * pt.s1.2 + w2 * pt.s2.2, w0, w1, w2)
                } else {
                    let iz = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2;
                    let z = 1.0 / iz;
                    (z, w0 * inv_z0 * z, w1 * inv_z1 * z, w2 * inv_z2 * z)
                };
                let idx = y * sw + x;
                if z < depth_buf[idx] {
                    let wp = pt.tri.a * b0 + pt.tri.b * b1 + pt.tri.c * b2;
                    let wn = pt.tri.na * b0 + pt.tri.nb * b1 + pt.tri.nc * b2;
                    let wuv = Vec2::new(
                        pt.tri.uv.x * b0 + pt.tri.uv_b.x * b1 + pt.tri.uv_c.x * b2,
                        pt.tri.uv.y * b0 + pt.tri.uv_b.y * b1 + pt.tri.uv_c.y * b2,
                    );
                    let w_ao = pt.tri.ao[0] * b0 + pt.tri.ao[1] * b1 + pt.tri.ao[2] * b2;
                    let (rgb, alpha) = shade_pbr(
                        wp, wn, cam.pos, wuv, w_ao, pt.tri, mesh.textures.as_slice(), palette, &shadow, key_dir, fill_dir,
                    );
                    if alpha > 1e-4 {
                        hit_buf[idx] = true;
                        if need_contour_gbuf && alpha > 0.05 && z < front_depth[idx] {
                            front_depth[idx] = z;
                            norm_buf[idx] = wn.normalized();
                            surf_buf[idx] = surf_key;
                        }
                        let p = idx * 3;
                        color_buf[p] = rgb[0] * alpha + color_buf[p] * (1.0 - alpha);
                        color_buf[p + 1] = rgb[1] * alpha + color_buf[p + 1] * (1.0 - alpha);
                        color_buf[p + 2] = rgb[2] * alpha + color_buf[p + 2] * (1.0 - alpha);
                    }
                }
            }
        }
    }

    // 2x2 Box downsample to output RGBA Canvas + foreground mask & optional compare G-buffer
    let mut canvas = Canvas::new(w, h, [0, 0, 0, 255]);
    let mut fg_mask = vec![false; w * h];
    let mut depth_min = if need_contour_gbuf {
        vec![f32::INFINITY; w * h]
    } else {
        Vec::new()
    };
    let mut depth_max = if need_wire_gbuf {
        vec![f32::INFINITY; w * h]
    } else {
        Vec::new()
    };
    let mut normals = if need_contour_gbuf {
        vec![Vec3::ZERO; w * h]
    } else {
        Vec::new()
    };
    let mut surf_id = if need_contour_gbuf {
        vec![0u64; w * h]
    } else {
        Vec::new()
    };
    let contour_depth_src = if !front_depth.is_empty() {
        front_depth.as_slice()
    } else {
        depth_buf.as_slice()
    };
    for y in 0..h {
        for x in 0..w {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut hits = 0u32;
            let mut best_z = f32::INFINITY;
            let mut best_sub = 0usize;
            let mut max_z = 0.0f32;
            let mut any_bg = false;
            for sy in 0..ss {
                for sx in 0..ss {
                    let sub_idx = (y * ss + sy) * sw + (x * ss + sx);
                    if hit_buf[sub_idx] {
                        hits += 1;
                        if need_contour_gbuf {
                            let sz = contour_depth_src[sub_idx];
                            if sz < best_z {
                                best_z = sz;
                                best_sub = sub_idx;
                            }
                        }
                        if need_wire_gbuf {
                            let sz = depth_buf[sub_idx];
                            if sz.is_finite() {
                                if sz > max_z {
                                    max_z = sz;
                                }
                            } else {
                                any_bg = true;
                            }
                        }
                    } else {
                        any_bg = true;
                    }
                    let p = sub_idx * 3;
                    r += color_buf[p];
                    g += color_buf[p + 1];
                    b += color_buf[p + 2];
                }
            }
            let px_idx = y * w + x;
            fg_mask[px_idx] = hits > 0;
            if need_contour_gbuf && best_z.is_finite() {
                depth_min[px_idx] = best_z;
                normals[px_idx] = norm_buf[best_sub];
                surf_id[px_idx] = surf_buf[best_sub];
            }
            if need_wire_gbuf {
                depth_max[px_idx] = if any_bg || max_z == 0.0 {
                    f32::INFINITY
                } else {
                    max_z
                };
            }
            let inv = 255.0 / (ss * ss) as f32;
            let o = px_idx * 4;
            canvas.rgba[o] = (r * inv).clamp(0.0, 255.0).round() as u8;
            canvas.rgba[o + 1] = (g * inv).clamp(0.0, 255.0).round() as u8;
            canvas.rgba[o + 2] = (b * inv).clamp(0.0, 255.0).round() as u8;
            canvas.rgba[o + 3] = 255;
        }
    }

    // Optional wireframe edge overlay
    if opts.wireframe {
        let wf = [220, 240, 255, 110];
        let wf_w = w as f32;
        let wf_h = h as f32;
        for tri in &mesh.tris {
            if let (Some(a), Some(b), Some(c)) = (
                cam.project(tri.a, wf_w, wf_h),
                cam.project(tri.b, wf_w, wf_h),
                cam.project(tri.c, wf_w, wf_h),
            ) {
                if edge_fn(a.0, a.1, b.0, b.1, c.0, c.1) > 0.0 {
                    canvas.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, wf);
                    canvas.draw_line(b.0 as i32, b.1 as i32, c.0 as i32, c.1 as i32, wf);
                    canvas.draw_line(c.0 as i32, c.1 as i32, a.0 as i32, a.1 as i32, wf);
                }
            }
        }
    }

    // Optional collider wireframe overlay (bright green)
    if (opts.show_colliders || opts.wireframe) && !mesh.colliders.is_empty() {
        let col_wf = [72, 245, 118, 195];
        let wf_w = w as f32;
        let wf_h = h as f32;
        for col in &mesh.colliders {
            for tri in &col.tris {
                if let (Some(a), Some(b), Some(c)) = (
                    cam.project(tri.a, wf_w, wf_h),
                    cam.project(tri.b, wf_w, wf_h),
                    cam.project(tri.c, wf_w, wf_h),
                ) {
                    canvas.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, col_wf);
                    canvas.draw_line(b.0 as i32, b.1 as i32, c.0 as i32, c.1 as i32, col_wf);
                    canvas.draw_line(c.0 as i32, c.1 as i32, a.0 as i32, a.1 as i32, col_wf);
                }
            }
        }
    }

    // Optional 3D FFD lattice control-point cage overlay (--lattice)
    if opts.show_lattice && !mesh.lattices.is_empty() {
        let wf_w = w as f32;
        let wf_h = h as f32;
        let edge_col = [255, 200, 52, 225];
        let pt_border = [20, 22, 28, 240];
        let pt_fill = [255, 228, 96, 255];
        for lc in &mesh.lattices {
            let [nu, nv, nw] = lc.res;
            let idx = |i: usize, j: usize, k: usize| (i * nv + j) * nw + k;
            let mut proj: Vec<Option<(f32, f32, f32)>> = Vec::with_capacity(lc.points.len());
            for &p in &lc.points {
                proj.push(cam.project(p, wf_w, wf_h));
            }
            for i in 0..nu {
                for j in 0..nv {
                    for k in 0..nw {
                        let Some(p0) = proj[idx(i, j, k)] else { continue };
                        if i + 1 < nu {
                            if let Some(p1) = proj[idx(i + 1, j, k)] {
                                canvas.draw_line(p0.0 as i32, p0.1 as i32, p1.0 as i32, p1.1 as i32, edge_col);
                            }
                        }
                        if j + 1 < nv {
                            if let Some(p1) = proj[idx(i, j + 1, k)] {
                                canvas.draw_line(p0.0 as i32, p0.1 as i32, p1.0 as i32, p1.1 as i32, edge_col);
                            }
                        }
                        if k + 1 < nw {
                            if let Some(p1) = proj[idx(i, j, k + 1)] {
                                canvas.draw_line(p0.0 as i32, p0.1 as i32, p1.0 as i32, p1.1 as i32, edge_col);
                            }
                        }
                    }
                }
            }
            for p_opt in proj.iter().flatten() {
                let (cx, cy) = (p_opt.0 as i32, p_opt.1 as i32);
                canvas.fill_rect(cx - 3, cy - 3, 7, 7, pt_border);
                canvas.fill_rect(cx - 2, cy - 2, 5, 5, pt_fill);
            }
        }
    }

    // Optional X-ray octahedral bone rig overlay (--bones / --rig)
    if opts.show_bones && !mesh.bones.is_empty() {
        let wf_w = w as f32;
        let wf_h = h as f32;
        for b in &mesh.bones {
            let nl = b.name.to_ascii_lowercase();
            let mid_x = 0.5 * (b.head.x + b.tail.x);
            let col = if nl.ends_with("_l") || nl.ends_with(".l") || nl.contains("left") || mid_x > 0.03 {
                [60, 228, 255, 245] // Left: cyan
            } else if nl.ends_with("_r") || nl.ends_with(".r") || nl.contains("right") || mid_x < -0.03 {
                [255, 96, 134, 245] // Right: coral
            } else {
                [255, 218, 66, 245] // Center/Spine: gold
            };
            let dir = b.tail - b.head;
            let len = dir.len().max(1e-4);
            let axis = dir / len;
            let up_ref = if axis.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
            let r_ax = axis.cross(up_ref).normalized();
            let u_ax = r_ax.cross(axis).normalized();
            let collar_c = b.head + axis * (len * 0.20);
            let collar_r = (len * 0.11).clamp(0.014, 0.065);
            let ring = [
                collar_c + r_ax * collar_r,
                collar_c + u_ax * collar_r,
                collar_c - r_ax * collar_r,
                collar_c - u_ax * collar_r,
            ];
            let p_head = cam.project(b.head, wf_w, wf_h);
            let p_tail = cam.project(b.tail, wf_w, wf_h);
            let p_ring: [Option<(f32, f32, f32)>; 4] = [
                cam.project(ring[0], wf_w, wf_h),
                cam.project(ring[1], wf_w, wf_h),
                cam.project(ring[2], wf_w, wf_h),
                cam.project(ring[3], wf_w, wf_h),
            ];
            // Octahedral bone wireframe
            for k in 0..4 {
                if let (Some(h0), Some(rk)) = (p_head, p_ring[k]) {
                    canvas.draw_line(h0.0 as i32, h0.1 as i32, rk.0 as i32, rk.1 as i32, col);
                }
                if let (Some(t0), Some(rk)) = (p_tail, p_ring[k]) {
                    canvas.draw_line(t0.0 as i32, t0.1 as i32, rk.0 as i32, rk.1 as i32, col);
                }
                if let (Some(ra), Some(rb)) = (p_ring[k], p_ring[(k + 1) % 4]) {
                    canvas.draw_line(ra.0 as i32, ra.1 as i32, rb.0 as i32, rb.1 as i32, col);
                }
            }
            // Crisp head joint marker dot
            if let Some(h0) = p_head {
                let (cx, cy) = (h0.0 as i32, h0.1 as i32);
                canvas.fill_rect(cx - 3, cy - 3, 7, 7, [14, 16, 22, 235]);
                canvas.fill_rect(cx - 2, cy - 2, 5, 5, col);
            }
        }
    }

    // Optional attachment socket crosshairs + local RGB orientation ticks + labels (--sockets or --bones)
    if (opts.show_sockets || opts.show_bones) && !mesh.sockets.is_empty() {
        let wf_w = w as f32;
        let wf_h = h as f32;
        let bb = mesh.compute_bounds();
        let arm = if bb.is_valid() {
            (bb.size().len() * 0.045).clamp(0.035, 0.22)
        } else {
            0.08
        };
        let axis_cols = [
            [240, 82, 82, 255],  // +X red
            [86, 232, 118, 255], // +Y green
            [88, 168, 255, 255], // +Z blue
        ];
        for s in &mesh.sockets {
            let Some(p0) = cam.project(s.position, wf_w, wf_h) else {
                continue;
            };
            let (cx, cy) = (p0.0 as i32, p0.1 as i32);
            let axes = s.basis_axes();
            for (k, ax) in axes.iter().enumerate() {
                if let Some(pt) = cam.project(s.position + *ax * arm, wf_w, wf_h) {
                    canvas.draw_line(cx, cy, pt.0 as i32, pt.1 as i32, axis_cols[k]);
                }
            }
            // High-contrast crosshair + center marker
            let dark = [14, 16, 22, 240];
            let hi = [255, 110, 235, 255];
            canvas.draw_line(cx - 6, cy, cx + 6, cy, dark);
            canvas.draw_line(cx, cy - 6, cx, cy + 6, dark);
            canvas.draw_line(cx - 5, cy, cx + 5, cy, hi);
            canvas.draw_line(cx, cy - 5, cx, cy + 5, hi);
            canvas.fill_rect(cx - 2, cy - 2, 5, 5, dark);
            canvas.fill_rect(cx - 1, cy - 1, 3, 3, [255, 235, 120, 255]);

            // Compact dark-backed name badge clamped inside viewport
            let lbl: String = s.name.chars().take(18).collect();
            let bw = (lbl.len() as i32) * 6 + 6;
            let bh = 11i32;
            let lx = (cx + 7).clamp(2, (w as i32 - bw - 2).max(2));
            let ly = (cy - 12).clamp(2, (h as i32 - bh - 2).max(2));
            canvas.fill_rect(lx, ly, bw, bh, [14, 16, 22, 205]);
            canvas.draw_text(lx + 3, ly + 2, &lbl, [255, 212, 248, 255], 1);
        }
    }

    // Optional HUD: RGB orientation triad + telemetry label strip
    if opts.hud {
        draw_axis_triad(&mut canvas, &cam);
        if let Some(ref lbl) = opts.label {
            canvas.fill_rect(6, 6, (lbl.len() as i32) * 6 + 10, 15, [12, 14, 18, 180]);
            canvas.draw_text(11, 10, lbl, [235, 240, 248, 255], 1);
        }
    }

    let gbuf = CompareGbuf {
        fg_mask,
        depth_min,
        depth_max,
        normals,
        surf_id,
        cam,
    };
    (canvas, gbuf)
}

fn resize_rgba_bilinear(src: &RefImage, dst_w: usize, dst_h: usize) -> Canvas {
    let mut out = Canvas::new(dst_w, dst_h, [0, 0, 0, 255]);
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    for y in 0..dst_h {
        let fy = if dst_h <= 1 {
            0.0
        } else {
            (y as f32 + 0.5) * (sh as f32 / dst_h as f32) - 0.5
        };
        let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dst_w {
            let fx = if dst_w <= 1 {
                0.0
            } else {
                (x as f32 + 0.5) * (sw as f32 / dst_w as f32) - 0.5
            };
            let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let o = (y * dst_w + x) * 4;
            for c in 0..4 {
                let a = src.rgba[i00 + c] as f32 * (1.0 - tx) + src.rgba[i10 + c] as f32 * tx;
                let b = src.rgba[i01 + c] as f32 * (1.0 - tx) + src.rgba[i11 + c] as f32 * tx;
                out.rgba[o + c] = (a * (1.0 - ty) + b * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn apply_reference_compare(
    render: &Canvas,
    gbuf: &CompareGbuf,
    mesh: &Mesh,
    reference: &RefImage,
    mode: CompareMode,
    opacity: f32,
) -> Canvas {
    let w = render.width;
    let h = render.height;
    let fg_mask = &gbuf.fg_mask;
    let ref_scaled = resize_rgba_bilinear(reference, w, h);
    match mode {
        CompareMode::SideBySide => {
            let mut out = Canvas::new(w * 2, h, [20, 20, 24, 255]);
            for y in 0..h {
                let s0 = y * w * 4;
                let d_left = y * (w * 2) * 4;
                let d_right = (y * (w * 2) + w) * 4;
                out.rgba[d_left..d_left + w * 4].copy_from_slice(&ref_scaled.rgba[s0..s0 + w * 4]);
                out.rgba[d_right..d_right + w * 4].copy_from_slice(&render.rgba[s0..s0 + w * 4]);
            }
            out.fill_rect(w as i32 - 1, 0, 2, h as i32, [14, 16, 20, 255]);
            out.fill_rect(8, 8, 66, 15, [15, 18, 24, 220]);
            out.draw_text(13, 12, "REFERENCE", [255, 255, 255, 255], 1);
            out.fill_rect(w as i32 + 8, 8, 44, 15, [15, 18, 24, 220]);
            out.draw_text(w as i32 + 13, 12, "MODEL", [255, 255, 255, 255], 1);
            out
        }
        CompareMode::Overlay => {
            let a = opacity.clamp(0.0, 1.0);
            let mut out = ref_scaled;
            for i in 0..(w * h) {
                if fg_mask[i] {
                    let o = i * 4;
                    for c in 0..3 {
                        let v = render.rgba[o + c] as f32 * a + out.rgba[o + c] as f32 * (1.0 - a);
                        out.rgba[o + c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                    out.rgba[o + 3] = 255;
                }
            }
            out
        }
        CompareMode::Silhouette => {
            // Draw crisp 3px bright-magenta model silhouette outline directly over the reference image
            let mut out = ref_scaled;
            let is_fg = |x: usize, y: usize| -> bool { fg_mask[y * w + x] };
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    if is_fg(x, y)
                        && (!is_fg(x - 1, y)
                            || !is_fg(x + 1, y)
                            || !is_fg(x, y - 1)
                            || !is_fg(x, y + 1))
                    {
                        out.fill_rect(x as i32 - 1, y as i32 - 1, 3, 3, [255, 40, 200, 255]);
                    }
                }
            }
            out
        }
        CompareMode::Contour => {
            // Two-tier hidden-line feature overlay over reference:
            //   - Outer silhouette: crisp 2px bright magenta straddling boundary
            //   - Internal depth jumps (self-occlusion), normal creases (>~35 deg), and material/part seams: razor-thin 1px cyan
            let mut out = ref_scaled;
            let mut edge_map = vec![0u8; w * h]; // 1 = internal feature edge, 2 = outer silhouette
            let is_fg = |x: usize, y: usize| -> bool { fg_mask[y * w + x] };
            let view_dir = -gbuf.cam.forward;

            // Pass 1: internal 1px feature edges (forward differences -> single-pixel crisp lines)
            for y in 0..h.saturating_sub(1) {
                for x in 0..w.saturating_sub(1) {
                    let i = y * w + x;
                    if !fg_mask[i] {
                        continue;
                    }
                    let zi = gbuf.depth_min[i];
                    if !zi.is_finite() {
                        continue;
                    }
                    let ni = gbuf.normals[i];
                    let si = gbuf.surf_id[i];
                    let px_world = if gbuf.cam.ortho {
                        (2.0 * gbuf.cam.ortho_half_y) / h.max(1) as f32
                    } else {
                        (2.0 * zi * gbuf.cam.tan_half_y) / h.max(1) as f32
                    };

                    for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                        let j = ny * w + nx;
                        if !fg_mask[j] {
                            continue;
                        }
                        let zj = gbuf.depth_min[j];
                        if !zj.is_finite() {
                            continue;
                        }
                        let nj = gbuf.normals[j];
                        let sj = gbuf.surf_id[j];

                        let ndotv = ni.dot(view_dir).abs().max(nj.dot(view_dir).abs()).max(0.18);
                        let depth_thresh = px_world * (3.5 / ndotv + 1.5);
                        let is_depth_jump = (zi - zj).abs() > depth_thresh;
                        let is_crease = ni.dot(nj) < 0.82; // ~35 deg normal jump
                        let is_surf_seam = si != sj;

                        if is_depth_jump || is_crease || is_surf_seam {
                            edge_map[i] = edge_map[i].max(1);
                        }
                    }
                }
            }

            // Pass 2: crisp 2px outer silhouette straddling the fg/bg boundary
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    if !is_fg(x, y) {
                        continue;
                    }
                    let mut on_sil = false;
                    for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        if !is_fg(nx, ny) {
                            on_sil = true;
                            edge_map[ny * w + nx] = 2;
                        }
                    }
                    if on_sil {
                        edge_map[y * w + x] = 2;
                    }
                }
            }

            for y in 0..h {
                for x in 0..w {
                    match edge_map[y * w + x] {
                        2 => out.set_px(x as i32, y as i32, [255, 45, 205, 240]),
                        1 => out.set_px(x as i32, y as i32, [55, 235, 255, 200]),
                        _ => {}
                    }
                }
            }
            out
        }
        CompareMode::Wireframe => {
            // Hidden-line-removed thin 1px quad/polygon wireframe over reference:
            //   - Deduplicates shared triangle edges and suppresses coplanar triangulation diagonals (< ~3 deg)
            //   - Z-tests every pixel against the rendered depth buffer so far-side geometry never bleeds through
            //   - Adds crisp 2px magenta outer silhouette for instant framing hierarchy
            use std::collections::HashMap;
            let mut out = ref_scaled;
            let mut edge_map = vec![0u8; w * h]; // 1 = thin wire edge, 2 = outer silhouette
            let is_fg = |x: usize, y: usize| -> bool { fg_mask[y * w + x] };

            let wf_w = w as f32;
            let wf_h = h as f32;
            let cam = &gbuf.cam;

            struct EdgeInfo {
                v0: Vec3,
                v1: Vec3,
                n0: Vec3,
                min_dot: f32,
                surf0: u64,
                surf_diff: bool,
                count: u16,
                has_front: bool,
                has_back: bool,
            }

            #[inline]
            fn qpt(v: Vec3) -> [i64; 3] {
                [
                    (v.x * 10000.0).round() as i64,
                    (v.y * 10000.0).round() as i64,
                    (v.z * 10000.0).round() as i64,
                ]
            }

            let mut edges: HashMap<([i64; 3], [i64; 3]), EdgeInfo> =
                HashMap::with_capacity(mesh.tris.len() * 2);
            for tri in &mesh.tris {
                let is_front = if let (Some(s0), Some(s1), Some(s2)) = (
                    cam.project(tri.a, wf_w, wf_h),
                    cam.project(tri.b, wf_w, wf_h),
                    cam.project(tri.c, wf_w, wf_h),
                ) {
                    edge_fn(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1) > 1e-4
                } else {
                    false
                };
                let n = tri.face_normal.normalized();
                let sk = pack_surf_id(tri);
                for (va, vb) in [(tri.a, tri.b), (tri.b, tri.c), (tri.c, tri.a)] {
                    let qa = qpt(va);
                    let qb = qpt(vb);
                    let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                    edges
                        .entry(key)
                        .and_modify(|e| {
                            e.count = e.count.saturating_add(1);
                            let d = e.n0.dot(n);
                            if d < e.min_dot {
                                e.min_dot = d;
                            }
                            if e.surf0 != sk {
                                e.surf_diff = true;
                            }
                            if is_front {
                                e.has_front = true;
                            } else {
                                e.has_back = true;
                            }
                        })
                        .or_insert(EdgeInfo {
                            v0: va,
                            v1: vb,
                            n0: n,
                            min_dot: 1.0,
                            surf0: sk,
                            surf_diff: false,
                            count: 1,
                            has_front: is_front,
                            has_back: !is_front,
                        });
                }
            }

            for e in edges.values() {
                if !e.has_front {
                    continue;
                }
                // Suppress coplanar triangulation diagonals (< ~3 deg) on same material/part
                let is_structural = e.count == 1
                    || e.surf_diff
                    || e.has_back
                    || e.min_dot < 0.9985;
                if !is_structural {
                    continue;
                }
                let (Some(p0), Some(p1)) = (
                    cam.project(e.v0, wf_w, wf_h),
                    cam.project(e.v1, wf_w, wf_h),
                ) else {
                    continue;
                };
                let dx = p1.0 - p0.0;
                let dy = p1.1 - p0.1;
                let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
                let inv_z0 = if cam.ortho { 1.0 } else { 1.0 / p0.2 };
                let inv_z1 = if cam.ortho { 1.0 } else { 1.0 / p1.2 };
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let fx = p0.0 + dx * t;
                    let fy = p0.1 + dy * t;
                    let ix = fx.round() as i32;
                    let iy = fy.round() as i32;
                    if ix < 0 || iy < 0 || ix >= w as i32 || iy >= h as i32 {
                        continue;
                    }
                    let z = if cam.ortho {
                        p0.2 + (p1.2 - p0.2) * t
                    } else {
                        1.0 / (inv_z0 + (inv_z1 - inv_z0) * t)
                    };
                    let idx = iy as usize * w + ix as usize;
                    let buf_z = gbuf.depth_max[idx];
                    let px_world = if cam.ortho {
                        (2.0 * cam.ortho_half_y) / h.max(1) as f32
                    } else {
                        (2.0 * z * cam.tan_half_y) / h.max(1) as f32
                    };
                    let tol = px_world * 3.0 + z * 0.008 + 0.004;
                    if z <= buf_z + tol {
                        edge_map[idx] = edge_map[idx].max(1);
                    }
                }
            }

            // Crisp 2px outer silhouette straddling fg/bg boundary
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    if !is_fg(x, y) {
                        continue;
                    }
                    let mut on_sil = false;
                    for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        if !is_fg(nx, ny) {
                            on_sil = true;
                            edge_map[ny * w + nx] = 2;
                        }
                    }
                    if on_sil {
                        edge_map[y * w + x] = 2;
                    }
                }
            }

            for y in 0..h {
                for x in 0..w {
                    match edge_map[y * w + x] {
                        2 => out.set_px(x as i32, y as i32, [255, 45, 205, 230]),
                        1 => out.set_px(x as i32, y as i32, [110, 240, 255, 165]),
                        _ => {}
                    }
                }
            }
            out
        }
        CompareMode::Grid => {
            let mut out = ref_scaled;
            draw_ref_grid(&mut out, [0.0, 0.0, 1.0, 1.0]);
            out
        }
    }
}

/// Bilinearly resample a normalized sub-rectangle `[u0, v0, u1, v1]` of `src` into `dst_w x dst_h`.
fn resize_rgba_bilinear_crop(
    src: &RefImage,
    dst_w: usize,
    dst_h: usize,
    crop: [f32; 4],
) -> Canvas {
    let mut out = Canvas::new(dst_w, dst_h, [0, 0, 0, 255]);
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    let [u0, v0, u1, v1] = crop;
    let du = (u1 - u0).max(1e-4);
    let dv = (v1 - v0).max(1e-4);
    for y in 0..dst_h {
        let v = v0 + ((y as f32 + 0.5) / dst_h.max(1) as f32) * dv;
        let fy = v * sh as f32 - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..dst_w {
            let u = u0 + ((x as f32 + 0.5) / dst_w.max(1) as f32) * du;
            let fx = u * sw as f32 - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let o = (y * dst_w + x) * 4;
            for c in 0..4 {
                let a = src.rgba[i00 + c] as f32 * (1.0 - tx) + src.rgba[i10 + c] as f32 * tx;
                let b = src.rgba[i01 + c] as f32 * (1.0 - tx) + src.rgba[i11 + c] as f32 * tx;
                out.rgba[o + c] = (a * (1.0 - ty) + b * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn crop_canvas_bilinear(src: &Canvas, dst_w: usize, dst_h: usize, crop: [f32; 4]) -> Canvas {
    let tmp = RefImage {
        width: src.width as u32,
        height: src.height as u32,
        rgba: src.rgba.clone(),
    };
    resize_rgba_bilinear_crop(&tmp, dst_w, dst_h, crop)
}

/// Overlay a contrast-adaptive normalized `[0.00..1.00]` coordinate grid onto a reference canvas.
/// When cropped to `[u0, v0, u1, v1]`, automatically refines tick spacing while labeling in
/// **global full-image `[0..1]` coordinates** so read values paste straight into `--fit-pts`.
fn draw_ref_grid(canvas: &mut Canvas, crop: [f32; 4]) {
    let w = canvas.width;
    let h = canvas.height;
    if w < 32 || h < 32 {
        return;
    }
    let [u0, v0, u1, v1] = crop;
    let du = (u1 - u0).max(1e-4);
    let dv = (v1 - v0).max(1e-4);
    let span = du.max(dv);

    // Choose adaptive global major/minor grid step in units of 0.001 (integer milli-UV avoids float drift)
    let (major_m, minor_m, decimals): (i32, i32, usize) = if span > 0.55 {
        (100, 50, 1) // 0.10 major, 0.05 minor
    } else if span > 0.25 {
        (50, 10, 2) // 0.05 major, 0.01 minor
    } else if span > 0.10 {
        (20, 5, 2) // 0.02 major, 0.005 minor
    } else {
        (10, 2, 3) // 0.010 major, 0.002 minor
    };

    let fmt_coord = |milli: i32| -> String {
        match decimals {
            1 => format!("0.{}", milli / 100),
            2 => format!("0.{:02}", milli / 10),
            _ => format!("0.{:03}", milli),
        }
    };
    let fmt_short = |milli: i32| -> String {
        match decimals {
            1 => format!(".{}", milli / 100),
            2 => format!(".{:02}", milli / 10),
            _ => format!(".{:03}", milli),
        }
    };

    let blend_adaptive = |c: &mut Canvas, x: usize, y: usize, major: bool| {
        if x >= c.width || y >= c.height {
            return;
        }
        let o = (y * c.width + x) * 4;
        let luma = (c.rgba[o] as u32 * 77 + c.rgba[o + 1] as u32 * 150 + c.rgba[o + 2] as u32 * 29) >> 8;
        let col = if major {
            if luma > 165 {
                [0, 95, 155, 195]
            } else {
                [65, 235, 255, 180]
            }
        } else if luma > 155 {
            [20, 30, 45, 85]
        } else {
            [235, 248, 255, 75]
        };
        c.set_px(x as i32, y as i32, col);
    };

    let u0_m = (u0 * 1000.0).ceil() as i32;
    let u1_m = (u1 * 1000.0).floor() as i32;
    let v0_m = (v0 * 1000.0).ceil() as i32;
    let v1_m = (v1 * 1000.0).floor() as i32;

    let first_mult = |lo: i32, step: i32| -> i32 {
        let r = lo.rem_euclid(step);
        if r == 0 { lo } else { lo + (step - r) }
    };

    // Minor vertical & horizontal lines
    let mut m = first_mult(u0_m.max(1), minor_m);
    while m <= u1_m.min(999) {
        if m % major_m != 0 {
            let t = (m as f32 / 1000.0 - u0) / du;
            if t > 0.002 && t < 0.998 {
                let gx = (t * w as f32).round().clamp(0.0, (w - 1) as f32) as usize;
                for y in 0..h {
                    blend_adaptive(canvas, gx, y, false);
                }
            }
        }
        m += minor_m;
    }
    let mut m = first_mult(v0_m.max(1), minor_m);
    while m <= v1_m.min(999) {
        if m % major_m != 0 {
            let t = (m as f32 / 1000.0 - v0) / dv;
            if t > 0.002 && t < 0.998 {
                let gy = (t * h as f32).round().clamp(0.0, (h - 1) as f32) as usize;
                for x in 0..w {
                    blend_adaptive(canvas, x, gy, false);
                }
            }
        }
        m += minor_m;
    }

    // Collect major tick coordinates
    let mut major_us: Vec<(i32, i32)> = Vec::new();
    let mut m = first_mult(u0_m.max(1), major_m);
    while m <= u1_m.min(999) {
        let t = (m as f32 / 1000.0 - u0) / du;
        if t > 0.005 && t < 0.995 {
            let gx = (t * w as f32).round().clamp(0.0, (w - 1) as f32) as i32;
            for y in 0..h {
                blend_adaptive(canvas, gx as usize, y, true);
            }
            major_us.push((m, gx));
        }
        m += major_m;
    }
    let mut major_vs: Vec<(i32, i32)> = Vec::new();
    let mut m = first_mult(v0_m.max(1), major_m);
    while m <= v1_m.min(999) {
        let t = (m as f32 / 1000.0 - v0) / dv;
        if t > 0.005 && t < 0.995 {
            let gy = (t * h as f32).round().clamp(0.0, (h - 1) as f32) as i32;
            for x in 0..w {
                blend_adaptive(canvas, x, gy as usize, true);
            }
            major_vs.push((m, gy));
        }
        m += major_m;
    }

    // Crosshairs at every major intersection + interior tags on alternating intersections
    for (iy, &(vm, gy)) in major_vs.iter().enumerate() {
        for (ix, &(um, gx)) in major_us.iter().enumerate() {
            canvas.fill_rect(gx - 3, gy, 7, 1, [255, 230, 80, 200]);
            canvas.fill_rect(gx, gy - 3, 1, 7, [255, 230, 80, 200]);
            if (ix + 1) % 2 == 0 && (iy + 1) % 2 == 0 && w >= 420 && h >= 320 {
                let tag = format!("{},{}", fmt_short(um), fmt_short(vm));
                let tw = (tag.len() as i32) * 6 + 4;
                if gx + 3 + tw < w as i32 - 30 && gy + 14 < h as i32 - 18 {
                    canvas.fill_rect(gx + 3, gy + 3, tw, 11, [12, 16, 24, 160]);
                    canvas.draw_text(gx + 5, gy + 5, &tag, [225, 248, 255, 235], 1);
                }
            }
        }
    }

    // Edge coordinate labels along all 4 borders (skip if labels would collide horizontally/vertically)
    let mut last_tx = -1000i32;
    for &(um, gx) in &major_us {
        let lbl = fmt_coord(um);
        let lw = (lbl.len() as i32) * 6 + 4;
        let tx = (gx - lw / 2).clamp(2, w as i32 - lw - 2);
        if tx < last_tx + 4 {
            continue;
        }
        last_tx = tx + lw;
        canvas.fill_rect(tx, 3, lw, 11, [12, 16, 24, 215]);
        canvas.draw_text(tx + 2, 5, &lbl, [245, 252, 255, 255], 1);
        canvas.fill_rect(tx, h as i32 - 14, lw, 11, [12, 16, 24, 215]);
        canvas.draw_text(tx + 2, h as i32 - 12, &lbl, [245, 252, 255, 255], 1);
    }
    let mut last_ty = -1000i32;
    for &(vm, gy) in &major_vs {
        let lbl = fmt_coord(vm);
        let lw = (lbl.len() as i32) * 6 + 4;
        let ty = (gy - 5).clamp(16, h as i32 - 26);
        if ty < last_ty + 3 {
            continue;
        }
        last_ty = ty + 11;
        canvas.fill_rect(3, ty, lw, 11, [12, 16, 24, 215]);
        canvas.draw_text(5, ty + 2, &lbl, [245, 252, 255, 255], 1);
        canvas.fill_rect(w as i32 - lw - 3, ty, lw, 11, [12, 16, 24, 215]);
        canvas.draw_text(w as i32 - lw - 1, ty + 2, &lbl, [245, 252, 255, 255], 1);
    }
}

/// Draw `--fit-pts` verification markers:
/// - Fitted landmarks: green crosshair = picked 2D ref target, yellow dot = projected 3D point, red residual tick.
/// - Verify-only landmarks (`label!`): cyan crosshair = picked 2D target, amber dot = projected 3D point, orange residual tick.
fn draw_fit_pins(
    canvas: &mut Canvas,
    pins: &[FitLandmarkResidual],
    x_offset: i32,
    pane_w: usize,
    pane_h: usize,
    crop: [f32; 4],
) {
    let [u0, v0, u1, v1] = crop;
    let du = (u1 - u0).max(1e-4);
    let dv = (v1 - v0).max(1e-4);
    for (idx, pin) in pins.iter().enumerate() {
        let tu = (pin.target_uv[0] - u0) / du;
        let tv = (pin.target_uv[1] - v0) / dv;
        let pu = (pin.proj_uv[0] - u0) / du;
        let pv = (pin.proj_uv[1] - v0) / dv;
        if (tu < -0.1 || tu > 1.1 || tv < -0.1 || tv > 1.1)
            && (pu < -0.1 || pu > 1.1 || pv < -0.1 || pv > 1.1)
        {
            continue;
        }
        let tx = x_offset + (tu * pane_w as f32).round() as i32;
        let ty = (tv * pane_h as f32).round() as i32;
        let px = x_offset + (pu * pane_w as f32).round() as i32;
        let py = (pv * pane_h as f32).round() as i32;

        let (cross_col, dot_col, vec_col, txt_col) = if pin.verify_only {
            (
                [60, 215, 255, 255],
                [255, 165, 45, 255],
                [255, 145, 50, 235],
                [150, 235, 255, 255],
            )
        } else {
            (
                [45, 255, 110, 255],
                [255, 235, 50, 255],
                [255, 65, 45, 235],
                [160, 255, 185, 255],
            )
        };

        canvas.draw_line(tx, ty, px, py, vec_col);

        canvas.fill_rect(tx - 6, ty - 1, 13, 3, [10, 14, 18, 200]);
        canvas.fill_rect(tx - 1, ty - 6, 3, 13, [10, 14, 18, 200]);
        canvas.fill_rect(tx - 5, ty, 11, 1, cross_col);
        canvas.fill_rect(tx, ty - 5, 1, 11, cross_col);

        canvas.fill_rect(px - 2, py - 2, 5, 5, [10, 14, 18, 220]);
        canvas.fill_rect(px - 1, py - 1, 3, 3, dot_col);

        let short = if pin.label.len() <= 10 {
            if pin.verify_only {
                format!("{}!", pin.label)
            } else {
                pin.label.clone()
            }
        } else {
            format!("{}", idx + 1)
        };
        let lw = (short.len() as i32) * 6 + 4;
        let lx = (tx + 7).clamp(x_offset + 2, x_offset + pane_w as i32 - lw - 2);
        let ly = (ty - 12).clamp(2, pane_h as i32 - 13);
        canvas.fill_rect(lx, ly, lw, 11, [12, 16, 24, 195]);
        canvas.draw_text(lx + 2, ly + 2, &short, txt_col, 1);
    }
}

/// Draw `--probe-pts` 3D->2D projection markers (amber-gold crosshair + label).
fn draw_probe_pins(
    canvas: &mut Canvas,
    pins: &[ProbeResult],
    x_offset: i32,
    pane_w: usize,
    pane_h: usize,
    crop: [f32; 4],
) {
    let [u0, v0, u1, v1] = crop;
    let du = (u1 - u0).max(1e-4);
    let dv = (v1 - v0).max(1e-4);
    for (idx, pin) in pins.iter().enumerate() {
        let Some([u, v]) = pin.uv else {
            continue;
        };
        let pu = (u - u0) / du;
        let pv = (v - v0) / dv;
        if pu < -0.05 || pu > 1.05 || pv < -0.05 || pv > 1.05 {
            continue;
        }
        let px = x_offset + (pu * pane_w as f32).round() as i32;
        let py = (pv * pane_h as f32).round() as i32;

        // Crisp amber-gold crosshair + center dot
        canvas.fill_rect(px - 6, py - 1, 13, 3, [12, 14, 18, 210]);
        canvas.fill_rect(px - 1, py - 6, 3, 13, [12, 14, 18, 210]);
        canvas.fill_rect(px - 5, py, 11, 1, [255, 205, 45, 255]);
        canvas.fill_rect(px, py - 5, 1, 11, [255, 205, 45, 255]);
        canvas.fill_rect(px - 1, py - 1, 3, 3, [255, 250, 200, 255]);

        let short = if pin.label.len() <= 12 {
            pin.label.clone()
        } else {
            format!("q{}", idx + 1)
        };
        let lw = (short.len() as i32) * 6 + 4;
        let lx = (px + 7).clamp(x_offset + 2, x_offset + pane_w as i32 - lw - 2);
        let ly = (py + 5).clamp(2, pane_h as i32 - 13);
        canvas.fill_rect(lx, ly, lw, 11, [16, 18, 24, 200]);
        canvas.draw_text(lx + 2, ly + 2, &short, [255, 225, 110, 255], 1);
    }
}

/// Project arbitrary 3D probe points through the exact active camera (`opts`) without re-solving.
pub fn project_probe_points(
    mesh: &Mesh,
    points: &[ProbePoint],
    opts: &RenderOptions,
) -> Vec<ProbeResult> {
    let w = opts.width.max(32) as f32;
    let h = opts.height.max(32) as f32;
    let cam = solve_auto_camera(mesh, opts);
    points
        .iter()
        .map(|pt| match cam.project(pt.world, w, h) {
            Some((sx, sy, z)) => ProbeResult {
                label: pt.label.clone(),
                world: pt.world,
                uv: Some([sx / w, sy / h]),
                px: Some([sx, sy]),
                depth: Some(z),
            },
            None => ProbeResult {
                label: pt.label.clone(),
                world: pt.world,
                uv: None,
                px: None,
                depth: None,
            },
        })
        .collect()
}

/// Sample a reference image at normalized `[u, v]` in `[0..1]` using an odd `patch_size x patch_size`
/// kernel (`1`, `3`, `5`, `7`, ...) with 20% luminance-trimmed linear-RGB averaging so stray ink
/// outlines or specular glints near the edge don't corrupt the picked color.
pub fn sample_ref_color(ref_img: &RefImage, uv: [f32; 2], patch_size: u32) -> ColorPickStop {
    let w = ref_img.width.max(1) as usize;
    let h = ref_img.height.max(1) as usize;
    let k = (patch_size.clamp(1, 31)) | 1; // enforce odd symmetric kernel
    let rad = (k / 2) as i32;
    let u = uv[0].clamp(0.0, 1.0);
    let v = uv[1].clamp(0.0, 1.0);
    let cx = (u * w as f32 - 0.5).round().clamp(0.0, (w - 1) as f32) as i32;
    let cy = (v * h as f32 - 0.5).round().clamp(0.0, (h - 1) as f32) as i32;

    let mut samples: Vec<(f32, [u8; 3])> = Vec::with_capacity((k * k) as usize);
    for dy in -rad..=rad {
        let py = (cy + dy).clamp(0, h as i32 - 1) as usize;
        for dx in -rad..=rad {
            let px = (cx + dx).clamp(0, w as i32 - 1) as usize;
            let o = (py * w + px) * 4;
            let r = ref_img.rgba[o];
            let g = ref_img.rgba[o + 1];
            let b = ref_img.rgba[o + 2];
            let luma = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
            samples.push((luma, [r, g, b]));
        }
    }

    // Full-patch RMS per-channel spread (flags accidental edge/seam picks)
    let n = samples.len().max(1) as f32;
    let mean_r = samples.iter().map(|s| s.1[0] as f32).sum::<f32>() / n;
    let mean_g = samples.iter().map(|s| s.1[1] as f32).sum::<f32>() / n;
    let mean_b = samples.iter().map(|s| s.1[2] as f32).sum::<f32>() / n;
    let var = samples
        .iter()
        .map(|s| {
            let dr = s.1[0] as f32 - mean_r;
            let dg = s.1[1] as f32 - mean_g;
            let db = s.1[2] as f32 - mean_b;
            (dr * dr + dg * dg + db * db) / 3.0
        })
        .sum::<f32>()
        / n;
    let std_rgb = var.sqrt();

    // Sort by luminance and trim darkest 20% + brightest 20%, averaging middle 60% in linear RGB
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let trim = ((samples.len() as f32) * 0.20).floor() as usize;
    let lo = trim.min(samples.len().saturating_sub(1));
    let hi = samples.len().saturating_sub(trim).max(lo + 1);
    let kept = &samples[lo..hi];
    let kn = kept.len().max(1) as f32;
    let mut lr = 0.0f32;
    let mut lg = 0.0f32;
    let mut lb = 0.0f32;
    for &(_, rgb) in kept {
        lr += srgb_to_linear(rgb[0] as f32 / 255.0);
        lg += srgb_to_linear(rgb[1] as f32 / 255.0);
        lb += srgb_to_linear(rgb[2] as f32 / 255.0);
    }
    let sr = (linear_to_srgb(lr / kn) * 255.0).round().clamp(0.0, 255.0) as u8;
    let sg = (linear_to_srgb(lg / kn) * 255.0).round().clamp(0.0, 255.0) as u8;
    let sb = (linear_to_srgb(lb / kn) * 255.0).round().clamp(0.0, 255.0) as u8;
    let hex = format!("#{:02x}{:02x}{:02x}", sr, sg, sb);

    let rf = sr as f32 / 255.0;
    let gf = sg as f32 / 255.0;
    let bf = sb as f32 / 255.0;
    let cmax = rf.max(gf).max(bf);
    let cmin = rf.min(gf).min(bf);
    let delta = cmax - cmin;
    let hue = if delta < 1e-6 {
        0.0
    } else if (cmax - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if (cmax - gf).abs() < 1e-6 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };
    let sat = if cmax < 1e-6 { 0.0 } else { (delta / cmax) * 100.0 };
    let val = cmax * 100.0;

    ColorPickStop {
        uv: [u, v],
        px: [cx as u32, cy as u32],
        srgb: [sr, sg, sb],
        hex,
        hsv: [hue, sat, val],
        std_rgb,
        patch_size: k,
    }
}

/// Draw `--pick` sample boxes + filled color swatch chips + hex labels over a reference pane.
fn draw_pick_pins(
    canvas: &mut Canvas,
    picks: &[ColorPickResult],
    x_offset: i32,
    pane_w: usize,
    pane_h: usize,
    crop: [f32; 4],
    ref_img: &RefImage,
) {
    let [u0, v0, u1, v1] = crop;
    let du = (u1 - u0).max(1e-4);
    let dv = (v1 - v0).max(1e-4);
    let scale_x = pane_w as f32 / (ref_img.width.max(1) as f32 * du);
    let scale_y = pane_h as f32 / (ref_img.height.max(1) as f32 * dv);

    for pick in picks {
        // Connect multi-stop gradient picks with a subtle white/dark line
        if pick.stops.len() > 1 {
            for pair in pick.stops.windows(2) {
                let x0 = x_offset + (((pair[0].uv[0] - u0) / du) * pane_w as f32).round() as i32;
                let y0 = (((pair[0].uv[1] - v0) / dv) * pane_h as f32).round() as i32;
                let x1 = x_offset + (((pair[1].uv[0] - u0) / du) * pane_w as f32).round() as i32;
                let y1 = (((pair[1].uv[1] - v0) / dv) * pane_h as f32).round() as i32;
                canvas.draw_line(x0, y0, x1, y1, [245, 250, 255, 200]);
            }
        }
        for (si, st) in pick.stops.iter().enumerate() {
            let pu = (st.uv[0] - u0) / du;
            let pv = (st.uv[1] - v0) / dv;
            if pu < -0.05 || pu > 1.05 || pv < -0.05 || pv > 1.05 {
                continue;
            }
            let px = x_offset + (pu * pane_w as f32).round() as i32;
            let py = (pv * pane_h as f32).round() as i32;
            let bw = ((st.patch_size as f32 * scale_x).round() as i32).max(7);
            let bh = ((st.patch_size as f32 * scale_y).round() as i32).max(7);
            let rx = bw / 2;
            let ry = bh / 2;

            // High-contrast double-stroke box showing sampled patch area
            canvas.stroke_rect(px - rx - 1, py - ry - 1, bw + 2, bh + 2, [10, 12, 16, 225]);
            canvas.stroke_rect(px - rx, py - ry, bw, bh, [255, 255, 255, 245]);

            // Swatch chip + label badge
            let tag = if pick.stops.len() > 1 {
                format!("{}[{}] {}", pick.label, si, st.hex)
            } else {
                format!("{} {}", pick.label, st.hex)
            };
            let chip = 9i32;
            let badge_w = chip + 6 + (tag.len() as i32) * 6 + 4;
            let badge_h = 13i32;
            let bx = (px + rx + 5).clamp(x_offset + 2, x_offset + pane_w as i32 - badge_w - 2);
            let by = (py - badge_h / 2).clamp(2, pane_h as i32 - badge_h - 2);
            canvas.fill_rect(bx, by, badge_w, badge_h, [12, 16, 22, 220]);
            canvas.fill_rect(bx + 2, by + 2, chip, chip, [st.srgb[0], st.srgb[1], st.srgb[2], 255]);
            canvas.stroke_rect(bx + 2, by + 2, chip, chip, [240, 245, 250, 230]);
            canvas.draw_text(bx + chip + 5, by + 3, &tag, [242, 248, 255, 255], 1);
        }
    }
}

/// Standalone reference grid / color-pick preview renderer (used by `artisan pal --ref ...`
/// so users can inspect grids and pick palette swatches before authoring any `.mdl` or `.pal`).
pub fn render_ref_overlay_png(
    ref_img: &RefImage,
    width: u32,
    height: u32,
    crop: Option<[f32; 4]>,
    show_grid: bool,
    pick_pins: &[ColorPickResult],
) -> Vec<u8> {
    let w = if width == 0 { ref_img.width.max(32) } else { width.max(32) } as usize;
    let h = if height == 0 { ref_img.height.max(32) } else { height.max(32) } as usize;
    let c = crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let mut out = resize_rgba_bilinear_crop(ref_img, w, h, c);
    if show_grid {
        draw_ref_grid(&mut out, c);
    }
    if !pick_pins.is_empty() {
        draw_pick_pins(&mut out, pick_pins, 0, w, h, c, ref_img);
    }
    encode_rgba(out.width as u32, out.height as u32, &out.rgba)
}

/// Solve an orbit camera (`yaw`, `pitch`, `fov`, `target`, `distance`, `offset`, and with
/// `fit_roll` also `roll`) from 3D->2D landmark correspondences using variable projection
/// (closed-form optimal screen offset) + global coarse search + multi-start Nelder-Mead simplex
/// refinement. Without `fit_roll` the roll stays at `initial.roll_deg`, and a warning suggests
/// freeing it when that would fit clearly better (a tilted photo).
/// Landmarks with `verify_only == true` are excluded from the solve and reported as check pins.
pub fn solve_camera_pnp(
    landmarks: &[FitLandmark],
    width: u32,
    height: u32,
    initial: &RenderOptions,
    lock_fov: bool,
    fit_roll: bool,
) -> Result<PnpSolveResult, String> {
    let active: Vec<&FitLandmark> = landmarks.iter().filter(|l| !l.verify_only).collect();
    if active.len() < 3 {
        return Err(format!(
            "--fit-pts requires at least 3 active (non-verify) landmarks (got {} active, {} total; 5-8 non-coplanar points recommended)",
            active.len(),
            landmarks.len()
        ));
    }
    if lock_fov && (initial.fov_deg < FOV_MIN_DEG || initial.fov_deg > FOV_MAX_DEG) {
        return Err(format!(
            "--fov {:.2} out of supported range [{:.1}..{:.1}] degrees (use --ortho for orthographic)",
            initial.fov_deg, FOV_MIN_DEG, FOV_MAX_DEG
        ));
    }
    let w = width.max(32) as f32;
    let h = height.max(32) as f32;
    let aspect = (w / h).max(0.1);
    let ortho = initial.ortho;
    let free_fov = !lock_fov && !ortho && active.len() >= 4;
    let fixed_fov = initial.fov_deg.clamp(FOV_MIN_DEG, FOV_MAX_DEG);

    let target = initial.target.unwrap_or_else(|| {
        let sum = active.iter().fold(Vec3::ZERO, |a, l| a + l.world);
        sum * (1.0 / active.len() as f32)
    });
    let rel_pts: Vec<Vec3> = active.iter().map(|l| l.world - target).collect();
    let spread = rel_pts
        .iter()
        .map(|v| v.len())
        .fold(0.0f32, f32::max)
        .max(0.1);
    let min_dist = spread * 0.65;
    let max_dist = spread * 250.0;

    let targets_ndc: Vec<(f32, f32)> = active
        .iter()
        .map(|l| (l.uv[0] * 2.0 - 1.0, 1.0 - l.uv[1] * 2.0))
        .collect();
    let mean_tx = targets_ndc.iter().map(|t| t.0).sum::<f32>() / active.len() as f32;
    let mean_ty = targets_ndc.iter().map(|t| t.1).sum::<f32>() / active.len() as f32;
    let std_2d = (targets_ndc
        .iter()
        .map(|t| (t.0 - mean_tx).powi(2) + (t.1 - mean_ty).powi(2))
        .sum::<f32>()
        / active.len() as f32)
        .sqrt()
        .max(0.05);

    // Evaluate pure reprojection MSE (px^2), optionally regularized loss, and closed-form optimal `(ox, oy)`
    let eval_pose_raw = |yaw_deg: f32, pitch_deg: f32, roll_deg: f32, dist: f32, fov_deg: f32, apply_fov_bounds: bool| -> (f32, f32, [f32; 2]) {
        let pitch_c = pitch_deg.clamp(-85.0, 85.0);
        let fov_c = if apply_fov_bounds {
            fov_deg.clamp(PNP_FREE_FOV_MIN, PNP_FREE_FOV_MAX)
        } else {
            fov_deg.clamp(FOV_MIN_DEG, FOV_MAX_DEG)
        };
        let d = dist.clamp(min_dist, max_dist);
        let (right, up, forward) = build_camera_basis(yaw_deg, pitch_c, roll_deg);
        let tan_y = (fov_c.to_radians() * 0.5).tan();
        let tan_x = tan_y * aspect;

        let mut num_x = 0.0f32;
        let mut num_y = 0.0f32;
        let mut den = 0.0f32;
        let mut proj_buf = [(0.0f32, 0.0f32, 0.0f32); 64];
        let n = rel_pts.len();
        let mut proj_vec: Vec<(f32, f32, f32)> = if n > 64 {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };

        for i in 0..n {
            let r = rel_pts[i];
            let rx = r.dot(right);
            let ry = r.dot(up);
            let rz = r.dot(forward);
            let (px, py, s) = if ortho {
                let half_y = d * tan_y;
                let half_x = half_y * aspect;
                (rx / half_x, ry / half_y, 1.0)
            } else {
                let z = rz + d;
                if z <= 0.05 {
                    let pen = 1e12 + (0.05 - z) * 1e9;
                    return (pen, pen, [0.0, 0.0]);
                }
                (rx / (z * tan_x), ry / (z * tan_y), d / z)
            };
            let (tx, ty) = targets_ndc[i];
            num_x += s * (tx - px);
            num_y += s * (ty - py);
            den += s * s;
            if n <= 64 {
                proj_buf[i] = (px, py, s);
            } else {
                proj_vec.push((px, py, s));
            }
        }
        let ox = (num_x / den.max(1e-8)).clamp(-1.5, 1.5);
        let oy = (num_y / den.max(1e-8)).clamp(-1.5, 1.5);
        let slice = if n <= 64 { &proj_buf[..n] } else { &proj_vec[..] };
        let mut err_sq_sum = 0.0f32;
        let hw = w * 0.5;
        let hh = h * 0.5;
        for i in 0..n {
            let (px, py, s) = slice[i];
            let (tx, ty) = targets_ndc[i];
            let dx = (px + s * ox - tx) * hw;
            let dy = (py + s * oy - ty) * hh;
            err_sq_sum += dx * dx + dy * dy;
        }
        let mse = err_sq_sum / n as f32;
        // Tiny regularizer only when FOV is free so genuine telephoto/wide signals dominate cleanly
        let reg = if apply_fov_bounds {
            0.0004 * (fov_c - 30.0).powi(2)
        } else {
            0.0
        };
        let penalty = if pitch_deg != pitch_c {
            (pitch_deg - pitch_c).powi(2) * 100.0
        } else {
            0.0
        } + if apply_fov_bounds && fov_deg != fov_c {
            (fov_deg - fov_c).powi(2) * 100.0
        } else {
            0.0
        } + if dist != d {
            (dist.ln() - d.ln()).powi(2) * 1000.0
        } else {
            0.0
        };
        (mse + reg + penalty, mse, [ox, oy])
    };

    // 1. Global coarse grid search over yaw x pitch (analytically estimating distance per angle)
    // Parameter vectors: [yaw, pitch, ln(distance), fov, roll]
    let roll0 = initial.roll_deg;
    let mut seeds: Vec<(f32, [f32; 5])> = Vec::new();
    let seed_fov = if free_fov {
        fixed_fov.clamp(PNP_FREE_FOV_MIN, PNP_FREE_FOV_MAX)
    } else {
        fixed_fov
    };
    let tan_y0 = (seed_fov.to_radians() * 0.5).tan();
    let tan_x0 = tan_y0 * aspect;
    for yi in 0..24 {
        let yaw = -180.0 + yi as f32 * 15.0;
        for pi in 0..9 {
            let pitch = -60.0 + pi as f32 * 15.0;
            let (right, up, _forward) = build_camera_basis(yaw, pitch, roll0);
            let std_3d = (rel_pts
                .iter()
                .map(|r| (r.dot(right) / tan_x0).powi(2) + (r.dot(up) / tan_y0).powi(2))
                .sum::<f32>()
                / rel_pts.len() as f32)
                .sqrt()
                .max(0.05);
            let d_est = (std_3d / std_2d).clamp(spread * 1.15, max_dist * 0.9);
            let (loss, _, _) = eval_pose_raw(yaw, pitch, roll0, d_est, seed_fov, free_fov);
            seeds.push((loss, [yaw, pitch, d_est.ln(), seed_fov, roll0]));
        }
    }
    // Also seed from the user's current camera options
    {
        let d_init = initial
            .distance
            .unwrap_or((spread / tan_y0).clamp(spread * 1.5, max_dist * 0.5))
            .clamp(min_dist, max_dist);
        let (loss, _, _) = eval_pose_raw(initial.yaw_deg, initial.pitch_deg, roll0, d_init, seed_fov, free_fov);
        seeds.push((loss, [initial.yaw_deg, initial.pitch_deg, d_init.ln(), seed_fov, roll0]));
    }
    seeds.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Nelder-Mead simplex optimizer over the free parameters `free` (indices into the vector);
    // the others keep their value from `start`
    let run_nm_fn = |free: &[usize],
                     start: [f32; 5],
                     step: [f32; 5],
                     iters: usize,
                     eval_fn: &dyn Fn(&[f32; 5]) -> f32|
     -> (f32, [f32; 5]) {
        let dim = free.len();
        let m = dim + 1;
        let mut simp = vec![start; m];
        for (j, &k) in free.iter().enumerate() {
            simp[j + 1][k] += step[k];
        }
        let mut fvals: Vec<f32> = simp.iter().map(eval_fn).collect();

        for _ in 0..iters {
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| fvals[a].total_cmp(&fvals[b]));
            let best = order[0];
            let worst = order[m - 1];
            let second_worst = order[m - 2];

            if (fvals[worst] - fvals[best]).abs() < 1e-6 {
                break;
            }

            let mut centroid = start;
            for &k in free {
                centroid[k] = order[..dim].iter().map(|&idx| simp[idx][k]).sum::<f32>() / dim as f32;
            }
            // a point along the line from the centroid through the worst vertex
            let along = |t: f32| -> [f32; 5] {
                let mut x = start;
                for &k in free {
                    x[k] = centroid[k] + t * (simp[worst][k] - centroid[k]);
                }
                x
            };

            let xr = along(-1.0);
            let fr = eval_fn(&xr);
            if fr < fvals[second_worst] && fr >= fvals[best] {
                simp[worst] = xr;
                fvals[worst] = fr;
                continue;
            }
            if fr < fvals[best] {
                let xe = along(-2.0);
                let fe = eval_fn(&xe);
                if fe < fr {
                    simp[worst] = xe;
                    fvals[worst] = fe;
                } else {
                    simp[worst] = xr;
                    fvals[worst] = fr;
                }
                continue;
            }
            let xc = along(0.5);
            let fc = eval_fn(&xc);
            if fc < fvals[worst] {
                simp[worst] = xc;
                fvals[worst] = fc;
                continue;
            }
            let xb = simp[best];
            for &idx in &order[1..] {
                for &k in free {
                    simp[idx][k] = xb[k] + 0.5 * (simp[idx][k] - xb[k]);
                }
                fvals[idx] = eval_fn(&simp[idx]);
            }
        }
        let mut best_i = 0;
        for i in 1..m {
            if fvals[i] < fvals[best_i] {
                best_i = i;
            }
        }
        (fvals[best_i], simp[best_i])
    };

    let mut free: Vec<usize> = vec![0, 1, 2];
    if free_fov {
        free.push(3);
    }
    if fit_roll {
        free.push(4);
    }
    let eval_main = |v: &[f32; 5]| -> f32 {
        let fov = if free_fov { v[3] } else { fixed_fov };
        eval_pose_raw(v[0], v[1], v[4], v[2].exp(), fov, free_fov).0
    };

    // Multi-start polish from top 6 diverse seeds
    let mut best_loss = f32::INFINITY;
    let mut best_params = seeds[0].1;
    let mut tried: Vec<[f32; 5]> = Vec::new();
    for &(_, cand) in &seeds {
        let too_close = tried.iter().any(|p| {
            let dy = ((p[0] - cand[0] + 540.0) % 360.0 - 180.0).abs();
            dy < 12.0 && (p[1] - cand[1]).abs() < 12.0
        });
        if too_close {
            continue;
        }
        tried.push(cand);
        let (_, p1) = run_nm_fn(&free, cand, [10.0, 8.0, 0.25, 8.0, 6.0], 260, &eval_main);
        let (l2, p2) = run_nm_fn(&free, p1, [2.0, 1.5, 0.06, 2.5, 1.5], 200, &eval_main);
        if l2 < best_loss {
            best_loss = l2;
            best_params = p2;
        }
        if tried.len() >= 6 {
            break;
        }
    }
    let (_, best_params) = run_nm_fn(&free, best_params, [0.4, 0.3, 0.015, 0.6, 0.3], 160, &eval_main);

    let mut yaw_deg = (best_params[0] + 180.0).rem_euclid(360.0) - 180.0;
    if yaw_deg <= -180.0 {
        yaw_deg += 360.0;
    }
    let pitch_deg = best_params[1].clamp(-85.0, 85.0);
    let distance = best_params[2].exp().clamp(min_dist, max_dist);
    let fov_deg = if free_fov {
        best_params[3].clamp(PNP_FREE_FOV_MIN, PNP_FREE_FOV_MAX)
    } else {
        fixed_fov
    };
    let roll_deg = if fit_roll {
        (best_params[4] + 180.0).rem_euclid(360.0) - 180.0
    } else {
        roll0
    };
    let (_, _, offset) = eval_pose_raw(yaw_deg, pitch_deg, roll_deg, distance, fov_deg, free_fov);

    // Build exact Camera matching `solve_auto_camera` to verify exact projections & residuals
    let mut verify_opts = initial.clone();
    verify_opts.width = width;
    verify_opts.height = height;
    verify_opts.yaw_deg = yaw_deg;
    verify_opts.pitch_deg = pitch_deg;
    verify_opts.roll_deg = roll_deg;
    verify_opts.fov_deg = fov_deg;
    verify_opts.target = Some(target);
    verify_opts.distance = Some(distance);
    verify_opts.offset = offset;
    let empty_mesh = Mesh::new();
    let cam = solve_auto_camera(&empty_mesh, &verify_opts);

    let mut residuals = Vec::with_capacity(landmarks.len());
    let mut sum_sq = 0.0f32;
    let mut max_err = 0.0f32;
    let mut v_sum_sq = 0.0f32;
    let mut v_count = 0usize;
    for l in landmarks {
        let proj_uv = if let Some((sx, sy, _)) = cam.project(l.world, w, h) {
            [sx / w, sy / h]
        } else {
            [0.0, 0.0]
        };
        let dx = (proj_uv[0] - l.uv[0]) * w;
        let dy = (proj_uv[1] - l.uv[1]) * h;
        let err_px = (dx * dx + dy * dy).sqrt();
        if l.verify_only {
            v_sum_sq += err_px * err_px;
            v_count += 1;
        } else {
            sum_sq += err_px * err_px;
            if err_px > max_err {
                max_err = err_px;
            }
        }
        residuals.push(FitLandmarkResidual {
            label: l.label.clone(),
            world: l.world,
            target_uv: l.uv,
            proj_uv,
            err_px,
            verify_only: l.verify_only,
        });
    }
    let rmse_px = (sum_sq / active.len() as f32).sqrt();
    let verify_rmse_px = if v_count > 0 {
        Some((v_sum_sq / v_count as f32).sqrt())
    } else {
        None
    };

    // Bound & conditioning diagnostics for free-FOV solves
    let mut warnings: Vec<String> = Vec::new();
    if free_fov {
        if (fov_deg - PNP_FREE_FOV_MIN).abs() < 0.15 {
            warnings.push(format!(
                "fov hit lower bound ({PNP_FREE_FOV_MIN:.1} deg) — near-orthographic / telephoto; consider --ortho or locking --fov"
            ));
        } else if (fov_deg - PNP_FREE_FOV_MAX).abs() < 0.15 {
            warnings.push(format!(
                "fov hit upper bound ({PNP_FREE_FOV_MAX:.1} deg) — check landmark accuracy or lock --fov"
            ));
        }

        // Sensitivity test: re-solve (yaw, pitch, dist, offset) at fov ± 3 deg to detect fov/distance trade-off degeneracy
        let tan_best = (fov_deg.to_radians() * 0.5).tan();
        let probe_fov_rmse = |test_fov: f32| -> f32 {
            let tan_t = (test_fov.to_radians() * 0.5).tan();
            let d_scaled = (distance * tan_best / tan_t).clamp(min_dist, max_dist);
            let eval_fixed = |v: &[f32; 5]| -> f32 {
                eval_pose_raw(v[0], v[1], v[4], v[2].exp(), test_fov, false).1
            };
            let probe_free: &[usize] = if fit_roll { &[0, 1, 2, 4] } else { &[0, 1, 2] };
            let (_, p_opt) = run_nm_fn(
                probe_free,
                [yaw_deg, pitch_deg, d_scaled.ln(), test_fov, roll_deg],
                [1.5, 1.0, 0.08, 0.0, 0.5],
                120,
                &eval_fixed,
            );
            eval_pose_raw(p_opt[0], p_opt[1], p_opt[4], p_opt[2].exp(), test_fov, false)
                .1
                .max(0.0)
                .sqrt()
        };
        let f_lo = (fov_deg - 3.0).max(PNP_FREE_FOV_MIN);
        let f_hi = (fov_deg + 3.0).min(PNP_FREE_FOV_MAX);
        let mut worst_flat = f32::INFINITY;
        let mut lo_rmse = rmse_px;
        let mut hi_rmse = rmse_px;
        if (fov_deg - f_lo) >= 1.0 {
            lo_rmse = probe_fov_rmse(f_lo);
            worst_flat = worst_flat.min((lo_rmse - rmse_px).max(0.0));
        }
        if (f_hi - fov_deg) >= 1.0 {
            hi_rmse = probe_fov_rmse(f_hi);
            worst_flat = worst_flat.min((hi_rmse - rmse_px).max(0.0));
        }
        if worst_flat.is_finite() && worst_flat < 0.8 {
            warnings.push(format!(
                "fov/distance weakly constrained (delta_rmse={worst_flat:.2}px over +/-3 deg; rmse@{f_lo:.1}deg={lo_rmse:.2}px, rmse@{f_hi:.1}deg={hi_rmse:.2}px) — add wider-depth landmarks or lock --fov"
            ));
        }
    }

    // A tilted reference with roll locked: would freeing roll fit clearly better?
    if !fit_roll && !ortho && active.len() >= 4 {
        let start = [yaw_deg, pitch_deg, distance.ln(), fov_deg, roll_deg];
        let mut free_r = free.clone();
        free_r.push(4);
        let (_, p_r) = run_nm_fn(&free_r, start, [0.4, 0.3, 0.015, 0.6, 2.0], 240, &eval_main);
        let fov_r = if free_fov { p_r[3] } else { fixed_fov };
        let rmse_now = eval_pose_raw(yaw_deg, pitch_deg, roll_deg, distance, fov_deg, free_fov).1.max(0.0).sqrt();
        let rmse_r = eval_pose_raw(p_r[0], p_r[1], p_r[4], p_r[2].exp(), fov_r, free_fov).1.max(0.0).sqrt();
        if rmse_r < 0.85 * rmse_now && rmse_now - rmse_r > 1.0 {
            warnings.push(format!(
                "reference looks rolled: rmse {rmse_now:.2}px -> {rmse_r:.2}px with roll free (roll={:.2} deg) — pass --fit-roll",
                p_r[4]
            ));
        }
    }

    Ok(PnpSolveResult {
        yaw_deg,
        pitch_deg,
        roll_deg,
        roll_free: fit_roll,
        fov_deg,
        fov_locked: !free_fov,
        target,
        distance,
        offset,
        rmse_px,
        max_err_px: max_err,
        verify_rmse_px,
        warnings,
        residuals,
    })
}

fn draw_ground_grid(
    color_buf: &mut [f32],
    depth_buf: &mut [f32],
    sw: usize,
    sh: usize,
    cam: &Camera,
    mesh: &Mesh,
) {
    let bb = mesh.compute_bounds();
    let max_xz = if bb.is_valid() {
        bb.min.x.abs().max(bb.max.x.abs()).max(bb.min.z.abs()).max(bb.max.z.abs())
    } else {
        1.0
    };
    let extent = (max_xz.ceil() as i32 + 1).clamp(2, 10);
    let sw_f = sw as f32;
    let sh_f = sh as f32;

    let mut draw_seg = |a: Vec3, b: Vec3, col: [f32; 3]| {
        let steps = 24;
        for i in 0..steps {
            let t0 = i as f32 / steps as f32;
            let t1 = (i + 1) as f32 / steps as f32;
            let (Some(p0), Some(p1)) = (
                cam.project(a.lerp(b, t0), sw_f, sh_f),
                cam.project(a.lerp(b, t1), sw_f, sh_f),
            ) else {
                continue;
            };
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let n = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
            for k in 0..=n {
                let u = k as f32 / n as f32;
                let x = (p0.0 + dx * u) as i32;
                let y = (p0.1 + dy * u) as i32;
                let z = p0.2 + (p1.2 - p0.2) * u;
                if x >= 0 && y >= 0 && x < sw as i32 && y < sh as i32 {
                    let idx = y as usize * sw + x as usize;
                    if z < depth_buf[idx] {
                        let p = idx * 3;
                        color_buf[p] = color_buf[p] * 0.6 + col[0] * 0.4;
                        color_buf[p + 1] = color_buf[p + 1] * 0.6 + col[1] * 0.4;
                        color_buf[p + 2] = color_buf[p + 2] * 0.6 + col[2] * 0.4;
                    }
                }
            }
        }
    };

    let e = extent as f32;
    for i in -extent..=extent {
        let fi = i as f32;
        let col_x = if i == 0 { [0.78, 0.30, 0.30] } else { [0.58, 0.63, 0.70] };
        let col_z = if i == 0 { [0.28, 0.45, 0.80] } else { [0.58, 0.63, 0.70] };
        draw_seg(Vec3::new(-e, 0.0, fi), Vec3::new(e, 0.0, fi), col_x);
        draw_seg(Vec3::new(fi, 0.0, -e), Vec3::new(fi, 0.0, e), col_z);
    }
}

fn draw_axis_triad(canvas: &mut Canvas, cam: &Camera) {
    let cx = canvas.width as i32 - 34;
    let cy = canvas.height as i32 - 30;
    let len = 20.0f32;
    let axes = [
        (Vec3::X, [235, 80, 80, 255], "X"),
        (Vec3::Y, [90, 220, 110, 255], "Y"),
        (Vec3::Z, [90, 155, 245, 255], "Z"),
    ];
    for (dir, col, lbl) in axes {
        let sx = (dir.dot(cam.right) * len).round() as i32;
        let sy = (-dir.dot(cam.up) * len).round() as i32;
        canvas.draw_line(cx, cy, cx + sx, cy + sy, col);
        canvas.draw_text(cx + sx + if sx >= 0 { 2 } else { -7 }, cy + sy - 3, lbl, col, 1);
    }
}

fn prepare_render_mesh(mesh: &Mesh, opts: &RenderOptions) -> Option<Mesh> {
    let has_active_morphs = mesh.morphs.iter().any(|m| m.default_weight.abs() > 1e-6);
    let has_filter = !opts.only_parts.is_empty() || !opts.hide_parts.is_empty();
    if mesh.nodes.is_empty() && !has_active_morphs && !has_filter {
        return None;
    }
    let flat = if mesh.nodes.is_empty() && !has_active_morphs {
        mesh.clone()
    } else {
        mesh.flattened_visual()
    };
    Some(if has_filter {
        filter_mesh_by_tags(&flat, &opts.only_parts, &opts.hide_parts)
    } else {
        flat
    })
}

pub fn render_to_png(mesh: &Mesh, palette: &Palette, opts: &RenderOptions) -> Vec<u8> {
    let prepared = prepare_render_mesh(mesh, opts);
    let render_mesh = prepared.as_ref().unwrap_or(mesh);
    let mut o = opts.clone();
    if o.hud && o.label.is_none() {
        let bb = render_mesh.compute_bounds();
        let sz = if bb.is_valid() { bb.size() } else { Vec3::ZERO };
        o.label = Some(format!(
            "YAW:{:.0} PITCH:{:.0} | {:.2}x{:.2}x{:.2} | {} TRIS",
            o.yaw_deg, o.pitch_deg, sz.x, sz.y, sz.z, render_mesh.tris.len()
        ));
    }
    let c = render_view_canvas(render_mesh, palette, &o);
    encode_rgba(c.width as u32, c.height as u32, &c.rgba)
}

/// Render a 2x2 turntable contact sheet (`yaw`, `yaw+90`, `yaw+180`, `yaw+270`) with clean HUD footer.
pub fn render_turntable_png(mesh: &Mesh, palette: &Palette, opts: &RenderOptions) -> Vec<u8> {
    let prepared = prepare_render_mesh(mesh, opts);
    let mesh = prepared.as_ref().unwrap_or(mesh);
    let cell_w = opts.width.max(160);
    let cell_h = opts.height.max(120);
    let total_w = cell_w as usize * 2;
    let footer_h = if opts.hud { 22usize } else { 0 };
    let total_h = cell_h as usize * 2 + footer_h;

    let angles = [
        (opts.yaw_deg, "VIEW 0 (+0)"),
        (opts.yaw_deg + 90.0, "VIEW 1 (+90)"),
        (opts.yaw_deg + 180.0, "VIEW 2 (+180)"),
        (opts.yaw_deg + 270.0, "VIEW 3 (+270)"),
    ];
    let mut out = Canvas::new(total_w, total_h, [18, 20, 24, 255]);

    for (idx, (yaw, name)) in angles.iter().enumerate() {
        let mut sub = opts.clone();
        sub.width = cell_w;
        sub.height = cell_h;
        sub.yaw_deg = *yaw;
        sub.ref_image = None;
        sub.label = Some(format!("{name} Y:{:.0} P:{:.0}", yaw % 360.0, sub.pitch_deg));
        let cell = render_view_canvas(mesh, palette, &sub);
        let ox = (idx % 2) * cell_w as usize;
        let oy = (idx / 2) * cell_h as usize;
        for y in 0..cell.height {
            let src_start = y * cell.width * 4;
            let dst_start = ((oy + y) * total_w + ox) * 4;
            out.rgba[dst_start..dst_start + cell.width * 4]
                .copy_from_slice(&cell.rgba[src_start..src_start + cell.width * 4]);
        }
    }

    // Crisp divider lines between quadrants
    out.fill_rect(cell_w as i32 - 1, 0, 2, (cell_h * 2) as i32, [14, 16, 20, 255]);
    out.fill_rect(0, cell_h as i32 - 1, total_w as i32, 2, [14, 16, 20, 255]);

    if opts.hud {
        let bb = mesh.compute_bounds();
        let sz = if bb.is_valid() { bb.size() } else { Vec3::ZERO };
        let has_blend = mesh.tris.iter().any(|t| t.is_translucent);
        let info = format!(
            "BBOX: {:.2}W x {:.2}H x {:.2}D  Y:[{:.2}..{:.2}]  TRIS: {}  DRAWS: {}",
            sz.x,
            sz.y,
            sz.z,
            if bb.is_valid() { bb.min.y } else { 0.0 },
            if bb.is_valid() { bb.max.y } else { 0.0 },
            mesh.tris.len(),
            if has_blend { 2 } else { 1 }
        );
        out.fill_rect(0, (cell_h * 2) as i32, total_w as i32, footer_h as i32, [16, 18, 22, 255]);
        out.draw_text(10, (cell_h * 2) as i32 + 7, &info, [220, 228, 240, 255], 1);
    }

    encode_rgba(out.width as u32, out.height as u32, &out.rgba)
}

fn time_gradient_color(u: f32) -> [u8; 4] {
    let u = u.clamp(0.0, 1.0);
    // Cyan (t=0) -> Gold (t=0.5) -> Coral-Magenta (t=1)
    if u < 0.5 {
        let t = u * 2.0;
        [
            (40.0 + (255.0 - 40.0) * t) as u8,
            (225.0 + (215.0 - 225.0) * t) as u8,
            (255.0 + (60.0 - 255.0) * t) as u8,
            255,
        ]
    } else {
        let t = (u - 0.5) * 2.0;
        [
            (255.0 + (245.0 - 255.0) * t) as u8,
            (215.0 + (75.0 - 215.0) * t) as u8,
            (60.0 + (155.0 - 60.0) * t) as u8,
            255,
        ]
    }
}

/// Render a 2x2 4-view animation debug turnaround with color-graded 3D motion paths,
/// per-frame spacing dots, event rings, and onion-skin wireframe silhouettes at key poses.
pub fn render_anim_paths_png(
    mesh: &Mesh,
    palette: &Palette,
    action: &AnimAction,
    tracked_nodes: &[String],
    opts: &RenderOptions,
) -> Vec<u8> {
    let cell_w = opts.width.max(160);
    let cell_h = opts.height.max(120);
    let total_w = cell_w as usize * 2;
    let footer_h = 22usize;
    let total_h = cell_h as usize * 2 + footer_h;

    let unified_bb = compute_action_bounds(mesh, action, 24);
    let targets: Vec<String> = if tracked_nodes.is_empty() {
        action.animated_targets()
    } else {
        tracked_nodes.to_vec()
    };

    // Sample uniform time steps along the action for motion-path curves + spacing dots
    let sample_steps = ((action.duration * action.fps).round() as usize).clamp(16, 48);
    let mut path_samples: Vec<Vec<(f32, Vec3)>> = vec![Vec::with_capacity(sample_steps + 1); targets.len()];
    for s in 0..=sample_steps {
        let u = s as f32 / sample_steps as f32;
        let t = action.duration * u;
        let (_, pivots) = evaluate_pose(mesh, action, t);
        for (ti, name) in targets.iter().enumerate() {
            if let Some(&pt) = pivots.get(name) {
                path_samples[ti].push((u, pt));
            }
        }
    }

    // Sample event world positions (on first tracked target)
    let mut event_pts: Vec<(Vec3, String)> = Vec::new();
    if let Some(primary) = targets.first() {
        for ev in &action.events {
            let (_, pivots) = evaluate_pose(mesh, action, ev.time);
            if let Some(&pt) = pivots.get(primary) {
                event_pts.push((pt, ev.name.clone()));
            }
        }
    }

    // Base solid pose at t=0 + 3 ghosted onion-skin poses (skip static root mesh only on node-animated models)
    let (base_pose, _) = evaluate_pose(mesh, action, 0.0);
    let strip_static_root = mesh.bones.is_empty() && !mesh.nodes.is_empty();
    let root_static_tris = mesh.tris.len();
    let ghost_fracs = [0.25f32, 0.50, 0.75];
    let ghosts: Vec<(f32, Mesh)> = ghost_fracs
        .iter()
        .map(|&u| {
            let mut gm = evaluate_pose(mesh, action, action.duration * u).0;
            if strip_static_root && root_static_tris > 0 && gm.tris.len() > root_static_tris {
                gm.tris.drain(..root_static_tris);
            }
            (u, gm)
        })
        .collect();

    let angles = [
        (opts.yaw_deg, "VIEW 0 (+0)"),
        (opts.yaw_deg + 90.0, "VIEW 1 (+90)"),
        (opts.yaw_deg + 180.0, "VIEW 2 (+180)"),
        (opts.yaw_deg + 270.0, "VIEW 3 (+270)"),
    ];
    let mut out = Canvas::new(total_w, total_h, [18, 20, 24, 255]);

    for (idx, (yaw, name)) in angles.iter().enumerate() {
        let mut sub = opts.clone();
        sub.width = cell_w;
        sub.height = cell_h;
        sub.yaw_deg = *yaw;
        sub.hud = true;
        sub.focus_bounds = Some(unified_bb);
        sub.label = Some(format!("{name} Y:{:.0} P:{:.0}", yaw % 360.0, sub.pitch_deg));

        let mut cell = render_view_canvas(&base_pose, palette, &sub);
        let cam = solve_auto_camera(&base_pose, &sub);
        let wf = cell_w as f32;
        let hf = cell_h as f32;

        // Draw subtle onion-skin ghost wire silhouettes at intermediate poses
        for (u, gmesh) in &ghosts {
            let gc = time_gradient_color(*u);
            let ghost_col = [gc[0], gc[1], gc[2], 95];
            let step = (gmesh.tris.len() / 220).max(1);
            for tri in gmesh.tris.iter().step_by(step) {
                if let (Some(a), Some(b), Some(c)) = (
                    cam.project(tri.a, wf, hf),
                    cam.project(tri.b, wf, hf),
                    cam.project(tri.c, wf, hf),
                ) {
                    cell.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, ghost_col);
                    cell.draw_line(b.0 as i32, b.1 as i32, c.0 as i32, c.1 as i32, ghost_col);
                }
            }
        }

        // Draw color-graded 3D motion-path curves + per-frame spacing dots
        for samples in &path_samples {
            for w in samples.windows(2) {
                let (u0, p0) = w[0];
                let (_, p1) = w[1];
                if let (Some(s0), Some(s1)) = (cam.project(p0, wf, hf), cam.project(p1, wf, hf)) {
                    let col = time_gradient_color(u0);
                    let (x0, y0) = (s0.0 as i32, s0.1 as i32);
                    let (x1, y1) = (s1.0 as i32, s1.1 as i32);
                    cell.draw_line(x0, y0, x1, y1, col);
                    cell.draw_line(x0 + 1, y0, x1 + 1, y1, col);
                }
            }
            for &(u, pt) in samples {
                if let Some(s) = cam.project(pt, wf, hf) {
                    let col = time_gradient_color(u);
                    let (cx, cy) = (s.0 as i32, s.1 as i32);
                    cell.fill_rect(cx - 2, cy - 2, 5, 5, [18, 22, 30, 220]);
                    cell.fill_rect(cx - 1, cy - 1, 3, 3, col);
                }
            }
        }

        // Draw gold diamond markers at animation event points
        for (pt, _) in &event_pts {
            if let Some(s) = cam.project(*pt, wf, hf) {
                let (cx, cy) = (s.0 as i32, s.1 as i32);
                let gold = [255, 228, 84, 255];
                cell.draw_line(cx, cy - 5, cx + 5, cy, gold);
                cell.draw_line(cx + 5, cy, cx, cy + 5, gold);
                cell.draw_line(cx, cy + 5, cx - 5, cy, gold);
                cell.draw_line(cx - 5, cy, cx, cy - 5, gold);
            }
        }

        let ox = (idx % 2) * cell_w as usize;
        let oy = (idx / 2) * cell_h as usize;
        for y in 0..cell.height {
            let src_start = y * cell.width * 4;
            let dst_start = ((oy + y) * total_w + ox) * 4;
            out.rgba[dst_start..dst_start + cell.width * 4]
                .copy_from_slice(&cell.rgba[src_start..src_start + cell.width * 4]);
        }
    }

    out.fill_rect(cell_w as i32 - 1, 0, 2, (cell_h * 2) as i32, [14, 16, 20, 255]);
    out.fill_rect(0, cell_h as i32 - 1, total_w as i32, 2, [14, 16, 20, 255]);

    let tracked_lbl = if targets.is_empty() {
        "-".to_string()
    } else {
        targets.join(",")
    };
    let info = format!(
        "ACTION: {}  DUR: {:.2}S  FPS: {:.0}  LOOP: {}  PATHS: {}  EVENTS: {}",
        action.name.to_uppercase(),
        action.duration,
        action.fps,
        if action.looping { 1 } else { 0 },
        tracked_lbl.to_uppercase(),
        action.events.len()
    );
    out.fill_rect(0, (cell_h * 2) as i32, total_w as i32, footer_h as i32, [16, 18, 22, 255]);
    out.draw_text(10, (cell_h * 2) as i32 + 7, &info, [220, 228, 240, 255], 1);

    encode_rgba(out.width as u32, out.height as u32, &out.rgba)
}

/// Render a compact, token-efficient thumbnail contact-sheet filmstrip across `frame_count` frames
/// with unified camera framing, per-tile timestamps, and event badges.
pub fn render_anim_sheet_png(
    mesh: &Mesh,
    palette: &Palette,
    action: &AnimAction,
    frame_count: usize,
    opts: &RenderOptions,
) -> Vec<u8> {
    let n = frame_count.clamp(2, 24);
    let cols = if n <= 4 { n } else { 4 };
    let rows = (n + cols - 1) / cols;
    let tile_w = if opts.width == 640 && opts.height == 480 {
        180u32
    } else {
        opts.width.clamp(120, 320)
    };
    let tile_h = if opts.width == 640 && opts.height == 480 {
        150u32
    } else {
        opts.height.clamp(96, 260)
    };
    let footer_h = 22usize;
    let total_w = tile_w as usize * cols;
    let total_h = tile_h as usize * rows + footer_h;

    let unified_bb = compute_action_bounds(mesh, action, 24);
    let mut out = Canvas::new(total_w, total_h, [18, 20, 24, 255]);

    // Precompute frame timestamps; for looping actions space across [0..dur), else [0..dur]
    let times: Vec<f32> = (0..n)
        .map(|i| {
            let denom = if action.looping { n as f32 } else { (n - 1).max(1) as f32 };
            action.duration * (i as f32 / denom)
        })
        .collect();

    for (idx, &t) in times.iter().enumerate() {
        let (posed, _) = evaluate_pose(mesh, action, t);
        let mut sub = opts.clone();
        sub.width = tile_w;
        sub.height = tile_h;
        sub.hud = false;
        sub.focus_bounds = Some(unified_bb);
        let mut tile = render_view_canvas(&posed, palette, &sub);

        // Top-left compact frame & timestamp badge
        let badge = format!("F{:02} {:.2}S", idx, t);
        tile.fill_rect(0, 0, (badge.len() as i32) * 6 + 8, 13, [16, 18, 24, 200]);
        tile.draw_text(4, 3, &badge, [225, 232, 242, 255], 1);

        // Attach any event whose timestamp falls closest to this frame slot
        let half_step = (action.duration / n as f32) * 0.55;
        let ev_hits: Vec<&str> = action
            .events
            .iter()
            .filter(|ev| {
                let d = (ev.time - t).abs();
                let wrap_d = if action.looping {
                    (action.duration - d).abs()
                } else {
                    d
                };
                d.min(wrap_d) <= half_step
            })
            .map(|ev| ev.name.as_str())
            .collect();
        if !ev_hits.is_empty() {
            let ev_lbl = format!("EV:{}", ev_hits.join(",")).to_uppercase();
            let max_chars = ((tile_w as usize).saturating_sub(8) / 6).max(4);
            let shown: String = ev_lbl.chars().take(max_chars).collect();
            tile.fill_rect(0, tile_h as i32 - 14, tile_w as i32, 14, [32, 26, 10, 215]);
            tile.draw_text(4, tile_h as i32 - 11, &shown, [255, 218, 72, 255], 1);
        }

        let ox = (idx % cols) * tile_w as usize;
        let oy = (idx / cols) * tile_h as usize;
        for y in 0..tile.height {
            let src_start = y * tile.width * 4;
            let dst_start = ((oy + y) * total_w + ox) * 4;
            out.rgba[dst_start..dst_start + tile.width * 4]
                .copy_from_slice(&tile.rgba[src_start..src_start + tile.width * 4]);
        }
    }

    // Crisp tile borders
    for c in 1..cols {
        out.fill_rect((c * tile_w as usize) as i32 - 1, 0, 2, (rows * tile_h as usize) as i32, [14, 16, 20, 255]);
    }
    for r in 1..rows {
        out.fill_rect(0, (r * tile_h as usize) as i32 - 1, total_w as i32, 2, [14, 16, 20, 255]);
    }

    let info = format!(
        "SHEET: {}  FRAMES: {}  DUR: {:.2}S  FPS: {:.0}  LOOP: {}  EVENTS: {}",
        action.name.to_uppercase(),
        n,
        action.duration,
        action.fps,
        if action.looping { 1 } else { 0 },
        action.events.len()
    );
    out.fill_rect(0, (rows * tile_h as usize) as i32, total_w as i32, footer_h as i32, [16, 18, 22, 255]);
    out.draw_text(8, (rows * tile_h as usize) as i32 + 7, &info, [220, 228, 240, 255], 1);

    encode_rgba(out.width as u32, out.height as u32, &out.rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pnp_recovers_exact_camera_pose_and_fov() {
        let gt = RenderOptions {
            width: 960,
            height: 720,
            yaw_deg: 52.0,
            pitch_deg: 16.5,
            fov_deg: 28.0,
            target: Some(Vec3::new(0.0, 1.3, -0.2)),
            distance: Some(11.5),
            offset: [0.06, -0.04],
            ..RenderOptions::default()
        };
        let empty = Mesh::new();
        let cam = solve_auto_camera(&empty, &gt);
        let pts = [
            ("nose", Vec3::new(0.0, 1.1, 2.3)),
            ("tail_l", Vec3::new(-0.9, 2.9, -2.5)),
            ("tail_r", Vec3::new(0.9, 2.9, -2.5)),
            ("wing_r", Vec3::new(3.1, 1.2, -1.6)),
            ("wing_l", Vec3::new(-3.1, 1.2, -1.6)),
            ("skid_f", Vec3::new(0.9, 0.05, 1.1)),
            ("skid_r", Vec3::new(0.9, 0.05, -1.5)),
        ];
        let landmarks: Vec<FitLandmark> = pts
            .iter()
            .map(|&(lbl, p)| {
                let (sx, sy, _) = cam.project(p, 960.0, 720.0).unwrap();
                FitLandmark {
                    label: lbl.to_string(),
                    world: p,
                    uv: [sx / 960.0, sy / 720.0],
                    verify_only: false,
                }
            })
            .collect();

        // Start from a completely wrong default camera (yaw=-120, pitch=-20, fov=45)
        let bad_init = RenderOptions {
            width: 960,
            height: 720,
            yaw_deg: -120.0,
            pitch_deg: -20.0,
            fov_deg: 45.0,
            ..RenderOptions::default()
        };
        let res = solve_camera_pnp(&landmarks, 960, 720, &bad_init, false, false).unwrap();
        assert!(res.rmse_px < 0.5, "expected <0.5px RMSE, got {:.3}px", res.rmse_px);
        assert!((res.yaw_deg - gt.yaw_deg).abs() < 0.4, "yaw mismatch: {}", res.yaw_deg);
        assert!((res.pitch_deg - gt.pitch_deg).abs() < 0.4, "pitch mismatch: {}", res.pitch_deg);
        assert!((res.fov_deg - gt.fov_deg).abs() < 1.0, "fov mismatch: {}", res.fov_deg);
    }

    /// Pins projected through a camera rolled `roll` degrees (a tilted photo).
    fn rolled_reference(roll: f32) -> (RenderOptions, Vec<FitLandmark>) {
        let gt = RenderOptions {
            width: 960,
            height: 720,
            yaw_deg: -35.0,
            pitch_deg: 12.0,
            roll_deg: roll,
            fov_deg: 32.0,
            target: Some(Vec3::new(0.2, 1.4, 0.0)),
            distance: Some(14.0),
            offset: [0.08, -0.05],
            ..RenderOptions::default()
        };
        let cam = solve_auto_camera(&Mesh::new(), &gt);
        let pts = [
            Vec3::new(0.0, 1.1, 2.3),
            Vec3::new(-0.9, 2.9, -2.5),
            Vec3::new(0.9, 2.9, -2.5),
            Vec3::new(3.1, 1.2, -1.6),
            Vec3::new(-3.1, 1.2, -1.6),
            Vec3::new(0.9, 0.05, 1.1),
            Vec3::new(-0.9, 0.05, -1.5),
            Vec3::new(0.0, 3.6, 0.4),
        ];
        let landmarks = pts
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let (sx, sy, _) = cam.project(p, 960.0, 720.0).unwrap();
                FitLandmark { label: format!("p{i}"), world: p, uv: [sx / 960.0, sy / 720.0], verify_only: false }
            })
            .collect();
        (gt, landmarks)
    }

    #[test]
    fn roll_turns_the_picture_counter_clockwise() {
        let level = RenderOptions { width: 800, height: 800, yaw_deg: 0.0, pitch_deg: 0.0, fov_deg: 40.0,
                                    target: Some(Vec3::ZERO), distance: Some(10.0), ..RenderOptions::default() };
        let rolled = RenderOptions { roll_deg: 10.0, ..level.clone() };
        let p = Vec3::new(2.0, 0.0, 0.0); // right of the target, on the level horizon
        let (_, y0, _) = solve_auto_camera(&Mesh::new(), &level).project(p, 800.0, 800.0).unwrap();
        let (x1, y1, _) = solve_auto_camera(&Mesh::new(), &rolled).project(p, 800.0, 800.0).unwrap();
        assert!((y0 - 400.0).abs() < 1e-3);
        assert!(y1 < 380.0 && x1 > 400.0, "a point right of centre rises: ({x1}, {y1})");
        // the target itself stays put: roll is about the view axis
        let (cx, cy, _) = solve_auto_camera(&Mesh::new(), &rolled).project(Vec3::ZERO, 800.0, 800.0).unwrap();
        assert!((cx - 400.0).abs() < 1e-3 && (cy - 400.0).abs() < 1e-3);
    }

    #[test]
    fn pnp_fits_roll_of_a_tilted_reference_and_suggests_it_when_locked() {
        let (gt, landmarks) = rolled_reference(7.0);
        let init = RenderOptions { width: 960, height: 720, ..RenderOptions::default() };
        let res = solve_camera_pnp(&landmarks, 960, 720, &init, false, true).unwrap();
        assert!(res.roll_free);
        assert!(res.rmse_px < 0.5, "expected <0.5px RMSE, got {:.3}px", res.rmse_px);
        assert!((res.roll_deg - gt.roll_deg).abs() < 0.3, "roll mismatch: {}", res.roll_deg);
        assert!((res.yaw_deg - gt.yaw_deg).abs() < 0.5, "yaw mismatch: {}", res.yaw_deg);
        assert!((res.pitch_deg - gt.pitch_deg).abs() < 0.5, "pitch mismatch: {}", res.pitch_deg);

        // roll locked at 0: a worse fit, and a warning pointing at --fit-roll
        let locked = solve_camera_pnp(&landmarks, 960, 720, &init, false, false).unwrap();
        assert!(!locked.roll_free && locked.roll_deg == 0.0);
        assert!(locked.rmse_px > 5.0, "a 7 deg tilt should not fit level: {:.2}px", locked.rmse_px);
        assert!(locked.warnings.iter().any(|w| w.contains("--fit-roll")), "{:?}", locked.warnings);

        // a level reference: no such warning, and a free roll stays level
        let (_, level) = rolled_reference(0.0);
        let res0 = solve_camera_pnp(&level, 960, 720, &init, false, false).unwrap();
        assert!(!res0.warnings.iter().any(|w| w.contains("--fit-roll")), "{:?}", res0.warnings);
        let res0f = solve_camera_pnp(&level, 960, 720, &init, false, true).unwrap();
        assert!(res0f.roll_deg.abs() < 0.2, "level reference solved with roll {}", res0f.roll_deg);
    }

    #[test]
    fn pnp_locked_narrow_telephoto_fov_and_verify_only_pins_and_probes() {
        let gt = RenderOptions {
            width: 960,
            height: 720,
            yaw_deg: 38.0,
            pitch_deg: 9.5,
            fov_deg: 7.5,
            target: Some(Vec3::new(0.0, 1.2, 0.0)),
            distance: Some(42.0),
            offset: [-0.05, 0.03],
            ..RenderOptions::default()
        };
        let empty = Mesh::new();
        let cam = solve_auto_camera(&empty, &gt);
        let pts = [
            ("nose", Vec3::new(0.0, 1.1, 2.3)),
            ("tail_l", Vec3::new(-0.9, 2.9, -2.5)),
            ("tail_r", Vec3::new(0.9, 2.9, -2.5)),
            ("wing_r", Vec3::new(3.1, 1.2, -1.6)),
            ("skid_f", Vec3::new(0.9, 0.05, 1.1)),
            ("skid_r", Vec3::new(0.9, 0.05, -1.5)),
        ];
        let mut landmarks: Vec<FitLandmark> = pts
            .iter()
            .map(|&(lbl, p)| {
                let (sx, sy, _) = cam.project(p, 960.0, 720.0).unwrap();
                FitLandmark {
                    label: lbl.to_string(),
                    world: p,
                    uv: [sx / 960.0, sy / 720.0],
                    verify_only: false,
                }
            })
            .collect();
        // Add a deliberate huge outlier marked `verify_only: true` — must NOT corrupt the solve!
        landmarks.push(FitLandmark {
            label: "bad_wing".to_string(),
            world: Vec3::new(-3.1, 1.2, -1.6),
            uv: [0.90, 0.90],
            verify_only: true,
        });

        let init = RenderOptions {
            width: 960,
            height: 720,
            fov_deg: 7.5,
            ..RenderOptions::default()
        };
        let res = solve_camera_pnp(&landmarks, 960, 720, &init, true, false).unwrap();
        assert!(res.fov_locked);
        assert!((res.fov_deg - 7.5).abs() < 1e-4, "locked fov altered: {}", res.fov_deg);
        assert!(res.rmse_px < 0.3, "expected <0.3px RMSE at locked fov=7.5, got {:.3}px", res.rmse_px);
        assert!(res.verify_rmse_px.unwrap_or(0.0) > 100.0, "verify outlier should have large residual");

        // Free telephoto solve should also reach ~7.5 deg without hitting the old 15-deg clamp
        let res_free = solve_camera_pnp(&landmarks, 960, 720, &RenderOptions { width: 960, height: 720, ..Default::default() }, false, false).unwrap();
        assert!(res_free.fov_deg < 12.0, "expected telephoto fov < 12 deg, got {:.2}", res_free.fov_deg);
        assert!(res_free.rmse_px < 0.5, "free telephoto rmse too high: {:.3}", res_free.rmse_px);

        // Verify project_probe_points matches exact ground-truth projection
        let probes = vec![ProbePoint { label: "nose".to_string(), world: pts[0].1 }];
        let probe_res = project_probe_points(&empty, &probes, &gt);
        let got_uv = probe_res[0].uv.unwrap();
        assert!((got_uv[0] - landmarks[0].uv[0]).abs() < 1e-4);
        assert!((got_uv[1] - landmarks[0].uv[1]).abs() < 1e-4);

        // Invalid locked FOV must return a clear error
        let bad_fov = RenderOptions { width: 960, height: 720, fov_deg: 1.0, ..Default::default() };
        assert!(solve_camera_pnp(&landmarks, 960, 720, &bad_fov, true, false).is_err());
    }

    #[test]
    fn sample_ref_color_trims_ink_outliers_and_reports_spread() {
        // 16x16 image filled with warm ochre (200, 110, 45), plus a 1px black ink stripe along x=7
        let w = 16usize;
        let h = 16usize;
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                if x == 7 {
                    rgba[o..o + 4].copy_from_slice(&[8, 8, 8, 255]);
                } else {
                    rgba[o..o + 4].copy_from_slice(&[200, 110, 45, 255]);
                }
            }
        }
        let img = RefImage { width: w as u32, height: h as u32, rgba };
        // Clean interior sample at (0.2, 0.5) -> pixel (3, 8)
        let clean = sample_ref_color(&img, [0.2, 0.5], 5);
        assert_eq!(clean.srgb, [200, 110, 45]);
        assert_eq!(clean.hex, "#c86e2d");
        assert!(clean.std_rgb < 0.5);

        // Edge-adjacent sample at x=8 (5x5 includes 5 black ink pixels on x=7 -> 20% trimmed away!)
        let near_ink = sample_ref_color(&img, [8.5 / 16.0, 0.5], 5);
        assert_eq!(near_ink.srgb, [200, 110, 45], "trimmed mean should reject 1px ink line");
        assert!(near_ink.std_rgb > 25.0, "full-patch std should flag mixed edge, got {}", near_ink.std_rgb);

        // Verify standalone overlay PNG renders cleanly
        let pick = ColorPickResult {
            label: "ochre".to_string(),
            pal_hex: clean.hex.clone(),
            stops: vec![clean],
        };
        let png = render_ref_overlay_png(&img, 128, 128, None, true, &[pick]);
        assert!(crate::common::png::inspect_and_verify_png(&png).is_ok());
    }
}
