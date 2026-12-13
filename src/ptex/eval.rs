use std::collections::HashMap;

use crate::common::png::{encode_gray16, encode_rgb};
use crate::ptex::buffer::{
    linear_to_srgb_u8, load_png_buffer, sample_gradient_line_from_png, Buf, ColorBuf, GrayBuf,
    NormalConvention, WrapMode,
};
use crate::ptex::noise::{gen_fbm, gen_voronoi};
use crate::ptex::ops::{
    gen_gradient, gen_shape, gen_tile_grid, op_auto_levels, op_blend, op_blur_color, op_blur_gray,
    op_clamp, op_dir_warp, op_distance, op_flood_fill, op_grad_map, op_height_blend, op_hist_scan,
    op_hsl, op_invert, op_levels, op_mix, op_pow, op_quantize, op_slope_blur, op_splatter,
    op_transform, op_warp, SplatterParams,
};
use crate::ptex::parser::{Op, PtexSpec, ValRef};
use crate::ptex::pbr::{
    curvature_from_height, hbao_from_height, measure_seam_gray, measure_seam_vec3,
    normal_from_height,
};

#[derive(Debug, Clone)]
pub struct PtexOutput {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub tile_w: f32,
    pub tile_h: f32,
    pub depth: f32,
    pub wrap: WrapMode,
    pub normal_conv: NormalConvention,
    /// Linear RGB albedo `[r, g, b]` in `0..=1`
    pub albedo: Vec<[f32; 3]>,
    /// Tangent-space unit normal `[nx, ny, nz]` in OpenGL convention (`+X` right, `+Y` up, `+Z` out)
    pub normal: Vec<[f32; 3]>,
    /// Normalized height `0..=1`
    pub height_norm: Vec<f32>,
    /// Ambient occlusion `0..=1`
    pub ao: Vec<f32>,
    /// Roughness `0..=1`
    pub roughness: Vec<f32>,
    /// Metallic `0..=1`
    pub metallic: Vec<f32>,
    pub seam_albedo: f32,
    pub seam_normal: f32,
    pub seam_height: f32,
    pub ao_min: f32,
    pub ao_max: f32,
    pub op_count: usize,
    /// Optional debug-dumped intermediate buffers `(name, png_bytes)`.
    pub dumps: Vec<(String, Vec<u8>)>,
}

impl PtexOutput {
    pub fn encode_basecolor_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        for &c in &self.albedo {
            rgb.push(linear_to_srgb_u8(c[0]));
            rgb.push(linear_to_srgb_u8(c[1]));
            rgb.push(linear_to_srgb_u8(c[2]));
        }
        encode_rgb(self.width as u32, self.height as u32, &rgb)
    }

    pub fn encode_normal_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        let flip_y = self.normal_conv == NormalConvention::DirectX;
        for &n in &self.normal {
            let ny = if flip_y { -n[1] } else { n[1] };
            let enc = |v: f32| {
                ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            rgb.push(enc(n[0]));
            rgb.push(enc(ny));
            rgb.push(enc(n[2].max(0.0)));
        }
        encode_rgb(self.width as u32, self.height as u32, &rgb)
    }

    pub fn encode_height16_png(&self) -> Vec<u8> {
        let gray: Vec<u16> = self
            .height_norm
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect();
        encode_gray16(self.width as u32, self.height as u32, &gray)
    }

    pub fn encode_orm_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        for i in 0..(self.width * self.height) {
            rgb.push((self.ao[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb.push((self.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb.push((self.metallic[i].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        encode_rgb(self.width as u32, self.height as u32, &rgb)
    }
}

fn get_buf<'a>(env: &'a HashMap<String, Buf>, name: &str, line: usize) -> Result<&'a Buf, String> {
    env.get(name)
        .ok_or_else(|| format!("line {line}: undefined buffer '{name}'"))
}

fn get_gray<'a>(
    env: &'a HashMap<String, Buf>,
    name: &str,
    line: usize,
) -> Result<&'a GrayBuf, String> {
    get_buf(env, name, line)?
        .as_gray()
        .map_err(|e| format!("line {line}: buffer '{name}': {e}"))
}

fn get_color<'a>(
    env: &'a HashMap<String, Buf>,
    name: &str,
    line: usize,
) -> Result<&'a ColorBuf, String> {
    get_buf(env, name, line)?
        .as_color()
        .map_err(|e| format!("line {line}: buffer '{name}': {e}"))
}

fn resolve_val_ref(
    r: &ValRef,
    env: &HashMap<String, Buf>,
    w: usize,
    h: usize,
    line: usize,
) -> Result<Buf, String> {
    match r {
        ValRef::Buf(name) => Ok(get_buf(env, name, line)?.clone()),
        ValRef::Scalar(v) => Ok(Buf::Gray(GrayBuf::new(w, h, *v))),
        ValRef::Color(c) => Ok(Buf::Color(ColorBuf::new(w, h, *c))),
    }
}

pub fn compile_ptex(spec: &PtexSpec, dump_names: &[String]) -> Result<PtexOutput, String> {
    let w = spec.size;
    let h = spec.size;
    let wrap = spec.wrap;
    let mut env: HashMap<String, Buf> = HashMap::new();

    for stmt in &spec.stmts {
        let line = stmt.line;
        let result = match &stmt.op {
            Op::Copy(src) => get_buf(&env, src, line)?.clone(),
            Op::ConstGray(v) => Buf::Gray(GrayBuf::new(w, h, *v)),
            Op::ConstColor(c) => Buf::Color(ColorBuf::new(w, h, *c)),
            Op::Load { path, mode } => {
                let full = spec.resolve_path(path);
                load_png_buffer(&full, w, h, *mode, wrap)
                    .map_err(|e| format!("line {line} (load): {e}"))?
            }
            Op::Fbm {
                scale_x,
                scale_y,
                octaves,
                lacunarity,
                gain,
                ridged,
                seed,
            } => Buf::Gray(gen_fbm(
                w,
                h,
                *scale_x,
                *scale_y,
                *octaves,
                *lacunarity,
                *gain,
                *ridged,
                *seed,
                wrap,
            )),
            Op::Voronoi {
                scale_x,
                scale_y,
                jitter,
                mode,
                seed,
            } => Buf::Gray(gen_voronoi(
                w,
                h,
                *scale_x,
                *scale_y,
                *jitter,
                *mode,
                *seed,
                wrap,
            )),
            Op::Shape {
                kind,
                sx,
                sy,
                cx,
                cy,
                bevel,
                rot_deg,
                curve,
            } => Buf::Gray(gen_shape(
                w, h, *kind, *sx, *sy, *cx, *cy, *bevel, *rot_deg, *curve, wrap,
            )),
            Op::Gradient {
                angle_deg,
                freq,
                radial,
                wave,
            } => Buf::Gray(gen_gradient(w, h, *angle_deg, *freq, *radial, *wave)),
            Op::TileGrid {
                rows,
                cols,
                stagger,
                gap,
                bevel,
                rand_h,
                tilt,
                seed,
                out_id,
            } => {
                let (hg, id) = gen_tile_grid(
                    w, h, *rows, *cols, *stagger, *gap, *bevel, *rand_h, *tilt, *seed, wrap,
                );
                if let Some(id_name) = out_id {
                    env.insert(id_name.clone(), Buf::Gray(id));
                }
                Buf::Gray(hg)
            }
            Op::Splatter {
                src,
                mask,
                count,
                scale_min,
                scale_max,
                aspect,
                rot_min,
                rot_max,
                h_min,
                h_max,
                mode,
                seed,
                out_id,
            } => {
                let stamp = get_gray(&env, src, line)?;
                let mask_buf = match mask {
                    Some(m) => Some(get_gray(&env, m, line)?),
                    None => None,
                };
                let params = SplatterParams {
                    count: *count,
                    scale_min: *scale_min,
                    scale_max: *scale_max,
                    aspect: *aspect,
                    rot_min: *rot_min,
                    rot_max: *rot_max,
                    h_min: *h_min,
                    h_max: *h_max,
                    mode: *mode,
                    seed: *seed,
                };
                let (hg, id) = op_splatter(stamp, mask_buf, w, h, &params, wrap);
                if let Some(id_name) = out_id {
                    env.insert(id_name.clone(), Buf::Gray(id));
                }
                Buf::Gray(hg)
            }
            Op::Blur {
                src,
                rad,
                aniso,
                angle_deg,
            } => {
                // Scale pixel radius relative to 512px reference so scripts are resolution-independent
                let px_rad = *rad * (w as f32 / 512.0);
                match get_buf(&env, src, line)? {
                    Buf::Gray(g) => Buf::Gray(op_blur_gray(g, px_rad, *aniso, *angle_deg, wrap)),
                    Buf::Color(c) => Buf::Color(op_blur_color(c, px_rad, *aniso, *angle_deg, wrap)),
                }
            }
            Op::Warp { src, by, strength } => {
                let s = get_buf(&env, src, line)?;
                let g = get_gray(&env, by, line)?;
                op_warp(s, g, *strength, wrap)
            }
            Op::DirWarp {
                src,
                by,
                strength,
                angle_deg,
            } => {
                let s = get_buf(&env, src, line)?;
                let g = get_gray(&env, by, line)?;
                op_dir_warp(s, g, *strength, *angle_deg, wrap)
            }
            Op::SlopeBlur {
                src,
                by,
                strength,
                samples,
                mode,
            } => {
                let s = get_buf(&env, src, line)?;
                let g = get_gray(&env, by, line)?;
                op_slope_blur(s, g, *strength, *samples, *mode, wrap)
            }
            Op::FloodFill {
                src,
                thresh,
                mode,
                seed,
            } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_flood_fill(g, *thresh, *mode, *seed, wrap))
            }
            Op::Distance {
                src,
                thresh,
                max_dist,
                inside,
            } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_distance(g, *thresh, *max_dist, *inside, wrap))
            }
            Op::Quantize { src, steps, smooth } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_quantize(g, *steps, *smooth))
            }
            Op::Transform {
                src,
                tile_x,
                tile_y,
                off_x,
                off_y,
                rot_deg,
                wrap_override,
            } => {
                let s = get_buf(&env, src, line)?;
                op_transform(
                    s,
                    *tile_x,
                    *tile_y,
                    *off_x,
                    *off_y,
                    *rot_deg,
                    wrap_override.unwrap_or(wrap),
                )
            }
            Op::Levels {
                src,
                in_lo,
                in_hi,
                out_lo,
                out_hi,
                gamma,
            } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_levels(g, *in_lo, *in_hi, *out_lo, *out_hi, *gamma))
            }
            Op::AutoLevels { src } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_auto_levels(g))
            }
            Op::HistScan { src, pos, contrast } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_hist_scan(g, *pos, *contrast))
            }
            Op::Invert { src } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_invert(g))
            }
            Op::Pow { src, exp } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_pow(g, *exp))
            }
            Op::Clamp { src, lo, hi } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(op_clamp(g, *lo, *hi))
            }
            Op::Blend {
                a,
                b,
                mode,
                strength,
                mask,
            } => {
                let ba = resolve_val_ref(a, &env, w, h, line)?;
                let bb = resolve_val_ref(b, &env, w, h, line)?;
                let m = match mask {
                    Some(mn) => Some(get_gray(&env, mn, line)?),
                    None => None,
                };
                op_blend(&ba, &bb, *mode, *strength, m)
            }
            Op::HeightBlend {
                a,
                b,
                offset,
                contrast,
                out_mask,
            } => {
                let ga = get_gray(&env, a, line)?;
                let gb = get_gray(&env, b, line)?;
                let (hg, mk) = op_height_blend(ga, gb, *offset, *contrast);
                if let Some(mn) = out_mask {
                    env.insert(mn.clone(), Buf::Gray(mk));
                }
                Buf::Gray(hg)
            }
            Op::Mix { a, b, by } => {
                let ba = resolve_val_ref(a, &env, w, h, line)?;
                let bb = resolve_val_ref(b, &env, w, h, line)?;
                let g = get_gray(&env, by, line)?;
                op_mix(&ba, &bb, g)
            }
            Op::GradMap { src, stops } => {
                let g = get_gray(&env, src, line)?;
                Buf::Color(op_grad_map(g, stops))
            }
            Op::GradMapFromImage {
                src,
                path,
                u0,
                v0,
                u1,
                v1,
                stops,
                radius,
                sort_lum,
            } => {
                let g = get_gray(&env, src, line)?;
                let full = spec.resolve_path(path);
                let sampled = sample_gradient_line_from_png(
                    &full, *u0, *v0, *u1, *v1, *stops, *radius, *sort_lum,
                )
                .map_err(|e| format!("line {line} (grad_map): {e}"))?;
                Buf::Color(op_grad_map(g, &sampled))
            }
            Op::Hsl {
                src,
                h_shift,
                s_mul,
                l_mul,
            } => {
                let c = get_color(&env, src, line)?;
                Buf::Color(op_hsl(c, *h_shift, *s_mul, *l_mul))
            }
            Op::Curvature { src, rad, strength } => {
                let g = get_gray(&env, src, line)?;
                let px_rad = *rad * (w as f32 / 512.0);
                Buf::Gray(curvature_from_height(g, px_rad, *strength, wrap))
            }
            Op::Hbao {
                src,
                rad,
                strength,
                dirs,
            } => {
                let g = get_gray(&env, src, line)?;
                Buf::Gray(hbao_from_height(
                    g,
                    spec.tile_w,
                    spec.tile_h,
                    spec.depth,
                    *rad,
                    *strength,
                    *dirs,
                    wrap,
                ))
            }
        };

        env.insert(stmt.dst.clone(), result);
    }

    // Resolve output channels
    let height_buf = match &spec.output.height {
        Some(r) => resolve_val_ref(r, &env, w, h, 0)?.to_gray(),
        None => GrayBuf::new(w, h, 0.5),
    };

    let albedo_buf = match &spec.output.albedo {
        Some(r) => resolve_val_ref(r, &env, w, h, 0)?.to_color(),
        None => Buf::Gray(height_buf.clone()).to_color(),
    };

    let normal = if spec.output.height.is_some() {
        normal_from_height(&height_buf, spec.tile_w, spec.tile_h, spec.depth, wrap)
    } else {
        vec![[0.0, 0.0, 1.0]; w * h]
    };

    let ao_buf = match &spec.output.ao {
        Some(r) => resolve_val_ref(r, &env, w, h, 0)?.to_gray(),
        None => {
            if spec.output.height.is_some() {
                hbao_from_height(
                    &height_buf,
                    spec.tile_w,
                    spec.tile_h,
                    spec.depth,
                    0.08,
                    1.15,
                    8,
                    wrap,
                )
            } else {
                GrayBuf::new(w, h, 1.0)
            }
        }
    };

    let rough_buf = match &spec.output.rough {
        Some(r) => resolve_val_ref(r, &env, w, h, 0)?.to_gray(),
        None => GrayBuf::new(w, h, 0.78),
    };

    let metal_buf = match &spec.output.metal {
        Some(r) => resolve_val_ref(r, &env, w, h, 0)?.to_gray(),
        None => GrayBuf::new(w, h, 0.0),
    };

    let seam_albedo = measure_seam_vec3(&albedo_buf.data, w, h, wrap);
    let seam_normal = measure_seam_vec3(&normal, w, h, wrap);
    let seam_height = measure_seam_gray(&height_buf, wrap);
    let (ao_min, ao_max) = ao_buf.min_max();

    let mut dumps = Vec::new();
    for name in dump_names {
        let buf = env
            .get(name)
            .ok_or_else(|| format!("--dump: unknown buffer '{name}'"))?;
        dumps.push((name.clone(), buf.encode_debug_png()));
    }

    Ok(PtexOutput {
        name: spec.name.clone(),
        width: w,
        height: h,
        tile_w: spec.tile_w,
        tile_h: spec.tile_h,
        depth: spec.depth,
        wrap,
        normal_conv: spec.normal_conv,
        albedo: albedo_buf.data,
        normal,
        height_norm: height_buf.data,
        ao: ao_buf.data,
        roughness: rough_buf.data,
        metallic: metal_buf.data,
        seam_albedo,
        seam_normal,
        seam_height,
        ao_min,
        ao_max,
        op_count: spec.stmts.len(),
        dumps,
    })
}
