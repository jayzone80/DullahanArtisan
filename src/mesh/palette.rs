use std::collections::HashMap;
use std::path::Path;

use crate::common::font::Canvas;
use crate::common::math::{linear_to_srgb, parse_hex_rgba, srgb_to_linear, Vec2};
use crate::common::png::{encode_rgb, encode_rgba};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradDir {
    None,
    Horiz,
    Vert,
}

#[derive(Debug, Clone)]
pub struct Swatch {
    pub name: String,
    pub col: u32,
    pub row: u32,
    pub span_w: u32,
    pub span_h: u32,
    pub grad_dir: GradDir,
    pub basecolor: [u8; 4], // RGBA sRGB (representative/midpoint color)
    pub roughness: f32,     // 0..1 (representative)
    pub metallic: f32,      // 0..1 (representative)
    pub ao: f32,            // 0..1 (representative)
    pub emissive: [u8; 3],  // RGB sRGB (representative)
    pub emissive_strength: f32, // Linear HDR emissive multiplier (max across stops)
    pub color_stops: Vec<[u8; 4]>,
    pub rough_stops: Vec<f32>,
    pub metal_stops: Vec<f32>,
    pub ao_stops: Vec<f32>,
    pub emissive_stops: Vec<([u8; 3], f32)>,
    pub uv: Vec2,           // exact cell/span center UV
}

impl Swatch {
    #[inline]
    pub fn is_gradient(&self) -> bool {
        self.grad_dir != GradDir::None
    }
    #[inline]
    pub fn is_translucent(&self) -> bool {
        self.color_stops.iter().any(|c| c[3] < 255)
    }
    #[inline]
    pub fn is_emissive(&self) -> bool {
        self.emissive_stops
            .iter()
            .any(|&(rgb, st)| (rgb[0] > 0 || rgb[1] > 0 || rgb[2] > 0) && st > 0.0)
    }

    /// Evaluate linear-RGB interpolated RGBA color at parameter `t` in `0..=1`.
    pub fn eval_color(&self, t: f32) -> [u8; 4] {
        eval_color_stops(&self.color_stops, t)
    }

    pub fn eval_rough(&self, t: f32) -> f32 {
        eval_scalar_stops(&self.rough_stops, t)
    }

    pub fn eval_metal(&self, t: f32) -> f32 {
        eval_scalar_stops(&self.metal_stops, t)
    }

    pub fn eval_ao(&self, t: f32) -> f32 {
        eval_scalar_stops(&self.ao_stops, t)
    }

    /// Evaluate linear HDR emissive radiance `[r, g, b]` at `t` in `0..=1`.
    pub fn eval_emissive_linear(&self, t: f32) -> [f32; 3] {
        let stops = &self.emissive_stops;
        if stops.is_empty() {
            return [0.0; 3];
        }
        let to_lin = |(rgb, st): ([u8; 3], f32)| -> [f32; 3] {
            [
                srgb_to_linear(rgb[0] as f32 / 255.0) * st,
                srgb_to_linear(rgb[1] as f32 / 255.0) * st,
                srgb_to_linear(rgb[2] as f32 / 255.0) * st,
            ]
        };
        if stops.len() == 1 {
            return to_lin(stops[0]);
        }
        let tc = t.clamp(0.0, 1.0);
        let scaled = tc * (stops.len() - 1) as f32;
        let idx = (scaled.floor() as usize).min(stops.len() - 2);
        let frac = scaled - idx as f32;
        let a = to_lin(stops[idx]);
        let b = to_lin(stops[idx + 1]);
        [
            a[0] + (b[0] - a[0]) * frac,
            a[1] + (b[1] - a[1]) * frac,
            a[2] + (b[2] - a[2]) * frac,
        ]
    }

    /// Map normalized gradient coordinate `t` in `0..=1` to exact atlas UV with +0.5 texel inset
    /// on the gradient endpoints and centered cross-axis UV so bilinear filtering never bleeds.
    #[inline]
    pub fn uv_at(&self, t: f32, cols: u32, rows: u32, width: u32, height: u32) -> Vec2 {
        let x0 = (self.col * width / cols) as f32;
        let x1 = ((self.col + self.span_w) * width / cols) as f32;
        let y0 = (self.row * height / rows) as f32;
        let y1 = ((self.row + self.span_h) * height / rows) as f32;
        let tc = t.clamp(0.0, 1.0);
        match self.grad_dir {
            GradDir::Horiz => {
                let span_x = (x1 - x0).max(1.0);
                let px = x0 + 0.5 + tc * (span_x - 1.0).max(0.0);
                let py = (y0 + y1) * 0.5;
                Vec2::new(px / width as f32, py / height as f32)
            }
            GradDir::Vert => {
                let span_y = (y1 - y0).max(1.0);
                let px = (x0 + x1) * 0.5;
                let py = y0 + 0.5 + tc * (span_y - 1.0).max(0.0);
                Vec2::new(px / width as f32, py / height as f32)
            }
            GradDir::None => Vec2::new(
                (x0 + x1) * 0.5 / width as f32,
                (y0 + y1) * 0.5 / height as f32,
            ),
        }
    }
}

fn eval_scalar_stops(stops: &[f32], t: f32) -> f32 {
    if stops.is_empty() {
        return 0.0;
    }
    if stops.len() == 1 {
        return stops[0];
    }
    let tc = t.clamp(0.0, 1.0);
    let scaled = tc * (stops.len() - 1) as f32;
    let idx = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - idx as f32;
    stops[idx] + (stops[idx + 1] - stops[idx]) * frac
}

fn eval_color_stops(stops: &[[u8; 4]], t: f32) -> [u8; 4] {
    if stops.is_empty() {
        return [0, 0, 0, 255];
    }
    if stops.len() == 1 {
        return stops[0];
    }
    let tc = t.clamp(0.0, 1.0);
    let scaled = tc * (stops.len() - 1) as f32;
    let idx = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - idx as f32;
    let a = stops[idx];
    let b = stops[idx + 1];
    let lerp_rgb = |ca: u8, cb: u8| -> u8 {
        let la = srgb_to_linear(ca as f32 / 255.0);
        let lb = srgb_to_linear(cb as f32 / 255.0);
        (linear_to_srgb(la + (lb - la) * frac) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    let alpha = ((a[3] as f32) + (b[3] as f32 - a[3] as f32) * frac)
        .round()
        .clamp(0.0, 255.0) as u8;
    [
        lerp_rgb(a[0], b[0]),
        lerp_rgb(a[1], b[1]),
        lerp_rgb(a[2], b[2]),
        alpha,
    ]
}

#[derive(Debug, Clone)]
pub struct Palette {
    pub cols: u32,
    pub rows: u32,
    pub tile_px: u32,
    pub width: u32,
    pub height: u32,
    pub bg: [u8; 4],
    pub swatches: Vec<Swatch>,
    name_map: HashMap<String, usize>,
    pub basecolor_rgba: Vec<u8>,
    pub orm_rgb: Vec<u8>,
    pub emissive_rgb: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
pub struct ResolvedMat {
    pub uv: Vec2,
    pub is_translucent: bool,
    pub swatch_id: Option<u16>,
}

impl Palette {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read palette '{}': {e}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut cols = 8u32;
        let mut rows = 8u32;
        let mut tile_px = 16u32;
        let mut bg = [0x1Eu8, 0x1E, 0x22, 255];
        let mut default_emit_strength = 1.0f32;
        let mut saw_header = false;

        let mut swatches: Vec<Swatch> = Vec::new();
        let mut name_map: HashMap<String, usize> = HashMap::new();
        let mut occupied: Vec<bool> = Vec::new();

        for (line_idx, raw_line) in text.lines().enumerate() {
            let lineno = line_idx + 1;
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = line.split_whitespace().collect();
            if tokens[0].eq_ignore_ascii_case("grid") {
                if saw_header {
                    return Err(format!("palette line {lineno}: duplicate 'grid' header"));
                }
                if tokens.len() < 2 {
                    return Err(format!("palette line {lineno}: expected 'grid CxR@T' or 'grid N@T'"));
                }
                let (c, r, t) = parse_grid_spec(tokens[1])
                    .map_err(|e| format!("palette line {lineno}: {e}"))?;
                cols = c;
                rows = r;
                tile_px = t;
                for &tok in &tokens[2..] {
                    if let Some(hex) = tok.strip_prefix("bg=") {
                        bg = parse_hex_rgba(hex)
                            .map_err(|e| format!("palette line {lineno}: {e}"))?;
                    } else if let Some(v) = tok
                        .strip_prefix("emit_strength=")
                        .or_else(|| tok.strip_prefix("es="))
                    {
                        default_emit_strength = parse_nonneg(v, lineno, "emit_strength")?;
                    } else if let Ok(t2) = tok.parse::<u32>() {
                        tile_px = t2.max(1);
                    } else {
                        return Err(format!("palette line {lineno}: unknown grid option '{tok}'"));
                    }
                }
                occupied = vec![false; (cols * rows) as usize];
                saw_header = true;
                continue;
            }

            if !saw_header {
                // Allow shorthand header like "8x8@16" or "8x16" on first non-comment line
                if let Ok((c, r, t)) = parse_grid_spec(tokens[0]) {
                    cols = c;
                    rows = r;
                    tile_px = t;
                    occupied = vec![false; (cols * rows) as usize];
                    saw_header = true;
                    continue;
                }
                occupied = vec![false; (cols * rows) as usize];
                saw_header = true;
            }

            if tokens.len() < 2 {
                return Err(format!(
                    "palette line {lineno}: expected '<name> <#hex[>#hex...]> [rough=.88] [metal=0] [emissive=#hex|1[*strength]|-] [ao=1] [es=1] [span=N|WxH] [dir=h|v] [at=c,r]'"
                ));
            }
            let name = tokens[0].to_string();
            let key = name.to_ascii_lowercase();
            if name_map.contains_key(&key) {
                return Err(format!("palette line {lineno}: duplicate swatch name '{name}'"));
            }
            let color_stops = parse_color_stops(tokens[1], lineno)?;
            let basecolor = eval_color_stops(&color_stops, 0.5);

            let mut rough_stops: Vec<f32> = vec![0.88f32];
            let mut metal_stops: Vec<f32> = vec![0.0f32];
            let mut emissive_raw: Vec<([u8; 3], Option<f32>)> = vec![([0u8, 0, 0], None)];
            let mut explicit_emit_strength: Option<f32> = None;
            let mut ao_stops: Vec<f32> = vec![1.0f32];
            let mut explicit_cell: Option<(u32, u32)> = None;
            let mut span_spec: Option<(u32, Option<u32>)> = None; // (n_or_w, optional_h)
            let mut dir_override: Option<GradDir> = None;

            for &tok in &tokens[2..] {
                let Some((k, v)) = tok.split_once('=') else {
                    return Err(format!(
                        "palette line {lineno}: unexpected positional token '{tok}' (use key=val: rough=, metal=, emissive=, ao=, es=, span=, dir=, at=)"
                    ));
                };
                match k.to_ascii_lowercase().as_str() {
                    "at" => {
                        let parts: Vec<&str> = v.split(',').collect();
                        if parts.len() != 2 {
                            return Err(format!("palette line {lineno}: invalid at=c,r '{tok}'"));
                        }
                        let c: u32 = parts[0]
                            .parse()
                            .map_err(|_| format!("palette line {lineno}: bad col in '{tok}'"))?;
                        let r: u32 = parts[1]
                            .parse()
                            .map_err(|_| format!("palette line {lineno}: bad row in '{tok}'"))?;
                        explicit_cell = Some((c, r));
                    }
                    "span" => {
                        if let Some((ws, hs)) = v.split_once('x').or_else(|| v.split_once('X')) {
                            let sw: u32 = ws
                                .parse()
                                .map_err(|_| format!("palette line {lineno}: bad span width in '{tok}'"))?;
                            let sh: u32 = hs
                                .parse()
                                .map_err(|_| format!("palette line {lineno}: bad span height in '{tok}'"))?;
                            if sw == 0 || sh == 0 {
                                return Err(format!("palette line {lineno}: span dimensions must be >= 1"));
                            }
                            span_spec = Some((sw, Some(sh)));
                        } else {
                            let n: u32 = v
                                .parse()
                                .map_err(|_| format!("palette line {lineno}: bad span count in '{tok}'"))?;
                            if n == 0 {
                                return Err(format!("palette line {lineno}: span must be >= 1"));
                            }
                            span_spec = Some((n, None));
                        }
                    }
                    "dir" => {
                        dir_override = Some(match v.to_ascii_lowercase().as_str() {
                            "h" | "horiz" | "horizontal" | "x" | "u" => GradDir::Horiz,
                            "v" | "vert" | "vertical" | "y" => GradDir::Vert,
                            _ => {
                                return Err(format!(
                                    "palette line {lineno}: invalid dir='{v}' (use h|v)"
                                ))
                            }
                        });
                    }
                    "rough" | "roughness" | "r" => {
                        rough_stops = parse_unit_stops(v, lineno, "roughness")?;
                    }
                    "metal" | "metallic" | "m" => {
                        metal_stops = parse_unit_stops(v, lineno, "metallic")?;
                    }
                    "emissive" | "emit" | "e" => {
                        emissive_raw = parse_emissive_stops(v, &color_stops, lineno)?;
                    }
                    "es" | "emit_strength" => {
                        explicit_emit_strength = Some(parse_nonneg(v, lineno, "emit_strength")?);
                    }
                    "ao" => {
                        ao_stops = parse_unit_stops(v, lineno, "ao")?;
                    }
                    _ => {
                        return Err(format!(
                            "palette line {lineno}: unknown swatch option '{tok}' (valid keys: rough=, metal=, emissive=, ao=, es=, span=, dir=, at=)"
                        ));
                    }
                }
            }

            let is_grad = color_stops.len() > 1
                || rough_stops.len() > 1
                || metal_stops.len() > 1
                || ao_stops.len() > 1
                || emissive_raw.len() > 1;

            let (span_w, span_h, grad_dir) = match (span_spec, dir_override) {
                (Some((w, Some(h))), Some(d)) => (w, h, if is_grad { d } else { GradDir::None }),
                (Some((w, Some(h))), None) => {
                    let d = if is_grad {
                        if h > w { GradDir::Vert } else { GradDir::Horiz }
                    } else {
                        GradDir::None
                    };
                    (w, h, d)
                }
                (Some((n, None)), Some(GradDir::Vert)) => {
                    (1, n, if is_grad { GradDir::Vert } else { GradDir::None })
                }
                (Some((n, None)), _) => {
                    (n, 1, if is_grad { GradDir::Horiz } else { GradDir::None })
                }
                (None, Some(d)) => (1, 1, if is_grad { d } else { GradDir::None }),
                (None, None) => (1, 1, if is_grad { GradDir::Horiz } else { GradDir::None }),
            };

            let emissive_stops: Vec<([u8; 3], f32)> = emissive_raw
                .into_iter()
                .map(|(rgb, st_opt)| {
                    let has_rgb = rgb[0] > 0 || rgb[1] > 0 || rgb[2] > 0;
                    let st = if has_rgb {
                        explicit_emit_strength
                            .or(st_opt)
                            .unwrap_or(default_emit_strength)
                    } else {
                        0.0
                    };
                    (rgb, st)
                })
                .collect();

            let roughness = eval_scalar_stops(&rough_stops, 0.5);
            let metallic = eval_scalar_stops(&metal_stops, 0.5);
            let ao = eval_scalar_stops(&ao_stops, 0.5);
            let (emissive, emissive_strength) = emissive_stops
                .iter()
                .copied()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(([0, 0, 0], 0.0));

            let (col, row) = if let Some((c, r)) = explicit_cell {
                if c + span_w > cols || r + span_h > rows {
                    return Err(format!(
                        "palette line {lineno}: swatch ({c},{r}) span {span_w}x{span_h} out of bounds for {cols}x{rows} grid"
                    ));
                }
                for dy in 0..span_h {
                    for dx in 0..span_w {
                        let idx = ((r + dy) * cols + (c + dx)) as usize;
                        if occupied[idx] {
                            return Err(format!(
                                "palette line {lineno}: cell ({},{}) already occupied",
                                c + dx,
                                r + dy
                            ));
                        }
                    }
                }
                for dy in 0..span_h {
                    for dx in 0..span_w {
                        occupied[((r + dy) * cols + (c + dx)) as usize] = true;
                    }
                }
                (c, r)
            } else {
                // Scan from first available row/col for a contiguous free span_w x span_h block
                if span_w > cols || span_h > rows {
                    return Err(format!(
                        "palette line {lineno}: span {span_w}x{span_h} exceeds {cols}x{rows} grid"
                    ));
                }
                let mut placed: Option<(u32, u32)> = None;
                'search: for r in 0..=(rows - span_h) {
                    for c in 0..=(cols - span_w) {
                        let mut free = true;
                        'check: for dy in 0..span_h {
                            for dx in 0..span_w {
                                if occupied[((r + dy) * cols + (c + dx)) as usize] {
                                    free = false;
                                    break 'check;
                                }
                            }
                        }
                        if free {
                            for dy in 0..span_h {
                                for dx in 0..span_w {
                                    occupied[((r + dy) * cols + (c + dx)) as usize] = true;
                                }
                            }
                            placed = Some((c, r));
                            break 'search;
                        }
                    }
                }
                placed.ok_or_else(|| {
                    format!(
                        "palette line {lineno}: grid capacity {} ({cols}x{rows}) exceeded for {span_w}x{span_h} swatch '{name}'",
                        cols * rows
                    )
                })?
            };

            let width = cols * tile_px;
            let height = rows * tile_px;
            let mut sw = Swatch {
                name,
                col,
                row,
                span_w,
                span_h,
                grad_dir,
                basecolor,
                roughness,
                metallic,
                ao,
                emissive,
                emissive_strength,
                color_stops,
                rough_stops,
                metal_stops,
                ao_stops,
                emissive_stops,
                uv: Vec2::ZERO,
            };
            sw.uv = sw.uv_at(0.5, cols, rows, width, height);
            let idx = swatches.len();
            swatches.push(sw);
            name_map.insert(key, idx);
        }

        if swatches.is_empty() {
            return Err("palette contains no color swatches".into());
        }

        let width = cols * tile_px;
        let height = rows * tile_px;
        let mut pal = Self {
            cols,
            rows,
            tile_px,
            width,
            height,
            bg,
            swatches,
            name_map,
            basecolor_rgba: Vec::new(),
            orm_rgb: Vec::new(),
            emissive_rgb: Vec::new(),
        };
        pal.rebuild_atlases();
        Ok(pal)
    }

    /// Returns true if any swatch in this palette is a gradient swatch.
    #[inline]
    pub fn has_gradients(&self) -> bool {
        self.swatches.iter().any(|s| s.is_gradient())
    }

    #[inline]
    pub fn swatch(&self, id: u16) -> Option<&Swatch> {
        self.swatches.get(id as usize)
    }

    /// Maximum HDR emissive strength across all emissive swatches (at least 1.0).
    /// When > 1.0, glTF export emits `KHR_materials_emissive_strength` with this value
    /// while `_emissive.png` texels are scaled in linear space by `swatch_strength / max_strength`.
    pub fn max_emissive_strength(&self) -> f32 {
        self.swatches
            .iter()
            .filter(|s| s.is_emissive())
            .flat_map(|s| s.emissive_stops.iter().map(|&(_, st)| st))
            .fold(1.0f32, f32::max)
    }

    pub fn rebuild_atlases(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        self.basecolor_rgba = vec![0u8; w * h * 4];
        self.orm_rgb = vec![0u8; w * h * 3];
        self.emissive_rgb = vec![0u8; w * h * 3];

        // Fill background defaults
        for i in 0..(w * h) {
            self.basecolor_rgba[i * 4..i * 4 + 4].copy_from_slice(&self.bg);
            // Default ORM: AO=255, Roughness=224 (0.88), Metallic=0
            self.orm_rgb[i * 3] = 255;
            self.orm_rgb[i * 3 + 1] = 224;
            self.orm_rgb[i * 3 + 2] = 0;
        }

        let max_es = self.max_emissive_strength();
        let inv_max_es = if max_es > 1e-6 { 1.0 / max_es } else { 1.0 };

        for sw in &self.swatches {
            let x0 = (sw.col * self.width / self.cols) as usize;
            let x1 = ((sw.col + sw.span_w) * self.width / self.cols) as usize;
            let y0 = (sw.row * self.height / self.rows) as usize;
            let y1 = ((sw.row + sw.span_h) * self.height / self.rows) as usize;
            let span_x = (x1 - x0).max(1);
            let span_y = (y1 - y0).max(1);

            for y in y0..y1 {
                for x in x0..x1 {
                    let t = match sw.grad_dir {
                        GradDir::Horiz => {
                            if span_x <= 1 {
                                0.5
                            } else {
                                (x - x0) as f32 / (span_x - 1) as f32
                            }
                        }
                        GradDir::Vert => {
                            if span_y <= 1 {
                                0.5
                            } else {
                                (y - y0) as f32 / (span_y - 1) as f32
                            }
                        }
                        GradDir::None => 0.5,
                    };
                    let bc = sw.eval_color(t);
                    let ao_b = (sw.eval_ao(t).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let r_b = (sw.eval_rough(t).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let m_b = (sw.eval_metal(t).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let enc_em = if !sw.is_emissive() {
                        [0u8, 0, 0]
                    } else {
                        let em_lin = sw.eval_emissive_linear(t);
                        [
                            (linear_to_srgb((em_lin[0] * inv_max_es).clamp(0.0, 1.0)) * 255.0)
                                .round()
                                .clamp(0.0, 255.0) as u8,
                            (linear_to_srgb((em_lin[1] * inv_max_es).clamp(0.0, 1.0)) * 255.0)
                                .round()
                                .clamp(0.0, 255.0) as u8,
                            (linear_to_srgb((em_lin[2] * inv_max_es).clamp(0.0, 1.0)) * 255.0)
                                .round()
                                .clamp(0.0, 255.0) as u8,
                        ]
                    };

                    let p = y * w + x;
                    self.basecolor_rgba[p * 4..p * 4 + 4].copy_from_slice(&bc);
                    self.orm_rgb[p * 3] = ao_b;
                    self.orm_rgb[p * 3 + 1] = r_b;
                    self.orm_rgb[p * 3 + 2] = m_b;
                    self.emissive_rgb[p * 3..p * 3 + 3].copy_from_slice(&enc_em);
                }
            }
        }
    }

    pub fn encode_basecolor_png(&self) -> Vec<u8> {
        encode_rgba(self.width, self.height, &self.basecolor_rgba)
    }

    pub fn encode_orm_png(&self) -> Vec<u8> {
        encode_rgb(self.width, self.height, &self.orm_rgb)
    }

    pub fn encode_emissive_png(&self) -> Vec<u8> {
        encode_rgb(self.width, self.height, &self.emissive_rgb)
    }

    /// Resolve a material specifier: semantic name, `cell:c,r`, or `uv:u,v`.
    pub fn resolve_mat(&self, spec: &str) -> Result<ResolvedMat, String> {
        if let Some(rest) = spec.strip_prefix("uv:") {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() != 2 {
                return Err(format!("invalid uv specifier '{spec}'"));
            }
            let u: f32 = parts[0].parse().map_err(|_| format!("bad u in '{spec}'"))?;
            let v: f32 = parts[1].parse().map_err(|_| format!("bad v in '{spec}'"))?;
            let uv = Vec2::new(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
            let bc = self.sample_basecolor_nearest(uv);
            return Ok(ResolvedMat {
                uv,
                is_translucent: bc[3] < 255,
                swatch_id: None,
            });
        }
        if let Some(rest) = spec.strip_prefix("cell:") {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() != 2 {
                return Err(format!("invalid cell specifier '{spec}'"));
            }
            let c: u32 = parts[0].parse().map_err(|_| format!("bad col in '{spec}'"))?;
            let r: u32 = parts[1].parse().map_err(|_| format!("bad row in '{spec}'"))?;
            if c >= self.cols || r >= self.rows {
                return Err(format!("cell ({c},{r}) out of bounds"));
            }
            let uv = compute_cell_uv_center(c, r, self.cols, self.rows, self.width, self.height);
            let bc = self.sample_basecolor_nearest(uv);
            return Ok(ResolvedMat {
                uv,
                is_translucent: bc[3] < 255,
                swatch_id: None,
            });
        }
        let key = spec.to_ascii_lowercase();
        if let Some(&idx) = self.name_map.get(&key) {
            let sw = &self.swatches[idx];
            return Ok(ResolvedMat {
                uv: sw.uv,
                is_translucent: sw.is_translucent(),
                swatch_id: Some(idx as u16),
            });
        }
        if let Ok(idx) = spec.parse::<usize>() {
            if idx < self.swatches.len() {
                let sw = &self.swatches[idx];
                return Ok(ResolvedMat {
                    uv: sw.uv,
                    is_translucent: sw.is_translucent(),
                    swatch_id: Some(idx as u16),
                });
            }
        }
        let avail: Vec<&str> = self.swatches.iter().map(|s| s.name.as_str()).collect();
        Err(format!(
            "unknown palette material '{spec}' (available: {})",
            avail.join(", ")
        ))
    }

    #[inline]
    fn uv_to_pixel(&self, uv: Vec2) -> usize {
        let x = ((uv.x.clamp(0.0, 0.999_999) * self.width as f32) as usize)
            .min(self.width as usize - 1);
        let y = ((uv.y.clamp(0.0, 0.999_999) * self.height as f32) as usize)
            .min(self.height as usize - 1);
        y * self.width as usize + x
    }

    #[inline]
    pub fn sample_basecolor_nearest(&self, uv: Vec2) -> [u8; 4] {
        let p = self.uv_to_pixel(uv) * 4;
        [
            self.basecolor_rgba[p],
            self.basecolor_rgba[p + 1],
            self.basecolor_rgba[p + 2],
            self.basecolor_rgba[p + 3],
        ]
    }

    #[inline]
    pub fn sample_orm_nearest(&self, uv: Vec2) -> [f32; 3] {
        let p = self.uv_to_pixel(uv) * 3;
        [
            self.orm_rgb[p] as f32 / 255.0,
            self.orm_rgb[p + 1] as f32 / 255.0,
            self.orm_rgb[p + 2] as f32 / 255.0,
        ]
    }

    #[inline]
    pub fn sample_emissive_nearest(&self, uv: Vec2) -> [f32; 3] {
        let p = self.uv_to_pixel(uv) * 3;
        [
            self.emissive_rgb[p] as f32 / 255.0,
            self.emissive_rgb[p + 1] as f32 / 255.0,
            self.emissive_rgb[p + 2] as f32 / 255.0,
        ]
    }

    /// Sample HDR linear emissive radiance (`srgb_to_linear(texel) * max_emissive_strength()`).
    #[inline]
    pub fn sample_emissive_linear(&self, uv: Vec2) -> [f32; 3] {
        let em = self.sample_emissive_nearest(uv);
        let es = self.max_emissive_strength();
        [
            srgb_to_linear(em[0]) * es,
            srgb_to_linear(em[1]) * es,
            srgb_to_linear(em[2]) * es,
        ]
    }

    #[inline]
    fn bilinear_coords(&self, uv: Vec2) -> (usize, usize, usize, usize, f32, f32) {
        let w = self.width.max(1) as usize;
        let h = self.height.max(1) as usize;
        let fx = (uv.x.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fy = (uv.y.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        (x0, x1, y0, y1, fx - x0 as f32, fy - y0 as f32)
    }

    /// Clamped bilinear basecolor sample (normalized 0..1 sRGB RGBA), matching GPU LINEAR + CLAMP_TO_EDGE.
    #[inline]
    pub fn sample_basecolor_bilinear(&self, uv: Vec2) -> [f32; 4] {
        let w = self.width.max(1) as usize;
        let (x0, x1, y0, y1, tx, ty) = self.bilinear_coords(uv);
        let px = |x: usize, y: usize| {
            let p = (y * w + x) * 4;
            [
                self.basecolor_rgba[p] as f32 / 255.0,
                self.basecolor_rgba[p + 1] as f32 / 255.0,
                self.basecolor_rgba[p + 2] as f32 / 255.0,
                self.basecolor_rgba[p + 3] as f32 / 255.0,
            ]
        };
        let c00 = px(x0, y0);
        let c10 = px(x1, y0);
        let c01 = px(x0, y1);
        let c11 = px(x1, y1);
        let mut out = [0.0f32; 4];
        for k in 0..4 {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    #[inline]
    pub fn sample_orm_bilinear(&self, uv: Vec2) -> [f32; 3] {
        let w = self.width.max(1) as usize;
        let (x0, x1, y0, y1, tx, ty) = self.bilinear_coords(uv);
        let px = |x: usize, y: usize| {
            let p = (y * w + x) * 3;
            [
                self.orm_rgb[p] as f32 / 255.0,
                self.orm_rgb[p + 1] as f32 / 255.0,
                self.orm_rgb[p + 2] as f32 / 255.0,
            ]
        };
        let c00 = px(x0, y0);
        let c10 = px(x1, y0);
        let c01 = px(x0, y1);
        let c11 = px(x1, y1);
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    #[inline]
    pub fn sample_emissive_linear_bilinear(&self, uv: Vec2) -> [f32; 3] {
        let w = self.width.max(1) as usize;
        let (x0, x1, y0, y1, tx, ty) = self.bilinear_coords(uv);
        let px = |x: usize, y: usize| {
            let p = (y * w + x) * 3;
            [
                self.emissive_rgb[p] as f32 / 255.0,
                self.emissive_rgb[p + 1] as f32 / 255.0,
                self.emissive_rgb[p + 2] as f32 / 255.0,
            ]
        };
        let c00 = px(x0, y0);
        let c10 = px(x1, y0);
        let c01 = px(x0, y1);
        let c11 = px(x1, y1);
        let es = self.max_emissive_strength();
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = srgb_to_linear(a + (b - a) * ty) * es;
        }
        out
    }

    /// Render a labeled visual contact sheet PNG showing every tile's color, name, and R/M/E tags.
    pub fn render_swatch_sheet_png(&self) -> Vec<u8> {
        let cell_w = 96i32;
        let cell_h = 54i32;
        let pad = 6i32;
        let header_h = 26i32;
        let w = (self.cols as i32 * (cell_w + pad) + pad) as usize;
        let h = (header_h + self.rows as i32 * (cell_h + pad) + pad) as usize;
        let mut c = Canvas::new(w, h, [24, 24, 28, 255]);

        let max_es = self.max_emissive_strength();
        let hdr_tag = if max_es > 1.0 + 1e-4 {
            format!(" HDR:{max_es:.1}x")
        } else {
            String::new()
        };
        let used_cells: u32 = self.swatches.iter().map(|s| s.span_w * s.span_h).sum();
        let grad_tag = if self.has_gradients() { " GRAD" } else { "" };
        let title = format!(
            "PALETTE {}x{}@{} ({}x{}px) USED:{}/{}{}{}",
            self.cols,
            self.rows,
            self.tile_px,
            self.width,
            self.height,
            used_cells,
            self.cols * self.rows,
            hdr_tag,
            grad_tag
        );
        c.draw_text(8, 8, &title, [230, 232, 240, 255], 1);

        // Draw empty slot outlines
        for r in 0..self.rows as i32 {
            for col in 0..self.cols as i32 {
                let x = pad + col * (cell_w + pad);
                let y = header_h + pad + r * (cell_h + pad);
                c.fill_rect(x, y, cell_w, cell_h, [34, 35, 40, 255]);
                c.stroke_rect(x, y, cell_w, cell_h, [54, 56, 64, 255]);
            }
        }

        for sw in &self.swatches {
            let x = pad + sw.col as i32 * (cell_w + pad);
            let y = header_h + pad + sw.row as i32 * (cell_h + pad);
            let bw = sw.span_w as i32 * cell_w + (sw.span_w as i32 - 1) * pad;
            let bh = sw.span_h as i32 * cell_h + (sw.span_h as i32 - 1) * pad;
            let color_h = bh - 24;

            // Checkerboard under translucent swatches
            if sw.is_translucent() {
                for cy in (0..color_h).step_by(6) {
                    for cx in (0..bw).step_by(6) {
                        let chk = if ((cx / 6) + (cy / 6)) % 2 == 0 { 160 } else { 95 };
                        c.fill_rect(x + cx, y + cy, 6.min(bw - cx), 6.min(color_h - cy), [chk, chk, chk, 255]);
                    }
                }
            }
            match sw.grad_dir {
                GradDir::Horiz => {
                    for dx in 0..bw {
                        let t = if bw <= 1 { 0.5 } else { dx as f32 / (bw - 1) as f32 };
                        c.fill_rect(x + dx, y, 1, color_h, sw.eval_color(t));
                    }
                }
                GradDir::Vert => {
                    for dy in 0..color_h {
                        let t = if color_h <= 1 { 0.5 } else { dy as f32 / (color_h - 1) as f32 };
                        c.fill_rect(x, y + dy, bw, 1, sw.eval_color(t));
                    }
                }
                GradDir::None => {
                    c.fill_rect(x, y, bw, color_h, sw.basecolor);
                }
            }
            c.fill_rect(x, y + color_h, bw, 24, [20, 21, 25, 255]);
            c.stroke_rect(x, y, bw, bh, [75, 78, 88, 255]);

            // Emissive indicator dot
            if sw.is_emissive() {
                c.fill_rect(x + bw - 11, y + 3, 8, 8, [sw.emissive[0], sw.emissive[1], sw.emissive[2], 255]);
                c.stroke_rect(x + bw - 11, y + 3, 8, 8, [255, 255, 255, 255]);
            }

            let max_chars = ((bw - 6) / 6).max(12) as usize;
            let short_name: String = sw.name.chars().take(max_chars).collect();
            c.draw_text(x + 3, y + color_h + 3, &short_name, [235, 235, 240, 255], 1);
            let em_tag = if sw.is_translucent() {
                " A".to_string()
            } else if sw.is_emissive() {
                if (sw.emissive_strength - 1.0).abs() > 0.05 {
                    format!(" E*{:.1}", sw.emissive_strength)
                } else {
                    " E".to_string()
                }
            } else {
                String::new()
            };
            let g_tag = match sw.grad_dir {
                GradDir::Horiz => format!(" G{}H", sw.span_w),
                GradDir::Vert => format!(" G{}V", sw.span_h),
                GradDir::None => String::new(),
            };
            let meta = format!("R{:.1} M{:.1}{}{}", sw.roughness, sw.metallic, em_tag, g_tag);
            c.draw_text(x + 3, y + color_h + 14, &meta, [160, 166, 180, 255], 1);
        }

        encode_rgba(w as u32, h as u32, &c.rgba)
    }
}

pub fn compute_cell_uv_center(
    col: u32,
    row: u32,
    cols: u32,
    rows: u32,
    width: u32,
    height: u32,
) -> Vec2 {
    let x0 = (col * width / cols) as f32;
    let x1 = ((col + 1) * width / cols) as f32;
    let y0 = (row * height / rows) as f32;
    let y1 = ((row + 1) * height / rows) as f32;
    Vec2::new((x0 + x1) * 0.5 / width as f32, (y0 + y1) * 0.5 / height as f32)
}

fn strip_comment(line: &str) -> &str {
    // Only treat `#` as a comment when preceded by start-of-line or whitespace,
    // so hex colors (`#56823a`), HDR emissives (`#FF3A0A*4.5`), and gradient stops
    // (`#3a2415>#6b4628>#8a623c`) are preserved!
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'#' {
            if i == 0 || bytes[i - 1].is_ascii_whitespace() {
                // Check if next token is a hex color (optionally with `>` gradient stops and/or `*<strength>`)
                let rest = &line[i + 1..];
                let tok = rest.split_whitespace().next().unwrap_or("");
                let first_stop = tok.split('>').next().unwrap_or("");
                let (hex_part, mult_ok) = match first_stop.split_once('*') {
                    Some((h, m)) => (h, !m.is_empty() && m.parse::<f32>().is_ok()),
                    None => (first_stop, true),
                };
                let looks_like_hex = mult_ok
                    && (hex_part.len() == 3 || hex_part.len() == 6 || hex_part.len() == 8)
                    && hex_part.bytes().all(|b| b.is_ascii_hexdigit());
                if i == 0 || !looks_like_hex {
                    return &line[..i];
                }
            }
        }
    }
    line
}

fn parse_grid_spec(s: &str) -> Result<(u32, u32, u32), String> {
    // Formats: "8x8@16", "8x4@16", "8@16", or "8x16" (8x8 tiles of 16px)
    if let Some((dim, px_str)) = s.split_once('@') {
        let tile_px: u32 = px_str
            .parse()
            .map_err(|_| format!("invalid tile size in '{s}'"))?;
        let (c, r) = if let Some((cs, rs)) = dim.split_once('x').or_else(|| dim.split_once('X')) {
            (
                cs.parse::<u32>().map_err(|_| format!("bad cols in '{s}'"))?,
                rs.parse::<u32>().map_err(|_| format!("bad rows in '{s}'"))?,
            )
        } else {
            let n: u32 = dim.parse().map_err(|_| format!("bad grid dim in '{s}'"))?;
            (n, n)
        };
        if c == 0 || r == 0 || tile_px == 0 {
            return Err("grid dimensions and tile size must be > 0".into());
        }
        Ok((c, r, tile_px))
    } else if let Some((cs, ts)) = s.split_once('x').or_else(|| s.split_once('X')) {
        // User shorthand: "8x16" => 8x8 tiles, 16px wide
        let n: u32 = cs.parse().map_err(|_| format!("bad grid dim in '{s}'"))?;
        let t: u32 = ts.parse().map_err(|_| format!("bad tile px in '{s}'"))?;
        if n == 0 || t == 0 {
            return Err("grid dimensions and tile size must be > 0".into());
        }
        Ok((n, n, t))
    } else {
        Err(format!("invalid grid spec '{s}' (expected CxR@T, N@T, or NxT)"))
    }
}

fn parse_unit(s: &str, lineno: usize, field: &str) -> Result<f32, String> {
    let v: f32 = s
        .parse()
        .map_err(|_| format!("palette line {lineno}: invalid {field} '{s}'"))?;
    Ok(v.clamp(0.0, 1.0))
}

fn parse_nonneg(s: &str, lineno: usize, field: &str) -> Result<f32, String> {
    let v: f32 = s
        .parse()
        .map_err(|_| format!("palette line {lineno}: invalid {field} '{s}'"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!(
            "palette line {lineno}: {field} must be finite and >= 0 (got '{s}')"
        ));
    }
    Ok(v)
}

fn parse_color_stops(s: &str, lineno: usize) -> Result<Vec<[u8; 4]>, String> {
    let mut out = Vec::new();
    for part in s.split('>') {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("palette line {lineno}: empty color stop in '{s}'"));
        }
        out.push(parse_hex_rgba(p).map_err(|e| format!("palette line {lineno}: {e}"))?);
    }
    if out.is_empty() {
        return Err(format!("palette line {lineno}: missing color in '{s}'"));
    }
    Ok(out)
}

fn parse_unit_stops(s: &str, lineno: usize, field: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in s.split('>') {
        out.push(parse_unit(part.trim(), lineno, field)?);
    }
    Ok(out)
}

fn parse_emissive_stops(
    s: &str,
    color_stops: &[[u8; 4]],
    lineno: usize,
) -> Result<Vec<([u8; 3], Option<f32>)>, String> {
    let parts: Vec<&str> = s.split('>').collect();
    let n = parts.len().max(1);
    let mut out = Vec::with_capacity(n);
    for (idx, part) in parts.iter().enumerate() {
        let t = if n <= 1 { 0.5 } else { idx as f32 / (n - 1) as f32 };
        let bc = eval_color_stops(color_stops, t);
        out.push(parse_emissive(part.trim(), bc, lineno)?);
    }
    Ok(out)
}

fn parse_emissive(
    s: &str,
    basecolor: [u8; 4],
    lineno: usize,
) -> Result<([u8; 3], Option<f32>), String> {
    let (color_part, mult_opt) = match s.split_once('*') {
        Some((c, m)) => (c, Some(parse_nonneg(m, lineno, "emissive strength")?)),
        None => (s, None),
    };
    if color_part == "-"
        || color_part == "0"
        || color_part.eq_ignore_ascii_case("none")
        || color_part.eq_ignore_ascii_case("false")
    {
        Ok(([0, 0, 0], None))
    } else if color_part == "1" || color_part.eq_ignore_ascii_case("true") {
        Ok(([basecolor[0], basecolor[1], basecolor[2]], mult_opt))
    } else {
        let rgba = parse_hex_rgba(color_part).map_err(|e| format!("palette line {lineno}: {e}"))?;
        Ok(([rgba[0], rgba[1], rgba[2]], mult_opt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::png::inspect_and_verify_png;

    #[test]
    fn palette_parse_and_atlases() {
        let src = r#"
grid 4x2@16 bg=#18181c
# name      hex        options
mat_a       #808080    rough=.90
mat_metal   #c0c4c8    rough=.25 metal=1.0
mat_glass   #88bbdd80  rough=.10
mat_glow    #ffeeaa    rough=.35 emissive=#ffaa33 ao=.9
"#;
        let pal = Palette::parse(src).unwrap();
        assert_eq!(pal.width, 64);
        assert_eq!(pal.height, 32);
        assert_eq!(pal.swatches.len(), 4);

        let g = pal.resolve_mat("mat_glass").unwrap();
        assert!(g.is_translucent);
        assert_eq!(pal.sample_basecolor_nearest(g.uv), [0x88, 0xBB, 0xDD, 0x80]);

        let m = pal.resolve_mat("mat_metal").unwrap();
        let orm = pal.sample_orm_nearest(m.uv);
        assert!((orm[0] - 1.0).abs() < 0.01);
        assert!((orm[1] - 0.25).abs() < 0.02);
        assert!((orm[2] - 1.0).abs() < 0.01);

        let png = pal.encode_basecolor_png();
        let info = inspect_and_verify_png(&png).unwrap();
        assert_eq!((info.width, info.height), (64, 32));
        assert!(png.len() < 512, "flat atlas PNG should compress tiny, got {}", png.len());

        // Reject positional values and unknown keys with clear diagnostics
        let err_pos = Palette::parse("grid 2x1@16\nmat #808080 .5\n").unwrap_err();
        assert!(err_pos.contains("key=val"), "unexpected err: {err_pos}");
        let err_key = Palette::parse("grid 2x1@16\nmat #808080 foo=1\n").unwrap_err();
        assert!(err_key.contains("unknown swatch option"), "unexpected err: {err_key}");
    }
}
