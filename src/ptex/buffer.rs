use std::path::Path;

use crate::common::math::parse_hex_rgba;
use crate::common::png::{decode_png, encode_rgb};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrapMode {
    XY,
    X,
    Y,
    None,
}

impl WrapMode {
    #[inline]
    pub fn wrap_x(self) -> bool {
        matches!(self, WrapMode::XY | WrapMode::X)
    }

    #[inline]
    pub fn wrap_y(self) -> bool {
        matches!(self, WrapMode::XY | WrapMode::Y)
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "xy" | "both" | "tile" | "1" | "true" => Some(WrapMode::XY),
            "x" | "h" | "horiz" | "trim" => Some(WrapMode::X),
            "y" | "v" | "vert" => Some(WrapMode::Y),
            "none" | "0" | "false" | "off" => Some(WrapMode::None),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WrapMode::XY => "xy",
            WrapMode::X => "x",
            WrapMode::Y => "y",
            WrapMode::None => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalConvention {
    OpenGL,
    DirectX,
}

impl NormalConvention {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gl" | "opengl" => Some(NormalConvention::OpenGL),
            "dx" | "directx" => Some(NormalConvention::DirectX),
            _ => None,
        }
    }
}

#[inline]
pub fn wrap_coord(i: i32, len: usize, wrap: bool) -> usize {
    let n = len as i32;
    if wrap {
        i.rem_euclid(n) as usize
    } else {
        i.clamp(0, n - 1) as usize
    }
}

#[inline]
pub fn srgb_to_linear_u8(u: u8) -> f32 {
    (u as f32 / 255.0).powf(2.2)
}

#[inline]
pub fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0).powf(1.0 / 2.2);
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}

pub fn parse_hex_linear(s: &str) -> Result<[f32; 3], String> {
    let rgba = parse_hex_rgba(s)?;
    Ok([
        srgb_to_linear_u8(rgba[0]),
        srgb_to_linear_u8(rgba[1]),
        srgb_to_linear_u8(rgba[2]),
    ])
}

#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

#[inline]
pub fn hash_2d(x: i32, y: i32, seed: u64) -> u64 {
    let mut z = (x as u32 as u64)
        .wrapping_mul(0x9E37_79B1_85EB_CA87)
        ^ (y as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn hash_2d_f32(x: i32, y: i32, seed: u64) -> f32 {
    ((hash_2d(x, y, seed) >> 40) as f32) * (1.0 / 16_777_216.0)
}

pub fn thread_count(h: usize) -> usize {
    if h < 64 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(h)
        .max(1)
}

#[derive(Debug, Clone)]
pub struct GrayBuf {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl GrayBuf {
    pub fn new(w: usize, h: usize, val: f32) -> Self {
        Self {
            w,
            h,
            data: vec![val; w * h],
        }
    }

    pub fn from_fn<F>(w: usize, h: usize, f: F) -> Self
    where
        F: Fn(usize, usize) -> f32 + Sync,
    {
        let mut data = vec![0.0f32; w * h];
        let nt = thread_count(h);
        if nt <= 1 {
            for y in 0..h {
                let row = &mut data[y * w..(y + 1) * w];
                for x in 0..w {
                    row[x] = f(x, y);
                }
            }
        } else {
            let chunk_rows = (h + nt - 1) / nt;
            let f_ref = &f;
            std::thread::scope(|s| {
                for (ti, chunk) in data.chunks_mut(chunk_rows * w).enumerate() {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || {
                        let rows = chunk.len() / w;
                        for ry in 0..rows {
                            let y = y0 + ry;
                            let row = &mut chunk[ry * w..(ry + 1) * w];
                            for x in 0..w {
                                row[x] = f_ref(x, y);
                            }
                        }
                    });
                }
            });
        }
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn get_wrapped(&self, x: i32, y: i32, wrap: WrapMode) -> f32 {
        let wx = wrap_coord(x, self.w, wrap.wrap_x());
        let wy = wrap_coord(y, self.h, wrap.wrap_y());
        self.data[wy * self.w + wx]
    }

    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap: WrapMode) -> f32 {
        let fx = u * self.w as f32 - 0.5;
        let fy = v * self.h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.get_wrapped(x0, y0, wrap);
        let c10 = self.get_wrapped(x0 + 1, y0, wrap);
        let c01 = self.get_wrapped(x0, y0 + 1, wrap);
        let c11 = self.get_wrapped(x0 + 1, y0 + 1, wrap);

        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        a + (b - a) * ty
    }

    #[inline]
    pub fn gradient(&self, x: usize, y: usize, wrap: WrapMode) -> (f32, f32) {
        let ix = x as i32;
        let iy = y as i32;
        let gx = (self.get_wrapped(ix + 1, iy, wrap) - self.get_wrapped(ix - 1, iy, wrap)) * 0.5;
        let gy = (self.get_wrapped(ix, iy + 1, wrap) - self.get_wrapped(ix, iy - 1, wrap)) * 0.5;
        (gx, gy)
    }

    pub fn min_max(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.data {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        (lo, hi)
    }

    pub fn encode_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.w * self.h * 3);
        for &v in &self.data {
            let u = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb.push(u);
            rgb.push(u);
            rgb.push(u);
        }
        encode_rgb(self.w as u32, self.h as u32, &rgb)
    }
}

#[derive(Debug, Clone)]
pub struct ColorBuf {
    pub w: usize,
    pub h: usize,
    /// Linear RGB `[r, g, b]` in `0..=1`
    pub data: Vec<[f32; 3]>,
}

impl ColorBuf {
    pub fn new(w: usize, h: usize, rgb: [f32; 3]) -> Self {
        Self {
            w,
            h,
            data: vec![rgb; w * h],
        }
    }

    pub fn from_fn<F>(w: usize, h: usize, f: F) -> Self
    where
        F: Fn(usize, usize) -> [f32; 3] + Sync,
    {
        let mut data = vec![[0.0f32; 3]; w * h];
        let nt = thread_count(h);
        if nt <= 1 {
            for y in 0..h {
                let row = &mut data[y * w..(y + 1) * w];
                for x in 0..w {
                    row[x] = f(x, y);
                }
            }
        } else {
            let chunk_rows = (h + nt - 1) / nt;
            let f_ref = &f;
            std::thread::scope(|s| {
                for (ti, chunk) in data.chunks_mut(chunk_rows * w).enumerate() {
                    let y0 = ti * chunk_rows;
                    s.spawn(move || {
                        let rows = chunk.len() / w;
                        for ry in 0..rows {
                            let y = y0 + ry;
                            let row = &mut chunk[ry * w..(ry + 1) * w];
                            for x in 0..w {
                                row[x] = f_ref(x, y);
                            }
                        }
                    });
                }
            });
        }
        Self { w, h, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        self.data[y * self.w + x]
    }

    #[inline]
    pub fn get_wrapped(&self, x: i32, y: i32, wrap: WrapMode) -> [f32; 3] {
        let wx = wrap_coord(x, self.w, wrap.wrap_x());
        let wy = wrap_coord(y, self.h, wrap.wrap_y());
        self.data[wy * self.w + wx]
    }

    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap: WrapMode) -> [f32; 3] {
        let fx = u * self.w as f32 - 0.5;
        let fy = v * self.h as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.get_wrapped(x0, y0, wrap);
        let c10 = self.get_wrapped(x0 + 1, y0, wrap);
        let c01 = self.get_wrapped(x0, y0 + 1, wrap);
        let c11 = self.get_wrapped(x0 + 1, y0 + 1, wrap);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let a = c00[c] + (c10[c] - c00[c]) * tx;
            let b = c01[c] + (c11[c] - c01[c]) * tx;
            out[c] = a + (b - a) * ty;
        }
        out
    }

    pub fn encode_srgb_png(&self) -> Vec<u8> {
        let mut rgb = Vec::with_capacity(self.w * self.h * 3);
        for &c in &self.data {
            rgb.push(linear_to_srgb_u8(c[0]));
            rgb.push(linear_to_srgb_u8(c[1]));
            rgb.push(linear_to_srgb_u8(c[2]));
        }
        encode_rgb(self.w as u32, self.h as u32, &rgb)
    }
}

#[derive(Debug, Clone)]
pub enum Buf {
    Gray(GrayBuf),
    Color(ColorBuf),
}

impl Buf {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Buf::Gray(_) => "gray",
            Buf::Color(_) => "color",
        }
    }

    pub fn as_gray(&self) -> Result<&GrayBuf, String> {
        match self {
            Buf::Gray(g) => Ok(g),
            Buf::Color(_) => Err("expected grayscale buffer, got color buffer".into()),
        }
    }

    pub fn as_color(&self) -> Result<&ColorBuf, String> {
        match self {
            Buf::Color(c) => Ok(c),
            Buf::Gray(_) => Err("expected color buffer, got grayscale buffer".into()),
        }
    }

    pub fn to_color(&self) -> ColorBuf {
        match self {
            Buf::Color(c) => c.clone(),
            Buf::Gray(g) => ColorBuf {
                w: g.w,
                h: g.h,
                data: g.data.iter().map(|&v| [v, v, v]).collect(),
            },
        }
    }

    pub fn to_gray(&self) -> GrayBuf {
        match self {
            Buf::Gray(g) => g.clone(),
            Buf::Color(c) => GrayBuf {
                w: c.w,
                h: c.h,
                data: c
                    .data
                    .iter()
                    .map(|&rgb| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                    .collect(),
            },
        }
    }

    pub fn encode_debug_png(&self) -> Vec<u8> {
        match self {
            Buf::Gray(g) => g.encode_png(),
            Buf::Color(c) => c.encode_srgb_png(),
        }
    }
}

pub fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) * 0.5;
    let d = max - min;
    if d < 1e-6 {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(1e-6)
    } else {
        d / (max + min).max(1e-6)
    };
    let mut h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    [h, s, l]
}

pub fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let h = hsl[0].rem_euclid(1.0);
    let s = hsl[1].clamp(0.0, 1.0);
    let l = hsl[2].clamp(0.0, 1.0);
    if s < 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    let hue2rgb = |mut t: f32| -> f32 {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    [
        hue2rgb(h + 1.0 / 3.0),
        hue2rgb(h),
        hue2rgb(h - 1.0 / 3.0),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    Gray,
    Color,
    R,
    G,
    B,
    A,
}

impl LoadMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gray" | "grey" | "height" | "h" | "lum" => Some(LoadMode::Gray),
            "color" | "rgb" | "rgba" | "albedo" => Some(LoadMode::Color),
            "r" | "red" | "ao" => Some(LoadMode::R),
            "g" | "green" | "rough" => Some(LoadMode::G),
            "b" | "blue" | "metal" => Some(LoadMode::B),
            "a" | "alpha" => Some(LoadMode::A),
            _ => None,
        }
    }
}

/// Load an 8-bit or 16-bit PNG into a `GrayBuf` (full 16-bit precision for heightmaps!) or
/// linear `ColorBuf`, automatically resampling to `(target_w, target_h)` if needed.
pub fn load_png_buffer(
    path: &Path,
    target_w: usize,
    target_h: usize,
    mode: LoadMode,
    wrap: WrapMode,
) -> Result<Buf, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read PNG '{}': {e}", path.display()))?;
    let dec = decode_png(&bytes)
        .map_err(|e| format!("failed to decode PNG '{}': {e}", path.display()))?;
    let sw = dec.width as usize;
    let sh = dec.height as usize;

    match mode {
        LoadMode::Color => {
            let mut data = Vec::with_capacity(sw * sh);
            for px in dec.rgba.chunks_exact(4) {
                data.push([
                    srgb_to_linear_u8(px[0]),
                    srgb_to_linear_u8(px[1]),
                    srgb_to_linear_u8(px[2]),
                ]);
            }
            let src = ColorBuf { w: sw, h: sh, data };
            if sw == target_w && sh == target_h {
                Ok(Buf::Color(src))
            } else {
                let inv_w = 1.0 / target_w as f32;
                let inv_h = 1.0 / target_h as f32;
                Ok(Buf::Color(ColorBuf::from_fn(target_w, target_h, |x, y| {
                    src.sample_bilinear((x as f32 + 0.5) * inv_w, (y as f32 + 0.5) * inv_h, wrap)
                })))
            }
        }
        _ => {
            let data: Vec<f32> = match mode {
                LoadMode::Gray => dec.gray_f32,
                LoadMode::R => dec.rgba.chunks_exact(4).map(|p| p[0] as f32 / 255.0).collect(),
                LoadMode::G => dec.rgba.chunks_exact(4).map(|p| p[1] as f32 / 255.0).collect(),
                LoadMode::B => dec.rgba.chunks_exact(4).map(|p| p[2] as f32 / 255.0).collect(),
                LoadMode::A => dec.rgba.chunks_exact(4).map(|p| p[3] as f32 / 255.0).collect(),
                LoadMode::Color => unreachable!(),
            };
            let src = GrayBuf { w: sw, h: sh, data };
            if sw == target_w && sh == target_h {
                Ok(Buf::Gray(src))
            } else {
                let inv_w = 1.0 / target_w as f32;
                let inv_h = 1.0 / target_h as f32;
                Ok(Buf::Gray(GrayBuf::from_fn(target_w, target_h, |x, y| {
                    src.sample_bilinear((x as f32 + 0.5) * inv_w, (y as f32 + 0.5) * inv_h, wrap)
                })))
            }
        }
    }
}

/// Substance-style gradient picker: samples `stops` averaged linear-RGB colors along a UV
/// line `(u0, v0) -> (u1, v1)` from any reference PNG. When `sort_by_lum` is true, sorts
/// stops dark-to-light so any photo swatch produces an immediately usable ramp.
pub fn sample_gradient_line_from_png(
    path: &Path,
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    stops: usize,
    radius_px: i32,
    sort_by_lum: bool,
) -> Result<Vec<(f32, [f32; 3])>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read reference PNG '{}': {e}", path.display()))?;
    let dec = decode_png(&bytes)
        .map_err(|e| format!("failed to decode reference PNG '{}': {e}", path.display()))?;
    let w = dec.width as i32;
    let h = dec.height as i32;
    let n = stops.clamp(2, 32);
    let r = radius_px.clamp(0, 16);

    let mut colors = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let u = (u0 + (u1 - u0) * t).clamp(0.0, 1.0);
        let v = (v0 + (v1 - v0) * t).clamp(0.0, 1.0);
        let cx = ((u * (w - 1) as f32).round() as i32).clamp(0, w - 1);
        let cy = ((v * (h - 1) as f32).round() as i32).clamp(0, h - 1);

        let mut acc = [0.0f32; 3];
        let mut cnt = 0.0f32;
        for dy in -r..=r {
            let py = (cy + dy).clamp(0, h - 1);
            for dx in -r..=r {
                let px = (cx + dx).clamp(0, w - 1);
                let idx = ((py * w + px) as usize) * 4;
                acc[0] += srgb_to_linear_u8(dec.rgba[idx]);
                acc[1] += srgb_to_linear_u8(dec.rgba[idx + 1]);
                acc[2] += srgb_to_linear_u8(dec.rgba[idx + 2]);
                cnt += 1.0;
            }
        }
        let inv = 1.0 / cnt.max(1.0);
        colors.push([acc[0] * inv, acc[1] * inv, acc[2] * inv]);
    }

    if sort_by_lum {
        colors.sort_by(|a, b| {
            let la = 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
            let lb = 0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2];
            la.total_cmp(&lb)
        });
    }

    let mut out = Vec::with_capacity(n);
    for (i, c) in colors.into_iter().enumerate() {
        out.push((i as f32 / (n - 1) as f32, c));
    }
    Ok(out)
}

pub fn format_grad_stops(stops: &[(f32, [f32; 3])]) -> String {
    stops
        .iter()
        .map(|&(p, c)| {
            format!(
                "#{:02x}{:02x}{:02x}@{:.2}",
                linear_to_srgb_u8(c[0]),
                linear_to_srgb_u8(c[1]),
                linear_to_srgb_u8(c[2]),
                p
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}
