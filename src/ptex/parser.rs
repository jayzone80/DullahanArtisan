use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::common::expr::ExprEnv;
use crate::ptex::buffer::{parse_hex_linear, LoadMode, NormalConvention, WrapMode};
use crate::ptex::noise::VoronoiMode;
use crate::ptex::ops::{BlendOp, FloodFillMode, ShapeKind, SlopeBlurMode, SplatterMode};

/// Input reference to a buffer or inline constant (`0.5` or `#rrggbb`).
#[derive(Debug, Clone)]
pub enum ValRef {
    Buf(String),
    Scalar(f32),
    Color([f32; 3]),
}

#[derive(Debug, Clone)]
pub enum Op {
    Copy(String),
    ConstGray(f32),
    ConstColor([f32; 3]),
    Load {
        path: String,
        mode: LoadMode,
    },
    Fbm {
        scale_x: f32,
        scale_y: f32,
        octaves: usize,
        lacunarity: f32,
        gain: f32,
        ridged: bool,
        seed: u64,
    },
    Voronoi {
        scale_x: f32,
        scale_y: f32,
        jitter: f32,
        mode: VoronoiMode,
        seed: u64,
    },
    Shape {
        kind: ShapeKind,
        sx: f32,
        sy: f32,
        cx: f32,
        cy: f32,
        bevel: f32,
        rot_deg: f32,
        curve: f32,
    },
    Gradient {
        angle_deg: f32,
        freq: f32,
        radial: bool,
        wave: bool,
    },
    TileGrid {
        rows: usize,
        cols: usize,
        stagger: f32,
        gap: f32,
        bevel: f32,
        rand_h: f32,
        tilt: f32,
        seed: u64,
        out_id: Option<String>,
    },
    Splatter {
        src: String,
        mask: Option<String>,
        count: usize,
        scale_min: f32,
        scale_max: f32,
        aspect: f32,
        rot_min: f32,
        rot_max: f32,
        h_min: f32,
        h_max: f32,
        mode: SplatterMode,
        seed: u64,
        out_id: Option<String>,
    },
    Blur {
        src: String,
        rad: f32,
        aniso: f32,
        angle_deg: f32,
    },
    Warp {
        src: String,
        by: String,
        strength: f32,
    },
    DirWarp {
        src: String,
        by: String,
        strength: f32,
        angle_deg: f32,
    },
    SlopeBlur {
        src: String,
        by: String,
        strength: f32,
        samples: usize,
        mode: SlopeBlurMode,
    },
    FloodFill {
        src: String,
        thresh: f32,
        mode: FloodFillMode,
        seed: u64,
    },
    Distance {
        src: String,
        thresh: f32,
        max_dist: f32,
        inside: bool,
    },
    Quantize {
        src: String,
        steps: f32,
        smooth: f32,
    },
    Transform {
        src: String,
        tile_x: f32,
        tile_y: f32,
        off_x: f32,
        off_y: f32,
        rot_deg: f32,
        wrap_override: Option<WrapMode>,
    },
    Levels {
        src: String,
        in_lo: f32,
        in_hi: f32,
        out_lo: f32,
        out_hi: f32,
        gamma: f32,
    },
    AutoLevels {
        src: String,
    },
    HistScan {
        src: String,
        pos: f32,
        contrast: f32,
    },
    Invert {
        src: String,
    },
    Pow {
        src: String,
        exp: f32,
    },
    Clamp {
        src: String,
        lo: f32,
        hi: f32,
    },
    Blend {
        a: ValRef,
        b: ValRef,
        mode: BlendOp,
        strength: f32,
        mask: Option<String>,
    },
    HeightBlend {
        a: String,
        b: String,
        offset: f32,
        contrast: f32,
        out_mask: Option<String>,
    },
    Mix {
        a: ValRef,
        b: ValRef,
        by: String,
    },
    GradMap {
        src: String,
        stops: Vec<(f32, [f32; 3])>,
    },
    GradMapFromImage {
        src: String,
        path: String,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        stops: usize,
        radius: i32,
        sort_lum: bool,
    },
    Hsl {
        src: String,
        h_shift: f32,
        s_mul: f32,
        l_mul: f32,
    },
    Curvature {
        src: String,
        rad: f32,
        strength: f32,
    },
    Hbao {
        src: String,
        rad: f32,
        strength: f32,
        dirs: usize,
    },
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub line: usize,
    pub dst: String,
    pub op: Op,
}

#[derive(Debug, Clone)]
pub struct OutputSpec {
    pub albedo: Option<ValRef>,
    pub height: Option<ValRef>,
    pub rough: Option<ValRef>,
    pub metal: Option<ValRef>,
    pub ao: Option<ValRef>,
}

#[derive(Debug, Clone)]
pub struct PtexSpec {
    pub name: String,
    pub base_dir: Option<PathBuf>,
    pub size: usize,
    pub tile_w: f32,
    pub tile_h: f32,
    pub depth: f32,
    pub wrap: WrapMode,
    pub normal_conv: NormalConvention,
    pub seed: u64,
    pub stmts: Vec<Stmt>,
    pub output: OutputSpec,
}

impl PtexSpec {
    pub fn resolve_path(&self, rel: &str) -> PathBuf {
        let p = Path::new(rel);
        if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(ref dir) = self.base_dir {
            dir.join(p)
        } else {
            p.to_path_buf()
        }
    }
}

fn strip_comment(line: &str) -> &str {
    // Allow `#rrggbb` hex colors while treating `#` at start of line or after whitespace
    // (when not followed by 6/8 hex digits) as comments.
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'#' {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            if prev_ok {
                let rest = &line[i + 1..];
                let hex_len = rest.bytes().take_while(|c| c.is_ascii_hexdigit()).count();
                let after = rest.as_bytes().get(hex_len).copied();
                let is_hex_color = matches!(hex_len, 6 | 8)
                    && matches!(after, None | Some(b' ') | Some(b'\t') | Some(b'@') | Some(b','));
                if !is_hex_color {
                    return &line[..i];
                }
            }
        }
    }
    line
}

fn parse_range(s: &str, env: &ExprEnv) -> Result<(f32, f32), String> {
    if let Some((a, b)) = s.split_once("..") {
        Ok((env.eval_f32(a)?, env.eval_f32(b)?))
    } else {
        let v = env.eval_f32(s)?;
        Ok((v, v))
    }
}

fn parse_pair_f32(s: &str, env: &ExprEnv) -> Result<(f32, f32), String> {
    let vals = env.eval_list_f32(s)?;
    match vals.len() {
        1 => Ok((vals[0], vals[0])),
        2 => Ok((vals[0], vals[1])),
        _ => Err(format!("expected 1 or 2 numbers in '{s}'")),
    }
}

fn parse_val_ref(tok: &str, env: &ExprEnv) -> Result<ValRef, String> {
    if tok.starts_with('#') {
        Ok(ValRef::Color(parse_hex_linear(tok)?))
    } else if tok.starts_with('$')
        || tok.starts_with('-')
        || tok.starts_with('.')
        || tok.as_bytes().first().map(|b| b.is_ascii_digit()).unwrap_or(false)
    {
        Ok(ValRef::Scalar(env.eval_f32(tok)?))
    } else {
        Ok(ValRef::Buf(tok.to_string()))
    }
}

fn parse_bool(s: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean '{s}'")),
    }
}

pub fn load_ptex_file(path: &Path) -> Result<PtexSpec, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("material");
    let mut spec = parse_ptex(&text, default_name)?;
    spec.base_dir = path.parent().map(|p| p.to_path_buf());
    Ok(spec)
}

pub fn parse_ptex(text: &str, default_name: &str) -> Result<PtexSpec, String> {
    let mut env = ExprEnv::new();
    let mut defined_bufs: HashSet<String> = HashSet::new();
    let mut spec = PtexSpec {
        name: default_name.to_string(),
        base_dir: None,
        size: 512,
        tile_w: 2.0,
        tile_h: 2.0,
        depth: 0.14,
        wrap: WrapMode::XY,
        normal_conv: NormalConvention::OpenGL,
        seed: 42,
        stmts: Vec::new(),
        output: OutputSpec {
            albedo: None,
            height: None,
            rough: None,
            metal: None,
            ao: None,
        },
    };

    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }

        // `$var = expr`
        if line.starts_with('$') {
            if let Some((lhs, rhs)) = line.split_once('=') {
                let val = env
                    .eval(rhs.trim())
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                env.set(lhs.trim(), val);
                continue;
            }
        }

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        match tokens[0] {
            "ptex" => {
                let mut i = 1;
                if i < tokens.len() && !tokens[i].contains('=') {
                    spec.name = tokens[i].to_string();
                    i += 1;
                }
                for &tok in &tokens[i..] {
                    let (k, v) = tok
                        .split_once('=')
                        .ok_or_else(|| format!("line {line_no}: expected key=val in ptex header, got '{tok}'"))?;
                    match k {
                        "size" | "res" => {
                            let sz = env.eval(v).map_err(|e| format!("line {line_no}: {e}"))? as usize;
                            if !(16..=4096).contains(&sz) {
                                return Err(format!("line {line_no}: size must be 16..=4096, got {sz}"));
                            }
                            spec.size = sz;
                        }
                        "tile" => {
                            let (tw, th) = parse_pair_f32(v, &env).map_err(|e| format!("line {line_no}: {e}"))?;
                            spec.tile_w = tw.max(0.05);
                            spec.tile_h = th.max(0.05);
                        }
                        "depth" => {
                            spec.depth = env.eval_f32(v).map_err(|e| format!("line {line_no}: {e}"))?.max(0.001);
                        }
                        "wrap" => {
                            spec.wrap = WrapMode::parse(v)
                                .ok_or_else(|| format!("line {line_no}: unknown wrap '{v}'"))?;
                        }
                        "normal" => {
                            spec.normal_conv = NormalConvention::parse(v)
                                .ok_or_else(|| format!("line {line_no}: unknown normal '{v}' (use gl|dx)"))?;
                        }
                        "seed" => {
                            spec.seed = env.eval(v).map_err(|e| format!("line {line_no}: {e}"))? as u64;
                        }
                        _ => return Err(format!("line {line_no}: unknown ptex header key '{k}'")),
                    }
                }
                continue;
            }
            "out" => {
                for &tok in &tokens[1..] {
                    let (k, v) = tok
                        .split_once('=')
                        .ok_or_else(|| format!("line {line_no}: expected key=val in out, got '{tok}'"))?;
                    let r = parse_val_ref(v, &env).map_err(|e| format!("line {line_no}: {e}"))?;
                    match k {
                        "albedo" | "basecolor" | "color" => spec.output.albedo = Some(r),
                        "height" | "h" => spec.output.height = Some(r),
                        "rough" | "roughness" => spec.output.rough = Some(r),
                        "metal" | "metallic" => spec.output.metal = Some(r),
                        "ao" => spec.output.ao = Some(r),
                        _ => return Err(format!("line {line_no}: unknown out channel '{k}'")),
                    }
                }
                continue;
            }
            _ => {}
        }

        // Assignment statement: `<dst> = <op> ...`
        let (dst, rhs) = line
            .split_once('=')
            .ok_or_else(|| format!("line {line_no}: expected 'dst = op ...' or 'ptex'/'out', got '{line}'"))?;
        let dst = dst.trim();
        if dst.is_empty() || dst.contains(char::is_whitespace) {
            return Err(format!("line {line_no}: invalid buffer name '{dst}'"));
        }

        let rhs_tokens: Vec<&str> = rhs.split_whitespace().collect();
        if rhs_tokens.is_empty() {
            return Err(format!("line {line_no}: missing operator after '='"));
        }
        let op_name = rhs_tokens[0];
        let args = &rhs_tokens[1..];
        let op = if args.is_empty() {
            if op_name.starts_with('#') {
                Op::ConstColor(parse_hex_linear(op_name).map_err(|e| format!("line {line_no}: {e}"))?)
            } else if op_name.starts_with('$')
                || op_name.starts_with('-')
                || op_name.starts_with('.')
                || op_name.as_bytes().first().map(|b| b.is_ascii_digit()).unwrap_or(false)
            {
                Op::ConstGray(env.eval_f32(op_name).map_err(|e| format!("line {line_no}: {e}"))?)
            } else if defined_bufs.contains(op_name) {
                Op::Copy(op_name.to_string())
            } else {
                parse_op(op_name, args, &env, spec.seed, line_no).map_err(|e| {
                    if e.contains("unknown operator") {
                        format!("line {line_no}: unknown operator or undefined buffer '{op_name}'")
                    } else {
                        e
                    }
                })?
            }
        } else {
            parse_op(op_name, args, &env, spec.seed, line_no)?
        };
        defined_bufs.insert(dst.to_string());
        match &op {
            Op::TileGrid { out_id: Some(id), .. } | Op::Splatter { out_id: Some(id), .. } => {
                defined_bufs.insert(id.clone());
            }
            Op::HeightBlend { out_mask: Some(m), .. } => {
                defined_bufs.insert(m.clone());
            }
            _ => {}
        }
        spec.stmts.push(Stmt {
            line: line_no,
            dst: dst.to_string(),
            op,
        });
    }

    Ok(spec)
}

fn split_pos_kv<'a>(args: &'a [&'a str]) -> (Vec<&'a str>, Vec<(&'a str, &'a str)>) {
    let mut pos = Vec::new();
    let mut kv = Vec::new();
    for &t in args {
        if let Some((k, v)) = t.split_once('=') {
            kv.push((k, v));
        } else {
            pos.push(t);
        }
    }
    (pos, kv)
}

fn parse_op(
    op: &str,
    args: &[&str],
    env: &ExprEnv,
    base_seed: u64,
    line: usize,
) -> Result<Op, String> {
    let (pos, kv) = split_pos_kv(args);
    let err = |msg: String| format!("line {line} ({op}): {msg}");

    match op {
        "copy" => {
            let src = pos
                .first()
                .copied()
                .ok_or_else(|| err("missing source buffer".into()))?
                .to_string();
            Ok(Op::Copy(src))
        }
        "const" | "fill" => {
            let tok = pos.first().copied().ok_or_else(|| err("missing value".into()))?;
            match parse_val_ref(tok, env).map_err(err)? {
                ValRef::Scalar(v) => Ok(Op::ConstGray(v)),
                ValRef::Color(c) => Ok(Op::ConstColor(c)),
                ValRef::Buf(_) => Err(err("const expects a number or #hex color".into())),
            }
        }
        "load" | "img" | "image" | "heightmap" => {
            let path = pos
                .first()
                .copied()
                .ok_or_else(|| err("missing PNG path".into()))?
                .to_string();
            let mut mode = LoadMode::Gray;
            for (k, v) in kv {
                match k {
                    "mode" | "ch" | "channel" => {
                        mode = LoadMode::parse(v)
                            .ok_or_else(|| err(format!("unknown load mode '{v}' (use gray|color|r|g|b|a)")))?;
                    }
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Load { path, mode })
        }
        "fbm" | "noise" | "perlin" => {
            let mut sx = 4.0f32;
            let mut sy = 4.0f32;
            let mut octaves = 4usize;
            let mut lacunarity = 2.0f32;
            let mut gain = 0.5f32;
            let mut ridged = false;
            let mut seed = base_seed.wrapping_add(line as u64 * 17);
            if let Some(&s) = pos.first() {
                let (x, y) = parse_pair_f32(s, env).map_err(err)?;
                sx = x;
                sy = y;
            }
            for (k, v) in kv {
                match k {
                    "scale" | "s" => {
                        let (x, y) = parse_pair_f32(v, env).map_err(err)?;
                        sx = x;
                        sy = y;
                    }
                    "oct" | "octaves" => octaves = env.eval(v).map_err(err)? as usize,
                    "lac" | "lacunarity" => lacunarity = env.eval_f32(v).map_err(err)?,
                    "gain" | "pers" => gain = env.eval_f32(v).map_err(err)?,
                    "ridge" | "ridged" => ridged = parse_bool(v).map_err(err)?,
                    "seed" => seed = env.eval(v).map_err(err)? as u64,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Fbm {
                scale_x: sx,
                scale_y: sy,
                octaves,
                lacunarity,
                gain,
                ridged,
                seed,
            })
        }
        "voronoi" | "cells" | "worley" => {
            let mut sx = 6.0f32;
            let mut sy = 6.0f32;
            let mut jitter = 0.9f32;
            let mut mode = VoronoiMode::F1;
            let mut seed = base_seed.wrapping_add(line as u64 * 31);
            if let Some(&s) = pos.first() {
                let (x, y) = parse_pair_f32(s, env).map_err(err)?;
                sx = x;
                sy = y;
            }
            for (k, v) in kv {
                match k {
                    "scale" | "s" => {
                        let (x, y) = parse_pair_f32(v, env).map_err(err)?;
                        sx = x;
                        sy = y;
                    }
                    "jitter" | "jit" => jitter = env.eval_f32(v).map_err(err)?,
                    "mode" => {
                        mode = VoronoiMode::parse(v)
                            .ok_or_else(|| err(format!("unknown voronoi mode '{v}'")))?;
                    }
                    "seed" => seed = env.eval(v).map_err(err)? as u64,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Voronoi {
                scale_x: sx,
                scale_y: sy,
                jitter,
                mode,
                seed,
            })
        }
        "shape" => {
            let mut kind = ShapeKind::Disc;
            let mut sx = 0.8f32;
            let mut sy = 0.8f32;
            let mut cx = 0.5f32;
            let mut cy = 0.5f32;
            let mut bevel = 0.15f32;
            let mut rot_deg = 0.0f32;
            let mut curve = 0.0f32;
            if let Some(&k) = pos.first() {
                kind = ShapeKind::parse(k).ok_or_else(|| err(format!("unknown shape '{k}'")))?;
            }
            for (k, v) in kv {
                match k {
                    "kind" => {
                        kind = ShapeKind::parse(v)
                            .ok_or_else(|| err(format!("unknown shape '{v}'")))?;
                    }
                    "size" | "scale" => {
                        let (x, y) = parse_pair_f32(v, env).map_err(err)?;
                        sx = x;
                        sy = y;
                    }
                    "w" => sx = env.eval_f32(v).map_err(err)?,
                    "h" => sy = env.eval_f32(v).map_err(err)?,
                    "pos" | "at" => {
                        let (x, y) = parse_pair_f32(v, env).map_err(err)?;
                        cx = x;
                        cy = y;
                    }
                    "bev" | "bevel" => bevel = env.eval_f32(v).map_err(err)?,
                    "rot" | "angle" => rot_deg = env.eval_f32(v).map_err(err)?,
                    "curve" | "bend" => curve = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Shape {
                kind,
                sx,
                sy,
                cx,
                cy,
                bevel,
                rot_deg,
                curve,
            })
        }
        "gradient" | "grad" => {
            let mut angle_deg = 0.0f32;
            let mut freq = 1.0f32;
            let mut radial = false;
            let mut wave = false;
            for (k, v) in kv {
                match k {
                    "dir" => match v {
                        "x" | "horiz" => angle_deg = 0.0,
                        "y" | "vert" => angle_deg = 90.0,
                        "radial" | "rad" => radial = true,
                        _ => angle_deg = env.eval_f32(v).map_err(err)?,
                    },
                    "angle" | "rot" => angle_deg = env.eval_f32(v).map_err(err)?,
                    "freq" | "f" => freq = env.eval_f32(v).map_err(err)?,
                    "wave" => wave = parse_bool(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Gradient {
                angle_deg,
                freq,
                radial,
                wave,
            })
        }
        "tile_grid" | "tile" | "bricks" => {
            let mut rows = 6usize;
            let mut cols = 4usize;
            let mut stagger = 0.5f32;
            let mut gap = 0.015f32;
            let mut bevel = 0.025f32;
            let mut rand_h = 0.15f32;
            let mut tilt = 0.06f32;
            let mut seed = base_seed.wrapping_add(line as u64 * 43);
            let mut out_id = None;
            for (k, v) in kv {
                match k {
                    "rows" | "r" => rows = env.eval(v).map_err(err)? as usize,
                    "cols" | "c" => cols = env.eval(v).map_err(err)? as usize,
                    "stagger" => stagger = env.eval_f32(v).map_err(err)?,
                    "gap" => gap = env.eval_f32(v).map_err(err)?,
                    "bev" | "bevel" => bevel = env.eval_f32(v).map_err(err)?,
                    "rand_h" | "vary" => rand_h = env.eval_f32(v).map_err(err)?,
                    "tilt" => tilt = env.eval_f32(v).map_err(err)?,
                    "seed" => seed = env.eval(v).map_err(err)? as u64,
                    "out_id" | "id" => out_id = Some(v.to_string()),
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::TileGrid {
                rows,
                cols,
                stagger,
                gap,
                bevel,
                rand_h,
                tilt,
                seed,
                out_id,
            })
        }
        "splatter" | "scatter" => {
            let src = pos
                .first()
                .copied()
                .ok_or_else(|| err("missing stamp source buffer".into()))?
                .to_string();
            let mut mask = None;
            let mut count = 120usize;
            let mut scale_min = 0.08f32;
            let mut scale_max = 0.16f32;
            let mut aspect = 1.0f32;
            let mut rot_min = 0.0f32;
            let mut rot_max = 360.0f32;
            let mut h_min = 0.5f32;
            let mut h_max = 1.0f32;
            let mut mode = SplatterMode::Max;
            let mut seed = base_seed.wrapping_add(line as u64 * 59);
            let mut out_id = None;
            for (k, v) in kv {
                match k {
                    "mask" => mask = Some(v.to_string()),
                    "count" | "n" => count = env.eval(v).map_err(err)? as usize,
                    "scale" | "s" => {
                        let (a, b) = parse_range(v, env).map_err(err)?;
                        scale_min = a;
                        scale_max = b;
                    }
                    "aspect" => aspect = env.eval_f32(v).map_err(err)?,
                    "rot" | "angle" => {
                        let (a, b) = parse_range(v, env).map_err(err)?;
                        rot_min = a;
                        rot_max = b;
                    }
                    "h" | "height" => {
                        let (a, b) = parse_range(v, env).map_err(err)?;
                        h_min = a;
                        h_max = b;
                    }
                    "mode" => {
                        mode = SplatterMode::parse(v)
                            .ok_or_else(|| err(format!("unknown splatter mode '{v}'")))?;
                    }
                    "seed" => seed = env.eval(v).map_err(err)? as u64,
                    "out_id" | "id" => out_id = Some(v.to_string()),
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Splatter {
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
            })
        }
        "blur" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut rad = 2.0f32;
            let mut aniso = 0.0f32;
            let mut angle_deg = 0.0f32;
            for (k, v) in kv {
                match k {
                    "rad" | "r" | "sigma" => rad = env.eval_f32(v).map_err(err)?,
                    "aniso" | "dir" => aniso = env.eval_f32(v).map_err(err)?,
                    "angle" | "rot" => angle_deg = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Blur {
                src,
                rad,
                aniso,
                angle_deg,
            })
        }
        "warp" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut by = pos.get(1).copied().map(|s| s.to_string());
            let mut strength = 0.05f32;
            for (k, v) in kv {
                match k {
                    "by" | "guide" => by = Some(v.to_string()),
                    "str" | "strength" | "amp" => strength = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            let by = by.ok_or_else(|| err("missing 'by=<guide>'".into()))?;
            Ok(Op::Warp { src, by, strength })
        }
        "dir_warp" | "dwarp" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut by = pos.get(1).copied().map(|s| s.to_string());
            let mut strength = 0.08f32;
            let mut angle_deg = 0.0f32;
            for (k, v) in kv {
                match k {
                    "by" | "guide" => by = Some(v.to_string()),
                    "str" | "strength" | "amp" => strength = env.eval_f32(v).map_err(err)?,
                    "angle" | "rot" => angle_deg = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            let by = by.ok_or_else(|| err("missing 'by=<guide>'".into()))?;
            Ok(Op::DirWarp {
                src,
                by,
                strength,
                angle_deg,
            })
        }
        "slope_blur" | "sblur" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut by = pos.get(1).copied().map(|s| s.to_string());
            let mut strength = 0.02f32;
            let mut samples = 8usize;
            let mut mode = SlopeBlurMode::Min;
            for (k, v) in kv {
                match k {
                    "by" | "slope" => by = Some(v.to_string()),
                    "str" | "strength" => strength = env.eval_f32(v).map_err(err)?,
                    "samples" | "n" => samples = env.eval(v).map_err(err)? as usize,
                    "mode" => {
                        mode = SlopeBlurMode::parse(v)
                            .ok_or_else(|| err(format!("unknown slope_blur mode '{v}'")))?;
                    }
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            let by = by.ok_or_else(|| err("missing 'by=<slope>'".into()))?;
            Ok(Op::SlopeBlur {
                src,
                by,
                strength,
                samples,
                mode,
            })
        }
        "flood_fill" | "flood" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut thresh = 0.5f32;
            let mut mode = FloodFillMode::Id;
            let mut seed = base_seed.wrapping_add(line as u64 * 71);
            for (k, v) in kv {
                match k {
                    "thresh" | "t" => thresh = env.eval_f32(v).map_err(err)?,
                    "mode" => {
                        mode = FloodFillMode::parse(v)
                            .ok_or_else(|| err(format!("unknown flood_fill mode '{v}'")))?;
                    }
                    "seed" => seed = env.eval(v).map_err(err)? as u64,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::FloodFill {
                src,
                thresh,
                mode,
                seed,
            })
        }
        "distance" | "dist" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut thresh = 0.5f32;
            let mut max_dist = 0.15f32;
            let mut inside = false;
            for (k, v) in kv {
                match k {
                    "thresh" | "t" => thresh = env.eval_f32(v).map_err(err)?,
                    "max" | "rad" => max_dist = env.eval_f32(v).map_err(err)?,
                    "inside" | "in" => inside = parse_bool(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Distance {
                src,
                thresh,
                max_dist,
                inside,
            })
        }
        "quantize" | "steps" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut steps = 6.0f32;
            let mut smooth = 0.15f32;
            for (k, v) in kv {
                match k {
                    "steps" | "n" => steps = env.eval_f32(v).map_err(err)?,
                    "smooth" | "s" => smooth = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Quantize { src, steps, smooth })
        }
        "transform" | "xform" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut tile_x = 1.0f32;
            let mut tile_y = 1.0f32;
            let mut off_x = 0.0f32;
            let mut off_y = 0.0f32;
            let mut rot_deg = 0.0f32;
            let mut wrap_override = None;
            for (k, v) in kv {
                match k {
                    "tile" | "scale" => {
                        let (x, y) = parse_pair_f32(v, env).map_err(err)?;
                        tile_x = x;
                        tile_y = y;
                    }
                    "off" | "offset" => {
                        let (x, y) = parse_pair_f32(v, env).map_err(err)?;
                        off_x = x;
                        off_y = y;
                    }
                    "rot" | "angle" => rot_deg = env.eval_f32(v).map_err(err)?,
                    "wrap" => {
                        wrap_override = Some(
                            WrapMode::parse(v)
                                .ok_or_else(|| err(format!("unknown wrap '{v}' (use xy|x|y|none)")))?,
                        );
                    }
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Transform {
                src,
                tile_x,
                tile_y,
                off_x,
                off_y,
                rot_deg,
                wrap_override,
            })
        }
        "levels" | "remap" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut in_lo = 0.0f32;
            let mut in_hi = 1.0f32;
            let mut out_lo = 0.0f32;
            let mut out_hi = 1.0f32;
            let mut gamma = 1.0f32;
            for (k, v) in kv {
                match k {
                    "in" => {
                        let (a, b) = parse_range(v, env).map_err(err)?;
                        in_lo = a;
                        in_hi = b;
                    }
                    "out" => {
                        let (a, b) = parse_range(v, env).map_err(err)?;
                        out_lo = a;
                        out_hi = b;
                    }
                    "gamma" | "g" => gamma = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Levels {
                src,
                in_lo,
                in_hi,
                out_lo,
                out_hi,
                gamma,
            })
        }
        "auto_levels" | "normalize" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            Ok(Op::AutoLevels { src })
        }
        "hist_scan" | "hscan" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut position = 0.5f32;
            let mut contrast = 0.5f32;
            for (k, v) in kv {
                match k {
                    "pos" | "position" => position = env.eval_f32(v).map_err(err)?,
                    "contrast" | "c" => contrast = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::HistScan {
                src,
                pos: position,
                contrast,
            })
        }
        "invert" | "inv" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            Ok(Op::Invert { src })
        }
        "pow" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut exp = 1.0f32;
            if let Some(&e) = pos.get(1) {
                exp = env.eval_f32(e).map_err(err)?;
            }
            for (k, v) in kv {
                match k {
                    "exp" | "p" => exp = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Pow { src, exp })
        }
        "clamp" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut lo = 0.0f32;
            let mut hi = 1.0f32;
            for (k, v) in kv {
                match k {
                    "lo" | "min" => lo = env.eval_f32(v).map_err(err)?,
                    "hi" | "max" => hi = env.eval_f32(v).map_err(err)?,
                    "range" => {
                        let (a, b) = parse_range(v, env).map_err(err)?;
                        lo = a;
                        hi = b;
                    }
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Clamp { src, lo, hi })
        }
        "blend" => {
            let a_tok = pos.first().copied().ok_or_else(|| err("missing first input".into()))?;
            let b_tok = pos.get(1).copied().ok_or_else(|| err("missing second input".into()))?;
            let a = parse_val_ref(a_tok, env).map_err(err)?;
            let b = parse_val_ref(b_tok, env).map_err(err)?;
            let mut mode = BlendOp::Copy;
            let mut strength = 1.0f32;
            let mut mask = None;
            for (k, v) in kv {
                match k {
                    "mode" | "m" => {
                        mode = BlendOp::parse(v)
                            .ok_or_else(|| err(format!("unknown blend mode '{v}'")))?;
                    }
                    "str" | "strength" | "opacity" => strength = env.eval_f32(v).map_err(err)?,
                    "mask" => mask = Some(v.to_string()),
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Blend {
                a,
                b,
                mode,
                strength,
                mask,
            })
        }
        "height_blend" | "hblend" => {
            let a = pos.first().copied().ok_or_else(|| err("missing bottom height".into()))?.to_string();
            let b = pos.get(1).copied().ok_or_else(|| err("missing top height".into()))?.to_string();
            let mut offset = 0.0f32;
            let mut contrast = 0.65f32;
            let mut out_mask = None;
            for (k, v) in kv {
                match k {
                    "offset" | "off" => offset = env.eval_f32(v).map_err(err)?,
                    "contrast" | "c" => contrast = env.eval_f32(v).map_err(err)?,
                    "out_mask" | "mask" => out_mask = Some(v.to_string()),
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::HeightBlend {
                a,
                b,
                offset,
                contrast,
                out_mask,
            })
        }
        "mix" | "lerp" => {
            let a_tok = pos.first().copied().ok_or_else(|| err("missing first input".into()))?;
            let b_tok = pos.get(1).copied().ok_or_else(|| err("missing second input".into()))?;
            let a = parse_val_ref(a_tok, env).map_err(err)?;
            let b = parse_val_ref(b_tok, env).map_err(err)?;
            let mut by = pos.get(2).copied().map(|s| s.to_string());
            for (k, v) in kv {
                match k {
                    "by" | "mask" | "t" => by = Some(v.to_string()),
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            let by = by.ok_or_else(|| err("missing 'by=<mask>'".into()))?;
            Ok(Op::Mix { a, b, by })
        }
        "grad_map" | "gmap" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut from_img: Option<String> = None;
            let mut line_pts: (f32, f32, f32, f32) = (0.05, 0.5, 0.95, 0.5);
            let mut n_stops = 8usize;
            let mut rad = 2i32;
            let mut sort_lum = true;
            let mut explicit_pos: Option<Vec<f32>> = None;

            for (k, v) in kv {
                match k {
                    "pos" => explicit_pos = Some(env.eval_list_f32(v).map_err(err)?),
                    "from" | "img" | "image" => from_img = Some(v.to_string()),
                    "line" => {
                        let (a, b) = v
                            .split_once("..")
                            .ok_or_else(|| err(format!("bad line '{v}' (expected u0,v0..u1,v1)")))?;
                        let (u0, v0) = parse_pair_f32(a, env).map_err(err)?;
                        let (u1, v1) = parse_pair_f32(b, env).map_err(err)?;
                        line_pts = (u0, v0, u1, v1);
                    }
                    "stops" | "n" => n_stops = env.eval(v).map_err(err)? as usize,
                    "rad" | "r" => rad = env.eval(v).map_err(err)? as i32,
                    "sort" => {
                        sort_lum = match v.to_ascii_lowercase().as_str() {
                            "lum" | "luma" | "1" | "true" => true,
                            "none" | "line" | "0" | "false" => false,
                            _ => return Err(err(format!("unknown sort '{v}' (use lum|none)"))),
                        };
                    }
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }

            if let Some(path) = from_img {
                return Ok(Op::GradMapFromImage {
                    src,
                    path,
                    u0: line_pts.0,
                    v0: line_pts.1,
                    u1: line_pts.2,
                    v1: line_pts.3,
                    stops: n_stops,
                    radius: rad,
                    sort_lum,
                });
            }

            let mut raw_colors: Vec<(Option<f32>, [f32; 3])> = Vec::new();
            for &tok in &pos[1..] {
                if let Some((hex, pstr)) = tok.split_once('@') {
                    let c = parse_hex_linear(hex).map_err(err)?;
                    let p = env.eval_f32(pstr).map_err(err)?;
                    raw_colors.push((Some(p), c));
                } else {
                    let c = parse_hex_linear(tok).map_err(err)?;
                    raw_colors.push((None, c));
                }
            }
            if raw_colors.is_empty() {
                return Err(err("grad_map requires #hex color stops or from=<img.png>".into()));
            }
            let n = raw_colors.len();
            let mut stops = Vec::with_capacity(n);
            for (i, (inline_p, col)) in raw_colors.into_iter().enumerate() {
                let p = if let Some(p) = inline_p {
                    p
                } else if let Some(ref ep) = explicit_pos {
                    if ep.len() != n {
                        return Err(err(format!(
                            "pos list length ({}) must match color stop count ({})",
                            ep.len(),
                            n
                        )));
                    }
                    ep[i]
                } else if n == 1 {
                    0.0
                } else {
                    i as f32 / (n - 1) as f32
                };
                stops.push((p.clamp(0.0, 1.0), col));
            }
            stops.sort_by(|a, b| a.0.total_cmp(&b.0));
            Ok(Op::GradMap { src, stops })
        }
        "hsl" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut h_shift = 0.0f32;
            let mut s_mul = 1.0f32;
            let mut l_mul = 1.0f32;
            for (k, v) in kv {
                match k {
                    "h" | "hue" => h_shift = env.eval_f32(v).map_err(err)?,
                    "s" | "sat" => s_mul = env.eval_f32(v).map_err(err)?,
                    "l" | "lum" | "light" => l_mul = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Hsl {
                src,
                h_shift,
                s_mul,
                l_mul,
            })
        }
        "curvature" | "curv" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut rad = 2.5f32;
            let mut strength = 1.0f32;
            for (k, v) in kv {
                match k {
                    "rad" | "r" => rad = env.eval_f32(v).map_err(err)?,
                    "str" | "strength" => strength = env.eval_f32(v).map_err(err)?,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Curvature { src, rad, strength })
        }
        "hbao" | "ao" => {
            let src = pos.first().copied().ok_or_else(|| err("missing src".into()))?.to_string();
            let mut rad = 0.08f32;
            let mut strength = 1.2f32;
            let mut dirs = 8usize;
            for (k, v) in kv {
                match k {
                    "rad" | "r" => rad = env.eval_f32(v).map_err(err)?,
                    "str" | "strength" => strength = env.eval_f32(v).map_err(err)?,
                    "dirs" | "d" => dirs = env.eval(v).map_err(err)? as usize,
                    _ => return Err(err(format!("unknown param '{k}'"))),
                }
            }
            Ok(Op::Hbao {
                src,
                rad,
                strength,
                dirs,
            })
        }
        other => Err(format!("line {line}: unknown operator '{other}'")),
    }
}
