use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::common::expr::ExprEnv;
use crate::common::math::{Aabb, Mat4, Vec2, Vec3};
use crate::common::png::decode_png;
use crate::mesh::anim::{AnimAction, AnimEvent, AnimKeyframe, InterpMode};
use crate::mesh::ao::AoOptions;
use crate::mesh::csg::{apply_csg, simplify_coplanar_mesh, CsgOp};
use crate::mesh::curves::{
    eval_curve_2d, eval_curve_3d, eval_stations_3d, sample_curve_frames_arc_length, CurveMode,
    CurveStation,
};
use crate::mesh::geom::{
    ChildNodeMesh, ColliderMesh, LatticeCage, Mesh, Socket, TexAlphaMode, TexMaterial,
};
use crate::mesh::hull::build_convex_hull;
use crate::mesh::lattice::{
    parse_lattice_sel, Lattice, LatticeEdit, LatticeInterp, LatticePivot,
};
use crate::mesh::morph::{build_morph_target, MorphKeyframe, MorphOp};
use crate::mesh::palette::{Palette, ResolvedMat};
use crate::mesh::primitives::{
    build_box, build_capsule, build_cylinder, build_icosphere, build_lathe, build_loft,
    build_noisy_plane, build_prism_with_holes, build_pyramid, build_ribbon, build_skin,
    build_sweep, build_torus, build_tube, build_wedge, FaceMats, LoftSection, PrismHole, SkinBand,
};
use crate::mesh::sdf::{build_sdf_mesh, SdfOp, SdfPrim, SdfShape};
use crate::mesh::skel::{mirror_bone_name, Bone, IkKeyframe};
use crate::mesh::subdiv::{apply_catmull_clark, CreaseSpec};
use crate::svg::parser::parse_svg;
use crate::svg::raster::{render_svg_png, SvgRenderOptions};
use crate::tex::bake::bake_texture;
use crate::tex::parser::load_tex_file;

#[derive(Debug, Clone)]
struct DefTemplate {
    /// Declared parameters `(lowercase_name, optional_default_str)` from `def <name> [p1=v1 p2 ...]`.
    params: Vec<(String, Option<String>)>,
    body: Vec<RawLine>,
}

#[derive(Debug, Clone, Copy)]
struct TexBand {
    tex_id: u16,
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    /// When true, `u` tiles freely along world length (`tile_w`) while `v` clamps strictly to `[v0..v1]`!
    is_strip: bool,
}

#[derive(Debug, Clone)]
pub struct ParsedModel {
    pub name: String,
    pub palette_rel: Option<String>,
    pub mesh: Mesh,
    pub part_count: usize,
    pub ao_options: Option<AoOptions>,
}

#[derive(Debug, Clone)]
struct RawLine {
    lineno: usize,
    tokens: Vec<String>,
}

#[derive(Debug, Clone)]
enum Anchor {
    Center,
    Bottom,
    Top,
    Origin,
}

#[derive(Debug, Clone)]
struct RepeatSpec {
    count: usize,
    step: Vec3,
    rot_step: Vec3,
}

#[derive(Debug, Clone)]
struct RadialSpec {
    count: usize,
    radius: f32,
    axis: char,
    start_deg: f32,
}

#[derive(Debug, Clone)]
struct BendSpec {
    deg: f32,
    along: char,
    toward: char,
}

#[derive(Debug, Clone)]
struct TwistSpec {
    deg: f32,
    axis: char,
}

#[derive(Debug, Clone)]
struct ShearSpec {
    amount: f32,
    along: char,
    toward: char,
}

#[derive(Debug, Clone)]
struct TaperSpec {
    scale_end: Vec2,
    along: char,
}

#[derive(Debug, Clone)]
struct CurveRepeatSpec {
    count: usize,
    pts: Vec<Vec3>,
    pins: Vec<bool>,
    align: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GradAxis {
    None,
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
    RadOut,
    RadIn,
}

#[derive(Debug, Clone, Copy)]
struct GradSpec {
    axis: GradAxis,
    t0: f32,
    t1: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoxUvSpace {
    World,
    Local,
}

#[derive(Debug, Clone, Copy)]
struct BoxUvSpec {
    space: BoxUvSpace,
    scale: Vec2,
}

#[derive(Debug, Clone)]
struct CommonFlags {
    rot: Vec3,
    scale: Vec3,
    anchor: Option<Anchor>,
    mirror: Vec<char>,
    smooth: bool,
    weighted_normals: Option<f32>,
    subdiv: u32,
    crease: CreaseSpec,
    bone: Option<String>,
    bend: Option<BendSpec>,
    twist: Option<TwistSpec>,
    shear: Option<ShearSpec>,
    taper: Option<TaperSpec>,
    repeat: Option<RepeatSpec>,
    radial: Option<RadialSpec>,
    curve_repeat: Option<CurveRepeatSpec>,
    grad: Option<GradSpec>,
    box_uv: Option<BoxUvSpec>,
    face_colors: Vec<(String, String)>,
    color_overrides: HashMap<String, String>,
    extras: HashMap<String, String>,
}

impl Default for CommonFlags {
    fn default() -> Self {
        Self {
            rot: Vec3::ZERO,
            scale: Vec3::ONE,
            anchor: None,
            mirror: Vec::new(),
            smooth: false,
            weighted_normals: None,
            subdiv: 0,
            crease: CreaseSpec::default(),
            bone: None,
            bend: None,
            twist: None,
            shear: None,
            taper: None,
            repeat: None,
            radial: None,
            curve_repeat: None,
            grad: None,
            box_uv: None,
            face_colors: Vec::new(),
            color_overrides: HashMap::new(),
            extras: HashMap::new(),
        }
    }
}

/// Extract the `pal <path>` directive (if any) from a `.mdl` file before full compilation.
pub fn peek_palette_path(mdl_text: &str) -> Option<String> {
    for line in mdl_text.lines() {
        let s = strip_mdl_comment(line).trim();
        if s.is_empty() {
            continue;
        }
        let mut it = s.split_whitespace();
        if let Some(op) = it.next() {
            if op.eq_ignore_ascii_case("pal") {
                return it.next().map(|p| p.trim_matches('"').to_string());
            }
        }
    }
    None
}

pub fn load_and_compile_model(
    mdl_path: &Path,
    palette_override: Option<&Path>,
) -> Result<(ParsedModel, Palette, PathBuf), String> {
    let empty = HashMap::new();
    load_and_compile_model_with_overrides(mdl_path, palette_override, &empty)
}

pub fn load_and_compile_model_with_overrides(
    mdl_path: &Path,
    palette_override: Option<&Path>,
    cli_overrides: &HashMap<String, String>,
) -> Result<(ParsedModel, Palette, PathBuf), String> {
    let text = std::fs::read_to_string(mdl_path)
        .map_err(|e| format!("failed to read model '{}': {e}", mdl_path.display()))?;
    let base_dir = mdl_path.parent().unwrap_or_else(|| Path::new("."));
    let pal_rel = peek_palette_path(&text);
    let pal_path = if let Some(ov) = palette_override {
        ov.to_path_buf()
    } else if let Some(ref rel) = pal_rel {
        base_dir.join(rel)
    } else {
        return Err(format!(
            "model '{}' has no 'pal <path>' directive and no -p palette flag was provided",
            mdl_path.display()
        ));
    };
    let palette = Palette::load_file(&pal_path)?;
    // Validate CLI material override targets early so typos fail with a clear error
    for (old_m, new_m) in cli_overrides {
        palette
            .resolve_mat(new_m)
            .map_err(|e| format!("--ov {old_m}:{new_m}: {e}"))?;
    }
    let name = mdl_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let parsed = compile_model_with_dir(&text, &name, &palette, Some(base_dir), cli_overrides)?;
    Ok((parsed, palette, pal_path))
}

pub fn compile_model(text: &str, name: &str, palette: &Palette) -> Result<ParsedModel, String> {
    let empty = HashMap::new();
    compile_model_with_dir(text, name, palette, None, &empty)
}

fn is_kit_include_line(tokens: &[String]) -> Option<&str> {
    if tokens.len() < 2 {
        return None;
    }
    let op = tokens[0].to_ascii_lowercase();
    if op == "inc" || op == "include" {
        return Some(tokens[1].as_str());
    }
    if op == "use" && tokens.len() == 2 && tokens[1].to_ascii_lowercase().ends_with(".mdl") {
        return Some(tokens[1].as_str());
    }
    None
}

fn parse_def_params(tokens: &[String]) -> Vec<(String, Option<String>)> {
    let mut params = Vec::new();
    for tok in tokens {
        let clean = tok.strip_prefix('$').unwrap_or(tok);
        if let Some((k, v)) = clean.split_once('=') {
            let name = k.trim().strip_prefix('$').unwrap_or(k.trim()).to_ascii_lowercase();
            if !name.is_empty() {
                params.push((name, Some(v.to_string())));
            }
        } else if !clean.is_empty() {
            params.push((clean.to_ascii_lowercase(), None));
        }
    }
    params
}

fn load_mdl_kit_recursive(
    kit_path: &Path,
    env: &mut ExprEnv,
    defs: &mut HashMap<String, DefTemplate>,
    visited: &mut HashSet<PathBuf>,
) -> Result<(), String> {
    let canon = std::fs::canonicalize(kit_path).unwrap_or_else(|_| kit_path.to_path_buf());
    if !visited.insert(canon) {
        return Ok(());
    }
    let text = std::fs::read_to_string(kit_path)
        .map_err(|e| format!("failed to read included model kit '{}': {e}", kit_path.display()))?;
    let kit_dir = kit_path.parent().unwrap_or_else(|| Path::new("."));

    // Step 1: Tokenize all non-empty lines without eagerly evaluating `$var` inside blocks
    let mut raw_lines = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let lineno = idx + 1;
        let clean = strip_mdl_comment(line).trim();
        if clean.is_empty() {
            continue;
        }
        let tokens = tokenize_line(clean);
        if tokens.is_empty() {
            continue;
        }
        raw_lines.push(RawLine { lineno, tokens });
    }

    // Step 2: Walk top-level statements; keep `$var` lines inside `def` blocks lazy for `use` expansion
    let mut i = 0usize;
    while i < raw_lines.len() {
        let lineno = raw_lines[i].lineno;
        let tokens = &raw_lines[i].tokens;
        let op = tokens[0].to_ascii_lowercase();
        if op == "pal" {
            i += 1;
        } else if let Some(rel) = is_kit_include_line(tokens) {
            let sub_path = kit_dir.join(rel);
            load_mdl_kit_recursive(&sub_path, env, defs, visited)?;
            i += 1;
        } else if tokens[0].starts_with('$') {
            parse_var_line(tokens, env, lineno)
                .map_err(|e| format!("kit '{}': {e}", kit_path.display()))?;
            i += 1;
        } else if op == "def" {
            if tokens.len() < 2 {
                return Err(format!(
                    "kit '{}' line {lineno}: 'def' requires a template name",
                    kit_path.display()
                ));
            }
            let def_name = tokens[1].clone();
            let params = parse_def_params(&tokens[2..]);
            let (body, next_i) = collect_block(&raw_lines, i + 1, lineno, "def")
                .map_err(|e| format!("kit '{}': {e}", kit_path.display()))?;
            defs.insert(def_name, DefTemplate { params, body });
            i = next_i;
        } else if matches!(
            op.as_str(),
            "grp" | "col" | "node" | "anim" | "action" | "skel" | "rig" | "morph" | "shape"
                | "csg" | "sdf" | "meta" | "skin" | "hull" | "lattice" | "ffd"
        ) || is_pri_block_start(&raw_lines, i)
        {
            // Skip any top-level preview blocks inside a kit file
            let (_body, next_i) = collect_block(&raw_lines, i + 1, lineno, &op)
                .map_err(|e| format!("kit '{}': {e}", kit_path.display()))?;
            i = next_i;
        } else {
            i += 1;
        }
    }
    Ok(())
}

fn collect_node_rest_translations(nodes: &[ChildNodeMesh], out: &mut HashMap<String, Vec3>) {
    for n in nodes {
        out.entry(n.name.clone()).or_insert(n.translation);
        for s in &n.sockets {
            out.entry(s.name.clone()).or_insert(s.position);
        }
        collect_node_rest_translations(&n.children, out);
    }
}

fn resolve_anim_delta_keys(mesh: &mut Mesh, model_name: &str) -> Result<(), String> {
    let has_deltas = mesh
        .actions
        .iter()
        .any(|a| a.keyframes.iter().any(|k| k.pos_is_delta));
    if !has_deltas {
        return Ok(());
    }

    let mut rest_map: HashMap<String, Vec3> = HashMap::new();
    rest_map.insert("root".to_string(), Vec3::ZERO);
    rest_map.insert(model_name.to_string(), Vec3::ZERO);
    for b in &mesh.bones {
        rest_map.insert(b.name.clone(), b.rest_local_translation(&mesh.bones));
    }
    collect_node_rest_translations(&mesh.nodes, &mut rest_map);
    for s in &mesh.sockets {
        rest_map.entry(s.name.clone()).or_insert(s.position);
    }

    for action in &mut mesh.actions {
        for kf in &mut action.keyframes {
            if kf.pos_is_delta {
                let Some(&rest) = rest_map.get(&kf.target) else {
                    return Err(format!(
                        "anim '{}' key dp= references unknown node/bone '{}' (define it with `node`, `socket`, or `skel`)",
                        action.name, kf.target
                    ));
                };
                if let Some(delta) = kf.pos {
                    kf.pos = Some(rest + delta);
                }
                kf.pos_is_delta = false;
            }
        }
    }
    Ok(())
}

pub fn compile_model_with_dir(
    text: &str,
    name: &str,
    palette: &Palette,
    base_dir: Option<&Path>,
    cli_overrides: &HashMap<String, String>,
) -> Result<ParsedModel, String> {
    let mut env = ExprEnv::new();
    let mut defs: HashMap<String, DefTemplate> = HashMap::new();
    let mut visited_kits: HashSet<PathBuf> = HashSet::new();
    let mut raw_lines = Vec::new();
    let mut pal_rel = None;
    let mut ao_options: Option<AoOptions> = None;
    let mut tex_decls: Vec<RawLine> = Vec::new();
    let mut band_decls: Vec<RawLine> = Vec::new();

    // Pass 1: Tokenize all non-empty lines so block boundaries (`def`, `skin`, `pri ... hole ... end`, etc.)
    // are respected cleanly and `$var` assignments inside `def` macros stay lazy until `use` expansion!
    for (idx, line) in text.lines().enumerate() {
        let lineno = idx + 1;
        let clean = strip_mdl_comment(line).trim();
        if clean.is_empty() {
            continue;
        }
        let tokens = tokenize_line(clean);
        if tokens.is_empty() {
            continue;
        }
        raw_lines.push(RawLine { lineno, tokens });
    }

    // Pass 2: Separate top-level directives, `def`, `skel`/`rig`, `morph`/`shape`, and root statements
    let mut root_lines = Vec::new();
    let mut skel_blocks: Vec<Vec<RawLine>> = Vec::new();
    let mut morph_blocks: Vec<(RawLine, Vec<RawLine>)> = Vec::new();
    let mut i = 0usize;
    while i < raw_lines.len() {
        let lineno = raw_lines[i].lineno;
        let tokens = &raw_lines[i].tokens;
        let op = tokens[0].to_ascii_lowercase();
        if op == "pal" {
            if let Some(p) = tokens.get(1) {
                pal_rel = Some(p.clone());
            }
            i += 1;
        } else if op == "ao" {
            let mut opts = ao_options.unwrap_or_default();
            let mut disabled = false;
            for tok in &tokens[1..] {
                if let Some((k, v)) = tok.split_once('=') {
                    match k.to_ascii_lowercase().as_str() {
                        "strength" | "s" | "str" => {
                            opts.strength = env.eval_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                        }
                        "radius" | "r" | "rad" => {
                            opts.radius = env.eval_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                        }
                        "samples" | "n" => {
                            opts.samples = env.eval_f32(v).map_err(|e| format!("line {lineno}: {e}"))?.round().max(4.0) as usize;
                        }
                        "min" | "floor" => {
                            opts.min_ao = env.eval_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                        }
                        _ => {}
                    }
                } else if tok == "0" || tok.eq_ignore_ascii_case("off") || tok.eq_ignore_ascii_case("false") {
                    disabled = true;
                }
            }
            ao_options = if disabled { None } else { Some(opts) };
            i += 1;
        } else if op == "tex" || op == "texture" {
            tex_decls.push(raw_lines[i].clone());
            i += 1;
        } else if op == "band" || op == "trim" {
            band_decls.push(raw_lines[i].clone());
            i += 1;
        } else if let Some(rel) = is_kit_include_line(tokens) {
            let kit_path = base_dir
                .map(|d| d.join(rel))
                .unwrap_or_else(|| PathBuf::from(rel));
            load_mdl_kit_recursive(&kit_path, &mut env, &mut defs, &mut visited_kits)?;
            i += 1;
        } else if tokens[0].starts_with('$') {
            parse_var_line(tokens, &mut env, lineno)?;
            i += 1;
        } else if op == "def" {
            if tokens.len() < 2 {
                return Err(format!("line {lineno}: 'def' requires a template name"));
            }
            let def_name = tokens[1].clone();
            let params = parse_def_params(&tokens[2..]);
            let (body, next_i) = collect_block(&raw_lines, i + 1, lineno, "def")?;
            defs.insert(def_name, DefTemplate { params, body });
            i = next_i;
        } else if op == "skel" || op == "rig" {
            let (body, next_i) = collect_block(&raw_lines, i + 1, lineno, &op)?;
            skel_blocks.push(body);
            i = next_i;
        } else if op == "morph" || op == "shape" {
            let (body, next_i) = collect_block(&raw_lines, i + 1, lineno, &op)?;
            morph_blocks.push((raw_lines[i].clone(), body));
            i = next_i;
        } else if matches!(
            op.as_str(),
            "grp" | "col" | "node" | "anim" | "action" | "csg" | "sdf" | "meta" | "skin" | "hull"
                | "lattice" | "ffd"
        ) || is_pri_block_start(&raw_lines, i)
        {
            // Keep entire top-level block intact (preserving nested `$var` lines & `skin` `band` lines!)
            let (_body, next_i) = collect_block(&raw_lines, i + 1, lineno, &op)?;
            root_lines.extend_from_slice(&raw_lines[i..next_i]);
            i = next_i;
        } else {
            root_lines.push(raw_lines[i].clone());
            i += 1;
        }
    }

    let mut bones: Vec<Bone> = Vec::new();
    let mut bone_map: HashMap<String, u16> = HashMap::new();
    let mut skel_sockets: Vec<Socket> = Vec::new();
    for sbody in &skel_blocks {
        for bl in sbody {
            let bop = bl.tokens[0].to_ascii_lowercase();
            if bop.starts_with('$') {
                parse_var_line(&bl.tokens, &mut env, bl.lineno)?;
                continue;
            }
            if bop == "socket" || bop == "sock" {
                if bl.tokens.len() < 3 {
                    return Err(format!(
                        "line {}: socket inside skel requires <name> [parent_bone|-] <x,y,z> [r=rx,ry,rz] [m=x|y|z|xz]",
                        bl.lineno
                    ));
                }
                let sname = bl.tokens[1].strip_prefix('@').unwrap_or(&bl.tokens[1]).to_string();
                let mut pos_args = Vec::new();
                let mut flag_tokens = Vec::new();
                for tok in &bl.tokens[2..] {
                    if is_flag_token(tok) {
                        flag_tokens.push(tok.clone());
                    } else {
                        pos_args.push(tok.clone());
                    }
                }
                let flags = parse_flags(&flag_tokens, &env, bl.lineno)?;
                let (parent_bone, pos_str) = if pos_args.len() >= 2 && !pos_args[0].contains(',') {
                    let pt = pos_args[0].strip_prefix('@').unwrap_or(&pos_args[0]);
                    let pb = if pt == "-" || pt.eq_ignore_ascii_case("none") || pt.eq_ignore_ascii_case("root") {
                        None
                    } else {
                        if !bone_map.contains_key(pt) {
                            return Err(format!(
                                "line {}: socket '{}' references unknown parent bone '{}'",
                                bl.lineno, sname, pt
                            ));
                        }
                        Some(pt.to_string())
                    };
                    (pb, Some(pos_args[1].as_str()))
                } else {
                    let pb = if let Some(ref b) = flags.bone {
                        if !bone_map.contains_key(b) {
                            return Err(format!(
                                "line {}: socket '{}' references unknown parent bone '{}'",
                                bl.lineno, sname, b
                            ));
                        }
                        Some(b.clone())
                    } else {
                        None
                    };
                    (pb, pos_args.first().map(|s| s.as_str()))
                };
                let pos = if let Some(ps) = pos_str {
                    let v = env.eval_list_f32(ps).map_err(|e| format!("line {}: {e}", bl.lineno))?;
                    if v.len() != 3 {
                        return Err(format!("line {}: socket position expects x,y,z", bl.lineno));
                    }
                    Vec3::new(v[0], v[1], v[2])
                } else {
                    Vec3::ZERO
                };
                emit_mirrored_sockets(
                    &mut skel_sockets,
                    &sname,
                    pos,
                    flags.rot,
                    parent_bone,
                    &flags.mirror,
                    &bone_map,
                );
                continue;
            }
            if bop != "bone" && bop != "jnt" && bop != "joint" {
                return Err(format!(
                    "line {}: unknown statement '{}' inside skel block (use bone or socket)",
                    bl.lineno, bl.tokens[0]
                ));
            }
            if bl.tokens.len() < 5 {
                return Err(format!(
                    "line {}: bone requires <name> <parent|-> <head_x,y,z> <tail_x,y,z> [r=...] [falloff=...] [m=x]",
                    bl.lineno
                ));
            }
            let bname = bl.tokens[1].strip_prefix('@').unwrap_or(&bl.tokens[1]).to_string();
            let parent_tok = bl.tokens[2].strip_prefix('@').unwrap_or(&bl.tokens[2]);
            let parent_idx = if parent_tok == "-" || parent_tok.eq_ignore_ascii_case("none") || parent_tok.eq_ignore_ascii_case("root") {
                None
            } else {
                Some(*bone_map.get(parent_tok).ok_or_else(|| {
                    format!("line {}: bone '{}' references unknown parent '{}'", bl.lineno, bname, parent_tok)
                })? as usize)
            };
            let hv = env.eval_list_f32(&bl.tokens[3]).map_err(|e| format!("line {}: {e}", bl.lineno))?;
            let tv = env.eval_list_f32(&bl.tokens[4]).map_err(|e| format!("line {}: {e}", bl.lineno))?;
            if hv.len() != 3 || tv.len() != 3 {
                return Err(format!("line {}: bone head & tail must each be x,y,z", bl.lineno));
            }
            let head = Vec3::new(hv[0], hv[1], hv[2]);
            let tail = Vec3::new(tv[0], tv[1], tv[2]);
            let blen = (tail - head).len().max(0.02);
            let mut radius = (blen * 0.35).max(0.07);
            let mut falloff = 3.0f32;
            let mut mirror_x = false;
            for tok in &bl.tokens[5..] {
                if let Some((k, v)) = tok.split_once('=') {
                    match k.to_ascii_lowercase().as_str() {
                        "r" | "rad" | "radius" => {
                            radius = env.eval_f32(v).map_err(|e| format!("line {}: {e}", bl.lineno))?.max(0.01);
                        }
                        "f" | "falloff" => {
                            falloff = env.eval_f32(v).map_err(|e| format!("line {}: {e}", bl.lineno))?.clamp(1.0, 10.0);
                        }
                        "m" | "mirror" => {
                            mirror_x = v.to_ascii_lowercase().contains('x');
                        }
                        _ => {}
                    }
                }
            }
            let idx = bones.len() as u16;
            bone_map.insert(bname.clone(), idx);
            bones.push(Bone {
                name: bname.clone(),
                parent: parent_idx,
                head,
                tail,
                radius,
                falloff,
            });
            if mirror_x {
                let m_name = mirror_bone_name(&bname);
                let m_parent = if let Some(pi) = parent_idx {
                    let p_mir = mirror_bone_name(&bones[pi].name);
                    bone_map.get(&p_mir).map(|&id| id as usize).or(Some(pi))
                } else {
                    None
                };
                let m_idx = bones.len() as u16;
                bone_map.insert(m_name.clone(), m_idx);
                bones.push(Bone {
                    name: m_name,
                    parent: m_parent,
                    head: Vec3::new(-head.x, head.y, head.z),
                    tail: Vec3::new(-tail.x, tail.y, tail.z),
                    radius,
                    falloff,
                });
            }
        }
    }

    // Load declared PBR texture sets (`tex <name> <path.tex|path.svg|png_prefix> [tile=w,h] [res=N] [emit=S] [alpha=blend|mask|opaque] [rough=R] [metal=M] [ds=0|1]`)
    let mut textures: Vec<TexMaterial> = Vec::new();
    let mut tex_map: HashMap<String, u16> = HashMap::new();
    for tl in &tex_decls {
        if tl.tokens.len() < 3 {
            return Err(format!(
                "line {}: tex requires <name> <path.tex|path.svg|png_prefix> [tile=w,h] [res=N]",
                tl.lineno
            ));
        }
        let tname = tl.tokens[1].clone();
        let rel_path = &tl.tokens[2];
        let mut tile_override: Option<(f32, f32)> = None;
        let mut res_override: Option<u32> = None;
        let mut emit_override: Option<f32> = None;
        let mut alpha_override: Option<TexAlphaMode> = None;
        let mut rough_override: Option<f32> = None;
        let mut metal_override: Option<f32> = None;
        let mut ds_override: Option<bool> = None;
        for tok in &tl.tokens[3..] {
            if let Some((k, v)) = tok.split_once('=') {
                match k.to_ascii_lowercase().as_str() {
                    "tile" | "world" => {
                        let vals = env.eval_list_f32(v).map_err(|e| format!("line {}: {e}", tl.lineno))?;
                        match vals.as_slice() {
                            [s] => tile_override = Some((*s, *s)),
                            [w, h] => tile_override = Some((*w, *h)),
                            _ => return Err(format!("line {}: bad tile='{v}'", tl.lineno)),
                        }
                    }
                    "res" | "size" => {
                        res_override = Some(
                            v.parse::<u32>()
                                .map_err(|_| format!("line {}: bad res='{v}'", tl.lineno))?
                                .max(32),
                        );
                    }
                    "emit" | "es" | "emissive" => {
                        emit_override = Some(env.eval_f32(v).map_err(|e| format!("line {}: {e}", tl.lineno))?.max(0.0));
                    }
                    "alpha" => {
                        alpha_override = Some(parse_tex_alpha_mode(v, tl.lineno)?);
                    }
                    "rough" | "roughness" => {
                        rough_override = Some(env.eval_f32(v).map_err(|e| format!("line {}: {e}", tl.lineno))?.clamp(0.04, 1.0));
                    }
                    "metal" | "metallic" => {
                        metal_override = Some(env.eval_f32(v).map_err(|e| format!("line {}: {e}", tl.lineno))?.clamp(0.0, 1.0));
                    }
                    "ds" | "double" => {
                        ds_override = Some(v == "1" || v.eq_ignore_ascii_case("true"));
                    }
                    _ => {}
                }
            }
        }
        let full_path = base_dir
            .map(|d| d.join(rel_path))
            .unwrap_or_else(|| PathBuf::from(rel_path));
        let mut tm = load_tex_material_for_mdl(&tname, &full_path, res_override)
            .map_err(|e| format!("line {}: {e}", tl.lineno))?;
        if let Some((tw, th)) = tile_override {
            tm.tile_w = tw.max(0.05);
            tm.tile_h = th.max(0.05);
        }
        if let Some(es) = emit_override {
            tm.emissive_strength = es;
        }
        if let Some(am) = alpha_override {
            tm.alpha_mode = am;
        }
        if let Some(r) = rough_override {
            tm.roughness = r;
        }
        if let Some(m) = metal_override {
            tm.metallic = m;
        }
        if let Some(ds) = ds_override {
            tm.double_sided = ds;
        }
        let tid = textures.len() as u16;
        tex_map.insert(tname.to_ascii_lowercase(), tid);
        textures.push(tm);
    }

    // Parse named trim bands (`band <name> <tex_name> <v0..v1|u0,v0,u1,v1>`)
    let mut band_map: HashMap<String, TexBand> = HashMap::new();
    for bl in &band_decls {
        if bl.tokens.len() < 4 {
            return Err(format!(
                "line {}: band requires <name> <tex_name> <v0..v1|u0,v0,u1,v1>",
                bl.lineno
            ));
        }
        let bname = bl.tokens[1].to_ascii_lowercase();
        let tkey = bl.tokens[2].to_ascii_lowercase();
        let Some(&tex_id) = tex_map.get(&tkey) else {
            return Err(format!(
                "line {}: band '{}' references unknown tex '{}' (declare with `tex {} ...` first)",
                bl.lineno, bl.tokens[1], bl.tokens[2], bl.tokens[2]
            ));
        };
        let range_tok = &bl.tokens[3];
        let band = if let Some((a, b)) = range_tok.split_once("..") {
            let v0 = env.eval_f32(a.trim()).map_err(|e| format!("line {}: {e}", bl.lineno))?;
            let v1 = env.eval_f32(b.trim()).map_err(|e| format!("line {}: {e}", bl.lineno))?;
            TexBand { tex_id, u0: 0.0, v0, u1: 1.0, v1, is_strip: true }
        } else {
            let vals = env.eval_list_f32(range_tok).map_err(|e| format!("line {}: {e}", bl.lineno))?;
            if vals.len() != 4 {
                return Err(format!(
                    "line {}: band expects v0..v1 or u0,v0,u1,v1, got '{range_tok}'",
                    bl.lineno
                ));
            }
            TexBand {
                tex_id,
                u0: vals[0],
                v0: vals[1],
                u1: vals[2],
                v1: vals[3],
                is_strip: false,
            }
        };
        band_map.insert(bname, band);
    }

    let mut ctx = EvalCtx {
        palette,
        defs: &defs,
        cli_overrides,
        bones: &bones,
        bone_map: &bone_map,
        base_dir,
        textures: &mut textures,
        tex_map: &tex_map,
        band_map: &band_map,
        decal_cache: HashMap::new(),
        env,
        part_count: 0,
    };
    let overrides = HashMap::new();
    let mut mesh = ctx.eval_lines(&root_lines, None, &overrides, 0)?;
    let part_count = ctx.part_count;
    let mut final_env = ctx.env;
    mesh.bones = bones;
    mesh.textures = textures;
    if !skel_sockets.is_empty() {
        skel_sockets.extend(mesh.sockets);
        mesh.sockets = skel_sockets;
    }

    // Resolve `key ... dp=` relative position deltas against final rest local translations
    // of bones, child nodes (recursively), sockets, and root (handles forward-declared `anim` too).
    resolve_anim_delta_keys(&mut mesh, name)?;

    // Evaluate `morph <name> [w=0] ... end` blend shapes against the compiled root mesh!
    for (hdr, mbody) in &morph_blocks {
        let lineno = hdr.lineno;
        if hdr.tokens.len() < 2 {
            return Err(format!("line {lineno}: '{}' requires a morph target name", hdr.tokens[0]));
        }
        let mname = hdr.tokens[1].strip_prefix('@').unwrap_or(&hdr.tokens[1]).to_string();
        let mut default_w = 0.0f32;
        for tok in &hdr.tokens[2..] {
            if let Some((k, v)) = tok.split_once('=') {
                if matches!(k.to_ascii_lowercase().as_str(), "w" | "weight") {
                    default_w = final_env
                        .eval_f32(v)
                        .map_err(|e| format!("line {lineno}: {e}"))?
                        .clamp(0.0, 2.0);
                }
            }
        }
        let mut ops = Vec::new();
        for ml in mbody {
            let mop = ml.tokens[0].to_ascii_lowercase();
            if mop.starts_with('$') {
                parse_var_line(&ml.tokens, &mut final_env, ml.lineno)?;
                continue;
            }
            let eval_v3 = |s: &str, env: &ExprEnv, lno: usize| -> Result<Vec3, String> {
                let v = env.eval_list_f32(s).map_err(|e| format!("line {lno}: {e}"))?;
                if v.len() != 3 {
                    return Err(format!("line {lno}: expected x,y,z in '{s}'"));
                }
                Ok(Vec3::new(v[0], v[1], v[2]))
            };
            let eval_v3_or_s = |s: &str, env: &ExprEnv, lno: usize| -> Result<Vec3, String> {
                let v = env.eval_list_f32(s).map_err(|e| format!("line {lno}: {e}"))?;
                match v.as_slice() {
                    [u] => Ok(Vec3::splat(*u)),
                    [x, y, z] => Ok(Vec3::new(*x, *y, *z)),
                    _ => Err(format!("line {lno}: expected scalar or x,y,z in '{s}'")),
                }
            };
            let parse_tag_tok = |s: &str| -> Option<String> {
                if s.eq_ignore_ascii_case("all") || s == "*" {
                    None
                } else {
                    Some(s.strip_prefix('@').unwrap_or(s).to_string())
                }
            };

            match mop.as_str() {
                "scale" | "s" => {
                    if ml.tokens.len() < 3 {
                        return Err(format!("line {}: morph scale requires <@tag|all> <u|sx,sy,sz> [at=x,y,z] [r=rad]", ml.lineno));
                    }
                    let tag = parse_tag_tok(&ml.tokens[1]);
                    let sc = eval_v3_or_s(&ml.tokens[2], &final_env, ml.lineno)?;
                    let mut pivot = None;
                    let mut radius = None;
                    for tok in &ml.tokens[3..] {
                        if let Some((k, v)) = tok.split_once('=') {
                            match k.to_ascii_lowercase().as_str() {
                                "at" | "p" | "pivot" => pivot = Some(eval_v3(v, &final_env, ml.lineno)?),
                                "r" | "rad" | "radius" => {
                                    radius = Some(final_env.eval_f32(v).map_err(|e| format!("line {}: {e}", ml.lineno))?);
                                }
                                _ => {}
                            }
                        }
                    }
                    ops.push(MorphOp::Scale { tag, scale: sc, pivot, radius });
                }
                "move" | "shift" => {
                    if ml.tokens.len() < 3 {
                        return Err(format!("line {}: morph move requires <@tag|all> <dx,dy,dz> [at=x,y,z] [r=rad] [m=x]", ml.lineno));
                    }
                    let tag = parse_tag_tok(&ml.tokens[1]);
                    let delta = eval_v3(&ml.tokens[2], &final_env, ml.lineno)?;
                    let mut center = None;
                    let mut radius = None;
                    let mut mirror_x = false;
                    for tok in &ml.tokens[3..] {
                        if let Some((k, v)) = tok.split_once('=') {
                            match k.to_ascii_lowercase().as_str() {
                                "at" | "p" | "c" => center = Some(eval_v3(v, &final_env, ml.lineno)?),
                                "r" | "rad" | "radius" => {
                                    radius = Some(final_env.eval_f32(v).map_err(|e| format!("line {}: {e}", ml.lineno))?);
                                }
                                "m" | "mirror" => mirror_x = v.to_ascii_lowercase().contains('x'),
                                _ => {}
                            }
                        }
                    }
                    ops.push(MorphOp::Move { tag, delta, center, radius, mirror_x });
                }
                "pull" => {
                    // pull [@tag] <cx,cy,cz> r=<rad> d=<dx,dy,dz> [tag=@part] [m=x]
                    if ml.tokens.len() < 3 {
                        return Err(format!("line {}: morph pull requires [@tag] <cx,cy,cz> r=<rad> d=<dx,dy,dz> [m=x]", ml.lineno));
                    }
                    let mut idx = 1usize;
                    let mut tag = if ml.tokens[idx].starts_with('@') {
                        let t = parse_tag_tok(&ml.tokens[idx]);
                        idx += 1;
                        t
                    } else {
                        None
                    };
                    if idx >= ml.tokens.len() {
                        return Err(format!("line {}: morph pull requires <cx,cy,cz>", ml.lineno));
                    }
                    let center = Some(eval_v3(&ml.tokens[idx], &final_env, ml.lineno)?);
                    let mut radius = None;
                    let mut delta = None;
                    let mut mirror_x = false;
                    for tok in &ml.tokens[idx + 1..] {
                        if let Some((k, v)) = tok.split_once('=') {
                            match k.to_ascii_lowercase().as_str() {
                                "r" | "rad" | "radius" => {
                                    radius = Some(final_env.eval_f32(v).map_err(|e| format!("line {}: {e}", ml.lineno))?);
                                }
                                "d" | "delta" | "v" => delta = Some(eval_v3(v, &final_env, ml.lineno)?),
                                "tag" | "part" => tag = parse_tag_tok(v),
                                "m" | "mirror" => mirror_x = v.to_ascii_lowercase().contains('x'),
                                _ => {}
                            }
                        }
                    }
                    let d = delta.ok_or_else(|| format!("line {}: morph pull requires d=dx,dy,dz", ml.lineno))?;
                    ops.push(MorphOp::Move { tag, delta: d, center, radius, mirror_x });
                }
                "rot" | "rotate" => {
                    if ml.tokens.len() < 3 {
                        return Err(format!("line {}: morph rot requires <@tag|all> <rx,ry,rz> [at=x,y,z] [m=x]", ml.lineno));
                    }
                    let tag = parse_tag_tok(&ml.tokens[1]);
                    let rot_deg = eval_v3(&ml.tokens[2], &final_env, ml.lineno)?;
                    let mut pivot = None;
                    let mut mirror_x = false;
                    for tok in &ml.tokens[3..] {
                        if let Some((k, v)) = tok.split_once('=') {
                            match k.to_ascii_lowercase().as_str() {
                                "at" | "p" | "pivot" => pivot = Some(eval_v3(v, &final_env, ml.lineno)?),
                                "m" | "mirror" => mirror_x = v.to_ascii_lowercase().contains('x'),
                                _ => {}
                            }
                        }
                    }
                    ops.push(MorphOp::Rotate { tag, rot_deg, pivot, mirror_x });
                }
                "inflate" | "push" | "bulge" => {
                    if ml.tokens.len() < 3 {
                        return Err(format!("line {}: morph inflate requires <@tag|all|cx,cy,cz> [r=rad] amt=<val>", ml.lineno));
                    }
                    let (mut tag, mut center) = if ml.tokens[1].contains(',') {
                        (None, Some(eval_v3(&ml.tokens[1], &final_env, ml.lineno)?))
                    } else {
                        (parse_tag_tok(&ml.tokens[1]), None)
                    };
                    let mut radius = None;
                    let mut amount: Option<f32> = None;
                    let mut mirror_x = false;
                    for tok in &ml.tokens[2..] {
                        if let Some((k, v)) = tok.split_once('=') {
                            match k.to_ascii_lowercase().as_str() {
                                "r" | "rad" | "radius" => {
                                    radius = Some(final_env.eval_f32(v).map_err(|e| format!("line {}: {e}", ml.lineno))?);
                                }
                                "amt" | "a" | "d" => {
                                    amount = Some(final_env.eval_f32(v).map_err(|e| format!("line {}: {e}", ml.lineno))?);
                                }
                                "at" | "c" => center = Some(eval_v3(v, &final_env, ml.lineno)?),
                                "tag" | "part" => tag = parse_tag_tok(v),
                                "m" | "mirror" => mirror_x = v.to_ascii_lowercase().contains('x'),
                                _ => {}
                            }
                        } else if tok.contains(',') && center.is_none() {
                            center = Some(eval_v3(tok, &final_env, ml.lineno)?);
                        } else if amount.is_none() {
                            amount = Some(final_env.eval_f32(tok).map_err(|e| format!("line {}: {e}", ml.lineno))?);
                        }
                    }
                    let amt = amount.ok_or_else(|| format!("line {}: morph inflate requires amt=<delta>", ml.lineno))?;
                    ops.push(MorphOp::Inflate { tag, amount: amt, center, radius, mirror_x });
                }
                _ => {
                    return Err(format!(
                        "line {}: unknown op '{}' inside morph block (use scale|move|pull|rot|inflate)",
                        ml.lineno, ml.tokens[0]
                    ));
                }
            }
        }
        let target = build_morph_target(&mesh, mname, default_w, &ops)?;
        mesh.morphs.push(target);
    }

    Ok(ParsedModel {
        name: name.to_string(),
        palette_rel: pal_rel,
        mesh,
        part_count,
        ao_options,
    })
}

struct EvalCtx<'a> {
    palette: &'a Palette,
    defs: &'a HashMap<String, DefTemplate>,
    cli_overrides: &'a HashMap<String, String>,
    bones: &'a [Bone],
    bone_map: &'a HashMap<String, u16>,
    base_dir: Option<&'a Path>,
    textures: &'a mut Vec<TexMaterial>,
    tex_map: &'a HashMap<String, u16>,
    band_map: &'a HashMap<String, TexBand>,
    decal_cache: HashMap<String, u16>,
    env: ExprEnv,
    part_count: usize,
}

impl<'a> EvalCtx<'a> {
    /// Check if `raw` matches a declared `tex` or `band` name (returns `(tex_id, optional_band)`).
    fn resolve_tex_or_band(&self, raw: &str, overrides: &HashMap<String, String>) -> Option<(u16, Option<TexBand>)> {
        let local_mapped = overrides
            .get(raw)
            .or_else(|| overrides.get(&raw.to_ascii_lowercase()))
            .map(|s| s.as_str())
            .unwrap_or(raw);
        let final_mapped = self
            .cli_overrides
            .get(local_mapped)
            .or_else(|| self.cli_overrides.get(&local_mapped.to_ascii_lowercase()))
            .map(|s| s.as_str())
            .unwrap_or(local_mapped);
        let stripped = final_mapped
            .strip_prefix("tex:")
            .or_else(|| final_mapped.strip_prefix("band:"))
            .unwrap_or(final_mapped);
        let key = stripped.to_ascii_lowercase();
        if let Some(&b) = self.band_map.get(&key) {
            return Some((b.tex_id, Some(b)));
        }
        if let Some(&tid) = self.tex_map.get(&key) {
            return Some((tid, None));
        }
        None
    }

    fn resolve_any_mat(
        &self,
        raw: &str,
        overrides: &HashMap<String, String>,
        lineno: usize,
    ) -> Result<(ResolvedMat, Option<(u16, Option<TexBand>)>), String> {
        let tex_binding = self.resolve_tex_or_band(raw, overrides);
        let mat = if let Some((tid, _)) = tex_binding {
            let is_blend = self
                .textures
                .get(tid as usize)
                .map(|tm| matches!(tm.alpha_mode, TexAlphaMode::Blend))
                .unwrap_or(false);
            ResolvedMat {
                uv: Vec2::new(0.5, 0.5),
                is_translucent: is_blend,
                swatch_id: None,
            }
        } else {
            self.resolve_mat_name(raw, overrides, lineno)?
        };
        Ok((mat, tex_binding))
    }

    fn resolve_mat_name(
        &self,
        raw: &str,
        overrides: &HashMap<String, String>,
        lineno: usize,
    ) -> Result<ResolvedMat, String> {
        let local_mapped = overrides
            .get(raw)
            .or_else(|| overrides.get(&raw.to_ascii_lowercase()))
            .map(|s| s.as_str())
            .unwrap_or(raw);
        let final_mapped = self
            .cli_overrides
            .get(local_mapped)
            .or_else(|| self.cli_overrides.get(&local_mapped.to_ascii_lowercase()))
            .map(|s| s.as_str())
            .unwrap_or(local_mapped);
        self.palette
            .resolve_mat(final_mapped)
            .map_err(|e| format!("line {lineno}: {e}"))
    }

    fn eval_lines(
        &mut self,
        lines: &[RawLine],
        inherited_mat: Option<&str>,
        overrides: &HashMap<String, String>,
        depth: usize,
    ) -> Result<Mesh, String> {
        if depth > 24 {
            return Err("maximum recursion depth (24) exceeded in def/use or grp".into());
        }
        let mut out = Mesh::new();
        let mut i = 0usize;
        while i < lines.len() {
            let line = &lines[i];
            let lineno = line.lineno;
            let op = line.tokens[0].to_ascii_lowercase();

            if op.starts_with('$') {
                parse_var_line(&line.tokens, &mut self.env, lineno)?;
                i += 1;
                continue;
            }

            if op == "anim" || op == "action" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, &op)?;
                if line.tokens.len() < 2 {
                    return Err(format!("line {lineno}: '{op}' requires an action name (e.g. anim bounce dur=0.8 loop=1)"));
                }
                let action_name = line.tokens[1]
                    .strip_prefix('@')
                    .unwrap_or(&line.tokens[1])
                    .to_string();
                let mut explicit_dur: Option<f32> = None;
                let mut fps: f32 = 24.0;
                let mut looping = false;
                for tok in &line.tokens[2..] {
                    if let Some((k, v)) = tok.split_once('=') {
                        match k.to_ascii_lowercase().as_str() {
                            "dur" | "duration" | "d" => {
                                explicit_dur = Some(
                                    self.env
                                        .eval_f32(v)
                                        .map_err(|e| format!("line {lineno}: {e}"))?
                                        .max(0.01),
                                );
                            }
                            "fps" => {
                                fps = self
                                    .env
                                    .eval_f32(v)
                                    .map_err(|e| format!("line {lineno}: {e}"))?
                                    .clamp(1.0, 240.0);
                            }
                            "loop" => {
                                looping = v == "1" || v.eq_ignore_ascii_case("true");
                            }
                            _ => {}
                        }
                    }
                }
                let mut keyframes = Vec::new();
                let mut ik_keys = Vec::new();
                let mut morph_keys = Vec::new();
                let mut events = Vec::new();
                let mut max_t = 0.0f32;
                let parse_time = |tok: &str, env: &ExprEnv, lno: usize| -> Result<f32, String> {
                    let s = tok.trim();
                    if let Some(fstr) = s.strip_suffix('f').or_else(|| s.strip_suffix('F')) {
                        let fnum = env.eval_f32(fstr).map_err(|e| format!("line {lno}: {e}"))?;
                        Ok((fnum / fps).max(0.0))
                    } else {
                        let sec = env.eval_f32(s).map_err(|e| format!("line {lno}: {e}"))?;
                        Ok(sec.max(0.0))
                    }
                };
                for al in &body {
                    let aop = al.tokens[0].to_ascii_lowercase();
                    if aop.starts_with('$') {
                        parse_var_line(&al.tokens, &mut self.env, al.lineno)?;
                        continue;
                    }
                    if aop == "key" || aop == "k" || aop == "kf" {
                        if al.tokens.len() < 3 {
                            return Err(format!(
                                "line {}: key requires <time|Nf> <node|bone> [p=...] [dp=...] [r=...] [s=...] [i=...]",
                                al.lineno
                            ));
                        }
                        let time = parse_time(&al.tokens[1], &self.env, al.lineno)?;
                        max_t = max_t.max(time);
                        let target = al.tokens[2]
                            .strip_prefix('@')
                            .unwrap_or(&al.tokens[2])
                            .to_string();
                        let mut pos = None;
                        let mut pos_is_delta = false;
                        let mut rot_deg = None;
                        let mut scale = None;
                        let mut interp = InterpMode::Linear;
                        for tok in &al.tokens[3..] {
                            if let Some((k, v)) = tok.split_once('=') {
                                match k.to_ascii_lowercase().as_str() {
                                    "p" | "pos" | "t" => {
                                        pos = Some(self.parse_vec3(v, al.lineno)?);
                                        pos_is_delta = false;
                                    }
                                    "dp" | "dpos" | "dt" => {
                                        pos = Some(self.parse_vec3(v, al.lineno)?);
                                        pos_is_delta = true;
                                    }
                                    "r" | "rot" => {
                                        rot_deg = Some(self.parse_vec3(v, al.lineno)?);
                                    }
                                    "s" | "scale" => {
                                        scale = Some(self.parse_vec3_or_scalar(v, al.lineno)?);
                                    }
                                    "i" | "interp" | "ease" => {
                                        interp = InterpMode::parse(v).ok_or_else(|| {
                                            format!(
                                                "line {}: unknown interp '{v}' (use step|lin|ease|easein|easeout|cubic)",
                                                al.lineno
                                            )
                                        })?;
                                    }
                                    _ => {
                                        return Err(format!(
                                            "line {}: unknown key flag '{tok}'",
                                            al.lineno
                                        ));
                                    }
                                }
                            }
                        }
                        keyframes.push(AnimKeyframe {
                            time,
                            target,
                            pos,
                            pos_is_delta,
                            rot_deg,
                            scale,
                            interp,
                        });
                    } else if aop == "ik" {
                        if al.tokens.len() < 4 {
                            return Err(format!(
                                "line {}: ik requires <time|Nf> <effector_bone> p=x,y,z [pole=x,y,z] [chain=2] [tip=0|1] [i=...]",
                                al.lineno
                            ));
                        }
                        let time = parse_time(&al.tokens[1], &self.env, al.lineno)?;
                        max_t = max_t.max(time);
                        let effector = al.tokens[2]
                            .strip_prefix('@')
                            .unwrap_or(&al.tokens[2])
                            .to_string();
                        if !self.bone_map.contains_key(&effector) {
                            return Err(format!(
                                "line {}: ik references unknown bone '{}' (define it inside `skel ... end`)",
                                al.lineno, effector
                            ));
                        }
                        let mut target_pt = None;
                        let mut pole_pt = None;
                        let mut chain_len = 2usize;
                        let mut use_tip = false;
                        let mut interp = InterpMode::Linear;
                        for tok in &al.tokens[3..] {
                            if let Some((k, v)) = tok.split_once('=') {
                                match k.to_ascii_lowercase().as_str() {
                                    "p" | "pos" | "t" | "target" => {
                                        target_pt = Some(self.parse_vec3(v, al.lineno)?);
                                    }
                                    "pole" => {
                                        pole_pt = Some(self.parse_vec3(v, al.lineno)?);
                                    }
                                    "chain" | "len" | "n" => {
                                        chain_len = self
                                            .env
                                            .eval_f32(v)
                                            .map_err(|e| format!("line {}: {e}", al.lineno))?
                                            .round()
                                            .clamp(1.0, 16.0) as usize;
                                    }
                                    "tip" => {
                                        use_tip = v == "1" || v.eq_ignore_ascii_case("true");
                                    }
                                    "i" | "interp" | "ease" => {
                                        interp = InterpMode::parse(v).ok_or_else(|| {
                                            format!(
                                                "line {}: unknown interp '{v}' (use step|lin|ease|easein|easeout|cubic)",
                                                al.lineno
                                            )
                                        })?;
                                    }
                                    _ => {
                                        return Err(format!(
                                            "line {}: unknown ik flag '{tok}'",
                                            al.lineno
                                        ));
                                    }
                                }
                            }
                        }
                        let target = target_pt.ok_or_else(|| {
                            format!("line {}: ik requires target position p=x,y,z", al.lineno)
                        })?;
                        ik_keys.push(IkKeyframe {
                            time,
                            effector,
                            target,
                            pole: pole_pt,
                            chain_len,
                            use_tip,
                            interp,
                        });
                    } else if aop == "mw" || aop == "morph" || aop == "shape" {
                        if al.tokens.len() < 4 {
                            return Err(format!(
                                "line {}: mw requires <time|Nf> <morph_name> <weight> [i=...]",
                                al.lineno
                            ));
                        }
                        let time = parse_time(&al.tokens[1], &self.env, al.lineno)?;
                        max_t = max_t.max(time);
                        let target = al.tokens[2]
                            .strip_prefix('@')
                            .unwrap_or(&al.tokens[2])
                            .to_string();
                        let weight = self
                            .env
                            .eval_f32(&al.tokens[3])
                            .map_err(|e| format!("line {}: {e}", al.lineno))?;
                        let mut interp = InterpMode::Linear;
                        for tok in &al.tokens[4..] {
                            if let Some((k, v)) = tok.split_once('=') {
                                if matches!(k.to_ascii_lowercase().as_str(), "i" | "interp" | "ease") {
                                    interp = InterpMode::parse(v).ok_or_else(|| {
                                        format!(
                                            "line {}: unknown interp '{v}' (use step|lin|ease|easein|easeout|cubic)",
                                            al.lineno
                                        )
                                    })?;
                                }
                            }
                        }
                        morph_keys.push(MorphKeyframe {
                            time,
                            target,
                            weight,
                            interp,
                        });
                    } else if aop == "ev" || aop == "event" {
                        if al.tokens.len() < 3 {
                            return Err(format!(
                                "line {}: ev requires <time|Nf> <event_name> [data]",
                                al.lineno
                            ));
                        }
                        let time = parse_time(&al.tokens[1], &self.env, al.lineno)?;
                        max_t = max_t.max(time);
                        let name = al.tokens[2].clone();
                        let data = if al.tokens.len() > 3 {
                            Some(al.tokens[3..].join(" "))
                        } else {
                            None
                        };
                        events.push(AnimEvent { time, name, data });
                    } else {
                        return Err(format!(
                            "line {}: unknown statement '{}' inside anim block (use key, ik, mw, or ev)",
                            al.lineno, al.tokens[0]
                        ));
                    }
                }
                let duration = explicit_dur.unwrap_or_else(|| max_t.max(0.1));
                out.actions.push(AnimAction {
                    name: action_name,
                    duration,
                    fps,
                    looping,
                    keyframes,
                    ik_keys,
                    morph_keys,
                    events,
                });
                i = next_i;
                continue;
            }

            if op == "socket" || op == "sock" {
                if line.tokens.len() < 2 {
                    return Err(format!(
                        "line {lineno}: 'socket' requires <name> <x,y,z> [r=rx,ry,rz] [bone=<bone>] [m=x|y|z|xz]"
                    ));
                }
                let sname = line.tokens[1]
                    .strip_prefix('@')
                    .unwrap_or(&line.tokens[1])
                    .to_string();
                let mut pos_args = Vec::new();
                let mut flag_tokens = Vec::new();
                for tok in &line.tokens[2..] {
                    if is_flag_token(tok) {
                        flag_tokens.push(tok.clone());
                    } else {
                        pos_args.push(tok.clone());
                    }
                }
                let flags = parse_flags(&flag_tokens, &self.env, lineno)?;
                let pos = if let Some(ps) = pos_args.first() {
                    self.parse_vec3(ps, lineno)?
                } else {
                    Vec3::ZERO
                };
                let parent_bone = if let Some(ref b) = flags.bone {
                    if !self.bone_map.contains_key(b) {
                        return Err(format!(
                            "line {lineno}: socket '{sname}' references unknown bone '{b}' (define it inside `skel ... end`)"
                        ));
                    }
                    Some(b.clone())
                } else {
                    None
                };
                emit_mirrored_sockets(
                    &mut out.sockets,
                    &sname,
                    pos,
                    flags.rot,
                    parent_bone,
                    &flags.mirror,
                    self.bone_map,
                );
                i += 1;
                continue;
            }

            if op == "node" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "node")?;
                if line.tokens.len() < 2 {
                    return Err(format!(
                        "line {lineno}: 'node' requires a child node name (e.g. node LeverPivot 0,1,0)"
                    ));
                }
                let node_name = line.tokens[1]
                    .strip_prefix('@')
                    .unwrap_or(&line.tokens[1])
                    .to_string();
                let (_tag, pos, node_mat, flags) = self.parse_grp_header(&line.tokens[2..], lineno)?;
                let child_mat = node_mat.as_deref().or(inherited_mat);
                let mut child_mesh = self.eval_lines(&body, child_mat, overrides, depth + 1)?;
                apply_deformers(&mut child_mesh, &flags);
                let anchor_shift = compute_anchor_shift(
                    &child_mesh,
                    flags.anchor.as_ref().unwrap_or(&Anchor::Origin),
                );
                if anchor_shift.len_sq() > 1e-10 {
                    child_mesh.translate(anchor_shift);
                }

                // Helper to register one ChildNodeMesh (supports nested children, sockets & pure pivot nodes)
                let mut push_node = |n_name: String, n_pos: Vec3, n_rot: Vec3, n_scale: Vec3, local_m: &Mesh| {
                    if local_m.tris.is_empty() && local_m.nodes.is_empty() && local_m.sockets.is_empty() {
                        return;
                    }
                    let xform = Mat4::from_trs(n_pos, n_rot, n_scale);
                    let mut n_bb = Aabb::empty();
                    let local_bb = local_m.compute_bounds();
                    if local_bb.is_valid() {
                        for sx in [local_bb.min.x, local_bb.max.x] {
                            for sy in [local_bb.min.y, local_bb.max.y] {
                                for sz in [local_bb.min.z, local_bb.max.z] {
                                    n_bb.expand(xform.transform_point(Vec3::new(sx, sy, sz)));
                                }
                            }
                        }
                    }
                    if n_bb.is_valid() {
                        out.part_bounds
                            .entry(n_name.clone())
                            .and_modify(|e| e.expand_aabb(&n_bb))
                            .or_insert(n_bb);
                    }
                    for (sub_id, sub_bb) in &local_m.part_bounds {
                        let mut xbb = Aabb::empty();
                        for sx in [sub_bb.min.x, sub_bb.max.x] {
                            for sy in [sub_bb.min.y, sub_bb.max.y] {
                                for sz in [sub_bb.min.z, sub_bb.max.z] {
                                    xbb.expand(xform.transform_point(Vec3::new(sx, sy, sz)));
                                }
                            }
                        }
                        out.part_bounds
                            .entry(sub_id.clone())
                            .and_modify(|e| e.expand_aabb(&xbb))
                            .or_insert(xbb);
                    }
                    // Propagate any nested colliders transformed into root space
                    for col in &local_m.colliders {
                        let mut cm = Mesh::new();
                        let src_c = Mesh {
                            tris: col.tris.clone(),
                            ..Mesh::default()
                        };
                        cm.append_transformed(&src_c, xform, None);
                        if !cm.tris.is_empty() {
                            out.colliders.push(ColliderMesh {
                                name: col.name.clone(),
                                tris: cm.tris,
                            });
                        }
                    }
                    out.nodes.push(ChildNodeMesh {
                        name: n_name,
                        translation: n_pos,
                        rotation_deg: n_rot,
                        scale: n_scale,
                        tris: local_m.tris.clone(),
                        children: local_m.nodes.clone(),
                        sockets: local_m.sockets.clone(),
                    });
                };

                push_node(node_name.clone(), pos, flags.rot, flags.scale, &child_mesh);
                // If mirror flags are set on a node, emit mirrored sibling nodes (`<name>_m<axes>`)
                let m_count = 1usize << flags.mirror.len();
                for mask in 1..m_count {
                    let mut m_pos = pos;
                    let mut m_scale = Vec3::ONE;
                    let mut suffix = String::new();
                    let (mut fx, mut fy, mut fz) = (false, false, false);
                    for (bit, &axis) in flags.mirror.iter().enumerate() {
                        if (mask & (1 << bit)) != 0 {
                            suffix.push(axis);
                            match axis {
                                'x' => { m_pos.x = -m_pos.x; m_scale.x = -1.0; fx = true; }
                                'y' => { m_pos.y = -m_pos.y; m_scale.y = -1.0; fy = true; }
                                _ => { m_pos.z = -m_pos.z; m_scale.z = -1.0; fz = true; }
                            }
                        }
                    }
                    let mut mirrored = Mesh::new();
                    let local_mat = Mat4::scale(m_scale).mul(Mat4::from_trs(Vec3::ZERO, flags.rot, flags.scale));
                    mirrored.append_transformed(&child_mesh, local_mat, None);
                    // Cleanly rename & orient mirrored sockets inside mirrored child nodes
                    mirrored.sockets.clear();
                    for s in &child_mesh.sockets {
                        let mp = local_mat.transform_point(s.position);
                        let mr = mirror_euler_xyz(s.rotation_deg, m_scale);
                        mirrored.sockets.push(Socket {
                            name: mirror_socket_name(&s.name, fx, fy, fz),
                            position: mp,
                            rotation_deg: mr,
                            bone: s.bone.clone(),
                            world_axes: None,
                        });
                    }
                    push_node(format!("{node_name}_m{suffix}"), m_pos, Vec3::ZERO, Vec3::ONE, &mirrored);
                }

                i = next_i;
                continue;
            }

            if op == "col" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "col")?;
                if line.tokens.len() < 2 {
                    return Err(format!("line {lineno}: 'col' requires a collider node name (e.g. hull-convcolonly or UBX_model_01)"));
                }
                let col_name = line.tokens[1].strip_prefix('@').unwrap_or(&line.tokens[1]).to_string();
                let (_tag, pos, _mat, flags) = self.parse_grp_header(&line.tokens[2..], lineno)?;
                let mut child_mesh = self.eval_lines(&body, Some("cell:0,0"), overrides, depth + 1)?;
                apply_deformers(&mut child_mesh, &flags);
                let anchor_shift = compute_anchor_shift(
                    &child_mesh,
                    flags.anchor.as_ref().unwrap_or(&Anchor::Origin),
                );
                if anchor_shift.len_sq() > 1e-10 {
                    child_mesh.translate(anchor_shift);
                }
                let mut placed = Mesh::new();
                emit_instanced(&mut placed, &child_mesh, pos, &flags, None, self.bones, self.bone_map, lineno)?;
                if !placed.tris.is_empty() {
                    out.colliders.push(ColliderMesh {
                        name: col_name,
                        tris: placed.tris,
                    });
                }
                i = next_i;
                continue;
            }

            if op == "hull" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "hull")?;
                let (tag, pos, grp_mat, flags) =
                    self.parse_grp_header(&line.tokens[1..], lineno)?;
                let mat_str = grp_mat.as_deref().or(inherited_mat).unwrap_or("cell:0,0");
                let (hull_mat, tex_binding) = self.resolve_any_mat(mat_str, overrides, lineno)?;
                let bev = self.opt_f32(&flags, "bev", 0.0, lineno)?;
                let mut child_mesh =
                    self.eval_hull_block(&body, hull_mat, bev, overrides, depth + 1, lineno)?;
                if let Some((tid, band_opt)) = tex_binding {
                    for t in &mut child_mesh.tris {
                        t.tex_id = Some(tid);
                    }
                    if !matches!(flags.box_uv, Some(BoxUvSpec { space: BoxUvSpace::World, .. })) {
                        if let Some(bspec) = flags.box_uv {
                            apply_box_uvs_slice(&mut child_mesh.tris, self.textures, Some(tid), bspec, &flags, &self.env, lineno)?;
                        } else {
                            self.apply_tex_uvs(&mut child_mesh, "hull", tid, band_opt, &flags, lineno)?;
                        }
                    }
                }
                apply_grad_to_mesh(&mut child_mesh, self.palette, flags.grad, true);
                let emit_start = out.tris.len();
                finalize_and_emit(
                    &mut out,
                    child_mesh,
                    pos,
                    Anchor::Origin,
                    &flags,
                    tag.as_deref(),
                    self.bones,
                    self.bone_map,
                    lineno,
                )?;
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::World {
                        let def_tid = tex_binding.map(|(tid, _)| tid);
                        apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, def_tid, bspec, &flags, &self.env, lineno)?;
                    }
                }
                self.part_count += 1;
                i = next_i;
                continue;
            }

            if op == "skin" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "skin")?;
                let (tag, pos, grp_mat, flags) =
                    self.parse_grp_header(&line.tokens[1..], lineno)?;
                let mat_str = grp_mat.as_deref().or(inherited_mat).ok_or_else(|| {
                    format!("line {lineno}: 'skin' requires a material swatch name")
                })?;
                let (base_mat, tex_binding) = self.resolve_any_mat(mat_str, overrides, lineno)?;
                let mut fc = FaceMats::default();
                for (fk, mv) in &flags.face_colors {
                    fc.map.insert(fk.clone(), self.resolve_mat_name(mv, overrides, lineno)?);
                }
                let mut child_mesh = self.eval_skin_block(&body, base_mat, &fc, &flags, overrides, lineno)?;
                if let Some((tid, band_opt)) = tex_binding {
                    for t in &mut child_mesh.tris {
                        t.tex_id = Some(tid);
                    }
                    if !matches!(flags.box_uv, Some(BoxUvSpec { space: BoxUvSpace::World, .. })) {
                        if let Some(bspec) = flags.box_uv {
                            apply_box_uvs_slice(&mut child_mesh.tris, self.textures, Some(tid), bspec, &flags, &self.env, lineno)?;
                        } else {
                            self.apply_tex_uvs(&mut child_mesh, "skin", tid, band_opt, &flags, lineno)?;
                        }
                    }
                }
                apply_grad_to_mesh(&mut child_mesh, self.palette, flags.grad, true);
                let emit_start = out.tris.len();
                finalize_and_emit(
                    &mut out,
                    child_mesh,
                    pos,
                    Anchor::Origin,
                    &flags,
                    tag.as_deref(),
                    self.bones,
                    self.bone_map,
                    lineno,
                )?;
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::World {
                        let def_tid = tex_binding.map(|(tid, _)| tid);
                        apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, def_tid, bspec, &flags, &self.env, lineno)?;
                    }
                }
                self.part_count += 1;
                i = next_i;
                continue;
            }

            if op == "csg" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "csg")?;
                let (tag, pos, grp_mat, flags) =
                    self.parse_grp_header(&line.tokens[1..], lineno)?;
                let child_mat = grp_mat.as_deref().or(inherited_mat);
                let hdr_tex = child_mat.and_then(|m| self.resolve_tex_or_band(m, overrides));
                let simplify = self.opt_bool(&flags, "simplify", true);
                let weld = self
                    .opt_f32(&flags, "weld", 1e-4, lineno)?
                    .clamp(1e-6, 1e-2);
                let mut child_mesh =
                    self.eval_csg_block(&body, child_mat, overrides, depth + 1, simplify, weld)?;
                let has_tex = child_mesh.tris.iter().any(|t| t.tex_id.is_some());
                if has_tex {
                    if let Some(bspec) = flags.box_uv {
                        if bspec.space == BoxUvSpace::Local {
                            apply_box_uvs_slice(&mut child_mesh.tris, self.textures, None, bspec, &flags, &self.env, lineno)?;
                        }
                    } else {
                        // CSG BSP splits flatten per-vertex UVs, so automatically apply clean box UV projection to textured CSG faces!
                        let auto_box = BoxUvSpec { space: BoxUvSpace::World, scale: Vec2::new(1.0, 1.0) };
                        apply_box_uvs_slice(&mut child_mesh.tris, self.textures, None, auto_box, &flags, &self.env, lineno)?;
                    }
                }
                apply_grad_to_mesh(&mut child_mesh, self.palette, flags.grad, true);
                let emit_start = out.tris.len();
                finalize_and_emit(
                    &mut out,
                    child_mesh,
                    pos,
                    Anchor::Origin,
                    &flags,
                    tag.as_deref(),
                    self.bones,
                    self.bone_map,
                    lineno,
                )?;
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::World {
                        let def_tid = hdr_tex.map(|(tid, _)| tid);
                        apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, def_tid, bspec, &flags, &self.env, lineno)?;
                    }
                }
                self.part_count += 1;
                i = next_i;
                continue;
            }

            if op == "sdf" || op == "meta" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, &op)?;
                let (tag, pos, grp_mat, mut flags) =
                    self.parse_grp_header(&line.tokens[1..], lineno)?;
                let child_mat = grp_mat.as_deref().or(inherited_mat);
                let res = flags
                    .extras
                    .get("res")
                    .map(|v| self.env.eval_f32(v))
                    .transpose()
                    .map_err(|e| format!("line {lineno}: {e}"))?
                    .map(|v| v.round().clamp(8.0, 96.0) as usize)
                    .unwrap_or(28);
                // Default smooth normals = true for SDF blocks unless explicitly `sm=0`
                let explicit_flat = line.tokens[1..]
                    .iter()
                    .any(|t| matches!(t.to_ascii_lowercase().as_str(), "sm=0" | "sm=false" | "smooth=0"));
                let smooth = !explicit_flat;
                let mut child_mesh = self.eval_sdf_block(&body, child_mat, overrides, res, smooth)?;
                if smooth && !flags.mirror.is_empty() {
                    flags.smooth = true;
                }
                apply_grad_to_mesh(&mut child_mesh, self.palette, flags.grad, true);
                let emit_start = out.tris.len();
                finalize_and_emit(
                    &mut out,
                    child_mesh,
                    pos,
                    Anchor::Origin,
                    &flags,
                    tag.as_deref(),
                    self.bones,
                    self.bone_map,
                    lineno,
                )?;
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::World {
                        apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, None, bspec, &flags, &self.env, lineno)?;
                    }
                }
                self.part_count += 1;
                i = next_i;
                continue;
            }

            if op == "lattice" || op == "ffd" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, &op)?;
                let (tag, pos, grp_mat, flags) =
                    self.parse_grp_header(&line.tokens[1..], lineno)?;
                let child_mat = grp_mat.as_deref().or(inherited_mat);
                let res = match flags.extras.get("res") {
                    Some(s) => {
                        let v = self.parse_f32_list(s, lineno)?;
                        match v.as_slice() {
                            [u] => {
                                let n = u.round().clamp(2.0, 16.0) as usize;
                                [n, n, n]
                            }
                            [a, b, c] => [
                                a.round().clamp(2.0, 16.0) as usize,
                                b.round().clamp(2.0, 16.0) as usize,
                                c.round().clamp(2.0, 16.0) as usize,
                            ],
                            _ => return Err(format!("line {lineno}: lattice res expects N or nu,nv,nw")),
                        }
                    }
                    None => [3, 3, 3],
                };
                let interp = match flags.extras.get("interp") {
                    Some(s) => LatticeInterp::parse(s).map_err(|e| format!("line {lineno}: {e}"))?,
                    None => LatticeInterp::BSpline,
                };
                let pad = self.opt_f32(&flags, "pad", 0.0, lineno)?.max(0.0);

                // Separate control-point edits (`move`, `scale`, `rot`, `align`) from child geometry lines
                let mut edits: Vec<LatticeEdit> = Vec::new();
                let mut geom_lines: Vec<RawLine> = Vec::new();
                let mut bidx = 0usize;
                while bidx < body.len() {
                    let bl = &body[bidx];
                    let blno = bl.lineno;
                    let bop = bl.tokens[0].to_ascii_lowercase();
                    if matches!(bop.as_str(), "move" | "shift" | "scale" | "rot" | "rotate" | "align" | "flatten") {
                        if bl.tokens.len() < 3 {
                            return Err(format!(
                                "line {blno}: lattice '{bop}' requires <[u,v,w]> <args>"
                            ));
                        }
                        let sel = parse_lattice_sel(&bl.tokens[1])
                            .map_err(|e| format!("line {blno}: {e}"))?;
                        let mut pivot = LatticePivot::Center;
                        for tok in &bl.tokens[3..] {
                            if let Some((k, v)) = tok.split_once('=') {
                                if matches!(k.to_ascii_lowercase().as_str(), "pivot" | "p" | "at") {
                                    pivot = match v.to_ascii_lowercase().as_str() {
                                        "center" | "c" => LatticePivot::Center,
                                        "origin" | "o" => LatticePivot::Origin,
                                        _ => LatticePivot::Point(self.parse_vec3(v, blno)?),
                                    };
                                }
                            }
                        }
                        match bop.as_str() {
                            "move" | "shift" => {
                                let delta = self.parse_vec3(&bl.tokens[2], blno)?;
                                edits.push(LatticeEdit::Move { sel, delta });
                            }
                            "scale" => {
                                let factor = self.parse_vec3_or_scalar(&bl.tokens[2], blno)?;
                                edits.push(LatticeEdit::Scale { sel, factor, pivot });
                            }
                            "rot" | "rotate" => {
                                let rot_deg = self.parse_vec3(&bl.tokens[2], blno)?;
                                edits.push(LatticeEdit::Rotate { sel, rot_deg, pivot });
                            }
                            "align" | "flatten" => {
                                let (ax_s, val_s) = bl.tokens[2].split_once('=').ok_or_else(|| {
                                    format!("line {blno}: lattice align expects x=V | y=V | z=V")
                                })?;
                                let axis = ax_s.trim().chars().next().unwrap_or('y').to_ascii_lowercase();
                                let value = self.env.eval_f32(val_s.trim()).map_err(|e| format!("line {blno}: {e}"))?;
                                edits.push(LatticeEdit::Align { sel, axis, value });
                            }
                            _ => {}
                        }
                        bidx += 1;
                    } else if bop.starts_with('$') && geom_lines.is_empty() {
                        parse_var_line(&bl.tokens, &mut self.env, blno)?;
                        bidx += 1;
                    } else {
                        geom_lines.push(bl.clone());
                        bidx += 1;
                    }
                }

                if let Some(target_spec) = flags.extras.get("target") {
                    // Target mode: deform already-emitted triangles in `out` matching `target=@tag[,@tag2]|all`
                    let target_all = target_spec.eq_ignore_ascii_case("all") || target_spec == "*";
                    let tag_ids: Option<Vec<u16>> = if target_all {
                        None
                    } else {
                        let mut ids = Vec::new();
                        for part in target_spec.split(',') {
                            let name = part.trim().strip_prefix('@').unwrap_or(part.trim());
                            if let Some(pos_id) = out
                                .tag_names
                                .iter()
                                .position(|n| n.eq_ignore_ascii_case(name))
                            {
                                ids.push(pos_id as u16);
                            }
                        }
                        Some(ids)
                    };
                    let mut bb = Aabb::empty();
                    for t in &out.tris {
                        let matched = match &tag_ids {
                            None => true,
                            Some(ids) => t.part_tag.map(|id| ids.contains(&id)).unwrap_or(false),
                        };
                        if matched {
                            bb.expand(t.a);
                            bb.expand(t.b);
                            bb.expand(t.c);
                        }
                    }
                    if bb.is_valid() {
                        let mut lat = Lattice::from_aabb(res, interp, bb, pad)
                            .map_err(|e| format!("line {lineno}: {e}"))?;
                        lat.apply_edits(&edits)
                            .map_err(|e| format!("line {lineno}: {e}"))?;
                        lat.deform_mesh(&mut out, tag_ids.as_deref(), flags.smooth);
                        out.lattices.push(LatticeCage {
                            res: lat.res,
                            points: lat.deformed_points,
                        });
                    }
                } else {
                    // Wrapper mode: evaluate nested geometry, fit lattice bounds, deform, and emit
                    let mut child_mesh = self.eval_lines(&geom_lines, child_mat, overrides, depth + 1)?;
                    if let Some(divs_s) = flags.extras.get("divs") {
                        let dv = self.parse_f32_list(divs_s, lineno)?;
                        let bb0 = child_mesh.compute_bounds();
                        if bb0.is_valid() {
                            let (dx, dy, dz) = match dv.as_slice() {
                                [n] => {
                                    let k = n.round().clamp(1.0, 24.0) as usize;
                                    (k, k, k)
                                }
                                [a, b, c] => (
                                    a.round().clamp(1.0, 24.0) as usize,
                                    b.round().clamp(1.0, 24.0) as usize,
                                    c.round().clamp(1.0, 24.0) as usize,
                                ),
                                _ => (1, 1, 1),
                            };
                            if dx > 1 { child_mesh.subdivide_along_axis(0, bb0.min.x, bb0.max.x, dx); }
                            if dy > 1 { child_mesh.subdivide_along_axis(1, bb0.min.y, bb0.max.y, dy); }
                            if dz > 1 { child_mesh.subdivide_along_axis(2, bb0.min.z, bb0.max.z, dz); }
                        }
                    }
                    let bb = child_mesh.compute_bounds();
                    if bb.is_valid() {
                        let mut lat = Lattice::from_aabb(res, interp, bb, pad)
                            .map_err(|e| format!("line {lineno}: {e}"))?;
                        lat.apply_edits(&edits)
                            .map_err(|e| format!("line {lineno}: {e}"))?;
                        lat.deform_mesh(&mut child_mesh, None, flags.smooth);
                        child_mesh.lattices.push(LatticeCage {
                            res: lat.res,
                            points: lat.deformed_points,
                        });
                    }
                    if let Some(gspec) = flags.grad {
                        apply_grad_to_mesh(&mut child_mesh, self.palette, Some(gspec), false);
                    }
                    let emit_start = out.tris.len();
                    finalize_and_emit(
                        &mut out,
                        child_mesh,
                        pos,
                        Anchor::Origin,
                        &flags,
                        tag.as_deref(),
                        self.bones,
                        self.bone_map,
                        lineno,
                    )?;
                    if let Some(bspec) = flags.box_uv {
                        if bspec.space == BoxUvSpace::World {
                            apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, None, bspec, &flags, &self.env, lineno)?;
                        }
                    }
                }
                i = next_i;
                continue;
            }

            if op == "grp" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "grp")?;
                let (tag, pos, grp_mat, flags) =
                    self.parse_grp_header(&line.tokens[1..], lineno)?;
                let child_mat = grp_mat.as_deref().or(inherited_mat);
                let hdr_tex = child_mat.and_then(|m| self.resolve_tex_or_band(m, overrides));
                let mut child_mesh = self.eval_lines(&body, child_mat, overrides, depth + 1)?;
                if let Some(gspec) = flags.grad {
                    apply_grad_to_mesh(&mut child_mesh, self.palette, Some(gspec), false);
                }
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::Local {
                        let def_tid = hdr_tex.map(|(tid, _)| tid);
                        apply_box_uvs_slice(&mut child_mesh.tris, self.textures, def_tid, bspec, &flags, &self.env, lineno)?;
                    }
                }
                let emit_start = out.tris.len();
                finalize_and_emit(
                    &mut out,
                    child_mesh,
                    pos,
                    Anchor::Origin,
                    &flags,
                    tag.as_deref(),
                    self.bones,
                    self.bone_map,
                    lineno,
                )?;
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::World {
                        let def_tid = hdr_tex.map(|(tid, _)| tid);
                        apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, def_tid, bspec, &flags, &self.env, lineno)?;
                    }
                }
                i = next_i;
                continue;
            }

            if op == "use" {
                let (tag, def_name, pos, flags, param_args) =
                    self.parse_use_line(&line.tokens[1..], lineno)?;
                let def_tmpl = self.defs.get(&def_name).ok_or_else(|| {
                    format!("line {lineno}: unknown def template '{def_name}'")
                })?;
                let mut merged_ov = overrides.clone();
                for (k, v) in &flags.color_overrides {
                    merged_ov.insert(k.clone(), v.clone());
                }
                let saved_env = self.env.clone();
                let mut str_subs: HashMap<String, String> = HashMap::new();
                for (pname, def_default) in &def_tmpl.params {
                    let raw_val = param_args
                        .get(pname)
                        .or_else(|| flags.extras.get(pname))
                        .or(def_default.as_ref())
                        .ok_or_else(|| {
                            format!(
                                "line {lineno}: use '{def_name}' missing required parameter '{pname}'"
                            )
                        })?;
                    if let Ok(num) = saved_env.eval_f32(raw_val) {
                        self.env.set(pname, num as f64);
                    } else {
                        str_subs.insert(pname.clone(), raw_val.clone());
                    }
                }
                // Also accept extra explicit `$k=v` params passed on `use` even if undeclared
                for (k, v) in &param_args {
                    if !def_tmpl.params.iter().any(|(p, _)| p == k) {
                        if let Ok(num) = saved_env.eval_f32(v) {
                            self.env.set(k, num as f64);
                        } else {
                            str_subs.insert(k.clone(), v.clone());
                        }
                    }
                }
                let sub_body: Vec<RawLine>;
                let body_ref: &[RawLine] = if str_subs.is_empty() {
                    &def_tmpl.body
                } else {
                    sub_body = substitute_def_tokens(&def_tmpl.body, &str_subs);
                    &sub_body
                };
                let eval_res = self.eval_lines(body_ref, inherited_mat, &merged_ov, depth + 1);
                self.env = saved_env;
                let mut child_mesh = eval_res?;
                if let Some(gspec) = flags.grad {
                    apply_grad_to_mesh(&mut child_mesh, self.palette, Some(gspec), false);
                }
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::Local {
                        apply_box_uvs_slice(&mut child_mesh.tris, self.textures, None, bspec, &flags, &self.env, lineno)?;
                    }
                }
                let emit_start = out.tris.len();
                finalize_and_emit(
                    &mut out,
                    child_mesh,
                    pos,
                    Anchor::Origin,
                    &flags,
                    tag.as_deref(),
                    self.bones,
                    self.bone_map,
                    lineno,
                )?;
                if let Some(bspec) = flags.box_uv {
                    if bspec.space == BoxUvSpace::World {
                        apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, None, bspec, &flags, &self.env, lineno)?;
                    }
                }
                i += 1;
                continue;
            }

            if op == "decal" || op == "svg" {
                self.eval_decal(&mut out, &line.tokens[1..], lineno)?;
                self.part_count += 1;
                i += 1;
                continue;
            }

            if is_pri_block_start(lines, i) {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "pri")?;
                let mut holes: Vec<PrismHole> = Vec::new();
                for hl in &body {
                    let hop = hl.tokens[0].to_ascii_lowercase();
                    if hop.starts_with('$') {
                        parse_var_line(&hl.tokens, &mut self.env, hl.lineno)?;
                        continue;
                    }
                    if hop != "hole" {
                        return Err(format!(
                            "line {}: unknown statement '{}' inside pri block (use hole)",
                            hl.lineno, hl.tokens[0]
                        ));
                    }
                    let mut hpos = Vec::new();
                    let mut hflag_toks = Vec::new();
                    for tok in &hl.tokens[1..] {
                        if is_flag_token(tok) {
                            hflag_toks.push(tok.clone());
                        } else {
                            hpos.push(tok.clone());
                        }
                    }
                    let hflags = parse_flags(&hflag_toks, &self.env, hl.lineno)?;
                    let (h_mat, pts_tok) = match hpos.as_slice() {
                        [p] => (None, p.as_str()),
                        [m_tok, p] => (
                            Some(self.resolve_mat_name(m_tok, overrides, hl.lineno)?),
                            p.as_str(),
                        ),
                        _ => {
                            return Err(format!(
                                "line {}: hole requires [mat] <x0:y0,x1:y1,...> [curve=...] [sub=...]",
                                hl.lineno
                            ));
                        }
                    };
                    let (raw_hpts, hpins) = self.parse_vec2_pairs_pinned(pts_tok, hl.lineno)?;
                    let hcurve = self.opt_curve(&hflags, hl.lineno)?;
                    let hsub = self.opt_u32(&hflags, "sub", 4, hl.lineno)? as usize;
                    let hpts = eval_curve_2d(&raw_hpts, &hpins, hcurve, hsub, true);
                    holes.push(PrismHole { pts: hpts, mat: h_mat });
                }
                self.eval_primitive_with_holes(
                    &mut out,
                    &op,
                    &line.tokens[1..],
                    inherited_mat,
                    overrides,
                    &holes,
                    lineno,
                )?;
                self.part_count += 1;
                i = next_i;
                continue;
            }

            // Primitive statement
            self.eval_primitive(&mut out, &op, &line.tokens[1..], inherited_mat, overrides, lineno)?;
            self.part_count += 1;
            i += 1;
        }
        Ok(out)
    }

    fn eval_hull_block(
        &mut self,
        lines: &[RawLine],
        hull_mat: ResolvedMat,
        bevel: f32,
        overrides: &HashMap<String, String>,
        depth: usize,
        _lineno: usize,
    ) -> Result<Mesh, String> {
        let mut pts: Vec<Vec3> = Vec::new();
        let mut sub_lines: Vec<RawLine> = Vec::new();
        let mut i = 0usize;
        while i < lines.len() {
            let line = &lines[i];
            let lno = line.lineno;
            let op0 = line.tokens[0].to_ascii_lowercase();
            if op0.starts_with('$') {
                parse_var_line(&line.tokens, &mut self.env, lno)?;
                i += 1;
                continue;
            }
            if op0 == "pt" || op0 == "point" {
                if line.tokens.len() < 2 {
                    return Err(format!("line {lno}: pt requires <x,y,z> [m=x|y|z|xz]"));
                }
                let p = self.parse_vec3(&line.tokens[1], lno)?;
                let mut flag_toks = Vec::new();
                for tok in &line.tokens[2..] {
                    if is_flag_token(tok) {
                        flag_toks.push(tok.clone());
                    }
                }
                let f = parse_flags(&flag_toks, &self.env, lno)?;
                let mut ms_list = vec![Vec3::ONE];
                for &ax in &f.mirror {
                    let cur = ms_list.len();
                    for j in 0..cur {
                        let mut s = ms_list[j];
                        match ax {
                            'x' => s.x = -s.x,
                            'y' => s.y = -s.y,
                            'z' => s.z = -s.z,
                            _ => {}
                        }
                        ms_list.push(s);
                    }
                }
                for ms in ms_list {
                    pts.push(Vec3::new(p.x * ms.x, p.y * ms.y, p.z * ms.z));
                }
                i += 1;
                continue;
            }
            if op0 == "pts" || op0 == "points" {
                if line.tokens.len() < 2 {
                    return Err(format!("line {lno}: pts requires <x0:y0:z0,...> [m=x|y|z|xz]"));
                }
                let (plist, _) = self.parse_vec3_list_pinned(&line.tokens[1], lno)?;
                let mut flag_toks = Vec::new();
                for tok in &line.tokens[2..] {
                    if is_flag_token(tok) {
                        flag_toks.push(tok.clone());
                    }
                }
                let f = parse_flags(&flag_toks, &self.env, lno)?;
                let mut ms_list = vec![Vec3::ONE];
                for &ax in &f.mirror {
                    let cur = ms_list.len();
                    for j in 0..cur {
                        let mut s = ms_list[j];
                        match ax {
                            'x' => s.x = -s.x,
                            'y' => s.y = -s.y,
                            'z' => s.z = -s.z,
                            _ => {}
                        }
                        ms_list.push(s);
                    }
                }
                for p in plist {
                    for ms in &ms_list {
                        pts.push(Vec3::new(p.x * ms.x, p.y * ms.y, p.z * ms.z));
                    }
                }
                i += 1;
                continue;
            }
            sub_lines.push(line.clone());
            i += 1;
        }
        if !sub_lines.is_empty() {
            let child = self.eval_lines(&sub_lines, Some("cell:0,0"), overrides, depth + 1)?;
            for t in &child.tris {
                pts.push(t.a);
                pts.push(t.b);
                pts.push(t.c);
            }
        }
        Ok(build_convex_hull(&pts, bevel, hull_mat))
    }

    fn eval_skin_block(
        &mut self,
        lines: &[RawLine],
        base_mat: ResolvedMat,
        fc: &FaceMats,
        flags: &CommonFlags,
        overrides: &HashMap<String, String>,
        lineno: usize,
    ) -> Result<Mesh, String> {
        let mut rings: Vec<Vec<Vec3>> = Vec::new();
        let mut ring_pins: Vec<Vec<bool>> = Vec::new();
        let mut explicit_pinned_pts: Vec<Vec3> = Vec::new();
        let mut bands: Vec<SkinBand> = Vec::new();

        for line in lines {
            let lno = line.lineno;
            let op0 = line.tokens[0].to_ascii_lowercase();
            if op0.starts_with('$') {
                parse_var_line(&line.tokens, &mut self.env, lno)?;
                continue;
            }
            if op0 == "ring" || op0 == "sec" || op0 == "section" {
                let mut axis_plane: Option<(char, f32)> = None;
                let mut pts_tok: Option<&str> = None;
                let mut rflag_toks = Vec::new();
                let mut ti = 1usize;
                while ti < line.tokens.len() {
                    let tok = &line.tokens[ti];
                    if let Some((k, v)) = tok.split_once('=') {
                        match k.to_ascii_lowercase().as_str() {
                            "x" | "y" | "z" => {
                                let ax = k.chars().next().unwrap().to_ascii_lowercase();
                                let val_str = if v.is_empty() && ti + 1 < line.tokens.len() {
                                    ti += 1;
                                    line.tokens[ti].as_str()
                                } else {
                                    v
                                };
                                let val = self.env.eval_f32(val_str).map_err(|e| format!("line {lno}: {e}"))?;
                                axis_plane = Some((ax, val));
                            }
                            _ => rflag_toks.push(tok.clone()),
                        }
                    } else if pts_tok.is_none() {
                        pts_tok = Some(tok.as_str());
                    }
                    ti += 1;
                }
                let rflags = parse_flags(&rflag_toks, &self.env, lno)?;
                let pstr = pts_tok.ok_or_else(|| {
                    format!("line {lno}: ring requires <x0:y0,...> (with z=/y=/x=) or <x0:y0:z0,...>")
                })?;
                let rcurve = self.opt_curve(&rflags, lno)?;
                let rsub = self.opt_u32(&rflags, "sub", 4, lno)? as usize;
                let (rpts, rpins): (Vec<Vec3>, Vec<bool>) = if let Some((ax, val)) = axis_plane {
                    let (p2_raw, pins_raw) = self.parse_vec2_pairs_pinned(pstr, lno)?;
                    let to_v3 = |p: Vec2| match ax {
                        'x' => Vec3::new(val, p.x, p.y),
                        'y' => Vec3::new(p.x, val, p.y),
                        _ => Vec3::new(p.x, p.y, val),
                    };
                    for (&p, &is_pin) in p2_raw.iter().zip(pins_raw.iter()) {
                        if is_pin {
                            explicit_pinned_pts.push(to_v3(p));
                        }
                    }
                    let p2 = eval_curve_2d(&p2_raw, &pins_raw, rcurve, rsub, false);
                    let rpts: Vec<Vec3> = p2.into_iter().map(to_v3).collect();
                    let rpins = if rpts.len() == pins_raw.len() {
                        pins_raw
                    } else {
                        vec![false; rpts.len()]
                    };
                    (rpts, rpins)
                } else {
                    let (p3_raw, pins_raw) = self.parse_vec3_list_pinned(pstr, lno)?;
                    for (&p, &is_pin) in p3_raw.iter().zip(pins_raw.iter()) {
                        if is_pin {
                            explicit_pinned_pts.push(p);
                        }
                    }
                    let rpts = eval_curve_3d(&p3_raw, &pins_raw, rcurve, rsub, false);
                    let rpins = if rpts.len() == pins_raw.len() {
                        pins_raw
                    } else {
                        vec![false; rpts.len()]
                    };
                    (rpts, rpins)
                };
                if rpts.len() < 2 {
                    return Err(format!("line {lno}: ring must contain at least 2 points"));
                }
                rings.push(rpts);
                ring_pins.push(rpins);
            } else if op0 == "band" || op0 == "strip" {
                // band [s=r0..r1] <i0..i1|i> <mat>
                let mut pos_toks = Vec::new();
                let mut ring_range: (Option<usize>, Option<usize>) = (None, None);
                for tok in &line.tokens[1..] {
                    if let Some((k, v)) = tok.split_once('=') {
                        if matches!(k.to_ascii_lowercase().as_str(), "s" | "r" | "rings" | "stations") {
                            let (rs, re) = parse_index_range(v, lno)?;
                            ring_range = (Some(rs), Some(re));
                        }
                    } else {
                        pos_toks.push(tok.as_str());
                    }
                }
                if pos_toks.len() < 2 {
                    return Err(format!("line {lno}: band requires <i0..i1> <mat>"));
                }
                let (s0, s1) = parse_index_range(pos_toks[0], lno)?;
                let bmat = self.resolve_mat_name(pos_toks[1], overrides, lno)?;
                bands.push(SkinBand {
                    strip_start: s0,
                    strip_end: s1,
                    ring_start: ring_range.0,
                    ring_end: ring_range.1,
                    mat: bmat,
                });
            } else {
                return Err(format!(
                    "line {lno}: unknown statement '{}' inside skin block (use ring or band)",
                    line.tokens[0]
                ));
            }
        }

        if rings.len() < 2 {
            return Err(format!("line {lineno}: skin requires at least 2 ring stations"));
        }

        // Auto-detect half-body m=x profile (all rings start & end on X ~= 0)
        let is_half_x = flags.mirror.contains(&'x')
            && rings.iter().all(|r| r[0].x.abs() < 1e-3 && r.last().unwrap().x.abs() < 1e-3);
        let closed_ring = match flags.extras.get("closed").map(|s| s.as_str()) {
            Some("1") | Some("true") | Some("yes") => true,
            Some("0") | Some("false") | Some("no") => false,
            _ => !is_half_x,
        };
        let capped = self.opt_bool(flags, "cap", true);

        // Optional longitudinal spline interpolation across stations (`curve=catmull|chaikin|bezier`)
        let curve = self.opt_curve(flags, lineno)?;
        let sub = self.opt_u32(flags, "sub", 4, lineno)? as usize;
        if curve != CurveMode::None && rings.len() >= 3 && sub > 1 {
            let target_n = rings.iter().map(|r| r.len()).max().unwrap_or(0);
            let resampled: Vec<Vec<Vec3>> = rings
                .iter()
                .map(|r| {
                    if r.len() == target_n {
                        r.clone()
                    } else {
                        // uniform resample
                        let mut out = Vec::with_capacity(target_n);
                        for k in 0..target_n {
                            let u = k as f32 / (target_n - 1).max(1) as f32 * (r.len() - 1) as f32;
                            let idx = (u.floor() as usize).min(r.len() - 2);
                            let f = u - idx as f32;
                            out.push(r[idx].lerp(r[idx + 1], f));
                        }
                        out
                    }
                })
                .collect();
            let mut tracks: Vec<Vec<Vec3>> = Vec::with_capacity(target_n);
            for k in 0..target_n {
                let col: Vec<Vec3> = resampled.iter().map(|r| r[k]).collect();
                let col_pins: Vec<bool> = ring_pins
                    .iter()
                    .map(|rp| if rp.len() == target_n { rp[k] } else { false })
                    .collect();
                tracks.push(eval_curve_3d(&col, &col_pins, curve, sub, false));
            }
            let new_rn = tracks[0].len();
            let mut new_rings = Vec::with_capacity(new_rn);
            for ri in 0..new_rn {
                let mut ring = Vec::with_capacity(target_n);
                for tr in &tracks {
                    ring.push(tr[ri]);
                }
                new_rings.push(ring);
            }
            // Scale any station-scoped band indices proportionally
            if !bands.is_empty() && new_rn != rings.len() {
                let old_segs = (rings.len() - 1).max(1);
                let new_segs = (new_rn - 1).max(1);
                for b in &mut bands {
                    if let Some(rs) = b.ring_start {
                        b.ring_start = Some(rs * new_segs / old_segs);
                    }
                    if let Some(re) = b.ring_end {
                        b.ring_end = Some((re * new_segs + old_segs - 1) / old_segs);
                    }
                }
            }
            rings = new_rings;
        }

        let mut mesh = build_skin(&rings, closed_ring, is_half_x, capped, &bands, base_mat, fc);
        mesh.pinned_verts = explicit_pinned_pts;
        Ok(mesh)
    }

    /// Parse `sweep` path stations: `[!]x:y:z[/sx[:sy]][/tw],...`
    fn parse_sweep_path_pinned(
        &self,
        s: &str,
        lineno: usize,
    ) -> Result<(Vec<CurveStation>, Vec<bool>), String> {
        let mut out = Vec::new();
        let mut pins = Vec::new();
        for (idx, item) in split_top_level(s, ',').into_iter().enumerate() {
            let trimmed = item.trim();
            let (pinned, clean) = match trimmed.strip_prefix('!') {
                Some(rest) => (true, rest),
                None => (false, trimmed),
            };
            let slash: Vec<&str> = clean.split('/').collect();
            let p_parts: Vec<&str> = slash[0].split(':').collect();
            if p_parts.len() != 3 {
                return Err(format!("line {lineno}: expected x:y:z in sweep path '{item}'"));
            }
            let pos = Vec3::new(
                self.env.eval_f32(p_parts[0]).map_err(|e| format!("line {lineno}: {e}"))?,
                self.env.eval_f32(p_parts[1]).map_err(|e| format!("line {lineno}: {e}"))?,
                self.env.eval_f32(p_parts[2]).map_err(|e| format!("line {lineno}: {e}"))?,
            );
            let (mut sx, mut sy) = (1.0f32, 1.0f32);
            let mut twist_deg = 0.0f32;
            if let Some(&sc_tok) = slash.get(1) {
                if !sc_tok.is_empty() {
                    let sp: Vec<&str> = sc_tok.split(':').collect();
                    match sp.as_slice() {
                        [u] => {
                            let v = self.env.eval_f32(u).map_err(|e| format!("line {lineno}: {e}"))?;
                            sx = v;
                            sy = v;
                        }
                        [a, b] => {
                            sx = self.env.eval_f32(a).map_err(|e| format!("line {lineno}: {e}"))?;
                            sy = self.env.eval_f32(b).map_err(|e| format!("line {lineno}: {e}"))?;
                        }
                        _ => return Err(format!("line {lineno}: bad sweep scale '{sc_tok}'")),
                    }
                }
            }
            if let Some(&tw_tok) = slash.get(2) {
                if !tw_tok.is_empty() {
                    twist_deg = self.env.eval_f32(tw_tok).map_err(|e| format!("line {lineno}: {e}"))?;
                }
            }
            out.push(CurveStation {
                pos,
                sx,
                sy,
                twist_deg,
                src_idx: idx,
            });
            pins.push(pinned);
        }
        Ok((out, pins))
    }

    fn eval_csg_block(
        &mut self,
        lines: &[RawLine],
        inherited_mat: Option<&str>,
        overrides: &HashMap<String, String>,
        depth: usize,
        simplify: bool,
        weld: f32,
    ) -> Result<Mesh, String> {
        let mut acc = Mesh::new();
        let mut i = 0usize;
        while i < lines.len() {
            let line = &lines[i];
            let lineno = line.lineno;
            let op0 = line.tokens[0].to_ascii_lowercase();
            if op0.starts_with('$') {
                parse_var_line(&line.tokens, &mut self.env, lineno)?;
                i += 1;
                continue;
            }

            let (csg_op, rest_start) = match op0.as_str() {
                "add" | "uni" | "union" => (CsgOp::Union, 1usize),
                "sub" | "cut" | "diff" => (CsgOp::Subtract, 1usize),
                "int" | "intersect" => (CsgOp::Intersect, 1usize),
                _ => (CsgOp::Union, 0usize),
            };
            if rest_start >= line.tokens.len() {
                return Err(format!("line {lineno}: CSG op '{op0}' requires a primitive or block"));
            }

            // Support both `sub cyl mat ...` and `sub mat cyl ...`
            let mut sub_tokens = line.tokens[rest_start..].to_vec();
            let mut item_mat = inherited_mat;
            let owned_mat: String;
            if rest_start == 1
                && sub_tokens.len() >= 2
                && !is_mesh_op(&sub_tokens[0])
                && is_mesh_op(&sub_tokens[1])
            {
                owned_mat = sub_tokens.remove(0);
                item_mat = Some(owned_mat.as_str());
            }

            let head_op = sub_tokens[0].to_ascii_lowercase();
            let operand = if head_op == "grp" {
                let (body, next_i) = collect_block(lines, i + 1, lineno, "grp")?;
                let (_tag, pos, grp_mat, flags) =
                    self.parse_grp_header(&sub_tokens[1..], lineno)?;
                let cm = grp_mat.as_deref().or(item_mat);
                let mut m = self.eval_lines(&body, cm, overrides, depth + 1)?;
                apply_deformers(&mut m, &flags);
                let ash = compute_anchor_shift(&m, flags.anchor.as_ref().unwrap_or(&Anchor::Origin));
                if ash.len_sq() > 1e-10 {
                    m.translate(ash);
                }
                let mut placed = Mesh::new();
                emit_instanced(&mut placed, &m, pos, &flags, None, self.bones, self.bone_map, lineno)?;
                i = next_i;
                placed
            } else if head_op == "use" {
                let (_tag, def_name, pos, flags, param_args) =
                    self.parse_use_line(&sub_tokens[1..], lineno)?;
                let def_tmpl = self.defs.get(&def_name).ok_or_else(|| {
                    format!("line {lineno}: unknown def template '{def_name}'")
                })?;
                let mut merged_ov = overrides.clone();
                for (k, v) in &flags.color_overrides {
                    merged_ov.insert(k.clone(), v.clone());
                }
                let saved_env = self.env.clone();
                let mut str_subs: HashMap<String, String> = HashMap::new();
                for (pname, def_default) in &def_tmpl.params {
                    let raw_val = param_args
                        .get(pname)
                        .or_else(|| flags.extras.get(pname))
                        .or(def_default.as_ref())
                        .ok_or_else(|| {
                            format!(
                                "line {lineno}: use '{def_name}' missing required parameter '{pname}'"
                            )
                        })?;
                    if let Ok(num) = saved_env.eval_f32(raw_val) {
                        self.env.set(pname, num as f64);
                    } else {
                        str_subs.insert(pname.clone(), raw_val.clone());
                    }
                }
                for (k, v) in &param_args {
                    if !def_tmpl.params.iter().any(|(p, _)| p == k) {
                        if let Ok(num) = saved_env.eval_f32(v) {
                            self.env.set(k, num as f64);
                        } else {
                            str_subs.insert(k.clone(), v.clone());
                        }
                    }
                }
                let sub_body: Vec<RawLine>;
                let body_ref: &[RawLine] = if str_subs.is_empty() {
                    &def_tmpl.body
                } else {
                    sub_body = substitute_def_tokens(&def_tmpl.body, &str_subs);
                    &sub_body
                };
                let eval_res = self.eval_lines(body_ref, item_mat, &merged_ov, depth + 1);
                self.env = saved_env;
                let mut m = eval_res?;
                apply_deformers(&mut m, &flags);
                let ash = compute_anchor_shift(&m, flags.anchor.as_ref().unwrap_or(&Anchor::Origin));
                if ash.len_sq() > 1e-10 {
                    m.translate(ash);
                }
                let mut placed = Mesh::new();
                emit_instanced(&mut placed, &m, pos, &flags, None, self.bones, self.bone_map, lineno)?;
                i += 1;
                placed
            } else {
                let mut m = Mesh::new();
                self.eval_primitive(&mut m, &head_op, &sub_tokens[1..], item_mat, overrides, lineno)?;
                i += 1;
                m
            };

            if acc.tris.is_empty() && csg_op == CsgOp::Union {
                acc = operand;
            } else {
                acc = apply_csg(&acc, &operand, csg_op);
                if simplify {
                    acc = simplify_coplanar_mesh(&acc, weld);
                }
            }
        }
        Ok(acc)
    }

    fn eval_sdf_block(
        &mut self,
        lines: &[RawLine],
        inherited_mat: Option<&str>,
        overrides: &HashMap<String, String>,
        res: usize,
        smooth: bool,
    ) -> Result<Mesh, String> {
        let mut prims: Vec<SdfPrim> = Vec::new();
        for line in lines {
            let lineno = line.lineno;
            let op0 = line.tokens[0].to_ascii_lowercase();
            if op0.starts_with('$') {
                parse_var_line(&line.tokens, &mut self.env, lineno)?;
                continue;
            }

            let (mut sdf_op, rest_start) = match op0.as_str() {
                "add" | "uni" | "union" => (SdfOp::Union, 1usize),
                "sub" | "cut" | "diff" => (SdfOp::Subtract, 1usize),
                "int" | "intersect" => (SdfOp::Intersect, 1usize),
                "paint" | "col" => (SdfOp::Paint, 1usize),
                _ => (SdfOp::Union, 0usize),
            };
            if rest_start >= line.tokens.len() {
                return Err(format!("line {lineno}: SDF op '{op0}' requires a primitive"));
            }

            // Support both `sub sph mat ...` and `sub mat sph ...`
            let mut toks = line.tokens[rest_start..].to_vec();
            let mut item_mat = inherited_mat;
            let owned_mat: String;
            if rest_start == 1
                && toks.len() >= 2
                && !is_sdf_prim(&toks[0])
                && is_sdf_prim(&toks[1])
            {
                owned_mat = toks.remove(0);
                item_mat = Some(owned_mat.as_str());
            }

            let shape_op = toks[0].to_ascii_lowercase();
            let mut pos_args = Vec::new();
            let mut flag_tokens = Vec::new();
            for tok in &toks[1..] {
                if is_flag_token(tok) {
                    flag_tokens.push(tok.clone());
                } else {
                    pos_args.push(tok.clone());
                }
            }
            let flags = parse_flags(&flag_tokens, &self.env, lineno)?;
            if let Some(op_s) = flags.extras.get("op") {
                sdf_op = match op_s.to_ascii_lowercase().as_str() {
                    "sub" | "cut" => SdfOp::Subtract,
                    "int" | "intersect" => SdfOp::Intersect,
                    "paint" => SdfOp::Paint,
                    _ => SdfOp::Union,
                };
            }
            let smooth_k = flags
                .extras
                .get("k")
                .map(|v| self.env.eval_f32(v))
                .transpose()
                .map_err(|e| format!("line {lineno}: {e}"))?
                .unwrap_or(0.0)
                .max(0.0);
            let round = flags
                .extras
                .get("rnd")
                .or_else(|| flags.extras.get("bev"))
                .map(|v| self.env.eval_f32(v))
                .transpose()
                .map_err(|e| format!("line {lineno}: {e}"))?
                .unwrap_or(0.0)
                .max(0.0);

            let (mat_str, geom_args) = if let Some(im) = item_mat {
                if !pos_args.is_empty() && !pos_args[0].contains(',') {
                    (pos_args[0].as_str(), &pos_args[1..])
                } else {
                    (im, &pos_args[..])
                }
            } else {
                if pos_args.is_empty() {
                    return Err(format!("line {lineno}: SDF '{shape_op}' requires a material"));
                }
                (pos_args[0].as_str(), &pos_args[1..])
            };
            let mat = self.resolve_mat_name(mat_str, overrides, lineno)?;

            // Collect mirrored variants (identity + mirrored axes)
            let mut mirror_signs = vec![Vec3::ONE];
            for &ax in &flags.mirror {
                let cur_len = mirror_signs.len();
                for j in 0..cur_len {
                    let mut s = mirror_signs[j];
                    match ax {
                        'x' => s.x = -s.x,
                        'y' => s.y = -s.y,
                        'z' => s.z = -s.z,
                        _ => {}
                    }
                    mirror_signs.push(s);
                }
            }

            let make_inv_rot = |rot_deg: Vec3, ms: Vec3| -> Mat4 {
                let rx = if ms.y * ms.z < 0.0 { -rot_deg.x } else { rot_deg.x };
                let ry = if ms.x * ms.z < 0.0 { -rot_deg.y } else { rot_deg.y };
                let rz = if ms.x * ms.y < 0.0 { -rot_deg.z } else { rot_deg.z };
                Mat4::rot_x(-rx).mul(Mat4::rot_y(-ry)).mul(Mat4::rot_z(-rz))
            };

            let mul_sign = |v: Vec3, ms: Vec3| -> Vec3 { Vec3::new(v.x * ms.x, v.y * ms.y, v.z * ms.z) };

            for ms in mirror_signs {
                let shape = match shape_op.as_str() {
                    "sph" | "sphere" => {
                        if geom_args.len() < 2 {
                            return Err(format!("line {lineno}: sdf sph requires <x,y,z> <r>"));
                        }
                        let c = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                        let r = self.env.eval_f32(&geom_args[1]).map_err(|e| format!("line {lineno}: {e}"))?;
                        SdfShape::Sphere { center: c, radius: r.max(1e-4) }
                    }
                    "ell" | "ellipsoid" => {
                        if geom_args.len() < 2 {
                            return Err(format!("line {lineno}: sdf ell requires <x,y,z> <rx,ry,rz>"));
                        }
                        let c = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                        let r = self.parse_vec3(&geom_args[1], lineno)?;
                        SdfShape::Ellipsoid {
                            center: c,
                            radii: r,
                            inv_rot: make_inv_rot(flags.rot, ms),
                        }
                    }
                    "cap" | "capsule" => {
                        if geom_args.len() >= 3 && geom_args[1].split(',').count() == 3 {
                            // Point-to-point tapered capsule: cap <mat> <x0,y0,z0> <x1,y1,z1> <r0[,r1]>
                            let a = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                            let b = mul_sign(self.parse_vec3(&geom_args[1], lineno)?, ms);
                            let rv = self.parse_f32_list(&geom_args[2], lineno)?;
                            let r0 = rv[0].max(1e-4);
                            let r1 = rv.get(1).copied().unwrap_or(r0).max(1e-4);
                            SdfShape::Capsule { a, b, r0, r1 }
                        } else if geom_args.len() >= 2 {
                            // Centered capsule: cap <mat> <x,y,z> <r,h|r0,r1,h> [r=...]
                            let c = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                            let rv = self.parse_f32_list(&geom_args[1], lineno)?;
                            let (r0, r1, h) = match rv.len() {
                                2 => (rv[0], rv[0], rv[1]),
                                3 => (rv[0], rv[1], rv[2]),
                                _ => return Err(format!("line {lineno}: sdf cap expects <r,h> or <x1,y1,z1> <r0[,r1]>")),
                            };
                            let half = ((h - r0 - r1) * 0.5).max(0.0);
                            let rot_m = Mat4::from_trs(Vec3::ZERO, flags.rot, Vec3::ONE);
                            let off = mul_sign(rot_m.transform_point(Vec3::new(0.0, half, 0.0)), ms);
                            SdfShape::Capsule { a: c - off, b: c + off, r0: r0.max(1e-4), r1: r1.max(1e-4) }
                        } else {
                            return Err(format!("line {lineno}: sdf cap requires <x0,y0,z0> <x1,y1,z1> <r0[,r1]> or <x,y,z> <r,h>"));
                        }
                    }
                    "box" | "cube" => {
                        if geom_args.len() < 2 {
                            return Err(format!("line {lineno}: sdf box requires <x,y,z> <sx,sy,sz>"));
                        }
                        let c = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                        let sz = self.parse_vec3(&geom_args[1], lineno)?;
                        SdfShape::RoundBox {
                            center: c,
                            half: sz * 0.5,
                            round,
                            inv_rot: make_inv_rot(flags.rot, ms),
                        }
                    }
                    "cyl" | "cylinder" => {
                        if geom_args.len() < 2 {
                            return Err(format!("line {lineno}: sdf cyl requires <x,y,z> <r,h>"));
                        }
                        let c = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                        let rv = self.parse_f32_list(&geom_args[1], lineno)?;
                        if rv.len() < 2 {
                            return Err(format!("line {lineno}: sdf cyl expects <r,h>"));
                        }
                        SdfShape::RoundCyl {
                            center: c,
                            radius: rv[0].max(1e-4),
                            half_h: (rv[1] * 0.5).max(1e-4),
                            round,
                            inv_rot: make_inv_rot(flags.rot, ms),
                        }
                    }
                    "tor" | "torus" => {
                        if geom_args.len() < 2 {
                            return Err(format!("line {lineno}: sdf tor requires <x,y,z> <R,r>"));
                        }
                        let c = mul_sign(self.parse_vec3(&geom_args[0], lineno)?, ms);
                        let rv = self.parse_f32_list(&geom_args[1], lineno)?;
                        if rv.len() < 2 {
                            return Err(format!("line {lineno}: sdf tor expects <R,r>"));
                        }
                        SdfShape::Torus {
                            center: c,
                            major: rv[0].max(1e-4),
                            minor: rv[1].max(1e-4),
                            inv_rot: make_inv_rot(flags.rot, ms),
                        }
                    }
                    other => {
                        return Err(format!(
                            "line {lineno}: unknown SDF primitive '{other}' (use: sph, ell, cap, box, cyl, tor)"
                        ));
                    }
                };
                prims.push(SdfPrim { shape, op: sdf_op, smooth_k, mat });
            }
        }
        Ok(build_sdf_mesh(&prims, res, smooth))
    }

    fn parse_f32_list(&self, s: &str, lineno: usize) -> Result<Vec<f32>, String> {
        self.env
            .eval_list_f32(s)
            .map_err(|e| format!("line {lineno}: {e}"))
    }

    fn parse_grp_header(
        &self,
        args: &[String],
        lineno: usize,
    ) -> Result<(Option<String>, Vec3, Option<String>, CommonFlags), String> {
        let mut idx = 0usize;
        let tag = take_tag(args, &mut idx);
        let mut pos_args = Vec::new();
        let mut flag_tokens = Vec::new();
        for tok in &args[idx..] {
            if is_flag_token(tok) {
                flag_tokens.push(tok.clone());
            } else {
                pos_args.push(tok.clone());
            }
        }
        let flags = parse_flags(&flag_tokens, &self.env, lineno)?;
        let mut pos = Vec3::ZERO;
        let mut mat: Option<String> = None;
        for a in pos_args {
            if a.contains(',') && self.parse_vec3(&a, lineno).is_ok() {
                pos = self.parse_vec3(&a, lineno)?;
            } else {
                mat = Some(a);
            }
        }
        Ok((tag, pos, mat, flags))
    }

    fn parse_use_line(
        &self,
        args: &[String],
        lineno: usize,
    ) -> Result<(Option<String>, String, Vec3, CommonFlags, HashMap<String, String>), String> {
        let mut idx = 0usize;
        let tag = take_tag(args, &mut idx);
        let mut pos_args = Vec::new();
        let mut flag_tokens = Vec::new();
        let mut param_args: HashMap<String, String> = HashMap::new();
        for tok in &args[idx..] {
            if let Some(rest) = tok.strip_prefix('$') {
                if let Some((k, v)) = rest.split_once('=') {
                    param_args.insert(k.trim().to_ascii_lowercase(), v.to_string());
                    continue;
                }
            }
            if is_flag_token(tok) {
                flag_tokens.push(tok.clone());
            } else {
                pos_args.push(tok.clone());
            }
        }
        if pos_args.is_empty() {
            return Err(format!("line {lineno}: 'use' requires a template name"));
        }
        let def_name = pos_args[0].clone();
        let pos = if pos_args.len() >= 2 {
            self.parse_vec3(&pos_args[1], lineno)?
        } else {
            Vec3::ZERO
        };
        let flags = parse_flags(&flag_tokens, &self.env, lineno)?;
        Ok((tag, def_name, pos, flags, param_args))
    }

    fn eval_decal(&mut self, out: &mut Mesh, args: &[String], lineno: usize) -> Result<(), String> {
        let mut idx = 0usize;
        let tag = take_tag(args, &mut idx);
        let mut pos_args = Vec::new();
        let mut flag_tokens = Vec::new();
        for tok in &args[idx..] {
            if is_flag_token(tok) {
                flag_tokens.push(tok.clone());
            } else {
                pos_args.push(tok.clone());
            }
        }
        if pos_args.len() < 3 {
            return Err(format!(
                "line {lineno}: decal/svg requires <path.svg> <x,y,z> <w,h> [res=256] [emit=0] [alpha=blend|mask|opaque] [ds=0|1]"
            ));
        }
        let flags = parse_flags(&flag_tokens, &self.env, lineno)?;
        let rel_path = pos_args[0].trim_matches('"');
        let pos = self.parse_vec3(&pos_args[1], lineno)?;
        let dims = self.parse_vec2_or_scalar(&pos_args[2], lineno)?;
        let w = dims.x.max(1e-4);
        let h = dims.y.max(1e-4);

        let res = self.opt_u32(&flags, "res", 256, lineno)?.clamp(16, 2048);
        let emit = self
            .opt_f32(&flags, "emit", 0.0, lineno)?
            .max(0.0);
        let alpha_mode = match flags.extras.get("alpha") {
            Some(s) => parse_tex_alpha_mode(s, lineno)?,
            None => TexAlphaMode::Blend,
        };
        let rough = self.opt_f32(&flags, "rough", if emit > 0.0 { 0.22 } else { 0.45 }, lineno)?.clamp(0.04, 1.0);
        let metal = self.opt_f32(&flags, "metal", 0.0, lineno)?.clamp(0.0, 1.0);
        let ds = self.opt_bool(&flags, "ds", false);
        let off = self.opt_f32(&flags, "off", 0.002, lineno)?;

        let full_path = self
            .base_dir
            .map(|d| d.join(rel_path))
            .unwrap_or_else(|| PathBuf::from(rel_path));
        let alpha_tag = match alpha_mode {
            TexAlphaMode::Opaque => "opaque".to_string(),
            TexAlphaMode::Blend => "blend".to_string(),
            TexAlphaMode::Mask(c) => format!("mask:{c:.3}"),
        };
        let cache_key = format!(
            "{}|{res}|{emit:.3}|{alpha_tag}|{rough:.3}|{metal:.3}|{ds}",
            full_path.to_string_lossy()
        );
        let tex_id = if let Some(&existing) = self.decal_cache.get(&cache_key) {
            existing
        } else {
            let stem = full_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("decal");
            let mat_name = format!("decal_{stem}_{}", self.textures.len());
            let mut tm = load_svg_tex_material(&mat_name, &full_path, Some(res))
                .map_err(|e| format!("line {lineno}: {e}"))?;
            tm.emissive_strength = emit;
            tm.alpha_mode = alpha_mode;
            tm.roughness = rough;
            tm.metallic = metal;
            tm.double_sided = ds;
            tm.clamp_uv = true;
            let id = self.textures.len() as u16;
            self.textures.push(tm);
            self.decal_cache.insert(cache_key, id);
            id
        };

        let is_blend = matches!(alpha_mode, TexAlphaMode::Blend);
        let hw = w * 0.5;
        let hh = h * 0.5;
        let mut local = Mesh::new();
        // Front quad facing +Z with SVG upright (v=0 at +Y, v=1 at -Y)
        let p0 = Vec3::new(-hw, -hh, if ds { off } else { 0.0 });
        let p1 = Vec3::new(hw, -hh, if ds { off } else { 0.0 });
        let p2 = Vec3::new(hw, hh, if ds { off } else { 0.0 });
        let p3 = Vec3::new(-hw, hh, if ds { off } else { 0.0 });
        local.add_quad_uv(
            p0,
            p1,
            p2,
            p3,
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
            Some(tex_id),
            is_blend,
        );
        if ds {
            let b0 = Vec3::new(hw, -hh, -off);
            let b1 = Vec3::new(-hw, -hh, -off);
            let b2 = Vec3::new(-hw, hh, -off);
            let b3 = Vec3::new(hw, hh, -off);
            local.add_quad_uv(
                b0,
                b1,
                b2,
                b3,
                Vec2::new(0.0, 1.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 0.0),
                Some(tex_id),
                is_blend,
            );
        }

        apply_deformers(&mut local, &flags);
        let anchor = flags.anchor.as_ref().unwrap_or(&Anchor::Center);
        let shift = compute_anchor_shift(&local, anchor);
        if shift.len_sq() > 1e-10 {
            local.translate(shift);
        }
        emit_instanced(out, &local, pos, &flags, tag.as_deref(), self.bones, self.bone_map, lineno)?;
        Ok(())
    }

    fn eval_primitive(
        &self,
        out: &mut Mesh,
        op: &str,
        args: &[String],
        inherited_mat: Option<&str>,
        overrides: &HashMap<String, String>,
        lineno: usize,
    ) -> Result<(), String> {
        self.eval_primitive_with_holes(out, op, args, inherited_mat, overrides, &[], lineno)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_primitive_with_holes(
        &self,
        out: &mut Mesh,
        op: &str,
        args: &[String],
        inherited_mat: Option<&str>,
        overrides: &HashMap<String, String>,
        extra_holes: &[PrismHole],
        lineno: usize,
    ) -> Result<(), String> {
        let mut idx = 0usize;
        let tag = take_tag(args, &mut idx);
        let mut pos_args = Vec::new();
        let mut flag_tokens = Vec::new();
        for tok in &args[idx..] {
            if is_flag_token(tok) {
                flag_tokens.push(tok.clone());
            } else {
                pos_args.push(tok.clone());
            }
        }
        let flags = parse_flags(&flag_tokens, &self.env, lineno)?;

        // First positional arg is material/tex/band name unless omitted (only when inherited_mat exists & arg0 looks numeric/vec)
        let (mat_str, rest) = if pos_args.is_empty() {
            return Err(format!("line {lineno}: primitive '{op}' missing arguments"));
        } else if inherited_mat.is_some()
            && self.resolve_tex_or_band(&pos_args[0], overrides).is_none()
            && self.palette.resolve_mat(&pos_args[0]).is_err()
            && !pos_args[0].starts_with("cell:")
            && !pos_args[0].starts_with("uv:")
            && pos_args[0].contains(',')
        {
            (inherited_mat.unwrap(), &pos_args[..])
        } else {
            (pos_args[0].as_str(), &pos_args[1..])
        };

        let (mat, tex_binding) = self.resolve_any_mat(mat_str, overrides, lineno)?;
        let mut fc = FaceMats::default();
        for (face_k, mat_v) in &flags.face_colors {
            fc.map
                .insert(face_k.clone(), self.resolve_mat_name(mat_v, overrides, lineno)?);
        }

        let mut variants = Vec::new();
        if let Some(mats_str) = flags.extras.get("mats") {
            for m_tok in mats_str.split(',') {
                if !m_tok.is_empty() {
                    variants.push(self.resolve_mat_name(m_tok, overrides, lineno)?);
                }
            }
        }

        let mut pos = Vec3::ZERO;
        let default_anchor;
        let mut local: Mesh = match op {
            "box" | "cube" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: box requires <pos> <sx,sy,sz>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let sz = self.parse_vec3_or_scalar(&rest[1], lineno)?;
                let taper = match flags.extras.get("t") {
                    Some(s) => self.parse_vec2_or_scalar(s, lineno)?,
                    None => Vec2::new(1.0, 1.0),
                };
                let top_off = match flags.extras.get("o") {
                    Some(s) => self.parse_vec2(s, lineno)?,
                    None => Vec2::ZERO,
                };
                let bev = self.opt_f32(&flags, "bev", 0.0, lineno)?;
                build_box(sz, taper, top_off, bev, mat, &fc)
            }
            "cyl" | "cone" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: {op} requires <pos> <rb,rt,h> or <r,h>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let dims = self
                    .env
                    .eval_list_f32(&rest[1])
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                let (rb, rt, h) = match (op, dims.as_slice()) {
                    ("cone", [r, h]) => (*r, 0.0, *h),
                    (_, [r, h]) => (*r, *r, *h),
                    (_, [rb, rt, h]) => (*rb, *rt, *h),
                    _ => {
                        return Err(format!(
                            "line {lineno}: {op} dims must be <r,h> or <rb,rt,h>"
                        ))
                    }
                };
                let seg = self.opt_u32(&flags, "seg", 12, lineno)?;
                let cap = self.opt_bool(&flags, "cap", true);
                let bev = self.opt_f32(&flags, "bev", 0.0, lineno)?;
                build_cylinder(rb, rt, h, seg, cap, bev, mat, &fc)
            }
            "cap" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: cap requires <pos> <r,h> or <rb,rt,h>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let dims = self
                    .env
                    .eval_list_f32(&rest[1])
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                let (rb, rt, h) = match dims.as_slice() {
                    [r, h] => (*r, *r, *h),
                    [rb, rt, h] => (*rb, *rt, *h),
                    _ => return Err(format!("line {lineno}: cap dims must be <r,h> or <rb,rt,h>")),
                };
                let seg = self.opt_u32(&flags, "seg", 10, lineno)?;
                let rings = self.opt_u32(&flags, "rings", 4, lineno)?;
                build_capsule(rb, rt, h, seg, rings, mat)
            }
            "wdg" | "wedge" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: wdg requires <pos> <sx,sy,sz>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let sz = self.parse_vec3_or_scalar(&rest[1], lineno)?;
                build_wedge(sz, mat, &fc)
            }
            "pyr" | "pyramid" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: pyr requires <pos> <sx,sy,sz>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let sz = self.parse_vec3_or_scalar(&rest[1], lineno)?;
                let sides = self.opt_u32(&flags, "sides", 4, lineno)?;
                let top_off = match flags.extras.get("o") {
                    Some(s) => self.parse_vec2(s, lineno)?,
                    None => Vec2::ZERO,
                };
                build_pyramid(sz, sides, top_off, mat, &fc)
            }
            "ico" | "sphere" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: ico requires <pos> <radius>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let r = self
                    .env
                    .eval_f32(&rest[1])
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                let sub = self.opt_u32(&flags, "sub", 1, lineno)?;
                let jit = self.opt_f32(&flags, "jit", 0.0, lineno)?;
                let seed = self.opt_u32(&flags, "seed", 1, lineno)? as u64;
                build_icosphere(r, sub, jit, seed, mat, &variants)
            }
            "tor" | "torus" => {
                default_anchor = Anchor::Center;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: tor requires <pos> <R,r>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let rr = self.parse_vec2(&rest[1], lineno)?;
                let seg = self.opt_u32(&flags, "seg", 16, lineno)?;
                let tseg = self.opt_u32(&flags, "tseg", 8, lineno)?;
                build_torus(rr.x, rr.y, seg, tseg, mat)
            }
            "pri" | "prism" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 3 {
                    return Err(format!(
                        "line {lineno}: pri requires <pos> <depth> <x0:y0,x1:y1,...>"
                    ));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let depth = self
                    .env
                    .eval_f32(&rest[1])
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                let (raw_pts, pins) = self.parse_vec2_pairs_pinned(&rest[2], lineno)?;
                let curve = self.opt_curve(&flags, lineno)?;
                let sub = self.opt_u32(&flags, "sub", 4, lineno)? as usize;
                let pts = eval_curve_2d(&raw_pts, &pins, curve, sub, true);
                let bev = self.opt_f32(&flags, "bev", 0.0, lineno)?;
                let bseg = self.opt_u32(&flags, "bseg", 1, lineno)?;
                let mut all_holes = extra_holes.to_vec();
                if let Some(hstr) = flags.extras.get("hole") {
                    for hpart in split_top_level(hstr, ';') {
                        let hp = hpart.trim();
                        if hp.is_empty() {
                            continue;
                        }
                        let (raw_h, hpins) = self.parse_vec2_pairs_pinned(hp, lineno)?;
                        let hpts = eval_curve_2d(&raw_h, &hpins, curve, sub, true);
                        all_holes.push(PrismHole { pts: hpts, mat: None });
                    }
                }
                build_prism_with_holes(&pts, &all_holes, depth, bev, bseg, mat, &fc)
            }
            "lat" | "lathe" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: lat requires <pos> <r0:y0,r1:y1,...>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let (raw_pairs, pins) = self.parse_vec2_pairs_pinned(&rest[1], lineno)?;
                let curve = self.opt_curve(&flags, lineno)?;
                let sub = self.opt_u32(&flags, "sub", 4, lineno)? as usize;
                let pairs = eval_curve_2d(&raw_pairs, &pins, curve, sub, false);
                let prof: Vec<(f32, f32)> = pairs.into_iter().map(|v| (v.x.max(0.0), v.y)).collect();
                let seg = self.opt_u32(&flags, "seg", 12, lineno)?;
                let cap = self.opt_bool(&flags, "cap", true);
                build_lathe(&prof, seg, cap, mat, &fc)
            }
            "tub" | "tube" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 3 {
                    return Err(format!(
                        "line {lineno}: tub requires <pos> <r|r0,r1,...> <x:y:z,...>"
                    ));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let radii = self
                    .env
                    .eval_list_f32(&rest[1])
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                let (raw_pts, pins) = self.parse_vec3_list_pinned(&rest[2], lineno)?;
                let curve = self.opt_curve(&flags, lineno)?;
                let sub = self.opt_u32(&flags, "sub", 4, lineno)? as usize;
                let seg = self.opt_u32(&flags, "seg", 8, lineno)?;
                let cap = self.opt_bool(&flags, "cap", true);
                if curve != CurveMode::None && raw_pts.len() >= 3 {
                    let interp_two = radii.len() == 2 && raw_pts.len() > 2;
                    let arcs = crate::mesh::curves::cumulative_arc_lengths(&raw_pts);
                    let total_a = arcs.last().copied().unwrap_or(1.0).max(1e-6);
                    let ctrl_st: Vec<CurveStation> = raw_pts
                        .iter()
                        .enumerate()
                        .map(|(idx, &p)| {
                            let r = if interp_two {
                                let u = (arcs[idx] / total_a).clamp(0.0, 1.0);
                                radii[0] + (radii[1] - radii[0]) * u
                            } else {
                                radii.get(idx).copied().unwrap_or_else(|| *radii.last().unwrap_or(&0.1))
                            };
                            CurveStation { pos: p, sx: r, sy: r, twist_deg: 0.0, src_idx: idx }
                        })
                        .collect();
                    let sub_st = eval_stations_3d(&ctrl_st, &pins, curve, sub);
                    let pts: Vec<Vec3> = sub_st.iter().map(|s| s.pos).collect();
                    let sub_r: Vec<f32> = sub_st.iter().map(|s| s.sx).collect();
                    build_tube(&pts, &sub_r, seg, cap, mat)
                } else {
                    build_tube(&raw_pts, &radii, seg, cap, mat)
                }
            }
            "lof" | "loft" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 2 {
                    return Err(format!(
                        "line {lineno}: lof requires <pos> <x:y:z/rx:ry[/tw][/mat],...>"
                    ));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let (raw_sections, pins) = self.parse_loft_sections_pinned(&rest[1], overrides, lineno)?;
                let curve = self.opt_curve(&flags, lineno)?;
                let sub = self.opt_u32(&flags, "sub", 4, lineno)? as usize;
                let sections = if curve != CurveMode::None && raw_sections.len() >= 3 {
                    let ctrl_st: Vec<CurveStation> = raw_sections
                        .iter()
                        .enumerate()
                        .map(|(idx, s)| CurveStation {
                            pos: s.pos,
                            sx: s.rx,
                            sy: s.ry,
                            twist_deg: s.twist_deg,
                            src_idx: idx,
                        })
                        .collect();
                    let sub_st = eval_stations_3d(&ctrl_st, &pins, curve, sub);
                    let mut out_s = Vec::with_capacity(sub_st.len());
                    let mut last_src: Option<usize> = None;
                    for st in sub_st {
                        let m_opt = if last_src != Some(st.src_idx) {
                            last_src = Some(st.src_idx);
                            raw_sections[st.src_idx].mat
                        } else {
                            None
                        };
                        out_s.push(LoftSection {
                            pos: st.pos,
                            rx: st.sx,
                            ry: st.sy,
                            twist_deg: st.twist_deg,
                            mat: m_opt,
                        });
                    }
                    out_s
                } else {
                    raw_sections
                };
                let seg = self.opt_u32(&flags, "seg", 10, lineno)?;
                let ph = self.opt_f32(&flags, "ph", 0.0, lineno)?;
                let cap = self.opt_bool(&flags, "cap", true);
                build_loft(&sections, seg, ph, cap, mat)
            }
            "ter" | "terrain" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: ter requires <pos> <sx,sz>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let sz = self.parse_vec2_or_scalar(&rest[1], lineno)?;
                let (sub_x, sub_z) = match flags.extras.get("sub") {
                    Some(s) => {
                        let v = self
                            .env
                            .eval_list_f32(s)
                            .map_err(|e| format!("line {lineno}: {e}"))?;
                        match v.as_slice() {
                            [n] => ((*n as u32).max(1), (*n as u32).max(1)),
                            [nx, nz] => ((*nx as u32).max(1), (*nz as u32).max(1)),
                            _ => return Err(format!("line {lineno}: invalid sub={s}")),
                        }
                    }
                    None => (8, 8),
                };
                let jit = self.opt_f32(&flags, "jit", 0.08, lineno)?;
                let mnd = self.opt_f32(&flags, "mnd", 0.0, lineno)?;
                let pin = self.opt_bool(&flags, "pin", true);
                let thk = self.opt_f32(&flags, "thk", 0.0, lineno)?;
                let seed = self.opt_u32(&flags, "seed", 1, lineno)? as u64;
                build_noisy_plane(sz, sub_x, sub_z, jit, mnd, pin, thk, seed, mat, &variants, &fc)
            }
            "tri" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 3 {
                    return Err(format!("line {lineno}: tri requires <p0> <p1> <p2>"));
                }
                let p0 = self.parse_vec3_colon(&rest[0], lineno)?;
                let p1 = self.parse_vec3_colon(&rest[1], lineno)?;
                let p2 = self.parse_vec3_colon(&rest[2], lineno)?;
                let ds = self.opt_bool(&flags, "ds", false);
                let off = self.opt_f32(&flags, "off", 0.001, lineno)?.abs().max(1e-4);
                let mut m = Mesh::new();
                if ds {
                    let n = (p1 - p0).cross(p2 - p0).normalized();
                    let shift = if n.len_sq() > 0.5 { n * off } else { Vec3::ZERO };
                    let m_back = fc.pick(mat, &["k", "back", "b", "bot", "bottom"]);
                    m.add_tri(p0 + shift, p1 + shift, p2 + shift, mat);
                    m.add_tri(p0 - shift, p2 - shift, p1 - shift, m_back);
                } else {
                    m.add_tri(p0, p1, p2, mat);
                }
                m
            }
            "quad" => {
                default_anchor = Anchor::Origin;
                if rest.len() < 4 {
                    return Err(format!("line {lineno}: quad requires <x0:y0:z0> <x1:y1:z1> <x2:y2:z2> <x3:y3:z3>"));
                }
                let p0 = self.parse_vec3_colon(&rest[0], lineno)?;
                let p1 = self.parse_vec3_colon(&rest[1], lineno)?;
                let p2 = self.parse_vec3_colon(&rest[2], lineno)?;
                let p3 = self.parse_vec3_colon(&rest[3], lineno)?;
                let ds = self.opt_bool(&flags, "ds", false);
                let off = self.opt_f32(&flags, "off", 0.001, lineno)?.abs().max(1e-4);
                let mut m = Mesh::new();
                if let Some((tid, band_opt)) = tex_binding {
                    let (u0, v0, u1, v1) = self.resolve_quad_uv_rect(p0, p1, p3, tid, band_opt, &flags, lineno)?;
                    let (ua, ub, uc, ud) = transform_quad_uvs(
                        Vec2::new(u0, v1),
                        Vec2::new(u1, v1),
                        Vec2::new(u1, v0),
                        Vec2::new(u0, v0),
                        &flags,
                        &self.env,
                        lineno,
                    )?;
                    let n = (p1 - p0).cross(p2 - p0).normalized();
                    if ds {
                        let shift = if n.len_sq() > 0.5 { n * off } else { Vec3::ZERO };
                        m.add_quad_uv(p0 + shift, p1 + shift, p2 + shift, p3 + shift, ua, ub, uc, ud, Some(tid), mat.is_translucent);
                        m.add_quad_uv(p1 - shift, p0 - shift, p3 - shift, p2 - shift, ub, ua, ud, uc, Some(tid), mat.is_translucent);
                    } else {
                        m.add_quad_uv(p0, p1, p2, p3, ua, ub, uc, ud, Some(tid), mat.is_translucent);
                    }
                } else if ds {
                    let n = (p1 - p0).cross(p2 - p0).normalized();
                    let shift = if n.len_sq() > 0.5 { n * off } else { Vec3::ZERO };
                    let m_back = fc.pick(mat, &["k", "back", "b", "bot", "bottom"]);
                    m.add_quad(p0 + shift, p1 + shift, p2 + shift, p3 + shift, mat);
                    m.add_quad(p1 - shift, p0 - shift, p3 - shift, p2 - shift, m_back);
                } else {
                    m.add_quad(p0, p1, p2, p3, mat);
                }
                m
            }
            "sweep" => {
                default_anchor = Anchor::Origin;
                if rest.is_empty() {
                    return Err(format!(
                        "line {lineno}: sweep requires <pos> prof=<x:y,...> path=<x:y:z[/sx[:sy]][/tw],...>"
                    ));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let prof_str = flags
                    .extras
                    .get("prof")
                    .map(|s| s.as_str())
                    .or_else(|| rest.get(1).map(|s| s.as_str()))
                    .ok_or_else(|| format!("line {lineno}: sweep requires prof=<x:y,...>"))?;
                let path_str = flags
                    .extras
                    .get("path")
                    .map(|s| s.as_str())
                    .or_else(|| rest.get(2).map(|s| s.as_str()))
                    .ok_or_else(|| format!("line {lineno}: sweep requires path=<x:y:z,...>"))?;
                let (raw_prof, prof_pins) = self.parse_vec2_pairs_pinned(prof_str, lineno)?;
                let pcurve = match flags.extras.get("pcurve") {
                    Some(s) => CurveMode::parse(s).ok_or_else(|| {
                        format!("line {lineno}: unknown pcurve='{s}' (use catmull|chaikin|bezier|none)")
                    })?,
                    None => CurveMode::None,
                };
                let psub = self.opt_u32(&flags, "psub", 4, lineno)? as usize;
                let closed = self.opt_bool(&flags, "closed", true);
                let prof = eval_curve_2d(&raw_prof, &prof_pins, pcurve, psub, closed);

                let (raw_stations, path_pins) = self.parse_sweep_path_pinned(path_str, lineno)?;
                let curve = self.opt_curve(&flags, lineno)?;
                let sub = self.opt_u32(&flags, "sub", 4, lineno)? as usize;
                let stations = eval_stations_3d(&raw_stations, &path_pins, curve, sub);
                let cap = self.opt_bool(&flags, "cap", true);
                let ds = self.opt_bool(&flags, "ds", !closed);
                build_sweep(&prof, &stations, closed, cap, ds, mat, &fc)
            }
            "rib" | "ribbon" => {
                default_anchor = Anchor::Bottom;
                if rest.len() < 2 {
                    return Err(format!("line {lineno}: rib requires <pos> <w0,w1,h[,curve]>"));
                }
                pos = self.parse_vec3(&rest[0], lineno)?;
                let dims = self.parse_f32_list(&rest[1], lineno)?;
                if dims.len() < 3 || dims.len() > 4 {
                    return Err(format!("line {lineno}: rib expects w0,w1,h or w0,w1,h,curve"));
                }
                let curve = dims.get(3).copied().unwrap_or(0.0);
                let seg = self.opt_u32(&flags, "seg", 4, lineno)?;
                let ds = self.opt_bool(&flags, "ds", true);
                let off = self.opt_f32(&flags, "off", 0.001, lineno)?;
                build_ribbon(dims[0], dims[1], dims[2], curve, seg, ds, off, mat, &fc)
            }
            _ => {
                return Err(format!("line {lineno}: unknown opcode '{op}'"));
            }
        };

        if let Some((tid, band_opt)) = tex_binding {
            for t in &mut local.tris {
                t.tex_id = Some(tid);
            }
            if op != "quad" {
                match flags.box_uv {
                    Some(bspec @ BoxUvSpec { space: BoxUvSpace::Local, .. }) => {
                        apply_box_uvs_slice(&mut local.tris, self.textures, Some(tid), bspec, &flags, &self.env, lineno)?;
                    }
                    Some(BoxUvSpec { space: BoxUvSpace::World, .. }) => {
                        // Deferred until after placement so world-space bricks/stones align seamlessly across adjacent parts!
                    }
                    None => {
                        self.apply_tex_uvs(&mut local, op, tid, band_opt, &flags, lineno)?;
                    }
                }
            }
        }
        apply_grad_to_mesh(&mut local, self.palette, flags.grad, true);

        let emit_start = out.tris.len();
        finalize_and_emit(
            out,
            local,
            pos,
            default_anchor,
            &flags,
            tag.as_deref(),
            self.bones,
            self.bone_map,
            lineno,
        )?;
        if let Some(bspec) = flags.box_uv {
            if bspec.space == BoxUvSpace::World {
                let def_tid = tex_binding.map(|(tid, _)| tid);
                apply_box_uvs_slice(&mut out.tris[emit_start..], self.textures, def_tid, bspec, &flags, &self.env, lineno)?;
            }
        }
        Ok(())
    }

    fn parse_vec3(&self, s: &str, lineno: usize) -> Result<Vec3, String> {
        let v = self
            .env
            .eval_list_f32(s)
            .map_err(|e| format!("line {lineno}: {e}"))?;
        if v.len() != 3 {
            return Err(format!("line {lineno}: expected 3 values in '{s}'"));
        }
        Ok(Vec3::new(v[0], v[1], v[2]))
    }

    fn parse_vec3_colon(&self, s: &str, lineno: usize) -> Result<Vec3, String> {
        let replaced = s.replace(':', ",");
        self.parse_vec3(&replaced, lineno)
    }

    fn parse_vec3_or_scalar(&self, s: &str, lineno: usize) -> Result<Vec3, String> {
        let v = self
            .env
            .eval_list_f32(s)
            .map_err(|e| format!("line {lineno}: {e}"))?;
        match v.as_slice() {
            [a] => Ok(Vec3::new(*a, *a, *a)),
            [a, b, c] => Ok(Vec3::new(*a, *b, *c)),
            _ => Err(format!("line {lineno}: expected scalar or x,y,z in '{s}'")),
        }
    }

    fn parse_vec2(&self, s: &str, lineno: usize) -> Result<Vec2, String> {
        let v = self
            .env
            .eval_list_f32(s)
            .map_err(|e| format!("line {lineno}: {e}"))?;
        if v.len() != 2 {
            return Err(format!("line {lineno}: expected 2 values in '{s}'"));
        }
        Ok(Vec2::new(v[0], v[1]))
    }

    fn parse_vec2_or_scalar(&self, s: &str, lineno: usize) -> Result<Vec2, String> {
        let v = self
            .env
            .eval_list_f32(s)
            .map_err(|e| format!("line {lineno}: {e}"))?;
        match v.as_slice() {
            [a] => Ok(Vec2::new(*a, *a)),
            [a, b] => Ok(Vec2::new(*a, *b)),
            _ => Err(format!("line {lineno}: expected scalar or a,b in '{s}'")),
        }
    }

    fn opt_curve(&self, flags: &CommonFlags, lineno: usize) -> Result<CurveMode, String> {
        match flags.extras.get("curve") {
            Some(s) => CurveMode::parse(s).ok_or_else(|| {
                format!("line {lineno}: unknown curve='{s}' (use catmull|chaikin|bezier|none)")
            }),
            None => Ok(CurveMode::None),
        }
    }

    fn parse_vec2_pairs_pinned(&self, s: &str, lineno: usize) -> Result<(Vec<Vec2>, Vec<bool>), String> {
        let mut out = Vec::new();
        let mut pins = Vec::new();
        for item in split_top_level(s, ',') {
            let trimmed = item.trim();
            let (pinned, clean) = match trimmed.strip_prefix('!') {
                Some(rest) => (true, rest),
                None => (false, trimmed),
            };
            let parts: Vec<&str> = clean.split(':').collect();
            if parts.len() != 2 {
                return Err(format!("line {lineno}: expected x:y pair, got '{item}'"));
            }
            let x = self
                .env
                .eval_f32(parts[0])
                .map_err(|e| format!("line {lineno}: {e}"))?;
            let y = self
                .env
                .eval_f32(parts[1])
                .map_err(|e| format!("line {lineno}: {e}"))?;
            out.push(Vec2::new(x, y));
            pins.push(pinned);
        }
        Ok((out, pins))
    }

    fn resolve_uv_spec(
        &self,
        band_opt: Option<TexBand>,
        flags: &CommonFlags,
        lineno: usize,
    ) -> Result<Option<(f32, f32, f32, f32, bool)>, String> {
        if let Some(uv_str) = flags.extras.get("uv") {
            let clean = uv_str.strip_prefix("band:").unwrap_or(uv_str);
            if let Some(b) = self.band_map.get(&clean.to_ascii_lowercase()) {
                return Ok(Some((b.u0, b.v0, b.u1, b.v1, b.is_strip)));
            }
            if let Some((a, b)) = clean.split_once("..") {
                let v0 = self.env.eval_f32(a.trim()).map_err(|e| format!("line {lineno}: {e}"))?;
                let v1 = self.env.eval_f32(b.trim()).map_err(|e| format!("line {lineno}: {e}"))?;
                return Ok(Some((0.0, v0, 1.0, v1, true)));
            }
            let vals = self.env.eval_list_f32(clean).map_err(|e| format!("line {lineno}: {e}"))?;
            if vals.len() != 4 {
                return Err(format!("line {lineno}: uv= expects u0,v0,u1,v1, v0..v1, or band name"));
            }
            return Ok(Some((vals[0], vals[1], vals[2], vals[3], false)));
        }
        Ok(band_opt.map(|b| (b.u0, b.v0, b.u1, b.v1, b.is_strip)))
    }

    fn resolve_quad_uv_rect(
        &self,
        p0: Vec3,
        p1: Vec3,
        p3: Vec3,
        tid: u16,
        band_opt: Option<TexBand>,
        flags: &CommonFlags,
        lineno: usize,
    ) -> Result<(f32, f32, f32, f32), String> {
        let tm = &self.textures[tid as usize];
        let len_u = (p1 - p0).len();
        let len_v = (p3 - p0).len();
        if let Some((u0, v0, u1, v1, is_strip)) = self.resolve_uv_spec(band_opt, flags, lineno)? {
            if is_strip {
                Ok((0.0, v0, len_u / tm.tile_w, v1))
            } else {
                Ok((u0, v0, u1, v1))
            }
        } else {
            Ok((0.0, 0.0, len_u / tm.tile_w, len_v / tm.tile_h))
        }
    }

    fn apply_tex_uvs(
        &self,
        mesh: &mut Mesh,
        op: &str,
        tid: u16,
        band_opt: Option<TexBand>,
        flags: &CommonFlags,
        lineno: usize,
    ) -> Result<(), String> {
        let tm = &self.textures[tid as usize];
        let bb = mesh.compute_bounds();
        if !bb.is_valid() {
            return Ok(());
        }
        let uv_spec = self.resolve_uv_spec(band_opt, flags, lineno)?;
        let uvs = match flags.extras.get("uvs") {
            Some(s) => self.parse_vec2_or_scalar(s, lineno)?,
            None => Vec2::new(1.0, 1.0),
        };
        let uvo = match flags.extras.get("uvo") {
            Some(s) => self.parse_vec2(s, lineno)?,
            None => Vec2::ZERO,
        };
        let uvr_deg = self.opt_f32(flags, "uvr", 0.0, lineno)?;
        let rot_rad = uvr_deg.to_radians();
        let (rs, rc) = rot_rad.sin_cos();

        let finalize_uv = |u: f32, v: f32| -> Vec2 {
            let su = u * uvs.x + uvo.x;
            let sv = v * uvs.y + uvo.y;
            if uvr_deg.abs() > 1e-4 {
                Vec2::new(su * rc - sv * rs, su * rs + sv * rc)
            } else {
                Vec2::new(su, sv)
            }
        };

        let y_span = (bb.max.y - bb.min.y).max(1e-4);
        let is_cyl = matches!(op, "cyl" | "cone" | "cap" | "lat");
        let cyl_r = ((bb.max.x - bb.min.x).max(bb.max.z - bb.min.z) * 0.5).max(0.05);
        let cyl_rep = ((std::f32::consts::TAU * cyl_r) / tm.tile_w).round().max(1.0);

        for t in &mut mesh.tris {
            t.tex_id = Some(tid);
            let fn_v = t.face_normal;
            if is_cyl && fn_v.y.abs() < 0.72 {
                // Seamless cylindrical unwrap around Y axis (fixing atan2 seam wrap per triangle!)
                let mut us = [0.0f32; 3];
                let mut vs = [0.0f32; 3];
                let pts = [t.a, t.b, t.c];
                for k in 0..3 {
                    let ang = pts[k].x.atan2(pts[k].z); // -pi..+pi
                    let u_raw = (ang / std::f32::consts::TAU) + 0.5;
                    us[k] = u_raw;
                    vs[k] = if let Some((_, v0, _, v1, _)) = uv_spec {
                        let frac = ((bb.max.y - pts[k].y) / y_span).clamp(0.0, 1.0);
                        v0 + (v1 - v0) * frac
                    } else {
                        (bb.max.y - pts[k].y) / tm.tile_h
                    };
                }
                // Unwrap seam-straddling triangle so U increases monotonically across the 0/1 wrap
                let u_min = us[0].min(us[1]).min(us[2]);
                let u_max = us[0].max(us[1]).max(us[2]);
                if u_max - u_min > 0.5 {
                    for u in &mut us {
                        if *u < 0.5 {
                            *u += 1.0;
                        }
                    }
                }
                let u_scale = if let Some((u0, _, u1, _, is_strip)) = uv_spec {
                    if is_strip { cyl_rep } else { u1 - u0 }
                } else {
                    cyl_rep
                };
                let u_base = if let Some((u0, _, _, _, is_strip)) = uv_spec {
                    if is_strip { 0.0 } else { u0 }
                } else {
                    0.0
                };
                t.uv = finalize_uv(u_base + us[0] * u_scale, vs[0]);
                t.uv_b = finalize_uv(u_base + us[1] * u_scale, vs[1]);
                t.uv_c = finalize_uv(u_base + us[2] * u_scale, vs[2]);
            } else {
                // Triplanar / box projection with automatic band V-mapping on vertical walls!
                let ax = fn_v.x.abs();
                let ay = fn_v.y.abs();
                let az = fn_v.z.abs();
                let map_pt = |p: Vec3| -> Vec2 {
                    let (u_world, v_world, is_vert) = if ay >= ax && ay >= az {
                        // Top / bottom horizontal cap
                        let sgn = if fn_v.y >= 0.0 { 1.0 } else { -1.0 };
                        ((p.x - bb.min.x) / tm.tile_w, (sgn * (p.z - bb.min.z)) / tm.tile_h, false)
                    } else if az >= ax {
                        // +Z front / -Z back wall
                        let u_w = if fn_v.z >= 0.0 { p.x - bb.min.x } else { bb.max.x - p.x };
                        (u_w / tm.tile_w, (bb.max.y - p.y) / tm.tile_h, true)
                    } else {
                        // +X right / -X left wall
                        let u_w = if fn_v.x >= 0.0 { bb.max.z - p.z } else { p.z - bb.min.z };
                        (u_w / tm.tile_w, (bb.max.y - p.y) / tm.tile_h, true)
                    };

                    if let Some((u0, v0, u1, v1, is_strip)) = uv_spec {
                        if is_strip {
                            if is_vert {
                                let frac = ((bb.max.y - p.y) / y_span).clamp(0.0, 1.0);
                                finalize_uv(u_world, v0 + (v1 - v0) * frac)
                            } else {
                                // Map horizontal top/bottom caps cleanly inside the middle of the trim band
                                let vm = 0.5 * (v0 + v1);
                                let vh = (v1 - v0) * 0.45;
                                let zf = ((p.z - bb.min.z) / (bb.max.z - bb.min.z).max(1e-4) - 0.5) * 2.0;
                                finalize_uv(u_world, (vm + zf * vh).clamp(v0, v1))
                            }
                        } else {
                            let uf = if is_vert {
                                if az >= ax {
                                    (p.x - bb.min.x) / (bb.max.x - bb.min.x).max(1e-4)
                                } else {
                                    (p.z - bb.min.z) / (bb.max.z - bb.min.z).max(1e-4)
                                }
                            } else {
                                (p.x - bb.min.x) / (bb.max.x - bb.min.x).max(1e-4)
                            };
                            let vf = if is_vert {
                                (bb.max.y - p.y) / y_span
                            } else {
                                (p.z - bb.min.z) / (bb.max.z - bb.min.z).max(1e-4)
                            };
                            finalize_uv(u0 + (u1 - u0) * uf.clamp(0.0, 1.0), v0 + (v1 - v0) * vf.clamp(0.0, 1.0))
                        }
                    } else {
                        finalize_uv(u_world, v_world)
                    }
                };
                t.uv = map_pt(t.a);
                t.uv_b = map_pt(t.b);
                t.uv_c = map_pt(t.c);
            }
        }
        Ok(())
    }

    fn parse_vec3_list_pinned(&self, s: &str, lineno: usize) -> Result<(Vec<Vec3>, Vec<bool>), String> {
        let mut out = Vec::new();
        let mut pins = Vec::new();
        for item in split_top_level(s, ',') {
            let trimmed = item.trim();
            let (pinned, clean) = match trimmed.strip_prefix('!') {
                Some(rest) => (true, rest),
                None => (false, trimmed),
            };
            let parts: Vec<&str> = clean.split(':').collect();
            if parts.len() != 3 {
                return Err(format!("line {lineno}: expected x:y:z triple, got '{item}'"));
            }
            let x = self.env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?;
            let y = self.env.eval_f32(parts[1]).map_err(|e| format!("line {lineno}: {e}"))?;
            let z = self.env.eval_f32(parts[2]).map_err(|e| format!("line {lineno}: {e}"))?;
            out.push(Vec3::new(x, y, z));
            pins.push(pinned);
        }
        Ok((out, pins))
    }

    /// Format per section: `[!]x:y:z/rx:ry[/twist_deg][/mat]` or `[!]x:y:z/r[/mat]`
    fn parse_loft_sections_pinned(
        &self,
        s: &str,
        overrides: &HashMap<String, String>,
        lineno: usize,
    ) -> Result<(Vec<LoftSection>, Vec<bool>), String> {
        let mut out = Vec::new();
        let mut pins = Vec::new();
        for item in split_top_level(s, ',') {
            let trimmed = item.trim();
            let (pinned, clean) = match trimmed.strip_prefix('!') {
                Some(rest) => (true, rest),
                None => (false, trimmed),
            };
            let slash: Vec<&str> = clean.split('/').collect();
            if slash.len() < 2 {
                return Err(format!(
                    "line {lineno}: loft section expects x:y:z/rx:ry[/tw][/mat], got '{item}'"
                ));
            }
            let p_parts: Vec<&str> = slash[0].split(':').collect();
            if p_parts.len() != 3 {
                return Err(format!("line {lineno}: bad loft pos '{}'", slash[0]));
            }
            let pos = Vec3::new(
                self.env.eval_f32(p_parts[0]).map_err(|e| format!("line {lineno}: {e}"))?,
                self.env.eval_f32(p_parts[1]).map_err(|e| format!("line {lineno}: {e}"))?,
                self.env.eval_f32(p_parts[2]).map_err(|e| format!("line {lineno}: {e}"))?,
            );
            let r_parts: Vec<&str> = slash[1].split(':').collect();
            let (rx, ry) = match r_parts.as_slice() {
                [r] => {
                    let v = self.env.eval_f32(r).map_err(|e| format!("line {lineno}: {e}"))?;
                    (v, v)
                }
                [a, b] => (
                    self.env.eval_f32(a).map_err(|e| format!("line {lineno}: {e}"))?,
                    self.env.eval_f32(b).map_err(|e| format!("line {lineno}: {e}"))?,
                ),
                _ => return Err(format!("line {lineno}: bad loft radii '{}'", slash[1])),
            };
            let mut twist_deg = 0.0f32;
            let mut mat: Option<ResolvedMat> = None;
            for &extra in &slash[2..] {
                if extra.is_empty() {
                    continue;
                }
                if let Ok(v) = self.env.eval_f32(extra) {
                    twist_deg = v;
                } else {
                    mat = Some(self.resolve_mat_name(extra, overrides, lineno)?);
                }
            }
            out.push(LoftSection {
                pos,
                rx,
                ry,
                twist_deg,
                mat,
            });
            pins.push(pinned);
        }
        Ok((out, pins))
    }

    fn opt_f32(&self, flags: &CommonFlags, key: &str, def: f32, lineno: usize) -> Result<f32, String> {
        match flags.extras.get(key) {
            Some(s) => self.env.eval_f32(s).map_err(|e| format!("line {lineno}: {e}")),
            None => Ok(def),
        }
    }

    fn opt_u32(&self, flags: &CommonFlags, key: &str, def: u32, lineno: usize) -> Result<u32, String> {
        match flags.extras.get(key) {
            Some(s) => {
                let v = self.env.eval_f32(s).map_err(|e| format!("line {lineno}: {e}"))?;
                Ok(v.round().max(0.0) as u32)
            }
            None => Ok(def),
        }
    }

    fn opt_bool(&self, flags: &CommonFlags, key: &str, def: bool) -> bool {
        match flags.extras.get(key).map(|s| s.as_str()) {
            Some("1") | Some("true") | Some("yes") => true,
            Some("0") | Some("false") | Some("no") => false,
            _ => def,
        }
    }
}

fn has_lr_token(name: &str) -> bool {
    name.ends_with("_L")
        || name.ends_with("_R")
        || name.ends_with("_l")
        || name.ends_with("_r")
        || name.ends_with(".L")
        || name.ends_with(".R")
        || name.contains("Left")
        || name.contains("Right")
}

fn mirror_socket_name(name: &str, flip_x: bool, flip_y: bool, flip_z: bool) -> String {
    if flip_x && !flip_y && !flip_z {
        return mirror_bone_name(name);
    }
    let mut base = if flip_x && has_lr_token(name) {
        mirror_bone_name(name)
    } else {
        name.to_string()
    };
    let mut suffix = String::new();
    if flip_x && !has_lr_token(name) {
        suffix.push('x');
    }
    if flip_y {
        suffix.push('y');
    }
    if flip_z {
        suffix.push('z');
    }
    if !suffix.is_empty() {
        base.push_str("_m");
        base.push_str(&suffix);
    }
    base
}

fn mirror_euler_xyz(rot: Vec3, ms: Vec3) -> Vec3 {
    Vec3::new(
        if ms.y * ms.z < 0.0 { -rot.x } else { rot.x },
        if ms.x * ms.z < 0.0 { -rot.y } else { rot.y },
        if ms.x * ms.y < 0.0 { -rot.z } else { rot.z },
    )
}

fn emit_mirrored_sockets(
    out: &mut Vec<Socket>,
    name: &str,
    pos: Vec3,
    rot_deg: Vec3,
    parent_bone: Option<String>,
    mirror_axes: &[char],
    bone_map: &HashMap<String, u16>,
) {
    out.push(Socket {
        name: name.to_string(),
        position: pos,
        rotation_deg: rot_deg,
        bone: parent_bone.clone(),
        world_axes: None,
    });
    let m_count = 1usize << mirror_axes.len();
    for mask in 1..m_count {
        let mut ms = Vec3::ONE;
        let (mut fx, mut fy, mut fz) = (false, false, false);
        for (bit, &axis) in mirror_axes.iter().enumerate() {
            if (mask & (1 << bit)) != 0 {
                match axis {
                    'x' => { ms.x = -1.0; fx = true; }
                    'y' => { ms.y = -1.0; fy = true; }
                    _ => { ms.z = -1.0; fz = true; }
                }
            }
        }
        let m_bone = if fx {
            parent_bone.as_ref().map(|b| {
                let mb = mirror_bone_name(b);
                if bone_map.contains_key(&mb) {
                    mb
                } else {
                    b.clone()
                }
            })
        } else {
            parent_bone.clone()
        };
        out.push(Socket {
            name: mirror_socket_name(name, fx, fy, fz),
            position: Vec3::new(pos.x * ms.x, pos.y * ms.y, pos.z * ms.z),
            rotation_deg: mirror_euler_xyz(rot_deg, ms),
            bone: m_bone,
            world_axes: None,
        });
    }
}

fn apply_spatial_deformers(mesh: &mut Mesh, flags: &CommonFlags) {
    let smooth_any = flags.smooth || flags.weighted_normals.is_some();
    if let Some(ref tp) = flags.taper {
        mesh.apply_taper(tp.scale_end, tp.along, smooth_any);
    }
    if let Some(ref sh) = flags.shear {
        mesh.apply_shear(sh.amount, sh.along, sh.toward, smooth_any);
    }
    if let Some(ref tw) = flags.twist {
        mesh.apply_twist(tw.deg, tw.axis, smooth_any);
    }
    if let Some(ref bd) = flags.bend {
        mesh.apply_bend(bd.deg, bd.along, bd.toward, smooth_any);
    }
}

fn apply_deformers(mesh: &mut Mesh, flags: &CommonFlags) {
    let smooth_any = flags.smooth || flags.weighted_normals.is_some();
    if flags.subdiv > 0 {
        apply_catmull_clark(mesh, flags.subdiv, flags.crease, smooth_any);
    }
    apply_spatial_deformers(mesh, flags);
    if let Some(power) = flags.weighted_normals {
        mesh.compute_weighted_normals(power);
    }
}

/// Apply deformers, symmetry-plane mirror welding, subdivision, smooth/weighted normals, anchoring,
/// and instancing in the geometrically exact order.
/// When `m=x|y|z|xz` is combined with `subdiv=` or `sm=1`/`wn=1`, mirrors are expanded and symmetry-plane
/// vertices (`|coord| <= 1e-4`) are welded *before* Catmull-Clark subdivision and smooth normal calculation
/// so the centerline becomes a true manifold interior edge with zero ridge or split normals!
#[allow(clippy::too_many_arguments)]
fn finalize_and_emit(
    out: &mut Mesh,
    mut local: Mesh,
    pos: Vec3,
    default_anchor: Anchor,
    flags: &CommonFlags,
    tag: Option<&str>,
    bones: &[Bone],
    bone_map: &HashMap<String, u16>,
    lineno: usize,
) -> Result<(), String> {
    let pre_mirror = !flags.mirror.is_empty()
        && (flags.subdiv > 0 || flags.smooth || flags.weighted_normals.is_some())
        && flags.repeat.is_none()
        && flags.radial.is_none()
        && flags.curve_repeat.is_none();

    if pre_mirror {
        let is_identity_trs = pos.len_sq() < 1e-10
            && flags.rot.len_sq() < 1e-10
            && (flags.scale - Vec3::ONE).len_sq() < 1e-10;
        if !is_identity_trs {
            apply_spatial_deformers(&mut local, flags);
        }
        let anchor = flags.anchor.as_ref().unwrap_or(&default_anchor);
        let shift = compute_anchor_shift(&local, anchor);
        if shift.len_sq() > 1e-10 {
            local.translate(shift);
        }

        // Expand mirrors (with L/R bone swapping & mirrored socket renaming) into one unified mesh
        let mut unified = Mesh::new();
        emit_instanced(&mut unified, &local, pos, flags, None, bones, bone_map, lineno)?;
        // Weld coincident vertices along symmetry planes and drop hidden internal mirror-plane faces
        unified.weld_symmetry_plane(&flags.mirror, 1e-4);

        let smooth_any = flags.smooth || flags.weighted_normals.is_some();
        if flags.subdiv > 0 {
            apply_catmull_clark(&mut unified, flags.subdiv, flags.crease, smooth_any);
        }
        if is_identity_trs {
            apply_spatial_deformers(&mut unified, flags);
        }
        if let Some(power) = flags.weighted_normals {
            unified.compute_weighted_normals(power);
        } else if flags.smooth && flags.subdiv == 0 {
            unified.compute_smooth_normals();
        }

        out.append_transformed(&unified, Mat4::IDENTITY, tag);
        return Ok(());
    }

    if flags.smooth && flags.weighted_normals.is_none() && flags.subdiv == 0 {
        local.compute_smooth_normals();
    }
    apply_deformers(&mut local, flags);

    let anchor = flags.anchor.as_ref().unwrap_or(&default_anchor);
    let shift = compute_anchor_shift(&local, anchor);
    if shift.len_sq() > 1e-10 {
        local.translate(shift);
    }

    emit_instanced(out, &local, pos, flags, tag, bones, bone_map, lineno)
}

fn compute_anchor_shift(mesh: &Mesh, anchor: &Anchor) -> Vec3 {
    let bb = mesh.compute_bounds();
    if !bb.is_valid() {
        return Vec3::ZERO;
    }
    match anchor {
        Anchor::Origin => Vec3::ZERO,
        Anchor::Center => -bb.center(),
        Anchor::Bottom => Vec3::new(0.0, -bb.min.y, 0.0),
        Anchor::Top => Vec3::new(0.0, -bb.max.y, 0.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_instanced(
    out: &mut Mesh,
    local: &Mesh,
    pos: Vec3,
    flags: &CommonFlags,
    tag: Option<&str>,
    bones: &[Bone],
    bone_map: &HashMap<String, u16>,
    lineno: usize,
) -> Result<(), String> {
    let explicit_bone = if let Some(ref bname) = flags.bone {
        let idx = *bone_map.get(bname).ok_or_else(|| {
            format!("line {lineno}: unknown bone '{bname}' (define it inside `skel ... end`)")
        })?;
        Some(idx)
    } else {
        None
    };

    let base_trs = Mat4::from_trs(pos, flags.rot, flags.scale);

    // Step 1: Collect linear repeat, radial array, or curve-repeat (`crep=`) matrices
    let mut instances: Vec<Mat4> = Vec::new();
    if let Some(ref cr) = flags.curve_repeat {
        let frames = sample_curve_frames_arc_length(&cr.pts, &cr.pins, cr.count.max(1));
        for (cpos, right, up, tan) in frames {
            let local_rs = Mat4::from_trs(Vec3::ZERO, flags.rot, flags.scale);
            let m = if cr.align {
                let basis = Mat4 {
                    m: [
                        [right.x, right.y, right.z, 0.0],
                        [up.x, up.y, up.z, 0.0],
                        [tan.x, tan.y, tan.z, 0.0],
                        [pos.x + cpos.x, pos.y + cpos.y, pos.z + cpos.z, 1.0],
                    ],
                };
                basis.mul(local_rs)
            } else {
                Mat4::translation(pos + cpos).mul(local_rs)
            };
            instances.push(m);
        }
    } else if let Some(ref rep) = flags.repeat {
        for i in 0..rep.count.max(1) {
            let fi = i as f32;
            let t = Mat4::from_trs(pos + rep.step * fi, flags.rot + rep.rot_step * fi, flags.scale);
            instances.push(t);
        }
    } else if let Some(ref rad) = flags.radial {
        let n = rad.count.max(1);
        for i in 0..n {
            let ang = rad.start_deg + 360.0 * (i as f32) / (n as f32);
            let a = ang.to_radians();
            let (s, c) = a.sin_cos();
            let (offset, rot_mat) = match rad.axis {
                'x' => (Vec3::new(0.0, rad.radius * c, -rad.radius * s), Mat4::rot_x(ang)),
                'z' => (Vec3::new(rad.radius * c, rad.radius * s, 0.0), Mat4::rot_z(ang)),
                _ => (Vec3::new(rad.radius * c, 0.0, -rad.radius * s), Mat4::rot_y(ang)),
            };
            let m = Mat4::translation(pos + offset)
                .mul(rot_mat)
                .mul(Mat4::from_trs(Vec3::ZERO, flags.rot, flags.scale));
            instances.push(m);
        }
    } else {
        instances.push(base_trs);
    }

    // Step 2: Compose mirror reflections across parent origin planes (tracking X/Y/Z mirror for bone & socket renaming!)
    let mut mirror_mats: Vec<(Mat4, bool, bool, bool)> = vec![(Mat4::IDENTITY, false, false, false)];
    for &ax in &flags.mirror {
        let (refl, ix, iy, iz) = match ax {
            'x' => (Mat4::scale(Vec3::new(-1.0, 1.0, 1.0)), true, false, false),
            'y' => (Mat4::scale(Vec3::new(1.0, -1.0, 1.0)), false, true, false),
            'z' => (Mat4::scale(Vec3::new(1.0, 1.0, -1.0)), false, false, true),
            _ => continue,
        };
        let cur = mirror_mats.clone();
        for (mm, mx, my, mz) in cur {
            mirror_mats.push((refl.mul(mm), mx ^ ix, my ^ iy, mz ^ iz));
        }
    }

    let multi_inst = instances.len() > 1;
    for &(mm, flip_x, flip_y, flip_z) in &mirror_mats {
        for (inst_idx, inst) in instances.iter().enumerate() {
            let start_len = out.tris.len();
            let start_socks = out.sockets.len();
            out.append_transformed(local, mm.mul(*inst), tag);
            for t in &mut out.tris[start_len..] {
                if let Some(eb) = explicit_bone {
                    t.rigid_bone = Some(eb);
                }
                if flip_x {
                    if let Some(bi) = t.rigid_bone {
                        if let Some(b) = bones.get(bi as usize) {
                            let mir_name = mirror_bone_name(&b.name);
                            if let Some(&mbi) = bone_map.get(&mir_name) {
                                t.rigid_bone = Some(mbi);
                            }
                        }
                    }
                }
            }
            for s in &mut out.sockets[start_socks..] {
                if multi_inst {
                    s.name = format!("{}_{}", s.name, inst_idx);
                }
                if flip_x || flip_y || flip_z {
                    s.name = mirror_socket_name(&s.name, flip_x, flip_y, flip_z);
                }
                if flip_x {
                    if let Some(ref b) = s.bone {
                        let mb = mirror_bone_name(b);
                        if bone_map.contains_key(&mb) {
                            s.bone = Some(mb);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn parse_flags(tokens: &[String], env: &ExprEnv, lineno: usize) -> Result<CommonFlags, String> {
    let mut f = CommonFlags::default();
    for tok in tokens {
        let Some((k, v)) = tok.split_once('=') else {
            continue;
        };
        match k {
            "r" | "rot" => {
                let vals = env.eval_list_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                if vals.len() != 3 {
                    return Err(format!("line {lineno}: rot expects rx,ry,rz"));
                }
                f.rot = Vec3::new(vals[0], vals[1], vals[2]);
            }
            "s" | "scale" => {
                let vals = env.eval_list_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                f.scale = match vals.as_slice() {
                    [u] => Vec3::new(*u, *u, *u),
                    [x, y, z] => Vec3::new(*x, *y, *z),
                    _ => return Err(format!("line {lineno}: scale expects scalar or sx,sy,sz")),
                };
            }
            "a" | "anchor" => {
                f.anchor = Some(match v.to_ascii_lowercase().as_str() {
                    "c" | "center" => Anchor::Center,
                    "b" | "bot" | "bottom" => Anchor::Bottom,
                    "t" | "top" => Anchor::Top,
                    "o" | "origin" => Anchor::Origin,
                    _ => return Err(format!("line {lineno}: unknown anchor '{v}' (use c|b|t|o)")),
                });
            }
            "m" | "mirror" => {
                for ch in v.to_ascii_lowercase().chars() {
                    if (ch == 'x' || ch == 'y' || ch == 'z') && !f.mirror.contains(&ch) {
                        f.mirror.push(ch);
                    }
                }
            }
            "sm" | "smooth" => {
                let vl = v.to_ascii_lowercase();
                if matches!(vl.as_str(), "w" | "wn" | "weighted") {
                    f.weighted_normals = Some(4.0);
                    f.smooth = true;
                } else {
                    f.smooth = vl == "1" || vl == "true";
                }
            }
            "wn" | "weighted" => {
                let vl = v.to_ascii_lowercase();
                if vl == "0" || vl == "false" || vl == "no" {
                    f.weighted_normals = None;
                } else if vl == "1" || vl == "true" || vl == "yes" {
                    f.weighted_normals = Some(4.0);
                } else {
                    let p = env.eval_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                    if p > 0.0 {
                        f.weighted_normals = Some(p.clamp(1.0, 12.0));
                    } else {
                        f.weighted_normals = None;
                    }
                }
            }
            "bone" | "jnt" => {
                f.bone = Some(v.strip_prefix('@').unwrap_or(v).to_string());
            }
            "bend" => {
                let parts: Vec<&str> = v.split(':').collect();
                if parts.len() < 2 {
                    return Err(format!("line {lineno}: bend expects deg:axis[:toward]"));
                }
                let deg = env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?;
                let along = parts[1].chars().next().unwrap_or('y').to_ascii_lowercase();
                let toward = parts
                    .get(2)
                    .and_then(|s| s.chars().next())
                    .map(|c| c.to_ascii_lowercase())
                    .unwrap_or_else(|| if along == 'z' { 'y' } else { 'z' });
                f.bend = Some(BendSpec { deg, along, toward });
            }
            "twist" => {
                let parts: Vec<&str> = v.split(':').collect();
                if parts.len() < 2 {
                    return Err(format!("line {lineno}: twist expects deg:axis"));
                }
                let deg = env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?;
                let axis = parts[1].chars().next().unwrap_or('y').to_ascii_lowercase();
                f.twist = Some(TwistSpec { deg, axis });
            }
            "shear" => {
                // shear=<amt>:<along>:<toward>
                let parts: Vec<&str> = v.split(':').collect();
                if parts.len() < 3 {
                    return Err(format!("line {lineno}: shear expects amt:along:toward"));
                }
                let amount = env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?;
                let along = parts[1].chars().next().unwrap_or('y').to_ascii_lowercase();
                let toward = parts[2].chars().next().unwrap_or('z').to_ascii_lowercase();
                f.shear = Some(ShearSpec { amount, along, toward });
            }
            "taper" => {
                // taper=<s|s0,s1>:<along>
                let parts: Vec<&str> = v.split(':').collect();
                if parts.len() < 2 {
                    return Err(format!("line {lineno}: taper expects scale_end:along (or s0,s1:along)"));
                }
                let vals = env.eval_list_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?;
                let scale_end = match vals.as_slice() {
                    [u] => Vec2::new(*u, *u),
                    [a, b] => Vec2::new(*a, *b),
                    _ => return Err(format!("line {lineno}: taper scale expects scalar or s0,s1")),
                };
                let along = parts[1].chars().next().unwrap_or('y').to_ascii_lowercase();
                f.taper = Some(TaperSpec { scale_end, along });
            }
            "subdiv" | "sd" => {
                let lv = env.eval_f32(v).map_err(|e| format!("line {lineno}: {e}"))?;
                f.subdiv = lv.round().clamp(0.0, 3.0) as u32;
            }
            "crease" => {
                for item in v.split(',') {
                    let it = item.trim().to_ascii_lowercase();
                    if it.is_empty() {
                        continue;
                    }
                    if it == "mat" || it == "material" {
                        f.crease.material = true;
                    } else {
                        let deg = env.eval_f32(&it).map_err(|e| format!("line {lineno}: {e}"))?;
                        f.crease.angle_deg = Some(deg.clamp(1.0, 179.0));
                    }
                }
            }
            "crep" => {
                // crep=<N>:<x0:y0:z0,x1:y1:z1,...>[:align=0|1]
                let (cnt_str, rest) = v.split_once(':').ok_or_else(|| {
                    format!("line {lineno}: crep expects N:x0:y0:z0,x1:y1:z1,...[:align=0|1]")
                })?;
                let count = env
                    .eval_f32(cnt_str)
                    .map_err(|e| format!("line {lineno}: {e}"))?
                    .round()
                    .max(1.0) as usize;
                let (pts_str, align) = if let Some((p, al)) = rest.rsplit_once(":align=") {
                    let a = al != "0" && !al.eq_ignore_ascii_case("false") && !al.eq_ignore_ascii_case("no");
                    (p, a)
                } else {
                    (rest, true)
                };
                let mut pts = Vec::new();
                let mut pins = Vec::new();
                for item in split_top_level(pts_str, ',') {
                    let trimmed = item.trim();
                    let (pinned, clean) = match trimmed.strip_prefix('!') {
                        Some(r) => (true, r),
                        None => (false, trimmed),
                    };
                    let parts: Vec<&str> = clean.split(':').collect();
                    if parts.len() != 3 {
                        return Err(format!("line {lineno}: crep point expects x:y:z, got '{item}'"));
                    }
                    let x = env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?;
                    let y = env.eval_f32(parts[1]).map_err(|e| format!("line {lineno}: {e}"))?;
                    let z = env.eval_f32(parts[2]).map_err(|e| format!("line {lineno}: {e}"))?;
                    pts.push(Vec3::new(x, y, z));
                    pins.push(pinned);
                }
                if pts.len() < 2 {
                    return Err(format!("line {lineno}: crep requires at least 2 curve points"));
                }
                f.curve_repeat = Some(CurveRepeatSpec { count, pts, pins, align });
            }
            "rep" => {
                // rep=N:dx,dy,dz[:rx,ry,rz]
                let parts: Vec<&str> = v.split(':').collect();
                if parts.len() < 2 {
                    return Err(format!("line {lineno}: rep expects N:dx,dy,dz[:rx,ry,rz]"));
                }
                let count = env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?.round().max(1.0) as usize;
                let step_v = env.eval_list_f32(parts[1]).map_err(|e| format!("line {lineno}: {e}"))?;
                if step_v.len() != 3 {
                    return Err(format!("line {lineno}: rep step expects dx,dy,dz"));
                }
                let rot_step = if let Some(rs) = parts.get(2) {
                    let rv = env.eval_list_f32(rs).map_err(|e| format!("line {lineno}: {e}"))?;
                    if rv.len() != 3 {
                        return Err(format!("line {lineno}: rep rotStep expects rx,ry,rz"));
                    }
                    Vec3::new(rv[0], rv[1], rv[2])
                } else {
                    Vec3::ZERO
                };
                f.repeat = Some(RepeatSpec {
                    count,
                    step: Vec3::new(step_v[0], step_v[1], step_v[2]),
                    rot_step,
                });
            }
            "rad" => {
                // rad=N:R[:axis][:startDeg]
                let parts: Vec<&str> = v.split(':').collect();
                if parts.len() < 2 {
                    return Err(format!("line {lineno}: rad expects N:R[:axis][:startDeg]"));
                }
                let count = env.eval_f32(parts[0]).map_err(|e| format!("line {lineno}: {e}"))?.round().max(1.0) as usize;
                let radius = env.eval_f32(parts[1]).map_err(|e| format!("line {lineno}: {e}"))?;
                let axis = parts
                    .get(2)
                    .and_then(|s| s.chars().next())
                    .map(|c| c.to_ascii_lowercase())
                    .unwrap_or('y');
                let start_deg = if let Some(sd) = parts.get(3) {
                    env.eval_f32(sd).map_err(|e| format!("line {lineno}: {e}"))?
                } else {
                    0.0
                };
                f.radial = Some(RadialSpec {
                    count,
                    radius,
                    axis,
                    start_deg,
                });
            }
            "grad" | "gradient" => {
                f.grad = Some(parse_grad_spec(v, env, lineno)?);
            }
            "boxuv" => {
                let sc = parse_vec2_or_scalar_env(v, env, lineno)?;
                f.box_uv = Some(BoxUvSpec {
                    space: BoxUvSpace::World,
                    scale: sc,
                });
            }
            "uvproj" => {
                if let Some(bspec) = try_parse_box_uv_spec(v, env, lineno)? {
                    f.box_uv = Some(bspec);
                } else {
                    f.extras.insert(k.to_string(), v.to_string());
                }
            }
            "uv" => {
                if let Some(bspec) = try_parse_box_uv_spec(v, env, lineno)? {
                    f.box_uv = Some(bspec);
                } else {
                    f.extras.insert(k.to_string(), v.to_string());
                }
            }
            "fc" => {
                for pair in v.split(',') {
                    if let Some((fk, mv)) = pair.split_once(':') {
                        f.face_colors.push((fk.to_ascii_lowercase(), mv.to_string()));
                    }
                }
            }
            "ov" => {
                for pair in v.split(',') {
                    if let Some((old_m, new_m)) = pair.split_once(':') {
                        f.color_overrides
                            .insert(old_m.to_ascii_lowercase(), new_m.to_string());
                    }
                }
            }
            _ => {
                f.extras.insert(k.to_string(), v.to_string());
            }
        }
    }
    Ok(f)
}

fn parse_vec2_or_scalar_env(s: &str, env: &ExprEnv, lineno: usize) -> Result<Vec2, String> {
    let vals = env.eval_list_f32(s).map_err(|e| format!("line {lineno}: {e}"))?;
    match vals.as_slice() {
        [u] => Ok(Vec2::new(*u, *u)),
        [a, b] => Ok(Vec2::new(*a, *b)),
        _ => Err(format!("line {lineno}: expected scalar or sx,sy in '{s}'")),
    }
}

/// Parse `grad=[-]x|y|z|r[:t0..t1]` or `grad=none|flat|off`.
fn parse_grad_spec(v: &str, env: &ExprEnv, lineno: usize) -> Result<GradSpec, String> {
    let (axis_str, range_opt) = match v.split_once(':') {
        Some((a, r)) => (a.trim(), Some(r.trim())),
        None => (v.trim(), None),
    };
    let axis = match axis_str.to_ascii_lowercase().as_str() {
        "none" | "flat" | "off" | "0" => GradAxis::None,
        "y" | "+y" | "up" | "v" => GradAxis::PosY,
        "-y" | "down" => GradAxis::NegY,
        "x" | "+x" => GradAxis::PosX,
        "-x" => GradAxis::NegX,
        "z" | "+z" => GradAxis::PosZ,
        "-z" => GradAxis::NegZ,
        "r" | "+r" | "rad" | "radial" => GradAxis::RadOut,
        "-r" | "-rad" | "-radial" => GradAxis::RadIn,
        _ => {
            return Err(format!(
                "line {lineno}: unknown grad axis '{axis_str}' (use [-]x|y|z|r[:t0..t1] or none)"
            ))
        }
    };
    let (t0, t1) = if let Some(rstr) = range_opt {
        if let Some((a, b)) = rstr.split_once("..") {
            let v0 = env.eval_f32(a.trim()).map_err(|e| format!("line {lineno}: {e}"))?;
            let v1 = env.eval_f32(b.trim()).map_err(|e| format!("line {lineno}: {e}"))?;
            (v0.clamp(0.0, 1.0), v1.clamp(0.0, 1.0))
        } else {
            return Err(format!(
                "line {lineno}: grad range expects t0..t1 (e.g. grad=y:0.2..0.9), got '{rstr}'"
            ));
        }
    } else {
        (0.0, 1.0)
    };
    Ok(GradSpec { axis, t0, t1 })
}

/// Parse `uv=box[:scale]`, `uv=world[:scale]`, `uv=local[:scale]`, `uv=cube[:scale]` (returns `Ok(None)` if not a box mode).
fn try_parse_box_uv_spec(v: &str, env: &ExprEnv, lineno: usize) -> Result<Option<BoxUvSpec>, String> {
    let (mode_str, scale_opt) = match v.split_once(':') {
        Some((m, s)) => (m.trim(), Some(s.trim())),
        None => (v.trim(), None),
    };
    let space = match mode_str.to_ascii_lowercase().as_str() {
        "box" | "cube" | "world" => BoxUvSpace::World,
        "local" | "box_local" | "lbox" => BoxUvSpace::Local,
        _ => return Ok(None),
    };
    let scale = if let Some(sstr) = scale_opt {
        parse_vec2_or_scalar_env(sstr, env, lineno)?
    } else {
        Vec2::new(1.0, 1.0)
    };
    Ok(Some(BoxUvSpec { space, scale }))
}

/// Project gradient-swatch triangles along `spec` (or automatic `+Y` when `auto_default == true`).
/// Non-gradient swatches and `tex` materials are untouched.
fn apply_grad_to_mesh(mesh: &mut Mesh, palette: &Palette, explicit: Option<GradSpec>, auto_default: bool) {
    if mesh.tris.is_empty() || !palette.has_gradients() {
        return;
    }
    let spec = match explicit {
        Some(s) if s.axis == GradAxis::None => {
            // Reset any gradient swatches to their midpoint UV
            for t in &mut mesh.tris {
                if t.tex_id.is_none() {
                    if let Some(sid) = t.swatch_id {
                        if let Some(sw) = palette.swatch(sid) {
                            if sw.is_gradient() {
                                t.uv = sw.uv;
                                t.uv_b = sw.uv;
                                t.uv_c = sw.uv;
                            }
                        }
                    }
                }
            }
            return;
        }
        Some(s) => s,
        None if auto_default => GradSpec {
            axis: GradAxis::PosY,
            t0: 0.0,
            t1: 1.0,
        },
        None => return,
    };

    // Compute bounds across all gradient-swatch triangles in this mesh/group
    let mut bb = Aabb::empty();
    let mut any_grad = false;
    for t in &mesh.tris {
        if t.tex_id.is_none() {
            if let Some(sid) = t.swatch_id {
                if palette.swatch(sid).map(|sw| sw.is_gradient()).unwrap_or(false) {
                    bb.expand(t.a);
                    bb.expand(t.b);
                    bb.expand(t.c);
                    any_grad = true;
                }
            }
        }
    }
    if !any_grad || !bb.is_valid() {
        return;
    }

    let center = bb.center();
    let max_rad = if matches!(spec.axis, GradAxis::RadOut | GradAxis::RadIn) {
        let mut mr = 0.0f32;
        for t in &mesh.tris {
            if t.tex_id.is_none() {
                if let Some(sid) = t.swatch_id {
                    if palette.swatch(sid).map(|sw| sw.is_gradient()).unwrap_or(false) {
                        mr = mr
                            .max((t.a - center).len())
                            .max((t.b - center).len())
                            .max((t.c - center).len());
                    }
                }
            }
        }
        mr.max(1e-4)
    } else {
        1.0
    };

    let sx = (bb.max.x - bb.min.x).max(1e-4);
    let sy = (bb.max.y - bb.min.y).max(1e-4);
    let sz = (bb.max.z - bb.min.z).max(1e-4);

    let eval_u = |p: Vec3| -> f32 {
        match spec.axis {
            GradAxis::PosX => ((p.x - bb.min.x) / sx).clamp(0.0, 1.0),
            GradAxis::NegX => (1.0 - (p.x - bb.min.x) / sx).clamp(0.0, 1.0),
            GradAxis::PosY => ((p.y - bb.min.y) / sy).clamp(0.0, 1.0),
            GradAxis::NegY => (1.0 - (p.y - bb.min.y) / sy).clamp(0.0, 1.0),
            GradAxis::PosZ => ((p.z - bb.min.z) / sz).clamp(0.0, 1.0),
            GradAxis::NegZ => (1.0 - (p.z - bb.min.z) / sz).clamp(0.0, 1.0),
            GradAxis::RadOut => ((p - center).len() / max_rad).clamp(0.0, 1.0),
            GradAxis::RadIn => (1.0 - (p - center).len() / max_rad).clamp(0.0, 1.0),
            GradAxis::None => 0.5,
        }
    };

    for t in &mut mesh.tris {
        if t.tex_id.is_some() {
            continue;
        }
        let Some(sid) = t.swatch_id else {
            continue;
        };
        let Some(sw) = palette.swatch(sid) else {
            continue;
        };
        if !sw.is_gradient() {
            continue;
        }
        let map_p = |p: Vec3| -> Vec2 {
            let u = eval_u(p);
            let gt = (spec.t0 + (spec.t1 - spec.t0) * u).clamp(0.0, 1.0);
            sw.uv_at(gt, palette.cols, palette.rows, palette.width, palette.height)
        };
        t.uv = map_p(t.a);
        t.uv_b = map_p(t.b);
        t.uv_c = map_p(t.c);
    }
}

/// Apply Blender-style 6-axis Cube/Box UV projection to all textured triangles in `tris`.
/// - `BoxUvSpace::World`: aligns seamlessly in world/parent space across adjacent walls, pilasters, and CSG cutouts.
/// - `BoxUvSpace::Local`: anchors to the local textured bounding box origin.
fn apply_box_uvs_slice(
    tris: &mut [crate::mesh::geom::Triangle],
    textures: &[TexMaterial],
    default_tex: Option<u16>,
    spec: BoxUvSpec,
    flags: &CommonFlags,
    env: &ExprEnv,
    lineno: usize,
) -> Result<(), String> {
    if tris.is_empty() {
        return Ok(());
    }
    let extra_scale = match flags.extras.get("uvs") {
        Some(s) => parse_vec2_or_scalar_env(s, env, lineno)?,
        None => Vec2::new(1.0, 1.0),
    };
    let uvs = Vec2::new(spec.scale.x * extra_scale.x, spec.scale.y * extra_scale.y);
    let uvo = match flags.extras.get("uvo") {
        Some(s) => {
            let v = env.eval_list_f32(s).map_err(|e| format!("line {lineno}: {e}"))?;
            if v.len() != 2 {
                return Err(format!("line {lineno}: uvo expects ou,ov"));
            }
            Vec2::new(v[0], v[1])
        }
        None => Vec2::ZERO,
    };
    let uvr_deg = match flags.extras.get("uvr") {
        Some(s) => env.eval_f32(s).map_err(|e| format!("line {lineno}: {e}"))?,
        None => 0.0,
    };
    let (rs, rc) = uvr_deg.to_radians().sin_cos();

    let finalize = |u: f32, v: f32| -> Vec2 {
        let su = u * uvs.x + uvo.x;
        let sv = v * uvs.y + uvo.y;
        if uvr_deg.abs() > 1e-4 {
            Vec2::new(su * rc - sv * rs, su * rs + sv * rc)
        } else {
            Vec2::new(su, sv)
        }
    };

    let (ox, oy, oz) = if spec.space == BoxUvSpace::Local {
        let mut bb = Aabb::empty();
        for t in tris.iter() {
            if t.tex_id.or(default_tex).is_some() {
                bb.expand(t.a);
                bb.expand(t.b);
                bb.expand(t.c);
            }
        }
        if bb.is_valid() {
            (bb.min.x, bb.max.y, bb.min.z)
        } else {
            (0.0, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0)
    };

    for t in tris.iter_mut() {
        if t.tex_id.is_none() {
            if let Some(dt) = default_tex {
                t.tex_id = Some(dt);
            } else {
                continue;
            }
        }
        let Some(tid) = t.tex_id else {
            continue;
        };
        let Some(tm) = textures.get(tid as usize) else {
            continue;
        };
        let geo_n = (t.b - t.a).cross(t.c - t.a).normalized();
        let fn_v = if geo_n.len_sq() > 0.5 { geo_n } else { t.face_normal };
        let ax = fn_v.x.abs();
        let ay = fn_v.y.abs();
        let az = fn_v.z.abs();

        let map_pt = |p: Vec3| -> Vec2 {
            let (u_raw, v_raw) = if ay > ax && ay > az {
                // +Y top / -Y bottom
                let u = (p.x - ox) / tm.tile_w;
                let v = if fn_v.y >= 0.0 {
                    (p.z - oz) / tm.tile_h
                } else {
                    -(p.z - oz) / tm.tile_h
                };
                (u, v)
            } else if az >= ax {
                // +Z front / -Z back (brick courses run horizontally left-to-right, +Y upright)
                let u = if fn_v.z >= 0.0 {
                    (p.x - ox) / tm.tile_w
                } else {
                    -(p.x - ox) / tm.tile_w
                };
                let v = -(p.y - oy) / tm.tile_h;
                (u, v)
            } else {
                // +X right / -X left
                let u = if fn_v.x >= 0.0 {
                    -(p.z - oz) / tm.tile_w
                } else {
                    (p.z - oz) / tm.tile_w
                };
                let v = -(p.y - oy) / tm.tile_h;
                (u, v)
            };
            finalize(u_raw, v_raw)
        };

        t.uv = map_pt(t.a);
        t.uv_b = map_pt(t.b);
        t.uv_c = map_pt(t.c);
    }
    Ok(())
}

fn is_pri_block_start(lines: &[RawLine], idx: usize) -> bool {
    let Some(line) = lines.get(idx) else {
        return false;
    };
    let op = line.tokens[0].to_ascii_lowercase();
    if op != "pri" && op != "prism" {
        return false;
    }
    let mut k = idx + 1;
    while k < lines.len() {
        let next_op = lines[k].tokens[0].to_ascii_lowercase();
        if next_op.starts_with('$') {
            k += 1;
            continue;
        }
        return next_op == "hole";
    }
    false
}

fn collect_block(
    lines: &[RawLine],
    start: usize,
    open_lineno: usize,
    kind: &str,
) -> Result<(Vec<RawLine>, usize), String> {
    let mut body = Vec::new();
    let mut depth = 1usize;
    let mut i = start;
    while i < lines.len() {
        let op = lines[i].tokens[0].to_ascii_lowercase();
        if matches!(
            op.as_str(),
            "def" | "grp" | "col" | "node" | "anim" | "action" | "skel" | "rig" | "morph" | "shape"
                | "csg" | "sdf" | "meta" | "skin" | "hull" | "lattice" | "ffd"
        ) || is_pri_block_start(lines, i)
        {
            depth += 1;
            body.push(lines[i].clone());
        } else if op == "end" {
            depth -= 1;
            if depth == 0 {
                return Ok((body, i + 1));
            }
            body.push(lines[i].clone());
        } else {
            body.push(lines[i].clone());
        }
        i += 1;
    }
    Err(format!("unclosed '{kind}' block opened at line {open_lineno}"))
}

fn parse_var_line(tokens: &[String], env: &mut ExprEnv, lineno: usize) -> Result<(), String> {
    // Handles `$a=1.5 $b=$a*2` or `$a = 1.5 + 2`
    let joined = tokens.join(" ");
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for tok in tokens {
        if tok.starts_with('$') && tok.contains('=') && !cur.is_empty() {
            chunks.push(cur);
            cur = tok.clone();
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(tok);
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    let _ = joined;
    for chunk in chunks {
        let Some((lhs, rhs)) = chunk.split_once('=') else {
            return Err(format!("line {lineno}: invalid variable assignment '{chunk}'"));
        };
        let name = lhs.trim();
        let val = env
            .eval(rhs.trim())
            .map_err(|e| format!("line {lineno}: {e}"))?;
        env.set(name, val);
    }
    Ok(())
}

fn take_tag(args: &[String], idx: &mut usize) -> Option<String> {
    if let Some(tok) = args.get(*idx) {
        if let Some(name) = tok.strip_prefix('@') {
            *idx += 1;
            return Some(name.to_string());
        }
    }
    None
}

fn is_flag_token(tok: &str) -> bool {
    if let Some((k, _)) = tok.split_once('=') {
        !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    } else {
        false
    }
}

fn parse_index_range(s: &str, lineno: usize) -> Result<(usize, usize), String> {
    if let Some((a, b)) = s.split_once("..") {
        let start: usize = a
            .trim()
            .parse()
            .map_err(|_| format!("line {lineno}: invalid range start in '{s}'"))?;
        let end: usize = b
            .trim()
            .parse()
            .map_err(|_| format!("line {lineno}: invalid range end in '{s}'"))?;
        Ok((start, end.max(start + 1)))
    } else {
        let idx: usize = s
            .trim()
            .parse()
            .map_err(|_| format!("line {lineno}: invalid index '{s}'"))?;
        Ok((idx, idx + 1))
    }
}

fn is_mesh_op(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "box" | "cube" | "cyl" | "cone" | "cap" | "wdg" | "wedge" | "pyr" | "pyramid"
        | "ico" | "sphere" | "tor" | "torus" | "pri" | "prism" | "lat" | "lathe"
        | "tub" | "tube" | "lof" | "loft" | "ter" | "terrain" | "tri" | "quad"
        | "rib" | "ribbon" | "sweep" | "skin" | "hull" | "use" | "grp" | "node"
    )
}

fn is_sdf_prim(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "sph" | "sphere" | "ell" | "ellipsoid" | "cap" | "capsule"
        | "box" | "cube" | "cyl" | "cylinder" | "tor" | "torus"
    )
}

fn strip_mdl_comment(line: &str) -> &str {
    if let Some(i) = line.find('#') {
        &line[..i]
    } else {
        line
    }
}

fn tokenize_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch.is_whitespace() && !in_quotes {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(&s[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    if start <= s.len() {
        out.push(&s[start..]);
    }
    out
}

fn transform_quad_uvs(
    ua: Vec2,
    ub: Vec2,
    uc: Vec2,
    ud: Vec2,
    flags: &CommonFlags,
    env: &ExprEnv,
    lineno: usize,
) -> Result<(Vec2, Vec2, Vec2, Vec2), String> {
    let uvs = match flags.extras.get("uvs") {
        Some(s) => {
            let v = env.eval_list_f32(s).map_err(|e| format!("line {lineno}: {e}"))?;
            match v.as_slice() {
                [a] => Vec2::new(*a, *a),
                [a, b] => Vec2::new(*a, *b),
                _ => return Err(format!("line {lineno}: bad uvs='{s}'")),
            }
        }
        None => Vec2::new(1.0, 1.0),
    };
    let uvo = match flags.extras.get("uvo") {
        Some(s) => {
            let v = env.eval_list_f32(s).map_err(|e| format!("line {lineno}: {e}"))?;
            if v.len() != 2 {
                return Err(format!("line {lineno}: bad uvo='{s}'"));
            }
            Vec2::new(v[0], v[1])
        }
        None => Vec2::ZERO,
    };
    let uvr = flags
        .extras
        .get("uvr")
        .map(|s| env.eval_f32(s))
        .transpose()
        .map_err(|e| format!("line {lineno}: {e}"))?
        .unwrap_or(0.0);
    let rot_steps = ((uvr / 90.0).round() as i32).rem_euclid(4);
    let mut pts = [ua, ub, uc, ud];
    for _ in 0..rot_steps {
        pts = [pts[3], pts[0], pts[1], pts[2]];
    }
    for p in &mut pts {
        p.x = p.x * uvs.x + uvo.x;
        p.y = p.y * uvs.y + uvo.y;
    }
    Ok((pts[0], pts[1], pts[2], pts[3]))
}

fn rgba_to_rgb(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    rgb
}

fn substitute_def_tokens(lines: &[RawLine], subs: &HashMap<String, String>) -> Vec<RawLine> {
    lines
        .iter()
        .map(|l| RawLine {
            lineno: l.lineno,
            tokens: l.tokens.iter().map(|t| substitute_param_str(t, subs)).collect(),
        })
        .collect()
}

fn substitute_param_str(tok: &str, subs: &HashMap<String, String>) -> String {
    if !tok.contains('$') {
        return tok.to_string();
    }
    let bytes = tok.as_bytes();
    let mut out = String::with_capacity(tok.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'$' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                if let Some(rel_end) = tok[i + 2..].find('}') {
                    let key = tok[i + 2..i + 2 + rel_end].to_ascii_lowercase();
                    if let Some(val) = subs.get(&key) {
                        out.push_str(val);
                        i = i + 2 + rel_end + 1;
                        continue;
                    }
                }
            } else {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                {
                    end += 1;
                }
                if end > start {
                    let key = tok[start..end].to_ascii_lowercase();
                    if let Some(val) = subs.get(&key) {
                        out.push_str(val);
                        i = end;
                        continue;
                    }
                }
            }
        }
        let ch = tok[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_tex_alpha_mode(s: &str, lineno: usize) -> Result<TexAlphaMode, String> {
    let low = s.to_ascii_lowercase();
    if low == "opaque" || low == "0" || low == "none" {
        Ok(TexAlphaMode::Opaque)
    } else if low == "blend" || low == "1" || low == "true" {
        Ok(TexAlphaMode::Blend)
    } else if low == "mask" || low == "cutout" {
        Ok(TexAlphaMode::Mask(0.5))
    } else if let Some(rest) = low.strip_prefix("mask:") {
        let cutoff: f32 = rest
            .parse()
            .map_err(|_| format!("line {lineno}: bad alpha mask cutoff '{rest}'"))?;
        Ok(TexAlphaMode::Mask(cutoff.clamp(0.01, 0.99)))
    } else {
        Err(format!(
            "line {lineno}: unknown alpha mode '{s}' (use opaque|blend|mask[:cutoff])"
        ))
    }
}

fn load_svg_tex_material(
    name: &str,
    path: &Path,
    res_override: Option<u32>,
) -> Result<TexMaterial, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read SVG '{}': {e}", path.display()))?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or(name);
    let doc = parse_svg(&text, stem)?;
    if !doc.is_ok() {
        return Err(format!(
            "SVG '{}' validation failed: {}",
            path.display(),
            doc.errors.join("; ")
        ));
    }
    let mut opts = SvgRenderOptions::for_doc(&doc);
    if let Some(r) = res_override {
        let aspect = (doc.width / doc.height.max(1.0)).clamp(0.0625, 16.0);
        if aspect >= 1.0 {
            opts.width = r.max(16);
            opts.height = ((r as f64 / aspect).round() as u32).max(16);
        } else {
            opts.height = r.max(16);
            opts.width = ((r as f64 * aspect).round() as u32).max(16);
        }
    }
    let png_bytes = render_svg_png(&doc, &opts);
    let dec = decode_png(&png_bytes)?;
    Ok(TexMaterial {
        name: name.to_string(),
        width: dec.width,
        height: dec.height,
        tile_w: 1.0,
        tile_h: 1.0,
        basecolor_rgba: dec.rgba,
        normal_rgb: None,
        orm_rgb: None,
        basecolor_png: png_bytes,
        normal_png: None,
        orm_png: None,
        alpha_mode: TexAlphaMode::Blend,
        double_sided: false,
        emissive_strength: 0.0,
        roughness: 0.45,
        metallic: 0.0,
        clamp_uv: true,
    })
}

fn load_tex_material_for_mdl(
    name: &str,
    path: &Path,
    res_override: Option<u32>,
) -> Result<TexMaterial, String> {
    let ext_low = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    if ext_low == "svg" {
        return load_svg_tex_material(name, path, res_override);
    }

    if ext_low == "tex" || ext_low == "ptex" {
        let baked = if ext_low == "ptex" {
            let mut spec = crate::ptex::load_ptex_file(path)?;
            if let Some(r) = res_override {
                spec.size = (r as usize).clamp(16, 4096);
            }
            let out = crate::ptex::compile_ptex(&spec, &[])?;
            crate::tex::ptex_to_baked(&out)
        } else {
            let mut spec = load_tex_file(path)?;
            if let Some(r) = res_override {
                spec.width = r;
                spec.height = r;
            }
            bake_texture(&spec, None)?
        };
        let bc_png = baked.encode_basecolor_png();
        let nm_png = baked.encode_normal_png();
        let orm_png = baked.encode_orm_png();

        let mut bc_rgba = Vec::with_capacity(baked.width * baked.height * 4);
        for &c in &baked.albedo {
            let enc = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u8;
            bc_rgba.push(enc(c[0]));
            bc_rgba.push(enc(c[1]));
            bc_rgba.push(enc(c[2]));
            bc_rgba.push(255);
        }
        let mut nm_rgb = Vec::with_capacity(baked.width * baked.height * 3);
        for &n in &baked.normal {
            let enc = |v: f32| ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            nm_rgb.push(enc(n[0]));
            nm_rgb.push(enc(n[1]));
            nm_rgb.push(enc(n[2].max(0.0)));
        }
        let mut orm_rgb = Vec::with_capacity(baked.width * baked.height * 3);
        for i in 0..(baked.width * baked.height) {
            orm_rgb.push((baked.ao[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            orm_rgb.push((baked.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8);
            orm_rgb.push((baked.metallic[i].clamp(0.0, 1.0) * 255.0).round() as u8);
        }

        return Ok(TexMaterial {
            name: name.to_string(),
            width: baked.width as u32,
            height: baked.height as u32,
            tile_w: baked.tile_w,
            tile_h: baked.tile_h,
            basecolor_rgba: bc_rgba,
            normal_rgb: Some(nm_rgb),
            orm_rgb: Some(orm_rgb),
            basecolor_png: bc_png,
            normal_png: Some(nm_png),
            orm_png: Some(orm_png),
            alpha_mode: TexAlphaMode::Opaque,
            double_sided: false,
            emissive_strength: 0.0,
            roughness: 0.85,
            metallic: 0.0,
            clamp_uv: false,
        });
    }

    // Load pre-baked PNG set (`<prefix>_basecolor.png`, optional `_normal.png`, `_orm.png`) or standalone `.png`
    let p_str = path.to_string_lossy();
    let (bc_path, nm_path, orm_path) = if p_str.ends_with(".png") {
        let pref = p_str
            .strip_suffix("_basecolor.png")
            .or_else(|| p_str.strip_suffix(".png"))
            .unwrap_or(&p_str);
        (
            path.to_path_buf(),
            PathBuf::from(format!("{pref}_normal.png")),
            PathBuf::from(format!("{pref}_orm.png")),
        )
    } else {
        (
            PathBuf::from(format!("{p_str}_basecolor.png")),
            PathBuf::from(format!("{p_str}_normal.png")),
            PathBuf::from(format!("{p_str}_orm.png")),
        )
    };

    let bc_png = std::fs::read(&bc_path)
        .map_err(|e| format!("failed to read texture basecolor '{}': {e}", bc_path.display()))?;
    let bc_dec = decode_png(&bc_png)?;

    let (nm_png, nm_rgb) = if nm_path.exists() {
        let bytes = std::fs::read(&nm_path)
            .map_err(|e| format!("failed to read normal map '{}': {e}", nm_path.display()))?;
        let dec = decode_png(&bytes)?;
        (Some(bytes), Some(rgba_to_rgb(&dec.rgba)))
    } else {
        (None, None)
    };

    let (orm_png, orm_rgb) = if orm_path.exists() {
        let bytes = std::fs::read(&orm_path)
            .map_err(|e| format!("failed to read ORM map '{}': {e}", orm_path.display()))?;
        let dec = decode_png(&bytes)?;
        (Some(bytes), Some(rgba_to_rgb(&dec.rgba)))
    } else {
        (None, None)
    };

    Ok(TexMaterial {
        name: name.to_string(),
        width: bc_dec.width,
        height: bc_dec.height,
        tile_w: 2.0,
        tile_h: 2.0,
        basecolor_rgba: bc_dec.rgba,
        normal_rgb: nm_rgb,
        orm_rgb,
        basecolor_png: bc_png,
        normal_png: nm_png,
        orm_png,
        alpha_mode: TexAlphaMode::Opaque,
        double_sided: false,
        emissive_strength: 0.0,
        roughness: 0.85,
        metallic: 0.0,
        clamp_uv: false,
    })
}
