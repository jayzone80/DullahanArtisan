use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use dullahan_artisan::common::math::{parse_hex_rgba, Vec3};
use dullahan_artisan::common::png::decode_png;
use dullahan_artisan::mesh::ao::bake_mesh_ao;
use dullahan_artisan::mesh::gltf::{export_glb, export_gltf_json};
use dullahan_artisan::mesh::lod::decimate_mesh_lod;
use dullahan_artisan::mesh::palette::Palette;
use dullahan_artisan::mesh::parser::load_and_compile_model_with_overrides;
use dullahan_artisan::mesh::render::{
    project_probe_points, render_anim_paths_png, render_anim_sheet_png, render_ref_overlay_png,
    render_to_png, render_turntable_png, sample_ref_color, solve_camera_pnp, ColorPickResult,
    CompareMode, FitLandmark, ProbePoint, RefImage, RenderMode, RenderOptions,
};
use dullahan_artisan::mesh::validator::{validate_file as validate_gltf_file, validate_glb_bytes, validate_gltf_json_str};
use dullahan_artisan::sfx::diagnostics::{analyze_wav, render_diagnostic_png};
use dullahan_artisan::sfx::engine::render_sound;
use dullahan_artisan::sfx::parser::load_sound_file;
use dullahan_artisan::sfx::wav::{read_wav, write_pcm16};
use dullahan_artisan::svg::parser::load_svg_file;
use dullahan_artisan::svg::raster::{render_svg_png, SvgRenderOptions};
use dullahan_artisan::terrain::mesher::{build_terrain_mesh, TerrainMeshOptions};
use dullahan_artisan::terrain::parser::load_terrain_file;
use dullahan_artisan::terrain::preview::render_terrain_preview_png;
use dullahan_artisan::terrain::sim::{build_from_heightmap_png, simulate_terrain};
use dullahan_artisan::ptex::{
    compile_ptex, format_grad_stops, load_ptex_file, sample_gradient_line_from_png,
    NormalConvention as PtexNormalConvention,
};
use dullahan_artisan::tex::bake::bake_texture;
use dullahan_artisan::tex::parser::{load_tex_file, NormalConvention};
use dullahan_artisan::tex::preview::render_tex_preview_png;
use dullahan_artisan::tex::ptex_to_baked;

/// Shadow `std::println!` so piped commands like `artisan ... | head -1` exit cleanly
/// with status 0 instead of panicking on `BrokenPipe` (`EPIPE`).
macro_rules! println {
    () => {{
        use std::io::Write;
        if let Err(e) = writeln!(std::io::stdout()) {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                std::process::exit(0);
            }
            panic!("failed printing to stdout: {e}");
        }
    }};
    ($($arg:tt)*) => {{
        use std::io::Write;
        if let Err(e) = writeln!(std::io::stdout(), $($arg)*) {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                std::process::exit(0);
            }
            panic!("failed printing to stdout: {e}");
        }
    }};
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    let res = match args[0].as_str() {
        "pal" | "palette" => cmd_pal(&args[1..]),
        "mesh" | "model" => cmd_mesh(&args[1..]),
        "sfx" | "audio" => cmd_sfx(&args[1..]),
        "svg" | "ui" => cmd_svg(&args[1..]),
        "terrain" | "ter" => cmd_terrain(&args[1..]),
        "tex" | "texture" | "bake" => cmd_tex(&args[1..]),
        "ptex" | "proc" => cmd_ptex(&args[1..]),
        "validate" | "val" => cmd_validate(&args[1..]),
        "spec" => cmd_spec(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (use: pal, mesh, sfx, svg, terrain, tex, ptex, validate, spec)")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERR {e}");
            ExitCode::FAILURE
        }
    }
}

fn ensure_parent(path: &Path) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)
                .map_err(|e| format!("failed to create directory '{}': {e}", p.display()))?;
        }
    }
    Ok(())
}

fn parse_crop_rect(s: &str) -> Result<[f32; 4], String> {
    let vals: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| format!("bad --crop '{s}' (expected u0,v0,u1,v1)"))?;
    if vals.len() != 4 {
        return Err(format!("bad --crop '{s}' (expected 4 floats u0,v0,u1,v1)"));
    }
    let [u0, v0, u1, v1] = [vals[0], vals[1], vals[2], vals[3]];
    if !(0.0..1.0).contains(&u0)
        || !(0.0..1.0).contains(&v0)
        || u1 <= u0
        || u1 > 1.0
        || v1 <= v0
        || v1 > 1.0
    {
        return Err(format!(
            "bad --crop '{s}' (require 0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1)"
        ));
    }
    Ok([u0, v0, u1, v1])
}

fn load_ref_image(path: &Path) -> Result<RefImage, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read reference PNG '{}': {e}", path.display()))?;
    let dec = decode_png(&bytes)
        .map_err(|e| format!("failed to decode reference PNG '{}': {e}", path.display()))?;
    Ok(RefImage {
        width: dec.width,
        height: dec.height,
        rgba: dec.rgba,
    })
}

/// Parse `--pick "[label:]u,v[>u2,v2...]; ..."` specs and sample colors from `ref_img`.
fn run_color_picks(
    ref_img: &RefImage,
    specs: &[String],
    patch_size: u32,
) -> Result<Vec<ColorPickResult>, String> {
    let ref_w = ref_img.width.max(1) as f32;
    let ref_h = ref_img.height.max(1) as f32;
    let k = (patch_size.clamp(1, 31)) | 1;
    let mut results: Vec<ColorPickResult> = Vec::new();
    for spec in specs {
        for raw in spec.split(';') {
            let entry = raw.trim();
            if entry.is_empty() {
                continue;
            }
            let (opt_label, stops_str) = if let Some((l, rest)) = entry.split_once(':') {
                let lt = l.trim();
                (
                    if lt.is_empty() { None } else { Some(lt.to_string()) },
                    rest.trim(),
                )
            } else {
                (None, entry)
            };
            let label = opt_label.unwrap_or_else(|| format!("c{}", results.len() + 1));
            let mut stops = Vec::new();
            for st_raw in stops_str.split('>') {
                let st_s = st_raw.trim();
                if st_s.is_empty() {
                    continue;
                }
                let coords: Vec<f32> = st_s
                    .split(',')
                    .map(|c| c.trim().parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| format!("bad --pick coords '{st_s}' (expected u,v)"))?;
                if coords.len() != 2 {
                    return Err(format!("bad --pick coords '{st_s}' (expected 2 floats u,v)"));
                }
                let uv = if coords[0].abs() > 1.5 || coords[1].abs() > 1.5 {
                    [coords[0] / ref_w, coords[1] / ref_h]
                } else {
                    [coords[0], coords[1]]
                };
                stops.push(sample_ref_color(ref_img, uv, k));
            }
            if stops.is_empty() {
                return Err(format!("empty --pick entry '{entry}'"));
            }
            let pal_hex = stops
                .iter()
                .map(|s| s.hex.as_str())
                .collect::<Vec<_>>()
                .join(">");
            results.push(ColorPickResult {
                label,
                stops,
                pal_hex,
            });
        }
    }
    if !results.is_empty() {
        println!(
            "PICK ({}x{}, {}x{} trimmed-linear):",
            ref_img.width, ref_img.height, k, k
        );
        for res in &results {
            if res.stops.len() == 1 {
                let s = &res.stops[0];
                let warn = if s.std_rgb > 18.0 { " [mixed]" } else { "" };
                println!(
                    "  pick {:<12} uv=({:.3},{:.3}) px=({},{}) {} rgb=({},{},{}) hsv=({:.0},{:.0}%,{:.0}%) std={:.1}{warn}",
                    res.label,
                    s.uv[0],
                    s.uv[1],
                    s.px[0],
                    s.px[1],
                    s.hex,
                    s.srgb[0],
                    s.srgb[1],
                    s.srgb[2],
                    s.hsv[0],
                    s.hsv[1],
                    s.hsv[2],
                    s.std_rgb
                );
            } else {
                let max_std = res
                    .stops
                    .iter()
                    .map(|s| s.std_rgb)
                    .fold(0.0f32, f32::max);
                let warn = if max_std > 18.0 { " [mixed]" } else { "" };
                println!(
                    "  pick {:<12} {} ({} stops, max_std={:.1}){warn}",
                    res.label,
                    res.pal_hex,
                    res.stops.len(),
                    max_std
                );
                for (si, s) in res.stops.iter().enumerate() {
                    let swarn = if s.std_rgb > 18.0 { " [mixed]" } else { "" };
                    println!(
                        "    stop[{si}]      uv=({:.3},{:.3}) px=({},{}) {} rgb=({},{},{}) std={:.1}{swarn}",
                        s.uv[0], s.uv[1], s.px[0], s.px[1], s.hex, s.srgb[0], s.srgb[1], s.srgb[2], s.std_rgb
                    );
                }
            }
        }
    }
    Ok(results)
}

fn cmd_pal(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut out_prefix: Option<String> = None;
    let mut sheet_out: Option<PathBuf> = None;
    let mut ref_path: Option<PathBuf> = None;
    let mut pick_specs: Vec<String> = Vec::new();
    let mut pick_size: u32 = 5;
    let mut grid_out: Option<PathBuf> = None;
    let mut render_out: Option<PathBuf> = None;
    let mut crop: Option<[f32; 4]> = None;
    let mut size_wh: (u32, u32) = (0, 0);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-o" | "--out" => {
                i += 1;
                out_prefix = Some(args.get(i).ok_or("-o requires output prefix")?.clone());
            }
            "--sheet" => {
                i += 1;
                sheet_out = Some(PathBuf::from(args.get(i).ok_or("--sheet requires png path")?));
            }
            "--ref" | "--reference" => {
                i += 1;
                ref_path = Some(PathBuf::from(args.get(i).ok_or("--ref requires png path")?));
            }
            "--pick" | "--pick-color" => {
                i += 1;
                pick_specs.push(
                    args.get(i)
                        .ok_or("--pick requires '[label:]u,v[>u2,v2]; ...'")?
                        .clone(),
                );
            }
            "--pick-size" => {
                i += 1;
                pick_size = args
                    .get(i)
                    .ok_or("--pick-size requires odd integer (e.g. 1, 3, 5, 7)")?
                    .parse()
                    .map_err(|_| "bad --pick-size")?;
            }
            "--grid" => {
                i += 1;
                grid_out = Some(PathBuf::from(args.get(i).ok_or("--grid requires png path")?));
            }
            "--render" => {
                i += 1;
                render_out = Some(PathBuf::from(args.get(i).ok_or("--render requires png path")?));
            }
            "--crop" => {
                i += 1;
                crop = Some(parse_crop_rect(
                    args.get(i).ok_or("--crop requires u0,v0,u1,v1 in [0..1]")?,
                )?);
            }
            "--size" => {
                i += 1;
                size_wh = parse_size(args.get(i).ok_or("--size requires WxH")?)?;
            }
            a if !a.starts_with('-') && input.is_none() => input = Some(PathBuf::from(a)),
            other => return Err(format!("unknown pal arg '{other}'")),
        }
        i += 1;
    }

    if !pick_specs.is_empty() && ref_path.is_none() {
        return Err("--pick requires --ref <png>".to_string());
    }
    if (grid_out.is_some() || render_out.is_some()) && ref_path.is_none() {
        return Err("--grid/--render on `pal` requires --ref <png>".to_string());
    }

    if let Some(ref rp) = ref_path {
        let ref_img = load_ref_image(rp)?;
        let picks = if !pick_specs.is_empty() {
            run_color_picks(&ref_img, &pick_specs, pick_size)?
        } else {
            Vec::new()
        };
        if let Some(ref gp) = grid_out {
            ensure_parent(gp)?;
            let png = render_ref_overlay_png(&ref_img, size_wh.0, size_wh.1, crop, true, &picks);
            std::fs::write(gp, &png).map_err(|e| format!("write grid png: {e}"))?;
        }
        if let Some(ref op) = render_out {
            ensure_parent(op)?;
            let png = render_ref_overlay_png(&ref_img, size_wh.0, size_wh.1, crop, false, &picks);
            std::fs::write(op, &png).map_err(|e| format!("write render png: {e}"))?;
        }
        if input.is_none() {
            return Ok(());
        }
    }

    let in_path = input.ok_or("pal requires <file.pal> (or --ref <png> --grid/--pick)")?;
    let pal = Palette::load_file(&in_path)?;
    let prefix = out_prefix.unwrap_or_else(|| {
        in_path.with_extension("").to_string_lossy().into_owned()
    });

    let bc_path = PathBuf::from(format!("{prefix}_basecolor.png"));
    let orm_path = PathBuf::from(format!("{prefix}_orm.png"));
    let em_path = PathBuf::from(format!("{prefix}_emissive.png"));
    ensure_parent(&bc_path)?;

    let bc_bytes = pal.encode_basecolor_png();
    let orm_bytes = pal.encode_orm_png();
    let em_bytes = pal.encode_emissive_png();
    std::fs::write(&bc_path, &bc_bytes).map_err(|e| format!("write basecolor: {e}"))?;
    std::fs::write(&orm_path, &orm_bytes).map_err(|e| format!("write orm: {e}"))?;
    std::fs::write(&em_path, &em_bytes).map_err(|e| format!("write emissive: {e}"))?;

    if let Some(sp) = sheet_out {
        ensure_parent(&sp)?;
        std::fs::write(&sp, pal.render_swatch_sheet_png())
            .map_err(|e| format!("write sheet: {e}"))?;
    }

    let blend_cnt = pal.swatches.iter().filter(|s| s.is_translucent()).count();
    let em_cnt = pal.swatches.iter().filter(|s| s.is_emissive()).count();
    let grad_cnt = pal.swatches.iter().filter(|s| s.is_gradient()).count();
    let used_cells: u32 = pal.swatches.iter().map(|s| s.span_w * s.span_h).sum();
    let max_es = pal.max_emissive_strength();
    let es_tag = if max_es > 1.0 + 1e-4 {
        format!(" max_es={max_es:.2}")
    } else {
        String::new()
    };
    let grad_tag = if grad_cnt > 0 {
        format!(" grad={grad_cnt}")
    } else {
        String::new()
    };
    let total_kb = (bc_bytes.len() + orm_bytes.len() + em_bytes.len()) as f64 / 1024.0;
    println!(
        "OK pal {}x{}@{} ({}x{}) used={}/{} opaque={} blend={} emissive={}{}{} pngs={:.2}KB -> {}_{{basecolor,orm,emissive}}.png",
        pal.cols,
        pal.rows,
        pal.tile_px,
        pal.width,
        pal.height,
        used_cells,
        pal.cols * pal.rows,
        pal.swatches.len() - blend_cnt,
        blend_cnt,
        em_cnt,
        grad_tag,
        es_tag,
        total_kb,
        prefix
    );
    Ok(())
}

fn cmd_mesh(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut pal_override: Option<PathBuf> = None;
    let mut out_model: Option<PathBuf> = None;
    let mut ext_pal: Option<String> = None;
    let mut render_out: Option<PathBuf> = None;
    let mut turn_out: Option<PathBuf> = None;
    let mut paths_out: Option<PathBuf> = None;
    let mut sheet_out: Option<PathBuf> = None;
    let mut anim_name: Option<String> = None;
    let mut track_nodes: Vec<String> = Vec::new();
    let mut sheet_frames: usize = 8;
    let mut focus_id: Option<String> = None;
    let mut hud_override: Option<bool> = None;
    let mut cli_overrides: HashMap<String, String> = HashMap::new();
    let mut cli_morphs: Vec<(String, f32)> = Vec::new();
    let mut bake_ao_cli = false;
    let mut ao_samples_ov: Option<usize> = None;
    let mut ao_radius_ov: Option<f32> = None;
    let mut ao_strength_ov: Option<f32> = None;
    let mut target_tris: Option<usize> = None;
    let mut lod_specs: Vec<f32> = Vec::new();
    let mut ref_path: Option<PathBuf> = None;
    let mut fit_pts_specs: Vec<String> = Vec::new();
    let mut probe_pts_specs: Vec<String> = Vec::new();
    let mut pick_specs: Vec<String> = Vec::new();
    let mut pick_size: u32 = 5;
    let mut load_camera_name: Option<String> = None;
    let mut save_camera_name: Option<String> = None;
    let mut yaw_ov: Option<f32> = None;
    let mut pitch_ov: Option<f32> = None;
    let mut roll_ov: Option<f32> = None;
    let mut fit_roll = false;
    let mut fov_ov: Option<f32> = None;
    let mut fill_ov: Option<f32> = None;
    let mut ortho_ov: Option<bool> = None;
    let mut target_ov: Option<Vec3> = None;
    let mut dist_ov: Option<f32> = None;
    let mut offset_ov: Option<[f32; 2]> = None;
    let mut opts = RenderOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-p" | "--pal" | "--palette" => {
                i += 1;
                pal_override = Some(PathBuf::from(args.get(i).ok_or("-p requires palette path")?));
            }
            "-o" | "--out" => {
                i += 1;
                out_model = Some(PathBuf::from(args.get(i).ok_or("-o requires output .glb/.gltf")?));
            }
            "--ext-pal" => {
                i += 1;
                ext_pal = Some(args.get(i).ok_or("--ext-pal requires URI prefix")?.clone());
            }
            "--ov" | "--override" => {
                i += 1;
                let spec = args.get(i).ok_or("--ov requires old:new[,old2:new2]")?;
                for pair in spec.split(',') {
                    let pair = pair.trim();
                    if pair.is_empty() {
                        continue;
                    }
                    let (old_m, new_m) = pair
                        .split_once(':')
                        .ok_or_else(|| format!("invalid --ov pair '{pair}' (expected old:new)"))?;
                    if old_m.trim().is_empty() || new_m.trim().is_empty() {
                        return Err(format!("invalid --ov pair '{pair}' (expected old:new)"));
                    }
                    cli_overrides.insert(old_m.trim().to_string(), new_m.trim().to_string());
                }
            }
            "--render" => {
                i += 1;
                render_out = Some(PathBuf::from(args.get(i).ok_or("--render requires png path")?));
            }
            "--turn" | "--turntable" => {
                i += 1;
                turn_out = Some(PathBuf::from(args.get(i).ok_or("--turn requires png path")?));
            }
            "--anim" | "--action" => {
                i += 1;
                anim_name = Some(args.get(i).ok_or("--anim requires action name")?.clone());
            }
            "--paths" | "--motion-paths" => {
                i += 1;
                paths_out = Some(PathBuf::from(args.get(i).ok_or("--paths requires png path")?));
            }
            "--track" => {
                i += 1;
                let list = args.get(i).ok_or("--track requires node1[,node2,...]")?;
                for item in list.split(',') {
                    let s = item.trim().strip_prefix('@').unwrap_or(item.trim());
                    if !s.is_empty() {
                        track_nodes.push(s.to_string());
                    }
                }
            }
            "--anim-sheet" | "--sheet" => {
                i += 1;
                sheet_out = Some(PathBuf::from(args.get(i).ok_or("--anim-sheet requires png path")?));
            }
            "--frames" => {
                i += 1;
                sheet_frames = args
                    .get(i)
                    .ok_or("--frames requires N")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
            }
            "--focus" => {
                i += 1;
                let id = args.get(i).ok_or("--focus requires @id")?;
                focus_id = Some(id.strip_prefix('@').unwrap_or(id).to_string());
            }
            "--size" => {
                i += 1;
                let s = args.get(i).ok_or("--size requires WxH")?;
                let (w, h) = parse_size(s)?;
                opts.width = w;
                opts.height = h;
            }
            "--yaw" => {
                i += 1;
                yaw_ov = Some(args.get(i).ok_or("--yaw requires deg")?.parse().map_err(|_| "bad --yaw")?);
            }
            "--pitch" => {
                i += 1;
                pitch_ov = Some(args.get(i).ok_or("--pitch requires deg")?.parse().map_err(|_| "bad --pitch")?);
            }
            "--roll" => {
                i += 1;
                roll_ov = Some(args.get(i).ok_or("--roll requires deg")?.parse().map_err(|_| "bad --roll")?);
            }
            "--fit-roll" => fit_roll = true,
            "--fov" => {
                i += 1;
                fov_ov = Some(args.get(i).ok_or("--fov requires deg")?.parse().map_err(|_| "bad --fov")?);
            }
            "--fill" => {
                i += 1;
                fill_ov = Some(args.get(i).ok_or("--fill requires 0.1..0.96")?.parse().map_err(|_| "bad --fill")?);
            }
            "--target" => {
                i += 1;
                let s = args.get(i).ok_or("--target requires x,y,z")?;
                let parts: Vec<f32> = s
                    .split(',')
                    .map(|p| p.trim().parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| format!("bad --target '{s}' (expected x,y,z)"))?;
                if parts.len() != 3 {
                    return Err(format!("bad --target '{s}' (expected x,y,z)"));
                }
                target_ov = Some(Vec3::new(parts[0], parts[1], parts[2]));
            }
            "--distance" | "--dist" => {
                i += 1;
                dist_ov = Some(args.get(i).ok_or("--distance requires meters")?.parse().map_err(|_| "bad --distance")?);
            }
            "--offset" => {
                i += 1;
                let s = args.get(i).ok_or("--offset requires dx,dy")?;
                let parts: Vec<f32> = s
                    .split(',')
                    .map(|p| p.trim().parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| format!("bad --offset '{s}' (expected dx,dy)"))?;
                if parts.len() != 2 {
                    return Err(format!("bad --offset '{s}' (expected dx,dy)"));
                }
                offset_ov = Some([parts[0], parts[1]]);
            }
            "--camera" | "--cam" => {
                i += 1;
                load_camera_name = Some(args.get(i).ok_or("--camera requires preset name")?.clone());
            }
            "--save-camera" | "--save-cam" => {
                i += 1;
                save_camera_name = Some(args.get(i).ok_or("--save-camera requires preset name")?.clone());
            }
            "--mode" => {
                i += 1;
                let m = args.get(i).ok_or("--mode requires shaded|matcap|orientation|normals|silhouette")?;
                opts.mode = RenderMode::parse(m)?;
            }
            "--only" => {
                i += 1;
                let list = args.get(i).ok_or("--only requires @id1[,@id2,...]")?;
                for item in list.split(',') {
                    let s = item.trim().strip_prefix('@').unwrap_or(item.trim());
                    if !s.is_empty() {
                        opts.only_parts.push(s.to_string());
                    }
                }
            }
            "--hide" => {
                i += 1;
                let list = args.get(i).ok_or("--hide requires @id1[,@id2,...]")?;
                for item in list.split(',') {
                    let s = item.trim().strip_prefix('@').unwrap_or(item.trim());
                    if !s.is_empty() {
                        opts.hide_parts.push(s.to_string());
                    }
                }
            }
            "--ref" | "--reference" => {
                i += 1;
                ref_path = Some(PathBuf::from(args.get(i).ok_or("--ref requires png path")?));
            }
            "--compare" => {
                i += 1;
                let m = args.get(i).ok_or("--compare requires side-by-side|overlay|silhouette|contour|wire|grid")?;
                opts.compare_mode = CompareMode::parse(m)?;
            }
            "--fit-pts" | "--pnp" => {
                i += 1;
                let s = args.get(i).ok_or("--fit-pts requires '[label[!]:]x,y,z=u,v; ...'")?;
                fit_pts_specs.push(s.clone());
            }
            "--probe-pts" | "--probe" => {
                i += 1;
                let s = args.get(i).ok_or("--probe-pts requires '[label:]x,y,z; ...'")?;
                probe_pts_specs.push(s.clone());
            }
            "--pick" | "--pick-color" => {
                i += 1;
                let s = args.get(i).ok_or("--pick requires '[label:]u,v[>u2,v2]; ...'")?;
                pick_specs.push(s.clone());
            }
            "--pick-size" => {
                i += 1;
                pick_size = args
                    .get(i)
                    .ok_or("--pick-size requires odd integer (e.g. 1, 3, 5, 7)")?
                    .parse()
                    .map_err(|_| "bad --pick-size")?;
            }
            "--crop" => {
                i += 1;
                let s = args.get(i).ok_or("--crop requires u0,v0,u1,v1 in [0..1]")?;
                opts.crop = Some(parse_crop_rect(s)?);
            }
            "--overlay-opacity" => {
                i += 1;
                opts.overlay_opacity = args
                    .get(i)
                    .ok_or("--overlay-opacity requires 0..1")?
                    .parse()
                    .map_err(|_| "bad --overlay-opacity")?;
            }
            "--bg" => {
                i += 1;
                opts.bg = parse_hex_rgba(args.get(i).ok_or("--bg requires #hex")?)?;
            }
            "--ortho" => ortho_ov = Some(true),
            "--perspective" => ortho_ov = Some(false),
            "--wire" | "--wireframe" => opts.wireframe = true,
            "--colliders" => opts.show_colliders = true,
            "--bones" | "--rig" => opts.show_bones = true,
            "--sockets" | "--socket" => opts.show_sockets = true,
            "--lattice" | "--show-lattice" => opts.show_lattice = true,
            "--morph" | "--shape" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or("--morph requires name:weight[,name2:weight2]")?;
                for pair in spec.split(',') {
                    let pair = pair.trim();
                    if pair.is_empty() {
                        continue;
                    }
                    let (mname, w_str) = pair
                        .split_once(':')
                        .ok_or_else(|| format!("invalid --morph pair '{pair}' (expected name:weight)"))?;
                    let w: f32 = w_str
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid --morph weight '{w_str}'"))?;
                    cli_morphs.push((mname.trim().to_string(), w));
                }
            }
            "--hud" => {
                i += 1;
                let v = args.get(i).ok_or("--hud requires 0|1")?;
                hud_override = Some(v != "0" && !v.eq_ignore_ascii_case("false"));
            }
            "--bake-ao" | "--ao" => bake_ao_cli = true,
            "--ao-samples" => {
                i += 1;
                bake_ao_cli = true;
                ao_samples_ov = Some(
                    args.get(i)
                        .ok_or("--ao-samples requires N")?
                        .parse()
                        .map_err(|_| "bad --ao-samples")?,
                );
            }
            "--ao-radius" => {
                i += 1;
                bake_ao_cli = true;
                ao_radius_ov = Some(
                    args.get(i)
                        .ok_or("--ao-radius requires R")?
                        .parse()
                        .map_err(|_| "bad --ao-radius")?,
                );
            }
            "--ao-strength" => {
                i += 1;
                bake_ao_cli = true;
                ao_strength_ov = Some(
                    args.get(i)
                        .ok_or("--ao-strength requires 0..1.5")?
                        .parse()
                        .map_err(|_| "bad --ao-strength")?,
                );
            }
            "--tris" => {
                i += 1;
                target_tris = Some(
                    args.get(i)
                        .ok_or("--tris requires N")?
                        .parse()
                        .map_err(|_| "bad --tris")?,
                );
            }
            "--lod" | "--lods" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or("--lod requires ratios or tri counts (e.g. 0.5,0.25 or 4000,1500)")?;
                for item in spec.split(',') {
                    let s = item.trim();
                    if s.is_empty() {
                        continue;
                    }
                    let v: f32 = s
                        .parse()
                        .map_err(|_| format!("invalid --lod value '{s}'"))?;
                    if v <= 0.0 {
                        return Err(format!("--lod value '{s}' must be > 0"));
                    }
                    lod_specs.push(v);
                }
            }
            a if !a.starts_with('-') && input.is_none() => input = Some(PathBuf::from(a)),
            other => return Err(format!("unknown mesh arg '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("mesh requires <file.mdl>")?;
    let cam_file = in_path.with_extension("cameras.json");
    if let Some(ref cname) = load_camera_name {
        let preset = load_camera_preset(&cam_file, cname)?;
        opts.yaw_deg = preset.yaw;
        opts.pitch_deg = preset.pitch;
        opts.roll_deg = preset.roll;
        opts.fov_deg = preset.fov;
        opts.fill = preset.fill;
        opts.ortho = preset.ortho;
        opts.target = preset.target;
        opts.distance = preset.distance;
        opts.offset = preset.offset;
    }
    if let Some(v) = yaw_ov { opts.yaw_deg = v; }
    if let Some(v) = pitch_ov { opts.pitch_deg = v; }
    if let Some(v) = roll_ov { opts.roll_deg = v; }
    if let Some(v) = fov_ov { opts.fov_deg = v; }
    if let Some(v) = fill_ov { opts.fill = v; }
    if let Some(v) = ortho_ov { opts.ortho = v; }
    if let Some(v) = target_ov { opts.target = Some(v); }
    if let Some(v) = dist_ov { opts.distance = Some(v); }
    if let Some(v) = offset_ov { opts.offset = v; }
    if let Some(ref rp) = ref_path {
        let ref_img = load_ref_image(rp)?;
        if !pick_specs.is_empty() {
            opts.pick_pins = run_color_picks(&ref_img, &pick_specs, pick_size)?;
        }
        opts.ref_image = Some(ref_img);
    } else if !pick_specs.is_empty() {
        return Err("--pick requires --ref <png>".to_string());
    }

    let (mut parsed, palette, _pal_path) =
        load_and_compile_model_with_overrides(&in_path, pal_override.as_deref(), &cli_overrides)?;

    // Helper to resolve `x,y,z`, `@part` center, or `socket` name against the compiled mesh
    let resolve_3d = |pt3_str: &str, flag_name: &str, default_prefix: &str, idx: usize| -> Result<(Vec3, String), String> {
        if let Some(part_name) = pt3_str.strip_prefix('@') {
            let bb = parsed.mesh.part_bounds.get(part_name).ok_or_else(|| {
                format!("unknown {flag_name} part '@{part_name}'")
            })?;
            Ok((bb.center(), format!("@{part_name}")))
        } else if let Some(sock) = parsed.mesh.sockets.iter().find(|s| s.name == pt3_str) {
            Ok((sock.position, sock.name.clone()))
        } else {
            let coords: Vec<f32> = pt3_str
                .split(',')
                .map(|c| c.trim().parse::<f32>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    format!("bad {flag_name} 3D point '{pt3_str}' (expected x,y,z, @part, or socket name)")
                })?;
            if coords.len() != 3 {
                return Err(format!(
                    "bad {flag_name} 3D point '{pt3_str}' (expected 3 floats x,y,z)"
                ));
            }
            Ok((
                Vec3::new(coords[0], coords[1], coords[2]),
                format!("{default_prefix}{}", idx + 1),
            ))
        }
    };

    // Optional 2D-3D landmark PnP camera solve (`--fit-pts "[label[!]:]x,y,z=u,v; ..."`)
    if !fit_pts_specs.is_empty() {
        let (ref_w, ref_h) = opts
            .ref_image
            .as_ref()
            .map(|r| (r.width as f32, r.height as f32))
            .unwrap_or((opts.width as f32, opts.height as f32));
        let mut landmarks: Vec<FitLandmark> = Vec::new();
        for spec in &fit_pts_specs {
            for raw in spec.split(';') {
                let entry = raw.trim();
                if entry.is_empty() {
                    continue;
                }
                let (lhs, rhs) = entry
                    .split_once('=')
                    .ok_or_else(|| format!("bad --fit-pts entry '{entry}' (expected [label[!]:]x,y,z=u,v)"))?;
                let mut lhs = lhs.trim();
                let mut verify_only = false;
                if let Some(rest) = lhs.strip_prefix('!') {
                    verify_only = true;
                    lhs = rest.trim();
                }
                let (opt_label, pt3_str) = if let Some((l, rest)) = lhs.split_once(':') {
                    let mut lt = l.trim();
                    if let Some(stripped) = lt.strip_suffix('!') {
                        verify_only = true;
                        lt = stripped.trim();
                    }
                    let lbl = if lt.is_empty() { None } else { Some(lt.to_string()) };
                    (lbl, rest.trim())
                } else {
                    (None, lhs)
                };
                let (world, default_label) = resolve_3d(pt3_str, "--fit-pts", "p", landmarks.len())?;
                let uv_vals: Vec<f32> = rhs
                    .trim()
                    .split(',')
                    .map(|c| c.trim().parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| format!("bad --fit-pts 2D coords '{rhs}' (expected u,v)"))?;
                if uv_vals.len() != 2 {
                    return Err(format!(
                        "bad --fit-pts 2D coords '{rhs}' (expected 2 floats u,v)"
                    ));
                }
                let uv = if uv_vals[0].abs() > 1.5 || uv_vals[1].abs() > 1.5 {
                    [uv_vals[0] / ref_w.max(1.0), uv_vals[1] / ref_h.max(1.0)]
                } else {
                    [uv_vals[0], uv_vals[1]]
                };
                landmarks.push(FitLandmark {
                    label: opt_label.unwrap_or(default_label),
                    world,
                    uv,
                    verify_only,
                });
            }
        }
        let solved = solve_camera_pnp(&landmarks, opts.width, opts.height, &opts, fov_ov.is_some(), fit_roll)?;
        opts.yaw_deg = solved.yaw_deg;
        opts.pitch_deg = solved.pitch_deg;
        opts.roll_deg = solved.roll_deg;
        opts.fov_deg = solved.fov_deg;
        opts.target = Some(solved.target);
        opts.distance = Some(solved.distance);
        opts.offset = solved.offset;
        let fov_tag = if solved.fov_locked { "fixed" } else { "free" };
        let roll_tag = if solved.roll_free { "free" } else { "fixed" };
        let v_str = solved
            .verify_rmse_px
            .map(|vr| format!(" verify_rmse={vr:.2}px"))
            .unwrap_or_default();
        println!(
            "PNP solved: yaw={:.2} pitch={:.2} roll={:.2}({roll_tag}) fov={:.2}({fov_tag}) target={:.3},{:.3},{:.3} dist={:.3} offset={:.4},{:.4} rmse={:.2}px max={:.2}px{v_str}",
            solved.yaw_deg,
            solved.pitch_deg,
            solved.roll_deg,
            solved.fov_deg,
            solved.target.x,
            solved.target.y,
            solved.target.z,
            solved.distance,
            solved.offset[0],
            solved.offset[1],
            solved.rmse_px,
            solved.max_err_px,
        );
        for w in &solved.warnings {
            println!("PNP WARN: {w}");
        }
        for r in &solved.residuals {
            let role = if r.verify_only { " [verify]" } else { "" };
            println!(
                "  pin {:<12} target=({:.3},{:.3}) proj=({:.3},{:.3}) err={:.1}px{role}",
                r.label, r.target_uv[0], r.target_uv[1], r.proj_uv[0], r.proj_uv[1], r.err_px
            );
        }
        opts.fit_pins = solved.residuals;
    }

    if let Some(ref cname) = save_camera_name {
        let preset = SavedCamera {
            yaw: opts.yaw_deg,
            pitch: opts.pitch_deg,
            roll: opts.roll_deg,
            fov: opts.fov_deg,
            fill: opts.fill,
            ortho: opts.ortho,
            target: opts.target,
            distance: opts.distance,
            offset: opts.offset,
        };
        save_camera_preset(&cam_file, cname, &preset)?;
    }

    // Optional project-only 3D->2D probe (`--probe-pts "[label:]x,y,z; ..."`) through active/saved camera
    if !probe_pts_specs.is_empty() {
        let mut probes: Vec<ProbePoint> = Vec::new();
        for spec in &probe_pts_specs {
            for raw in spec.split(';') {
                let entry = raw.trim();
                if entry.is_empty() {
                    continue;
                }
                let (opt_label, pt3_str) = if let Some((l, rest)) = entry.split_once(':') {
                    let lt = l.trim();
                    (if lt.is_empty() { None } else { Some(lt.to_string()) }, rest.trim())
                } else {
                    (None, entry)
                };
                let (world, default_label) = resolve_3d(pt3_str, "--probe-pts", "q", probes.len())?;
                probes.push(ProbePoint {
                    label: opt_label.unwrap_or(default_label),
                    world,
                });
            }
        }
        let results = project_probe_points(&parsed.mesh, &probes, &opts);
        println!("PROBE ({}x{}):", opts.width, opts.height);
        for r in &results {
            if let (Some(uv), Some(px), Some(z)) = (r.uv, r.px, r.depth) {
                println!(
                    "  probe {:<12} world=({:.3},{:.3},{:.3}) uv=({:.4},{:.4}) px=({:.1},{:.1}) z={:.2}",
                    r.label, r.world.x, r.world.y, r.world.z, uv[0], uv[1], px[0], px[1], z
                );
            } else {
                println!(
                    "  probe {:<12} world=({:.3},{:.3},{:.3}) BEHIND_CAMERA",
                    r.label, r.world.x, r.world.y, r.world.z
                );
            }
        }
        opts.probe_pins = results;
    }

    for (mname, w) in &cli_morphs {
        if let Some(m) = parsed.mesh.morphs.iter_mut().find(|m| m.name == *mname) {
            m.default_weight = *w;
        } else {
            let avail: Vec<&str> = parsed.mesh.morphs.iter().map(|m| m.name.as_str()).collect();
            return Err(format!(
                "unknown morph '{mname}' (available: {})",
                if avail.is_empty() { "none".to_string() } else { avail.join(", ") }
            ));
        }
    }

    if let Some(ref fid) = focus_id {
        if let Some(&bb) = parsed.mesh.part_bounds.get(fid) {
            opts.focus_bounds = Some(bb);
        } else {
            let mut tags: Vec<&str> = parsed.mesh.part_bounds.keys().map(|s| s.as_str()).collect();
            tags.sort();
            return Err(format!(
                "unknown focus tag '@{fid}' (available: {})",
                tags.join(", ")
            ));
        }
    }

    // Optional baked per-vertex AO (`--bake-ao` or `.mdl` `ao ...` directive)
    if bake_ao_cli || parsed.ao_options.is_some() {
        let mut ao_opts = parsed.ao_options.unwrap_or_default();
        if let Some(s) = ao_samples_ov {
            ao_opts.samples = s;
        }
        if let Some(r) = ao_radius_ov {
            ao_opts.radius = r;
        }
        if let Some(st) = ao_strength_ov {
            ao_opts.strength = st;
        }
        bake_mesh_ao(&mut parsed.mesh, &ao_opts);
    }

    // Optional in-place QEM decimation (`--tris N`)
    if let Some(tt) = target_tris {
        if tt < parsed.mesh.total_visual_tris() {
            parsed.mesh = decimate_mesh_lod(&parsed.mesh, tt);
        }
    }

    let mut export_info = String::new();
    let mut draws = if parsed.mesh.tris.iter().any(|t| t.is_translucent) { 2 } else { 1 };
    if let Some(ref out_p) = out_model {
        ensure_parent(out_p)?;
        let is_gltf = out_p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gltf"))
            .unwrap_or(false);
        if is_gltf {
            let (json, stats) = export_gltf_json(&parsed.mesh, &palette, &parsed.name, ext_pal.as_deref())?;
            let rep = validate_gltf_json_str(&json)?;
            if !rep.is_ok() {
                return Err(format!("glTF validation failed: {}", rep.errors.join("; ")));
            }
            draws = stats.draw_calls;
            std::fs::write(out_p, json.as_bytes()).map_err(|e| format!("write gltf: {e}"))?;
            export_info = format!(" gltf={:.1}KB valid=PASS", json.len() as f64 / 1024.0);
        } else {
            let (glb, stats) = export_glb(&parsed.mesh, &palette, &parsed.name, ext_pal.as_deref())?;
            let rep = validate_glb_bytes(&glb)?;
            if !rep.is_ok() {
                return Err(format!("GLB validation failed: {}", rep.errors.join("; ")));
            }
            draws = stats.draw_calls;
            std::fs::write(out_p, &glb).map_err(|e| format!("write glb: {e}"))?;
            export_info = format!(" glb={:.1}KB valid=PASS", glb.len() as f64 / 1024.0);
        }

        // Optional QEM Auto-LOD chain (`--lod 0.5,0.25` -> `<stem>_lod1.<ext>`, `<stem>_lod2.<ext>`)
        if !lod_specs.is_empty() {
            let base_tris = parsed.mesh.total_visual_tris();
            let stem = out_p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&parsed.name);
            let ext = out_p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or(if is_gltf { "gltf" } else { "glb" });
            let parent = out_p.parent().unwrap_or_else(|| Path::new(""));
            let mut lod_summaries = Vec::with_capacity(lod_specs.len());
            for (li, &spec) in lod_specs.iter().enumerate() {
                let target = if spec <= 1.0 {
                    ((base_tris as f32 * spec).round() as usize).max(4)
                } else {
                    (spec.round() as usize).max(4)
                };
                let lod_mesh = decimate_mesh_lod(&parsed.mesh, target);
                let lod_idx = li + 1;
                let lod_name = format!("{}_lod{lod_idx}", parsed.name);
                let lod_path = parent.join(format!("{stem}_lod{lod_idx}.{ext}"));
                if is_gltf {
                    let (json, _) = export_gltf_json(&lod_mesh, &palette, &lod_name, ext_pal.as_deref())?;
                    let rep = validate_gltf_json_str(&json)?;
                    if !rep.is_ok() {
                        return Err(format!("LOD{lod_idx} glTF validation failed: {}", rep.errors.join("; ")));
                    }
                    std::fs::write(&lod_path, json.as_bytes()).map_err(|e| format!("write lod{lod_idx}: {e}"))?;
                } else {
                    let (glb, _) = export_glb(&lod_mesh, &palette, &lod_name, ext_pal.as_deref())?;
                    let rep = validate_glb_bytes(&glb)?;
                    if !rep.is_ok() {
                        return Err(format!("LOD{lod_idx} GLB validation failed: {}", rep.errors.join("; ")));
                    }
                    std::fs::write(&lod_path, &glb).map_err(|e| format!("write lod{lod_idx}: {e}"))?;
                }
                lod_summaries.push(format!("lod{lod_idx}:{}", lod_mesh.total_visual_tris()));
            }
            export_info.push_str(&format!(" lods=[{}]", lod_summaries.join(",")));
        }
    }

    if let Some(ref rp) = render_out {
        ensure_parent(rp)?;
        let mut ropts = opts.clone();
        ropts.hud = hud_override.unwrap_or(false);
        let png = render_to_png(&parsed.mesh, &palette, &ropts);
        std::fs::write(rp, png).map_err(|e| format!("write render png: {e}"))?;
    }
    if let Some(ref tp) = turn_out {
        ensure_parent(tp)?;
        let mut topts = opts.clone();
        topts.hud = hud_override.unwrap_or(true);
        if topts.width == 640 && topts.height == 480 {
            topts.width = 400;
            topts.height = 300;
        }
        let png = render_turntable_png(&parsed.mesh, &palette, &topts);
        std::fs::write(tp, png).map_err(|e| format!("write turntable png: {e}"))?;
    }

    if paths_out.is_some() || sheet_out.is_some() {
        if parsed.mesh.actions.is_empty() {
            return Err("no `anim`/`action` blocks defined in model (required for --paths / --anim-sheet)".into());
        }
        let act = if let Some(ref an) = anim_name {
            parsed
                .mesh
                .actions
                .iter()
                .find(|a| a.name == *an)
                .ok_or_else(|| {
                    let avail: Vec<&str> = parsed.mesh.actions.iter().map(|a| a.name.as_str()).collect();
                    format!("unknown anim '{an}' (available: {})", avail.join(", "))
                })?
        } else {
            &parsed.mesh.actions[0]
        };

        if let Some(ref pp) = paths_out {
            ensure_parent(pp)?;
            let mut popts = opts.clone();
            if popts.width == 640 && popts.height == 480 {
                popts.width = 400;
                popts.height = 300;
            }
            let png = render_anim_paths_png(&parsed.mesh, &palette, act, &track_nodes, &popts);
            std::fs::write(pp, png).map_err(|e| format!("write motion-paths png: {e}"))?;
        }
        if let Some(ref sp) = sheet_out {
            ensure_parent(sp)?;
            let png = render_anim_sheet_png(&parsed.mesh, &palette, act, sheet_frames, &opts);
            std::fs::write(sp, png).map_err(|e| format!("write anim-sheet png: {e}"))?;
        }
    }

    let bb = parsed.mesh.compute_bounds();
    let sz = if bb.is_valid() { bb.size() } else { dullahan_artisan::common::math::Vec3::ZERO };
    let total_tris = parsed.mesh.total_visual_tris();
    let total_nodes = parsed.mesh.total_node_count();
    let node_info = if total_nodes == 0 {
        String::new()
    } else {
        format!(" nodes={total_nodes}")
    };
    let bone_info = if parsed.mesh.bones.is_empty() {
        String::new()
    } else {
        format!(" bones={}", parsed.mesh.bones.len())
    };
    let morph_info = if parsed.mesh.morphs.is_empty() {
        String::new()
    } else {
        format!(" morphs={}", parsed.mesh.morphs.len())
    };
    let anim_info = if parsed.mesh.actions.is_empty() {
        String::new()
    } else {
        format!(" anims={}", parsed.mesh.actions.len())
    };
    let total_sockets = parsed.mesh.total_socket_count();
    let socket_info = if total_sockets == 0 {
        String::new()
    } else {
        format!(" sockets={total_sockets}")
    };
    let col_info = if parsed.mesh.colliders.is_empty() {
        String::new()
    } else {
        format!(" cols={}", parsed.mesh.colliders.len())
    };
    println!(
        "OK mesh {} tris={} verts={} draws={} bbox=[{:.2}x{:.2}x{:.2}] y=[{:.2}..{:.2}] parts={}{}{}{}{}{}{}{}",
        parsed.name,
        total_tris,
        total_tris * 3,
        draws,
        sz.x,
        sz.y,
        sz.z,
        if bb.is_valid() { bb.min.y } else { 0.0 },
        if bb.is_valid() { bb.max.y } else { 0.0 },
        parsed.part_count,
        node_info,
        socket_info,
        bone_info,
        morph_info,
        anim_info,
        col_info,
        export_info
    );
    Ok(())
}

fn cmd_sfx(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut kit_override: Option<PathBuf> = None;
    let mut out_wav: Option<PathBuf> = None;
    let mut variations: usize = 0;
    let mut plot_out: Option<PathBuf> = None;
    let mut plot_w: u32 = 800;
    let mut plot_h: u32 = 520;
    let mut seed_override: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-k" | "--kit" => {
                i += 1;
                kit_override = Some(PathBuf::from(args.get(i).ok_or("-k requires kit path")?));
            }
            "-o" | "--out" => {
                i += 1;
                out_wav = Some(PathBuf::from(args.get(i).ok_or("-o requires wav path")?));
            }
            "--var" | "--variations" => {
                i += 1;
                variations = args.get(i).ok_or("--var requires count")?.parse().map_err(|_| "bad --var")?;
            }
            "--plot" => {
                i += 1;
                plot_out = Some(PathBuf::from(args.get(i).ok_or("--plot requires png path")?));
            }
            "--size" => {
                i += 1;
                let (w, h) = parse_size(args.get(i).ok_or("--size requires WxH")?)?;
                plot_w = w;
                plot_h = h;
            }
            "--seed" => {
                i += 1;
                seed_override = Some(args.get(i).ok_or("--seed requires integer")?.parse().map_err(|_| "bad --seed")?);
            }
            a if !a.starts_with('-') && input.is_none() => input = Some(PathBuf::from(a)),
            other => return Err(format!("unknown sfx arg '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("sfx requires <file.sfx>")?;
    let doc = load_sound_file(&in_path, kit_override.as_deref())?;

    let count = if variations > 0 { variations } else { 1 };
    let mut primary_buf = None;
    let mut primary_metrics = None;

    for v in 0..count {
        let var_idx = if variations > 0 { v + 1 } else { 0 };
        let buf = render_sound(&doc, var_idx, seed_override)?;
        let metrics = analyze_wav(&buf, doc.loop_mode);
        if !metrics.is_ok() {
            return Err(format!("audio validation failed: {}", metrics.errors.join("; ")));
        }

        if let Some(ref base_out) = out_wav {
            let target = if variations > 0 {
                let stem = base_out.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
                let ext = base_out.extension().and_then(|s| s.to_str()).unwrap_or("wav");
                let parent = base_out.parent().unwrap_or_else(|| Path::new(""));
                parent.join(format!("{stem}_{:02}.{ext}", v + 1))
            } else {
                base_out.clone()
            };
            write_pcm16(&target, &buf)?;
        }

        if v == 0 {
            primary_buf = Some(buf);
            primary_metrics = Some(metrics);
        }
    }

    let buf = primary_buf.unwrap();
    let m = primary_metrics.unwrap();

    if let Some(ref pp) = plot_out {
        ensure_parent(pp)?;
        let png = render_diagnostic_png(&buf, &m, &doc.name, doc.loop_mode, plot_w, plot_h);
        std::fs::write(pp, png).map_err(|e| format!("write plot png: {e}"))?;
    }

    let seam_status = if !doc.loop_mode {
        "n/a".to_string()
    } else if m.loop_seam_delta <= 0.03 {
        format!("{:.4}(PASS)", m.loop_seam_delta)
    } else if m.loop_seam_delta <= 0.08 {
        format!("{:.4}(OK)", m.loop_seam_delta)
    } else {
        format!("{:.4}(WARN)", m.loop_seam_delta)
    };
    let var_tag = if variations > 0 { format!(" vars={variations}") } else { String::new() };
    println!(
        "OK sfx {} dur={:.2}s sr={} ch={} peak={:.1}dB rms={:.1}dB dc={:.3} clip={} seam={} bands=[sub:{:.0} bas:{:.0} lmd:{:.0} mid:{:.0} hmd:{:.0} air:{:.0}] cent={:.0}Hz{}",
        doc.name,
        m.duration_sec,
        m.sample_rate,
        m.channels,
        m.peak_db,
        m.rms_db,
        m.dc_offset,
        m.clipped_samples,
        seam_status,
        m.bands_db[0],
        m.bands_db[1],
        m.bands_db[2],
        m.bands_db[3],
        m.bands_db[4],
        m.bands_db[5],
        m.spectral_centroid_hz,
        var_tag
    );
    if !m.warnings.is_empty() {
        eprintln!("WARN {}", m.warnings.join("; "));
    }
    Ok(())
}

fn cmd_svg(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut out_png: Option<PathBuf> = None;
    let mut preview_png: Option<PathBuf> = None;
    let mut size_override: Option<(u32, u32)> = None;
    let mut scale: f64 = 1.0;
    let mut bg: Option<[u8; 4]> = None;
    let mut bg_checker = false;
    let mut grid = false;
    let mut hud_override: Option<bool> = None;
    let mut bleed = true;
    let mut nine_slice: Option<[f64; 4]> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-o" | "--out" => {
                i += 1;
                out_png = Some(PathBuf::from(args.get(i).ok_or("-o requires png path")?));
            }
            "--preview" => {
                i += 1;
                preview_png = Some(PathBuf::from(args.get(i).ok_or("--preview requires png path")?));
            }
            "--size" => {
                i += 1;
                size_override = Some(parse_size(args.get(i).ok_or("--size requires WxH")?)?);
            }
            "--scale" => {
                i += 1;
                scale = args
                    .get(i)
                    .ok_or("--scale requires positive factor")?
                    .parse::<f64>()
                    .map_err(|_| "bad --scale")?;
                if !scale.is_finite() || scale <= 0.0 {
                    return Err("--scale must be > 0".into());
                }
            }
            "--bg" => {
                i += 1;
                let v = args.get(i).ok_or("--bg requires #hex or 'checker'")?;
                if v.eq_ignore_ascii_case("checker") {
                    bg_checker = true;
                    bg = None;
                } else {
                    bg = Some(parse_hex_rgba(v)?);
                    bg_checker = false;
                }
            }
            "--9slice" => {
                i += 1;
                let v = args.get(i).ok_or("--9slice requires T,R,B,L or N")?;
                let parts: Result<Vec<f64>, _> = v.split(',').map(|s| s.trim().parse::<f64>()).collect();
                let nums = parts.map_err(|_| format!("invalid --9slice '{v}'"))?;
                nine_slice = match nums.len() {
                    1 => Some([nums[0], nums[0], nums[0], nums[0]]),
                    2 => Some([nums[0], nums[1], nums[0], nums[1]]),
                    4 => Some([nums[0], nums[1], nums[2], nums[3]]),
                    _ => return Err("--9slice expects N, V,H, or T,R,B,L".into()),
                };
            }
            "--grid" => grid = true,
            "--hud" => {
                i += 1;
                let v = args.get(i).ok_or("--hud requires 0|1")?;
                hud_override = Some(v != "0" && !v.eq_ignore_ascii_case("false"));
            }
            "--bleed" => {
                i += 1;
                let v = args.get(i).ok_or("--bleed requires 0|1")?;
                bleed = v != "0" && !v.eq_ignore_ascii_case("false");
            }
            a if !a.starts_with('-') && input.is_none() => input = Some(PathBuf::from(a)),
            other => return Err(format!("unknown svg arg '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("svg requires <file.svg>")?;
    let doc = load_svg_file(&in_path)?;
    if !doc.is_ok() {
        return Err(format!("SVG validation failed: {}", doc.errors.join("; ")));
    }

    let mut opts = SvgRenderOptions::for_doc(&doc);
    if let Some((w, h)) = size_override {
        opts.width = w.max(1);
        opts.height = h.max(1);
    } else {
        opts.width = (doc.width * scale).round().max(1.0) as u32;
        opts.height = (doc.height * scale).round().max(1.0) as u32;
    }
    opts.bg = bg;
    opts.checker = bg_checker;
    opts.bleed = bleed;

    let mut export_info = String::new();
    if let Some(ref op) = out_png {
        ensure_parent(op)?;
        let mut out_opts = opts.clone();
        out_opts.hud = hud_override.unwrap_or(false);
        out_opts.grid = false;
        out_opts.nine_slice = None;
        let png = render_svg_png(&doc, &out_opts);
        std::fs::write(op, &png).map_err(|e| format!("write svg png: {e}"))?;
        export_info = format!(" png={:.1}KB", png.len() as f64 / 1024.0);
    }

    if let Some(ref pp) = preview_png {
        ensure_parent(pp)?;
        let mut prev_opts = opts.clone();
        prev_opts.checker = bg.is_none();
        prev_opts.hud = hud_override.unwrap_or(true);
        prev_opts.grid = grid;
        prev_opts.nine_slice = nine_slice;
        let png = render_svg_png(&doc, &prev_opts);
        std::fs::write(pp, &png).map_err(|e| format!("write svg preview png: {e}"))?;
    }

    let (vx, vy, vw, vh) = doc.view_box;
    let bb = doc.stats.content_bbox;
    let bbox_str = if bb.is_valid() {
        format!("[{:.1},{:.1}..{:.1},{:.1}]", bb.min_x, bb.min_y, bb.max_x, bb.max_y)
    } else {
        "[empty]".to_string()
    };
    println!(
        "OK svg {} vb=[{:.0},{:.0} {:.0}x{:.0}] out={}x{} shapes={} grads={} clips={} filters={} bbox={}{} valid=PASS",
        doc.name,
        vx,
        vy,
        vw,
        vh,
        opts.width,
        opts.height,
        doc.stats.shapes,
        doc.stats.gradients,
        doc.stats.clip_paths,
        doc.stats.filters,
        bbox_str,
        export_info
    );
    if !doc.warnings.is_empty() {
        eprintln!("WARN {}", doc.warnings.join("; "));
    }
    Ok(())
}

fn cmd_terrain(args: &[String]) -> Result<(), String> {
    let mut input_ter: Option<PathBuf> = None;
    let mut from_hm: Option<PathBuf> = None;
    let mut weightmap: Option<PathBuf> = None;
    let mut pal_override: Option<PathBuf> = None;
    let mut out_prefix: Option<String> = None;
    let mut preview_png: Option<PathBuf> = None;
    let mut mesh_out: Option<PathBuf> = None;
    let mut render_out: Option<PathBuf> = None;
    let mut turn_out: Option<PathBuf> = None;
    let mut ext_pal: Option<String> = None;
    let mut seed_override: Option<u64> = None;
    let mut world_override: Option<[f32; 3]> = None;
    let mut mats_override: Option<[String; 4]> = None;
    let mut mesh_opts = TerrainMeshOptions::default();
    let mut render_opts = RenderOptions::default();
    render_opts.yaw_deg = 38.0;
    render_opts.pitch_deg = 28.0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--from-heightmap" | "--heightmap" => {
                i += 1;
                from_hm = Some(PathBuf::from(args.get(i).ok_or("--from-heightmap requires png path")?));
            }
            "--weightmap" | "--splat" => {
                i += 1;
                weightmap = Some(PathBuf::from(args.get(i).ok_or("--weightmap requires png path")?));
            }
            "-p" | "--pal" | "--palette" => {
                i += 1;
                pal_override = Some(PathBuf::from(args.get(i).ok_or("-p requires palette path")?));
            }
            "-o" | "--out" => {
                i += 1;
                out_prefix = Some(args.get(i).ok_or("-o requires output prefix")?.clone());
            }
            "--preview" => {
                i += 1;
                preview_png = Some(PathBuf::from(args.get(i).ok_or("--preview requires png path")?));
            }
            "--mesh" => {
                i += 1;
                mesh_out = Some(PathBuf::from(args.get(i).ok_or("--mesh requires .glb/.gltf path")?));
            }
            "--ext-pal" => {
                i += 1;
                ext_pal = Some(args.get(i).ok_or("--ext-pal requires URI prefix")?.clone());
            }
            "--render" => {
                i += 1;
                render_out = Some(PathBuf::from(args.get(i).ok_or("--render requires png path")?));
            }
            "--turn" | "--turntable" => {
                i += 1;
                turn_out = Some(PathBuf::from(args.get(i).ok_or("--turn requires png path")?));
            }
            "--grid" => {
                i += 1;
                mesh_opts.grid = args.get(i).ok_or("--grid requires N")?.parse().map_err(|_| "bad --grid")?;
            }
            "--tris" => {
                i += 1;
                mesh_opts.target_tris = Some(args.get(i).ok_or("--tris requires N")?.parse().map_err(|_| "bad --tris")?);
            }
            "--skirt" => {
                i += 1;
                let v = args.get(i).ok_or("--skirt requires 0|1")?;
                mesh_opts.skirt = v != "0" && !v.eq_ignore_ascii_case("false");
            }
            "--smooth" => {
                i += 1;
                let v = args.get(i).ok_or("--smooth requires 0|1")?;
                mesh_opts.smooth = v != "0" && !v.eq_ignore_ascii_case("false");
            }
            "--col" => {
                i += 1;
                mesh_opts.collider_name = Some(args.get(i).ok_or("--col requires node name")?.clone());
            }
            "--world" => {
                i += 1;
                let s = args.get(i).ok_or("--world requires W,H,D")?;
                let parts: Result<Vec<f32>, _> = s.split(',').map(|x| x.trim().parse::<f32>()).collect();
                let nums = parts.map_err(|_| format!("invalid --world '{s}'"))?;
                if nums.len() != 3 {
                    return Err("--world expects W,H,D".into());
                }
                world_override = Some([nums[0].max(1.0), nums[1].max(0.1), nums[2].max(1.0)]);
            }
            "--mats" => {
                i += 1;
                let s = args.get(i).ok_or("--mats requires 4 comma-separated swatch names")?;
                let parts: Vec<String> = s.split(',').map(|x| x.trim().to_string()).collect();
                if parts.len() != 4 {
                    return Err("--mats expects 4 swatch names (r,g,b,a)".into());
                }
                mats_override = Some([parts[0].clone(), parts[1].clone(), parts[2].clone(), parts[3].clone()]);
            }
            "--seed" => {
                i += 1;
                seed_override = Some(args.get(i).ok_or("--seed requires integer")?.parse().map_err(|_| "bad --seed")?);
            }
            "--size" => {
                i += 1;
                let (w, h) = parse_size(args.get(i).ok_or("--size requires WxH")?)?;
                render_opts.width = w;
                render_opts.height = h;
            }
            "--yaw" => {
                i += 1;
                render_opts.yaw_deg = args.get(i).ok_or("--yaw requires deg")?.parse().map_err(|_| "bad --yaw")?;
            }
            "--pitch" => {
                i += 1;
                render_opts.pitch_deg = args.get(i).ok_or("--pitch requires deg")?.parse().map_err(|_| "bad --pitch")?;
            }
            "--roll" => {
                i += 1;
                render_opts.roll_deg = args.get(i).ok_or("--roll requires deg")?.parse().map_err(|_| "bad --roll")?;
            }
            "--wire" | "--wireframe" => render_opts.wireframe = true,
            a if !a.starts_with('-') && input_ter.is_none() => input_ter = Some(PathBuf::from(a)),
            other => return Err(format!("unknown terrain arg '{other}'")),
        }
        i += 1;
    }

    let (mut terrain, pal_path) = if let Some(ref hm_path) = from_hm {
        let h_bytes = std::fs::read(hm_path)
            .map_err(|e| format!("failed to read heightmap '{}': {e}", hm_path.display()))?;
        let w_bytes = match weightmap {
            Some(ref wp) => Some(
                std::fs::read(wp)
                    .map_err(|e| format!("failed to read weightmap '{}': {e}", wp.display()))?,
            ),
            None => None,
        };
        let stem = hm_path.file_stem().and_then(|s| s.to_str()).unwrap_or("terrain");
        let world = world_override.unwrap_or([100.0, 24.0, 100.0]);
        let mats = mats_override.clone().unwrap_or_else(|| {
            [
                "sand_warm".to_string(),
                "grass_mid".to_string(),
                "stone_mid".to_string(),
                "roof_cream".to_string(),
            ]
        });
        let td = build_from_heightmap_png(&h_bytes, w_bytes.as_deref(), world, stem, mats)?;
        (td, pal_override)
    } else {
        let ter_path = input_ter.ok_or("terrain requires <file.ter> or --from-heightmap <h.png>")?;
        let doc = load_terrain_file(&ter_path)?;
        let td = simulate_terrain(&doc, seed_override)?;
        let resolved_pal = pal_override.or_else(|| {
            doc.palette_rel
                .as_ref()
                .map(|rel| ter_path.parent().unwrap_or_else(|| Path::new(".")).join(rel))
        });
        (td, resolved_pal)
    };

    if let Some(w) = world_override {
        terrain.world = w;
    }
    if let Some(m) = mats_override {
        terrain.channel_mats = m;
    }

    let palette = match pal_path {
        Some(ref pp) => Some(Palette::load_file(pp)?),
        None => None,
    };

    let mut maps_info = String::new();
    if let Some(ref prefix) = out_prefix {
        let hm_p = PathBuf::from(format!("{prefix}_height16.png"));
        let sp_p = PathBuf::from(format!("{prefix}_splat.png"));
        let nm_p = PathBuf::from(format!("{prefix}_normal.png"));
        ensure_parent(&hm_p)?;
        let hm_b = terrain.encode_height16_png();
        let sp_b = terrain.encode_splat_rgba_png();
        let nm_b = terrain.encode_normal_rgb_png();
        std::fs::write(&hm_p, &hm_b).map_err(|e| format!("write height16: {e}"))?;
        std::fs::write(&sp_p, &sp_b).map_err(|e| format!("write splat: {e}"))?;
        std::fs::write(&nm_p, &nm_b).map_err(|e| format!("write normal: {e}"))?;
        let kb = (hm_b.len() + sp_b.len() + nm_b.len()) as f64 / 1024.0;
        maps_info = format!(" maps={:.1}KB->{prefix}_{{height16,splat,normal}}.png", kb);
    }

    if let Some(ref pp) = preview_png {
        ensure_parent(pp)?;
        let png = render_terrain_preview_png(&terrain, palette.as_ref());
        std::fs::write(pp, png).map_err(|e| format!("write terrain preview: {e}"))?;
    }

    let mut mesh_info = String::new();
    if mesh_out.is_some() || render_out.is_some() || turn_out.is_some() {
        let pal = palette.as_ref().ok_or(
            "terrain --mesh / --render requires a palette via 'pal <file.pal>' or -p <file.pal>",
        )?;
        let mesh = build_terrain_mesh(&terrain, pal, &mesh_opts);
        if let Some(ref mp) = mesh_out {
            ensure_parent(mp)?;
            let is_gltf = mp
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gltf"))
                .unwrap_or(false);
            if is_gltf {
                let (json, stats) = export_gltf_json(&mesh, pal, &terrain.name, ext_pal.as_deref())?;
                let rep = validate_gltf_json_str(&json)?;
                if !rep.is_ok() {
                    return Err(format!("terrain glTF invalid: {}", rep.errors.join("; ")));
                }
                std::fs::write(mp, json.as_bytes()).map_err(|e| format!("write gltf: {e}"))?;
                mesh_info = format!(" tris={} draws={} gltf={:.1}KB valid=PASS", mesh.tris.len(), stats.draw_calls, json.len() as f64 / 1024.0);
            } else {
                let (glb, stats) = export_glb(&mesh, pal, &terrain.name, ext_pal.as_deref())?;
                let rep = validate_glb_bytes(&glb)?;
                if !rep.is_ok() {
                    return Err(format!("terrain GLB invalid: {}", rep.errors.join("; ")));
                }
                std::fs::write(mp, &glb).map_err(|e| format!("write glb: {e}"))?;
                mesh_info = format!(" tris={} draws={} glb={:.1}KB valid=PASS", mesh.tris.len(), stats.draw_calls, glb.len() as f64 / 1024.0);
            }
        }
        if let Some(ref rp) = render_out {
            ensure_parent(rp)?;
            let png = render_to_png(&mesh, pal, &render_opts);
            std::fs::write(rp, png).map_err(|e| format!("write terrain render: {e}"))?;
        }
        if let Some(ref tp) = turn_out {
            ensure_parent(tp)?;
            let mut topts = render_opts.clone();
            topts.hud = true;
            if topts.width == 640 && topts.height == 480 {
                topts.width = 400;
                topts.height = 300;
            }
            let png = render_turntable_png(&mesh, pal, &topts);
            std::fs::write(tp, png).map_err(|e| format!("write terrain turnaround: {e}"))?;
        }
    }

    let (lo, hi) = terrain.min_max_height();
    println!(
        "OK terrain {} {}x{} world=[{:.0}x{:.0}x{:.0}] h=[{:.2}..{:.2}] max_slope={:.0}deg drops={}{}{}",
        terrain.name,
        terrain.width,
        terrain.height,
        terrain.world[0],
        terrain.world[1],
        terrain.world[2],
        lo,
        hi,
        terrain.max_slope_deg(),
        terrain.drops_simulated,
        maps_info,
        mesh_info
    );
    Ok(())
}

fn cmd_tex(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut pal_override: Option<PathBuf> = None;
    let mut out_prefix: Option<String> = None;
    let mut preview_png: Option<PathBuf> = None;
    let mut size_override: Option<(u32, u32)> = None;
    let mut normal_override: Option<NormalConvention> = None;
    let mut seed_override: Option<u64> = None;
    let mut show_grid = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-p" | "--pal" | "--palette" => {
                i += 1;
                pal_override = Some(PathBuf::from(args.get(i).ok_or("-p requires palette path")?));
            }
            "-o" | "--out" => {
                i += 1;
                out_prefix = Some(args.get(i).ok_or("-o requires output prefix")?.clone());
            }
            "--preview" => {
                i += 1;
                preview_png = Some(PathBuf::from(args.get(i).ok_or("--preview requires png path")?));
            }
            "--size" => {
                i += 1;
                let s = args.get(i).ok_or("--size requires N or WxH")?;
                if s.contains('x') || s.contains('X') {
                    size_override = Some(parse_size(s)?);
                } else {
                    let n: u32 = s.parse().map_err(|_| format!("bad --size '{s}'"))?;
                    size_override = Some((n, n));
                }
            }
            "--dx" | "--directx" => normal_override = Some(NormalConvention::DirectX),
            "--gl" | "--opengl" => normal_override = Some(NormalConvention::OpenGL),
            "--grid" => show_grid = true,
            "--seed" => {
                i += 1;
                seed_override = Some(args.get(i).ok_or("--seed requires u64")?.parse().map_err(|_| "bad --seed")?);
            }
            a if !a.starts_with('-') && input.is_none() => input = Some(PathBuf::from(a)),
            other => return Err(format!("unknown tex arg '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("tex requires <file.tex>")?;
    let mut spec = load_tex_file(&in_path)?;
    if let Some((w, h)) = size_override {
        spec.width = w.max(32);
        spec.height = h.max(32);
    }
    if let Some(nc) = normal_override {
        spec.normal_conv = nc;
    }
    if let Some(sd) = seed_override {
        spec.seed = sd;
    }

    let baked = bake_texture(&spec, pal_override.as_deref())?;

    let mut maps_info = String::new();
    if let Some(ref prefix) = out_prefix {
        let bc_p = PathBuf::from(format!("{prefix}_basecolor.png"));
        let nm_p = PathBuf::from(format!("{prefix}_normal.png"));
        let ht_p = PathBuf::from(format!("{prefix}_height.png"));
        let orm_p = PathBuf::from(format!("{prefix}_orm.png"));
        ensure_parent(&bc_p)?;
        let bc_b = baked.encode_basecolor_png();
        let nm_b = baked.encode_normal_png();
        let ht_b = baked.encode_height16_png();
        let orm_b = baked.encode_orm_png();
        std::fs::write(&bc_p, &bc_b).map_err(|e| format!("write basecolor: {e}"))?;
        std::fs::write(&nm_p, &nm_b).map_err(|e| format!("write normal: {e}"))?;
        std::fs::write(&ht_p, &ht_b).map_err(|e| format!("write height: {e}"))?;
        std::fs::write(&orm_p, &orm_b).map_err(|e| format!("write orm: {e}"))?;
        let kb = (bc_b.len() + nm_b.len() + ht_b.len() + orm_b.len()) as f64 / 1024.0;
        maps_info = format!(" maps={kb:.1}KB->{prefix}_{{basecolor,normal,height,orm}}.png");
    }

    if let Some(ref pp) = preview_png {
        ensure_parent(pp)?;
        let png = render_tex_preview_png(&baked, show_grid);
        std::fs::write(pp, png).map_err(|e| format!("write tex preview: {e}"))?;
    }

    println!(
        "OK tex {} {}x{} wrap={} tris={} seam_a={:.4} seam_n={:.4} seam_h={:.4} ao=[{:.2}..{:.2}]{} valid=PASS",
        baked.name,
        baked.width,
        baked.height,
        baked.wrap.label(),
        baked.tri_count,
        baked.seam_albedo,
        baked.seam_normal,
        baked.seam_height,
        baked.ao_min,
        baked.ao_max,
        maps_info
    );
    Ok(())
}

fn cmd_ptex(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut out_prefix: Option<String> = None;
    let mut preview_png: Option<PathBuf> = None;
    let mut size_override: Option<usize> = None;
    let mut normal_override: Option<PtexNormalConvention> = None;
    let mut seed_override: Option<u64> = None;
    let mut show_grid = false;
    let mut dump_names: Vec<String> = Vec::new();
    let mut dump_dir: Option<PathBuf> = None;
    let mut pick_grad_img: Option<PathBuf> = None;
    let mut pick_line: (f32, f32, f32, f32) = (0.05, 0.5, 0.95, 0.5);
    let mut pick_stops: usize = 8;
    let mut pick_rad: i32 = 2;
    let mut pick_sort_lum: bool = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--pick-grad" => {
                i += 1;
                pick_grad_img = Some(PathBuf::from(
                    args.get(i).ok_or("--pick-grad requires <image.png>")?,
                ));
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') && next.contains("..") {
                        i += 1;
                        let (a, b) = next
                            .split_once("..")
                            .ok_or("bad line (expected u0,v0..u1,v1)")?;
                        let parse_uv = |s: &str| -> Result<(f32, f32), String> {
                            let (u, v) = s
                                .split_once(',')
                                .ok_or_else(|| format!("bad uv '{s}' (expected u,v)"))?;
                            Ok((
                                u.parse::<f32>().map_err(|_| format!("bad u '{u}'"))?,
                                v.parse::<f32>().map_err(|_| format!("bad v '{v}'"))?,
                            ))
                        };
                        let (u0, v0) = parse_uv(a)?;
                        let (u1, v1) = parse_uv(b)?;
                        pick_line = (u0, v0, u1, v1);
                    }
                }
            }
            "--stops" => {
                i += 1;
                pick_stops = args
                    .get(i)
                    .ok_or("--stops requires N")?
                    .parse()
                    .map_err(|_| "bad --stops")?;
            }
            "--rad" => {
                i += 1;
                pick_rad = args
                    .get(i)
                    .ok_or("--rad requires N")?
                    .parse()
                    .map_err(|_| "bad --rad")?;
            }
            "--sort" => {
                i += 1;
                let v = args.get(i).ok_or("--sort requires lum|none")?;
                pick_sort_lum = match v.to_ascii_lowercase().as_str() {
                    "lum" | "luma" | "1" | "true" => true,
                    "none" | "line" | "0" | "false" => false,
                    _ => return Err(format!("bad --sort '{v}' (use lum|none)")),
                };
            }
            "-o" | "--out" => {
                i += 1;
                out_prefix = Some(args.get(i).ok_or("-o requires output prefix")?.clone());
            }
            "--preview" => {
                i += 1;
                preview_png = Some(PathBuf::from(args.get(i).ok_or("--preview requires png path")?));
            }
            "--size" => {
                i += 1;
                let s = args.get(i).ok_or("--size requires N")?;
                let n: usize = s.parse().map_err(|_| format!("bad --size '{s}'"))?;
                size_override = Some(n.clamp(16, 4096));
            }
            "--dx" | "--directx" => normal_override = Some(PtexNormalConvention::DirectX),
            "--gl" | "--opengl" => normal_override = Some(PtexNormalConvention::OpenGL),
            "--grid" => show_grid = true,
            "--seed" => {
                i += 1;
                seed_override = Some(args.get(i).ok_or("--seed requires u64")?.parse().map_err(|_| "bad --seed")?);
            }
            "--dump" => {
                i += 1;
                let list = args.get(i).ok_or("--dump requires comma-separated buffer names")?;
                for name in list.split(',') {
                    let t = name.trim();
                    if !t.is_empty() {
                        dump_names.push(t.to_string());
                    }
                }
            }
            "--dump-dir" => {
                i += 1;
                dump_dir = Some(PathBuf::from(args.get(i).ok_or("--dump-dir requires dir path")?));
            }
            a if !a.starts_with('-') && input.is_none() => input = Some(PathBuf::from(a)),
            other => return Err(format!("unknown ptex arg '{other}'")),
        }
        i += 1;
    }

    if let Some(ref img_path) = pick_grad_img {
        let stops = sample_gradient_line_from_png(
            img_path,
            pick_line.0,
            pick_line.1,
            pick_line.2,
            pick_line.3,
            pick_stops,
            pick_rad,
            pick_sort_lum,
        )?;
        println!(
            "OK pick-grad {} stops={} sort={}\ngrad_map <src> {}",
            img_path.display(),
            stops.len(),
            if pick_sort_lum { "lum" } else { "line" },
            format_grad_stops(&stops)
        );
        return Ok(());
    }

    let in_path = input.ok_or("ptex requires <file.ptex>")?;
    let mut spec = load_ptex_file(&in_path)?;
    if let Some(sz) = size_override {
        spec.size = sz;
    }
    if let Some(nc) = normal_override {
        spec.normal_conv = nc;
    }
    if let Some(sd) = seed_override {
        spec.seed = sd;
    }

    let out = compile_ptex(&spec, &dump_names)?;

    let mut maps_info = String::new();
    if let Some(ref prefix) = out_prefix {
        let bc_p = PathBuf::from(format!("{prefix}_basecolor.png"));
        let nm_p = PathBuf::from(format!("{prefix}_normal.png"));
        let ht_p = PathBuf::from(format!("{prefix}_height.png"));
        let orm_p = PathBuf::from(format!("{prefix}_orm.png"));
        ensure_parent(&bc_p)?;
        let bc_b = out.encode_basecolor_png();
        let nm_b = out.encode_normal_png();
        let ht_b = out.encode_height16_png();
        let orm_b = out.encode_orm_png();
        std::fs::write(&bc_p, &bc_b).map_err(|e| format!("write basecolor: {e}"))?;
        std::fs::write(&nm_p, &nm_b).map_err(|e| format!("write normal: {e}"))?;
        std::fs::write(&ht_p, &ht_b).map_err(|e| format!("write height: {e}"))?;
        std::fs::write(&orm_p, &orm_b).map_err(|e| format!("write orm: {e}"))?;
        let kb = (bc_b.len() + nm_b.len() + ht_b.len() + orm_b.len()) as f64 / 1024.0;
        maps_info = format!(" maps={kb:.1}KB->{prefix}_{{basecolor,normal,height,orm}}.png");
    }

    if !out.dumps.is_empty() {
        let dir = dump_dir.unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create dump dir '{}': {e}", dir.display()))?;
        for (name, bytes) in &out.dumps {
            let p = dir.join(format!("{}_{}.png", out.name, name));
            std::fs::write(&p, bytes).map_err(|e| format!("write dump '{}': {e}", p.display()))?;
        }
    }

    if let Some(ref pp) = preview_png {
        ensure_parent(pp)?;
        let baked = ptex_to_baked(&out);
        let png = render_tex_preview_png(&baked, show_grid);
        std::fs::write(pp, png).map_err(|e| format!("write ptex preview: {e}"))?;
    }

    println!(
        "OK ptex {} {}x{} wrap={} ops={} seam_a={:.4} seam_n={:.4} seam_h={:.4} ao=[{:.2}..{:.2}]{} valid=PASS",
        out.name,
        out.width,
        out.height,
        out.wrap.label(),
        out.op_count,
        out.seam_albedo,
        out.seam_normal,
        out.seam_height,
        out.ao_min,
        out.ao_max,
        maps_info
    );
    Ok(())
}

fn cmd_validate(args: &[String]) -> Result<(), String> {
    let mut path: Option<PathBuf> = None;
    let mut expect_loop = false;
    for a in args {
        match a.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--loop" => expect_loop = true,
            s if !s.starts_with('-') && path.is_none() => path = Some(PathBuf::from(s)),
            other => return Err(format!("unknown validate arg '{other}'")),
        }
    }
    let p = path.ok_or("validate requires <file.glb|file.gltf|file.wav|file.svg>")?;
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "wav" {
        let buf = read_wav(&p)?;
        let m = analyze_wav(&buf, expect_loop);
        if !m.is_ok() {
            return Err(format!("WAV invalid: {}", m.errors.join("; ")));
        }
        println!(
            "OK validate WAV dur={:.2}s sr={} ch={} peak={:.1}dB rms={:.1}dB dc={:.3} clip={} seam={:.4}",
            m.duration_sec, m.sample_rate, m.channels, m.peak_db, m.rms_db, m.dc_offset, m.clipped_samples, m.loop_seam_delta
        );
        if !m.warnings.is_empty() {
            eprintln!("WARN {}", m.warnings.join("; "));
        }
    } else if ext == "svg" {
        let doc = load_svg_file(&p)?;
        if !doc.is_ok() {
            return Err(format!("SVG invalid: {}", doc.errors.join("; ")));
        }
        println!(
            "OK validate SVG vb={}x{} shapes={} grads={} clips={} filters={}",
            doc.view_box.2.round() as i32,
            doc.view_box.3.round() as i32,
            doc.stats.shapes,
            doc.stats.gradients,
            doc.stats.clip_paths,
            doc.stats.filters
        );
        if !doc.warnings.is_empty() {
            eprintln!("WARN {}", doc.warnings.join("; "));
        }
    } else {
        let rep = validate_gltf_file(&p)?;
        if !rep.is_ok() {
            return Err(format!("{} invalid: {}", rep.format, rep.errors.join("; ")));
        }
        println!(
            "OK validate {} prims={} tris={} verts={} pngs={}",
            rep.format, rep.primitives, rep.triangles, rep.vertices, rep.images_checked
        );
    }
    Ok(())
}

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (ws, hs) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .ok_or_else(|| format!("invalid size '{s}' (expected WxH)"))?;
    let w: u32 = ws.parse().map_err(|_| format!("bad width in '{s}'"))?;
    let h: u32 = hs.parse().map_err(|_| format!("bad height in '{s}'"))?;
    Ok((w, h))
}

#[derive(Debug, Clone)]
struct SavedCamera {
    yaw: f32,
    pitch: f32,
    /// Absent in camera files written before roll existed: 0 (level).
    roll: f32,
    fov: f32,
    fill: f32,
    ortho: bool,
    target: Option<Vec3>,
    distance: Option<f32>,
    offset: [f32; 2],
}

fn load_all_cameras(path: &Path) -> Result<std::collections::BTreeMap<String, SavedCamera>, String> {
    use std::collections::BTreeMap;
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read camera presets '{}': {e}", path.display()))?;
    let mut map = BTreeMap::new();
    // Simple deterministic JSON parser for our `{ "name": { ... }, ... }` camera preset file
    let bytes = text.as_bytes();
    let mut p = 0usize;
    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && bytes[*p].is_ascii_whitespace() {
            *p += 1;
        }
    };
    let read_str = |p: &mut usize| -> Option<String> {
        skip_ws(p);
        if *p >= bytes.len() || bytes[*p] != b'"' {
            return None;
        }
        *p += 1;
        let mut s = String::new();
        while *p < bytes.len() && bytes[*p] != b'"' {
            if bytes[*p] == b'\\' && *p + 1 < bytes.len() {
                *p += 1;
            }
            s.push(bytes[*p] as char);
            *p += 1;
        }
        if *p < bytes.len() && bytes[*p] == b'"' {
            *p += 1;
        }
        Some(s)
    };
    let read_token = |p: &mut usize| -> String {
        skip_ws(p);
        let start = *p;
        while *p < bytes.len()
            && !matches!(bytes[*p], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
        {
            *p += 1;
        }
        text[start..*p].to_string()
    };
    let read_f32_array = |p: &mut usize| -> Option<Vec<f32>> {
        skip_ws(p);
        if *p >= bytes.len() || bytes[*p] != b'[' {
            return None;
        }
        *p += 1;
        let mut vals = Vec::new();
        loop {
            skip_ws(p);
            if *p >= bytes.len() || bytes[*p] == b']' {
                if *p < bytes.len() {
                    *p += 1;
                }
                break;
            }
            let tok = read_token(p);
            if let Ok(v) = tok.parse::<f32>() {
                vals.push(v);
            }
            skip_ws(p);
            if *p < bytes.len() && bytes[*p] == b',' {
                *p += 1;
            }
        }
        Some(vals)
    };

    skip_ws(&mut p);
    if p < bytes.len() && bytes[p] == b'{' {
        p += 1;
    }
    while p < bytes.len() {
        skip_ws(&mut p);
        if p >= bytes.len() || bytes[p] == b'}' {
            break;
        }
        let Some(cam_name) = read_str(&mut p) else {
            break;
        };
        skip_ws(&mut p);
        if p < bytes.len() && bytes[p] == b':' {
            p += 1;
        }
        skip_ws(&mut p);
        if p >= bytes.len() || bytes[p] != b'{' {
            break;
        }
        p += 1;
        let mut c = SavedCamera {
            yaw: 35.0,
            pitch: 24.0,
            roll: 0.0,
            fov: 35.0,
            fill: 0.88,
            ortho: false,
            target: None,
            distance: None,
            offset: [0.0, 0.0],
        };
        while p < bytes.len() {
            skip_ws(&mut p);
            if p >= bytes.len() || bytes[p] == b'}' {
                if p < bytes.len() {
                    p += 1;
                }
                break;
            }
            let Some(k) = read_str(&mut p) else {
                break;
            };
            skip_ws(&mut p);
            if p < bytes.len() && bytes[p] == b':' {
                p += 1;
            }
            skip_ws(&mut p);
            match k.as_str() {
                "yaw" => if let Ok(v) = read_token(&mut p).parse() { c.yaw = v; },
                "pitch" => if let Ok(v) = read_token(&mut p).parse() { c.pitch = v; },
                "roll" => if let Ok(v) = read_token(&mut p).parse() { c.roll = v; },
                "fov" => if let Ok(v) = read_token(&mut p).parse() { c.fov = v; },
                "fill" => if let Ok(v) = read_token(&mut p).parse() { c.fill = v; },
                "ortho" => c.ortho = read_token(&mut p) == "true",
                "distance" => {
                    let t = read_token(&mut p);
                    c.distance = if t == "null" { None } else { t.parse().ok() };
                }
                "target" => {
                    if p < bytes.len() && bytes[p] == b'[' {
                        if let Some(v) = read_f32_array(&mut p) {
                            if v.len() == 3 {
                                c.target = Some(Vec3::new(v[0], v[1], v[2]));
                            }
                        }
                    } else {
                        let _ = read_token(&mut p);
                        c.target = None;
                    }
                }
                "offset" => {
                    if let Some(v) = read_f32_array(&mut p) {
                        if v.len() == 2 {
                            c.offset = [v[0], v[1]];
                        }
                    }
                }
                _ => {
                    if p < bytes.len() && bytes[p] == b'[' {
                        let _ = read_f32_array(&mut p);
                    } else if p < bytes.len() && bytes[p] == b'"' {
                        let _ = read_str(&mut p);
                    } else {
                        let _ = read_token(&mut p);
                    }
                }
            }
            skip_ws(&mut p);
            if p < bytes.len() && bytes[p] == b',' {
                p += 1;
            }
        }
        map.insert(cam_name, c);
        skip_ws(&mut p);
        if p < bytes.len() && bytes[p] == b',' {
            p += 1;
        }
    }
    Ok(map)
}

fn load_camera_preset(path: &Path, name: &str) -> Result<SavedCamera, String> {
    let map = load_all_cameras(path)?;
    map.get(name).cloned().ok_or_else(|| {
        let avail: Vec<&str> = map.keys().map(|s| s.as_str()).collect();
        format!(
            "camera preset '{name}' not found in '{}' (available: {})",
            path.display(),
            if avail.is_empty() { "none".to_string() } else { avail.join(", ") }
        )
    })
}

fn save_camera_preset(path: &Path, name: &str, cam: &SavedCamera) -> Result<(), String> {
    let mut map = load_all_cameras(path)?;
    map.insert(name.to_string(), cam.clone());
    let mut out = String::from("{\n");
    let total = map.len();
    for (idx, (k, c)) in map.iter().enumerate() {
        let tgt = match c.target {
            Some(v) => format!("[{:.4}, {:.4}, {:.4}]", v.x, v.y, v.z),
            None => "null".to_string(),
        };
        let dist = match c.distance {
            Some(d) => format!("{:.4}", d),
            None => "null".to_string(),
        };
        let comma = if idx + 1 < total { "," } else { "" };
        out.push_str(&format!(
            "  \"{k}\": {{\"yaw\": {:.3}, \"pitch\": {:.3}, \"roll\": {:.3}, \"fov\": {:.3}, \"fill\": {:.3}, \"ortho\": {}, \"target\": {tgt}, \"distance\": {dist}, \"offset\": [{:.4}, {:.4}]}}{comma}\n",
            c.yaw, c.pitch, c.roll, c.fov, c.fill, c.ortho, c.offset[0], c.offset[1]
        ));
    }
    out.push_str("}\n");
    ensure_parent(path)?;
    std::fs::write(path, out)
        .map_err(|e| format!("failed to write camera presets '{}': {e}", path.display()))
}

fn print_usage() {
    println!(
        r#"Dullahan Artisan (`artisan`) — headless LLM-native 3D PBR & procedural audio compiler

USAGE:
  artisan pal [<file.pal>] [-o <prefix>] [--sheet <png>]
              [--ref <png> [--grid <png>] [--render <png>] [--crop u0,v0,u1,v1] [--size WxH] [--pick "[label:]u,v[>u2,v2]; ..."] [--pick-size 5]]
  artisan mesh <file.mdl> [-p <pal>] [-o <out.glb|.gltf>] [--ext-pal <prefix>]
               [--ov old:new[,old2:new2]] [--morph name:w[,...]] [--bake-ao] [--ao-samples N] [--ao-radius R] [--ao-strength S]
               [--tris N] [--lod r1,r2,...] [--render <png>] [--turn <png>] [--focus <id>] [--only ids] [--hide ids]
               [--mode shaded|matcap|orientation|normals|silhouette] [--ref <png> --compare side-by-side|overlay|silhouette|contour|wire|grid] [--crop u0,v0,u1,v1]
               [--fit-pts "[label[!]:]x,y,z=u,v; ..." [--fit-roll]] [--probe-pts "[label:]x,y,z; ..."] [--pick "[label:]u,v[>u2,v2]; ..."] [--pick-size 5]
               [--camera <name>] [--save-camera <name>] [--target x,y,z] [--distance M] [--offset dx,dy]
               [--anim <name>] [--paths <png>] [--track n1,n2] [--anim-sheet <png>] [--frames N]
               [--size WxH] [--yaw D] [--pitch D] [--roll D] [--fov D] [--fill F]
               [--bg #hex] [--ortho] [--wire] [--colliders] [--bones] [--sockets] [--lattice] [--hud 0|1]
  artisan sfx <file.sfx> [-k <kit>] [-o <out.wav>] [--var N]
              [--plot <png>] [--size WxH] [--seed S]
  artisan svg <file.svg> [-o <out.png>] [--preview <qa.png>]
              [--size WxH] [--scale S] [--bg #hex|checker]
              [--9slice T,R,B,L] [--grid] [--hud 0|1] [--bleed 0|1]
  artisan terrain <file.ter> [-p <pal>] [-o <prefix>] [--preview <diag.png>]
                  [--mesh <out.glb|.gltf>] [--render <3d.png>] [--turn <turn.png>]
                  [--grid N] [--tris N] [--skirt 0|1] [--smooth 0|1] [--col <node>] [--seed S]
  artisan terrain --from-heightmap <h.png> [--weightmap <w.png>] [-p <pal>] [--world W,H,D]
                  [--mesh <out.glb|.gltf>] [--render <3d.png>] [--preview <diag.png>] [--grid N] [--tris N]
  artisan tex <file.tex> [-p <pal>] [-o <prefix>] [--preview <qa.png>]
              [--size N|WxH] [--gl|--dx] [--grid] [--seed S]
  artisan ptex <file.ptex> [-o <prefix>] [--preview <qa.png>] [--size N]
               [--gl|--dx] [--grid] [--seed S] [--dump b1,b2] [--dump-dir <dir>]
  artisan ptex --pick-grad <img.png> [u0,v0..u1,v1] [--stops 8] [--rad 2] [--sort lum|none]
  artisan validate <file.glb|.gltf|.wav|.svg> [--loop]
  artisan spec [pal|mesh|sfx|svg|terrain|tex|ptex]"#
    );
}

fn cmd_spec(args: &[String]) -> Result<(), String> {
    let topic = args.first().map(|s| s.as_str()).unwrap_or("all");
    if matches!(topic, "-h" | "--help") {
        print_usage();
        return Ok(());
    }
    if topic == "all" || topic == "pal" {
        println!(
            r#"=== PAL (.pal) ===
Header: grid <C>x<R>@<tilePx> [bg=#RRGGBB] [emit_strength=1]   (or shorthand: grid 8@16 / 8x16)
Swatch: <name> <#hex[>#hex...]> [rough=.88] [metal=0] [emissive=-|#hex|1[*strength]] [ao=1] [es=1] [span=N|WxH] [dir=h|v] [at=c,r]
Output: <prefix>_basecolor.png (RGBA sRGB), <prefix>_orm.png (R=AO G=Rough B=Metal), <prefix>_emissive.png (RGB)
Note:   #RRGGBBAA with alpha<FF auto-routes triangles into an optional 2nd BLEND draw call.
        Multi-stop gradients (#c0>#c1[>#c2...], plus optional '>' ramps on rough/metal/emissive/ao) span 1+ cells
        (span=2|3 or span=WxH, dir=h|v) and auto-enable smooth LINEAR glTF sampling (+0.5px inset, zero tile bleed).
        HDR emissive multipliers (#hex*4.5 or es=4.5 / emit_strength=4.5) emit glTF KHR_materials_emissive_strength
        with the palette max strength and linear-scale _emissive.png texels to preserve 1 draw call.
"#
        );
    }
    if topic == "all" || topic == "mesh" {
        println!(
            r#"=== MESH (.mdl) — Right-handed Y-up (+X right, +Y up, +Z front, Y=0 ground), CCW outward ===
Directives: pal <rel.pal> | inc <rel.mdl> (or use <rel.mdl>) | ao [strength=.68] [radius=0] [samples=24] | $var = <expr>
Textures:   tex <name> <path.tex|path.svg|png_prefix> [tile=2,2] [res=512] [emit=0] [alpha=opaque|blend|mask] [rough=.85] [ds=0|1]
            band <name> <tex_name> <v0..v1|u0,v0,u1,v1>             (named trim-sheet band; use directly as <mat> or uv=<band>!)
Blocks:     def <name> [p1=def1 p2 ...] ... end | grp [@id] [mat] [x,y,z] [flags...] ... end
ChildNodes: node <name> [x,y,z] [r=rx,ry,rz] [s=sx,sy,sz] [m=...] ... end  (nestable glTF child mesh w/ local pivot!)
Sockets:    socket <name> [x,y,z] [r=rx,ry,rz] [bone=<name>] [m=x|y|z|xz]  (empty transform child node; valid at root, inside grp/use, inside node, or inside skel; inherits enclosing grp transforms & auto-mirrors _L<->_R)
Skeleton:   skel ... end  (alias: rig; exports glTF 2.0 `skins` w/ auto smooth skinning + optional rigid `bone=<name>`)
            bone <name> <parent|-> <head_x,y,z> <tail_x,y,z> [r=rad] [falloff=3] [m=x]
            socket <name> <parent_bone|-> <x,y,z> [r=rx,ry,rz] [m=x|y|z|xz]
Morphs:     morph <name> [w=0] ... end  (alias: shape; glTF 2.0 morph targets + mesh.extras.targetNames)
            scale   [@tag] <sx,sy,sz> [at=x,y,z] [r=rad] [m=x]
            move    [@tag] <dx,dy,dz> [at=x,y,z] [r=rad] [m=x]  (alias: shift)
            pull    [@tag] <x,y,z> r=<rad> d=<dx,dy,dz> [m=x]   (soft spherical pull)
            rot     [@tag] <rx,ry,rz> [at=x,y,z] [r=rad] [m=x]
            inflate [@tag] [x,y,z] [r=rad] amt=<dist> [m=x]     (alias: push, bulge)
Actions:    anim <name> [dur=1] [fps=24] [loop=0|1] ... end   (alias: action; glTF 2.0 animations + extras.events)
            key <sec|Nf> <node|bone> [p=x,y,z] [dp=dx,dy,dz] [r=rx,ry,rz] [s=u|sx,sy,sz] [i=step|lin|ease|easein|easeout|cubic]
            ik  <sec|Nf> <effector_bone> p=x,y,z [pole=px,py,pz] [chain=2] [tip=0|1] [i=...]  (2-bone analytical & FABRIK IK!)
            mw  <sec|Nf> <morph_name> <weight> [i=step|lin|ease|easein|easeout|cubic]         (animates glTF morph weights!)
            ev  <sec|Nf> <event_name> [data...]               (e.g. ev 0.00 sfx:footstep_l)
Colliders:  col <node_name> [x,y,z] [flags...] ... end   (exports separate child glTF node; mat optional inside)
ConvexHull: hull [@id] [mat] [x,y,z] [bev=b] [flags...] ... end  (3D convex hull wrapping child prims and/or `pt x,y,z` / `pts ...`; works inside `col`)
LatticeFFD: lattice [@id] [x,y,z] [res=3,3,3] [interp=bspline|linear] [pad=0] [divs=nx,ny,nz] [target=@tag|all] ... end  (alias: ffd)
            Edits: move <[u,v,w]> <dx,dy,dz> | scale <[u,v,w]> <s|sx,sy,sz> [pivot=center|origin|x,y,z] | rot <[u,v,w]> <rx,ry,rz> | align <[u,v,w]> <x|y|z=V>
                   (each selector component in [u,v,w] accepts *, single index i, or range a..b; wraps child prims OR deforms target=@tag|all)
SkinLoft:   skin [@id] <mat> [x,y,z] [cap=1] [closed=0|1] [curve=catmull|chaikin|bezier] [sub=4] [flags...] ... end
            ring [z=<v>|y=<v>|x=<v>] <[!]u0:v0,...> [curve=...] [sub=4]  |  band [s=r0..r1] <i0..i1> <mat>  (! pins sharp corners in curve/subdiv)
Booleans:   csg [@id] [mat] [x,y,z] [simplify=1] [weld=1e-4] [flags...] ... end   (exact BSP mesh ops: add/sub/int <prim|use|grp>; auto coplanar face merge)
Metaballs:  sdf [@id] [mat] [x,y,z] [res=28] [sm=1] ... end   (Surface-Nets organic sculpting)
            SDF prims: sph <x,y,z> <r> | ell <x,y,z> <rx,ry,rz> | cap <x0,y0,z0> <x1,y1,z1> <r0[,r1]>
                       box <x,y,z> <sx,sy,sz> [rnd=r] | cyl <x,y,z> <r,h> [rnd=r] | tor <x,y,z> <R,r>
            SDF ops:   [add|sub|int|paint] <prim> ... [k=0] [r=rx,ry,rz] [m=x|y|z|xz]
Instance:   use [@id] <name> [x,y,z] [param=val ...] [flags...] [ov=old:new,...]
Decals:     decal [@id] <path.svg> <x,y,z> <w,h> [res=256] [emit=0] [alpha=blend|mask|opaque] [rough=.45] [ds=0|1] [flags...]  (alias: svg)
Materials:  <swatch_name> | <tex_name> | <band_name> | cell:c,r | uv:u,v
Primitives (1 line each; prefix `!` on any curve vertex to pin a sharp corner):
  box [@id] <mat> <x,y,z> <sx,sy,sz>          [t=tx,tz] [o=ox,oz] [bev=b] [fc=...]
  cyl [@id] <mat> <x,y,z> <r,h|rb,rt,h>       [seg=12] [cap=1] [bev=b] [fc=...]   (rt=0 -> cone)
  cap [@id] <mat> <x,y,z> <r,h|rb,rt,h>       [seg=10] [rings=4]
  wdg [@id] <mat> <x,y,z> <sx,sy,sz>          [fc=...]   (vertical back -Z, slope toward +Z)
  pyr [@id] <mat> <x,y,z> <sx,sy,sz>          [sides=4] [o=ox,oz] [fc=...]
  ico [@id] <mat> <x,y,z> <r>                 [sub=1] [jit=0] [seed=1] [mats=m1,m2,...]
  tor [@id] <mat> <x,y,z> <R,r>               [seg=16] [tseg=8]
  pri [@id] <mat> <x,y,z> <depth> <x:y,...>   [bev=b] [bseg=1..4] [curve=catmull|chaikin|bezier] [sub=4] [hole=...] [fc=...]
      (extrudes 2D XY polygon symmetrically over z=[-depth/2..+depth/2]; a=o keeps exact X,Y; a=b grounds min-Y to 0;
       optional block form `pri ... \n hole [mat] <x:y,...> [curve=...] [sub=4] \n end` for interior or open-edge cutouts)
  lat [@id] <mat> <x,y,z> <r:y,...>           [seg=12] [cap=1] [curve=...] [sub=4] [fc=...]
  tub [@id] <mat> <x,y,z> <r|r0,r1> <x:y:z,.> [seg=8] [cap=1] [curve=...] [sub=4]
  lof [@id] <mat> <x,y,z> <x:y:z/rx:ry[/tw][/mat],...> [seg=10] [ph=0] [cap=1] [curve=...] [sub=4]
  sweep [@id] <mat> <x,y,z> prof=<x:y,...> path=<x:y:z[/sx[:sy]][/tw],...> [curve=...] [sub=4] [closed=1|0] [cap=1] [fc=...]
  ter [@id] <mat> <x,y,z> <sx,sz>             [sub=8,8] [jit=.08] [mnd=0] [pin=1] [thk=0] [seed=1] [mats=...] [fc=...]
  tri [@id] <mat> <x0:y0:z0> <x1:y1:z1> <x2:y2:z2> [ds=0|1] [off=.001] [fc=...]
  quad [@id] <mat> <p0> <p1> <p2> <p3>        [uv=u0,v0,u1,v1|band] [uvs=] [uvo=] [uvr=] [ds=0|1]
  rib [@id] <mat> <x,y,z> <w0,w1,h[,curve]>   [seg=4] [ds=1] [off=.001] [fc=...]   (curved tapered blade/ribbon)
Universal flags:
  r=rx,ry,rz  s=u|sx,sy,sz  a=c|b|t|o (default c for centered, b for rib, o for pri/lat/tub/lof/sweep/skin/hull/ter)
      (TRS order: T(pos)*Rz*Ry*Rx*S — r= rotates local geometry around its origin before translating by pos; a=o prisms rotate around 2D (0,0))
  m=x|y|z|xz  sm=0|1|w (crease-aware smooth)  wn=1|2..12 (face-weighted normals for crisp 1-seg bevels!)
  subdiv=1..3  crease=mat|<deg>|mat,<deg>     (Catmull-Clark subdivision preserving sharp material/angle creases & <=120 deg patch corners)
  grad=[-]x|y|z|r[:t0..t1]|none               (projects gradient swatches; auto +Y on prims, shared bbox on grp/use)
  uv=<box[:scale]|world[:scale]|local[:scale]|band|v0..v1|u0,v0,u1,v1>  boxuv=<scale>  uvs=su[,sv]  uvo=ou,ov  uvr=deg
      (Blender-style 6-axis box UV unwrap on prims, grp, csg, hull, skin; world mode aligns bricks/stones seamlessly!)
  shear=amt:along:toward  taper=s|s0,s1:along  bend=deg:along[:toward]  twist=deg:axis
  rep=N:dx,dy,dz[:rx,ry,rz]  rad=N:R[:axis][:startDeg]  crep=N:x0:y0:z0,x1:y1:z1,...[:align=0|1]
  fc=t:m,b:m,s:m,f:m,k:m,l:m,r:m,sl:m
CLI flags:  --ov old:new[,old2:new2]  --ext-pal <prefix>  --sockets  --lattice  --bake-ao [--ao-samples N --ao-radius R --ao-strength S]  --tris N  --lod 0.5,0.25
            --mode shaded|matcap|orientation|normals|silhouette  --only @a,@b  --hide @a  --ref ref.png --compare side-by-side|overlay|silhouette|contour|wire|grid --crop u0,v0,u1,v1
            --fit-pts "[label[!]:]x,y,z=u,v; ..."  --probe-pts "[label:]x,y,z; ..."  --pick "[label:]u,v[>u2,v2]; ..." [--pick-size 5]
            --camera <name>  --save-camera <name>  --target x,y,z  --distance M  --offset dx,dy
"#
        );
    }
    if topic == "all" || topic == "sfx" {
        println!(
            r#"=== SFX (.sfx / .kit) — Left-to-right pipe DSP & sequencer ===
Header: sfx <name> [dur=1 | bpm=120 bars=2 bpb=4] [sr=44100] [ch=2] [loop=0|1] [xfade=.02] [curve=lin|eqp] [norm=-1] [seed=1]
Kit/Vars: use <rel.kit> | $var = <expr> | def <voice> ... end | grp [flags] [| fx...] ... end | bus | <fx...>
Generators (+ common flags: g= pan= t= tb= dur= env=a,d,s,r|t:v,... penv=v0>v1:dt[:exp|lin|log|sm]|t0:v0,t1:v1,... cenv=... lfo=tgt:hz:dep[:wav][:ph] cl=0|1 flt=m:fc:q):
  osc <sin|tri|saw|sqr|pls> <hz|note> [pwm=.5] [ph=0..1]
  ssaw <hz|note> [w=saw] [v=5] [det=12] [spr=.8]
  fm <hz|note> [mr=2] [mi=2.5] [md=sec] [ph=0..1]
  mod <hz|note> p=<r:amp[:dec],...> [abs=0|1]
  plk <hz|note> [damp=.992] [br=.65]
  noi <white|pink|brown|crackle> [dens=40] [st=1]
Composition:
  ref <voice> [note=C4|freq=440|semi=0] [t=|tb=] [dur=] [g=] [pan=] [| fx...]
  pat <voice> "<X.x.o.g.>" [step=.25] [swing=0] [rep=1] [tb=0] [g=] [pan=] [| fx...]
  seq <voice> "<C3:1 [E3,G3]:1 -:0.5 D3:.5@.7>" [gate=.9] [rep=1] [tr=0] [tb=0] [g=] [pan=] [| fx...]
  sct <voice> n=12 [win=0..1] [gap=.01] [pr=-3..3] [gr=.5..1] [pan=-.5..0.5] [seed=1] [| fx...]
Pipe FX (| ...):
  flt <lp|hp|bp|notch|bell> <fc> [q=.707] [db=0] [mix=1]
  drv <amt> [asym=0] [mix=1] | crush <bits> [rate=11025] [mix=1]
  cho [rate=.5] [depthMs=3] [mix=.4] [dly=12] | dly <sec|b=beats> [mix=.3] [fb=.35] [damp=4000] [pp=0|1]
  rev [room=.75] [mix=.3] [damp=.4] [pre=0] | cmp [thr=-12] [rat=3] [atk=.01] [rel=.12] [mk=0] | wid <0..2>"#
        );
    }
    if topic == "all" || topic == "svg" {
        println!(
            r##"=== SVG (.svg) — Zero-dependency Game-UI SVG validator & PNG rasterizer ===
Root:      <svg viewBox="x y w h" [width="w"] [height="h"]>
Shapes:    <rect rx ry> <circle> <ellipse> <line> <polyline> <polygon> <path d="M L H V C S Q T A Z">
Structure: <g> <defs> <use href="#id" x y> <clipPath id>
Paint:     fill, stroke, fill-opacity, stroke-opacity, opacity, fill-rule (nonzero|evenodd), style="..."
           #RGB/#RGBA/#RRGGBB/#RRGGBBAA, rgb(), rgba(), named colors, currentColor, url(#grad)
Stroke:    stroke-width, stroke-linecap (butt|round|square), stroke-linejoin (miter|round|bevel),
           stroke-miterlimit, stroke-dasharray, stroke-dashoffset
Gradients: <linearGradient x1 y1 x2 y2> <radialGradient cx cy r fx fy>
           gradientUnits (objectBoundingBox|userSpaceOnUse), gradientTransform, spreadMethod, href, <stop>
Filters:   <filter id> with <feGaussianBlur stdDeviation> (+ <feMerge> SourceGraphic) or <feDropShadow>
Transform: translate, scale, rotate(deg [cx cy]), skewX, skewY, matrix
Notes:     Render fonts/text in-engine for localization (<text> emits a warning and is skipped).
           -o emits transparent RGBA PNG with GPU alpha-bleed (--bleed 1); --preview adds checkerboard,
           viewBox frame, HUD telemetry, optional --grid and --9slice T,R,B,L guides."##
        );
    }
    if topic == "all" || topic == "terrain" {
        println!(
            r#"=== TERRAIN (.ter) — Eroded 16-bit heightmaps, biome weightmaps & low-poly decimated GLB ===
Header:    terrain <name> [size=256] [world=100,24,100] [seed=42] [sea=0]  |  pal <rel.pal>  |  $var = expr
Stamps:    (normalized u,v in [-0.5..0.5], 0,0 = center)
  base <sketch.png> [scale=1] [bias=0] [blur=0]
  island [r=.44] [falloff=2] [h=.28]
  peak <u,v> <r> <h> [sharp=1.4] [op=add|max|set]
  ridge <u0,v0> <u1,v1> <w> <h> [sharp=1.35] [op=max|add]  (or polyline u0:v0,u1:v1,...)
  plateau <u,v> <r> <h> [flat=.72] [blend=.95]   (buildable flat pad / mesa)
  valley <u0,v0> <u1,v1> <w> <depth> [flat=.28]  (carves river / pass / road)
  crater <u,v> <r> <depth> [rim=.18]  |  slope <dir_deg> <lo> <hi>  |  smooth [iters=2]  |  norm
Noise:     noise <fbm|ridge|billow|warp> [oct=5] [freq=3] [amp=.18] [lac=2.05] [gain=.5] [mask=all|high|low|slope]
Erosion:   erode [drops=45000] [inertia=.12] [cap=4] [dep=.25] [ero=.3] [evap=.02] [rad=2] [steps=48] [thermal=8] [talus=.012]
Splats:    splat <r|g|b|a> <mat_name> [h=0..1] [slope=0..90] [flow=0..1] [w=1] [sharp=10]
Outputs:   -o <prefix> -> _height16.png (16-bit lossless), _splat.png (RGBA), _normal.png (RGB)
           --preview -> 2x2 QA sheet (hillshade, elevation heatmap, flow/erosion, biome splatmap)
           --mesh out.glb [--grid 64] [--tris 2500] [--skirt 1] [--col terrain-colonly]"#
        );
    }
    if topic == "all" || topic == "tex" {
        println!(
            r#"=== TEX (.tex) — Seamless 3D-to-2D PBR texture & trim-sheet baker + SVG detail layering ===
Header:    tex <name> [size=1024] [tile=2,2] [depth=.2] [wrap=xy|x|y|none] [normal=gl|dx] [ao_rad=.14] [ao_str=1] [vary=.05] [seed=42]
           pal <rel.pal>  |  $var = expr
3D Relief: mesh <rel.mdl>   OR   mesh ... end  (full .mdl relief; X in [-tile_w/2..+tile_w/2], Y in [-tile_h/2..+tile_h/2], +Z toward camera; auto-wrapped!)
           stones [rows=6] [cols=4] mats=m1,m2,... [mortar=m] [gap=.03] [bev=.022] [h=.08..0.14] [tilt=3] [stagger=.5] [jx=.14] [jy=.08] [y=y0..y1] [vary=.06]
Details:   (100% tile-wrapped & geometry-aware via baked height, HBAO, curvature & normals!)
           grain  [scale=16] [amp=.06] [rough=.08] [bump=.004] [mask=all|cavity|edge|up|high|low] [seed=11]
           edge   [#hex] [str=.45] [thresh=.14] [chip=.35] [rough=.88] [bump=-.004] [scale=14] [seed=22]
           cavity [#hex] [str=.55] [depth=.45] [rough=.96]
           moss   [#hex] [alt=#hex] [str=.85] [cov=.48] [up=.65] [cav=.78] [y=y0..y1] [rough=.94] [bump=.006] [scale=6] [seed=33]
           svg    <rel.svg> [blend=over|mul|add|screen|height] [opacity=1] [mask=all|cavity|edge|up|high|low] [rough=] [metal=] [height=0] [blur=1.2] [ao=.55]
Outputs:   -o <prefix> -> _basecolor.png, _normal.png (GL +Y or DX -Y), _height.png (16-bit), _orm.png (R=HBAO, G=Rough, B=Metal)
           --preview -> 2x2 QA sheet (tiled PBR w/ optional --grid seams, 3D PBR sphere/pillar, normal map, height|AO split)"#
        );
    }
    if topic == "all" || topic == "ptex" {
        println!(
            r#"=== PTEX (.ptex) — Standalone periodic procedural PBR texture graph (Substance-style buffer DAG) ===
Header:    ptex <name> [size=512] [tile=2,2] [depth=.14] [wrap=xy|x|y|none] [normal=gl|dx] [seed=42]  |  $var = expr
Syntax:    <dst> = <op> [args...] [key=val ...]   (rebinding allowed; literals 0.5 / #RRGGBB accepted in blend/mix/out)
Generators:
  const <val|#hex>
  load      <rel.png> [mode=gray|color|r|g|b|a]   (imports 8/16-bit heightmaps, .tex bakes, or masks!)
  fbm       [scale=4[,4]] [oct=4] [lac=2] [gain=.5] [ridge=0|1] [seed=]
  voronoi   [scale=6[,6]] [jitter=.9] [mode=f1|f2|f2_minus_f1|edge|id] [seed=]
  shape     <disc|box|paraboloid|cone|pyramid|blade> [w=.8] [h=.8] [bev=.15] [rot=0] [curve=0]
  gradient  [dir=x|y|radial|deg] [freq=1] [wave=0|1]
  tile_grid [rows=6] [cols=4] [stagger=.5] [gap=.015] [bev=.025] [rand_h=.15] [tilt=.06] [out_id=<buf>] [seed=]
  splatter  <stamp> [mask=<buf>] [count=120] [scale=.08..0.16] [aspect=1] [rot=0..360] [h=.5..1] [mode=max|add|over] [out_id=<buf>] [seed=]
Filters & Warps (all 100% periodic seamless):
  blur       <src> [rad=2] [aniso=0|1] [angle=0]
  warp       <src> by=<gray> [str=.05]
  dir_warp   <src> by=<gray> [str=.08] [angle=0]
  slope_blur <src> by=<gray> [str=.02] [samples=8] [mode=min|max|avg]
  flood_fill <mask> [thresh=.5] [mode=id|grad_x|grad_y|rand_grad|size] [seed=]
  distance   <mask> [thresh=.5] [max=.15] [inside=0|1]
  quantize   <src> [steps=6] [smooth=.15]
  transform  <src> [tile=1,1] [off=0,0] [rot=0]
Tone, Blends & Color:
  levels <src> [in=0..1] [out=0..1] [gamma=1] | auto_levels <src> | hist_scan <src> [pos=.5] [contrast=.5]
  invert <src> | pow <src> <exp> | clamp <src> [range=0..1]
  blend  <a> <b> [mode=copy|add|sub|mul|screen|max|min|overlay|soft_light] [str=1] [mask=<gray>]
  height_blend <bot> <top> [offset=0] [contrast=.65] [out_mask=<buf>]
  mix    <a> <b> by=<gray>
  grad_map <gray> #c0[@p0] #c1[@p1] ... [pos=p0,p1,...]  |  hsl <col> [h=0] [s=1] [l=1]
  grad_map <gray> from=<rel.png> [line=u0,v0..u1,v1] [stops=8] [rad=2] [sort=lum|none]  (extracts photo gradient!)
PBR & Output:
  curvature <h> [rad=2.5] [str=1]  |  hbao <h> [rad=.08] [str=1.2] [dirs=8]
  out albedo=<buf|#hex> [height=<buf>] [rough=<buf|val>] [metal=<buf|val>] [ao=<buf|val>]
CLI:       -o <prefix> -> _basecolor.png, _normal.png, _height.png, _orm.png | --preview <qa.png> [--grid] | --dump b1,b2 [--dump-dir dir]"#
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_cameras_keep_their_roll_and_older_files_load_level() {
        let dir = std::env::temp_dir().join(format!("artisan_cam_test_{}", std::process::id()));
        let path = dir.join("model.cameras.json");
        let cam = SavedCamera {
            yaw: 51.5,
            pitch: -3.7,
            roll: 1.54,
            fov: 35.7,
            fill: 0.88,
            ortho: false,
            target: Some(Vec3::new(31.6, 6.3, 8.1)),
            distance: Some(32.2),
            offset: [-0.1255, 0.3289],
        };
        save_camera_preset(&path, "street", &cam).unwrap();
        let back = load_camera_preset(&path, "street").unwrap();
        assert!((back.roll - 1.54).abs() < 1e-3 && (back.yaw - 51.5).abs() < 1e-3);

        // a file written before roll existed
        std::fs::write(&path, r#"{
  "old": {"yaw": 10.000, "pitch": 5.000, "fov": 30.000, "fill": 0.880, "ortho": false, "target": null, "distance": null, "offset": [0.0000, 0.0000]}
}
"#).unwrap();
        let old = load_camera_preset(&path, "old").unwrap();
        assert_eq!(old.roll, 0.0);
        assert!((old.yaw - 10.0).abs() < 1e-3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
