use std::collections::HashMap;
use std::path::Path;

use dullahan_artisan::common::png::inspect_and_verify_png;
use dullahan_artisan::mesh::gltf::{export_glb, export_gltf_json};
use dullahan_artisan::mesh::palette::Palette;
use dullahan_artisan::mesh::parser::{
    compile_model, compile_model_with_dir, load_and_compile_model,
    load_and_compile_model_with_overrides,
};
use dullahan_artisan::mesh::render::{
    render_anim_paths_png, render_anim_sheet_png, render_to_png, render_turntable_png,
    CompareMode, RefImage, RenderMode, RenderOptions,
};
use dullahan_artisan::mesh::validator::{validate_glb_bytes, validate_gltf_json_str};
use dullahan_artisan::sfx::diagnostics::{analyze_wav, render_diagnostic_png};
use dullahan_artisan::sfx::engine::render_sound;
use dullahan_artisan::sfx::parser::{load_sound_file, parse_sound_doc};
use dullahan_artisan::sfx::wav::{decode_pcm16_bytes, encode_pcm16_bytes};
use dullahan_artisan::svg::parser::{load_svg_file, parse_svg};
use dullahan_artisan::svg::raster::{render_svg_png, SvgRenderOptions};
use dullahan_artisan::terrain::mesher::{build_terrain_mesh, TerrainMeshOptions};
use dullahan_artisan::terrain::parser::load_terrain_file;
use dullahan_artisan::terrain::preview::render_terrain_preview_png;
use dullahan_artisan::terrain::sim::{build_from_heightmap_png, simulate_terrain};

#[test]
fn palette_and_all_example_models_build_validate_render() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let sheet = pal.render_swatch_sheet_png();
    assert!(inspect_and_verify_png(&sheet).is_ok());

    for mdl in [
        "examples/models/offroad_4x4.mdl",
        "examples/models/modular_dungeon_kit.mdl",
        "examples/models/props_shotgun_medkit.mdl",
        "examples/models/fox_on_stones.mdl",
        "examples/models/workbench_tools.mdl",
        "examples/models/clockwork_automaton.mdl",
        "examples/models/cyberpunk_street.mdl",
    ] {
        let (parsed, p, _) = load_and_compile_model(Path::new(mdl), None).unwrap();
        assert!(!parsed.mesh.tris.is_empty(), "{mdl} produced 0 tris");

        let (glb, stats_glb) = export_glb(&parsed.mesh, &p, &parsed.name, None).unwrap();
        let rep_glb = validate_glb_bytes(&glb).unwrap();
        assert!(rep_glb.is_ok(), "{mdl} GLB errors: {:?}", rep_glb.errors);
        let expected_imgs = 3 + parsed
            .mesh
            .textures
            .iter()
            .map(|tm| 1 + tm.orm_png.is_some() as usize + tm.normal_png.is_some() as usize)
            .sum::<usize>();
        assert_eq!(rep_glb.images_checked, expected_imgs);

        let (gltf, stats_gltf) = export_gltf_json(&parsed.mesh, &p, &parsed.name, None).unwrap();
        let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
        assert!(rep_gltf.is_ok(), "{mdl} glTF errors: {:?}", rep_gltf.errors);
        assert_eq!(stats_glb.draw_calls, stats_gltf.draw_calls);

        // External shared atlas mode
        let (gltf_ext, _) = export_gltf_json(&parsed.mesh, &p, &parsed.name, Some("../palette")).unwrap();
        let rep_ext = validate_gltf_json_str(&gltf_ext).unwrap();
        assert!(rep_ext.is_ok(), "{mdl} ext glTF errors: {:?}", rep_ext.errors);

        // Render quick hero + turntable PNGs and verify PNG integrity
        let mut opts = RenderOptions::default();
        opts.width = 240;
        opts.height = 180;
        let hero = render_to_png(&parsed.mesh, &p, &opts);
        assert!(inspect_and_verify_png(&hero).is_ok());
        let turn = render_turntable_png(&parsed.mesh, &p, &opts);
        assert!(inspect_and_verify_png(&turn).is_ok());
    }
}

#[test]
fn all_example_sfx_synthesize_validate_and_plot() {
    for (path, is_loop) in [
        ("examples/audio/footstep_gravel.sfx", false),
        ("examples/audio/boss_impact_sfx.sfx", false),
        ("examples/audio/woodland_ambience.sfx", true),
        ("examples/audio/arcade_anthem_loop.sfx", true),
    ] {
        let doc = load_sound_file(Path::new(path), None).unwrap();
        assert_eq!(doc.loop_mode, is_loop);
        let buf = render_sound(&doc, 0, None).unwrap();
        let metrics = analyze_wav(&buf, is_loop);
        assert!(metrics.is_ok(), "{path} errors: {:?}", metrics.errors);
        assert!(metrics.dc_offset < 0.02, "{path} DC offset too high: {}", metrics.dc_offset);
        assert_eq!(metrics.clipped_samples, 0, "{path} clipped samples");
        if is_loop {
            assert!(
                metrics.loop_seam_delta < 0.05,
                "{path} seam delta too high: {}",
                metrics.loop_seam_delta
            );
        }

        // Roundtrip PCM16 WAV encoding/decoding
        let wav_bytes = encode_pcm16_bytes(&buf);
        let decoded = decode_pcm16_bytes(&wav_bytes).unwrap();
        assert_eq!(decoded.len(), buf.len());

        // Diagnostic PNG verification
        let png = render_diagnostic_png(&buf, &metrics, &doc.name, is_loop, 640, 420);
        assert!(inspect_and_verify_png(&png).is_ok());
    }

    // Verify variation mode produces distinct takes
    let doc = load_sound_file(Path::new("examples/audio/boss_impact_sfx.sfx"), None).unwrap();
    let v1 = render_sound(&doc, 1, None).unwrap();
    let v2 = render_sound(&doc, 2, None).unwrap();
    let diff: f64 = v1.left.iter().zip(v2.left.iter()).map(|(a, b)| (a - b).abs()).sum();
    assert!(diff > 1.0, "expected distinct audio variations");
}

#[test]
fn example_svg_validates_and_renders() {
    let doc = load_svg_file(Path::new("examples/ui/dullahan_hud.svg")).unwrap();
    assert!(doc.is_ok(), "SVG errors: {:?}", doc.errors);
    assert!(doc.warnings.is_empty(), "unexpected SVG warnings: {:?}", doc.warnings);
    assert!(doc.stats.shapes > 100);
    assert!(doc.stats.gradients >= 10);

    let opts = SvgRenderOptions::for_doc(&doc);
    let png = render_svg_png(&doc, &opts);
    let info = inspect_and_verify_png(&png).unwrap();
    assert_eq!((info.width, info.height), (640, 360));

    let mut prev = opts.clone();
    prev.checker = true;
    prev.hud = true;
    prev.grid = true;
    prev.nine_slice = Some([16.0, 16.0, 16.0, 16.0]);
    let prev_png = render_svg_png(&doc, &prev);
    assert!(inspect_and_verify_png(&prev_png).is_ok());

    // Validator catches broken gradient references and disallowed <script>
    let bad = parse_svg(
        r##"<svg viewBox="0 0 32 32"><rect width="32" height="32" fill="url(#missing)"/><script/></svg>"##,
        "bad",
    )
    .unwrap();
    assert!(!bad.is_ok());
    assert!(bad.errors.len() >= 2);
}

#[test]
fn collider_blocks_export_separate_gltf_nodes() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
box @body wood_oak 0,.5,0 1,1,1 bev=.05
col hull-convcolonly
  box 0,.5,0 1.02,1.02,1.02
end
col UBX_crate_01
  box 0,.5,0 1.0,1.0,1.0
end
"#;
    let parsed = compile_model(src, "crate", &pal).unwrap();
    assert_eq!(parsed.mesh.colliders.len(), 2);
    assert_eq!(parsed.mesh.colliders[0].name, "hull-convcolonly");
    assert_eq!(parsed.mesh.colliders[1].name, "UBX_crate_01");

    let (gltf, stats) = export_gltf_json(&parsed.mesh, &pal, "crate", None).unwrap();
    assert_eq!(stats.draw_calls, 1);
    assert!(gltf.contains("\"hull-convcolonly\""));
    assert!(gltf.contains("\"UBX_crate_01\""));
    assert!(gltf.contains("\"children\":[1,2]"));
    let rep = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep.is_ok(), "collider glTF errors: {:?}", rep.errors);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "crate", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "collider GLB errors: {:?}", rep_glb.errors);

    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    opts.show_colliders = true;
    let png = render_to_png(&parsed.mesh, &pal, &opts);
    assert!(inspect_and_verify_png(&png).is_ok());
}

#[test]
fn example_terrain_erodes_decimates_and_roundtrips_heightmap() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let doc = load_terrain_file(Path::new("examples/terrain/highland_cove.ter")).unwrap();
    let td = simulate_terrain(&doc, None).unwrap();
    assert_eq!((td.width, td.height), (256, 256));
    assert!(td.drops_simulated >= 50_000);

    // 16-bit lossless heightmap + RGBA splatmap + RGB normal map + 2x2 QA preview
    let hm16 = td.encode_height16_png();
    let hm_info = inspect_and_verify_png(&hm16).unwrap();
    assert_eq!((hm_info.width, hm_info.height, hm_info.bit_depth, hm_info.color_type), (256, 256, 16, 0));

    let splat = td.encode_splat_rgba_png();
    assert!(inspect_and_verify_png(&splat).is_ok());
    let norm = td.encode_normal_rgb_png();
    assert!(inspect_and_verify_png(&norm).is_ok());
    let prev = render_terrain_preview_png(&td, Some(&pal));
    assert!(inspect_and_verify_png(&prev).is_ok());

    // QEM decimated low-poly GLB mesh with diorama skirt + collider node
    let mut mopts = TerrainMeshOptions::default();
    mopts.grid = 48;
    mopts.target_tris = Some(1600);
    mopts.collider_name = Some("highland_cove-colonly".into());
    let mesh = build_terrain_mesh(&td, &pal, &mopts);
    assert!(mesh.tris.len() < 2400);
    assert_eq!(mesh.colliders.len(), 1);
    let (glb, _) = export_glb(&mesh, &pal, &td.name, None).unwrap();
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "terrain GLB errors: {:?}", rep.errors);

    // Round-trip from external 16-bit heightmap + RGBA weightmap PNGs -> GLB
    let td2 = build_from_heightmap_png(
        &hm16,
        Some(&splat),
        td.world,
        "from_hm",
        td.channel_mats.clone(),
    )
    .unwrap();
    let mesh2 = build_terrain_mesh(&td2, &pal, &TerrainMeshOptions { grid: 32, target_tris: Some(900), skirt: true, smooth: false, collider_name: None });
    let (glb2, _) = export_glb(&mesh2, &pal, "from_hm", None).unwrap();
    let rep2 = validate_glb_bytes(&glb2).unwrap();
    assert!(rep2.is_ok(), "from-heightmap GLB errors: {:?}", rep2.errors);
}

#[test]
fn beveled_tapered_cylinder_smooth_normals_never_invert() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
cyl iron_dark 0.5,0.5,0 0.165,0.155,0.045 seg=14 sm=1 bev=0.01 r=90,0,0 m=x
cyl iron_dark 0.5,0.5,0 0.30,0.15,0.045   seg=14 sm=1 bev=0.01 r=90,0,0 m=x
cyl steel_mid 0.0,0.5,0 0.40,0.08,0.04    seg=16 sm=1 bev=0.01 r=0,0,90 m=xz
"#;
    let parsed = compile_model(src, "bevel_cyl_repro", &pal).unwrap();
    let (glb, _) = export_glb(&parsed.mesh, &pal, "bevel_cyl_repro", None).unwrap();
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "beveled tapered smooth cyl errors: {:?}", rep.errors);
}

#[test]
fn mdl_kits_cli_overrides_child_nodes_and_foliage_primitives() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let tmp = std::env::temp_dir().join("artisan_test_kit_dir");
    let _ = std::fs::create_dir_all(&tmp);
    let kit_path = tmp.join("shared_parts.mdl");
    std::fs::write(
        &kit_path,
        r#"
$lug_r = 0.08
def lift_lug
  tor steel_mid 0,0,0 $lug_r,0.02 seg=10 tseg=6
end
"#,
    )
    .unwrap();

    // Model using shared kit via `use shared_parts.mdl`, animated child `node`, `tri ds=1`, and `rib`
    let src = r#"
use shared_parts.mdl
box @base olive_body 0,.25,0 1,.5,1 bev=.03
use lift_lug 0,.55,0
tri @leaf grass_light 0:0:0 .2:0:0 .1:.4:.05 ds=1
rib @blade grass_mid .3,0,0 .08,0,.45,.15 seg=4 rad=4:.04:y

node LeverPivot 0,.5,.2 r=0,0,20
  cyl iron_dark 0,0,0 .03,.03,.5 a=b seg=8
  ico red_paint 0,.5,0 .06 sub=1
end
"#;

    // Atomic CLI override swap: olive_body <-> red_paint simultaneously!
    let mut ov = HashMap::new();
    ov.insert("olive_body".into(), "red_paint".into());
    ov.insert("red_paint".into(), "olive_body".into());

    let parsed = compile_model_with_dir(src, "switch_stand", &pal, Some(&tmp), &ov).unwrap();
    assert_eq!(parsed.mesh.nodes.len(), 1);
    assert_eq!(parsed.mesh.nodes[0].name, "LeverPivot");
    assert!(parsed.mesh.part_bounds.contains_key("LeverPivot"));

    // Verify atomic swap took effect on both root (`olive_body` -> `red_paint`) and child node (`red_paint` -> `olive_body`)
    let red_uv = pal.resolve_mat("red_paint").unwrap().uv;
    let olive_uv = pal.resolve_mat("olive_body").unwrap().uv;
    assert!(parsed.mesh.tris.iter().any(|t| (t.uv.x - red_uv.x).abs() < 1e-4 && (t.uv.y - red_uv.y).abs() < 1e-4));
    assert!(parsed.mesh.nodes[0].tris.iter().any(|t| (t.uv.x - olive_uv.x).abs() < 1e-4 && (t.uv.y - olive_uv.y).abs() < 1e-4));

    // Export glTF & GLB and verify child node name, translation, rotation quaternion, and validation
    let (gltf, stats) = export_gltf_json(&parsed.mesh, &pal, "switch_stand", None).unwrap();
    assert!(stats.draw_calls >= 2);
    assert!(gltf.contains("\"LeverPivot\""));
    assert!(gltf.contains("\"translation\""));
    assert!(gltf.contains("\"rotation\""));
    let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep_gltf.is_ok(), "child node glTF errors: {:?}", rep_gltf.errors);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "switch_stand", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "child node GLB errors: {:?}", rep_glb.errors);

    // Render hero PNG including child node
    let mut ropts = RenderOptions::default();
    ropts.width = 240;
    ropts.height = 180;
    let png = render_to_png(&parsed.mesh, &pal, &ropts);
    assert!(inspect_and_verify_png(&png).is_ok());

    // Also test load_and_compile_model_with_overrides with bad override swatch fails loudly
    let mdl_path = tmp.join("switch_stand.mdl");
    let pal_abs = std::fs::canonicalize("examples/palette.pal").unwrap();
    std::fs::write(&mdl_path, format!("pal {}\n{src}", pal_abs.display())).unwrap();
    let mut bad_ov = HashMap::new();
    bad_ov.insert("olive_body".into(), "nonexistent_swatch".into());
    assert!(load_and_compile_model_with_overrides(&mdl_path, None, &bad_ov).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn sfx_piecewise_sweeps_mono_loop_norm_phase_and_slope_seam() {
    // 1. Piecewise penv + cenv with note names and explicit curve
    let bird_src = r#"
sfx bird_chirp dur=.22 sr=22050 ch=1 norm=-1 seed=5
fm C6 dur=.18 mr=1.5 mi=1.2 ph=.25 penv=0:C6,0.05:G6,0.12:D6,0.18:A6:sm cenv=0:1200,0.09:4200,0.18:1800:lin env=.005,.04,.6,.06 g=.8 | flt bp 2400 q=1.2
"#;
    let bird_doc = parse_sound_doc(bird_src, "bird_chirp", Path::new("."), None).unwrap();
    let bird_buf = render_sound(&bird_doc, 0, None).unwrap();
    let bird_m = analyze_wav(&bird_buf, false);
    assert!(bird_m.is_ok(), "bird_chirp errors: {:?}", bird_m.errors);
    assert!((bird_m.peak_db - (-1.0)).abs() < 0.15, "expected ~-1.0 dB, got {}", bird_m.peak_db);

    // 2. Mono (ch=1) loop with stereo noise + reverb: on-disk WAV peak must match norm=-2.5 dB!
    let hiss_src = r#"
sfx air_hiss dur=.6 sr=22050 ch=1 loop=1 xfade=.05 curve=eqp norm=-2.5 seed=9
noi pink dur=.6 g=.7 | flt bp 2200 q=1.2 | rev room=.4 mix=.35
"#;
    let hiss_doc = parse_sound_doc(hiss_src, "air_hiss", Path::new("."), None).unwrap();
    let hiss_buf = render_sound(&hiss_doc, 0, None).unwrap();
    let wav_bytes = encode_pcm16_bytes(&hiss_buf);
    let disk_buf = decode_pcm16_bytes(&wav_bytes).unwrap();
    let mem_m = analyze_wav(&hiss_buf, true);
    let disk_m = analyze_wav(&disk_buf, true);
    assert!(
        (mem_m.peak_db - (-2.5)).abs() < 0.15,
        "in-memory mono loop peak {} != -2.5 dB",
        mem_m.peak_db
    );
    assert!(
        (disk_m.peak_db - (-2.5)).abs() < 0.15,
        "on-disk mono loop peak {} != -2.5 dB (was mem {})",
        disk_m.peak_db,
        mem_m.peak_db
    );

    // 3. High-frequency 3 kHz cycle-locked sine loop must NOT trigger false-positive seam warning
    let screech_src = r#"
sfx flange_screech dur=.5 sr=22050 ch=1 loop=1 xfade=.01 curve=lin norm=-2 seed=3
osc sin 3000 dur=.5 cl=1 g=.8
"#;
    let screech_doc = parse_sound_doc(screech_src, "flange_screech", Path::new("."), None).unwrap();
    let screech_buf = render_sound(&screech_doc, 0, None).unwrap();
    let screech_m = analyze_wav(&screech_buf, true);
    assert!(
        screech_m.loop_seam_delta < 0.02,
        "3 kHz cycle-locked sine had false-positive seam delta {}",
        screech_m.loop_seam_delta
    );
    assert!(
        screech_m.warnings.is_empty(),
        "unexpected seam warning on 3 kHz sine: {:?}",
        screech_m.warnings
    );

    // 4. Verify ph=.25 produces a cosine-like starting peak (|sample[0]| > 0.8 vs ~0 at ph=0)
    let ph_src = r#"
sfx phase_test dur=.05 sr=22050 ch=1 norm=-1
osc sin 440 dur=.05 ph=.25 g=1
"#;
    let ph_doc = parse_sound_doc(ph_src, "phase_test", Path::new("."), None).unwrap();
    let ph_buf = render_sound(&ph_doc, 0, None).unwrap();
    assert!(ph_buf.left[0].abs() > 0.7, "expected ph=.25 peak near start, got {}", ph_buf.left[0]);
}

#[test]
fn weighted_normals_keep_flat_faces_flat_and_bevels_smooth() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
box steel_mid 0,.5,0 1,1,1 bev=.06 wn=1
cyl brass_gold 1.5,.5,0 .35,.32,.8 seg=16 bev=.03 wn=1
"#;
    let parsed = compile_model(src, "wn_test", &pal).unwrap();
    // On the main axis-aligned faces of the beveled box (first 12 tris), vertex normals should stay >0.999 flat!
    for (ti, t) in parsed.mesh.tris.iter().take(12).enumerate() {
        for vn in [t.na, t.nb, t.nc] {
            let d = vn.dot(t.face_normal);
            assert!(
                d > 0.999,
                "box main face tri {ti} pillowed under wn=1: dot={d:.5} vn={vn:?} fn={:?}",
                t.face_normal
            );
        }
    }
    // On the bevel edge quads (tris 12..36), vertex normals should smoothly span between orthogonal faces!
    let mut curved_bevels = 0;
    for t in parsed.mesh.tris.iter().skip(12).take(24) {
        if t.na.dot(t.nb) < 0.85 || t.nb.dot(t.nc) < 0.85 || t.nc.dot(t.na) < 0.85 {
            curved_bevels += 1;
        }
    }
    assert!(curved_bevels >= 12, "expected beveled edges to smoothly interpolate normals, got {curved_bevels}");

    let (glb, _) = export_glb(&parsed.mesh, &pal, "wn_test", None).unwrap();
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "wn=1 GLB errors: {:?}", rep.errors);
}

#[test]
fn keyframe_animation_nested_nodes_events_paths_and_sheet() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
# Ground reference pad
cyl stone_mid 0,.02,0 .9,.9,.04 seg=16 bev=.01 wn=1

# Nested hierarchy: BallPivot translates along parabolic arc, Ball squashes/stretches & spins!
node BallPivot 0,0,0
  node Ball 0,0,0
    ico red_paint 0,.28,0 .28 sub=2 sm=1
    tor roof_cream 0,.28,0 .275,.028 seg=16 tseg=8 sm=1
  end
end

anim bounce dur=0.80 fps=24 loop=1
  # Contact squash -> upward launch stretch -> apex hang-time -> falling stretch -> impact squash
  key 0.00 BallPivot p=-0.45,0.00,0 i=easeout
  key 0.40 BallPivot p=0.00,1.15,0  i=easein
  key 0.80 BallPivot p=0.45,0.00,0  i=lin

  key 0.00 Ball s=1.32,0.62,1.32 r=0,0,0    i=easeout
  key 0.12 Ball s=0.82,1.28,0.82 r=0,0,-30  i=ease
  key 0.40 Ball s=1.02,0.98,1.02 r=0,0,-180 i=easein
  key 0.70 Ball s=0.80,1.30,0.80 r=0,0,-330 i=lin
  key 0.80 Ball s=1.32,0.62,1.32 r=0,0,-360

  ev 0.00 sfx:bounce_thud
  ev 0.40 apex
end
"#;
    let parsed = compile_model(src, "bouncing_ball", &pal).unwrap();
    assert_eq!(parsed.mesh.actions.len(), 1);
    assert_eq!(parsed.mesh.total_node_count(), 2);
    assert_eq!(parsed.mesh.actions[0].events.len(), 2);

    // Export both glTF JSON & binary GLB and verify native glTF animations, CUBICSPLINE, and extras.events
    let (gltf, _) = export_gltf_json(&parsed.mesh, &pal, "bouncing_ball", None).unwrap();
    assert!(gltf.contains("\"animations\""));
    assert!(gltf.contains("\"CUBICSPLINE\""));
    assert!(gltf.contains("\"sfx:bounce_thud\""));
    assert!(gltf.contains("\"BallPivot\""));
    let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep_gltf.is_ok(), "anim glTF errors: {:?}", rep_gltf.errors);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "bouncing_ball", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "anim GLB errors: {:?}", rep_glb.errors);

    // Verify 4-view motion-path debug PNG & compact 8-frame thumbnail filmstrip PNG
    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    let paths_png = render_anim_paths_png(&parsed.mesh, &pal, &parsed.mesh.actions[0], &[], &opts);
    assert!(inspect_and_verify_png(&paths_png).is_ok());

    let sheet_png = render_anim_sheet_png(&parsed.mesh, &pal, &parsed.mesh.actions[0], 8, &RenderOptions::default());
    assert!(inspect_and_verify_png(&sheet_png).is_ok());
}

#[test]
fn skeletal_rig_auto_skinning_ik_and_bones_overlay() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
skel
  bone Hips         -            0,.70,0     0,.86,0     r=.16
  bone Chest        Hips         0,.86,0     0,1.22,0    r=.18
  bone Head         Chest        0,1.22,0    0,1.46,0    r=.13
  bone LeftUpperLeg Hips         .12,.68,0   .12,.36,0   r=.10 m=x
  bone LeftLowerLeg LeftUpperLeg .12,.36,0   .12,.04,0   r=.09 m=x
  bone LeftFoot     LeftLowerLeg .12,.04,0   .12,.02,.14 r=.07 m=x
  # 3-bone FABRIK arm chain for N-bone IK verification
  bone Arm1         Chest        .22,1.14,0  .42,1.14,0  r=.07
  bone Arm2         Arm1         .42,1.14,0  .60,1.14,0  r=.06
  bone Arm3         Arm2         .60,1.14,0  .76,1.14,0  r=.05
end

# Mix auto-skinned organic torso/legs + rigid `bone=` helmet & mirrored boots!
sdf @body res=18
  cap olive_body 0,.74,0 0,1.18,0 .16,.18
  cap olive_body .12,.68,0 .12,.08,0 .08,.07 m=x
  cap steel_mid  .22,1.14,0 .74,1.14,0 .055,.04
end
box @head  brass_gold 0,1.34,0 .22,.22,.22 bev=.03 wn=1 bone=Head
box @boots iron_dark  .12,.04,.04 .11,.08,.18 bev=.015 wn=1 bone=LeftFoot m=x

anim walk dur=0.80 fps=24 loop=1
  key 0.00 Hips dp=0,-0.03,0 r=0,-5,0 i=ease
  key 0.40 Hips dp=0,0.03,0  r=0,5,0  i=ease
  key 0.80 Hips dp=0,-0.03,0 r=0,-5,0

  # 2-bone analytical IK for LeftFoot & RightFoot
  ik 0.00 LeftFoot  p=.12,.04,.20  pole=.12,.4,1.0  chain=2 i=lin
  ik 0.40 LeftFoot  p=.12,.04,-.18 pole=.12,.4,1.0  chain=2 i=easeout
  ik 0.60 LeftFoot  p=.12,.16,.02  pole=.12,.4,1.0  chain=2 i=easein
  ik 0.80 LeftFoot  p=.12,.04,.20  pole=.12,.4,1.0  chain=2

  ik 0.00 RightFoot p=-.12,.04,-.18 pole=-.12,.4,1.0 chain=2 i=easeout
  ik 0.20 RightFoot p=-.12,.16,.02  pole=-.12,.4,1.0 chain=2 i=easein
  ik 0.40 RightFoot p=-.12,.04,.20  pole=-.12,.4,1.0 chain=2 i=lin
  ik 0.80 RightFoot p=-.12,.04,-.18 pole=-.12,.4,1.0 chain=2

  # 3-bone FABRIK IK for the robot arm tip
  ik 0.00 Arm3 p=.55,1.35,.22 pole=.45,1.0,-.4 chain=3 tip=1 i=ease
  ik 0.40 Arm3 p=.55,.95,.25  pole=.45,1.0,-.4 chain=3 tip=1 i=ease
  ik 0.80 Arm3 p=.55,1.35,.22 pole=.45,1.0,-.4 chain=3 tip=1

  ev 0.00 sfx:footstep_l
  ev 0.40 sfx:footstep_r
end
"#;
    let parsed = compile_model(src, "rigged_bot", &pal).unwrap();
    // 3 center + 6 mirrored leg/foot + 3 arm = 12 bones
    assert_eq!(parsed.mesh.bones.len(), 12);
    assert!(parsed.mesh.bones.iter().any(|b| b.name == "RightFoot"));

    // Verify 2-bone analytical IK & 3-bone FABRIK IK actually hit their world targets accurately!
    let pose0 = dullahan_artisan::mesh::skel::evaluate_skeleton_pose(
        &parsed.mesh.bones,
        &parsed.mesh.actions[0],
        0.0,
    );
    let lf_idx = parsed.mesh.bones.iter().position(|b| b.name == "LeftFoot").unwrap();
    let lf_head = pose0.bone_world_head(lf_idx);
    let lf_err = (lf_head - dullahan_artisan::common::math::Vec3::new(0.12, 0.04, 0.20)).len();
    assert!(lf_err < 0.015, "2-bone IK LeftFoot missed target by {lf_err:.4}m (at {lf_head:?})");

    let a3_idx = parsed.mesh.bones.iter().position(|b| b.name == "Arm3").unwrap();
    let a3_tail = pose0.bone_world_tail(&parsed.mesh.bones, a3_idx);
    let a3_err = (a3_tail - dullahan_artisan::common::math::Vec3::new(0.55, 1.35, 0.22)).len();
    assert!(a3_err < 0.02, "3-bone FABRIK IK Arm3 tip missed target by {a3_err:.4}m (at {a3_tail:?})");

    // Export glTF + GLB and verify `skins`, `JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, and baked IK `animations`
    let (gltf, _) = export_gltf_json(&parsed.mesh, &pal, "rigged_bot", None).unwrap();
    assert!(gltf.contains("\"skins\""));
    assert!(gltf.contains("\"JOINTS_0\""));
    assert!(gltf.contains("\"WEIGHTS_0\""));
    assert!(gltf.contains("\"inverseBindMatrices\""));
    assert!(gltf.contains("\"animations\""));
    assert!(gltf.contains("\"sfx:footstep_l\""));
    let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep_gltf.is_ok(), "rigged glTF errors: {:?}", rep_gltf.errors);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "rigged_bot", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "rigged GLB errors: {:?}", rep_glb.errors);

    // Render 4-view --bones overlay + --paths + --anim-sheet
    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    opts.show_bones = true;
    let rig_turn = render_turntable_png(&parsed.mesh, &pal, &opts);
    assert!(inspect_and_verify_png(&rig_turn).is_ok());

    let paths = render_anim_paths_png(&parsed.mesh, &pal, &parsed.mesh.actions[0], &[], &opts);
    assert!(inspect_and_verify_png(&paths).is_ok());

    let sheet = render_anim_sheet_png(&parsed.mesh, &pal, &parsed.mesh.actions[0], 8, &RenderOptions::default());
    assert!(inspect_and_verify_png(&sheet).is_ok());
}

#[test]
fn morph_targets_export_validate_and_animate_with_skinning() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
skel
  bone Chest -     0,0.8,0 0,1.3,0 r=.22
  bone Head  Chest 0,1.3,0 0,1.6,0 r=.16
end

sdf @torso res=18
  cap olive_body 0,0.82,0 0,1.28,0 .18,.20
end
box @head  brass_gold 0,1.46,0 .22,.22,.22 bev=.02 wn=1 bone=Head
ico @eyes  amber_glow .055,1.48,.115 .025 sub=1 sm=1 m=x bone=Head

morph blink
  scale @eyes 1,0.10,1
end

morph breathe
  inflate @torso 0,1.08,0 r=.25 amt=.022
end

morph emote
  pull 0.055,1.48,.115 r=.04 d=0,0.015,0.008 m=x
end

anim idle dur=1.0 fps=24 loop=1
  key 0.00 Head r=0,-8,0 i=ease
  key 0.50 Head r=0,8,0  i=ease
  key 1.00 Head r=0,-8,0
  mw 0.00 blink 0 i=ease
  mw 0.45 blink 1 i=ease
  mw 0.55 blink 0
  mw 0.00 breathe 0 i=ease
  mw 0.50 breathe 1 i=ease
  mw 1.00 breathe 0
end
"#;
    let parsed = compile_model(src, "morph_bot", &pal).unwrap();
    assert_eq!(parsed.mesh.morphs.len(), 3);
    assert!(parsed
        .mesh
        .morphs
        .iter()
        .all(|m| m.delta_pos.iter().flat_map(|d| d.iter()).any(|v| v.len_sq() > 1e-8)));

    // Verify morph evaluation in bind pose + combined morph-then-skin pose evaluation
    let (morphed, _) = dullahan_artisan::mesh::anim::evaluate_pose(
        &parsed.mesh,
        &parsed.mesh.actions[0],
        0.50,
    );
    assert_eq!(morphed.tris.len(), parsed.mesh.tris.len());

    // Export glTF & GLB and verify `targets`, `weights`, `targetNames`, and `weights` animation path
    let (gltf, _) = export_gltf_json(&parsed.mesh, &pal, "morph_bot", None).unwrap();
    assert!(gltf.contains("\"targets\""));
    assert!(gltf.contains("\"targetNames\":[\"blink\",\"breathe\",\"emote\"]"));
    assert!(gltf.contains("\"path\":\"weights\""));
    assert!(gltf.contains("\"skins\""));
    let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep_gltf.is_ok(), "morph glTF errors: {:?}", rep_gltf.errors);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "morph_bot", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "morph GLB errors: {:?}", rep_glb.errors);

    // Render static morphed preview and animated filmstrip
    let sheet = render_anim_sheet_png(&parsed.mesh, &pal, &parsed.mesh.actions[0], 6, &RenderOptions::default());
    assert!(inspect_and_verify_png(&sheet).is_ok());
}

#[test]
fn seamless_pbr_texture_and_trim_bake_with_svg_overlay() {
    use dullahan_artisan::tex::bake::bake_texture;
    use dullahan_artisan::tex::parser::load_tex_file;
    use dullahan_artisan::tex::preview::render_tex_preview_png;

    for path in [
        "examples/textures/mossy_stone_wall.tex",
        "examples/textures/medieval_stone_trim.tex",
    ] {
        let mut spec = load_tex_file(Path::new(path)).unwrap();
        spec.width = 256;
        spec.height = 256;
        let baked = bake_texture(&spec, None).unwrap();
        assert_eq!((baked.width, baked.height), (256, 256));
        assert!(baked.seam_albedo < 2.5, "{path} albedo seam ratio too high: {:.2}x", baked.seam_albedo);
        assert!(baked.seam_normal < 2.5, "{path} normal seam ratio too high: {:.2}x", baked.seam_normal);
        assert!(baked.seam_height < 2.5, "{path} height seam ratio too high: {:.2}x", baked.seam_height);
        assert!(baked.ao_min < 0.75, "{path} expected real HBAO darkening, got min={}", baked.ao_min);

        assert!(inspect_and_verify_png(&baked.encode_basecolor_png()).is_ok());
        assert!(inspect_and_verify_png(&baked.encode_normal_png()).is_ok());
        assert!(inspect_and_verify_png(&baked.encode_height16_png()).is_ok());
        assert!(inspect_and_verify_png(&baked.encode_orm_png()).is_ok());
        assert!(inspect_and_verify_png(&render_tex_preview_png(&baked, true)).is_ok());
    }

    // Verify `.mdl` binding `.tex` + named `band` strips + `quad` exports valid normalTexture + TANGENT glTF/GLB
    let (parsed, pal, _) = dullahan_artisan::mesh::parser::load_and_compile_model_with_overrides(
        Path::new("examples/models/dungeon_bay_trim.mdl"),
        None,
        &std::collections::HashMap::new(),
    )
    .unwrap();
    assert_eq!(parsed.mesh.textures.len(), 2);
    let (gltf, stats) = export_gltf_json(&parsed.mesh, &pal, "dungeon_bay_trim", None).unwrap();
    assert_eq!(stats.draw_calls, 3);
    assert!(gltf.contains("\"normalTexture\""));
    assert!(gltf.contains("\"TANGENT\""));
    let rep = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep.is_ok(), "trim-mapped glTF errors: {:?}", rep.errors);
    let (glb, _) = export_glb(&parsed.mesh, &pal, "dungeon_bay_trim", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "trim-mapped GLB errors: {:?}", rep_glb.errors);
}

#[test]
fn hdr_emissive_strength_palette_gltf_and_linear_scaling() {
    use dullahan_artisan::common::json::parse_json;
    use dullahan_artisan::common::math::srgb_to_linear;

    let pal_src = r#"
grid 4x2@16 bg=#18181c
body_matte  #606870  rough=.85
glow_sdr    #ffffff  rough=.30 emissive=#ffffff      # normal 1.0 SDR glow
glow_hdr    #ff4411  rough=.20 emissive=#ff3a0a*4.5  # HDR bloom multiplier
glow_mid    #44ccff  rough=.25 emissive=#44ccff es=2.25
"#;
    let pal = Palette::parse(pal_src).unwrap();
    assert!((pal.max_emissive_strength() - 4.5).abs() < 1e-4);

    // Verify strongest swatch keeps exact RGB and SDR swatch scales in linear space so texel * 4.5 ~= 1.0
    let hdr_uv = pal.resolve_mat("glow_hdr").unwrap().uv;
    let hdr_raw = pal.sample_emissive_nearest(hdr_uv);
    assert!((hdr_raw[0] - 1.0).abs() < 0.01);
    assert!((hdr_raw[1] - (0x3a as f32 / 255.0)).abs() < 0.01);

    let sdr_uv = pal.resolve_mat("glow_sdr").unwrap().uv;
    let sdr_lin = pal.sample_emissive_linear(sdr_uv);
    for ch in sdr_lin {
        assert!((ch - 1.0).abs() < 0.05, "expected linear SDR glow ~= 1.0 after HDR scaling, got {ch}");
    }
    let mid_uv = pal.resolve_mat("glow_mid").unwrap().uv;
    let mid_lin = pal.sample_emissive_linear(mid_uv);
    let expected_b = srgb_to_linear(1.0) * 2.25;
    assert!((mid_lin[2] - expected_b).abs() < 0.08, "expected mid HDR blue ~{expected_b}, got {}", mid_lin[2]);

    // Verify swatch sheet renders cleanly
    let sheet = pal.render_swatch_sheet_png();
    assert!(inspect_and_verify_png(&sheet).is_ok());

    // Build model using all swatches -> single draw call + KHR_materials_emissive_strength in glTF/GLB
    let mdl_src = r#"
box body_matte 0,.5,0 1,1,1
box glow_sdr   0,1.05,-.2 .2,.1,.2
box glow_hdr   0,1.05,.2  .2,.1,.2
box glow_mid   .3,1.05,0  .15,.1,.15
"#;
    let parsed = compile_model(mdl_src, "hdr_beacon", &pal).unwrap();
    let (gltf, stats) = export_gltf_json(&parsed.mesh, &pal, "hdr_beacon", None).unwrap();
    assert_eq!(stats.draw_calls, 1, "HDR emissive scaling must preserve single draw call");
    let root = parse_json(&gltf).unwrap();
    let exts = root.get("extensionsUsed").and_then(|v| v.as_arr()).expect("missing extensionsUsed");
    assert!(exts.iter().any(|e| e.as_str() == Some("KHR_materials_emissive_strength")));
    let mat0 = &root.get("materials").and_then(|v| v.as_arr()).unwrap()[0];
    let es = mat0
        .get("extensions")
        .and_then(|e| e.get("KHR_materials_emissive_strength"))
        .and_then(|k| k.get("emissiveStrength"))
        .and_then(|v| v.as_f64())
        .expect("missing emissiveStrength");
    assert!((es - 4.5).abs() < 1e-4, "expected emissiveStrength=4.5, got {es}");

    let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep_gltf.is_ok(), "HDR glTF errors: {:?}", rep_gltf.errors);
    let (glb, _) = export_glb(&parsed.mesh, &pal, "hdr_beacon", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "HDR GLB errors: {:?}", rep_glb.errors);

    // Confirm SDR-only palette omits KHR_materials_emissive_strength
    let sdr_pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let sdr_parsed = compile_model("box steel_mid 0,.5,0 1,1,1", "sdr_box", &sdr_pal).unwrap();
    let (sdr_gltf, _) = export_gltf_json(&sdr_parsed.mesh, &sdr_pal, "sdr_box", None).unwrap();
    assert!(!sdr_gltf.contains("KHR_materials_emissive_strength"));
}

#[test]
fn attachment_sockets_root_node_bone_mirror_and_qa_render() {
    use dullahan_artisan::common::json::parse_json;

    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
skel
  bone Spine     -     0,0.5,0   0,1.1,0   r=.18
  bone LeftHand  Spine 0.4,1.0,0 0.55,1.0,0 r=.08 m=x
  socket Grip_L  LeftHand 0.52,1.0,0.06 r=0,90,0 m=x
end

box @core steel_mid 0,0.8,0 0.5,0.6,0.4 bev=.02 wn=1 bone=Spine
socket Anchor_L 0.35,0.6,0.25 r=15,30,10 m=x
socket TopCam   0,1.25,0      r=-10,0,0

node Turret 0,1.1,0 r=0,45,0
  cyl brass_gold 0,0,0 .12,.12,.3 a=b seg=10
  socket EmitterTip 0,0.15,0.45 r=0,0,0
end
"#;
    let parsed = compile_model(src, "socket_rig", &pal).unwrap();
    // Root/bone sockets: Grip_L, Grip_R, Anchor_L, Anchor_R, TopCam (5) + Turret socket: EmitterTip (1) = 6
    assert_eq!(parsed.mesh.total_socket_count(), 6);

    let (gltf, _) = export_gltf_json(&parsed.mesh, &pal, "socket_rig", None).unwrap();
    let rep_gltf = validate_gltf_json_str(&gltf).unwrap();
    assert!(rep_gltf.is_ok(), "socket glTF errors: {:?}", rep_gltf.errors);
    let (glb, _) = export_glb(&parsed.mesh, &pal, "socket_rig", None).unwrap();
    let rep_glb = validate_glb_bytes(&glb).unwrap();
    assert!(rep_glb.is_ok(), "socket GLB errors: {:?}", rep_glb.errors);

    let root = parse_json(&gltf).unwrap();
    let nodes = root.get("nodes").and_then(|v| v.as_arr()).unwrap();
    let find_node = |name: &str| -> (usize, &dullahan_artisan::common::json::JsonVal) {
        nodes
            .iter()
            .enumerate()
            .find(|(_, n)| n.get("name").and_then(|v| v.as_str()) == Some(name))
            .unwrap_or_else(|| panic!("missing glTF node '{name}'"))
    };

    // Every socket must be mesh-less
    for sname in ["Grip_L", "Grip_R", "Anchor_L", "Anchor_R", "TopCam", "EmitterTip"] {
        let (_, sn) = find_node(sname);
        assert!(sn.get("mesh").is_none(), "socket '{sname}' should not have a mesh");
    }

    // Verify mirrored root socket translation & rotation exist and X is negated
    let (_, anchor_r) = find_node("Anchor_R");
    let tr = anchor_r.get("translation").and_then(|v| v.as_arr()).unwrap();
    assert!((tr[0].as_f64().unwrap() - (-0.35)).abs() < 1e-4);
    assert!((tr[1].as_f64().unwrap() - 0.6).abs() < 1e-4);
    assert!((tr[2].as_f64().unwrap() - 0.25).abs() < 1e-4);
    assert!(anchor_r.get("rotation").is_some());

    // Verify Grip_R is parented under RightHand with local translation (-0.52 - -0.40, 0, 0.06) = (-0.12, 0, 0.06)
    let (grip_r_idx, grip_r) = find_node("Grip_R");
    let (_, right_hand) = find_node("RightHand");
    let rh_children = right_hand.get("children").and_then(|v| v.as_arr()).unwrap();
    assert!(rh_children.iter().any(|c| c.as_usize() == Some(grip_r_idx)));
    let gr_t = grip_r.get("translation").and_then(|v| v.as_arr()).unwrap();
    assert!((gr_t[0].as_f64().unwrap() - (-0.12)).abs() < 1e-4);
    assert!((gr_t[2].as_f64().unwrap() - 0.06).abs() < 1e-4);

    // Verify EmitterTip is parented under Turret
    let (tip_idx, _) = find_node("EmitterTip");
    let (_, turret) = find_node("Turret");
    let t_children = turret.get("children").and_then(|v| v.as_arr()).unwrap();
    assert!(t_children.iter().any(|c| c.as_usize() == Some(tip_idx)));

    // Verify --sockets crosshair QA overlay actually draws over the render
    let mut opts_plain = RenderOptions::default();
    opts_plain.width = 240;
    opts_plain.height = 180;
    let png_plain = render_to_png(&parsed.mesh, &pal, &opts_plain);
    let mut opts_sock = opts_plain.clone();
    opts_sock.show_sockets = true;
    let png_sock = render_to_png(&parsed.mesh, &pal, &opts_sock);
    assert!(inspect_and_verify_png(&png_sock).is_ok());
    assert_ne!(png_plain, png_sock, "--sockets overlay should visibly draw socket markers");
}

#[test]
fn post_csg_coplanar_simplification_reduces_beveled_booleans() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let body = r#"
  add box steel_mid  0,0.6,0   2.0,1.0,1.2 bev=.04
  sub box iron_dark  0,0.65,0  0.5,0.4,1.6
  sub box iron_dark  0.65,0.2,0 0.4,0.45,1.6
  sub box iron_dark -0.65,0.2,0 0.4,0.45,1.6
  sub cyl iron_dark  0,1.1,0   0.22,0.22,0.5 seg=12
"#;
    let raw_src = format!("csg @part simplify=0 wn=1\n{body}\nend\n");
    let simp_src = format!("csg @part simplify=1 wn=1\n{body}\nend\n");

    let raw = compile_model(&raw_src, "csg_raw", &pal).unwrap();
    let simp = compile_model(&simp_src, "csg_simp", &pal).unwrap();

    let raw_tris = raw.mesh.tris.len();
    let simp_tris = simp.mesh.tris.len();
    assert!(
        simp_tris * 100 < raw_tris * 65,
        "expected coplanar simplification to cut beveled CSG tris significantly: raw={raw_tris}, simp={simp_tris}"
    );

    // Total surface area must be preserved within 1%
    let mesh_area = |m: &dullahan_artisan::mesh::geom::Mesh| -> f32 {
        m.tris
            .iter()
            .map(|t| (t.b - t.a).cross(t.c - t.a).len() * 0.5)
            .sum()
    };
    let a_raw = mesh_area(&raw.mesh);
    let a_simp = mesh_area(&simp.mesh);
    assert!(
        (a_raw - a_simp).abs() <= a_raw * 0.01 + 1e-4,
        "CSG simplification altered surface area: raw={a_raw:.5} vs simp={a_simp:.5}"
    );

    // Both outer body and inner cutter materials must be preserved
    let steel_uv = pal.resolve_mat("steel_mid").unwrap().uv;
    let iron_uv = pal.resolve_mat("iron_dark").unwrap().uv;
    assert!(simp.mesh.tris.iter().any(|t| (t.uv.x - steel_uv.x).abs() < 1e-4 && (t.uv.y - steel_uv.y).abs() < 1e-4));
    assert!(simp.mesh.tris.iter().any(|t| (t.uv.x - iron_uv.x).abs() < 1e-4 && (t.uv.y - iron_uv.y).abs() < 1e-4));

    // GLB must be strictly smaller and pass full validation (including outward normals under wn=1!)
    let (glb_raw, _) = export_glb(&raw.mesh, &pal, "csg_raw", None).unwrap();
    let (glb_simp, _) = export_glb(&simp.mesh, &pal, "csg_simp", None).unwrap();
    assert!(
        glb_simp.len() < glb_raw.len(),
        "expected smaller GLB after CSG cleanup: raw={}B vs simp={}B",
        glb_raw.len(),
        glb_simp.len()
    );
    let rep = validate_glb_bytes(&glb_simp).unwrap();
    assert!(rep.is_ok(), "simplified CSG GLB errors: {:?}", rep.errors);
}

#[test]
fn spline_curves_on_pri_lat_tub_and_lof() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
pri @blade steel_mid 0,0,0 0.4 !-1.0:0,!1.0:0,0.8:0.7,0:1.1,-0.8:0.7 curve=catmull sub=4 bev=0.04 sm=1
tub @stem  wood_oak  2,0,0 0.28,0.10 0:0:0,0.3:1.2:0.1,0.9:2.4:0.3,1.5:3.2:0.4 curve=catmull sub=5 seg=10 sm=1
lat @vase  brass_gold -2,0,0 0.3:0,0.5:0.4,0.22:0.9,0.38:1.3 curve=chaikin sub=4 seg=12 sm=1
lof @horn  stone_light 0,0,2 0:0:0/0.25:0.20/stone_light,0.4:0.7:0.1/0.18:0.15/15/brass_gold,0.9:1.3:0.3/0.06:0.06/30 curve=catmull sub=4 seg=10 sm=1
"#;
    let parsed = compile_model(src, "spline_kit", &pal).unwrap();
    assert!(parsed.mesh.tris.len() > 400, "expected subdivided spline geometry, got {}", parsed.mesh.tris.len());

    let (glb, _) = export_glb(&parsed.mesh, &pal, "spline_kit", None).unwrap();
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "spline GLB errors: {:?}", rep.errors);

    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    assert!(inspect_and_verify_png(&render_to_png(&parsed.mesh, &pal, &opts)).is_ok());
}

#[test]
fn prism_2d_holes_open_arch_and_multiseg_bevels() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    // 1. Interior cutout hole with multi-segment rounded bevel (bseg=3)
    let frame_b1 = r#"
pri @frame stone_light 0,0,0 0.6 -1.5:0,1.5:0,1.5:2.0,-1.5:2.0 bev=0.08 bseg=1 wn=1
  hole iron_dark -0.7:0.5,0.7:0.5,0.7:1.5,-0.7:1.5
end
"#;
    let frame_b3 = r#"
pri @frame stone_light 0,0,0 0.6 -1.5:0,1.5:0,1.5:2.0,-1.5:2.0 bev=0.08 bseg=3 wn=1
  hole iron_dark -0.7:0.5,0.7:0.5,0.7:1.5,-0.7:1.5
end
"#;
    let p1 = compile_model(frame_b1, "frame_b1", &pal).unwrap();
    let p3 = compile_model(frame_b3, "frame_b3", &pal).unwrap();
    assert!(p3.mesh.tris.len() > p1.mesh.tris.len(), "bseg=3 should generate more bevel tris than bseg=1");
    let iron_uv = pal.resolve_mat("iron_dark").unwrap().uv;
    assert!(p3.mesh.tris.iter().any(|t| (t.uv.x - iron_uv.x).abs() < 1e-4 && (t.uv.y - iron_uv.y).abs() < 1e-4));
    let (glb3, _) = export_glb(&p3.mesh, &pal, "frame_b3", None).unwrap();
    let rep3 = validate_glb_bytes(&glb3).unwrap();
    assert!(rep3.is_ok(), "interior-hole bseg=3 GLB errors: {:?}", rep3.errors);

    // 2. Boundary-touching open-bottom archway hole with curved arch soffit + inline hole=
    let arch_src = r#"
pri @arch stone_light 0,0,0 1.2 -3.0:0,3.0:0,3.0:2.8,-3.0:2.8 bev=0.10 bseg=2 wn=1
  hole stone_mid -1.6:0,-1.6:1.2,-1.0:2.0,0:2.2,1.0:2.0,1.6:1.2,1.6:0 curve=catmull sub=4
end
pri @washer steel_mid 4.5,1.0,0 0.2 -0.6:-0.6,0.6:-0.6,0.6:0.6,-0.6:0.6 hole=-0.25:-0.25,0.25:-0.25,0.25:0.25,-0.25:0.25 bev=0.03 bseg=2
"#;
    let arch = compile_model(arch_src, "arch_and_washer", &pal).unwrap();
    let mid_uv = pal.resolve_mat("stone_mid").unwrap().uv;
    assert!(arch.mesh.tris.iter().any(|t| (t.uv.x - mid_uv.x).abs() < 1e-4 && (t.uv.y - mid_uv.y).abs() < 1e-4));
    let (glb_a, _) = export_glb(&arch.mesh, &pal, "arch_and_washer", None).unwrap();
    let rep_a = validate_glb_bytes(&glb_a).unwrap();
    assert!(rep_a.is_ok(), "archway GLB errors: {:?}", rep_a.errors);
}

#[test]
fn arbitrary_profile_sweep_and_multistation_skin_loft() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
sweep @wing steel_mid 0,1.5,0 prof=-0.22:0.01,-0.06:0.05,0.20:0.00,0.04:-0.03 path=-1.2:0.1:-0.1/0.7:0.7,0:0:0/1.0:1.0,1.2:0.1:-0.1/0.7:0.7 curve=catmull sub=4 cap=1 sm=1

skin @vessel olive_body 0,0,0 m=x sm=1 curve=catmull sub=3
  ring z=-1.6 0:0.20,0.55:0.24,0.68:0.50,0.58:0.78,0.36:0.86,0:0.88
  ring z=-0.6 0:0.16,0.72:0.20,0.86:0.56,0.76:0.88,0.44:1.08,0:1.12
  ring z= 0.6 0:0.16,0.68:0.20,0.80:0.54,0.68:0.84,0.38:1.02,0:1.06
  ring z= 1.6 0:0.22,0.36:0.24,0.42:0.36,0.36:0.44,0.18:0.46,0:0.46
  band 3..4 glass_tint
end

skin @tapered_duct brass_gold 3.0,0.6,0 cap=1
  ring z=-0.5 -0.3:-0.3,0.3:-0.3,0.3:0.3,-0.3:0.3
  ring z= 0.5 -0.2:-0.1,0:-0.25,0.2:-0.1,0.2:0.2,0:0.3,-0.2:0.2
end
"#;
    let parsed = compile_model(src, "sweep_skin", &pal).unwrap();
    assert!(parsed.mesh.tris.len() > 200);
    // Verify per-band translucent glass material was applied on the skin strips
    assert!(parsed.mesh.tris.iter().any(|t| t.is_translucent));

    let (glb, stats) = export_glb(&parsed.mesh, &pal, "sweep_skin", None).unwrap();
    assert_eq!(stats.draw_calls, 2, "expected opaque + translucent draw calls");
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "sweep/skin GLB errors: {:?}", rep.errors);

    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    assert!(inspect_and_verify_png(&render_to_png(&parsed.mesh, &pal, &opts)).is_ok());
}

#[test]
fn catmull_clark_subdivision_with_material_and_angle_creases() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
box @smooth_cube steel_mid 0,0.6,0 1,1,1 fc=t:brass_gold subdiv=2 crease=mat sm=1
grp @creased_arch 2.2,0,0 subdiv=1 crease=60 sm=1
  box wood_oak 0,0.5,0 1.2,1.0,0.8
end
"#;
    let parsed = compile_model(src, "subdiv_test", &pal).unwrap();
    // Cube (6 quads) -> subdiv=2 -> 6*16=96 quads = 192 tris; second box -> subdiv=1 -> 24 quads = 48 tris => 240 tris
    assert_eq!(parsed.mesh.tris.len(), 240);

    let brass_uv = pal.resolve_mat("brass_gold").unwrap().uv;
    let steel_uv = pal.resolve_mat("steel_mid").unwrap().uv;
    let brass_tris = parsed
        .mesh
        .tris
        .iter()
        .filter(|t| (t.uv.x - brass_uv.x).abs() < 1e-4 && (t.uv.y - brass_uv.y).abs() < 1e-4)
        .count();
    assert_eq!(brass_tris, 32, "top face should subdivide into exactly 16 quads (32 tris) without bleeding");
    assert!(parsed.mesh.tris.iter().any(|t| (t.uv.x - steel_uv.x).abs() < 1e-4));

    let (glb, _) = export_glb(&parsed.mesh, &pal, "subdiv_test", None).unwrap();
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "subdiv GLB errors: {:?}", rep.errors);
}

#[test]
fn universal_shear_taper_crep_and_beveled_convex_hull() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
# 1. Universal shear= and taper=
box @slanted steel_mid 0,0,0 1,2,1 a=b shear=0.5:y:z
cyl @tapered brass_gold 2.2,0,0 0.5,1.5 a=b seg=12 taper=0.4:y

# 2. Curve-repeat (crep=) along a 3D Catmull-Rom arc
box @stud iron_dark 0,0,2 0.12,0.12,0.22 crep=6:-1:0:0,0:0.8:0.4,1:0:0.8:align=1

# 3. Watertight beveled 3D convex hull + convex physics collider hull
hull @boulder stone_mid -2.5,0,0 bev=0.06 wn=1
  box 0,0.4,0 1.4,0.8,1.2
  box 0.2,1.3,-0.1 0.8,0.6,0.7
  pt 0.1,1.9,0.05
end

col boulder-convcolonly
  hull -2.5,0,0
    box 0,0.4,0 1.4,0.8,1.2
    box 0.2,1.3,-0.1 0.8,0.6,0.7
    pt 0.1,1.9,0.05
  end
end
"#;
    let parsed = compile_model(src, "deform_hull_kit", &pal).unwrap();

    // Verify shear=0.5:y:z on 2m tall box shifted max Z from +0.5 to +1.5 while min Z stayed -0.5!
    let slanted_bb = parsed.mesh.part_bounds.get("slanted").unwrap();
    assert!((slanted_bb.min.z - (-0.5)).abs() < 1e-3, "sheared base Z drifted: {}", slanted_bb.min.z);
    assert!((slanted_bb.max.z - 1.5).abs() < 1e-3, "sheared top Z expected 1.5, got {}", slanted_bb.max.z);

    // Verify collider hull was exported as a separate collider node
    assert_eq!(parsed.mesh.colliders.len(), 1);
    assert_eq!(parsed.mesh.colliders[0].name, "boulder-convcolonly");
    assert!(!parsed.mesh.colliders[0].tris.is_empty());

    let (glb, _) = export_glb(&parsed.mesh, &pal, "deform_hull_kit", None).unwrap();
    let rep = validate_glb_bytes(&glb).unwrap();
    assert!(rep.is_ok(), "deform/crep/hull GLB errors: {:?}", rep.errors);

    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    opts.show_colliders = true;
    assert!(inspect_and_verify_png(&render_to_png(&parsed.mesh, &pal, &opts)).is_ok());
}

#[test]
fn grp_sockets_inherit_transforms_mirror_and_export_gltf_quaternions() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
grp @turret 2,1,3 r=0,90,0
  box steel_mid 0,0,0 1,0.5,1
  socket Mount 0.5,0,0 r=0,0,0
end

grp @wing_pod 1.5,0.5,0 m=x
  box brass_gold 0,0,0 0.4,0.2,0.8
  socket Thruster_L 0,0,-0.45
end
"#;
    let parsed = compile_model(src, "grp_sockets", &pal).unwrap();
    assert_eq!(parsed.mesh.sockets.len(), 3);

    let mount = parsed.mesh.sockets.iter().find(|s| s.name == "Mount").unwrap();
    // Local (0.5,0,0) rotated +90 deg around Y -> (0,0,-0.5), plus (2,1,3) => (2, 1, 2.5)
    assert!((mount.position.x - 2.0).abs() < 1e-3);
    assert!((mount.position.y - 1.0).abs() < 1e-3);
    assert!((mount.position.z - 2.5).abs() < 1e-3);

    let tl = parsed.mesh.sockets.iter().find(|s| s.name == "Thruster_L").unwrap();
    let tr = parsed.mesh.sockets.iter().find(|s| s.name == "Thruster_R").unwrap();
    assert!((tl.position.x - 1.5).abs() < 1e-3);
    assert!((tr.position.x - (-1.5)).abs() < 1e-3);

    let (gltf_json, _) = export_gltf_json(&parsed.mesh, &pal, "grp_sockets", None).unwrap();
    assert!(gltf_json.contains("\"name\":\"Mount\""));
    assert!(gltf_json.contains("\"name\":\"Thruster_L\""));
    assert!(gltf_json.contains("\"name\":\"Thruster_R\""));
    // Mount inherited the 90 deg Y rotation -> glTF node must contain a rotation quaternion!
    let root = dullahan_artisan::common::json::parse_json(&gltf_json).unwrap();
    let nodes = root.get("nodes").unwrap().as_arr().unwrap();
    let mount_node = nodes
        .iter()
        .find(|n| n.get("name").and_then(|v| v.as_str()) == Some("Mount"))
        .unwrap();
    let q = mount_node.get("rotation").unwrap().as_arr().unwrap();
    assert_eq!(q.len(), 4);
    assert!((q[1].as_f64().unwrap().abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "grp_sockets", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
}

#[test]
fn parameterized_def_macros_scope_expressions_and_material_params() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
$base_w = 1.2
def portal w=2.0 h=3.0 mat=steel_mid
  box $mat -$w/2,$h/2,0 0.2,$h,0.3
  box $mat  $w/2,$h/2,0 0.2,$h,0.3
  box $mat 0,$h+0.1,0 $w+0.2,0.2,0.34
end

use @narrow portal 0,0,0 w=$base_w h=2.0 mat=wood_oak
use @wide   portal 4,0,0 w=$base_w*2.5 h=4.0 mat=brass_gold
"#;
    let parsed = compile_model(src, "param_def", &pal).unwrap();
    let bb_n = parsed.mesh.part_bounds.get("narrow").unwrap();
    let bb_w = parsed.mesh.part_bounds.get("wide").unwrap();
    // Narrow: width = 1.2 + 0.2 = 1.4, height = 2.0 + 0.2 = 2.2
    assert!((bb_n.size().x - 1.4).abs() < 1e-3, "narrow width={}", bb_n.size().x);
    assert!((bb_n.size().y - 2.2).abs() < 1e-3, "narrow height={}", bb_n.size().y);
    // Wide: width = 3.0 + 0.2 = 3.2, height = 4.0 + 0.2 = 4.2
    assert!((bb_w.size().x - 3.2).abs() < 1e-3, "wide width={}", bb_w.size().x);
    assert!((bb_w.size().y - 4.2).abs() < 1e-3, "wide height={}", bb_w.size().y);

    let oak_uv = pal.resolve_mat("wood_oak").unwrap().uv;
    let brass_uv = pal.resolve_mat("brass_gold").unwrap().uv;
    assert!(parsed.mesh.tris.iter().any(|t| (t.uv.x - oak_uv.x).abs() < 1e-4 && (t.uv.y - oak_uv.y).abs() < 1e-4));
    assert!(parsed.mesh.tris.iter().any(|t| (t.uv.x - brass_uv.x).abs() < 1e-4 && (t.uv.y - brass_uv.y).abs() < 1e-4));

    let (glb, _) = export_glb(&parsed.mesh, &pal, "param_def", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
}

#[test]
fn svg_decal_quads_and_emissive_hdr_export_and_render() {
    let dir = std::env::temp_dir().join("artisan_test_svg_decal");
    std::fs::create_dir_all(&dir).unwrap();
    let svg_path = dir.join("sign.svg");
    std::fs::write(
        &svg_path,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 64">
  <rect x="4" y="4" width="120" height="56" rx="10" fill="#101828" stroke="#00f0ff" stroke-width="4"/>
  <polygon points="36,16 52,32 36,48 20,32" fill="#ff2a98"/>
  <rect x="66" y="18" width="44" height="10" rx="3" fill="#00f0ff"/>
  <rect x="66" y="36" width="32" height="10" rx="3" fill="#ffe066"/>
</svg>"##,
    )
    .unwrap();
    let mdl_path = dir.join("sign_test.mdl");
    let pal_abs = std::fs::canonicalize(Path::new("examples/palette.pal")).unwrap();
    std::fs::write(
        &mdl_path,
        format!(
            "pal {}\n\
             tex badge sign.svg res=128 alpha=mask\n\
             box @frame iron_dark 0,1.0,-0.08 2.2,1.1,0.12\n\
             decal @holo sign.svg 0,1.0,0.02 2.0,1.0 res=128 emit=3.8 alpha=blend bend=18:x:z ds=1\n\
             quad @badge_q badge -0.5:0.1:0.2 0.5:0.1:0.2 0.5:0.6:0.2 -0.5:0.6:0.2\n",
            pal_abs.display()
        ),
    )
    .unwrap();

    let (parsed, pal, _) = load_and_compile_model(&mdl_path, None).unwrap();
    assert_eq!(parsed.mesh.textures.len(), 2);

    let (gltf_json, stats) = export_gltf_json(&parsed.mesh, &pal, "sign_test", None).unwrap();
    assert!(stats.draw_calls >= 3);
    assert!(gltf_json.contains("KHR_materials_emissive_strength"));
    assert!(gltf_json.contains("\"alphaMode\":\"BLEND\""));
    assert!(gltf_json.contains("\"alphaMode\":\"MASK\""));
    assert!(validate_gltf_json_str(&gltf_json).unwrap().is_ok());

    let (glb, _) = export_glb(&parsed.mesh, &pal, "sign_test", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());

    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    assert!(inspect_and_verify_png(&render_to_png(&parsed.mesh, &pal, &opts)).is_ok());
}

#[test]
fn baked_vertex_ao_exports_color0_and_renders_crevice_shading() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
ao strength=0.8 radius=1.6 samples=24
box @floor stone_mid 0,0.1,0 4.0,0.2,4.0
box @pillar stone_light 0,1.2,0 1.0,2.0,1.0
"#;
    let mut parsed = compile_model(src, "ao_test", &pal).unwrap();
    let ao_opts = parsed.ao_options.expect("expected ao directive to be parsed");
    dullahan_artisan::mesh::ao::bake_mesh_ao(&mut parsed.mesh, &ao_opts);
    assert!(parsed.mesh.has_baked_ao);

    let (gltf_json, _) = export_gltf_json(&parsed.mesh, &pal, "ao_test", None).unwrap();
    assert!(gltf_json.contains("\"COLOR_0\""));
    assert!(gltf_json.contains("\"normalized\":true"));
    assert!(validate_gltf_json_str(&gltf_json).unwrap().is_ok());

    let (glb, _) = export_glb(&parsed.mesh, &pal, "ao_test", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());

    let mut opts = RenderOptions::default();
    opts.width = 240;
    opts.height = 180;
    assert!(inspect_and_verify_png(&render_to_png(&parsed.mesh, &pal, &opts)).is_ok());
}

#[test]
fn qem_auto_lod_preserves_materials_and_validates_glb_chain() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    let src = r#"
ico @dome steel_mid 0,1.0,0 1.0 sub=3 sm=1
cyl @pedestal brass_gold 0,0.3,0 0.7,0.6 seg=24 bev=0.05 wn=1
node Rotor 0,2.2,0
  ico red_paint 0,0,0 0.45 sub=2 sm=1
end
"#;
    let parsed = compile_model(src, "lod_test", &pal).unwrap();
    let orig = parsed.mesh.total_visual_tris();
    assert!(orig > 1500, "expected >1500 tris for LOD test, got {orig}");

    let lod1 = dullahan_artisan::mesh::lod::decimate_mesh_lod(&parsed.mesh, orig / 2);
    let lod2 = dullahan_artisan::mesh::lod::decimate_mesh_lod(&parsed.mesh, orig / 4);
    assert!(lod1.total_visual_tris() < orig * 65 / 100, "lod1 tris={}", lod1.total_visual_tris());
    assert!(lod2.total_visual_tris() < lod1.total_visual_tris(), "lod2 tris={}", lod2.total_visual_tris());
    assert_eq!(lod1.nodes.len(), 1);
    assert_eq!(lod2.nodes.len(), 1);

    for (tag, lm) in [("lod1", &lod1), ("lod2", &lod2)] {
        let (glb, _) = export_glb(lm, &pal, tag, None).unwrap();
        let rep = validate_glb_bytes(&glb).unwrap();
        assert!(rep.is_ok(), "{tag} GLB errors: {:?}", rep.errors);
    }
}

#[test]
fn parameterized_def_lazy_local_vars_and_kit_scoping() {
    let dir = std::env::temp_dir().join("artisan_test_lazy_def_vars");
    std::fs::create_dir_all(&dir).unwrap();
    let kit_path = dir.join("hub_kit.mdl");
    std::fs::write(
        &kit_path,
        r#"
def hub_assembly wr=0.34 ww=0.26 mat=steel_mid
  $hw = $ww * 0.5
  $inner_r = $wr * 0.65
  cyl $mat 0,0,0 $wr,$ww r=0,0,90 seg=12
  grp 0,0,0
    $cap_x = $hw + 0.02
    cyl brass_gold $cap_x,0,0 $inner_r,0.04 r=0,0,90 seg=10 m=x
  end
end
"#,
    )
    .unwrap();
    let pal_abs = std::fs::canonicalize(Path::new("examples/palette.pal")).unwrap();
    let mdl_path = dir.join("lazy_vars.mdl");
    std::fs::write(
        &mdl_path,
        format!(
            "pal {}\n\
             inc hub_kit.mdl\n\
             def bracket w=1.0 h=2.0\n\
               $hw = $w * 0.5\n\
               $hh = $h * 0.5\n\
               box iron_dark $hw,$hh,0 $w,$h,0.2\n\
             end\n\
             use @hub_small hub_assembly 0,0.4,0 wr=0.30 ww=0.20\n\
             use @hub_large hub_assembly 2,0.5,0 wr=0.50 ww=0.40 mat=wood_oak\n\
             use @brk bracket 4,0,0 w=1.6 h=2.4\n",
            pal_abs.display()
        ),
    )
    .unwrap();

    let (parsed, pal, _) = load_and_compile_model(&mdl_path, None).unwrap();
    let bb_s = parsed.mesh.part_bounds.get("hub_small").unwrap();
    let bb_l = parsed.mesh.part_bounds.get("hub_large").unwrap();
    let bb_b = parsed.mesh.part_bounds.get("brk").unwrap();

    // Small hub: total X span = ww (0.20) + 2*0.04 cap = 0.28, diameter = 0.60
    assert!((bb_s.size().x - 0.28).abs() < 1e-2, "small hub width={}", bb_s.size().x);
    assert!((bb_s.size().y - 0.60).abs() < 1e-2, "small hub dia={}", bb_s.size().y);
    // Large hub: total X span = ww (0.40) + 2*0.04 cap = 0.48, diameter = 1.00
    assert!((bb_l.size().x - 0.48).abs() < 1e-2, "large hub width={}", bb_l.size().x);
    assert!((bb_l.size().y - 1.00).abs() < 1e-2, "large hub dia={}", bb_l.size().y);
    // Local bracket macro using $hw, $hh
    assert!((bb_b.size().x - 1.6).abs() < 1e-3);
    assert!((bb_b.size().y - 2.4).abs() < 1e-3);

    let (glb, _) = export_glb(&parsed.mesh, &pal, "lazy_vars", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
}

#[test]
fn catmull_clark_preserves_sharp_material_patch_corners_and_skin_pins() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    // 1. A 4-station skin with a rectangular glass_tint patch in the middle (stations 1..2, strip 1..2).
    // All 4 corners of the glass patch have exactly 2 material-crease edges meeting at 90 deg.
    // After subdiv=2 crease=mat, those 4 corners must stay pinned at their exact original positions!
    let src = r#"
skin @panel steel_mid 0,0,0 closed=0 cap=0 subdiv=2 crease=mat sm=1
  ring z=-1.5 0:0,0:1,0:2,0:3
  ring z=-0.5 0:0,0:1,0:2,0:3
  ring z= 0.5 0:0,0:1,0:2,0:3
  ring z= 1.5 0:0,0:1,0:2,0:3
  band s=1..2 1..2 glass_tint
end
"#;
    let parsed = compile_model(src, "patch_corners", &pal).unwrap();
    let glass_tris: Vec<_> = parsed.mesh.tris.iter().filter(|t| t.is_translucent).collect();
    assert!(!glass_tris.is_empty());

    // Exact 4 expected corners of the glass patch: (0, y, z) for y in {1, 2}, z in {-0.5, 0.5}
    for &(ey, ez) in &[(1.0f32, -0.5f32), (2.0, -0.5), (1.0, 0.5), (2.0, 0.5)] {
        let mut min_d = f32::INFINITY;
        for t in &glass_tris {
            for p in [t.a, t.b, t.c] {
                let d = ((p.y - ey).powi(2) + (p.z - ez).powi(2)).sqrt();
                if d < min_d {
                    min_d = d;
                }
            }
        }
        assert!(
            min_d < 1e-3,
            "rectangular patch corner ({ey}, {ez}) was rounded away (nearest glass vertex dist={min_d:.4})"
        );
    }

    // 2. Explicit `!u:v` corner pin on a `skin` ring stays pinned under Catmull-Clark subdiv=2
    let pin_src = r#"
skin @pinned_shell steel_mid 0,0,0 m=x subdiv=2 sm=1
  ring z=-1.0 0:0,0.8:0,0.8:1,0:1
  ring z= 0.0 0:0,!1.2:0.2,1.0:1.2,0:1.2
  ring z= 1.0 0:0,0.8:0,0.8:1,0:1
end
"#;
    let pinned = compile_model(pin_src, "skin_pin", &pal).unwrap();
    let target = dullahan_artisan::common::math::Vec3::new(1.2, 0.2, 0.0);
    let mut min_pin_d = f32::INFINITY;
    for t in &pinned.mesh.tris {
        for p in [t.a, t.b, t.c] {
            min_pin_d = min_pin_d.min((p - target).len());
        }
    }
    assert!(
        min_pin_d < 1e-3,
        "explicit `!1.2:0.2` skin ring vertex was not pinned under subdiv=2 (min_dist={min_pin_d:.4})"
    );

    let (glb, _) = export_glb(&pinned.mesh, &pal, "skin_pin", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
}

#[test]
fn mirrored_subdiv_and_smooth_welds_centerline_with_zero_nx() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();

    // 1. Mirrored subdivided skin with material crease across X=0
    let src_subdiv = r#"
skin @shell steel_mid 0,0,0 m=x subdiv=2 crease=mat sm=1
  ring z=-2.0 0:0.15,0.70:0.20,0.78:0.55,0.55:0.78,0:0.84
  ring z=-0.8 0:0.12,0.82:0.18,0.88:0.62,0.62:1.10,0:1.18
  ring z= 0.6 0:0.12,0.82:0.18,0.86:0.60,0.60:1.08,0:1.16
  ring z= 2.0 0:0.18,0.64:0.22,0.68:0.50,0.48:0.68,0:0.72
  band s=1..2 2..4 glass_tint
end
"#;
    let parsed = compile_model(src_subdiv, "mirror_subdiv", &pal).unwrap();
    let mut center_verts = 0usize;
    for t in &parsed.mesh.tris {
        // Ensure zero hidden internal faces lying on X=0
        let all_on_x0 = t.a.x.abs() < 1e-4 && t.b.x.abs() < 1e-4 && t.c.x.abs() < 1e-4;
        assert!(!all_on_x0, "found internal face lying on X=0 symmetry plane");

        for (p, n) in [(t.a, t.na), (t.b, t.nb), (t.c, t.nc)] {
            // Check vertices along the smooth top/bottom centerline (away from flat front/back caps)
            if p.x.abs() < 1e-4 && p.z.abs() < 1.8 {
                center_verts += 1;
                assert!(
                    n.x.abs() < 1e-3,
                    "centerline vertex at ({:.3},{:.3},{:.3}) has split normal nx={:.4} (expected ~0.0)",
                    p.x, p.y, p.z, n.x
                );
            }
        }
    }
    assert!(center_verts > 20, "expected >20 centerline vertices checked, got {center_verts}");

    // 2. Mirrored smooth skin WITHOUT subdiv must also weld X=0 normals to nx == 0.0
    let src_sm = r#"
skin @smooth_shell steel_mid 0,0,0 m=x sm=1
  ring z=-1.0 0:0.0,0.7:0.2,0.6:0.8,0:1.0
  ring z= 0.0 0:0.0,0.8:0.2,0.7:0.9,0:1.1
  ring z= 1.0 0:0.0,0.7:0.2,0.6:0.8,0:1.0
end
"#;
    let parsed_sm = compile_model(src_sm, "mirror_sm", &pal).unwrap();
    let mut sm_center = 0usize;
    for t in &parsed_sm.mesh.tris {
        for (p, n) in [(t.a, t.na), (t.b, t.nb), (t.c, t.nc)] {
            if p.x.abs() < 1e-4 && p.z.abs() < 0.8 && t.face_normal.z.abs() < 0.5 {
                sm_center += 1;
                assert!(
                    n.x.abs() < 1e-3,
                    "sm=1 centerline vertex at ({:.3},{:.3},{:.3}) has split normal nx={:.4}",
                    p.x, p.y, p.z, n.x
                );
            }
        }
    }
    assert!(sm_center > 0);

    // 3. Mirrored half-box touching X=0 must strip internal X=0 faces before subdiv
    let src_box = "box @half steel_mid 0.5,0.5,0 1,1,1 m=x subdiv=2 sm=1\n";
    let parsed_box = compile_model(src_box, "mirror_box", &pal).unwrap();
    for t in &parsed_box.mesh.tris {
        let all_on_x0 = t.a.x.abs() < 1e-4 && t.b.x.abs() < 1e-4 && t.c.x.abs() < 1e-4;
        assert!(!all_on_x0, "mirrored half-box retained internal face on X=0");
        for (p, n) in [(t.a, t.na), (t.b, t.nb), (t.c, t.nc)] {
            if p.x.abs() < 1e-4 {
                assert!(n.x.abs() < 1e-3, "mirrored box centerline normal nx={:.4}", n.x);
            }
        }
    }
    let (glb, _) = export_glb(&parsed.mesh, &pal, "mirror_subdiv", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
}

#[test]
fn catmull_clark_smooth_crease_curves_along_rails_and_smooths_interior_normals() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();
    // 4-station arched skin with a curved paint/glass roof rail across rings 0..3.
    // Along the rail (y = 0.5 -> 1.0 -> 1.0 -> 0.5, tapering x = 0.8 -> 0.65 -> 0.65 -> 0.8),
    // the intermediate corners turn ~27 deg (interior angle ~153 deg -> dot < -0.5),
    // so the smooth crease rule must pull them smoothly below y=1.0 into a curved arch!
    let src = r#"
skin @arch steel_mid 0,0,0 m=x cap=0 subdiv=2 crease=mat sm=1
  ring z=-1.5 0:0.0,0.85:0.0,0.80:0.50,0:0.55
  ring z=-0.5 0:0.0,0.85:0.0,0.65:1.00,0:1.08
  ring z= 0.5 0:0.0,0.85:0.0,0.65:1.00,0:1.08
  ring z= 1.5 0:0.0,0.85:0.0,0.80:0.50,0:0.55
  band 2..3 glass_tint
end
"#;
    let parsed = compile_model(src, "smooth_rail", &pal).unwrap();

    // Find highest glass_tint vertex along the outer rail (x > 0.4, near z = ±0.5)
    let mut max_rail_y = 0.0f32;
    for t in &parsed.mesh.tris {
        if !t.is_translucent {
            continue;
        }
        for p in [t.a, t.b, t.c] {
            if p.x > 0.55 && p.z.abs() < 0.7 {
                max_rail_y = max_rail_y.max(p.y);
            }
        }
    }
    // If the rail were linear/pinned at y=1.0, max_rail_y would be 1.000.
    // With the smooth crease rule (p_prev + 6*p + p_next)/8 applied twice, it curves smoothly to ~0.92..0.96!
    assert!(
        max_rail_y > 0.85 && max_rail_y < 0.985,
        "expected smoothly curved crease rail y in (0.85, 0.985), got {max_rail_y:.4}"
    );

    // Verify interior same-material vertices share smooth normals across adjacent subdivided quads
    let mut pos_normals: std::collections::HashMap<(i32, i32, i32), Vec<dullahan_artisan::common::math::Vec3>> =
        std::collections::HashMap::new();
    for t in &parsed.mesh.tris {
        if !t.is_translucent {
            continue;
        }
        for (p, n) in [(t.a, t.na), (t.b, t.nb), (t.c, t.nc)] {
            let key = (
                (p.x * 1000.0).round() as i32,
                (p.y * 1000.0).round() as i32,
                (p.z * 1000.0).round() as i32,
            );
            pos_normals.entry(key).or_default().push(n);
        }
    }
    let mut shared_checked = 0usize;
    for ns in pos_normals.values() {
        if ns.len() >= 2 {
            shared_checked += 1;
            let n0 = ns[0];
            for &nk in &ns[1..] {
                assert!(
                    n0.dot(nk) > 0.999,
                    "interior subdivided glass vertex split normals (dot={:.4})",
                    n0.dot(nk)
                );
            }
        }
    }
    assert!(shared_checked > 20, "expected >20 shared interior glass vertices, got {shared_checked}");

    let (glb, _) = export_glb(&parsed.mesh, &pal, "smooth_rail", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
}

#[test]
fn palette_gradients_span_linear_sampler_and_grad_projection() {
    let pal_src = r#"
grid 6x3@16 bg=#18181c
leaf_grad   #184020>#408030>#a0d848  rough=0.90>0.65 span=3
bark_vert   #301e12>#805636          rough=0.95>0.80 span=2 dir=v
glow_grad   #ff6600>#ffee88          rough=0.30 emissive=#ff5500*1.5>#ffee88*3.5 span=2
flat_stone  #808080                  rough=0.85
"#;
    let pal = Palette::parse(pal_src).unwrap();
    assert!(pal.has_gradients());
    assert_eq!(pal.swatches.len(), 4);
    assert_eq!(pal.swatches[0].span_w, 3);
    assert_eq!(pal.swatches[0].span_h, 1);
    assert_eq!(pal.swatches[1].span_w, 1);
    assert_eq!(pal.swatches[1].span_h, 2);

    // Endpoint UVs must sit at exact +0.5 texel inset inside the spanned strip (zero neighbor bleed)
    let sw_leaf = &pal.swatches[0];
    let uv0 = sw_leaf.uv_at(0.0, pal.cols, pal.rows, pal.width, pal.height);
    let uv1 = sw_leaf.uv_at(1.0, pal.cols, pal.rows, pal.width, pal.height);
    let c0 = pal.sample_basecolor_bilinear(uv0);
    let c1 = pal.sample_basecolor_bilinear(uv1);
    assert!(c0[1] < 0.30 && c1[1] > 0.78, "gradient endpoints should match dark->light stops: {c0:?} -> {c1:?}");
    let orm0 = pal.sample_orm_bilinear(uv0);
    let orm1 = pal.sample_orm_bilinear(uv1);
    assert!(orm0[1] > 0.85 && orm1[1] < 0.70, "roughness ramp should interpolate smoothly: {orm0:?} -> {orm1:?}");

    // Verify swatch contact sheet encodes cleanly
    let sheet = pal.render_swatch_sheet_png();
    assert!(inspect_and_verify_png(&sheet).is_ok());

    // Build model exercising auto +Y, range slicing, group-level continuous gradient, smooth normals, and subdiv UV interpolation
    let mdl_src = r#"
cyl bark_vert 0,0,0 0.2,0.14,1.6 seg=10 a=b sm=1
grp 0,1.6,0 grad=y:0.0..1.0
  ico leaf_grad 0,-0.3,0 0.5 sub=1 sm=1
  ico leaf_grad 0,0.5,0 0.5 sub=1 sm=1
end
box glow_grad 1.2,0.5,0 0.3,0.8,0.3 grad=y:0.2..0.9 subdiv=1 sm=1
box flat_stone -1.2,0.2,0 0.4,0.4,0.4
"#;
    let parsed = compile_model(mdl_src, "grad_test", &pal).unwrap();

    // Group-level gradient: top sphere max UV.x must be significantly larger than bottom sphere min UV.x
    let mut min_u = 1.0f32;
    let mut max_u = 0.0f32;
    for t in &parsed.mesh.tris {
        if t.swatch_id == Some(0) {
            for uv in [t.uv, t.uv_b, t.uv_c] {
                min_u = min_u.min(uv.x);
                max_u = max_u.max(uv.x);
            }
        }
    }
    assert!(
        max_u - min_u > 0.40,
        "group-projected 3-cell horizontal leaf gradient should span >0.40 U, got [{min_u:.3}..{max_u:.3}]"
    );

    // Export GLB & verify LINEAR sampler (9729) is emitted when palette has gradients
    let (glb, _) = export_glb(&parsed.mesh, &pal, "grad_test", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
    assert!(
        json_str.contains("\"magFilter\":9729") && json_str.contains("\"minFilter\":9729"),
        "gradient palette GLB must use LINEAR (9729) sampler"
    );
    assert!(
        json_str.contains("KHR_materials_emissive_strength"),
        "HDR emissive gradient swatch should emit KHR_materials_emissive_strength"
    );
}

#[test]
fn blender_box_uv_unwrap_world_alignment_and_courtyard_showcase() {
    let pal = Palette::load_file(Path::new("examples/stylized_garden_palette.pal")).unwrap();
    assert!(pal.has_gradients());

    // 1. Verify world-space Blender Box UV Unwrap aligns seamlessly across adjacent boxes & CSG cutouts
    let mdl_src = r#"
tex brick ../textures/stylized_brick_wall.tex res=128 tile=2,2
grp 0,0,0 uv=box:1.0
  csg brick 0,0,0
    add box brick 0,0,0 2.0,2.0,0.4 a=b
    sub box brick 0,0,0 0.6,1.0,0.8 a=b
  end
  box brick 1.5,0,0 1.0,2.0,0.4 a=b
end
"#;
    let parsed = compile_model_with_dir(
        mdl_src,
        "box_uv_seam_test",
        &pal,
        Some(Path::new("examples/models")),
        &HashMap::new(),
    )
    .unwrap();
    assert!(!parsed.mesh.tris.is_empty());

    // At x = 1.0, y = 2.0, z = +0.2 (the shared vertical seam between the CSG wall and adjacent box on +Z front face),
    // every +Z-facing vertex near (1.0, 2.0, 0.2) must have identical world-aligned UV (0.5, -1.0)!
    let mut matched = 0usize;
    for t in &parsed.mesh.tris {
        if t.tex_id.is_some() && t.face_normal.z > 0.9 {
            for (p, uv) in [(t.a, t.uv), (t.b, t.uv_b), (t.c, t.uv_c)] {
                if (p.x - 1.0).abs() < 1e-3 && (p.y - 2.0).abs() < 1e-3 && (p.z - 0.2).abs() < 1e-3 {
                    assert!(
                        (uv.x - 0.5).abs() < 1e-3 && (uv.y - (-1.0)).abs() < 1e-3,
                        "world box UV mismatch at shared corner: expected (0.5, -1.0), got ({:.4}, {:.4})",
                        uv.x,
                        uv.y
                    );
                    matched += 1;
                }
            }
        }
    }
    assert!(matched >= 2, "expected shared corner vertices on both adjacent walls, got {matched}");

    // 2. Compile, validate & render the full Stylized Courtyard showcase scene!
    let (courtyard, cp, _) =
        load_and_compile_model(Path::new("examples/models/stylized_courtyard.mdl"), None).unwrap();
    let (glb, stats) = export_glb(&courtyard.mesh, &cp, "stylized_courtyard", None).unwrap();
    assert_eq!(stats.draw_calls, 2, "expected 2 draws (gradient palette + brick wall tex)");
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());

    let png = render_to_png(
        &courtyard.mesh,
        &cp,
        &RenderOptions {
            width: 320,
            height: 240,
            ..RenderOptions::default()
        },
    );
    let info = inspect_and_verify_png(&png).unwrap();
    assert_eq!((info.width, info.height), (320, 240));
}

#[test]
fn diagnostic_modes_visibility_filters_ref_compare_and_ffd_lattice() {
    let pal = Palette::load_file(Path::new("examples/palette.pal")).unwrap();

    // 1. Test both wrapper-mode and target-mode FFD lattice (`bspline` + `divs=` + `scale`/`move`/`align`)
    let mdl_src = r#"
lattice @sculpted res=3,3,4 interp=bspline divs=4,4,6 sm=1
  scale [*,2,3] 0.55,1.0,1.0
  move  [*,2,1..2] 0,0.35,0
  align [*,0,*] y=0
  box steel_mid 0,0,0 1.2,0.8,2.4 a=b
end

box @target_part wood_oak 2.0,0,0 0.8,1.0,0.8 a=b subdiv=1 sm=1
lattice target=@target_part res=3,3,3 interp=linear
  scale [*,2,*] 0.5,1.0,0.5
end
"#;
    let parsed = compile_model(mdl_src, "ffd_test", &pal).unwrap();
    let bb = parsed.mesh.compute_bounds();
    // Wrapper lattice lifted top-middle by +0.35 (smooth B-spline peak > 0.95 above original 0.80 height)
    assert!(bb.max.y > 0.98, "expected B-spline lattice lift > 0.98, got {:.3}", bb.max.y);
    assert!(bb.min.y.abs() < 1e-3, "align [*,0,*] y=0 should keep base grounded, got {:.4}", bb.min.y);

    // Target lattice tapered top of @target_part from width 0.8 (x=1.6..2.4) down to ~0.4 (x=1.8..2.2)
    let target_tag = parsed
        .mesh
        .tag_names
        .iter()
        .position(|n| n == "target_part")
        .unwrap() as u16;
    let mut top_min_x = f32::INFINITY;
    let mut top_max_x = f32::NEG_INFINITY;
    for t in &parsed.mesh.tris {
        if t.part_tag == Some(target_tag) {
            for p in [t.a, t.b, t.c] {
                if p.y > 0.92 {
                    top_min_x = top_min_x.min(p.x);
                    top_max_x = top_max_x.max(p.x);
                }
            }
        }
    }
    assert!(
        (top_max_x - top_min_x) < 0.52,
        "target lattice should narrow top width < 0.52, got {:.3}",
        top_max_x - top_min_x
    );

    let (glb, _) = export_glb(&parsed.mesh, &pal, "ffd_test", None).unwrap();
    assert!(validate_glb_bytes(&glb).unwrap().is_ok());

    // 2. Test all 5 diagnostic display modes (`shaded`, `matcap`, `orientation`, `normals`, `silhouette`)
    for mode in [
        RenderMode::Shaded,
        RenderMode::Matcap,
        RenderMode::Orientation,
        RenderMode::Normals,
        RenderMode::Silhouette,
    ] {
        let png = render_to_png(
            &parsed.mesh,
            &pal,
            &RenderOptions {
                width: 160,
                height: 120,
                mode,
                ..RenderOptions::default()
            },
        );
        let info = inspect_and_verify_png(&png).unwrap();
        assert_eq!((info.width, info.height), (160, 120));
    }

    // 3. Test `--only` / `--hide` visibility filtering
    let only_png = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            only_parts: vec!["sculpted".into()],
            ..RenderOptions::default()
        },
    );
    let hide_png = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            hide_parts: vec!["target_part".into()],
            ..RenderOptions::default()
        },
    );
    assert_eq!(only_png, hide_png, "--only @sculpted and --hide @target_part must produce identical renders");

    // 4. Test reference comparison modes (`side-by-side`, `overlay`, `silhouette`)
    let ref_png = dullahan_artisan::common::png::decode_png(&only_png).unwrap();
    let ref_img = RefImage {
        width: ref_png.width,
        height: ref_png.height,
        rgba: ref_png.rgba,
    };
    let sbs = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            ref_image: Some(ref_img.clone()),
            compare_mode: CompareMode::SideBySide,
            ..RenderOptions::default()
        },
    );
    let sbs_info = inspect_and_verify_png(&sbs).unwrap();
    assert_eq!((sbs_info.width, sbs_info.height), (320, 120));

    let sil = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            ref_image: Some(ref_img.clone()),
            compare_mode: CompareMode::Silhouette,
            ..RenderOptions::default()
        },
    );
    let sil_dec = dullahan_artisan::common::png::decode_png(&sil).unwrap();
    // Must contain bright magenta silhouette outline pixels ([255, 40, 200])
    let magenta_px = sil_dec
        .rgba
        .chunks_exact(4)
        .filter(|px| px[0] == 255 && px[1] == 40 && px[2] == 200)
        .count();
    assert!(magenta_px > 40, "expected magenta silhouette outline pixels, got {magenta_px}");

    let ov = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            ref_image: Some(ref_img.clone()),
            compare_mode: CompareMode::Overlay,
            overlay_opacity: 0.5,
            ..RenderOptions::default()
        },
    );
    assert!(inspect_and_verify_png(&ov).is_ok());

    let contour = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            ref_image: Some(ref_img.clone()),
            compare_mode: CompareMode::Contour,
            ..RenderOptions::default()
        },
    );
    let contour_dec = dullahan_artisan::common::png::decode_png(&contour).unwrap();
    let contour_magenta = contour_dec
        .rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 200 && px[1] < 90 && px[2] > 160)
        .count();
    let contour_cyan = contour_dec
        .rgba
        .chunks_exact(4)
        .filter(|px| px[0] < 120 && px[1] > 160 && px[2] > 180)
        .count();
    assert!(contour_magenta > 30, "expected magenta outer silhouette in contour mode, got {contour_magenta}");
    assert!(contour_cyan > 30, "expected cyan internal feature edges in contour mode, got {contour_cyan}");

    let wire = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            ref_image: Some(ref_img.clone()),
            compare_mode: CompareMode::Wireframe,
            ..RenderOptions::default()
        },
    );
    let wire_dec = dullahan_artisan::common::png::decode_png(&wire).unwrap();
    let wire_cyan = wire_dec
        .rgba
        .chunks_exact(4)
        .filter(|px| px[1] > 150 && px[2] > 170 && px[0] < 150)
        .count();
    assert!(wire_cyan > 30, "expected cyan hidden-line wireframe pixels, got {wire_cyan}");

    let grid = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            ref_image: Some(ref_img),
            compare_mode: CompareMode::Grid,
            ..RenderOptions::default()
        },
    );
    let grid_info = inspect_and_verify_png(&grid).unwrap();
    assert_eq!((grid_info.width, grid_info.height), (160, 120));

    // 5. Test `--lattice` golden control-point cage overlay rendering
    assert!(!parsed.mesh.lattices.is_empty(), "expected lattice cages recorded on mesh");
    let lat_png = render_to_png(
        &parsed.mesh,
        &pal,
        &RenderOptions {
            width: 160,
            height: 120,
            show_lattice: true,
            ..RenderOptions::default()
        },
    );
    let lat_dec = dullahan_artisan::common::png::decode_png(&lat_png).unwrap();
    let gold_px = lat_dec
        .rgba
        .chunks_exact(4)
        .filter(|px| px[0] >= 230 && px[1] >= 170 && px[2] <= 80)
        .count();
    assert!(gold_px > 20, "expected golden lattice cage overlay pixels, got {gold_px}");
}

#[test]
fn showcase_lattice_stone_bridge_and_ref_scifi_dropship_compile_and_render() {
    // 1. 3D FFD Lattice Stone Arch Bridge showcase
    let (bridge, bridge_pal, _) =
        load_and_compile_model(Path::new("examples/models/stone_arch_bridge.mdl"), None).unwrap();
    assert!(!bridge.mesh.lattices.is_empty(), "stone_arch_bridge should retain lattice cage for --lattice");
    let (bridge_glb, bridge_stats) = export_glb(&bridge.mesh, &bridge_pal, "stone_arch_bridge", None).unwrap();
    assert!(bridge_stats.total_tris > 5000);
    let rep = validate_glb_bytes(&bridge_glb).unwrap();
    assert!(rep.is_ok(), "stone_arch_bridge GLB errors: {:?}", rep.errors);
    let bridge_png = render_to_png(
        &bridge.mesh,
        &bridge_pal,
        &RenderOptions {
            width: 240,
            height: 180,
            show_lattice: true,
            ..RenderOptions::default()
        },
    );
    assert!(inspect_and_verify_png(&bridge_png).is_ok());

    // 2. Reference-driven Sci-Fi Dropship showcase
    let (ship, ship_pal, _) =
        load_and_compile_model(Path::new("examples/models/scifi_dropship.mdl"), None).unwrap();
    let (ship_glb, ship_stats) = export_glb(&ship.mesh, &ship_pal, "scifi_dropship", None).unwrap();
    assert_eq!(ship_stats.draw_calls, 2, "scifi_dropship should batch into 2 draws (opaque + canopy glass)");
    let srep = validate_glb_bytes(&ship_glb).unwrap();
    assert!(srep.is_ok(), "scifi_dropship GLB errors: {:?}", srep.errors);

    let ref_bytes = std::fs::read("examples/models/scifi_dropship_ref.png").unwrap();
    let ref_dec = dullahan_artisan::common::png::decode_png(&ref_bytes).unwrap();
    let ref_img = RefImage {
        width: ref_dec.width,
        height: ref_dec.height,
        rgba: ref_dec.rgba,
    };
    let ship_sil = render_to_png(
        &ship.mesh,
        &ship_pal,
        &RenderOptions {
            width: 240,
            height: 180,
            yaw_deg: 40.0,
            pitch_deg: 12.5,
            ref_image: Some(ref_img),
            compare_mode: CompareMode::Silhouette,
            ..RenderOptions::default()
        },
    );
    assert!(inspect_and_verify_png(&ship_sil).is_ok());
}

#[test]
fn sfx_loop_groups_place_their_children_in_every_cycle() {
    // A loop renders 2 pre-warmed cycles and keeps the second; children of a `grp` must sound there
    // at their own times (they used to render in the first cycle only, leaving the loop silent but
    // for the group's reverb tail).
    let energy = |buf: &dullahan_artisan::sfx::wav::AudioBuffer, t0: f64, t1: f64| {
        let sr = buf.sample_rate as f64;
        let (a, b) = ((t0 * sr) as usize, (t1 * sr) as usize);
        (a..b).map(|i| buf.left[i].abs()).fold(0.0, f64::max)
    };
    let cases = [
        ("sct", "grp | rev .3 .2\n  sct blip n=1 win=2.0..2.01 seed=3\nend"),
        ("seq", "grp\n  seq blip \"-:4 C5:.5 -:3.5\"\nend"),
        ("pat", "grp\n  pat blip \"....X...\" step=1\nend"),
        ("grp dur=", "grp t=2.0 dur=.5\n  ref blip\nend"),
        ("nested", "grp\n  grp | flt lp 8000\n    sct blip n=1 win=2.0..2.01 seed=3\n  end\nend"),
    ];
    for (name, body) in cases {
        let src = format!(
            "sfx t bpm=120 bars=2 bpb=4 sr=22050 ch=2 loop=1 xfade=.05 norm=-1 seed=1\n\
             def blip\n  osc sin 880 dur=.1 env=.005,.05,.5,.04\nend\n{body}\n"
        );
        let doc = parse_sound_doc(&src, "t", Path::new("."), None).unwrap();
        let buf = render_sound(&doc, 0, None).unwrap();
        let at = energy(&buf, 1.98, 2.2);
        let before = energy(&buf, 0.3, 1.8);
        let after = energy(&buf, 2.8, 3.9);
        assert!(at > 0.2, "{name}: no blip at 2 s ({at})");
        assert!(before < 0.05 && after < 0.05, "{name}: sound off its time ({before}, {after})");
    }
}

#[test]
fn anim_dp_key_uses_node_rest_translation() {
    use dullahan_artisan::common::math::Vec3;
    use dullahan_artisan::mesh::anim::evaluate_pose;
    use dullahan_artisan::mesh::gltf::export_glb;

    let pal = Palette::parse("grid 2x1@16\ngrey #a0a5a9 rough=.5\n").unwrap();

    // Issue #3 repro + nested node + forward-declared anim before node
    let src = r#"
anim drift dur=1
  key 0 part  dp=0,0,0
  key 1 part  dp=0,1,0
  key 0 inner dp=0,0,0
  key 1 inner dp=0,0.5,0
end
node part 2,1,0
  box grey 0,0,0 .5,.5,.5
  node inner 0,3,0
    box grey 0,0,0 .2,.2,.2
  end
end
"#;
    let parsed = compile_model(src, "repro", &pal).unwrap();
    let action = &parsed.mesh.actions[0];

    // Check resolved keyframes directly
    let part_k0 = action.keyframes.iter().find(|k| k.target == "part" && k.time == 0.0).unwrap();
    let part_k1 = action.keyframes.iter().find(|k| k.target == "part" && k.time == 1.0).unwrap();
    assert!((part_k0.pos.unwrap() - Vec3::new(2.0, 1.0, 0.0)).len() < 1e-5);
    assert!((part_k1.pos.unwrap() - Vec3::new(2.0, 2.0, 0.0)).len() < 1e-5);

    let inner_k1 = action.keyframes.iter().find(|k| k.target == "inner" && k.time == 1.0).unwrap();
    assert!((inner_k1.pos.unwrap() - Vec3::new(0.0, 3.5, 0.0)).len() < 1e-5);

    // Check evaluate_pose world pivots (used by --anim-sheet / --paths)
    let (_, pivots0) = evaluate_pose(&parsed.mesh, action, 0.0);
    let (_, pivots1) = evaluate_pose(&parsed.mesh, action, 1.0);
    assert!((pivots0["part"] - Vec3::new(2.0, 1.0, 0.0)).len() < 1e-4);
    assert!((pivots1["part"] - Vec3::new(2.0, 2.0, 0.0)).len() < 1e-4);
    assert!((pivots1["inner"] - Vec3::new(2.0, 5.5, 0.0)).len() < 1e-4);

    // Check exported GLB validates and its binary animation output contains exact LE vec3 pairs:
    // part: (2,1,0) -> (2,2,0), inner: (0,3,0) -> (0,3.5,0)
    let (glb, _) = export_glb(&parsed.mesh, &pal, "repro", None).unwrap();
    assert!(validate_glb_bytes(&glb).is_ok());
    let pack = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let part_bytes = pack(&[2.0, 1.0, 0.0, 2.0, 2.0, 0.0]);
    let inner_bytes = pack(&[0.0, 3.0, 0.0, 0.0, 3.5, 0.0]);
    assert!(
        glb.windows(part_bytes.len()).any(|w| w == part_bytes.as_slice()),
        "expected GLB translation channel (2,1,0)->(2,2,0) for node 'part'"
    );
    assert!(
        glb.windows(inner_bytes.len()).any(|w| w == inner_bytes.as_slice()),
        "expected GLB translation channel (0,3,0)->(0,3.5,0) for nested node 'inner'"
    );

    // Unknown node/bone with dp= must fail clearly rather than silently using origin
    let bad_src = r#"
anim drift dur=1
  key 0 missing_node dp=0,1,0
end
box grey 0,0,0 1,1,1
"#;
    let err = compile_model(bad_src, "bad", &pal).unwrap_err();
    assert!(err.contains("missing_node"), "unexpected error: {err}");
}
