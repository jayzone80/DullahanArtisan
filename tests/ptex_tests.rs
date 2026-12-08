use dullahan_artisan::ptex::{compile_ptex, parse_ptex};

#[test]
fn ptex_seamless_all_core_ops_and_deterministic() {
    let dsl = r#"
ptex test_rock size=128 tile=2,2 depth=0.14 wrap=xy normal=gl seed=77
$s = 6

base_n  = fbm scale=$s oct=4 seed=1
ridge_n = fbm scale=8,4 oct=3 ridge=1 seed=2
cells   = voronoi scale=5 jitter=0.85 mode=edge seed=3
cell_id = voronoi scale=5 jitter=0.85 mode=id seed=3
stones  = levels cells in=0.04..0.35 gamma=0.8
stones  = slope_blur stones by=base_n str=0.025 samples=6 mode=min
stones  = warp stones by=ridge_n str=0.03
stones  = dir_warp stones by=base_n str=0.02 angle=30

mask    = hist_scan stones pos=0.6 contrast=0.85
fid     = flood_fill mask thresh=0.5 mode=id seed=9
fgrad   = flood_fill mask thresh=0.5 mode=rand_grad seed=9
dist_m  = distance mask thresh=0.5 max=0.15 inside=1
strata  = quantize base_n steps=5 smooth=0.15

blade   = shape blade w=0.25 h=0.85 curve=0.3
blades  = splatter blade count=90 scale=0.12..0.22 rot=-30..30 h=0.6..1.0 mode=max out_id=bid seed=5
tiles   = tile_grid rows=4 cols=3 stagger=0.5 gap=0.02 bev=0.03 out_id=tid seed=8

h1      = height_blend stones blades offset=-0.15 contrast=0.7 out_mask=bmask
height  = blend h1 strata mode=add str=0.15
height  = auto_levels height
curv    = curvature height rad=2.0 str=1.1
ao      = hbao height rad=0.08 str=1.2 dirs=8

col_a   = grad_map fid #4a4640@0.0 #8a8378@0.5 #c2b9a7@1.0
col_b   = grad_map fgrad #2d4c1e #6e9c38
col_b   = hsl col_b h=0.01 s=1.05 l=1.0
albedo  = mix col_a col_b by=bmask
albedo  = blend albedo (grad_map curv #303030 #ffffff) mode=overlay str=0.2
rough   = levels height in=0..1 out=0.65..0.92
out albedo=albedo height=height rough=rough metal=0.05 ao=ao
"#;

    // Wait: let's check parser does not support nested `(grad_map ...)` — use named buffer!
    let dsl_clean = dsl.replace(
        "albedo  = blend albedo (grad_map curv #303030 #ffffff) mode=overlay str=0.2",
        "curv_c  = grad_map curv #303030 #ffffff\nalbedo  = blend albedo curv_c mode=overlay str=0.2",
    );

    let spec = parse_ptex(&dsl_clean, "test_rock").expect("parse_ptex failed");
    let dumps = vec!["stones".to_string(), "fid".to_string(), "bmask".to_string()];
    let out1 = compile_ptex(&spec, &dumps).expect("compile_ptex #1 failed");
    let out2 = compile_ptex(&spec, &dumps).expect("compile_ptex #2 failed");

    assert_eq!(out1.width, 128);
    assert_eq!(out1.height, 128);
    assert_eq!(out1.dumps.len(), 3);

    // Determinism: exact PNG byte equality
    assert_eq!(out1.encode_basecolor_png(), out2.encode_basecolor_png());
    assert_eq!(out1.encode_normal_png(), out2.encode_normal_png());
    assert_eq!(out1.encode_height16_png(), out2.encode_height16_png());
    assert_eq!(out1.encode_orm_png(), out2.encode_orm_png());

    // Periodic seamlessness: wrapped borders should have negligible excess seam discontinuity
    assert!(
        out1.seam_height < 0.02,
        "height seam too large: {}",
        out1.seam_height
    );
    // Piece-wise constant flood_fill IDs jump sharply at cell edges; verify albedo seam stays low
    assert!(
        out1.seam_albedo < 0.08,
        "albedo seam too large: {}",
        out1.seam_albedo
    );
    assert!(out1.ao_min < out1.ao_max, "HBAO should vary with relief");
}

#[test]
fn ptex_flood_fill_stitches_across_periodic_seams() {
    // A single disc shifted to sit directly on the X=0/W-1 and Y=0/H-1 corner must unify into ONE island
    let dsl = r#"
ptex seam_island size=64 wrap=xy seed=1
d = shape disc w=0.4 h=0.4 bev=0.05
d = transform d off=0.5,0.5
fid = flood_fill d thresh=0.5 mode=id seed=7
out albedo=fid height=d
"#;
    let spec = parse_ptex(dsl, "seam_island").unwrap();
    let out = compile_ptex(&spec, &[]).unwrap();
    // All four corners belong to the same wrapped disc -> exact same flood_fill ID!
    let c00 = out.albedo[0][0];
    let c10 = out.albedo[63][0];
    let c01 = out.albedo[63 * 64][0];
    let c11 = out.albedo[63 * 64 + 63][0];
    assert!(c00 > 0.01, "corner should be foreground");
    assert!((c00 - c10).abs() < 1e-6, "X seam mismatch: {c00} vs {c10}");
    assert!((c00 - c01).abs() < 1e-6, "Y seam mismatch: {c00} vs {c01}");
    assert!((c00 - c11).abs() < 1e-6, "XY corner mismatch: {c00} vs {c11}");
}

#[test]
fn ptex_load_height16_and_grad_map_from_image() {
    let dir = std::env::temp_dir().join("artisan_ptex_test_io");
    let _ = std::fs::create_dir_all(&dir);

    // 1. Bake a 16-bit heightmap + colorful reference PNG
    let src_dsl = r#"
ptex src_mat size=64 wrap=xy seed=5
g = gradient dir=x freq=1
c = grad_map g #1a2030 #884422 #eedd99
out albedo=c height=g
"#;
    let src_spec = parse_ptex(src_dsl, "src_mat").unwrap();
    let src_out = compile_ptex(&src_spec, &[]).unwrap();
    let h_path = dir.join("trim_height16.png");
    let c_path = dir.join("ref_photo.png");
    std::fs::write(&h_path, src_out.encode_height16_png()).unwrap();
    std::fs::write(&c_path, src_out.encode_basecolor_png()).unwrap();

    // 2. Load the 16-bit heightmap at a different resolution (32px), derive curvature, and color via photo line gradient
    let dst_dsl = r#"
ptex worn_trim size=32 wrap=xy seed=5
h    = load trim_height16.png mode=gray
chip = fbm scale=6 oct=2 seed=1
h    = slope_blur h by=chip str=0.02 samples=4 mode=min
col  = grad_map h from=ref_photo.png line=0.05,0.5..0.95,0.5 stops=6 rad=1 sort=lum
out albedo=col height=h
"#;
    let ptex_path = dir.join("worn_trim.ptex");
    std::fs::write(&ptex_path, dst_dsl).unwrap();

    let loaded = dullahan_artisan::ptex::load_ptex_file(&ptex_path).unwrap();
    let out = compile_ptex(&loaded, &[]).unwrap();
    assert_eq!(out.width, 32);
    // Left side should be darker than right side after loading horizontal gradient + lum-sorted ramp
    let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let left_l = lum(out.albedo[16 * 32 + 2]);
    let right_l = lum(out.albedo[16 * 32 + 29]);
    assert!(
        right_l > left_l + 0.15,
        "expected bright right > dark left ({right_l} vs {left_l})"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ptex_error_diagnostics() {
    // Undefined buffer
    let bad = parse_ptex("ptex x size=32\na = invert missing_buf\nout albedo=a", "x").unwrap();
    let err = compile_ptex(&bad, &[]).unwrap_err();
    assert!(err.contains("missing_buf"), "unexpected error: {err}");

    // Type mismatch (color passed to grayscale op)
    let bad2 = parse_ptex("ptex x size=32\nc = const #ff0000\nb = invert c\nout albedo=c", "x").unwrap();
    let err2 = compile_ptex(&bad2, &[]).unwrap_err();
    assert!(err2.contains("grayscale"), "unexpected error: {err2}");
}
