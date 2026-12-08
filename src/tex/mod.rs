pub mod bake;
pub mod parser;
pub mod preview;

/// Thin adapter converting a standalone `ptex::PtexOutput` into `tex::bake::BakedTexture`
/// so `ptex` can reuse Artisan's 2x2/3D PBR QA previewer and `.mdl` texture binding
/// while keeping `src/ptex/` completely decoupled from `src/tex/`.
pub fn ptex_to_baked(out: &crate::ptex::PtexOutput) -> bake::BakedTexture {
    let wrap = match out.wrap {
        crate::ptex::WrapMode::XY => parser::WrapMode::XY,
        crate::ptex::WrapMode::X => parser::WrapMode::X,
        crate::ptex::WrapMode::Y => parser::WrapMode::Y,
        crate::ptex::WrapMode::None => parser::WrapMode::None,
    };
    let normal_conv = match out.normal_conv {
        crate::ptex::NormalConvention::OpenGL => parser::NormalConvention::OpenGL,
        crate::ptex::NormalConvention::DirectX => parser::NormalConvention::DirectX,
    };
    let height_m: Vec<f32> = out.height_norm.iter().map(|&h| h * out.depth).collect();
    bake::BakedTexture {
        name: out.name.clone(),
        width: out.width,
        height: out.height,
        tile_w: out.tile_w,
        tile_h: out.tile_h,
        depth: out.depth,
        wrap,
        normal_conv,
        albedo: out.albedo.clone(),
        normal: out.normal.clone(),
        height_m,
        height_norm: out.height_norm.clone(),
        ao: out.ao.clone(),
        roughness: out.roughness.clone(),
        metallic: out.metallic.clone(),
        tri_count: out.op_count,
        seam_albedo: out.seam_albedo,
        seam_normal: out.seam_normal,
        seam_height: out.seam_height,
        ao_min: out.ao_min,
        ao_max: out.ao_max,
    }
}
