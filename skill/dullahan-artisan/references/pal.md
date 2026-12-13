# Palette DSL (`.pal`)

Compiles a grid of PBR swatches into 3 shared atlas textures:
- `<prefix>_basecolor.png` — RGBA sRGB
- `<prefix>_orm.png` — RGB (`R = AO`, `G = Roughness`, `B = Metallic`)
- `<prefix>_emissive.png` — RGB sRGB (linearly scaled when HDR `max_emissive_strength > 1.0`)

Comments start with `#` at line start or after whitespace when not followed by a 3/6/8-digit hex color token.

---

## Header

First non-comment line (optional; defaults to `8x8@16`):

```text
grid <C>x<R>@<tilePx> [bg=#RRGGBB] [es=<val>]
```

- Shorthand grid forms also accepted: `grid <N>@<tilePx>` (square `NxN`) or `grid <N>x<tilePx>` (`NxN` of `tilePx`).
- `bg=#hex` — background fill color for unused atlas cells (default `#1e1e22`).
- `es=<val>` (alias `emit_strength=`) — default HDR emissive strength multiplier for emissive swatches (default `1.0`).

---

## Swatch Lines

```text
<name> <#hex[>#hex...]> [rough=.88] [metal=0] [emissive=-|#hex|1[*strength]] [ao=1] [es=1] [span=N|WxH] [dir=h|v] [at=c,r]
```

- **Positional (required)**:
  - `<name>` — case-insensitive unique identifier referenced by `.mdl`, `.tex`, and `.ter`.
  - `<#hex[>#hex...]>` — `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` (sRGB). Multiple `>`-separated stops define a linear-RGB interpolated gradient swatch. Any stop with alpha `< FF` routes triangles using this swatch into a second glTF `BLEND` draw call; opaque swatches stay in 1 draw call.
- **Optional `key=val` properties** (all optional properties use `key=val`, in any order):
  - `rough=<0..1[>...]>` (aliases `roughness=`, `r=`) — default `0.88`. Supports `>` gradient stops.
  - `metal=<0..1[>...]>` (aliases `metallic=`, `m=`) — default `0.0`. Supports `>` gradient stops.
  - `emissive=<val[>...]>` (aliases `emit=`, `e=`) — default `-` (off). Values:
    - `-`, `0`, `none`, `false` — non-emissive
    - `1`, `true` — emit using the swatch's basecolor
    - `#hex` — explicit emissive RGB color
    - Append `*<strength>` to any emissive stop for HDR radiance (e.g. `emissive=#ff3a0a*4.5` or `emissive=#ff7816*1.6>#fff4c0*4.6`).
  - `ao=<0..1[>...]>` — baked ORM occlusion value (default `1.0`). Supports `>` gradient stops.
  - `es=<val>` (alias `emit_strength=`) — explicit HDR emissive strength override for all emissive stops on this swatch (`>= 0`).
  - `span=<N|WxH>` — number of grid cells this swatch occupies (default `1`). Single `N` spans `Nx1` horizontally (or `1xN` when `dir=v`).
  - `dir=<h|v>` — gradient axis across the spanned cells (`h`/`horiz`/`x`/`u` or `v`/`vert`/`y`). Defaults to `v` if `span=WxH` has `H > W`, otherwise `h`.
  - `at=<c,r>` — explicit 0-based `(col, row)` placement. Otherwise placed in the first free contiguous `span_w × span_h` block scanning row-major.

### Atlas & glTF Export Mechanics

- **Multi-cell gradients**: Any swatch with `>` stops enables smooth `LINEAR` (`9729`, no mipmaps, `CLAMP_TO_EDGE`) glTF sampling and projects gradient endpoints with a `+0.5` texel inset so adjacent tiles never bleed. Flat palettes use `NEAREST`.
- **HDR emissive (`KHR_materials_emissive_strength`)**: When any emissive stop has strength `> 1.0`, glTF export writes `KHR_materials_emissive_strength` with the palette's maximum strength and scales `_emissive.png` texels in linear space by `stop_strength / max_strength`.
- **External vs embedded**: Pass `--ext-pal <uri_prefix>` to `artisan mesh` to reference `<uri_prefix>_{basecolor,orm,emissive}.png` externally instead of embedding PNGs inside `.glb`/`.gltf`.

---

## Reference Image Color Picking

Sample exact colors from a reference PNG without a `.pal` file:

```sh
# 1. Overlay normalized 0..1 coordinate grid (optional --crop u0,v0,u1,v1)
artisan pal --ref ref.png --grid grid.png

# 2. Sample swatches or multi-stop gradients in the same 0..1 UV space
artisan pal --ref ref.png --pick "hull:0.55,0.52; grad:0.55,0.62>0.55,0.36" --pick-size 5 --render picks.png
```

- Coordinates `> 1.5` are interpreted as pixel coordinates; coordinates in `[0..1]` are normalized UVs.
- `--pick-size` (default `5`, odd integer `1..31`) averages an `N×N` patch in linear RGB after trimming the darkest and brightest 20% by luminance.
- Output prints `#hex`, `rgb`, `hsv`, and `std` (flags `[mixed]` when `std > 18`).
- `--sheet <png>` renders a labeled visual contact sheet of a `.pal` file showing each cell's color, gradient, roughness, metallic, alpha (`A`), and emissive (`E` / `E*N`) tags.

---

## Example

```text
grid 6x2@16 bg=#1c222c

hull_orange    #78461e>#a4652c>#d68f42  rough=0.58>0.46 metal=0.14 span=2
steel_brushed  #6f7b92                  rough=0.30 metal=0.94
glass_canopy   #383435cc                rough=0.08 metal=0.14
neon_cyan      #aefbff                  rough=0.18 emissive=#00f0ff*4.5
lamp_warm      #ffdfa4                  rough=0.35 emissive=1 es=2.0 ao=0.9
```
