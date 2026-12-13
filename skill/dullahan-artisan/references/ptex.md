# Procedural PBR Texture DSL (`.ptex`)

Self-contained periodic 2D buffer DAG compiler. Evaluates grayscale (`Gray`, scalar `f32`) and linear-RGB color (`Color`, `[f32; 3]`) buffers and outputs 4 PBR maps:
- `<prefix>_basecolor.png` (RGB sRGB)
- `<prefix>_normal.png` (RGB tangent-space, OpenGL `+Y` default or DirectX `-Y`)
- `<prefix>_height.png` (16-bit grayscale)
- `<prefix>_orm.png` (`R = AO`, `G = Roughness`, `B = Metallic`)

UV coordinates are `0..1` with `(0, 0)` at top-left, `+U` right, `+V` down.

Comments start with `#` at line start or after whitespace when not followed by a 6- or 8-digit hex color.

---

## Header, Variables & Assignment

```text
ptex <name> [size=512] [tile=2,2] [depth=0.14] [wrap=xy|x|y|none] [normal=gl|dx] [seed=42]
$var = <expr>
<dst> = <op> [args...] [key=val ...]
<dst> = <existing_buf | scalar | #hex>
out albedo=<buf|#hex> [height=<buf|val>] [rough=<buf|val>] [metal=<buf|val>] [ao=<buf|val>]
```

- `size` (alias `res`): square pixel dimension `16..=4096` (default `512`). Overridable via `--size N`.
- `tile`: physical tile dimensions `W,H` (or single `S`) in meters (default `2,2`); scales Scharr normal slope and HBAO horizon angles.
- `depth`: physical height range in meters represented by `0..1` height (default `0.14`).
- `wrap`: `xy` (default), `x`, `y`, or `none`.
- `normal`: `gl` (`+Y`, default) or `dx` (`-Y`). Overridable via `--gl` / `--dx`.
- Rebinding a buffer name (`h = warp h ...`) is allowed.
- Plain assignment copies buffers or creates constants: `m = e3`, `m = copy e3`, `r = 0.7`, `c = #4a5258`.
- `out` defaults if omitted: `height = 0.5` (flat normal `[0,0,1]`), `albedo = height` as grayscale, `rough = 0.78`, `metal = 0.0`, `ao = auto hbao(height, rad=0.08, str=1.15, dirs=8)` when `height` is set (else `1.0`).

---

## Generators

### `const` (alias: `fill`)
```text
dst = const <scalar | #hex>
# Shorthand: dst = 0.5   or   dst = #rrggbb
```

### `copy`
```text
dst = copy <src>
# Shorthand: dst = <src>
```

### `load` (aliases: `img`, `image`, `heightmap`)
```text
dst = load <rel.png> [mode=gray|color|r|g|b|a]
```
Imports 8-bit or 16-bit PNGs (bilinearly resampled to `size×size`). `mode` defaults to `gray` (`Gray` buffer); `color` produces a linear-RGB `Color` buffer; `r`/`g`/`b`/`a` extract a single channel.

### `fbm` (aliases: `noise`, `perlin`)
```text
dst = fbm [scale=4[,4]] [oct=4] [lac=2] [gain=0.5] [ridge=0|1] [seed=...]
```
Periodic fractional Brownian motion in `[0..1]`. `scale` accepts `s` or `sx,sy` (also accepted as 1st positional arg). `ridge=1` produces ridged multifractal noise. Typical output range is narrower than `[0..1]` (~`0.25..0.75`); pass through `auto_levels` if full `[0..1]` range is needed.

### `voronoi` (aliases: `cells`, `worley`)
```text
dst = voronoi [scale=6[,6]] [jitter=0.9] [mode=f1|f2|f2_minus_f1|edge|id] [seed=...]
```
Periodic cellular noise (`scale` accepts `s` or `sx,sy`, also as 1st positional arg):
- `f1` — distance to nearest cell center
- `f2` — distance to 2nd nearest cell center
- `f2_minus_f1` — `f2 - f1`
- `edge` — exact perpendicular bisector distance to nearest cell border (0 at borders, rising inward)
- `id` — constant deterministic random value per cell

### `shape`
```text
dst = shape <disc|box|paraboloid|cone|pyramid|blade> [w=0.8] [h=0.8] [size=sx[,sy]] [pos=0.5,0.5] [bev=0.15] [rot=0] [curve=0]
```
- Shape aliases: `disc` (`circle`, `sphere`), `box` (`rect`, `square`), `paraboloid` (`dome`, `bell`), `cone` (`spike`), `pyramid` (`diamond`), `blade` (`grass`, `leaf`).
- `pos=u,v` (alias `at=`) places the shape center in `0..1` UV space (`(0.5, 0.5)` center, `+V` down). Distance wraps toroidally along axes enabled by the header's `wrap` mode.
- `w`, `h` (or `size=sx[,sy]`): width/height in UV units.
- `bev`: edge bevel width (`disc` in normalized radius units; `box` in UV units).
- `rot`: rotation in degrees.
- `curve`: longitudinal arch bend for `blade`.

### `gradient` (alias: `grad`)
```text
dst = gradient [dir=x|y|radial|<deg>] [angle=<deg>] [freq=1] [wave=0|1]
```
- `dir=x` (`angle=0`), `dir=y` (`angle=90`), `dir=radial`, or numeric angle in degrees.
- **Gotcha (`wave=0` vs `wave=1`)**: `wave=0` (default) produces a linear sawtooth ramp `0 -> 1` with a hard `1 -> 0` discontinuity at the wrap boundary. On surfaces that tile along the gradient axis, use `wave=1` (periodic sine `0.5 + 0.5 * sin(2*pi*p)`).

### `tile_grid` (aliases: `tile`, `bricks`)
```text
dst = tile_grid [rows=6] [cols=4] [stagger=0.5] [gap=0.015] [bev=0.025] [rand_h=0.15] [tilt=0.06] [out_id=<buf>] [seed=...]
```
Periodic staggered brick/tile/plank grid. Writes height to `dst` and optional per-cell random ID (`0.01..1.0`, `0` in gaps) to `out_id`. `gap` and `bev` are in UV units; `stagger` shifts odd rows by a fraction of cell width.

### `splatter` (alias: `scatter`)
```text
dst = splatter <stamp> [mask=<buf>] [count=120] [scale=0.08..0.16] [aspect=1] [rot=0..360] [h=0.5..1] [mode=max|add|over] [out_id=<buf>] [seed=...]
```
Toroidally wrapped stratified stamp scatter of grayscale buffer `<stamp>` (`count` clamped `1..20000`). `scale`, `rot` (deg), and `h` accept single values or `lo..hi` ranges. Optional `mask` controls spawn probability per cell; `out_id` writes per-stamp random IDs.

---

## Filters, Warps & Analysis

### `blur`
```text
dst = blur <src> [rad=2] [aniso=0|1] [angle=0]
```
Separable Gaussian blur (works on `Gray` or `Color`). `rad` is in pixels at 512px and scales automatically with `size`. Setting `aniso > 0.01` performs a directional 1D Gaussian blur along `angle` degrees (`0` = `+U`, `90` = `+V`).

### `warp`
```text
dst = warp <src> by=<gray> [str=0.05]
```
Displaces UVs along the UV-space gradient `(dg/du, dg/dv)` of `by`: `du = clamp(dg/du * 0.04 * str, -|str|, |str|)` (same for `dv`). Resolution-independent and bounded to `±|str|` UV per axis. Works on `Gray` or `Color`.

### `dir_warp` (alias: `dwarp`)
```text
dst = dir_warp <src> by=<gray> [str=0.08] [angle=0]
```
Displaces UVs along a fixed direction `angle` degrees (`0` = `+U` right, `90` = `+V` down) by `(guide - 0.5) * str` UV. Because displacement scales with `(guide - 0.5)`, an `auto_levels`-normalized guide reaches the full `±0.5 * str` UV shift. Works on `Gray` or `Color`.

### `slope_blur` (alias: `sblur`)
```text
dst = slope_blur <src> by=<gray> [str=0.02] [samples=8] [mode=min|max|avg]
```
Iteratively advects samples along the gradient of `by` over `samples` (`1..32`) steps totaling `str` UV, taking `min` (`erode`/`chip`), `max` (`dilate`), or `avg` (`blur`). Works on `Gray` or `Color`.

### `flood_fill` (alias: `flood`)
```text
dst = flood_fill <mask> [thresh=0.5] [mode=id|grad_x|grad_y|rand_grad|size] [seed=...]
```
Periodic 4-connected component analysis on foreground pixels (`mask >= thresh`):
- `id` — unique random value per island
- `grad_x` / `grad_y` — normalized `0..1` horizontal/vertical gradient across each island's bounding box
- `rand_grad` — random-angle gradient across each island
- `size` — island pixel area normalized to the largest island

### `distance` (alias: `dist`)
```text
dst = distance <mask> [thresh=0.5] [max=0.15] [inside=0|1]
```
Exact periodic 2D Euclidean distance transform normalized over `max` UV units. `inside=0` returns `1` inside foreground (`mask >= thresh`) falling to `0` at distance `max` outside; `inside=1` returns `0` outside rising to `1` inward.

### `quantize` (alias: `steps`)
```text
dst = quantize <src> [steps=6] [smooth=0.15]
```
Quantizes grayscale `[0..1]` into `steps` (`>= 2`) terraces with smoothstep transition width `smooth` (`0..0.5`).

### `transform` (alias: `xform`)
```text
dst = transform <src> [tile=1,1] [off=0,0] [rot=0] [wrap=xy|x|y|none]
```
Samples `<src>` at `ru = ((u - 0.5)*cos + (v - 0.5)*sin) * tile_x + 0.5 + off_x`, `rv = (-(u - 0.5)*sin + (v - 0.5)*cos) * tile_y + 0.5 + off_y` (works on `Gray` or `Color`).
- **Wrap behavior**: defaults to the graph header's `wrap`. Under `wrap=x`, `tile=tx,ty` repeats horizontally while clamping vertically (producing a single centered horizontal band); pass `wrap=xy` on `transform` to repeat along both axes locally inside a `wrap=x` graph.
- **`off` units & sign**: `off=ox,oy` is in source UV / tile units (applied after `tile` scaling). Because `V` increases downward, positive `off_y` shifts features **up** and positive `off_x` shifts features **left**.

---

## Tone, Blends & Color

### `levels` (alias: `remap`)
```text
dst = levels <src> [in=0..1] [out=0..1] [gamma=1]
```
Remaps `[in_lo..in_hi]` (supports reversed `in_lo > in_hi` to invert) with exponent `gamma` into `[out_lo..out_hi]`.

### `auto_levels` (alias: `normalize`)
```text
dst = auto_levels <src>
```
Stretches `[min..max]` of `<src>` to `[0..1]`.

### `hist_scan` (alias: `hscan`)
```text
dst = hist_scan <src> [pos=0.5] [contrast=0.5]
```
Threshold band extraction (`pos=0` → all black, `pos=1` → all white, `contrast` in `0..0.999` sharpens the cutoff).

### `invert` (alias: `inv`), `pow`, `clamp`
```text
dst = invert <src>
dst = pow <src> <exp>              # or exp=<val>
dst = clamp <src> [range=0..1]     # or lo=<val> hi=<val>
```

### `blend`
```text
dst = blend <a> <b> [mode=copy|add|sub|mul|screen|max|min|overlay|soft_light] [str=1] [mask=<gray>]
```
`a` and `b` may be buffer names, scalar literals, or `#hex` colors. Mixing `Gray` and `Color` promotes to `Color`.

### `height_blend` (alias: `hblend`)
```text
dst = height_blend <bot> <top> [offset=0] [contrast=0.65] [out_mask=<buf>]
```
Blends two grayscale heightmaps (`top + offset` against `bot`) using a smoothstep transition controlled by `contrast` (`0..0.995`). `out_mask` receives `1.0` where `top` wins and `0.0` where `bot` wins.

### `mix` (alias: `lerp`)
```text
dst = mix <a> <b> by=<gray>
```
Linearly interpolates `a` (at `by=0`) to `b` (at `by=1`). Accepts buffers, scalars, or `#hex` colors.

### `grad_map` (alias: `gmap`)
```text
dst = grad_map <gray> #c0[@p0] #c1[@p1] ... [pos=p0,p1,...]
dst = grad_map <gray> from=<rel.png> [line=0.05,0.5..0.95,0.5] [stops=8] [rad=2] [sort=lum|none]
```
Maps a grayscale buffer to a linear-RGB `Color` buffer using explicit stops (evenly spaced if `@pos` and `pos=` are omitted) or by sampling along a UV line in an external PNG. Standalone CLI extraction: `artisan ptex --pick-grad <img.png> u0,v0..u1,v1 --stops 8 --rad 2 --sort lum`.

### `hsl`
```text
dst = hsl <color_buf> [h=0] [s=1] [l=1]
```
Adjusts hue (`h` additive in `[0..1]` turns), saturation multiplier (`s`), and lightness multiplier (`l`) in perceptual gamma-2.2 space.

---

## PBR Derivation

### `curvature` (alias: `curv`)
```text
dst = curvature <height> [rad=2.5] [str=1]
```
Computes `(0.5 + (height - blur(height, rad)) * str * 4.0)` clamped to `[0..1]` (`> 0.5` convex, `< 0.5` concave). `rad` scales with resolution relative to 512px.

### `hbao` (alias: `ao`)
```text
dst = hbao <height> [rad=0.08] [str=1.2] [dirs=8]
```
Periodic horizon-based ambient occlusion in `[0.05..1.0]` using `tile` and `depth`. `rad` is in UV units; `dirs` is `4..32`.

---

## Telemetry & Diagnostics

- `--dump b1,b2 [--dump-dir <dir>]` writes `<name>_<buf>.png` for any named intermediate buffer.
- `--preview <qa.png> [--grid]` renders a 2×2 QA sheet (2×2 tiled PBR with optional seam crosshairs, 3D PBR sphere or trim cylinder, normal map, height|AO split).
- CLI output prints `seam_a=<R>x seam_n=<R>x seam_h=<R>x` (or `seam=n/a` for `wrap=none`): the ratio of average step across wrapped borders to average interior step (taking the max of X and Y axes for `wrap=xy`). Values near `1.0x` indicate border transitions match interior transitions; higher values indicate either a non-periodic jump or an intentional feature (such as a plank joint or mortar line) aligned directly on the wrap boundary. Inspect `--preview` visually to judge tiling.
