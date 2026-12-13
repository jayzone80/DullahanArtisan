# 3D-Relief PBR Texture & Trim-Sheet DSL (`.tex`)

Bakes 3D sculpted `.mdl` relief and/or procedural beveled masonry into 2×2 SSAA PBR texture maps, then runs periodic post-bake passes and optional tiled `.svg` overlays:
- `<prefix>_basecolor.png` (RGB sRGB)
- `<prefix>_normal.png` (RGB tangent-space, OpenGL `+Y` default or DirectX `-Y`)
- `<prefix>_height.png` (16-bit grayscale)
- `<prefix>_orm.png` (`R = HBAO`, `G = Roughness`, `B = Metallic`)

Comments start with `#` at line start or after whitespace when not followed by a 3/4/6/8-digit hex color.

---

## Header & Directives

```text
tex <name> [size=1024] [tile=2,2] [depth=0.20] [wrap=xy|x|y|none] [normal=gl|dx] [ao_rad=0.14] [ao_str=1.0] [vary=0.05] [seed=42]
pal <rel.pal>
$var = <expr>
```

- `size` (alias `res`): `N` or `WxH` pixels (default `1024`; overridable via `--size`).
- `tile` (alias `world`): physical dimensions `W,H` (or single `S`) in meters (default `2,2`). Relief coordinates span `X in [-tile_w/2..+tile_w/2]`, `Y in [-tile_h/2..+tile_h/2]`, `+Z` toward the orthographic camera.
- `depth` (aliases `d`, `z`): physical height range in meters mapped to `[0..1]` in `_height.png` (default `0.20`).
- `wrap`: `xy` (default), `x` (horizontal trim sheet), `y`, or `none`. Geometry crossing wrapped boundaries is automatically wrapped toroidally.
- `normal` (alias `norm`): `gl` (`+Y`, default) or `dx` (`-Y`). Overridable via `--gl` / `--dx`.
- `ao_rad`: HBAO radius in world units (default `0.14`); `ao_str`: HBAO strength `0..2.5` (default `1.0`).
- `vary`: per-element subtle color variation `0..0.5` (default `0.05`).

---

## 3D Relief Sources

### `mesh` (alias: `mdl`)
```text
mesh <rel.mdl>
```
or inline block:
```text
mesh
  # Any .mdl geometry statements (using swatches from `pal` and `$var`s from the .tex header)
end
```

### `stones` (alias: `bricks`)
```text
stones mats=m1,m2,... [rows=6] [cols=4] [mortar=<mat>] [gap=0.032] [bev=0.022] [h=0.085..0.135] [tilt=3] [stagger=0.5] [jx=0.14] [jy=0.08] [y=y0..y1] [vary=0.06] [seed=...]
```
Generates 3D beveled masonry blocks directly in relief space:
- `mats` (required): comma-separated palette swatch names assigned per block.
- `mortar` (alias `bg`): optional background mortar swatch.
- `gap`, `bev`, `h` (`min..max` or single value): in world units.
- `tilt`: random per-stone face tilt in degrees (`0..20`).
- `stagger`: row offset fraction on odd rows.
- `jx`, `jy`: horizontal/vertical seam jitter (`0..0.45`).
- `y` (alias `band`): restrict masonry to a vertical world-Y band `y0..y1` (useful for trim sheets).

---

## Post-Bake Detail & SVG Passes

Executed in authored order after 3D rasterization and HBAO/curvature baking. Masks accepted by `mask=`: `all` (default), `cavity`, `edge`, `up`, `high`, `low`.

### `grain` (alias: `noise`)
```text
grain [scale=16] [amp=0.06] [rough=0.08] [bump=0.004] [mask=all] [seed=...]
```
Periodic micro-grain modulating albedo (`amp`), roughness (`rough`), and height (`bump` in world units).

### `edge` (aliases: `edge_wear`, `wear`)
```text
edge [#hex] [col=#d8d2c6] [str=0.45] [thresh=0.14] [chip=0.35] [rough=0.88] [bump=-0.004] [scale=14] [seed=...]
```
Modulates convex curvature edges (`> thresh`) with optional noise-broken `chip` (`0..1`), color, roughness, and height `bump`.

### `cavity` (aliases: `grime`, `dirt`)
```text
cavity [#hex] [col=#26221d] [str=0.55] [depth=0.45] [rough=0.96]
```
Darkens recessed/occluded areas based on baked AO/depth.

### `moss` (aliases: `snow`, `lichen`)
```text
moss [#hex] [col=#49682e] [alt=#6c8736] [str=0.85] [cov=0.48] [up=0.65] [cav=0.78] [y=y0..y1] [rough=0.94] [bump=0.006] [scale=6] [seed=...]
```
(`snow` defaults to `col=#e6eef6 alt=#cfdce8 up=0.95 cav=0.25`.) Places periodic dual-tone coverage weighted by upward normal (`up`), cavity (`cav`), and optional vertical band `y=y0..y1`.

### `svg` (aliases: `decal`, `overlay`)
```text
svg <rel.svg> [blend=over|mul|add|screen|height] [opacity=1] [mask=all] [rough=] [metal=] [height=0] [blur=1.2] [ao=0.55] [wrap=auto|xy|x|y|none]
```
Rasterizes an `.svg` across the tile and composites it into albedo, roughness/metallic (if specified), height (`height` in world units; negative carves inward, positive embosses outward, blurred by `blur` px before recomputing normals), and AO (`ao`).

---

## Telemetry & Diagnostics

- `--preview <qa.png> [--grid]` renders a 2×2 QA sheet (tiled PBR with optional seam crosshairs, 3D PBR sphere for `wrap=xy` or 3D pillar for `wrap=x`, normal map, height|AO split).
- CLI output prints `seam_a=<R>x seam_n=<R>x seam_h=<R>x` (or `seam=n/a` for `wrap=none`): edge-to-interior step ratio across wrapped borders (`~1.0x` when border steps match interior steps; higher if an intentional seam or mortar line sits on the boundary).
