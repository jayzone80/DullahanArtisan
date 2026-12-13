# Eroded Terrain & Heightmap DSL (`.ter`)

Generates 16-bit lossless heightmaps, 4-channel biome weightmaps, world normal maps, and QEM-decimated `.glb`/`.gltf` terrain meshes:
- `<prefix>_height16.png` — 16-bit grayscale heightmap
- `<prefix>_splat.png` — RGBA 4-channel biome weightmap
- `<prefix>_normal.png` — RGB normal map

Normalized stamp coordinates `(u, v)` span `[-0.5..0.5]` with `(0, 0)` at terrain center.
Comments start with `#`.

---

## Header & Directives

```text
terrain <name> [size=256] [world=100,24,100] [seed=42] [sea=0]
pal <rel.pal>
$var = <expr>
```

- `size` (alias `res`): square heightmap resolution `32..1024` (default `256`).
- `world`: `W,H,D` physical terrain extents in meters (`X` width, `Y` max height, `Z` depth; default `100,24,100`).
- `sea`: normalized sea level `0..0.95` (default `0`).
- `pal`: required when exporting `--mesh`, `--render`, or `--turn`.

---

## Heightfield Steps (Evaluated Top-to-Bottom)

### Stamps & Base Maps
```text
base <sketch.png> [scale=1] [bias=0] [blur=0]
island [r=0.44] [falloff=2] [h=0.28]
peak <u,v> <r> <h> [sharp=1.4] [op=add|max|set]            # alias: hill; r=, h= also accepted
ridge <u0,v0> <u1,v1> <w> <h> [sharp=1.35] [op=max|add]    # or polyline u0:v0,u1:v1,...; w=, h= also accepted
plateau <u,v> <r> <h> [flat=0.72] [blend=0.95]             # alias: pad; r=, h= also accepted
valley <u0,v0> <u1,v1> <w> <depth> [flat=0.28]             # aliases: river, cut; polyline supported
crater <u,v> <r> <depth> [rim=0.18]                        # r=, depth= also accepted
slope <dir_deg> <lo> <hi>                                  # dir=, lo=, hi= also accepted
smooth [iters=2]                                           # or positional N (1..32)
clamp [lo=0] [hi=1]
norm                                                       # alias: normalize (remaps min..max to 0..1)
```

### Noise
```text
noise <fbm|ridge|billow|warp> [oct=5] [freq=3] [amp=0.18] [lac=2.05] [gain=0.5] [seed=0] [mask=all|high|low|slope]
```

### Hydraulic & Thermal Erosion
```text
erode [drops=45000] [inertia=0.12] [cap=4] [dep=0.25] [ero=0.30] [evap=0.02] [rad=2] [steps=48] [thermal=8] [talus=0.012]
```
(Alias: `erosion`.) `drops` clamped `0..500000`, `rad` `1..6`, `steps` `8..128`, `thermal` `0..64`.

---

## Biome Splat Rules

```text
splat <r|g|b|a> <mat_name> [h=0..1] [slope=0..90] [flow=0..1] [w=1] [sharp=10]
```
(Alias: `biome`.)
- Channel `r`/`0`, `g`/`1`, `b`/`2`, `a`/`3` maps to palette swatch `<mat_name>` when meshing and to RGBA channels in `_splat.png`.
- `h` (`0..1`), `slope` (degrees `0..90`), and `flow` (`0..1`, accumulated hydraulic flow) accept `lo..hi` ranges (single value sets `lo`).

---

## CLI Modes & Outputs

- **From `.ter`**:
  ```sh
  artisan terrain <file.ter> [-p <pal>] [-o <prefix>] [--preview <diag.png>]
                  [--mesh <out.glb|.gltf>] [--render <3d.png>] [--turn <turn.png>]
                  [--grid 64] [--tris 2500] [--skirt 0|1] [--smooth 0|1] [--col <node>] [--seed S]
  ```
- **From external heightmap PNG**:
  ```sh
  artisan terrain --from-heightmap <h.png> [--weightmap <w.png>] [-p <pal>] [--world W,H,D]
                  [--mesh <out.glb|.gltf>] [--render <3d.png>] [--preview <diag.png>] [--grid N] [--tris N]
  ```
- `--preview <diag.png>` renders a 2×2 diagnostic sheet (hillshade, elevation heatmap, hydraulic flow/erosion, biome splatmap).
- `--col <node_name>` embeds a separate collider node inside the exported terrain `.glb`/`.gltf`.
