---
name: dullahan-artisan
description: >-
  Tool documentation and engine-interop reference for Dullahan Artisan
  (`artisan`), a headless cross-platform CLI compiler for 3D PBR models, rigs,
  morph targets & animations (.mdl -> .glb/.gltf), shared PBR color-palette
  atlases (.pal), seamless 3D-baked & procedural PBR textures (.tex/.ptex ->
  BaseColor/Normal/Height16/ORM), eroded terrains & 16-bit heightmaps (.ter ->
  height16/splat/normal + .glb), procedural game SFX, seamless loops & music
  (.sfx/.kit -> .wav), and Game-UI SVGs (.svg -> transparent RGBA .png). Use
  whenever authoring, editing, rendering, or validating assets with `artisan`.
---

# Dullahan Artisan (`artisan`)

Single static, zero-dependency CLI compiling compact plaintext DSLs and SVGs into game-ready `.glb`/`.gltf` models, PBR texture maps, 16-bit terrain maps, 16-bit PCM `.wav` audio, and anti-aliased RGBA `.png` sprites — with built-in software PBR rendering and audio diagnostics.

**Authoritative syntax**: Always query the binary directly rather than guessing DSL syntax or flags:
- `artisan --help` — full CLI usage and flags
- `artisan spec [pal|mesh|sfx|svg|terrain|tex|ptex]` — exact, compiler-maintained DSL grammar per domain

---

## Pipelines & Capabilities

| Command | Input → Output | Capabilities | QA / Inspection |
| :--- | :--- | :--- | :--- |
| `artisan pal` | `.pal` → `_basecolor`, `_orm`, `_emissive` PNGs | Shared PBR grid atlases, multi-cell `>` gradients (color + PBR channels), `#RRGGBBAA` alpha blend split, HDR `*strength` emissives, reference color picking | `--sheet <png>`, `--ref <png> --grid <g.png> --pick "..." [--render <p.png>]` |
| `artisan mesh` | `.mdl` → `.glb` / `.gltf` | Primitives (`box..rib`, `pri` w/ `hole`, `lat`, `tub`, `lof`, `sweep`, `skin`, `hull`, `ter`), exact BSP `csg`, Surface-Nets `sdf` (`paint`, `k=`), Catmull-Clark `subdiv`/`crease`, face-weighted normals (`wn=`), FFD `lattice`, deformers, macros (`def`/`use`/`--ov`), bound `.tex`/`.ptex`/`.svg` textures + trim `band`s + `uv=box`/`world` + `decal`s, baked vertex AO (`--bake-ao`), QEM `--tris`/`--lod`, `node` hierarchies, `socket`s, `col` colliders, `skel` + 2-bone/FABRIK `ik`, `morph` blend shapes, `anim` + `ev` events | `--render`, `--turn`, `--focus @id`, `--only`/`--hide`, `--mode`, `--wire`, `--bones`, `--sockets`, `--colliders`, `--lattice`, `--morph`, `--paths`, `--anim-sheet`, `--ref --compare`, `--fit-pts`, `--probe-pts` |
| `artisan tex` | `.tex` → `_basecolor`, `_normal`, `_height` (16-bit), `_orm` | Toroidally wrapped 3D-to-2D relief & trim-sheet baker (`mesh`, `stones`), geometry-aware `grain`/`edge`/`cavity`/`moss`, tiled `svg` overlays & height carving | `--preview <qa.png> [--grid]` (`seam_a/n/h < 0.01`) |
| `artisan ptex` | `.ptex` → `_basecolor`, `_normal`, `_height` (16-bit), `_orm` | Standalone periodic procedural PBR graph (`fbm`, `voronoi`, `shape`, `tile_grid`, `splatter`, `blur`, `warp`, `dir_warp`, `slope_blur`, `flood_fill`, `distance`, `quantize`, `height_blend`, `curvature`, `hbao`), `load` external PNG/16-bit heightmaps, photo `grad_map` / `--pick-grad` | `--preview <qa.png> [--grid]`, `--dump b1,b2 [--dump-dir <dir>]`, iterate fast at `--size 512` |
| `artisan terrain` | `.ter` (or `--from-heightmap` PNG) → `_height16`, `_splat`, `_normal` + `.glb` | Macro stamps (`base`, `island`, `peak`, `ridge`, `plateau`, `valley`, `crater`), noise, hydraulic/thermal `erode`, 4-channel `splat`, QEM decimated `.glb` (`--mesh`, `--skirt`, `--col`) | `--preview <diag.png>` (2×2 maps), `--render <3d.png>`, `--turn` |
| `artisan sfx` | `.sfx` / `.kit` → `.wav` | Pipe DSP synthesis (`osc`, `ssaw`, `fm`, `mod`, `plk`, `noi`; `flt`, `drv`, `crush`, `cho`, `dly`, `rev`, `cmp`, `wid`; `bus`), reusable `def`/`use` kits, `pat`/`seq`/`sct`, `loop=1`, deterministic `--var N` | `--plot <diag.png>` (waveform, attack, ±25 ms seam zoom, 6-band balance, spectrogram) |
| `artisan svg` | `.svg` → `.png` | Game-UI SVG subset validator & 4x anti-aliased RGBA rasterizer with GPU edge alpha-bleed (`--bleed 1` default), `--size`/`--scale` | `--preview <qa.png> --grid [--9slice T,R,B,L]` |
| `artisan validate` | `.glb` / `.gltf` / `.wav` / `.svg` | Standalone structural, glTF, SVG, and `--loop` seam validation | stdout `valid=PASS` telemetry |

---

## Visual, Acoustic & Reference Verification Tools

Because `artisan` compiles headlessly, inspect rendered PNGs and CLI telemetry when authoring or iterating:

- **3D diagnostic modes (`--mode`)**:
  - `matcap` — clay studio viewport; exposes smooth-normal pinching, flat-panel ripples, and mirror seams immediately.
  - `orientation` — paints backfaces bright red to catch inverted winding or open shells.
  - `normals` / `silhouette` — world-space normals and crisp silhouette readability.
  - Use `--only @a,@b`, `--hide @a`, and `--focus @id` to isolate interiors or tight joints.
- **Reference-driven 3D matching & PnP camera calibration**:
  1. Render `--ref <ref.png> --compare grid` (add `--crop u0,v0,u1,v1` to zoom tight regions with finer global ticks) to read normalized `0..1` landmark `(u,v)` coords.
  2. Solve and save the camera with `--fit-pts "[label[!]:]x,y,z=u,v; ..." --save-camera <name>` (`x,y,z`, `@part`, or `socket`; suffix `!` on a label makes it a verify-only pin excluded from the solve). Add `--fit-roll` for non-level/tilted photos; pass `--fov N` (`3..120`, e.g. `8`–`15` for telephoto refs) if `PNP WARN` flags weakly constrained FOV/depth.
  3. Compare with `--camera <name> --compare contour|side-by-side|overlay|silhouette|wire` (`contour` draws a 2px magenta outer silhouette + 1px cyan internal creases/seams) and project arbitrary 3D points via `--probe-pts "lbl:x,y,z; ..."` without adding temporary marker geometry.
- **Reference color & gradient sampling**:
  - `artisan pal --ref <png> --grid <g.png>` + `--pick "[label:]u,v[>u2,v2]; ..." [--pick-size 5] [--render <p.png>]` (also supported on `artisan mesh`) samples a 20% luminance-trimmed `N×N` linear RGB average, supports `>` multi-stop gradients, and flags `[mixed]` patches with high `std`.
  - `artisan ptex --pick-grad <img.png> [u0,v0..u1,v1] --stops 8 --sort lum` (or inline `grad_map src from=ref.png line=...`) extracts `.ptex` color ramps from photos.
- **Telemetry targets**:
  - Models / SVGs: `valid=PASS` (zero warnings on SVG).
  - Textures (`.tex` / `.ptex`): `seam_a`, `seam_n`, `seam_h < 0.01`.
  - Audio (`.sfx`): `clip=0`, `dc < 0.02`; for loops, `seam <= 0.03` ideal (`< 0.08` max) with clean continuity in the ±25 ms Loop Seam Zoom panel.

---

## Non-Obvious Compiler Contracts & Gotchas

- **Coordinates & transform order (`.mdl`)**: Right-handed Y-up (`+X` right, `+Y` up, `+Z` front, `Y=0` ground), outward CCW winding. Transform order is `T(pos) * Rz * Ry * Rx * S` — `r=` rotates local geometry around its local origin *before* translating. Centered primitives default to `a=c`, `rib` to `a=b`, and explicit-coordinate primitives (`pri`, `lat`, `tub`, `lof`, `sweep`, `skin`, `hull`, `ter`) to `a=o` (so `a=o` `pri` rotates around 2D `(0,0)` unless centered or wrapped in `grp`).
- **Symmetry, subdivision & Z-fighting (`.mdl`)**: `m=x|y|z|xz` automatically welds symmetry planes before `subdiv`/`sm=1` for seamless centerlines, and auto-mirrors `_L`↔`_R`, `_l`↔`_r`, `.L`↔`.R`, and `Left`↔`Right` on `bone`, rigid `bone=`, and `socket` names. Offset coplanar layered surfaces by `>= 0.015` units along their normal.
- **Palette atlas & material binding (`.pal` / `.mdl`)**: All opaque swatches (matte, metallic, emissive) batch into **1 glTF draw call**; `#RRGGBBAA` with alpha `< FF` splits affected triangles into a 2nd `BLEND` draw call. `>` gradients auto-enable `LINEAR` sampling with `+0.5` texel endpoint inset (zero cross-tile bleed) and project `+Y` by default (`grad=` overrides axis/range/group-wide bounds). External `.tex`, `.ptex`, and `.svg` assets bind directly in `.mdl` via `tex` / `band` / `decal` with normal maps + `TANGENT` export (`uv=box` / `uv=world` for 6-axis unwrapping). Use `--ext-pal <prefix>` to share one external atlas across models instead of embedding.
- **Skinning, IK & morphs (`.mdl`)**: Omit `bone=` for automatic capsule-distance + connectivity-smoothed skinning; set `bone=<name>` on rigid parts (armor, eyes, mechanical limbs). Provide an explicit `pole=` on 2-bone IK limbs (`+Z` forward for knees, `-Z` backward for elbows) to prevent flips. Morph targets evaluate in bind pose *before* skeletal skinning (matching glTF/GPU order).
- **Textures (`.tex` / `.ptex`)**: `.tex` bakes 3D relief (`+Z` toward camera) and supports negative `svg height=` to carve cracks/runes into 16-bit height, normal, and AO. `.ptex` is self-contained (no `.pal`) and can `load` a `.tex` 16-bit `_height.png` for hybrid chipping/wear. On dense high-frequency `.ptex` relief (foliage, gravel), raw `hbao` drops crevices near `0.05` — lift the AO floor with `levels` before multiplying into albedo, or let `_orm.png` carry the occlusion.
- **Audio looping & DSP (`.sfx`)**: `loop=1` runs automatic 2-cycle pre-warming so filters, delays, and reverbs wrap cleanly into cycle 1. Use `cl=1` + `curve=lin` for phase-coherent periodic loops, and `curve=eqp` for uncorrelated noise/ambient beds. Place stateful FX (`rev`, `dly`) on enclosing `pat`/`seq`/`sct`/`bus` tracks rather than inside high-frequency per-hit `def` voices. High-pass the master (`bus | flt hp 30`) when using asymmetric `drv` or `brown` noise to remove sub-25 Hz mud and DC bias.
- **UI vector subset (`.svg`)**: `<text>` is intentionally skipped with a warning — render text in-engine for localization and crisp DPI scaling.

---

## Engine Interop Reference

For Godot 4 / Mixamo / UE5 / Blender Rigify humanoid bone naming tables, Godot / UE5 / Unity physics collider node conventions, and glTF 2.0 export metadata details, see [references/engine-conventions.md](./references/engine-conventions.md).
