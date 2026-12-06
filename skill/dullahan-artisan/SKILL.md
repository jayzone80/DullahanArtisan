---
name: dullahan-artisan
description: >-
  Workflow, compact DSL reference, and craft principles for Dullahan Artisan
  (`artisan`), a headless cross-platform CLI compiler for shared PBR
  color-palette atlases (.pal), low-poly 3D game models (.mdl -> .glb/.gltf
  + PBR turnaround renders), eroded terrains & 16-bit heightmaps/weightmaps
  (.ter -> height16/splat/normal PNGs + QEM-decimated .glb), procedural game
  SFX, seamless loops, and music (.sfx/.kit -> .wav + spectrogram diagnostics),
  and Game-UI SVGs (.svg -> validated transparent RGBA .png + QA previews).
  Use whenever authoring, editing, or validating 3D models, terrains, PBR
  palettes, procedural audio, or 2D game UI SVG assets.
---

# Dullahan Artisan (`artisan`) — Headless 3D PBR, Eroded Terrain, Procedural Audio & Game-UI SVG Tooling

`artisan` is a single static, zero-dependency native executable (Linux, macOS, Windows) that compiles compact line-oriented plaintext source files into game-ready `.glb`/`.gltf` models, eroded 16-bit terrain heightmaps/weightmaps & decimated terrain meshes, shared 3-map PBR texture atlases, 16-bit PCM `.wav` audio, and anti-aliased RGBA `.png` UI sprites from `.svg`, with built-in visual and acoustic verification.

Run `artisan spec [pal|mesh|sfx|svg|terrain]` at any time to print the authoritative grammar directly from the executable.

---

## Commands

| Task | Command |
| :--- | :--- |
| Build 3 PBR atlases (+ swatch sheet) | `artisan pal <file.pal> [-o <prefix>] [--sheet <png>]` |
| Build 3D model + validate + render | `artisan mesh <file.mdl> [-p <pal>] [-o <out.glb\|.gltf>] [--ext-pal <prefix>] [--ov old:new] [--bake-ao] [--tris N] [--lod 0.5,0.25] [--render <hero.png>] [--turn <turn.png>] [--focus <id>] [--bones] [--sockets] [--anim <name> --paths <p.png> --anim-sheet <s.png> --frames 8]` |
| Build eroded terrain maps + `.glb` | `artisan terrain <file.ter> [-p <pal>] [-o <prefix>] [--preview <diag.png>] [--mesh <out.glb>] [--render <3d.png>] [--grid N] [--tris N] [--skirt 0\|1] [--col <node>]` |
| Heightmap + weightmap PNG → `.glb` | `artisan terrain --from-heightmap <h.png> [--weightmap <w.png>] [-p <pal>] [--world W,H,D] [--grid N] [--tris N] --mesh <out.glb>` |
| Build audio + validate + plot | `artisan sfx <file.sfx> [-k <kit>] [-o <out.wav>] [--var N] [--plot <diag.png>] [--size WxH] [--seed S]` |
| Validate & render UI SVG → PNG | `artisan svg <file.svg> [-o <out.png>] [--preview <qa.png>] [--size WxH] [--scale S] [--bg #hex\|checker] [--9slice T,R,B,L] [--grid] [--hud 0\|1] [--bleed 0\|1]` |
| Standalone validation | `artisan validate <file.glb\|.gltf\|.wav\|.svg> [--loop]` |
| Print full grammar | `artisan spec [pal\|mesh\|sfx\|svg\|terrain]` |

Useful mesh render flags: `--size WxH`, `--yaw D`, `--pitch D`, `--fill 0.1..0.96`, `--fov D`, `--ortho`, `--wire`, `--colliders`, `--bones`, `--sockets`, `--hud 0|1`, `--bg #RRGGBB`.

---

## Closed-Loop Authoring Workflow

Adapt visual style, acoustic character, and geometric/sonic detail freely to the user's request—do not impose any default genre or fixed complexity tier. For concise, genre-neutral craft guidelines (value ramps, primitive choice, rigging/bone naming conventions, acoustic layering, and mixing hygiene), consult [references/modeling-principles.md](./references/modeling-principles.md), [references/rigging-conventions.md](./references/rigging-conventions.md), and [references/sound-principles.md](./references/sound-principles.md).

### 1. Shared PBR Palette (`.pal`)
- Line 1 sets grid layout and tile resolution: `grid <C>x<R>@<tilePx> [bg=#RRGGBB] [emit_strength=1]` (e.g. `grid 8x8@16`).
- Each subsequent line assigns a tile: `<name> <#hex[>#hex...]> [rough] [metal] [emissive[*strength]|-] [ao] [es=1] [span=N|WxH] [dir=h|v] [at=c,r]`.
- **Multi-Cell Palette Gradients**: Use `>` stops (`#c0>#c1[>#c2...]`, plus optional `>` ramps in roughness/metallic/emissive/AO) with `span=2` / `span=3` / `span=WxH` (`dir=h|v`) to pack smooth stylized gradients into the shared atlas. Palettes containing gradients automatically use smooth `LINEAR` (`9729`, no mipmaps, `CLAMP_TO_EDGE`) glTF sampling with `+0.5` texel endpoint inset so gradients interpolate cleanly with zero cross-tile bleed while keeping flat swatches exact and preserving the 1-draw-call atlas.
- `#RRGGBBAA` with alpha `< FF` automatically routes affected triangles into an optional 2nd `BLEND` draw call while keeping all opaque surfaces (matte, metallic, emissive) batched in **1 draw call**.
- **HDR Emissive Strength**: Append `*<strength>` to any emissive swatch (e.g. `#ff3a0a*4.5`) or pass `es=<val>` / `emit_strength=<val>` (per-swatch or on the `grid` header) for engine HDR bloom. glTF export automatically emits `KHR_materials_emissive_strength` using the palette's maximum strength and linear-scales `_emissive.png` texels by `swatch_strength / max_strength`, preserving the single-draw-call guarantee.
- Outputs `<prefix>_basecolor.png`, `<prefix>_orm.png` (`R=AO, G=Roughness, B=Metallic`), and `<prefix>_emissive.png`. Use `--ext-pal <prefix>` when multiple models should share one external material set in-engine, or omit it to embed atlases directly inside `.glb`/`.gltf`.

### 2. 3D Models (`.mdl`)
- **Coordinate space**: Right-handed Y-up (`+X` right, `+Y` up, `+Z` front, `Y=0` ground), outward CCW winding.
- **Structure**: Reference palette via `pal <rel.pal>` and import shared part kits via `use <rel.mdl>` (or `inc <rel.mdl>`). Define `$var = expr` dimensions at the top to prevent placement drift. Tag key sub-parts with `@id` for targeted edits and `--focus <id>` inspection renders. Factor repeating assemblies into **parameterized macros** `def <name> [p1=def1 p2 ...] ... end` (local `$var = expr` assignments inside `def` evaluate lazily in the macro's scoped env per `use` call) and stamp via `use <name> [x,y,z] [p1=val ...] [ov=old:new] [m=x|y|z|xz] [rep=] [rad=] [crep=]` (scoped `$param` expressions & swatch/material substitution), or generate colorways at build time with CLI `--ov old:new`. Put animated sub-parts in nestable `node <name> [x,y,z] [r=...] [s=...] ... end` (exported as hierarchical glTF child nodes with local pivots!), animate them with `anim <name> [dur=S] [fps=24] [loop=0|1] ... end` (`key <sec|Nf> <node> [p=] [r=] [s=] [i=step|lin|ease|easein|easeout|cubic]` + `ev <sec|Nf> <event> [data]` exported to glTF `animation.extras.events`; inspect with `--paths` 4-view motion paths & `--anim-sheet` thumbnail strip), place mesh-less attachment transforms with `socket <name> [x,y,z] [r=rx,ry,rz] [bone=<name>] [m=x|y|z|xz]` (valid at root, inside `grp`/`use`, inside `node`, or inside `skel`, inheriting enclosing group transforms & exporting exact glTF quaternions with auto `_L`↔`_R` mirroring; inspect with `--sockets` or `--bones`), and put simplified physics colliders in `col <node_name> ... end` (inspect fit with `--colliders`).
- **Primitives & Sculpting**: `box` (`t=`, `o=`, `bev=`), `cyl` (`rt=0` for cone, `cap=0` for open ring, `bev=`), `cap`, `wdg`, `pyr`, `ico` (`sub=`, watertight `jit=`, `mats=`), `tor`, `pri` (extrudes a 2D XY polygon symmetrically over `z=[-depth/2..+depth/2]` with `bev=` & multi-segment `bseg=1..4`, `curve=catmull|chaikin|bezier`, `sub=4`, optional `hole=` or `pri ... \n hole [mat] <pts> \n end` block for interior or open-edge cutouts; default `a=o` preserves exact polygon X,Y; use `a=b` to ground lowest Y to 0 while keeping symmetric Z), `lat` (Y-axis revolve + `curve=`), `tub` (3D polyline/spline sweep + `curve=`), `lof` (elliptical spine sweep with per-section colors + `curve=`), `sweep` (arbitrary 2D `prof=` swept along a 3D `path=` with Bishop frames, per-station scale/twist & `curve=`), `skin ... end` (multi-station loft across arbitrary `ring [z=|y=|x=] <pts>` profiles with per-strip `band <i0..i1> <mat>` overrides, `m=x` half-profile symmetry, and optional longitudinal `curve=`), `hull ... end` (watertight 3D convex hull around nested primitives and/or `pt`/`pts`, with optional `bev=` and usable inside `col`), `ter` (noisy/mounded heightfield with `thk=`), `tri` (`ds=1` for double-sided foliage), `quad` (`p0 p1 p2 p3` with exact per-vertex UVs), `rib` (curved tapered double-sided blade/ribbon `w0,w1,h[,curve]`). Prefix `!` on any curve control point to pin a sharp corner.
- **PBR Texture Sets, Trim Sheets, Box UV Unwrap & SVG Decals**: Bind baked `.tex` recipes, `.svg` vector graphics, or pre-baked PNG sets directly inside `.mdl` via `tex <name> <path.tex|path.svg|png_prefix> [tile=2,2] [res=512] [emit=0] [alpha=opaque|blend|mask] [ds=0|1]` and declare named horizontal trim strips via `band <name> <tex> <v0..v1|u0,v0,u1,v1>`. Use `<tex>` or `<band>` directly as `<mat>` on `box`, `cyl`, `quad`, `csg`, `hull`, `skin`, or `grp` blocks (with optional `uv=`, `uvs=`, `uvo=`, `uvr=`) for normal-mapped software PBR rendering and glTF 2.0 `normalTexture` + `TANGENT` export! Add **`uv=box[:scale]`** (or **`boxuv=<scale>`** / `uv=world[:scale]` / `uv=local[:scale]`) on primitives, `grp`, `csg`, `hull`, or `skin` blocks for Blender-style 6-axis cube/box UV unwrapping — world-space mode aligns tileable brick/stone/wood textures seamlessly across adjacent walls, corners, pilasters, and CSG cutouts. For palette gradient swatches, meshes auto-project bottom-to-top (`+Y`) by default; add **`grad=[-]x|y|z|r[:t0..t1]`** (or `grad=none`) on primitives or `grp`/`use` blocks to control axis, radial falloff, UV-island range slicing, or continuous group-wide gradients across multi-part assemblies. For 1-line vector signage, logos, emblems, or curved panels, use `decal [@id] <path.svg> <x,y,z> <w,h> [res=256] [emit=0] [alpha=blend|mask|opaque] [ds=0|1] [bend=...] [r=...]` (alias: `svg`), which rasterizes the `.svg` directly onto a clamped quad with optional HDR `KHR_materials_emissive_strength`.
- **Baked Vertex AO & QEM Auto-LODs**: Pass `--bake-ao` (or declare `ao [strength=0.68] [radius=0] [samples=24]` in `.mdl`) to trace BVH-accelerated hemisphere crevice occlusion into glTF `COLOR_0` (zero extra draw calls or texture memory, previewed directly in `--render`/`--turn`). Pass `--tris N` to QEM-decimate in-place or `--lod 0.5,0.25` (ratios or target triangle counts) to export seam- and crease-preserving `<stem>_lod1.glb`, `<stem>_lod2.glb` chains automatically.
- **Metaballs & Booleans**:
  - `sdf [@id] [res=28] [sm=1] ... end` (alias `meta`): Surface-Nets organic sculpting (`sph`, `ell`, point-to-point tapered `cap <x0,y0,z0> <x1,y1,z1> <r0[,r1]>`, `box`, `cyl`, `tor`) with smooth blending (`k=`), `sub`/`int`, mirroring (`m=x`), and geometry-preserving `paint` volumes for organic markings.
  - `csg [@id] [simplify=1] [weld=1e-4] ... end`: exact BSP mesh booleans (`add`/`sub`/`int` on any primitive, `use`, or `grp`) for crisp hard-surface cutouts where carved interior faces automatically inherit the cutter's palette swatch, followed by automatic coplanar face merging and clean re-triangulation (set `simplify=0` to disable or `weld=<eps>` to tune vertex welding).
- **Rigging, Skinning & IK**: Define skeletons in `skel ... end` (`bone <name> <parent|-> <head> <tail> [r=] [falloff=] [m=x]`, auto-mirroring `_L`↔`_R` / `Left`↔`Right`). Omit `bone=` for automatic capsule-distance + connectivity-smoothed skinning, or pass `bone=<name>` on parts for rigid binding (`m=x` auto-swaps L/R bones). Animate bones with `key` (`p=`, `dp=`, `r=`, `s=`) or compile-time **2-bone analytical & FABRIK N-bone IK** (`ik <sec|Nf> <effector> p=x,y,z [pole=...] [chain=2] [tip=0|1]`) baked to native glTF FK quaternion tracks. Inspect rigs with `--bones` (4-view X-ray bone overlay), `--paths`, and `--anim-sheet`. See [references/rigging-conventions.md](./references/rigging-conventions.md) for Godot/Mixamo/UE5/Rigify naming tables.
- **Blend Shapes / Morph Targets**: Define named deformations in `morph <name> [w=0] ... end` using `scale`, `move`, `pull`, `rot`, and `inflate` (scoped to `@part` tags and/or smooth spherical falloff `at=`/`r=`, with `m=x` symmetry). Exported as native glTF 2.0 `targets` (`POSITION` + `NORMAL` deltas) + `mesh.extras.targetNames`, animated via `mw <sec|Nf> <morph> <weight> [i=...]` inside `anim`, and previewed statically with `--morph name:weight`.
- **Anchors, Subdivision & Deformers**: Centered primitives (`box`, `cyl`, `cap`, `wdg`, `pyr`, `ico`, `tor`) default to `a=c`; `rib` defaults to `a=b`; explicit-coordinate primitives (`pri`, `lat`, `tub`, `lof`, `sweep`, `skin`, `hull`, `ter`) default to `a=o`. Use `a=b` to ground upright parts on `Y`. Add `sm=1` for crease-aware smooth normals, **`wn=1`** (or `wn=2..12` / `sm=w`) for **Face-Weighted Normals** (keeps large flat panels dead-flat while making 1-segment `bev=` chamfers gleam with smooth specular edge highlights!), **`subdiv=1..3`** with optional **`crease=mat|<deg>`** for Catmull-Clark subdivision surfaces (automatically mirrors & welds `m=x|y|z|xz` symmetry planes before `subdiv`/`sm=1` for seamless centerlines, smooths gently curving seams while pinning sharp $\le 120^\circ$ patch corners, and honors explicit `!u:v` pins on `skin` rings), `bev=`/`bseg=` for chamfers/fillets, `shear=amt:along:toward`, `taper=s|s0,s1:along`, `bend=`/`twist=` for curved forms, and `crep=N:p0,p1,...[:align=0|1]` for evenly spaced curve instancing.
- **Technical Visual QA** (inspect `--render` and `--turn` PNGs):
  - Check all four turnaround angles for silhouette, proportions, and alignment against the ground grid and RGB axis triad.
  - Backface culling is always enabled: any dark hole or missing surface indicates an open single-sided shell or inverted face.
  - Offset overlapping coplanar surfaces by at least `0.015` units along the surface normal to prevent Z-fighting.
  - Confirm `valid=PASS` in CLI telemetry.

### 3. Procedural Audio & Music (`.sfx` / `.kit`)
- **Header**: `sfx <name> [dur=S | bpm=B bars=N bpb=4] [sr=44100] [ch=2] [loop=0|1] [xfade=S] [curve=lin|eqp] [norm=-1] [seed=S]`.
- **Generators & Signal Flow**: Compose leaf generators (`osc` with `ph=0..1`, `ssaw`, `fm` with `ph=0..1`, `mod`, `plk`, `noi`) and reusable `def` voices (local or via `use <kit>`) with `ref`, `grp`, `pat` (step grid), `seq` (notes/chords in beats), and `sct` (seeded scatter). `penv=` and `cenv=` accept both `start>end:dur[:exp|lin|log|sm]` and piecewise `t0:v0,t1:v1,...[:curve]` points (Hz or note names). Chain stereo FX left-to-right with `|` (`flt`, `drv`, `crush`, `cho`, `dly`, `rev`, `cmp`, `wid`) and master processing via `bus | ...`.
- **Looping & Variations**:
  - Set `loop=1` for automatic 2-cycle pre-warming (filters, delays, and reverbs wrap smoothly into cycle 1).
  - Use `cl=1` on periodic oscillators/LFOs and `curve=lin` for phase-coherent loops; use `curve=eqp` for uncorrelated noise/ambient beds.
  - Prefer placing shared `rev`/`dly` on enclosing `pat`/`seq`/`bus` tracks rather than inside high-frequency per-hit voice `def`s.
  - Use `--var N` on one-shots to emit deterministic `_01.._NN` variations.
  - **Fake Speech / Dialogue Voices**: Build expressive formant-filtered vowel voice banks (`def` voices in `.kit` using `osc saw/pls` + parallel `flt bp` formants + `penv` inflection) for text-driven dialogue blips or `seq` gibberish barks; see [references/sound-principles.md](./references/sound-principles.md).
- **Technical Audio QA** (check stdout telemetry + `--plot` PNG):
  - `clip=0`, `dc < 0.02`, clean spectral balance without unintended sub-30 Hz rumble (high-pass master bus).
  - For loops: confirm `seam <= 0.03` (ideal) / `< 0.08` (max) and inspect the ±25 ms Loop Seam Zoom panel for smooth continuity.

### 4. 2D Game UI & Vector Icons (`.svg`)
- **Supported Game-UI subset**: `<svg viewBox="x y w h">`, `<rect rx ry>`, `<circle>`, `<ellipse>`, `<line>`, `<polyline>`, `<polygon>`, `<path d="M L H V C S Q T A Z">`, `<g>`, `<defs>`, `<use href="#id">`, `<clipPath>`, `<linearGradient>`, `<radialGradient>`, `<filter>` (`<feGaussianBlur>` + `<feMerge>`, `<feDropShadow>`), full 2D `transform`, inline `style`, and stroke caps/joins/dashes.
- **No baked `<text>`**: render UI text in the game engine for clean localization and DPI scaling (`<text>` emits a warning and is skipped).
- **Engine-ready PNG export**: `-o out.png` renders 4-subscanline anti-aliased RGBA with GPU transparent edge alpha-bleed (`--bleed 1` default) so bilinear filtering never creates dark fringes. Use `--scale 2` or `--size WxH` for HiDPI/target resolutions.
- **Visual SVG QA**: always inspect `--preview qa.png --grid` (and `--9slice T,R,B,L` for scalable UI panels) to catch clipped strokes at `viewBox` edges, misaligned icons, or broken `url(#id)` refs, and confirm `valid=PASS` with zero warnings.

### 5. Eroded Landscapes & Heightmaps (`.ter` / PNG → Maps + `.glb`)
- **Macro design + geology**: define `terrain <name> size=256 world=W,H,D seed=S sea=0..1` and `pal <rel.pal>`, lay out macro forms (`island`, `ridge`, `peak`, `plateau`, `valley`, `crater`, or crude grayscale sketch via `base <sketch.png>`), overlay `noise <fbm|ridge|billow|warp>` (`mask=high|low|slope`), run `erode drops=50000 thermal=10`, and author 4-channel `splat <r|g|b|a> <mat> h=.. slope=.. flow=..` rules.
- **Engine maps & low-poly `.glb`**: `-o <prefix>` exports 16-bit lossless `_height16.png`, RGBA `_splat.png`, and RGB `_normal.png`. Add `--mesh out.glb --grid 64 --tris 3000 [--skirt 1] [--col terrain-colonly]` for a QEM curvature-preserving low-poly `.glb` chunk (or convert external heightmaps via `--from-heightmap h.png [--weightmap w.png]`).
- **Visual Terrain QA**: inspect both `--preview diag.png` (2×2 hillshade, elevation heatmap, hydraulic flow/erosion, biome splatmap) and `--render 3d.png` to verify buildable plateaus, coastline water level, and biome transitions.

### 6. Seamless PBR Textures & Trim Sheets (`.tex` → Albedo + Normal + Height16 + ORM)
- **3D-to-2D Relief Baking**: Define `tex <name> size=1024 tile=2,2 depth=.20 wrap=xy|x|y|none normal=gl|dx` and `pal <rel.pal>`. Author 3D sculpted relief directly inside `mesh ... end` (or `mesh <rel.mdl>`, with `+Z` protruding toward camera) and/or procedural beveled masonry via `stones rows=.. cols=.. mats=.. mortar=.. gap=.. bev=.. h=.. tilt=.. [y=y0..y1]`. Geometry crossing wrapped boundaries automatically wraps toroidally (`wrap=xy` for walls/floors, `wrap=x` for horizontal architectural trim sheets) for mathematically guaranteed seamless tiling.
- **Geometry-Aware Detail & SVG Overlays**: Stack periodic post-bake passes driven by baked 3D height, Horizon-Based AO, curvature, and normals: `grain` (stone micro-detail), `edge` (convex bevel wear & chipping), `cavity` (mortar/crevice darkening), `moss`/`snow` (cavity + upward-ledge affinity), and seamless tiled `svg <rel.svg> [blend=] [mask=all|cavity|edge|up|high|low] [height=] [blur=] [ao=]` — negative `height=` carves vector cracks, runes, or bas-relief carvings directly into the 16-bit heightmap, normal map, and baked AO!
- **Engine Maps & Visual Tiling QA**: `-o <prefix>` exports `_basecolor.png`, `_normal.png` (OpenGL `+Y` default, `--dx` for Unreal `-Y`), 16-bit `_height.png`, and `_orm.png` (`R=HBAO, G=Roughness, B=Metallic`). Always inspect `--preview qa.png --grid` (2×2 tiled PBR w/ seam crosshairs, 3D PBR sphere or trim pillar, normal map, height|AO split) and confirm `seam_a/n/h < 0.01`.
