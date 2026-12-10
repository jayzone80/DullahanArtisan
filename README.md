# Dullahan Artisan (`artisan`)

> **A headless, single-binary (~2.8 MB) game-asset compiler written in zero-dependency Rust — built for LLMs to author 3D PBR models, rigs & animations, seamless baked & procedural PBR textures, eroded terrains, procedural SFX/music, and 2D Game-UI SVGs directly from plaintext DSLs, with built-in visual & acoustic QA and no MCP servers required.**

Dullahan Artisan replaces fragile GUI and MCP round-trips with compact, line-oriented plaintext DSLs (`.pal`, `.mdl`, `.tex`, `.ptex`, `.ter`, `.sfx`, `.kit`, `.svg`) that compile straight into validated, engine-ready **`.glb`/`.gltf`**, **PBR texture sets**, **16-bit heightmaps & biome weightmaps**, **16-bit PCM `.wav`**, and **alpha-bled `.png`** UI sprites — complete with software PBR rendering, rig/animation/socket overlays, terrain & texture diagnostics, audio spectrograms, and SVG visual QA previews.

---

## Playable Three.js Demo — Natsuyama Line (`なつやま鉄道`)

> **[▶ Play Live in Browser](https://jayzone80.github.io/DullahanArtisan/demo/)** *(GitHub Pages)* · **Source & Reproducible Asset Build:** [`docs/demo/`](docs/demo/)

Pump a fixed-gear railway handcar along a **winding Japanese countryside loop** through sunlit wildflower meadows, weathered red brick embankments, a curved mossy stone viaduct spanning a turquoise mountain river, a hillside vermilion torii shrine with an articulated head-tracking red fox, and an animated rural railroad crossing. Pass **Natsuyama Station** (`なつやま`) to be greeted by the waving 16-bone IK Clockwork Automaton, ring the brass bell (`Space`), switch cameras (`C` — Chase, Rider POV, Scenic, Orbit), and explore the live **Artisan Feature Inspector (`Tab`)** and **Graphics & Post-FX panel (`G` — AgX tone mapping, depth-buffer SSAO + SSGI bounce light, optical bokeh DOF, and Low/Medium/High laptop presets)**.

**100% of the 3D models, PBR textures, heightmap, botanical SVG foliage/wildflowers, UI decals, warm felt piano soundtrack, spatial 3D cicadas, and foley SFX (~18 MB total) are compiled directly by `artisan`** from plaintext DSLs via [`docs/demo/build_assets.sh`](docs/demo/build_assets.sh):
- **3D & Rigging (`.mdl` → `.glb`):** Articulated handcar (`pump_lever`, `pump_crank`, `pump_rod`, 4 spoked wheels, swinging `brass_bell`, camera `socket`s), curved CSG mossy viaduct arches & end abutments, world-space Box-UV red brick walls, Natsuyama Station with SVG `decal` signage, waving 16-bone IK + morph-target Clockwork Automaton, and a node-rigged SDF red fox that turns its head as you pass.
- **Textures, Terrain & Foliage (`.ptex` + `.tex` + `.ter` + `.svg`):** Seamless 512 px procedural grass, crushed rail ballast, and stratified granite cliff PBR maps (`.ptex`); 16-bit eroded mountain heightmap; SVG alpha-cutout leaf branches with spherical-normal foliage shading; and a landscape-driven GPU toroidal meadow (~69k wind-swept curved grass blades + 4-species SVG wildflower drifts).
- **Procedural Audio (`.sfx` + `.kit` → `.wav`):** Solo felt concert piano ballad, 5 HRTF 3D spatialized summer cicada groves, river & breeze ambience, rhythmic crossing chime, formant-synthesized robot greeting, fox yip, rail clacks, and pump creaks.

| Natsuyama Station, Red Brick Wall & Waving Automaton | Curved Mossy Stone Viaduct, River Gorge & Distant Peaks |
| :---: | :---: |
| ![Natsuyama Line Station](docs/showcase/demo_station.png) | ![Natsuyama Line Curved Stone Viaduct](docs/showcase/demo_viaduct.png) |

Run locally (zero bundler required):
```sh
python3 -m http.server 8765 --directory docs/demo
# Open http://localhost:8765/
```

---

## Showcase (100% Compiled from Plaintext DSL)

### 3D Game Assets (`.mdl` → `.glb` / `.gltf`)
Every showcase pack below compiles from plaintext `.mdl` + `.pal` into validated glTF 2.0 / GLB with outward-normal verification (five packs share [`examples/palette.pal`](examples/palette.pal), while the Cyberpunk Street Diorama uses its own HDR-emissive [`examples/cyberpunk_palette.pal`](examples/cyberpunk_palette.pal)):

| Off-Road 4×4 Vehicle (2 draws, translucent interior) | Red Fox on Carved Stones (1 draw, SDF metaballs + BSP CSG) |
| :---: | :---: |
| ![Off-Road 4x4](docs/showcase/offroad_4x4.png) | ![Red Fox on Carved Stones](docs/showcase/fox_on_stones.png) |
| [`offroad_4x4.mdl`](examples/models/offroad_4x4.mdl) | [`fox_on_stones.mdl`](examples/models/fox_on_stones.mdl) |

| Machinist's Workbench & Tools (`wn=1` bevels, CSG, 2 child nodes) | Cyberpunk Street Diorama (HDR neon, SVG decals, baked AO, `skin`, `sweep`, `subdiv`, `hull`) |
| :---: | :---: |
| ![Machinist Workbench and Tools](docs/showcase/workbench_tools.png) | ![Cyberpunk Street Diorama](docs/showcase/cyberpunk_street.png) |
| [`workbench_tools.mdl`](examples/models/workbench_tools.mdl) | [`cyberpunk_street.mdl`](examples/models/cyberpunk_street.mdl) + [`cyberpunk_palette.pal`](examples/cyberpunk_palette.pal) |

| Modular Dungeon Kit (6 snap tiles, 1 draw call) | Weapon & Pickup Props (1 draw call) |
| :---: | :---: |
| ![Modular Dungeon Kit](docs/showcase/modular_dungeon_kit.png) | ![Shotgun and Medkit Props](docs/showcase/props_shotgun_medkit.png) |
| [`modular_dungeon_kit.mdl`](examples/models/modular_dungeon_kit.mdl) | [`props_shotgun_medkit.mdl`](examples/models/props_shotgun_medkit.mdl) |

### 3D FFD Lattice Sculpting & Reference-Driven Modeling QA
Sculpt straight, modular assemblies into organic curves using 3D clamped cubic B-spline `lattice` cages (inspectable via `--lattice`), and match concept-art proportions directly inside the compiler with `--ref`, `--compare side-by-side|silhouette|contour|wire|grid|overlay`, 2D–3D landmark camera PnP (`--fit-pts`, with `--fit-roll` for tilted photos), saved `--camera` presets, `--only`/`--hide` filters, and `--mode matcap|orientation|normals|silhouette`:

| Arched Stone Bridge (Authored Flat → `5×3×3` B-Spline `lattice` + Box-UV Mossy Stone) | Deformed FFD Lattice Cage Overlay (`--lattice`) |
| :---: | :---: |
| ![Arched Stone Bridge](docs/showcase/stone_bridge_shaded.png) | ![Arched Stone Bridge Lattice Cage](docs/showcase/stone_bridge_lattice.png) |
| [`stone_arch_bridge.mdl`](examples/models/stone_arch_bridge.mdl) + [`stylized_garden_palette.pal`](examples/stylized_garden_palette.pal) | Golden control-point cage visualizes the exact B-spline arch & approach flare |

| Reference vs. Compiled 3D Dropship (`--ref` + `--compare side-by-side`) |
| :---: |
| ![Sci-Fi Dropship Reference Comparison](docs/showcase/scifi_dropship_compare.png) |
| [`scifi_dropship.mdl`](examples/models/scifi_dropship.mdl) + [`scifi_dropship_palette.pal`](examples/scifi_dropship_palette.pal) + [`scifi_dropship_ref.png`](examples/models/scifi_dropship_ref.png) |

| Contour Feature-Edge Overlay (`--compare contour --camera hero_ref`) | Clay Surface Inspection (`--mode matcap --camera hero_ref`) |
| :---: | :---: |
| ![Sci-Fi Dropship Contour Match](docs/showcase/scifi_dropship_contour.png) | ![Sci-Fi Dropship Matcap](docs/showcase/scifi_dropship_matcap.png) |
| 2px magenta silhouette + 1px cyan creases/seams verify outer & internal landmarks | Clay matcap verifies crisp bevels, hard-surface facets & mirror symmetry |

### Skeletal Rigging, IK, Keyframe Animation & Blend Shapes (`.mdl` → animated `.glb`)
Author full humanoid or mechanical rigs with automatic smooth + rigid skinning, compile-time 2-bone analytical & FABRIK IK, glTF 2.0 morph targets, and animation frame events — verified with X-ray rig overlays, 4-view motion arcs, and filmstrips:

| Clockwork Automaton (16 Bones, `wn=1` Armor, 3 Morphs) | 4-View X-Ray Skeleton Overlay (`--bones`) |
| :---: | :---: |
| ![Clockwork Automaton](docs/showcase/clockwork_automaton.png) | ![Clockwork Automaton Rig Overlay](docs/showcase/clockwork_automaton_rig.png) |
| [`clockwork_automaton.mdl`](examples/models/clockwork_automaton.mdl) | Gold = Spine, Cyan = Left, Coral = Right |

| 2-Bone IK Walk Cycle + Footstep Events (`--anim-sheet`) | IK Wave + `happy`/`blink`/`breathe` Blend Shapes |
| :---: | :---: |
| ![Clockwork Automaton Walk Cycle](docs/showcase/clockwork_automaton_walk.png) | ![Clockwork Automaton Wave and Morphs](docs/showcase/clockwork_automaton_wave.png) |
| `anim walk` (2-bone IK legs & arms + `ev sfx:footstep_*`) | `anim wave` (IK arm wave + `mw` blend shapes + `ev`) |

### Seamless 1K PBR Textures & Architectural Trim Sheets (`.tex` + `.svg` → Albedo + Normal + Height16 + ORM)
Sculpt toroidally wrapped 3D reliefs and procedural masonry, bake 2×2 SSAA PBR texture maps, and layer procedural weathering + carved `.svg` overlays directly into normal, height, and HBAO maps:

| 1K Mossy Stone Wall (`wrap=xy`, `seam=0.000`, 3D PBR Sphere) | 1K Matching Stone Trim Sheet (`wrap=x`, Carved SVG Frieze, 3D Pillar) |
| :---: | :---: |
| ![Mossy Stone Wall PBR QA](docs/showcase/mossy_stone_wall_qa.png) | ![Medieval Stone Trim Sheet PBR QA](docs/showcase/medieval_stone_trim_qa.png) |
| [`mossy_stone_wall.tex`](examples/textures/mossy_stone_wall.tex) + [cracks](examples/textures/wall_cracks_chips.svg) / [moss](examples/textures/wall_moss_tufts.svg) | [`medieval_stone_trim.tex`](examples/textures/medieval_stone_trim.tex) + [carved frieze](examples/textures/trim_carvings.svg) |

Bind `.tex` recipes or baked PNG sets directly inside `.mdl` (`tex`, `band`, `quad`, and Blender-style **`uv=box[:scale]`** world-space box UV unwrapping) alongside **multi-cell `.pal` gradient swatches** (`#c0>#c1>#c2 span=2|3` + `grad=y[:t0..t1]`) and baked per-vertex AO (`COLOR_0`):

| Stylized Courtyard Diorama (2 draws — Multi-Cell Gradient Trees/Rocks + Box-UV PBR Brick Wall & CSG Arch + Baked AO) | Dungeon Wall Bay & Gothic Pillar (3 draws — Trim Sheets + Normal Maps + Baked AO) |
| :---: | :---: |
| ![Stylized Courtyard Diorama](docs/showcase/stylized_courtyard.png) | ![Dungeon Wall Bay and Gothic Pillar](docs/showcase/dungeon_bay_trim.png) |
| [`stylized_courtyard.mdl`](examples/models/stylized_courtyard.mdl) + [`stylized_garden_palette.pal`](examples/stylized_garden_palette.pal) + [`stylized_brick_wall.tex`](examples/textures/stylized_brick_wall.tex) | [`dungeon_bay_trim.mdl`](examples/models/dungeon_bay_trim.mdl) (`tex` + `band` + `quad` + baked `COLOR_0` AO) |

### Procedural PBR Texture Graphs (`.ptex` → Albedo + Normal + Height16 + ORM)
Author Substance-style seamless procedural materials as a clean plaintext buffer DAG (`fbm`, `voronoi`, `splatter`, `tile_grid`, `slope_blur`, `warp`, `dir_warp`, periodic `flood_fill`, exact `distance`, `height_blend`, `curvature`, `hbao`, `grad_map`), import external 8/16-bit PNG heightmaps (`load`), or extract color ramps straight from reference photos (`grad_map from=` / `--pick-grad`):

| 1K Crushed Rail Ballast (Voronoi + `slope_blur` + `flood_fill` + `height_blend`) | 1K Sunlit Meadow Grass (3-Layer `splatter` Blades + Wind `warp` + HBAO) | 1K Stratified Mossy Granite Cliff (Quantized Strata + `dir_warp` + `slope_blur` + Moss) |
| :---: | :---: | :---: |
| ![Crushed Rail Ballast PBR QA](docs/showcase/rail_ballast_qa.png) | ![Sunlit Meadow Grass PBR QA](docs/showcase/meadow_grass_qa.png) | ![Stratified Mossy Granite Cliff PBR QA](docs/showcase/granite_cliff_qa.png) |
| [`rail_ballast.ptex`](examples/textures/rail_ballast.ptex) | [`meadow_grass.ptex`](examples/textures/meadow_grass.ptex) | [`granite_cliff.ptex`](examples/textures/granite_cliff.ptex) |

### Eroded Landscapes & Terrain (`.ter` → 16-bit Heightmap + Weightmap + Low-Poly `.glb`)
Macro layout stamps or external sketch PNGs, multi-octave/warped noise, 65k-droplet hydraulic & thermal erosion, 4-channel biome weightmaps, 16-bit lossless heightmaps, and QEM curvature-preserving low-poly `.glb` chunks:

| Low-Poly QEM-Decimated Diorama (`.glb`, 2 draws w/ water) | 2×2 Terrain Diagnostics (Hillshade, Heatmap, Flow, Splats) |
| :---: | :---: |
| ![Highland Cove 3D Terrain](docs/showcase/highland_cove_3d.png) | ![Highland Cove Diagnostics](docs/showcase/highland_cove_diag.png) |
| [`highland_cove.ter`](examples/terrain/highland_cove.ter) | [`highland_cove.ter`](examples/terrain/highland_cove.ter) |

### Procedural Audio, Seamless Loops & Music (`.sfx` / `.kit` → `.wav`)
Pure-DSP synthesis, stereo FX chains, step grids & musical sequences, 2-cycle pre-warmed seamless loops, and `--var N` foley variations with spectrogram & loop-seam verification:

| Living Stereo Woodland Ambience (8s seamless loop, `seam=0.010`) | 4-Bar Multi-Track Musical Loop (116 BPM, `seam=0.005`) |
| :---: | :---: |
| ![Woodland Ambience Diagnostics](docs/showcase/woodland_ambience_diag.png) | ![Arcade Anthem Loop Diagnostics](docs/showcase/arcade_anthem_loop_diag.png) |
| [`woodland_ambience.sfx`](examples/audio/woodland_ambience.sfx) | [`arcade_anthem_loop.sfx`](examples/audio/arcade_anthem_loop.sfx) |

<details>
<summary><b>▶ Listen: Living Stereo Woodland Ambience</b> (2 seamless 8s loops)</summary>

https://github.com/user-attachments/assets/bf12b342-ffc5-4ce0-be2c-579f207f7ba0

</details>

<details>
<summary><b>▶ Listen: Arcade Anthem 4-Bar Musical Loop</b> (116 BPM, 2 seamless loops)</summary>

https://github.com/user-attachments/assets/7e0c8df5-8e6c-4028-8692-994167e55e3a

</details>

Also included: [`footstep_gravel.sfx`](examples/audio/footstep_gravel.sfx) (`--var 4` foley variations) and [`boss_impact_sfx.sfx`](examples/audio/boss_impact_sfx.sfx) (layered modal/sub impact) using shared voice library [`kit.kit`](examples/audio/kit.kit).

### 2D Game UI & Vector Icons (`.svg` → `.png` + Visual QA)
Zero-dependency SVG validator & 4-subscanline anti-aliased rasterizer with GPU transparent alpha-bleed and checkerboard/grid/`--9slice` QA previews:

| Dark-Fantasy HUD & Dullahan Portrait (Transparent PNG) | Built-in Visual QA Preview (`--preview --grid`) |
| :---: | :---: |
| ![Dullahan HUD](docs/showcase/dullahan_hud.png) | ![Dullahan HUD QA Preview](docs/showcase/dullahan_hud_preview.png) |
| [`dullahan_hud.svg`](examples/ui/dullahan_hud.svg) | [`dullahan_hud.svg`](examples/ui/dullahan_hud.svg) |

---

## Features by Category

### Core Philosophy
- **Zero-Dependency Single Binary**: ~**2.8 MB** native static executable (`std`-only Rust) for **Linux, macOS, and Windows** with millisecond startup.
- **LLM-Native Plaintext DSLs (No MCP Required)**: Compact line-oriented syntax with `$var` math expressions, semantic material/voice names, `@id` part tagging, and `artisan spec` built straight into the binary.
- **Engine-Ready Standards**: Exports validated glTF 2.0 / GLB, PNG, and 16-bit PCM WAV ready for **Godot 4, Unreal Engine 5, Unity, Three.js, and Blender**.

### 3D Modeling, Sculpting & Composition (`.mdl`)
- **Primitives & Curves**: `box`, `cyl`, `cap`, `wdg`, `pyr`, `ico` (with watertight jitter & multi-swatch variation), `tor`, `lat`, `tub`, `lof`, `ter`, `tri`/`quad`, and curved double-sided `rib` foliage — with Catmull-Rom, Chaikin, and Cubic Bézier spline interpolation (`curve=`) and `!` sharp-corner pins.
- **Advanced Surfaces**: 2D prisms (`pri`) with interior or open-edge `hole` cutouts & multi-segment bevels (`bseg=1..4`), arbitrary cross-section `sweep` along 3D Bishop-frame paths, multi-station `skin ... end` lofts with per-strip material `band`s & half-body symmetry, watertight beveled 3D convex `hull`s, and native Catmull-Clark `subdiv=1..3` preserving sharp material/angle `crease`s.
- **Booleans & Organic Sculpting**: Exact BSP `csg` booleans (`add`/`sub`/`int`) with automatic post-CSG coplanar face merging, and Surface-Nets `sdf`/`meta` metaballs with smooth blending (`k=`) and geometry-preserving `paint` volumes.
- **Deformers & Modularity**: Universal `shear=`, `taper=`, `bend=`, and `twist=`; 3D FFD **`lattice`** blocks (clamped cubic B-spline & linear control-point sculpting); parameterized `def`/`use` macros (`def arch w=2 h=3 mat=stone`), shared `.mdl` kits (`inc`/`use`), mirroring (`m=x|y|z|xz`), linear/radial/arc-length curve instancing (`rep=`, `rad=`, `crep=`), and CLI colorway swaps (`--ov old:new`).
- **SVG-to-3D Decals**: Mount `.svg` vector graphics directly onto flat or bent 3D quads (`decal` / `svg`) or as named `tex` materials, with optional transparency (`blend`/`mask`) and HDR emissive strength.

### Materials, Baking & Engine Integration (`.pal` → `.glb`/`.gltf`)
- **Single-Draw-Call PBR & Gradient Atlases**: Batch matte, metallic, HDR emissive (`#hex*strength` → `KHR_materials_emissive_strength`), and **multi-cell smooth gradient swatches** (`#c0>#c1>#c2 span=2|3` with automatic `+Y` / `grad=[-]x|y|z|r[:t0..t1]` UV projection & group-wide gradients) into 1 opaque draw call (`BaseColor`, `ORM`, `Emissive`) plus an optional translucent `BLEND` pass; embed inside `.glb` or share via `--ext-pal`.
- **Blender-Style Box UV Unwrap & Trim Sheets**: Project tileable `.tex` PBR textures across primitives, `grp`, `csg`, `hull`, and `skin` blocks via `uv=box[:scale]` / `boxuv=<scale>` (world-space 6-axis cube projection aligns bricks/stones seamlessly across walls, corners, and CSG cutouts) alongside named trim-sheet `band`s.
- **Normals, AO & Auto-LODs**: Face-Weighted Normals (`wn=1`) for crisp 1-segment bevel highlights, BVH-accelerated **baked per-vertex AO** (`--bake-ao` / `ao` → glTF `COLOR_0`), and seam-/crease-preserving **QEM Auto-LOD export** (`--lod 0.5,0.25` / `--tris N`).
- **Scene Hierarchy & Physics**: Nestable `node` child pivots, mesh-less attachment `socket`s (root, inside `grp`/`use`, `node`, or `bone`, with automatic transform inheritance & `_L`↔`_R` mirroring), and separate `col` collider nodes (`-colonly`/`-convcolonly`, `UBX_`/`UCX_`).

### Rigging, IK, Animation & Blend Shapes
- **Skeletal Rigging**: `skel`/`bone` hierarchies with automatic `_L`↔`_R` mirroring, smooth capsule-distance + connectivity-smoothed auto-skinning, and optional per-part rigid `bone=` binding.
- **Animation & IK**: Keyframe `anim` actions with easing (`step`/`lin`/`ease`/`cubic`), compile-time **2-bone analytical & FABRIK N-bone IK** baked to native glTF FK tracks, and frame events (`ev` → `animation.extras.events`).
- **Morph Targets**: Named `morph` blend shapes (`scale`, `move`, `pull`, `rot`, `inflate` with `@part` targeting & spherical falloff) exported as glTF `targets` + `mesh.extras.targetNames` and animatable via `mw`.

### Seamless PBR Textures & Trim Sheets (`.tex`)
- **Toroidal 3D-to-2D Relief Baking**: Author 3D sculpted reliefs and procedural beveled masonry (`stones`) with mathematically seamless `wrap=xy` or horizontal trim-sheet `wrap=x` tiling.
- **4-Map Export & Carving**: 2×2 SSAA Albedo, OpenGL/DirectX Tangent-Space Normal (`--gl`/`--dx`), 16-bit Heightmap, and Horizon-Based AO + ORM, layered with `grain`, `edge` wear, `cavity` grime, `moss`/`snow`, and seamless tiled `.svg` overlays that carve directly into height, normal, and AO.

### Procedural PBR Texture Graphs (`.ptex`)
- **Substance-Style Periodic Buffer DAG**: Compose ~25 multi-threaded, 100% periodic 2D operators — `fbm`/`voronoi` (including exact bisector `edge`), `shape` (`blade`, `disc`, `paraboloid`, `box`, `cone`, `pyramid`), `tile_grid`, `splatter`, `blur`, `warp`/`dir_warp`, `slope_blur`, periodic union-find `flood_fill`, exact O(N) `distance`, `quantize`, `levels`/`hist_scan`, `height_blend`, `grad_map`, `curvature`, and `hbao` — in self-contained plaintext without a node-graph GUI.
- **Hybrid Heightmap & Photo-Gradient Workflows**: Import 8/16-bit heightmaps or masks (`load trim_height.png`) to weather `.tex` or external bakes, extract color ramps directly along a line in any reference PNG (`grad_map ... from=photo.png line=u0,v0..u1,v1 sort=lum` or CLI `--pick-grad`), inspect any intermediate buffer via `--dump`, and bind `.ptex` files directly inside `.mdl`.

### Eroded Terrains & Heightmaps (`.ter`)
- **Procedural Geology**: Macro stamps (`island`, `ridge`, `peak`, `plateau`, `valley`, `crater`) or external sketch PNG `base`, multi-octave/warped noise, 65k-droplet hydraulic & thermal erosion, and 4-channel height/slope/flow biome splatting.
- **Engine Maps & Meshes**: Lossless 16-bit `_height16.png`, RGBA `_splat.png`, RGB `_normal.png`, and QEM curvature-preserving low-poly `.glb` chunks (with optional skirt, water sheet, collider node, or `--from-heightmap` conversion).

### Procedural Audio, Loops & Music (`.sfx` / `.kit`)
- **Pure-DSP Synthesis & FX**: PolyBLEP oscillators, stereo supersaws, FM, modal partials, Karplus-Strong plucks, 4 noise colors, piecewise pitch/cutoff envelopes, Cytomic TPT SVF filters, drive, bitcrush, chorus, Freeverb, tempo-synced ping-pong delay, and compression.
- **Sequencing & Seamless Loops**: Reusable `.kit` voice banks, step grids (`pat`), musical notes/chords (`seq`), seeded scatter (`sct`), automatic 2-cycle pre-warm seamless looping (`loop=1`), and deterministic `--var N` variations.

### 2D Game UI & Vector Icons (`.svg`)
- **Validated Rasterizer**: Supports shapes, full `<path>` (arcs/Béziers), transforms, linear/radial gradients, `<clipPath>`, `<use>`, and blur/drop-shadow filters — with 4-subscanline AA and GPU transparent edge alpha-bleed (`--bleed 1`).

### Built-in Visual & Acoustic QA
- **3D & Animation**: Multi-threaded 2×2 SSAA PBR software renderer with backface culling, PCF shadows, `--turn` 4-view HUD turnarounds, `--focus <id>`, `--only`/`--hide` part visibility filters, diagnostic display modes (`--mode matcap|orientation|normals|silhouette`), `--ref` reference image comparison (`--compare side-by-side|overlay|silhouette|contour|wire|grid`, `--crop u0,v0,u1,v1`) with `--fit-pts` 2D–3D landmark PnP camera solving (supporting telephoto FOVs down to 3°, verify-only `label!:` pins, camera roll for tilted photos via `--fit-roll` / `--roll D`, and degeneracy diagnostics), `--probe-pts` 3D→2D coordinate projection, `--pick` trimmed-linear `N×N` reference color & gradient sampling (also standalone on `artisan pal --ref`), `--save-camera`/`--camera` presets, `--lattice` FFD cage overlay, `--bones`, `--sockets`, `--colliders`, `--paths`, `--anim-sheet`, `--morph`, and strict GLB/glTF validation.
- **Textures, Terrain, Audio & SVG**: 2×2 tiled PBR & 3D sphere/pillar QA sheets, 2×2 terrain erosion diagnostics, 5-panel audio spectrograms + loop-seam telemetry, and SVG checkerboard/grid/`--9slice` previews.

---

### A Taste of the DSL

```text
# Shared PBR atlas (.pal) — one line per tile -> BaseColor + ORM + Emissive maps
grid 8x8@16 bg=#d4dde8
wood_oak    #744d30   .84  0     -
steel_mid   #8b949e   .32  .95   -
glass_tint  #76bcd870 .08  .06   -
beacon_gold #fff4b8   .20  0     #ffcc44*3.5
```

```text
# 3D model (.mdl) — parameterized macros, bevels, deformers, sockets & baked AO
pal ../palette.pal
ao strength=0.65
def portal w=2.2 h=2.4 mat=stone_light
  cyl $mat -$w/2,0,0 .24,$h seg=8 a=b bev=.015 m=x
  box $mat 0,$h,0    $w,.26,.38 bev=.025 bend=-110:x:y
end
use @entry portal 0,0,0 w=2.6 h=2.8
```

```text
# Procedural PBR texture graph (.ptex) — periodic buffer DAG -> Albedo + Normal + Height16 + ORM
ptex mossy_gravel size=1024 wrap=xy depth=0.14 seed=42
chip   = fbm scale=16 oct=4
cells  = voronoi scale=7 jitter=0.9 mode=edge
stones = levels cells in=0.03..0.34 gamma=0.7
stones = slope_blur stones by=chip str=0.022 samples=8 mode=min
dirt   = fbm scale=20 oct=4
dirt_h = levels dirt out=0.12..0.32
height = height_blend dirt_h stones offset=-0.12 contrast=0.85 out_mask=m_rock
rock_c = grad_map cells #5d6368 #b8aa8d
albedo = mix #3d3124 rock_c by=m_rock
out albedo=albedo height=height rough=0.82
```

```text
# Procedural audio (.sfx) — left-to-right pipe DSP chains, step grids, chord sequences & loops
sfx footstep_gravel dur=.34 ch=2 norm=-1
osc sin 104 dur=.065 penv=104>38:.048 env=.002,.042,0,.016 g=.44
noi pink    dur=.13  cenv=2500>820:.095 env=.004,.085,0,.032 g=.72 | flt bp 1650 q=1.1
bus | flt hp 38
```

---

## Build & Install

Requires only a standard Rust toolchain (`cargo`):

```sh
# Install `artisan` directly onto your PATH (Linux / macOS / Windows)
cargo install --path .

# Or build a standalone stripped release binary in target/release/
cargo build --release
```

## Quick Commands

```sh
# Build 3 PBR atlases (_basecolor, _orm, _emissive) + labeled swatch preview sheet
artisan pal examples/palette.pal -o out/palette --sheet out/palette_sheet.png

# Compile .mdl -> validated .glb (with optional baked vertex AO, QEM Auto-LODs, colorways & QA renders)
artisan mesh examples/models/offroad_4x4.mdl -o out/offroad_4x4.glb --render out/offroad_4x4.png --turn out/offroad_4x4_turn.png --yaw 35 --pitch 20
artisan mesh examples/models/fox_on_stones.mdl -o out/fox_on_stones.glb --render out/fox_on_stones.png --yaw 32 --pitch 18
artisan mesh examples/models/workbench_tools.mdl -o out/workbench_tools.glb --ov red_paint:slate_blue --render out/workbench_blue.png
artisan mesh examples/models/cyberpunk_street.mdl -o out/cyberpunk_street.glb --lod 0.5,0.25 --render out/cyberpunk_street.png --sockets --yaw 32 --pitch 24 --bg 141826
artisan mesh examples/models/dungeon_bay_trim.mdl -o out/dungeon_bay_trim.glb --bake-ao --render out/dungeon_bay_trim.png --size 880x640 --yaw -22 --pitch 22 --bg 1a1f2b
artisan mesh examples/models/stone_arch_bridge.mdl -o out/stone_arch_bridge.glb --render out/stone_bridge_lattice.png --lattice --yaw 28 --pitch 20
artisan mesh examples/models/scifi_dropship.mdl -o out/scifi_dropship.glb --camera hero_ref --ref examples/models/scifi_dropship_ref.png --compare side-by-side --render out/dropship_compare.png
artisan mesh examples/models/props_shotgun_medkit.mdl --focus medkit --render out/medkit_zoom.png

# Compile rigged & animated .mdl (skeleton + IK + blend shapes) -> .glb + X-ray rig, motion paths & filmstrip QA
artisan mesh examples/models/clockwork_automaton.mdl -o out/clockwork_automaton.glb --turn out/rig.png --bones
artisan mesh examples/models/clockwork_automaton.mdl --anim walk --paths out/walk_paths.png --anim-sheet out/walk_sheet.png --frames 8
artisan mesh examples/models/clockwork_automaton.mdl --focus head_unit --morph blink:1 --render out/blink.png

# Synthesize one-shot variations or seamless loops + 5-panel diagnostic PNG
artisan sfx examples/audio/footstep_gravel.sfx -o out/footstep_gravel.wav --var 4 --plot out/footstep_diag.png
artisan sfx examples/audio/woodland_ambience.sfx -o out/woodland_ambience.wav --plot out/woodland_diag.png
artisan sfx examples/audio/arcade_anthem_loop.sfx -o out/arcade_anthem_loop.wav --plot out/anthem_diag.png

# Validate & rasterize Game-UI SVG -> transparent RGBA PNG + QA checkerboard/grid preview
artisan svg examples/ui/dullahan_hud.svg -o out/dullahan_hud.png --preview out/dullahan_hud_preview.png --grid

# Generate eroded 16-bit heightmap, RGBA biome weightmap, 2x2 diagnostics & QEM-decimated low-poly .glb
artisan terrain examples/terrain/highland_cove.ter -o out/highland_cove --preview out/highland_diag.png --mesh out/highland_cove.glb --render out/highland_3d.png --grid 72 --tris 3400

# Bake 1K seamless PBR tileable textures & horizontal architectural trim sheets (Albedo + Normal + Height16 + ORM + 2x2 QA)
artisan tex examples/textures/mossy_stone_wall.tex -o out/mossy_stone_wall --preview out/wall_qa.png --grid
artisan tex examples/textures/medieval_stone_trim.tex -o out/medieval_stone_trim --preview out/trim_qa.png --grid --dx

# Compile 1K Substance-style procedural PBR texture graphs (.ptex) + 2x2/3D QA + buffer dumps & photo gradient picker
artisan ptex examples/textures/rail_ballast.ptex  -o out/rail_ballast  --preview out/rail_ballast_qa.png
artisan ptex examples/textures/meadow_grass.ptex  -o out/meadow_grass  --preview out/meadow_grass_qa.png
artisan ptex examples/textures/granite_cliff.ptex -o out/granite_cliff --preview out/granite_cliff_qa.png --dump strata1,outcrop,moss_m --dump-dir out/debug
artisan ptex --pick-grad photo_granite.png 0.1,0.2..0.9,0.8 --stops 6 --sort lum

# Print the canonical DSL & SVG grammar straight from the binary
artisan spec
```

## Agent Skill

Ready-to-install, cross-platform, genre-neutral Agent Skill: [`skill/dullahan-artisan/`](skill/dullahan-artisan/SKILL.md) (including concise universal modeling, rigging, procedural texture & sound-design craft principles under [`references/`](skill/dullahan-artisan/references/)).

Install `artisan` on your `PATH` and copy or symlink `skill/dullahan-artisan` into your coding agent's skills directory.
