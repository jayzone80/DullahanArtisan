---
name: dullahan-artisan
description: >-
  CLI and DSL reference for Dullahan Artisan (`artisan`), a headless single-binary
  compiler for PBR palette atlases (.pal), 3D models, rigs, morphs, and animations
  (.mdl -> .glb/.gltf + software PBR renders), procedural PBR texture graphs (.ptex),
  3D-relief baked PBR textures and trim sheets (.tex), eroded terrains and 16-bit
  heightmaps/weightmaps (.ter), procedural audio and music (.sfx/.kit -> .wav +
  spectrograms), and 2D SVGs (.svg -> RGBA .png). Use whenever authoring, editing,
  rendering, or validating assets with `artisan`.
---

# Dullahan Artisan (`artisan`)

`artisan` is a single static native executable that compiles line-oriented plaintext DSLs into glTF 2.0 / GLB meshes, PBR texture sets, 16-bit terrain heightmaps/weightmaps, 16-bit PCM WAV audio, and anti-aliased RGBA PNG sprites, with built-in software rendering and validation.

---

## DSL Reference Index

Load the reference file for the asset type you are working on:

| Format | Subcommand | Reference |
| :--- | :--- | :--- |
| `.pal` | `artisan pal` | [references/pal.md](./references/pal.md) — PBR palette grids, gradients, HDR emissive, reference color picker |
| `.mdl` | `artisan mesh` | [references/mdl.md](./references/mdl.md) — 3D primitives, curves, CSG, SDF, lattice, textures/UVs, rigging, IK, morphs, anims, engine naming tables, QA renders & camera PnP |
| `.ptex` | `artisan ptex` | [references/ptex.md](./references/ptex.md) — Procedural PBR texture buffer DAG, operators, coordinate/wrap semantics, `--dump`, `--pick-grad` |
| `.tex` | `artisan tex` | [references/tex.md](./references/tex.md) — 3D-to-2D relief & masonry baking, post-bake passes, SVG overlays |
| `.ter` | `artisan terrain` | [references/terrain.md](./references/terrain.md) — Terrain stamps, noise, hydraulic/thermal erosion, splat rules, heightmap-to-mesh |
| `.sfx` / `.kit` | `artisan sfx` | [references/sfx.md](./references/sfx.md) — DSP generators, envelopes/LFOs, voice kits, sequencing, pipe FX, seamless loops |
| `.svg` | `artisan svg` | [references/svg.md](./references/svg.md) — Supported SVG elements, attributes, filters, alpha-bleed PNG export & QA preview |

---

## CLI Commands

Always quote `#hex` color flags in the shell (e.g. `--bg "#1a1630"`) so `#` is not parsed as a shell comment.

### `pal` (alias: `palette`)
```sh
artisan pal [<file.pal>] [-o <prefix>] [--sheet <png>]
            [--ref <png> [--grid <png>] [--render <png>] [--crop u0,v0,u1,v1] [--size WxH]
             [--pick "[label:]u,v[>u2,v2]; ..."] [--pick-size 5]]
```
- Writes `<prefix>_basecolor.png` (RGBA sRGB), `<prefix>_orm.png` (`R=AO, G=Roughness, B=Metallic`), `<prefix>_emissive.png` (RGB).
- Can run without `<file.pal>` when using `--ref` with `--grid`, `--render`, or `--pick`.

### `mesh` (alias: `model`)
```sh
artisan mesh <file.mdl> [-p <pal>] [-o <out.glb|.gltf>] [--ext-pal <prefix>]
             [--ov old:new[,old2:new2]] [--morph name:w[,...]]
             [--bake-ao] [--ao-samples N] [--ao-radius R] [--ao-strength S]
             [--tris N] [--lod r1,r2,...]
             [--render <png>] [--turn <png>] [--focus <id>] [--only ids] [--hide ids]
             [--mode shaded|matcap|orientation|normals|silhouette]
             [--ref <png> --compare side-by-side|overlay|silhouette|contour|wire|grid]
             [--crop u0,v0,u1,v1] [--overlay-opacity 0..1]
             [--fit-pts "[label[!]:]x,y,z=u,v; ..." [--fit-roll]]
             [--probe-pts "[label:]x,y,z; ..."]
             [--pick "[label:]u,v[>u2,v2]; ..."] [--pick-size 5]
             [--camera <name>] [--save-camera <name>]
             [--target x,y,z] [--distance M] [--offset dx,dy]
             [--anim <name>] [--paths <png>] [--track n1,n2] [--anim-sheet <png>] [--frames N]
             [--size WxH] [--yaw D] [--pitch D] [--roll D] [--fov D] [--fill F]
             [--bg "#hex"] [--ortho|--perspective]
             [--wire] [--colliders] [--bones] [--sockets] [--lattice] [--hud 0|1]
```

### `ptex` (alias: `proc`)
```sh
artisan ptex <file.ptex> [-o <prefix>] [--preview <qa.png>] [--size N]
             [--gl|--dx] [--grid] [--seed S] [--dump b1,b2] [--dump-dir <dir>]
artisan ptex --pick-grad <img.png> [u0,v0..u1,v1] [--stops 8] [--rad 2] [--sort lum|none]
```
- Writes `<prefix>_basecolor.png`, `<prefix>_normal.png`, `<prefix>_height.png` (16-bit), `<prefix>_orm.png`.

### `tex` (aliases: `texture`, `bake`)
```sh
artisan tex <file.tex> [-p <pal>] [-o <prefix>] [--preview <qa.png>]
            [--size N|WxH] [--gl|--dx] [--grid] [--seed S]
```
- Writes `<prefix>_basecolor.png`, `<prefix>_normal.png`, `<prefix>_height.png` (16-bit), `<prefix>_orm.png`.

### `terrain` (alias: `ter`)
```sh
artisan terrain <file.ter> [-p <pal>] [-o <prefix>] [--preview <diag.png>]
                [--mesh <out.glb|.gltf>] [--render <3d.png>] [--turn <turn.png>]
                [--grid N] [--tris N] [--skirt 0|1] [--smooth 0|1] [--col <node>] [--seed S]
artisan terrain --from-heightmap <h.png> [--weightmap <w.png>] [-p <pal>] [--world W,H,D]
                [--mesh <out.glb|.gltf>] [--render <3d.png>] [--preview <diag.png>]
                [--grid N] [--tris N]
```
- Writes `<prefix>_height16.png` (16-bit), `<prefix>_splat.png` (RGBA), `<prefix>_normal.png` (RGB).

### `sfx` (alias: `audio`)
```sh
artisan sfx <file.sfx> [-k <kit>] [-o <out.wav>] [--var N]
            [--plot <png>] [--size WxH] [--seed S]
```

### `svg` (alias: `ui`)
```sh
artisan svg <file.svg> [-o <out.png>] [--preview <qa.png>]
            [--size WxH] [--scale S] [--bg "#hex"|checker]
            [--9slice T,R,B,L] [--grid] [--hud 0|1] [--bleed 0|1]
```

### `validate` (alias: `val`)
```sh
artisan validate <file.glb|.gltf|.wav|.svg> [--loop]
```
