# 3D Model, Rigging & Animation DSL (`.mdl`)

Compiles into validated glTF 2.0 (`.glb` / `.gltf`) with optional baked vertex AO, QEM LOD chains, skeletal skinning, morph targets, animations, colliders, sockets, and PBR texture sets.

- **Coordinate space**: Right-handed Y-up (`+X` right, `+Y` up, `+Z` front, `Y=0` ground), outward CCW winding.
- **Transform order**: `T(pos) * Rz(rz) * Ry(ry) * Rx(rx) * S(s)`. `r=` rotates local geometry around its local origin *before* translating by `pos`.
- **Expressions**: `$var = <expr>` supports arithmetic (`+ - * / ^`), parentheses, and standard math functions (`sin`, `cos`, `tan`, `asin`, `acos`, `atan2`, `sqrt`, `abs`, `min`, `max`, `floor`, `ceil`, `round`, `pi`).
- Comments start with `#`.

---

## Directives & Textures

```text
pal <rel.pal>
inc <rel.mdl>              # alias: use <rel.mdl> (imports shared `def` macros & `$var`s)
ao [strength=0.68] [radius=0] [samples=24] [min=0]
$var = <expr>
```

### Binding External Textures & Trim Bands
```text
tex <name> <path.tex|path.ptex|path.svg|png_prefix> [tile=2,2] [res=512] [emit=0] [alpha=opaque|blend|mask] [rough=0.85] [metal=0] [ds=0|1]
band <name> <tex_name> <v0..v1|u0,v0,u1,v1>
```
- `<mat>` on any primitive or block accepts: `<swatch_name>`, `<tex_name>`, `<band_name>`, `cell:c,r`, or `uv:u,v`.
- `<tex>` / `<band>` exports glTF 2.0 `normalTexture` + `TANGENT` attributes when normal maps are present.

### SVG Decals
```text
decal [@id] <path.svg> <x,y,z> <w,h> [res=256] [emit=0] [alpha=blend|mask|opaque] [rough=0.45] [ds=0|1] [flags...]
```
(Alias: `svg`.) Rasterizes `<path.svg>` onto a clamped quad with optional `bend=`, `r=`, and HDR emissive strength (`emit=<val>`).

---

## Primitives

Every primitive accepts optional `@id` before `<mat>` (used by `--focus`, `--only`, `--hide`, `morph`, `lattice target=`).
Prefix `!` on any curve vertex (`!x:y` or `!x:y:z`) to pin a sharp corner.

| Primitive | Syntax | Default Anchor | Optional Flags |
| :--- | :--- | :--- | :--- |
| `box` (`cube`) | `box [@id] <mat> <x,y,z> <sx,sy,sz\|s>` | `c` | `t=tx,tz\|t` (top taper), `o=ox,oz` (top offset), `bev=b`, `fc=...` |
| `cyl` (`cone`) | `cyl [@id] <mat> <x,y,z> <r,h\|rb,rt,h>` | `c` | `seg=12`, `cap=1`, `bev=b`, `fc=...` (`rt=0` or `cone <r,h>` for cone) |
| `cap` | `cap [@id] <mat> <x,y,z> <r,h\|rb,rt,h>` | `c` | `seg=10`, `rings=4` |
| `wdg` (`wedge`) | `wdg [@id] <mat> <x,y,z> <sx,sy,sz\|s>` | `c` | `fc=...` (vertical back `-Z`, slopes toward `+Z`) |
| `pyr` (`pyramid`) | `pyr [@id] <mat> <x,y,z> <sx,sy,sz\|s>` | `c` | `sides=4`, `o=ox,oz`, `fc=...` |
| `ico` (`sphere`) | `ico [@id] <mat> <x,y,z> <r>` | `c` | `sub=1`, `jit=0`, `seed=1`, `mats=m1,m2,...` |
| `tor` (`torus`) | `tor [@id] <mat> <x,y,z> <R,r>` | `c` | `seg=16`, `tseg=8` |
| `pri` (`prism`) | `pri [@id] <mat> <x,y,z> <depth> <x0:y0,...>` | `o` | `bev=b`, `bseg=1..4`, `curve=catmull\|chaikin\|bezier`, `sub=4`, `hole=x:y,...;...`, `fc=...` |
| `lat` (`lathe`) | `lat [@id] <mat> <x,y,z> <r0:y0,...>` | `o` | `seg=12`, `cap=1`, `curve=...`, `sub=4`, `fc=...` (revolve around Y) |
| `tub` (`tube`) | `tub [@id] <mat> <x,y,z> <r\|r0,r1,...> <x:y:z,...>` | `o` | `seg=8`, `cap=1`, `curve=...`, `sub=4` |
| `lof` (`loft`) | `lof [@id] <mat> <x,y,z> <x:y:z/rx:ry[/tw][/mat],...>` | `o` | `seg=10`, `ph=0`, `cap=1`, `curve=...`, `sub=4` |
| `sweep` | `sweep [@id] <mat> <x,y,z> prof=<x:y,...> path=<x:y:z[/sx[:sy]][/tw],...>` | `o` | `pcurve=...`, `psub=4`, `curve=...`, `sub=4`, `closed=1`, `cap=1`, `ds=`, `fc=...` |
| `ter` (`terrain`) | `ter [@id] <mat> <x,y,z> <sx,sz\|s>` | `o` | `sub=8,8`, `jit=0.08`, `mnd=0`, `pin=1`, `thk=0`, `seed=1`, `mats=...`, `fc=...` |
| `tri` | `tri [@id] <mat> <x0:y0:z0> <x1:y1:z1> <x2:y2:z2>` | `o` | `ds=0`, `off=0.001`, `fc=...` |
| `quad` | `quad [@id] <mat> <p0> <p1> <p2> <p3>` | `o` | `uv=u0,v0,u1,v1\|band`, `uvs=`, `uvo=`, `uvr=`, `ds=0`, `off=0.001` |
| `rib` (`ribbon`) | `rib [@id] <mat> <x,y,z> <w0,w1,h[,curve]>` | `b` | `seg=4`, `ds=1`, `off=0.001`, `fc=...` |

- **`pri` details**: extrudes a 2D XY polygon symmetrically over `z = [-depth/2..+depth/2]`. Default `a=o` preserves exact polygon `(x,y)` coordinates (rotates around 2D `(0,0)`); `a=b` grounds lowest `Y` to `0` while keeping symmetric `Z`. Block form for interior or open-edge cutouts:
  ```text
  pri [@id] <mat> <x,y,z> <depth> <x0:y0,...> [flags...]
    hole [mat] <x0:y0,...> [curve=...] [sub=4]
  end
  ```

---

## Universal Flags

Apply to primitives, `grp`, `use`, `hull`, `skin`, `csg`, `sdf`, `lattice`:

- `r=rx,ry,rz` (alias `rot=`) — Euler rotation in degrees (`Rz * Ry * Rx`).
- `s=u|sx,sy,sz` (alias `scale=`) — local scale.
- `a=c|b|t|o` (alias `anchor=`) — `c` center, `b` bottom (`min Y = 0`), `t` top (`max Y = 0`), `o` local origin.
- `m=x|y|z|xz` (alias `mirror=`) — mirror copies across specified axes; automatically swaps `_L`↔`_R` / `_l`↔`_r` / `.L`↔`.R` / `Left`↔`Right` on `bone=` bindings and `socket`s.
- `sm=0|1|w` (alias `smooth=`) — crease-aware smooth normals (`sm=w` enables face-weighted normals).
- `wn=0|1|2..12` (alias `weighted=`) — face-weighted normals (`wn=1` uses power `4.0`; numeric sets weighting exponent `1..12`).
- `subdiv=1..3` (alias `sd=`) — Catmull-Clark subdivision; mirrors & welds centerline before subdividing.
- `crease=mat|<deg>|mat,<deg>` — marks material boundaries and/or dihedral angles `>= deg` as sharp creases during `subdiv`.
- `grad=[-]x|y|z|r[:t0..t1]|none` (alias `gradient=`) — projects palette gradient swatches (defaults to `+Y` on primitives; group-wide bounding box when set on `grp`/`use`).
- `uv=box[:scale]|world[:scale]|local[:scale]|band|v0..v1|u0,v0,u1,v1`, `boxuv=<scale>`, `uvs=su[,sv]`, `uvo=ou,ov`, `uvr=deg` — 6-axis box UV projection (`box`/`world` aligns across world space; `local` aligns in local space) and UV transforms.
- `shear=<amt>:<along>:<toward>` — linear shear.
- `taper=<s|s0,s1>:<along>` — linear taper along axis (`x|y|z`).
- `bend=<deg>:<along>[:<toward>]` — cylindrical bend.
- `twist=<deg>:<axis>` — axial twist.
- `rep=<N>:<dx,dy,dz>[:<rx,ry,rz>]` — linear array instancing.
- `rad=<N>:<R>[:<axis>][:<startDeg>]` — radial array instancing (default `axis=y`).
- `crep=<N>:<x0:y0:z0,x1:y1:z1,...>[:align=0|1]` — arc-length curve instancing (default `align=1`).
- `fc=t:m,b:m,s:m,f:m,k:m,l:m,r:m,sl:m` — per-face material overrides (`t` top, `b` bottom, `s` side, `f` front, `k` back, `l` left, `r` right, `sl` slope).
- `ov=old:new[,old2:new2]` — material substitution on `use`/`grp` (also available via CLI `--ov`).
- `bone=<name>` (alias `jnt=`) — rigid single-bone skin binding.

---

## Blocks & Advanced Geometry

### Macros, Groups, Child Nodes & Sockets
```text
def <name> [p1=def1 p2 ...]
  $local = $p1 * 0.5          # evaluated lazily in call scope per `use`
  ...
end
use [@id] <name> [x,y,z] [p1=val ...] [ov=old:new] [flags...]

grp [@id] [mat] [x,y,z] [flags...]
  ...
end

node <name> [x,y,z] [r=rx,ry,rz] [s=sx,sy,sz] [m=...]
  ...                         # nestable glTF child mesh node with local pivot
end

socket <name> [x,y,z] [r=rx,ry,rz] [bone=<name>] [m=x|y|z|xz]
```
`socket` (alias `sock`) exports an empty glTF transform node (valid at root, inside `grp`/`use`, inside `node`, or inside `skel`).

### Multi-Station Skin Loft (`skin`)
```text
skin [@id] <mat> [x,y,z] [cap=1] [closed=0|1] [curve=catmull|chaikin|bezier] [sub=4] [flags...]
  ring [z=<v>|y=<v>|x=<v>] <[!]u0:v0,...> [curve=...] [sub=4]
  band [s=r0..r1] <i0..i1> <mat>
end
```
Lofts across arbitrary 2D `ring` cross-sections; `!` pins sharp corners for curve/subdiv; `m=x` mirrors half-profiles; `band` overrides materials on ring index ranges.

### Convex Hull (`hull`)
```text
hull [@id] [mat] [x,y,z] [bev=b] [flags...]
  pt <x,y,z>
  pts <x0:y0:z0,x1:y1:z1,...>
  # or any child primitives
end
```
Builds a watertight 3D convex hull around child primitives and/or points; also valid inside `col`.

### Exact BSP Mesh Booleans (`csg`)
```text
csg [@id] [mat] [x,y,z] [simplify=1] [weld=1e-4] [flags...]
  add <prim | use | grp>
  sub <prim | use | grp>
  int <prim | use | grp>
end
```
Carved interior faces inherit the cutter's material; coplanar faces are merged automatically when `simplify=1`.

### Surface-Nets Metaballs (`sdf` / `meta`)
```text
sdf [@id] [mat] [x,y,z] [res=28] [sm=1] [flags...]
  [add|sub|int|paint] sph [mat] <x,y,z> <r> [k=0] [r=rx,ry,rz] [m=x|y|z|xz]
  [add|sub|int|paint] ell [mat] <x,y,z> <rx,ry,rz> [k=0] [r=...] [m=...]
  [add|sub|int|paint] cap [mat] <x0,y0,z0> <x1,y1,z1> <r0[,r1]> [k=0] [m=...]
  [add|sub|int|paint] box [mat] <x,y,z> <sx,sy,sz> [rnd=r] [k=0] [r=...] [m=...]
  [add|sub|int|paint] cyl [mat] <x,y,z> <r,h> [rnd=r] [k=0] [r=...] [m=...]
  [add|sub|int|paint] tor [mat] <x,y,z> <R,r> [k=0] [r=...] [m=...]
end
```
`res` is clamped to `8..96`; `k=` sets smooth blending radius; `paint` recolors intersecting surface without changing geometry; smooth normals default on unless `sm=0`.

### 3D FFD Lattice (`lattice` / `ffd`)
```text
lattice [@id] [mat] [x,y,z] [res=3,3,3] [interp=bspline|linear] [pad=0] [divs=nx,ny,nz] [target=@tag|all] [flags...]
  move  <[u,v,w]> <dx,dy,dz>
  scale <[u,v,w]> <s|sx,sy,sz> [pivot=center|origin|x,y,z]
  rot   <[u,v,w]> <rx,ry,rz>
  align <[u,v,w]> <x|y|z=V>
  # child geometry (omit if using `target=@tag|all` to post-deform existing geometry)
end
```
`res` accepts `N` or `nu,nv,nw` (`2..16`). Each component in `[u,v,w]` accepts `*`, single index `i`, or range `a..b`. Inspect cage with `--lattice`.

---

## Colliders (`col`) & Engine Naming Conventions

```text
col <node_name> [x,y,z] [flags...]
  # primitives omit `<mat>` inside `col`; `hull` is also supported
end
```
Exports a separate invisible child glTF node (inspect with `--colliders`).

- **Godot 4**:
  - Whole-mesh static trimesh: suffix filename with `-col` (e.g. `wall-col.mdl`).
  - Child collider node: `col <part>-colonly ... end` (concave trimesh) or `col <part>-convcolonly ... end` (convex hull).
- **Unreal Engine 5**: prefix collider node with `UBX_<MeshName>_01` (box), `UCX_<MeshName>_01` (convex hull), `USP_<MeshName>_01` (sphere), or `UCP_<MeshName>_01` (capsule).
- **Unity**: does not auto-parse collider name suffixes; export `col COL_<part> ... end` for import-hook conversion or attach engine collider components.

---

## Rigging (`skel`), Morph Targets (`morph`) & Animation (`anim`)

### Skeleton (`skel` / `rig`)
```text
skel
  bone <name> <parent|-> <head_x,y,z> <tail_x,y,z> [r=rad] [falloff=3] [m=x]
  socket <name> <parent_bone|-> <x,y,z> [r=rx,ry,rz] [m=x|y|z|xz]
end
```
- Exports glTF 2.0 `skins`.
- Parts without `bone=` receive automatic capsule-distance + connectivity-smoothed weights; parts with `bone=<name>` bind rigidly to that bone.
- `m=x` mirrors bone positions and swaps `_L`↔`_R`, `_l`↔`_r`, `.L`↔`.R`, `Left`↔`Right`.

#### Standard Humanoid Bone Naming Reference

| Role | Godot 4 (`SkeletonProfileHumanoid`) | Mixamo (`mixamorig:`) | UE5 / Epic Mannequin | Blender Rigify (`DEF-`) |
| :--- | :--- | :--- | :--- | :--- |
| Root / Pelvis | `Hips` | `mixamorig:Hips` | `pelvis` | `DEF-spine` |
| Lower Spine | `Spine` | `mixamorig:Spine` | `spine_01` | `DEF-spine.001` |
| Upper Spine / Chest | `Chest` / `UpperChest` | `mixamorig:Spine1` / `Spine2` | `spine_03` / `spine_05` | `DEF-spine.002` / `.003` |
| Neck | `Neck` | `mixamorig:Neck` | `neck_01` | `DEF-spine.004` |
| Head | `Head` | `mixamorig:Head` | `head` | `DEF-spine.006` |
| Clavicle / Shoulder | `LeftShoulder` | `mixamorig:LeftShoulder` | `clavicle_l` | `DEF-shoulder.L` |
| Upper Arm | `LeftUpperArm` | `mixamorig:LeftArm` | `upperarm_l` | `DEF-upper_arm.L` |
| Forearm | `LeftLowerArm` | `mixamorig:LeftForeArm` | `lowerarm_l` | `DEF-forearm.L` |
| Hand | `LeftHand` | `mixamorig:LeftHand` | `hand_l` | `DEF-hand.L` |
| Thigh | `LeftUpperLeg` | `mixamorig:LeftUpLeg` | `thigh_l` | `DEF-thigh.L` |
| Shin / Calf | `LeftLowerLeg` | `mixamorig:LeftLeg` | `calf_l` | `DEF-shin.L` |
| Foot | `LeftFoot` | `mixamorig:LeftFoot` | `foot_l` | `DEF-foot.L` |
| Toes | `LeftToes` | `mixamorig:LeftToeBase` | `ball_l` | `DEF-toe.L` |

### Morph Targets (`morph` / `shape`)
```text
morph <name> [w=0]
  scale   [@tag] <sx,sy,sz|s> [at=x,y,z] [r=rad] [m=x]
  move    [@tag] <dx,dy,dz> [at=x,y,z] [r=rad] [m=x]       # alias: shift
  pull    [@tag] <x,y,z> r=<rad> d=<dx,dy,dz> [m=x]
  rot     [@tag] <rx,ry,rz> [at=x,y,z] [r=rad] [m=x]
  inflate [@tag] [x,y,z] [r=rad] amt=<dist> [m=x]          # aliases: push, bulge
end
```
Exported as glTF 2.0 `targets` (`POSITION` + `NORMAL` deltas), `mesh.weights`, and `mesh.extras.targetNames`. Evaluated in bind pose before skeletal skinning. Preview statically with `--morph name:weight[,...]`.

### Animations (`anim` / `action`)
```text
anim <name> [dur=1] [fps=24] [loop=0|1]
  key <sec|Nf> <node|bone> [p=x,y,z] [dp=dx,dy,dz] [r=rx,ry,rz] [s=u|sx,sy,sz] [i=step|lin|ease|easein|easeout|cubic]
  ik  <sec|Nf> <effector_bone> p=x,y,z [pole=px,py,pz] [chain=2] [tip=0|1] [i=...]
  mw  <sec|Nf> <morph_name> <weight> [i=step|lin|ease|easein|easeout|cubic]
  ev  <sec|Nf> <event_name> [data...]
end
```
- `p=` sets absolute local translation; `dp=` adds a delta relative to the node/bone's rest translation.
- `ik` solves 2-bone analytical IK (`chain=2`) or FABRIK N-bone IK (`chain=3..16`, `tip=1` targets bone tail instead of head) at compile time and bakes native glTF FK quaternion tracks.
- `ev` exports into glTF `animation.extras.events`.

---

## Render Modes, Camera PnP & Inspection Flags

- `--turn <png>`: 4-view turnaround with HUD, ground grid, and axis triad.
- `--render <png>`: single camera view (`--yaw`, `--pitch`, `--roll`, `--fov 3..120`, `--fill 0.1..0.96`, `--target x,y,z`, `--distance M`, `--offset dx,dy`, `--ortho`, `--bg "#hex"`).
- `--mode`: `shaded` (default), `matcap` (studio clay), `orientation` (red backfaces), `normals` (world-space), `silhouette` (black-on-white).
- `--focus @id`, `--only @a,@b`, `--hide @a`: isolate or filter tagged parts.
- Overlays: `--wire`, `--colliders`, `--bones`, `--sockets`, `--lattice`.
- Animation QA: `--anim <name> --paths <p.png> [--track n1,n2]`, `--anim <name> --anim-sheet <s.png> [--frames 8]`.
- Reference comparison & camera PnP:
  - `--ref <png> --compare side-by-side|overlay|silhouette|contour|wire|grid [--crop u0,v0,u1,v1] [--overlay-opacity 0.5]`
  - `--fit-pts "[label[!]:]x,y,z=u,v; ..."` solves camera pose/FOV from 3D↔2D landmarks (3D accepts `x,y,z`, `@part`, or `socket`; suffix `!` on label marks a verify-only check pin excluded from solving). Add `--fit-roll` for non-level/tilted reference photos.
  - `--save-camera <name>` / `--camera <name>` saves/loads camera presets in `<model>.cameras.json`.
  - `--probe-pts "[label:]x,y,z; ..."` projects 3D points into image `(u,v)` / pixels with pins.
  - `--pick "[label:]u,v[>u2,v2]; ..." [--pick-size 5]` samples reference image colors.
- Mesh post-processing: `--bake-ao` (`--ao-samples`, `--ao-radius`, `--ao-strength`), `--tris N` (in-place QEM decimation), `--lod r1,r2,...` (ratios `< 1` or target triangle counts → `<stem>_lod1.glb`, `_lod2.glb`, ...).
