# Game Engine & glTF 2.0 Interop Conventions

Lookup tables for targeting Godot 4, Unreal Engine 5, Unity, Mixamo, and Blender with `artisan` exports.

---

## 1. Humanoid Bone Naming (`skel ... end`)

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

`m=x` automatically mirrors `_L`↔`_R`, `_l`↔`_r`, `.L`↔`.R`, and `Left`↔`Right` on `bone`, rigid `bone=` bindings, and `socket` names.

---

## 2. Physics Collider Nodes (`col <node_name> ... end`)

Primitives inside `col ... end` omit the material argument and export as separate child glTF nodes (verify fit with `--colliders`).

- **Godot 4**:
  - Whole-mesh static trimesh: name the `.mdl` file `<name>-col.mdl` (root node `<name>-col`).
  - Invisible simplified shapes alongside a visual mesh: `col <part>-colonly ... end` (concave trimesh) or `col <part>-convcolonly ... end` (convex hull; `hull ... end` works inside `col`).
- **Unreal Engine 5**:
  - Prefix nodes with `UBX_<MeshName>_01` (box), `UCX_<MeshName>_01` (convex hull), `USP_<MeshName>_01` (sphere), or `UCP_<MeshName>_01` (capsule), matching the `.mdl` filename stem `<MeshName>`.
- **Unity**:
  - Unity does not parse collider name suffixes automatically (beyond whole-mesh *Generate Colliders*). Either add native collider components on the prefab, or export `col COL_<part> ... end` nodes and convert them in an `AssetPostprocessor`.

---

## 3. glTF 2.0 & Texture Export Contracts

- **Palette draw calls**: All opaque `.pal` surfaces batch into 1 draw call; `#RRGGBBAA` with alpha `< FF` splits into a 2nd `BLEND` draw call.
- **HDR emissive**: `*<strength>` / `es=` / `emit_strength=` emits `KHR_materials_emissive_strength` using the palette's max strength and linear-scales `_emissive.png` texels by `swatch_strength / max_strength` (preserves 1 draw call).
- **Vertex AO**: `--bake-ao` / `ao` writes hemisphere crevice occlusion to `COLOR_0` (zero extra draw calls or textures).
- **Normal maps & ORM**: `_orm.png` packs `R=AO`, `G=Roughness`, `B=Metallic`. Normal maps default to OpenGL `+Y` (`--gl`, glTF/Godot/Unity/Blender); pass `--dx` / `normal=dx` for DirectX `-Y` (Unreal). Textured `.mdl` exports include `normalTexture` + `TANGENT`.
- **Morph targets**: Exported as `primitive.targets` (`POSITION` + `NORMAL` deltas), `mesh.weights`, `mesh.extras.targetNames`, and `weights` animation channels.
- **Animation events**: `ev <time> <name> [data]` exports to `animation.extras.events` (accessible via Three.js `clip.userData.events`, Godot `EditorScenePostImport`, Unity import hooks).
- **IK baking**: `ik` keyframes compile down to standard glTF FK quaternion tracks.
