# Universal Procedural PBR Texture Design Principles (`.tex` & `.ptex`)

Genre-neutral material-authoring guidelines for building cohesive, tileable PBR textures and architectural trim sheets with `artisan tex` and `artisan ptex`. Adapt stylization, surface frequency, and color saturation freely to the project's art direction.

---

## 1. Choosing the Right Pipeline (`.tex` vs `.ptex` vs Hybrid)
- **Use `.tex` (3D-to-2D Relief Baker)** for architectural, sculpted, or geometric surfaces where real 3D bevels and exact silhouettes matter: stone masonry walls, brick courses, wooden paneling, gothic/sci-fi trim sheets (`wrap=x`), and crisp vector `.svg` carvings or runes.
- **Use `.ptex` (Procedural Buffer DAG)** for organic, continuous, or layered natural surfaces: grass, soil, crushed gravel/ballast, stratified cliff rock, tree bark, wood grain, weathered plaster, sand, mud, moss, and fabric weaves.
- **Use Hybrid (`.tex` → `.ptex` via `load`)** when you want the best of both worlds: bake a crisp 3D relief trim sheet in `.tex` (`_height.png` at 16-bit), then import it into `.ptex` (`h = load trim_height.png`) to layer `slope_blur` edge chipping, multi-scale cracks, curvature wear, directional grime, and photo-extracted gradient coloring.

---

## 2. Height-First Architecture (Macro → Meso → Micro)
Almost every realistic or stylized material looks cohesive when **all PBR maps (Normal, AO, Curvature, Albedo, Roughness) are derived from one unified heightfield** built in three frequency tiers:
1. **Primary / Macro Forms (2–6 cycles/tile):** Defines the read from afar (rock strata shelves, large ballast stones, plank layout, turf clumps). Keep macro silhouettes bold and varied; avoid uniform grids without stagger/warp.
2. **Secondary / Meso Structure (8–20 cycles/tile):** Breaks geometric perfection and adds tactile weight (`slope_blur` chipped edges, medium interlocking pebbles, overlapping grass layers, warped rock outcrops).
3. **Tertiary / Micro Grain (24–48 cycles/tile):** Keeps close-ups rich (`fbm` mineral grain, fine dust, blade micro-ridges). Keep micro height amplitude restrained (`0.03–0.08`) so it never turns the normal map into noisy TV static.

---

## 3. Core `.ptex` Composition Recipes
- **Angular Crushed Stone / Cobbles / Gravel:**
  - Generate crisp stone islands with `voronoi mode=edge`, remap to dome/plate profiles with `levels`, extract per-stone tilt via `flood_fill mode=rand_grad` (or per-stone color via `voronoi mode=id` / `flood_fill mode=id`), facet the edges with `slope_blur mode=min`, and stack 2–3 scales bottom-to-top into a gritty dirt bed using `height_blend` (`out_mask=` drives clean albedo/roughness separation!).
- **Layered Organic Foliage / Turf / Leaf Carpets:**
  - Author 2–3 slightly varied curved stamps (`shape blade curve=0.35` and `curve=-0.30`), lay down a warm soil + dry thatch base, then `splatter` 3 density/scale passes (`max` mode, `out_id=` for per-blade hue shift) and unify them with a subtle low-frequency `warp` (wind flow).
- **Stratified Cliffs / Bark / Weathered Rock:**
  - Avoid raw unwarped Voronoi lines for cliff faces — closed convex cells read as cracked mud or turtle shells. Instead, build ledges from anisotropic `fbm` + `quantize` + perpendicular `dir_warp` passes, blend with `ridge=1` outcrops, carve overhangs with heavy `slope_blur mode=min` + `mode=max`, and create natural tapering fissures from masked inverted ridged noise (`levels` on high ridge peaks).
- **Chipped Trim / Worn Masonry (Hybrid):**
  - `h = load trim_height.png` → erode edges along high-frequency noise with `slope_blur mode=min` → derive `curvature` + `hbao` → isolate convex wear (`hist_scan` on `curvature`) and sheltered grime/moss (`invert ao` × noise).

---

## 4. Albedo, AO & Roughness Craft
- **Hue-shift across value, never flat monotone ramps:** Dark shadows should lean slightly cooler or richer (deep umber/olive/slate) while sunlit peaks shift warmer (buff/ochre/yellow-green).
- **Steal real-world color harmony from photos:** Use `grad_map <src> from=ref.png line=u0,v0..u1,v1 stops=8 sort=lum` directly, or run `artisan ptex --pick-grad ref.png u0,v0..u1,v1 --stops 6 --sort lum` once to bake clean, standalone `#hex@pos` stops straight into your `.ptex`.
- **Do not crush organic albedo with raw HBAO:** Dense high-frequency relief (like layered grass blades or gravel) produces deep crevice AO (`0.05`). Multiplying raw AO directly into dark greens turns sunlit grass muddy black — lift the AO floor (`levels ao out=0.35..1.0`) and keep AO albedo multiply gentle (`str=0.25–0.45`), letting engine lighting + `_orm.png` AO carry the rest.
- **Tie roughness to physical storytelling:** Smooth worn stone ridges, waxy leaf blades, and wet puddles sit lower (`0.55–0.75`); chalky fractures, dusty soil, and fuzzy moss sit high (`0.90–0.98`). Driving roughness from `curvature` and height-blend masks makes 3D lighting read immediately.

---

## 5. Fast Iteration & Visual QA Checklist
1. **Iterate fast at `--size 512`**, then final-bake at `1024` (blur and curvature radii scale automatically with resolution).
2. **Debug graphs visually with `--dump buf1,buf2`** instead of guessing why a mask or height blend misbehaved.
3. **Inspect `--preview qa.png` (2×2 tiled + 3D PBR sphere):**
   - **Tiling repetition:** Scan the 2×2 panel for obvious repeating bright/dark landmarks or diagonal stripes; soften or warp overly dominant macro features.
   - **Seam integrity:** Confirm `seam_h < 0.01` and `seam_a < 0.01` in telemetry (all `.ptex` ops are periodic when `wrap=xy`).
   - **Normal & specular balance:** Check the 3D sphere for harsh normal aliasing (reduce `depth` or micro-grain `str`) or plastic sheen (raise roughness floor).
