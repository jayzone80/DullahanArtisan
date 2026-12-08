#!/usr/bin/env bash
set -euo pipefail

# Reproducibly compile 100% of the Natsuyama Handcar Railway Three.js demo assets using Dullahan Artisan (`artisan`).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT="$SCRIPT_DIR/assets"
SRC="$SCRIPT_DIR/src"

ARTISAN="${ARTISAN:-artisan}"
if ! command -v "$ARTISAN" >/dev/null 2>&1; then
  ARTISAN="$ROOT_DIR/target/release/artisan"
fi

mkdir -p "$OUT"
echo "Compiling Natsuyama Handcar Railway assets using: $ARTISAN"

# 1. Eroded 16-bit mountain valley heightmap (guides smooth 240x240 spline-graded Three.js landscape!)
"$ARTISAN" terrain "$SRC/terrain/natsuyama_valley.ter" -o "$OUT/natsuyama_valley"
rm -f "$OUT/natsuyama_valley_normal.png" "$OUT/natsuyama_valley_splat.png"

# 2. Seamless 512px Procedural PBR Landscape Textures (Grass, Crushed Rail Ballast, Cliff Rock) via `artisan ptex`
"$ARTISAN" ptex "$SRC/textures/stylized_grass.ptex" --size 512 -o "$OUT/tex_grass"
"$ARTISAN" ptex "$SRC/textures/rail_ballast.ptex"   --size 512 -o "$OUT/tex_ballast"
"$ARTISAN" ptex "$SRC/textures/cliff_rock.ptex"     --size 512 -o "$OUT/tex_rock"
rm -f "$OUT"/tex_*_height.png "$OUT"/tex_*_orm.png

# 3. Hero Railway, Architecture, Bridge Abutments, Smooth Tree Trunks & Landmarks (.mdl -> .glb)
for m in handcar natsuyama_station stone_viaduct_arch bridge_abutment brick_wall_seg telegraph_pole rail_sleeper torii_shrine shrine_fox rail_crossing farmhouse tree_trunk_broad tree_trunk_cypress meadow_rock; do
  "$ARTISAN" mesh "$SRC/models/${m}.mdl" -o "$OUT/${m}.glb"
done

# Reuse our 16-bone IK + Morph Target Clockwork Automaton as the waving stationmaster!
"$ARTISAN" mesh "$ROOT_DIR/examples/models/clockwork_automaton.mdl" -o "$OUT/clockwork_automaton.glb"

# 4. Procedural Ghibli Countryside Audio Suite + Solo Piano Loop (.sfx/.kit -> .wav)
"$ARTISAN" sfx "$SRC/audio/rail_clack.sfx"        -o "$OUT/rail_clack.wav" --var 4
"$ARTISAN" sfx "$SRC/audio/pump_creak.sfx"        -o "$OUT/pump_creak.wav" --var 3
"$ARTISAN" sfx "$SRC/audio/handcar_bell.sfx"      -o "$OUT/handcar_bell.wav"
"$ARTISAN" sfx "$SRC/audio/robot_hello.sfx"       -o "$OUT/robot_hello.wav" --var 3
"$ARTISAN" sfx "$SRC/audio/fox_yip.sfx"           -o "$OUT/fox_yip.wav"
"$ARTISAN" sfx "$SRC/audio/crossing_ding.sfx"     -o "$OUT/crossing_ding.wav"
"$ARTISAN" sfx "$SRC/audio/summer_ambience.sfx"   -o "$OUT/summer_ambience.wav"
"$ARTISAN" sfx "$SRC/audio/river_loop.sfx"        -o "$OUT/river_loop.wav"
"$ARTISAN" sfx "$SRC/audio/cicadas_loop.sfx"      -o "$OUT/cicadas_loop.wav"
"$ARTISAN" sfx "$SRC/audio/countryside_music.sfx" -o "$OUT/countryside_music.wav"

# 5. Botanical SVG Leaf-Cluster & Wildflower Alpha-Cutout Textures & Crisp Game-UI Icons!
"$ARTISAN" svg "$SRC/svg/leaf_cluster.svg"        -o "$OUT/tex_leaf_cluster.png"
"$ARTISAN" svg "$SRC/svg/cypress_bough.svg"       -o "$OUT/tex_cypress_bough.png"
"$ARTISAN" svg "$SRC/svg/wildflower_blossoms.svg" -o "$OUT/tex_wildflowers.png"
for u in ui_emblem ui_bell ui_camera; do
  "$ARTISAN" svg "$SRC/svg/${u}.svg" -o "$OUT/${u}.png"
done

echo "Done! Compiled assets in $OUT:"
du -sh "$OUT"
