#!/usr/bin/env bash
# Run the same scene three times: original v2, visibility only, full merged baseline.
#   bash tools/run_ablation.sh /path/to/scene runs/room_0_bright [depth_scale]
# GPU devices come from MAV_DEVICE / MAV_SEMANTIC_DEVICE (one GPU: set both to cuda:0).
set -euo pipefail
SCENE="$1"
OUT="$2"
SCALE="${3:-1000}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$OUT"
for name in v2 vis merged; do
  case "$name" in
    v2) extra=() ;;
    vis) extra=(--reobserve_config "$ROOT/geometry-visibility.json") ;;
    merged) extra=(--reobserve_config "$ROOT/geometry-merged.json") ;;
  esac
  if [ -e "$OUT/$name" ]; then
    echo "skip $name: $OUT/$name already exists"
    continue
  fi
  echo "=== $name ($(date +%H:%M:%S))"
  bash "$ROOT/map_reconstruction/tools/run_combined.sh" \
    --scene "$SCENE" --depth_scale "$SCALE" --out "$OUT/$name" "${extra[@]}" \
    2>&1 | tee "$OUT/$name.log"
done
echo "done: $OUT/{v2,vis,merged}/reobserve"
