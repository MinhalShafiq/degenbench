#!/usr/bin/env bash
# One Oxford Spires sequence end to end, on the host: frames (1 Hz) from the
# dataset's undistorted clouds in the ground-truth `base` frame, identity
# world-to-map, GPU labels, detector features. Same labeler settings as
# Newer College (scripts/prepare_newer_college.sh).
#
#   SEQ=2024-03-12-keble-college-02 SITE=keble-college scripts/prepare_oxford_spires.sh
#
# The site's survey map (data/oxford_spires/map/${SITE}.pcd, 1 cm) is thinned
# once to 5 cm (degenbench_converters.thin_map) so the tools can load it.
set -euo pipefail
: "${SEQ:?}" "${SITE:?}"
SRC="${SRC:-data/oxford_spires/seq/${SEQ}}"
OUT="${OUT:-data/derived/spires/${SEQ}}"
cd "$(dirname "$0")/.."
DOCKER=(docker run --rm -u "$(id -u):$(id -g)" -v "${PWD}:/ws" -w /ws -e PYTHONPATH=/ws/converters degenbench-dev:latest)

MAP="data/derived/spires/maps/${SITE}_5cm.ply"
mkdir -p "${OUT}" "$(dirname "${MAP}")"
if [ ! -f "${MAP}" ]; then
  "${DOCKER[@]}" python3 -m degenbench_converters.thin_map "data/oxford_spires/map/${SITE}.pcd" "${MAP}" --voxel 0.05
fi
"${DOCKER[@]}" python3 -m degenbench_converters.oxford_spires --clouds "${SRC}/undist-clouds.zip" \
  --gt "${SRC}/gt-tum.txt" --out "${OUT}/frames"
cp "${SRC}/gt-tum.txt" "${OUT}/gt_tum.txt"
printf '1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n' > "${OUT}/T_map_world.txt"
OUT="${OUT}" MAP="${MAP}" ROBUSTNESS=1 scripts/label_gpu.sh
"${DOCKER[@]}" build/all/detectors/detector_features --frames "${OUT}/frames" --map "${MAP}" \
  --T-map-world "${OUT}/T_map_world.txt" --out "${OUT}/features.csv" --threads 8 --crop-radius 40
