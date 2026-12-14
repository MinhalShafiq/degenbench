#!/usr/bin/env bash
# One Newer College (2021) sequence end to end, on the host, under the rules in
# docs/results/2026-12-14-newer-college-preparation.md:
# ground truth -> TUM, frames (1 Hz, deskewed) with the collection's refined
# extrinsic, identity world-to-map, GPU labels, detector features.
#
#   SEQ=stairs GT=data/newer_college/gt/gt-nc-stairs.csv BAGS="data/newer_college/bags/stairs.bag" \
#     MAP=data/newer_college/map/new-college-combined-5cm-v2.ply \
#     EXTRINSIC=labels/inputs/newer_college_extrinsics/collection1.yaml \
#     scripts/prepare_newer_college.sh
set -euo pipefail
: "${SEQ:?}" "${GT:?}" "${BAGS:?}" "${MAP:?}" "${EXTRINSIC:?}"
OUT="${OUT:-data/derived/nc/${SEQ}}"
cd "$(dirname "$0")/.."
DOCKER=(docker run --rm -u "$(id -u):$(id -g)" -v "${PWD}:/ws" -w /ws -e PYTHONPATH=/ws/converters degenbench-dev:latest)

mkdir -p "${OUT}"
"${DOCKER[@]}" python3 -m degenbench_converters.newer_college --gt "${GT}" --out-dir "${OUT}"
bags=()
for b in ${BAGS}; do bags+=("${b}"); done
"${DOCKER[@]}" python3 -m degenbench_converters.extract_frames --bag "${bags[@]}" \
  --gt "${OUT}/gt_tum.txt" --extrinsic "${EXTRINSIC}" --out "${OUT}/frames" --max-gt-gap 0.3
printf '1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n' > "${OUT}/T_map_world.txt"
OUT="${OUT}" MAP="${MAP}" ROBUSTNESS=1 scripts/label_gpu.sh
"${DOCKER[@]}" build/all/detectors/detector_features --frames "${OUT}/frames" --map "${MAP}" \
  --T-map-world "${OUT}/T_map_world.txt" --out "${OUT}/features.csv" --threads 8 --crop-radius 40
