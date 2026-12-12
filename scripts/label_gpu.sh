#!/usr/bin/env bash
# Label step of prepare_sequence.sh on the GPU (thresholds v7), run on the host.
#
#   OUT=data/derived/corridor02 MAP=data/subt_mrs/map/corridor02.pcd \
#     [CROP=40] [REFERENCE=per-solver] [ROBUSTNESS=0] [LABELS=labels.csv] \
#     [VENV=~/.venvs/degenbench-gpu] \
#     scripts/label_gpu.sh
#
# Needs a CUDA GPU and the packages in labeler/gpu/requirements.txt (in VENV).
# The map is voxelized by the C++ map_to_bin in the dev container (0.2 m, f64),
# so both labelers start from identical map points. Writes ${OUT}/${LABELS} and
# its _subspaces.csv in the same format as label_sequence.
set -euo pipefail

: "${OUT:?}" "${MAP:?}"
CROP="${CROP:-40}"
REFERENCE="${REFERENCE:-per-solver}"
ROBUSTNESS="${ROBUSTNESS:-0}"
LABELS="${LABELS:-labels.csv}"
VENV="${VENV:-${HOME}/.venvs/degenbench-gpu}"
BUILD="${BUILD:-build/all}"
cd "$(dirname "$0")/.."

if [ ! -f "${OUT}/map_f64.bin" ]; then
  docker run --rm -u "$(id -u):$(id -g)" -v "${PWD}:/ws" -w /ws degenbench-dev:latest \
    "${BUILD}/labeler/map_to_bin" "${MAP}" "${OUT}/map_f64.bin" 0.2 f64
fi
PYTHONPATH="${PWD}/labeler/gpu" "${VENV}/bin/python" -m degenbench_gpu.label_sequence \
  --frames "${OUT}/frames" --map-bin "${OUT}/map_f64.bin" \
  --T-map-world "${OUT}/T_map_world.txt" --out "${OUT}/${LABELS}" \
  --crop-radius "${CROP}" --reference "${REFERENCE}" --robustness "${ROBUSTNESS}"
