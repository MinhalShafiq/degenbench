# GPU labeler equivalence (thresholds v7): PASS

Date: 2026-12-12. Thresholds: version 7, committed (bfd0659) before the GPU
labeler had labelled any real frame. Development data only.

## What was tested

`labeler/gpu` re-runs the Monte Carlo labels with the 200 x 2 registrations per
frame batched on the GPU (CuPy, kernels compiled at run time with NVRTC). Only
the registrations move:

- The offsets are bit-identical to the C++ `std::mt19937_64` draws.
- Preprocessing, the reference refinement and its convergence flag come from
  small_gicp 1.0.0 itself, through its Python bindings.
- The registrations re-implement small_gicp's point-to-plane ICP and GICP
  factors and its Levenberg-Marquardt loop. Nearest neighbours come from a
  hashed voxel grid and are exact within the correspondence radius.

The second moment, the thresholds and the agreement test are unchanged.

Unit tests (`labeler/gpu/tests`) cover synthetic room and corridor scenes:

- **Correspondences are exact.** For 200 registrations per solver, the GPU
  gets the same inlier counts and convergence flags as `small_gicp.align`.
- **Poses agree to under 2 mm.** Identical runs make up 196–200 of 200 in the
  room and 158–193 in the corridor.
- **The rest comes from summation order.** small_gicp adds per-point terms in
  sequence, while the GPU adds them in a fixed tree. Along a free direction
  each LM step is just under the 1 mm convergence tolerance, so a last-bit
  difference can shift convergence by one iteration.

## Result

Each run compares the GPU labels frame by frame with existing CPU labels.

| Run | Frames | ICP label match | GICP label match | Agreement flag match | Agreement rate CPU → GPU | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Laurel Caverns, v2 labels (shared reference) | 946 | 100% | 100% | 100% | 86.36% → 86.36% | PASS |
| Corridor01, v2 labels (shared reference) | 277 | 100% | 99.64% | 99.64% | 85.92% → 86.28% | PASS |
| Corridor01, per-solver reference (v6), every 4th frame | 70 | 100% | 98.57% | 98.57% | 88.57% → 90.00% | PASS |
| Bar (v7) | | ≥ 95% | ≥ 95% | ≥ 95% | change ≤ 2 points | |

The single mismatch in both Corridor01 runs is frame 112, GICP. Both
implementations start from the same reference pose, and the frame's largest
normalized eigenvalue is 0.998 on the CPU and 1.002 on the GPU, against a
threshold of 1. That is rounding at the boundary, not a different outcome.

**The GPU labeler replaces the CPU labeler from here on.** The CPU labeler
stays the reference implementation. Per-frame comparison files are in
`2026-12-12-gpu-labeler-equivalence/`.

## Problems found on the way

1. **The Python binding's `preprocess_points` always uses small_gicp's
   parallel voxel sampler.** That sampler keeps a slightly different point
   set from the sequential one the C++ labeler uses: 85,480 against 85,421
   points on the Corridor01 map. In the first comparison this moved frame
   48's reference by 1.4 mm and tipped one of its 200 samples into another
   basin, which changed the frame's GICP label. The GPU labeler now builds
   its preprocessing from the sequential pieces, and a regression test
   covers this.
2. **The reference refinement is not bit-reproducible when multi-threaded.**
   small_gicp's OpenMP reduction adds in a run-dependent order. With 4
   threads, eight refinements of the same frame gave five to eight different
   bit patterns; with one thread they were all identical. The C++ labeler
   refines with `--threads`, so the existing CPU labels carry the same
   last-bit nondeterminism. That contradicts the C++ code's claim of
   bit-reproducibility. The labels themselves are unaffected: every frame of
   these runs other than frame 112 matched. The GPU labeler refines
   single-threaded, and two runs of it give byte-identical output.

## Speed

All timings ran on the same laptop (RTX 2060, 12 CPU threads). An unrelated
CPU job used 8 of the threads during the GPU runs.

| Run | CPU labeler | GPU labeler |
| --- | --- | --- |
| Laurel Caverns, 946 frames | 9.7 min (12 threads, 2026-11-11) | 4.9 min |
| Corridor01, per-solver, 70 frames | 181 s (4 threads, sharing the CPU) | 26 s |

About 0.1 s per frame is GPU work. Most of the remainder is CPU-side:
single-threaded preprocessing, the two reference refinements, and Python
bookkeeping. That remainder now limits the speed. Moving the reference
refinement onto the GPU would change its numerics, so it would need its own
equivalence check.

## How to run

The GPU labeler runs on the host, not in the dev container. The container has
no GPU access until `nvidia-container-toolkit` is installed.

```
uv venv --python 3.11 ~/.venvs/degenbench-gpu
VIRTUAL_ENV=~/.venvs/degenbench-gpu uv pip install -r labeler/gpu/requirements.txt
OUT=data/derived/<sequence> MAP=<map.pcd> scripts/label_gpu.sh
```
