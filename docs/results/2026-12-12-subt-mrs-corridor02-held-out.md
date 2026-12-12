# Held-out round 3: SubT-MRS Corridor02 (labels v0.3, leaderboard v0.3)

Date: 2026-12-12. Thresholds: version 6 (one reference pose per solver),
committed (9aea52f) before any Corridor02 data was processed. Version 7 adds
only the GPU labeler and its equivalence test
([results](2026-12-12-gpu-labeler-equivalence.md)).

Roles in this round:

- **Held out:** Corridor02, and FusionPortableV2 `ugv_campus00`, which is not
  yet labelled (see the end).
- **Development:** Laurel Caverns, Corridor01, and Floor01, which motivated v6.

## Inputs and preparation

| Item | Value |
| --- | --- |
| Sequence | SubT-MRS Corridor02, one ROS 1 bag |
| LiDAR | Velodyne VLP-16, `PointCloud2` on `/velodyne_points` (per-point `time` in seconds) |
| Ground truth | Challenge Corridor02 trajectory (SuperLoc) |
| Map | `corridor02.pcd` |
| Frames | 820 at 1 Hz; 663 scans skipped at ground-truth gaps |
| Clock | `time_offset`: +5.5 ms, correlation 0.975 |
| Extrinsic | Identity, chosen by map fit: 66.4% inliers within 0.3 m, against 21.5% for hand-eye (yaw −2.7 ± 2.5°) |
| World to map | Yaw 32.44°, t = (177.05, 202.03, −5.01) m; 66.4% inliers (5 m shift 45.6%, 20 m shift 28.4%) |
| Labeler | CPU `label_sequence --crop-radius 40 --reference per-solver` (v6), the result of record |

## Labels: solver agreement — FAIL

**Agreement is 159 of 743 reliable-reference frames (21.4%), against a pass
condition of 90%.** 77 further frames have an unreliable reference. Most
disagreements are GICP reporting free translation directions that ICP does
not. The commonest patterns are tx+ty (169 frames) and tx alone (111 frames).

**Confound: the ground truth drifts relative to the map.** The refinement
moves each frame's ground-truth pose onto the map (median 0.53 m, 90th
percentile 1.9 m). The correction varies smoothly along the sequence: about
2.2 m at the start, 0.15 m in the middle and 0.9 m at the end. So a single
rigid world-to-map alignment fits only part of the trajectory.

Agreement tracks this drift. It is about 0% where the correction exceeds 1 m,
and 24–58% where it is under 0.2 m. The proposal named this risk: SubT-MRS
ground truth in degraded sections partly comes from odometry. Corridor02's
trajectory also comes from a different source (SuperLoc) from the other
sequences.

Secondary checks, which do not change the result:

| Run | Agreement (reliable frames) |
| --- | --- |
| v6 on the CPU (result of record) | 21.4% |
| v6 on the GPU labeler (reproduction) | 21.3% |
| v5-style shared GICP reference, GPU | 17.0% |

The per-solver reference helps a little, but the drift dominates.

## Development: v6 on the earlier sequences

All three development sequences were relabelled under v6 with the GPU
labeler.

| Sequence | v2/v5 (shared reference) | v6 (per-solver) |
| --- | --- | --- |
| Laurel Caverns (946 frames) | 86.4% | 87.2% |
| Corridor01 (277 frames) | 85.4% | **92.3%** |
| Floor01 (413 frames) | 46.9% | 81.0% |

- **Floor01:** the bias that motivated v6 is largely gone. In v5, 157 frames
  had ICP reporting a free vertical axis; the remaining disagreements are now
  mixed (38 GICP 1 / ICP 0, 26 ICP 1 / GICP 0).
- **Corridor01:** the first sequence above the 90% bar. It is development
  data, so this does not count toward the pass condition.

## Leaderboard v0.3

Calibration pooled the three development sequences: Laurel Caverns,
Corridor01 and Floor01.

| Detector | Calibrated τ | Corridor01 F1 | Floor01 F1 | Laurel F1 |
| --- | --- | --- | --- | --- |
| Frame-independent metric | 0.0121 (published 0.01) | 0.967 | 0.000 | 0.000 |
| Minimum eigenvalue | 15.02 | 0.966 | 0.143 | 0.000 |
| Condition number | 5831 | 0.967 | 0.000 | 0.000 |
| X-ICP | 0.103 | 0.966 | 0.000 | 0.000 |
| DCReg | 30.6 | 0.277 | 0.016 | 0.012 |

The calibrated thresholds are essentially those of v0.2. The
frame-independent metric again calibrates close to its published value.

**On held-out Corridor02, the four detectors that work on Corridor01 report no
degeneracy on any consensus frame.** They catch none of the 42 frames
labelled free, and raise no false alarms. The F1 score is 0.

That outcome reflects the labels, not the detectors. The detectors see
Corridor02's labelled-free frames as no weaker than its constrained frames:

| Sequence | Median weakest generalized eigenvalue (frame-independent metric), labelled free | Same, labelled constrained | Labelled-free frames below τ = 0.01 |
| --- | --- | --- | --- |
| Corridor01 | 0.0062 | 0.0613 | 28 / 30 |
| Corridor02 | 0.0873 | 0.0892 | 0 / 42 |

The labelled-free frames on Corridor02 are the ones the ground truth fits
worst: their median correction is 0.34 m, and 43% of them exceed 0.5 m,
against 5% of the constrained frames. Their free directions are drift
artefacts, the same failure class as Laurel Caverns' convergence failures.
**Corridor02 therefore cannot rank detectors.**

DCReg and X-ICP at their published thresholds score F1 0.27–0.37 on
Corridor02. That comes from flagging many frames (32–38 false alarms) against
non-geometric labels, so it is not evidence for them either.

Full results: `leaderboard/results/2026-12-12-leaderboard-v0.3.yaml`.

## Pass conditions

| Condition | Status |
| --- | --- |
| Labels: solver agreement ≥ 90% on held-out data | **FAIL**: Corridor02 21.4%, confounded by ground-truth drift |
| Labels: visual spot check | FAIL (v0.1 labels, 2026-11-12); not repeated |
| Leaderboard: 3 datasets, 2 LiDAR types | Not met: 1 dataset (SubT-MRS), 1 LiDAR type (VLP-16) |

## What this says about the benchmark

Every held-out sequence so far has exposed a failure that was not geometric:

- **Corridor01:** a solver-dependent basin.
- **Floor01:** a solver bias, now fixed by v6.
- **Corridor02:** ground-truth drift.

The labels are only as good as the ground truth's local accuracy. A frame
whose ground truth must move more than the label threshold (0.10 m) to fit the
map is not a frame on which degeneracy can be labelled from that ground
truth.

A candidate rule for a future version, still to be pre-registered and tested
on unseen data: mark such frames unreliable by the size of the reference
correction, not only by whether the refinement converged. On Corridor02 a
0.5 m cut would remove 43% of the false free labels and 5% of the others.

## Not yet done: FusionPortableV2 `ugv_campus00` (held out, not labelled)

This is the first Ouster OS1-128 sequence. Preparation:

| Item | Value |
| --- | --- |
| Clock | −4.4 ms, correlation 0.997 |
| Extrinsic | Hand-eye yaw −75.8 ± 0.9°, against −85.4° estimated on `ugv_parking02` |
| World to map | Best candidate yaw −72.95°: 49.5% inliers within 0.3 m, 31.4% at a 5 m shift, 24.8% at 20 m. A second distinct candidate (73°) scored 16.6%; four near-duplicates of a third were skipped. |

This alignment discriminates weakly, so before labelling I checked the ground
truth's fit to the map frame by frame. The check produces no labels: it
refines the ground-truth pose with GICP and measures coverage (every 3rd frame,
106 frames):

| Check | Result |
| --- | --- |
| Refinement converged | 106 of 106 frames |
| Scan points within 0.5 m of the map | median 76% at the ground truth, 94% after refinement |
| Correction (translation) | median 0.41 m, 90th percentile 0.90 m |
| Correction (rotation) | median 1.8° |

**The map covers the route, but the ground truth does not fit it within the
label tolerance.**

- In the sensor frame, pitch carries a constant +1.45 ± 0.44° offset. That
  looks like an extrinsic error and could be corrected.
- Yaw (std 1.7°) and translation (std 0.3–0.4 m per axis) vary from frame
  to frame, as on Corridor02.

Labelled now, this sequence would repeat Corridor02's confound, so it is held
back. It stays unlabelled and unseen by any label decision.
