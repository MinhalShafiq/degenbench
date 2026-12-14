# Newer College: preparation rules (fixed before any held-out sequence is processed)

Date: 2026-12-14. Thresholds: version 8. This note records every
data-dependent preparation decision for the Newer College sequences. It is
committed before any held-out sequence (Stairs, Cloister, Quad-Hard,
Maths-Medium, Maths-Hard) has been extracted, aligned or labelled. Only
development data (Quad-Easy) informed it.

## Inputs common to all sequences

| Item | Value |
| --- | --- |
| Bags | 2021 extension, `/os_cloud_node/points` (Ouster OS0-128, 10 Hz, `frame_id` `os_sensor`, per-point `t` in ns) |
| Ground truth | Dataset CSV converted to TUM (`degenbench_converters.newer_college`); `base` frame, one pose per scan |
| Clock | No `time_offset` step: the ground truth is the ICP pose of each of these scans |
| Frames | 1 Hz, deskewed, `--max-gt-gap 0.3` |
| Maps | New College `new-college-combined-5cm-v2.ply` (Collections 1 and 2) and Maths Institute `maths-institute.ply` (Collection 3), read directly |
| World to map | Identity. The ground truth is already in the map frame: every trajectory lies inside its map, and on Quad-Easy 99.4% of scan points fall within 0.5 m of the map at the ground-truth pose |
| Labeler | GPU labeler, `--crop-radius 40 --robustness 1 --reference per-solver` |

## Extrinsic (base -> LiDAR)

Two candidates came from the dataset's own files:

- **`os_sensor`:** the halo URDF, (-0.059, 0, 0.051) m with no rotation.
- **`os_lidar`:** `os_sensor` plus Ouster's `lidar_to_sensor_transform`.

On Quad-Easy, `os_sensor` placed 99.4% of points on the map and `os_lidar`
17.3%. The clouds are published in `os_sensor`, which confirms the former.

With the URDF value, the reference refinement on Quad-Easy was a constant
offset in the sensor frame:

| Component | Mean correction | Frame-to-frame std |
| --- | --- | --- |
| Translation x, y, z | +5.1, -1.1, +5.5 cm | 1.0, 1.4, 6.8 cm |
| Rotation x, y, z | -0.13, +0.78, -0.05 deg | 0.16, 0.23, 0.20 deg |

A constant offset is a calibration error, not a ground-truth error.

**Rule:** each collection's extrinsic is the URDF `base -> os_sensor`
composed with the mean sensor-frame correction over every frame of that
collection's development sequences.

- **Collection 1** (Quad-Easy, Quad-Medium, Quad-Hard, Stairs): estimated on
  Quad-Easy (188 frames). Stored in
  `labels/inputs/newer_college_extrinsics/collection1.yaml`.
- **Collection 3** (Maths-Easy, Maths-Medium, Maths-Hard): estimated on
  Maths-Easy (205 frames) by the same script, before any Maths held-out
  sequence was processed. Stored in
  `labels/inputs/newer_college_extrinsics/collection3.yaml`. The mean
  correction is (+0.7, +0.3, -4.5) cm and (+0.03, 0.00, +0.01) deg, with std
  (3.7, 2.2, 2.2) cm and (0.26, 0.33, 0.48) deg. That differs from
  Collection 1: the recordings are three months apart (April vs July 2021).
- **Collection 2** (Cloister) has no development sequence. It is the same
  device, so it uses the Collection 1 value.

Quad-Medium is also development data, but it is not used for the estimate:
the rule is fixed now, with the data in hand.

After the correction, Quad-Easy's mean residual is zero (under 1 mm,
0.01 deg). The median reference correction is 5.7 cm (90th percentile
10.9 cm), inside the v8 admission bound of 0.10 m. What remains is mainly
vertical: about ±7 cm, varying smoothly along the path (lag-1
autocorrelation 0.87 at 2 s), while x and y stay within 1-1.5 cm. A clock
error would show in x and y as well, at walking speed, so this is a
location-dependent vertical offset between the ground truth and the survey
map, plausibly ground level on the lawn.

## First development labels

Quad-Easy, 188 frames: both solvers agree on every frame, and every frame is
fully constrained (k = 0). That is expected in an open courtyard seen by a
128-beam LiDAR. The sequence contributes no free-direction examples.
