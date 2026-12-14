# Held-out round 4: Newer College (labels v0.4, leaderboard v0.4)

Date: 2026-12-14. Thresholds: version 8, committed (f79717f) before any
Newer College data was processed. The preparation rules
([preparation](2026-12-14-newer-college-preparation.md)) were committed from
development data before any held-out sequence was processed: a460db4 for
Collection 1 and 47c345f for Collection 3.

Newer College adds the second LiDAR type: a handheld Ouster OS0-128 (128
beams, 90 deg vertical field of view). Its ground truth is ICP of every scan
against the same Leica survey map that the labels use.

## Labels

Agreement is computed on reliable-reference frames. Admission (v8) requires
a median reference correction of at most 0.10 m.

| Sequence | Role | Frames | Median correction | Admitted | Agreement | Consensus free directions |
| --- | --- | --- | --- | --- | --- | --- |
| Quad-Easy | development | 188 | 0.058 m | yes | 100% | 0 |
| Quad-Medium | development | 182 | 0.047 m | yes | 98.9% | 0 |
| Maths-Easy | development | 205 | 0.036 m | yes | 100% | 0 |
| **Quad-Hard** | **held out** | 178 | 0.035 m | yes | **98.9%** | 0 |
| **Cloister** | **held out** | 266 | 0.074 m | yes | **100%** | 0 |
| **Maths-Medium** | **held out** | 167 | 0.069 m | yes | **100%** | 0 |
| Maths-Hard | held out | 232 | 0.108 m | **no** | 100% | 0 |
| Stairs | held out | 113 | 2.695 m | **no** | 18.6% (43 reliable) | 0 |

**Solver agreement on admitted held-out sequences: 98.9-100% against the 90%
pass condition: PASS.** This is the first held-out pass. The four
disagreeing frames, in Quad-Medium and Quad-Hard, are all GICP reporting one
free direction where ICP reports none.

**The pass says less than it seems.** Every agreeing Newer College frame is
fully constrained (k = 0). With 128 beams and a 90 deg vertical field of
view, none of these scenes leaves a direction free at the probe's scale
(+-0.2 m, +-4 deg), even the cloister's corridors. The labels agree because
the geometry is easy. Agreement on degenerate frames is still tested only by
SubT-MRS Corridor01 (development).

**Two sequences are not admitted.**

- **Stairs:** the survey map does not include the stairwell's interior. At
  the ground-truth poses only 20% of scan points lie within 0.5 m of the map,
  and mid-climb there is no map point within 2 m. The ground truth cannot have
  come from this map, at least not from its published 5 cm version.
- **Maths-Hard:** its median correction, 0.108 m, is just over the bound. The
  rule was fixed in advance, so it applies as written.

Both are released and flagged. Neither counts toward any pass condition.

## Leaderboard v0.4

Calibration used the admitted development sequences: Corridor01, Floor01,
Quad-Easy, Quad-Medium and Maths-Easy. Laurel Caverns and Corridor02 are
excluded by admission.

| Detector | Calibrated τ (published) | Development F1 | Corridor01 F1 | False alarms on admitted held-out frames (Quad-Hard / Cloister / Maths-Medium) |
| --- | --- | --- | --- | --- |
| Frame-independent metric | 0.0102 (0.01) | 0.918 | 0.966 | 0/176, 0/266, 0/167 |
| X-ICP | 0.102 (1) | 0.918 | 0.966 | 0/176, 0/266, 0/167 |
| Condition number | 5831 (-) | 0.921 | 0.967 | 0/176, 0/266, 0/167 |
| Minimum eigenvalue | 14.6 (-) | 0.800 | 0.966 | 0/176, 0/266, 0/167 |
| DCReg | 30.6 (10-50) | 0.155 | 0.277 | 0/176, 13/266, 0/167 |

- **No false alarms on the new LiDAR.** The four detectors that work on
  Corridor01 raise none on the 609 admitted held-out frames, using thresholds
  calibrated mostly on VLP-16 data. DCReg raises 13 on Cloister at its
  calibrated threshold, and 2-34 per sequence at its published thresholds.
- **The frame-independent metric's calibration matches its paper.** For the
  third round running, it calibrates to its published threshold: 0.0102
  against 0.01.
- **Recall cannot be measured on held-out data yet.** No admitted held-out
  frame has a consensus free direction.

Full results: `leaderboard/results/2026-12-14-leaderboard-v0.4.yaml`.

## Pass conditions

| Condition | Status |
| --- | --- |
| Labels: solver agreement >= 90% on held-out data | **PASS** on admitted held-out sequences (98.9-100%), all fully constrained |
| Labels: visual spot check (50 frames) | FAIL on v0.1 (2026-11-12); not repeated since |
| Leaderboard: >= 5 detectors | met (5) |
| Leaderboard: >= 3 datasets | **not met:** 2 admitted (SubT-MRS, Newer College) |
| Leaderboard: >= 2 LiDAR types | **met:** Velodyne VLP-16, Ouster OS0-128 |

## What this round shows

Ground truth registered against the survey map removes the failure seen in
rounds 2 and 3: six of eight Newer College sequences fit the map to within a
median of 7.4 cm. The label definition holds on a second LiDAR type.

What the benchmark still lacks is held-out degeneracy. The only frames
confirmed degenerate are in one development sequence (Corridor01: 30
consensus frames, free along the corridor axis). The next dataset should
combine a survey-registered ground truth with geometry that leaves
directions free at the probe's scale for a 16-128 beam LiDAR: long
featureless tunnels or corridors, or open fields.
