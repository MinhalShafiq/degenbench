# DegenBench labels

Per-frame LiDAR registration degeneracy labels for public datasets. Labels only:
the raw data must be downloaded from each dataset's own site.

## v0.4 (2026-12-14): adds Newer College (Ouster OS0-128), admission check (thresholds v8)

[v0.4](v0.4) contains the four SubT-MRS sequences of v0.3, unchanged, plus
eight Newer College sequences
([results](../docs/results/2026-12-14-newer-college-held-out.md)).

**Newer College labels are CC BY-NC-SA 4.0, the dataset's own license,** not
Apache-2.0: they derive from the dataset.

A sequence is **admitted** when its median reference correction (ground truth
to map) is at most 0.10 m. Only admitted sequences count toward calibration
and pass conditions.

| Sequence | Role | Frames | Admitted | Agreement | Consensus frames with free directions |
| --- | --- | --- | --- | --- | --- |
| [SubT-MRS Laurel Caverns](v0.4/subt_mrs/laurel_caverns_handheld3) | development | 946 | no (0.182 m) | 87.2% | 29 |
| [SubT-MRS Corridor01](v0.4/subt_mrs/corridor01) | development | 277 | yes | 92.3% | 30 |
| [SubT-MRS Floor01](v0.4/subt_mrs/floor01) | development | 413 | yes | 81.0% | 4 |
| [SubT-MRS Corridor02](v0.4/subt_mrs/corridor02) | development | 820 | no (0.529 m) | 21.4% | 42 |
| [Newer College Quad-Easy](v0.4/newer_college/quad_easy) | development | 188 | yes | 100% | 0 |
| [Newer College Quad-Medium](v0.4/newer_college/quad_medium) | development | 182 | yes | 98.9% | 0 |
| [Newer College Maths-Easy](v0.4/newer_college/math_easy) | development | 205 | yes | 100% | 0 |
| [Newer College Quad-Hard](v0.4/newer_college/quad_hard) | held out | 178 | yes | 98.9% | 0 |
| [Newer College Cloister](v0.4/newer_college/cloister) | held out | 266 | yes | 100% | 0 |
| [Newer College Maths-Medium](v0.4/newer_college/math_medium) | held out | 167 | yes | 100% | 0 |
| [Newer College Maths-Hard](v0.4/newer_college/math_hard) | held out | 232 | no (0.108 m) | 100% | 0 |
| [Newer College Stairs](v0.4/newer_college/stairs) | held out | 113 | no (2.695 m; map lacks the stairwell) | 18.6% | 0 |

**Every Newer College frame is fully constrained.** These sequences test
label agreement and detector false alarms. They do not test whether a
detector catches degeneracy.

## v0.3 (2026-12-12): per-solver references (thresholds v6), adds SubT-MRS Corridor02 (held out)

[v0.3](v0.3/subt_mrs) relabels the three earlier sequences under thresholds v6.
Each solver is now probed around the ground truth refined with that same
solver. Laurel Caverns, Corridor01 and Floor01 were labelled with the GPU
labeler, which passed the thresholds-v7 equivalence test against the CPU
labeler ([results](../docs/results/2026-12-12-gpu-labeler-equivalence.md)).
Corridor02 comes from the CPU labeler, run before the GPU labeler existed.

| Sequence | Role | Frames | Consensus | Disputed | Unreliable reference | Agreement | Consensus frames with free directions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Laurel Caverns](v0.3/subt_mrs/laurel_caverns_handheld3) | development | 946 | 817 | 120 | 9 | 87.2% | 29 |
| [Corridor01](v0.3/subt_mrs/corridor01) | development | 277 | 227 | 19 | 31 | 92.3% | 30 |
| [Floor01](v0.3/subt_mrs/floor01) | development | 413 | 315 | 74 | 24 | 81.0% | 4 |
| [Corridor02](v0.3/subt_mrs/corridor02) | held out | 820 | 159 | 584 | 77 | 21.4% | 42 |

**Corridor02's labels are not geometric.** Its ground truth drifts by up to
about 2 m relative to the map. Its consensus free directions sit on the frames
the ground truth fits worst, and every detector sees those frames as well
constrained ([results](../docs/results/2026-12-12-subt-mrs-corridor02-held-out.md)).
Do not use Corridor02 to evaluate detectors.

**Laurel Caverns' consensus free labels remain unreliable,** as in v0.1.

Corridor01 is currently the only sequence whose free labels are known to be
geometric.

## v0.2 (2026-11-12): adds SubT-MRS Floor01 (held out under thresholds v5)

[v0.2](v0.2/subt_mrs) contains the two v0.1 sequences, rebuilt with the same
labels under thresholds v5 (Corridor01 is now development), plus Floor01:

| Sequence | Role | Frames | Consensus | Disputed | Unreliable reference | Consensus frames with free directions |
| --- | --- | --- | --- | --- | --- | --- |
| [SubT-MRS Floor01](v0.2/subt_mrs/floor01) | held out | 413 | 184 | 208 | 21 | 1 |

**Floor01 agreement is 44.6%.** Most disagreements are ICP reporting a free
vertical axis. That comes from a bias, not a degeneracy: ICP's minimum sits
14–20 cm from the GICP-refined reference
([results](../docs/results/2026-11-12-subt-mrs-floor01-held-out.md)).
Floor01's ICP results and disputed frames are therefore not evidence of
degeneracy.

## v0.1 (2026-11-12): fallback release, preview

| Sequence | Role | Frames | Consensus | Disputed | Unreliable reference | Consensus frames with free directions |
| --- | --- | --- | --- | --- | --- | --- |
| [SubT-MRS Corridor01](v0.1/subt_mrs/corridor01) | held out | 277 | 223 | 38 | 16 | 30 (tx 23, ty 7) |
| [SubT-MRS Laurel Caverns Handheld3](v0.1/subt_mrs/laurel_caverns_handheld3) | development | 946 | 810 | 127 | 9 | 35 |

**Status: the labels do not meet their own pre-registered quality bar.** The
two registration solvers agree on 85.9% of held-out frames against a pass
condition of 90% ([results](../docs/results/2026-11-11-subt-mrs-corridor01-thresholds-v2.md)).
This release follows the fallback planned for that case: every frame keeps
both solvers' results and continuous errors, frames are classified by status,
and the leaderboard scores detectors on consensus frames only. The rules were
fixed in [`thresholds.yaml`](../leaderboard/thresholds.yaml) version 3 before
any detector was scored. The pre-registered visual spot check of 50 frames also
fails (26 of 37 judgeable consensus frames plausible against 90%,
[results](../docs/results/2026-11-12-label-spot-check.md)). On Corridor01 18 of
20 are plausible. On Laurel Caverns, none of the consensus-free labels is
plausible: **treat Laurel Caverns' free labels as unreliable.** This release
remains a preview.

The agreement rate in each `meta.yaml` excludes unreliable-reference frames
(Corridor01 85.4%), so it differs slightly from the 85.9% computed over all
frames in the results document.

## What a label means

For each frame, the scan is registered to the survey map from 200 random
initial offsets (uniform, +-0.2 m and +-4 deg per axis) around a reference pose,
with point-to-plane ICP and with GICP. The second moment of the final 6-D
errors, in threshold-normalized coordinates (t / 0.10 m, r / 2 deg), is
eigendecomposed. A direction is **degenerate (free)** when its eigenvalue
exceeds 1, i.e. the registration error along it is RMS-larger than 0.10 m or
2 deg. The reference pose is the ground truth refined by GICP against the map.

Coordinates are the LiDAR sensor frame, order `tx ty tz rx ry rz`.

## Frame status

| Status | Meaning | Scored |
| --- | --- | --- |
| `consensus` | Reference refinement converged; both solvers find a free subspace of the same dimension, at most 15 deg apart | Headline |
| `disputed` | Refinement converged; solvers disagree | Separately, against each solver |
| `unreliable_reference` | Refinement did not converge | No |

The consensus subspace of dimension k is spanned by the top-k eigenvectors of
(P_icp + P_gicp) / 2, the mean of the solvers' orthogonal projectors.

## Files per sequence

- `labels.csv`: one row per frame.
  - `index`, `stamp` (bag time, seconds), `status`, `k` and `consensus_axes` (consensus frames only)
  - `{icp,gicp}_k`, `{icp,gicp}_axes`, `subspace_angle_deg`
  - `{icp,gicp}_eig0..5`: normalized eigenvalues, ascending
  - `{icp,gicp}_rms_{tx..rz}`: RMS final error per axis, in metres or radians
  - `coverage`, `map_points`, `refine_converged`, `refine_trans_m`, `refine_rot_deg`: reference-pose quality
  - Corridor01 only: `robust_*`, the same probe with the wider +-0.5 m / +-5 deg offsets (secondary, not a label)
- `subspaces.csv`: `index,source,k,v00..v55`. Here `source` is `icp`, `gicp` or
  `consensus`, and columns `v{c}{r}` for c < k hold the basis, as column c and row r.
- `meta.yaml`: source bags and topic, time offset, extrinsic, world-to-map
  transform, label definition, summary and SHA-256 checksums of both CSVs.
  [`inputs/`](inputs) holds the hand-written part.

An axis counts as free for the per-direction metrics when the subspace
projector's diagonal entry exceeds 0.5. `consensus_axes` uses this rule.

## Scoring a detector

Write one row per frame, `index,k,v00,...,v55`, with the predicted degenerate
subspace in the same normalized coordinates (columns c >= k may be empty).

```bash
cd leaderboard
python3 -m degenbench_leaderboard.score --labels ../labels/v0.1/subt_mrs/corridor01 \
    --predictions my_detector.csv --out score.yaml
```

Output metrics:
- consensus frames: subspace error (mean, median, share within 15 deg), frame
  detection, per-direction precision/recall/F1, micro-averaged F1
- disputed frames: subspace error against each solver

A missing prediction counts as "no degeneracy".

Most frames are well constrained. A detector that never reports degeneracy
already matches 86.6% of Corridor01 consensus frames, with frame-detection F1 of 0.
Read the subspace match rate together with the F1 scores.

## Reproducing

Reference poses are not published: they derive from the dataset's ground
truth. They are regenerated locally from the downloaded data, using the
converters (`extract_frames`, `time_offset`, `handeye`, `map_align`) with the
parameters in `meta.yaml`, followed by the labeler (`label_sequence`, or from v0.3 the GPU labeler via
`scripts/label_gpu.sh`, as `meta.yaml` records).
`leaderboard/degenbench_leaderboard/release.py` builds the release
directory and checks that its recomputed solver agreement matches the
labeler's frame by frame.
