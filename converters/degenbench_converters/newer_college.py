"""Newer College (2021 extension) ground truth and extrinsics for extract_frames.

    python3 -m degenbench_converters.newer_college --gt gt-nc-stairs.csv --out-dir DIR

Writes DIR/gt_tum.txt (TUM: stamp x y z qx qy qz qw) from the dataset's
`sec,nsec,x,y,z,qx,qy,qz,qw` CSV, and two candidate extrinsics, each as a YAML
with a 4x4 `T_gt_lidar` (the ground truth is the `base` frame):

- extrinsic_os_sensor.yaml: base -> os_sensor, a translation of
  (-0.059, 0, 0.051) m with no rotation (halo_description, urdf/halo.urdf,
  joint base_to_ouster);
- extrinsic_os_lidar.yaml: base -> os_sensor -> os_lidar, adding the Ouster
  lidar_to_sensor_transform (180 deg yaw, +36.18 mm in z;
  beam_intrinsics_os0-128.json).

Which frame /os_cloud_node/points uses is settled by map fit, as for every
sequence (labels/inputs/*.yaml records the choice).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

T_BASE_OS_SENSOR = np.array([[1.0, 0, 0, -0.059], [0, 1.0, 0, 0], [0, 0, 1.0, 0.051], [0, 0, 0, 1.0]])
T_OS_SENSOR_OS_LIDAR = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 1.0, 0.03618], [0, 0, 0, 1.0]])


def read_gt(path: str | Path) -> np.ndarray:
    """(N, 8) rows [stamp, x, y, z, qx, qy, qz, qw], stamp = sec + nsec * 1e-9."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            v = line.split(",")
            # Keep full nanosecond precision: add the integer seconds last.
            rows.append([int(v[0]) + int(v[1]) * 1e-9] + [float(x) for x in v[2:9]])
    return np.array(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gt = read_gt(a.gt)
    np.savetxt(out / "gt_tum.txt", gt, fmt="%.9f", header="timestamp tx ty tz qx qy qz qw")
    for name, T in (("os_sensor", T_BASE_OS_SENSOR), ("os_lidar", T_BASE_OS_SENSOR @ T_OS_SENSOR_OS_LIDAR)):
        (out / f"extrinsic_{name}.yaml").write_text(yaml.safe_dump({"T_gt_lidar": T.tolist()}), encoding="utf-8")
    print(f"{len(gt)} poses, {gt[0, 0]:.3f} .. {gt[-1, 0]:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
