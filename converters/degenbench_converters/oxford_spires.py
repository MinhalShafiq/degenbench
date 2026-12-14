"""Oxford Spires frames for the labeler, from the dataset's undistorted clouds.

    python3 -m degenbench_converters.oxford_spires \
        --clouds undist-clouds.zip --gt gt-tum.txt --out OUT [--rate-hz 1.0]

The dataset's ground truth (processed/trajectory/gt-tum.txt, TUM, poses of the
`base` frame) was made by ICP of the clouds in processed/vilens-slam/
undist-clouds/ against the site's Leica RTC360 map. Those clouds are already
motion-undistorted and expressed in the `base` frame at their file stamp
(cloud_<sec>_<nsec>.pcd), so no extrinsic or deskewing is applied here: each
frame keeps its points in `base` and its pose is the ground truth interpolated
at the cloud stamp. The Hesai sits 0.124 m above `base`
(configs/sensor.yaml, T_base_lidar), so `--min-range` is measured from there.

Output layout matches extract_frames (frames/NNNNNN.bin float32 x y z,
frames.csv, extraction.yaml).
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
import yaml

from .poses import Trajectory, rot_to_quat

LIDAR_IN_BASE = np.array([0.0, 0.0, 0.124])
_NAME = re.compile(r"cloud_(\d+)_(\d+)\.pcd$")
_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
          ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def read_pcd_xyz(data: bytes) -> np.ndarray:
    """x, y, z of a PCD v0.7 file (DATA ascii or binary) as (N, 3) float64."""
    header = {}
    pos = 0
    while True:
        end = data.index(b"\n", pos)
        line = data[pos:end].decode("ascii").strip()
        pos = end + 1
        if not line or line.startswith("#"):
            continue
        key, *vals = line.split()
        header[key.upper()] = vals
        if key.upper() == "DATA":
            break
    fields, sizes, types = header["FIELDS"], header["SIZE"], header["TYPE"]
    counts = header.get("COUNT", ["1"] * len(fields))
    n = int(header["POINTS"][0])
    kind = header["DATA"][0].lower()
    if kind == "binary":
        dtype = np.dtype([(f, _TYPES[(t, int(s))]) if c == "1" else (f, _TYPES[(t, int(s))], (int(c),))
                          for f, s, t, c in zip(fields, sizes, types, counts)])
        arr = np.frombuffer(data, dtype=dtype, count=n, offset=pos)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(float)
    if kind == "ascii":
        cols = []
        for f, c in zip(fields, counts):
            cols += [f] * int(c)
        table = np.loadtxt(data[pos:].decode("ascii").splitlines(), ndmin=2)[:n]
        return table[:, [cols.index("x"), cols.index("y"), cols.index("z")]].astype(float)
    raise ValueError(f"unsupported PCD DATA {kind}")


def cloud_members(zf: zipfile.ZipFile) -> list[tuple[float, str]]:
    """(stamp, member name) of every cloud_<sec>_<nsec>.pcd, sorted by stamp."""
    out = []
    for name in zf.namelist():
        m = _NAME.search(name)
        if m:
            out.append((int(m.group(1)) + int(m.group(2)) * 1e-9, name))
    return sorted(out)


def convert(clouds: str | Path, gt: str | Path, out: str | Path, rate_hz: float = 1.0,
            min_range: float = 0.5, max_gt_gap: float = 0.3) -> dict:
    out = Path(out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    traj = Trajectory.from_tum(gt)
    stats = {"clouds_seen": 0, "frames_written": 0, "skipped_no_ground_truth": 0, "skipped_empty": 0}
    rows = []
    next_t = -np.inf
    with zipfile.ZipFile(clouds) as zf:
        for stamp, name in cloud_members(zf):
            stats["clouds_seen"] += 1
            if stamp < next_t:
                continue
            if not traj.covers(stamp, stamp, max_gt_gap):
                stats["skipped_no_ground_truth"] += 1
                continue
            pts = read_pcd_xyz(zf.read(name))
            keep = np.all(np.isfinite(pts), axis=1) & (np.linalg.norm(pts - LIDAR_IN_BASE, axis=1) >= min_range)
            pts = pts[keep]
            if len(pts) == 0:
                stats["skipped_empty"] += 1
                continue
            T = traj.interpolate([stamp])[0]
            idx = stats["frames_written"]
            pts.astype("<f4").tofile(out / "frames" / f"{idx:06d}.bin")
            rows.append([idx, stamp, *T[:3, 3], *rot_to_quat(T[:3, :3]), len(pts)])
            stats["frames_written"] += 1
            next_t = stamp + 1.0 / rate_hz - 1e-6
    with open(out / "frames.csv", "w", encoding="utf-8") as f:
        f.write("index,stamp,tx,ty,tz,qx,qy,qz,qw,num_points\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.9f}," + ",".join(f"{v:.9f}" for v in r[2:9]) + f",{r[9]}\n")
    meta = {"clouds": str(clouds), "gt": str(gt), "frame": "base (dataset ground-truth frame)",
            "config": {"rate_hz": rate_hz, "min_range": min_range, "max_gt_gap": max_gt_gap,
                       "min_range_origin_in_base": LIDAR_IN_BASE.tolist(), "deskew": "dataset (VILENS)"},
            "stats": stats}
    (out / "extraction.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clouds", required=True, help="processed/vilens-slam/undist-clouds.zip")
    p.add_argument("--gt", required=True, help="processed/trajectory/gt-tum.txt")
    p.add_argument("--out", required=True)
    p.add_argument("--rate-hz", type=float, default=1.0)
    p.add_argument("--min-range", type=float, default=0.5)
    p.add_argument("--max-gt-gap", type=float, default=0.3)
    a = p.parse_args(argv)
    s = convert(a.clouds, a.gt, a.out, a.rate_hz, a.min_range, a.max_gt_gap)
    print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
