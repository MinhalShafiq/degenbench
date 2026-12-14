"""LAS point cloud to binary PLY (float64 x y z), for maps shipped as .las.

    python3 -m degenbench_converters.las IN.las OUT.ply

Reads uncompressed LAS 1.0-1.4, any point data record format (X, Y, Z are the
first three int32 of every record); compressed LAZ is refused. The labeler's
map tools read the PLY (labeler/src/io.cpp).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


def read_las_xyz(path: str | Path, chunk: int = 5_000_000) -> np.ndarray:
    with open(path, "rb") as f:
        head = f.read(375)
        if head[:4] != b"LASF":
            raise ValueError(f"{path}: not a LAS file")
        major, minor = head[24], head[25]
        offset_to_points = struct.unpack_from("<I", head, 96)[0]
        point_format = head[104]
        if point_format & 0xC0:
            raise ValueError(f"{path}: compressed (LAZ) point data is not supported")
        record_len = struct.unpack_from("<H", head, 105)[0]
        count = struct.unpack_from("<I", head, 107)[0]
        if (major, minor) >= (1, 4) and count == 0:
            count = struct.unpack_from("<Q", head, 247)[0]
        scale = np.array(struct.unpack_from("<3d", head, 131))
        shift = np.array(struct.unpack_from("<3d", head, 155))
        out = np.empty((count, 3))
        f.seek(offset_to_points)
        done = 0
        while done < count:
            n = min(chunk, count - done)
            buf = np.frombuffer(f.read(n * record_len), dtype=np.uint8).reshape(n, record_len)
            xyz = buf[:, :12].copy().view("<i4").reshape(n, 3)
            out[done:done + n] = xyz * scale + shift
            done += n
    return out


def write_ply_f64(points: np.ndarray, path: str | Path) -> None:
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
                 "property double x\nproperty double y\nproperty double z\nend_header\n").encode("ascii"))
        f.write(np.ascontiguousarray(points, dtype="<f8").tobytes())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("las")
    p.add_argument("ply")
    a = p.parse_args(argv)
    pts = read_las_xyz(a.las)
    write_ply_f64(pts, a.ply)
    print(f"{len(pts)} points, min {pts.min(0).round(2)}, max {pts.max(0).round(2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
