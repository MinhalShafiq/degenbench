"""Thin a large survey map to one point per voxel, streaming, to binary PLY (f64).

    python3 -m degenbench_converters.thin_map IN.pcd OUT.ply [--voxel 0.05]

For maps too large to load whole (Oxford Spires ships 1 cm maps of ~100 M
points). Reads binary PCD (any extra fields) or uncompressed LAS in chunks and
keeps the first point of every voxel. The labeler and the detectors voxelize the
result again at 0.2 m, so the 5 cm default only bounds memory; it matches the
resolution Newer College's maps are distributed at.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .las import read_las_xyz, write_ply_f64
from .oxford_spires import _TYPES


def _pcd_memmap(path: Path) -> np.ndarray:
    header = {}
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no DATA line")
            text = line.decode("ascii").strip()
            if not text or text.startswith("#"):
                continue
            key, *vals = text.split()
            header[key.upper()] = vals
            if key.upper() == "DATA":
                offset = f.tell()
                break
    if header["DATA"][0].lower() != "binary":
        raise ValueError(f"{path}: only binary PCD is streamed")
    fields, sizes, types = header["FIELDS"], header["SIZE"], header["TYPE"]
    counts = header.get("COUNT", ["1"] * len(fields))
    names = []
    for i, f_ in enumerate(fields):          # PCD allows repeated "_" padding fields
        names.append(f_ if f_ not in names else f"{f_}_{i}")
    dtype = np.dtype([(n, _TYPES[(t, int(s))]) if c == "1" else (n, _TYPES[(t, int(s))], (int(c),))
                      for n, s, t, c in zip(names, sizes, types, counts)])
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(int(header["POINTS"][0]),))


def _pack(cells: np.ndarray) -> np.ndarray:
    """One int64 per voxel; 21 bits per axis (+-1M voxels, 52 km at 5 cm)."""
    c = cells + (1 << 20)
    if np.any(c < 0) or np.any(c >= (1 << 21)):
        raise ValueError("map extent too large for the voxel size")
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def thin(points_chunks, voxel: float) -> np.ndarray:
    seen = np.empty(0, np.int64)     # sorted keys kept so far
    kept = []
    for xyz in points_chunks:
        xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
        keys = _pack(np.floor(xyz / voxel).astype(np.int64))
        uniq, first = np.unique(keys, return_index=True)
        fresh = ~np.isin(uniq, seen, assume_unique=True)
        sel = np.sort(first[fresh])
        kept.append(xyz[sel])
        seen = np.union1d(seen, uniq[fresh])
    return np.concatenate(kept) if kept else np.empty((0, 3))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map")
    p.add_argument("ply")
    p.add_argument("--voxel", type=float, default=0.05)
    p.add_argument("--chunk", type=int, default=10_000_000)
    a = p.parse_args(argv)
    src = Path(a.map)
    if src.suffix.lower() == ".las":
        xyz = read_las_xyz(src)
        chunks = (xyz[i:i + a.chunk] for i in range(0, len(xyz), a.chunk))
        total = len(xyz)
    else:
        mm = _pcd_memmap(src)
        total = len(mm)
        chunks = (np.stack([mm["x"][i:i + a.chunk], mm["y"][i:i + a.chunk], mm["z"][i:i + a.chunk]], 1)
                  .astype(float) for i in range(0, total, a.chunk))
    pts = thin(chunks, a.voxel)
    write_ply_f64(pts, a.ply)
    print(f"{total} -> {len(pts)} points at {a.voxel} m, min {pts.min(0).round(2)}, max {pts.max(0).round(2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
