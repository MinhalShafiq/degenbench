import struct

import numpy as np
import pytest

from degenbench_converters.las import read_las_xyz, write_ply_f64


def _las(path, points, point_format=1, record_len=28, version=(1, 2), scale=0.001, shift=(100.0, -50.0, 2.0)):
    head = bytearray(375 if version >= (1, 4) else 227)
    head[:4] = b"LASF"
    head[24], head[25] = version
    struct.pack_into("<H", head, 94, len(head))
    struct.pack_into("<I", head, 96, len(head))
    head[104] = point_format
    struct.pack_into("<H", head, 105, record_len)
    struct.pack_into("<I", head, 107, 0 if version >= (1, 4) else len(points))
    struct.pack_into("<3d", head, 131, scale, scale, scale)
    struct.pack_into("<3d", head, 155, *shift)
    if version >= (1, 4):
        struct.pack_into("<Q", head, 247, len(points))
    recs = bytearray()
    for p in points:
        ints = np.round((np.asarray(p) - shift) / scale).astype("<i4")
        recs += ints.tobytes() + bytes(record_len - 12)
    path.write_bytes(bytes(head) + bytes(recs))


@pytest.mark.parametrize("version,fmt,rlen", [((1, 2), 1, 28), ((1, 4), 6, 30)])
def test_read_las_scaled_coordinates(tmp_path, version, fmt, rlen):
    pts = np.array([[101.234, -49.5, 2.001], [99.0, -51.25, 7.5], [100.0, -50.0, 2.0]])
    _las(tmp_path / "m.las", pts, fmt, rlen, version)
    np.testing.assert_allclose(read_las_xyz(tmp_path / "m.las", chunk=2), pts, atol=1e-9)


def test_laz_is_refused(tmp_path):
    _las(tmp_path / "m.las", [[100.0, -50.0, 2.0]], point_format=1 | 0x80)
    with pytest.raises(ValueError, match="compressed"):
        read_las_xyz(tmp_path / "m.las")


def test_ply_round_trip(tmp_path):
    pts = np.array([[1.5, -2.25, 3.0], [4.0, 5.0, 6.125]])
    write_ply_f64(pts, tmp_path / "m.ply")
    data = (tmp_path / "m.ply").read_bytes()
    body = data[data.index(b"end_header\n") + 11:]
    np.testing.assert_array_equal(np.frombuffer(body, "<f8").reshape(-1, 3), pts)
