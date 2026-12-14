import zipfile

import numpy as np

from degenbench_converters.oxford_spires import convert, read_pcd_xyz


def _pcd(points: np.ndarray, binary: bool = True) -> bytes:
    n = len(points)
    head = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            "FIELDS x y z rgb normal_x\nSIZE 4 4 4 4 4\nTYPE F F F U F\nCOUNT 1 1 1 1 1\n"
            f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 1 2 3 1 0 0 0\nPOINTS {n}\n")
    if binary:
        rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4"), ("nx", "<f4")])
        rec["x"], rec["y"], rec["z"] = points.T
        rec["rgb"] = 0xFFFFFF
        return (head + "DATA binary\n").encode() + rec.tobytes()
    body = "".join(f"{x} {y} {z} 7 0.5\n" for x, y, z in points)
    return (head + "DATA ascii\n" + body).encode()


def test_read_pcd_binary_and_ascii_skip_extra_fields():
    pts = np.array([[1.0, 2.0, 3.0], [-4.5, 0.25, 9.0]])
    np.testing.assert_allclose(read_pcd_xyz(_pcd(pts, True)), pts)
    np.testing.assert_allclose(read_pcd_xyz(_pcd(pts, False)), pts)


def test_convert_keeps_base_frame_and_interpolates_ground_truth(tmp_path):
    gt = tmp_path / "gt-tum.txt"
    # base moves 1 m/s along x, yaw 0; ground truth at 25 Hz from t = 100 to 103.
    t = np.arange(100.0, 103.0001, 0.04)
    rows = np.column_stack([t, t - 100.0, np.zeros_like(t), np.zeros_like(t),
                            np.zeros_like(t), np.zeros_like(t), np.zeros_like(t), np.ones_like(t)])
    np.savetxt(gt, rows, fmt="%.9f")
    pts = np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, 3.0, 1.0]])  # middle one is within 0.5 m of the lidar
    zpath = tmp_path / "undist-clouds.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("undist-clouds/", "")
        for sec, nsec in ((99, 900000000), (100, 500000000), (100, 800000000), (101, 600000000), (104, 0)):
            zf.writestr(f"undist-clouds/cloud_{sec}_{nsec}.pcd", _pcd(pts))
    stats = convert(zpath, gt, tmp_path / "out", rate_hz=1.0)
    assert stats == {"clouds_seen": 5, "frames_written": 2, "skipped_no_ground_truth": 2, "skipped_empty": 0}
    lines = (tmp_path / "out" / "frames.csv").read_text().splitlines()
    first = [float(v) for v in lines[1].split(",")]
    second = [float(v) for v in lines[2].split(",")]
    assert abs(first[1] - 100.5) < 1e-6 and abs(first[2] - 0.5) < 1e-6 and first[9] == 2
    assert abs(second[1] - 101.6) < 1e-6 and abs(second[2] - 1.6) < 1e-6   # 100.8 skipped by the 1 Hz rate
    frame = np.fromfile(tmp_path / "out" / "frames" / "000000.bin", dtype="<f4").reshape(-1, 3)
    np.testing.assert_allclose(frame, pts[[0, 2]])
