import numpy as np

from degenbench_converters.thin_map import main, thin


def test_thin_keeps_first_point_per_voxel_across_chunks():
    a = np.array([[0.01, 0.01, 0.01], [0.02, 0.03, 0.04], [1.0, 1.0, 1.0], [np.nan, 0, 0]])
    b = np.array([[0.04, 0.0, 0.0], [-0.01, 0.0, 0.0], [1.01, 1.02, 1.03]])
    out = thin(iter([a, b]), 0.05)
    np.testing.assert_array_equal(out, [[0.01, 0.01, 0.01], [1.0, 1.0, 1.0], [-0.01, 0.0, 0.0]])


def test_thin_binary_pcd_to_ply(tmp_path):
    rec = np.zeros(5, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    rec["x"] = [0.0, 0.01, 0.2, 0.21, 5.0]
    head = ("VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
            "WIDTH 5\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 5\nDATA binary\n")
    (tmp_path / "m.pcd").write_bytes(head.encode() + rec.tobytes())
    assert main([str(tmp_path / "m.pcd"), str(tmp_path / "m.ply"), "--voxel", "0.05", "--chunk", "2"]) == 0
    data = (tmp_path / "m.ply").read_bytes()
    pts = np.frombuffer(data[data.index(b"end_header\n") + 11:], "<f8").reshape(-1, 3)
    np.testing.assert_allclose(pts[:, 0], [0.0, 0.2, 5.0], atol=1e-6)
