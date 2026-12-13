import numpy as np

from degenbench_converters.newer_college import T_BASE_OS_SENSOR, T_OS_SENSOR_OS_LIDAR, main, read_gt


def test_read_gt_combines_seconds_and_nanoseconds(tmp_path):
    p = tmp_path / "gt.csv"
    p.write_text("#sec,nsec,x,y,z,qx,qy,qz,qw\n1625132454,927972608,1.5,1.75,0.7,0,0,0.3,0.95\n")
    g = read_gt(p)
    assert g.shape == (1, 8)
    assert abs(g[0, 0] - 1625132454.927972608) < 1e-6
    assert np.allclose(g[0, 1:], [1.5, 1.75, 0.7, 0, 0, 0.3, 0.95])


def test_extrinsics_are_rigid_and_lidar_is_yawed(tmp_path):
    p = tmp_path / "gt.csv"
    p.write_text("1,0,0,0,0,0,0,0,1\n2,500000000,1,0,0,0,0,0,1\n")
    assert main(["--gt", str(p), "--out-dir", str(tmp_path / "o")]) == 0
    T = T_BASE_OS_SENSOR @ T_OS_SENSOR_OS_LIDAR
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3))
    assert np.allclose(T[:3, 3], [-0.059, 0, 0.051 + 0.03618])
    assert np.allclose(T[:2, :2], -np.eye(2))
    assert (tmp_path / "o" / "gt_tum.txt").exists()
