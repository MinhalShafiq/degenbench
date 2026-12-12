"""The GPU engine must reproduce small_gicp.align, registration by registration.

Run: python -m pytest labeler/gpu/tests (needs a CUDA GPU, CuPy, small_gicp 1.0.0).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cp = pytest.importorskip("cupy")
small_gicp = pytest.importorskip("small_gicp")

from degenbench_gpu.engine import Engine, MapIndex, Scan, se3_exp  # noqa: E402
from degenbench_gpu.label_sequence import offset_to_pose, pose_error  # noqa: E402
from degenbench_gpu.offsets import draw_offsets  # noqa: E402


def room(rng, n=40000, size=(12.0, 6.0, 3.0), noise=0.005):
    """Points on the walls, floor and ceiling of a box, plus a few boxes inside."""
    sx, sy, sz = size
    faces = []
    per = n // 8
    for axis, val in ((0, 0), (0, sx), (1, 0), (1, sy), (2, 0), (2, sz)):
        p = rng.uniform([0, 0, 0], size, (per, 3))
        p[:, axis] = val
        faces.append(p)
    for c in ((3, 2, 0), (8, 4, 0)):
        p = rng.uniform(0, 1, (per, 3)) * [1.0, 1.0, 1.5] + c
        side = rng.integers(0, 3, per)
        p[np.arange(per), side] = np.array(c)[side] + rng.choice([0.0, 1.0, 1.5], per) * (side == 2) + \
            rng.choice([0.0, 1.0], per) * (side != 2)
        faces.append(p)
    pts = np.concatenate(faces)
    return pts + rng.normal(0, noise, pts.shape)


def corridor(rng, n=30000, length=60.0, noise=0.005):
    """A long straight corridor: translation along x is unconstrained."""
    per = n // 4
    x = rng.uniform(0, length, (4, per))
    w = rng.uniform(0, 2.0, per)
    h = rng.uniform(0, 2.5, per)
    pts = np.concatenate([
        np.stack([x[0], np.zeros(per), h], 1), np.stack([x[1], np.full(per, 2.0), h], 1),
        np.stack([x[2], w, np.zeros(per)], 1), np.stack([x[3], w, np.full(per, 2.5)], 1)])
    return pts + rng.normal(0, noise, pts.shape)


@pytest.fixture(scope="module", params=["room", "corridor"])
def scene(request):
    rng = np.random.default_rng(7)
    pts = room(rng) if request.param == "room" else corridor(rng)
    m, tree = small_gicp.preprocess_points(pts, 0.25, 10, 1)
    # The scan: a different noisy sample of the same scene, seen from a sensor pose.
    rng2 = np.random.default_rng(8)
    raw = room(rng2, 20000) if request.param == "room" else corridor(rng2, 15000)
    T_ms = np.eye(4)
    T_ms[:3, :3] = offset_to_pose(np.array([0, 0, 0, 0.01, -0.02, 0.3]))[0, :3, :3]
    T_ms[:3, 3] = [5.0, 3.0, 1.2] if request.param == "room" else [30.0, 1.0, 1.2]
    local = (raw - T_ms[:3, 3]) @ T_ms[:3, :3]
    s, _ = small_gicp.preprocess_points(local, 0.25, 10, 1)
    idx = MapIndex(np.asarray(m.points()), np.asarray(m.normals()), np.asarray(m.covs()), 1.0)
    return request.param, m, tree, s, idx, T_ms


def test_se3_exp_matches_rodrigues():
    d = np.array([[0.1, -0.2, 0.05, 0.3, 0.1, -0.2], [1e-7, 0, 0, 1, 2, 3]])
    T = se3_exp(d)
    for i in range(2):
        R = offset_to_pose(np.r_[0, 0, 0, d[i, :3]])[0, :3, :3]
        assert np.allclose(T[i, :3, :3], R, atol=1e-12)


def test_nearest_neighbour_is_exact(scene):
    _, m, tree, s, idx, T_ms = scene
    eng = Engine(idx)
    d2 = eng.nearest_sq(Scan(np.asarray(s.points()), np.asarray(s.covs())), T_ms)
    q = (np.asarray(s.points())[:, :3] @ T_ms[:3, :3].T) + T_ms[:3, 3]
    mp = np.asarray(m.points())[:, :3]
    ref = np.array([((mp - x) ** 2).sum(1).min() for x in q])
    within = ref <= 1.0
    assert np.allclose(d2[within], ref[within], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("solver,mode", [("PLANE_ICP", 0), ("GICP", 1)])
def test_batched_lm_matches_small_gicp(scene, solver, mode):
    """Same correspondences, so the same inliers; poses agree to summation order.

    small_gicp sums per-point terms sequentially, the GPU in a fixed tree, so
    the last bits of H and b differ. Where a direction is free (the corridor
    axis) each LM step is just under the 1 mm convergence tolerance, and that
    rounding can move convergence by one iteration, i.e. < 1 mm along the free
    axis. That is the tolerance asserted here, 100x below the 0.10 m threshold.
    """
    name, m, tree, s, idx, T_ms = scene
    offsets = draw_offsets(200, 0.2, math.radians(4.0), 42)
    inits = T_ms[None] @ offset_to_pose(offsets)
    eng = Engine(idx, 1.0, 50)
    T, conv, iters, inl = eng.align(Scan(np.asarray(s.points()), np.asarray(s.covs())), inits,
                                    np.full(len(inits), mode))
    exact = 0
    for i, T0 in enumerate(inits):
        r = small_gicp.align(m, s, tree, init_T_target_source=T0, registration_type=solver,
                             max_correspondence_distance=1.0, num_threads=1, max_iterations=50)
        e = pose_error(np.asarray(r.T_target_source), T[i:i + 1])[0]
        dt, dr = np.linalg.norm(e[:3]), math.degrees(np.linalg.norm(e[3:]))
        assert dt < 2e-3 and dr < 0.01, (name, solver, i, e)
        assert abs(int(r.iterations) - int(iters[i])) <= 1, (name, solver, i, r.iterations, iters[i])
        assert bool(r.converged) == bool(conv[i]), (name, solver, i)
        assert int(r.num_inliers) == int(inl[i]), (name, solver, i)
        exact += dt < 1e-6 and int(r.iterations) == int(iters[i])
    # Where the problem is well conditioned nearly every run is identical.
    assert exact >= (195 if name == "room" else 150), (name, solver, exact)


def test_prepare_uses_sequential_voxel_sampling():
    """The C++ labeler downsamples single-threaded; the binding's
    preprocess_points always takes the parallel sampler, whose point set
    differs (Corridor01: 85480 vs 85421 points). prepare() must match the C++."""
    from degenbench_gpu.label_sequence import prepare

    rng = np.random.default_rng(3)
    pts = rng.uniform(-30, 30, (60000, 3))
    cloud, _ = prepare(pts)
    seq = small_gicp.voxelgrid_sampling(pts, 0.25, num_threads=1)
    assert np.array_equal(np.asarray(cloud.points()), np.asarray(seq.points()))
    assert np.isfinite(np.asarray(cloud.covs())).all()
