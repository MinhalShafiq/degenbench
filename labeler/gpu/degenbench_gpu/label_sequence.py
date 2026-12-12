"""GPU twin of labeler/tools/label_sequence: same inputs, same CSV outputs.

    python -m degenbench_gpu.label_sequence --frames DIR --map-bin MAP_f64.bin --out LABELS.csv
        [--crop-radius 60] [--coverage-distance 0.5] [--every 1] [--max-frames 0]
        [--threads 4] [--samples 200] [--T-map-world T.txt] [--no-refine 1]
        [--robustness 1] [--reference per-solver|gicp]

--map-bin is the map after label_sequence's voxel step, as float64 x y z,
written by `map_to_bin MAP.pcd OUT.bin 0.2 f64` (0.2 m is label_sequence's
default --map-voxel). Everything except the Monte Carlo registrations uses
small_gicp itself: preprocessing (single-threaded, as the C++ labeler), the
reference refinement and its convergence flag. The 200 x 2 probe
registrations per frame (x 2 again with --robustness) run batched on the GPU
in degenbench_gpu.engine, a re-implementation of small_gicp's LM loop. The
offsets are bit-identical to the C++ draws.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import small_gicp

from .engine import Engine, MapIndex, Scan
from .offsets import draw_offsets

TRANS_THRESHOLD = 0.10
ROT_THRESHOLD = 2.0 * math.pi / 180.0
DOWNSAMPLING = 0.25
NUM_NEIGHBORS = 10
MAX_CORR = 1.0
MAX_ITERATIONS = 50
SEED = 42
AXES = ("tx", "ty", "tz", "rx", "ry", "rz")


def read_frames(frames_dir: Path):
    rows = []
    with open(frames_dir / "frames.csv") as f:
        next(f)
        for line in f:
            if not line.strip():
                continue
            v = [float(x) for x in line.split(",")[:10]]
            x, y, z, w = v[5], v[6], v[7], v[8]
            n = math.sqrt(w * w + x * x + y * y + z * z)
            w, x, y, z = w / n, x / n, y / n, z / n
            T = np.eye(4)
            T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            T[:3, 3] = v[2:5]
            rows.append((int(v[0]), v[1], T))
    return rows


def offset_to_pose(o: np.ndarray) -> np.ndarray:
    """Eigen AngleAxis of the rotation vector, translation as given (B, 4, 4)."""
    o = np.atleast_2d(o)
    T = np.tile(np.eye(4), (len(o), 1, 1))
    rv = o[:, 3:]
    ang = np.linalg.norm(rv, axis=1)
    for i in np.flatnonzero(ang > 1e-12):
        k = rv[i] / ang[i]
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        T[i, :3, :3] = np.eye(3) + math.sin(ang[i]) * K + (1 - math.cos(ang[i])) * (K @ K)
    T[:, :3, 3] = o[:, :3]
    return T


def rotation_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of each R in a batch (angle-axis, as Eigen::AngleAxisd)."""
    tr = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(tr)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    out = np.zeros((len(R), 3))
    s = np.sin(ang)
    ok = s > 1e-9
    out[ok] = w[ok] * (ang[ok] / (2 * s[ok]))[:, None]
    # Near pi: axis from the diagonal (never reached by these offsets, kept for safety).
    near_pi = (~ok) & (ang > 1.0)
    for i in np.flatnonzero(near_pi):
        d = np.sqrt(np.maximum((np.diag(R[i]) + 1) / 2, 0))
        out[i] = d * ang[i]
    return out


def pose_error(T_ref: np.ndarray, T: np.ndarray) -> np.ndarray:
    """T_ref (4, 4) or (B, 4, 4) against T (B, 4, 4): [translation; rotation vector]."""
    inv = np.linalg.inv(T_ref)
    E = (inv[None] if inv.ndim == 2 else inv) @ T
    return np.concatenate([E[:, :3, 3], rotation_log(E[:, :3, :3])], axis=1)


def frame_label(errors: np.ndarray):
    scale = np.array([TRANS_THRESHOLD] * 3 + [ROT_THRESHOLD] * 3)
    en = errors / scale
    moment = en.T @ en / len(errors)
    vals, vecs = np.linalg.eigh(moment)
    k = int((vals > 1.0).sum())
    rms = np.sqrt((errors ** 2).mean(axis=0))
    axes = "".join("1" if moment[i, i] > 1.0 else "0" for i in range(6))
    return {"k": k, "eig": vals, "vec": vecs, "basis": vecs[:, 6 - k:], "rms": rms, "axes": axes}


def _orthonormal(a: np.ndarray) -> np.ndarray:
    if a.shape[1] == 0:
        return a
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    tol = 1e-9 * max(1.0, s[0])
    return u[:, : int((s > tol).sum())]


def max_principal_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    qa, qb = _orthonormal(a), _orthonormal(b)
    if qa.shape[1] != qb.shape[1]:
        return 90.0
    if qa.shape[1] == 0:
        return 0.0
    proj = qa.T @ qb
    res = qb - qa @ proj
    c = np.linalg.svd(proj, compute_uv=False).min()
    s = np.linalg.svd(res, compute_uv=False).max()
    return math.degrees(math.atan2(s, c))


def prepare(points: np.ndarray):
    """C++ degenbench::prepare: small_gicp::preprocess_points with one thread.

    The Python binding's preprocess_points always takes the parallel voxel
    sampler, which keeps a slightly different point set (85480 vs 85421 on
    Corridor01). Build it from the sequential pieces instead, as the C++ does.
    """
    cloud = small_gicp.voxelgrid_sampling(np.ascontiguousarray(points, dtype=np.float64), DOWNSAMPLING,
                                          num_threads=1)
    tree = small_gicp.KdTree(cloud, num_threads=1)
    small_gicp.estimate_normals_covariances(cloud, tree, num_neighbors=NUM_NEIGHBORS, num_threads=1)
    return cloud, tree


def refine(map_cloud, map_tree, scan_cloud, T_init, solver: str, threads: int = 1):
    """C++ refine_pose. Single-threaded by default: small_gicp's OpenMP reduction
    sums in a run-dependent order, so with more threads the result differs in
    its last bits from run to run (and can tip a borderline frame)."""
    T = T_init
    converged = True
    for d in (2.0 * MAX_CORR, MAX_CORR):
        r = small_gicp.align(map_cloud, scan_cloud, map_tree, init_T_target_source=T,
                             registration_type=solver, max_correspondence_distance=d,
                             num_threads=max(1, threads), max_iterations=MAX_ITERATIONS)
        T = np.asarray(r.T_target_source)
        converged = bool(r.converged)
    return T, converged, pose_error(T_init, T[None])[0]


def g(x: float) -> str:
    """C++ std::defaultfloat with precision 6."""
    return f"{x:g}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--map-bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop-radius", type=float, default=60.0)
    ap.add_argument("--coverage-distance", type=float, default=0.5)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1,
                    help="accepted for compatibility; refinement is single-threaded for reproducibility")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--T-map-world")
    ap.add_argument("--no-refine", type=int, default=0)
    ap.add_argument("--robustness", type=int, default=0)
    ap.add_argument("--reference", choices=("per-solver", "gicp"), default="per-solver")
    ap.add_argument("--only", help="comma-separated frame indices (testing)")
    a = ap.parse_args(argv)
    t0 = time.time()

    frames_dir = Path(a.frames)
    frames = read_frames(frames_dir)
    map_pts = np.fromfile(a.map_bin, dtype=np.float64).reshape(-1, 3)
    print(f"frames: {len(frames)}\nmap: {len(map_pts)} points (voxelized)", file=sys.stderr)
    T_map_world = np.eye(4)
    if a.T_map_world:
        T_map_world = np.array(Path(a.T_map_world).read_text().split(), dtype=float).reshape(4, 4)

    map_cloud, map_tree = prepare(map_pts)
    index = MapIndex(np.asarray(map_cloud.points()), np.asarray(map_cloud.normals()),
                     np.asarray(map_cloud.covs()), MAX_CORR)
    engine = Engine(index, MAX_CORR, MAX_ITERATIONS)
    print(f"map prepared: {map_cloud.size()} points", file=sys.stderr)

    probes = [(draw_offsets(a.samples, 0.2, math.radians(4.0), SEED), "label")]
    if a.robustness:
        probes.append((draw_offsets(a.samples, 0.5, math.radians(5.0), SEED), "robust"))
    offset_poses = [offset_to_pose(o) for o, _ in probes]

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path = out_path.parent / (out_path.stem + "_subspaces.csv")
    per_solver = a.reference == "per-solver" and not a.no_refine
    only = {int(x) for x in a.only.split(",")} if a.only else None

    with open(out_path, "w") as out, open(sub_path, "w") as sub:
        head = ["index", "stamp", "map_points", "coverage", "refine_converged", "refine_trans_m",
                "refine_rot_deg", "icp_k", "gicp_k", "subspace_angle_deg", "solvers_agree",
                "icp_axes", "gicp_axes"]
        head += [f"{s}_eig{i}" for s in ("icp", "gicp") for i in range(6)]
        head += [f"{s}_rms_{x}" for s in ("icp", "gicp") for x in AXES]
        if a.robustness:
            head += ["robust_icp_k", "robust_gicp_k", "robust_subspace_angle_deg", "robust_solvers_agree"]
        if per_solver:
            head += ["icp_refine_converged", "icp_refine_trans_m", "icp_refine_rot_deg",
                     "ref_offset_trans_m", "ref_offset_rot_deg"]
        out.write(",".join(head) + "\n")
        sub.write("index,solver" + "".join(f",v{c}{r}" for c in range(6) for r in range(6)) + "\n")

        done = 0
        for f in range(0, len(frames), a.every):
            if a.max_frames > 0 and done >= a.max_frames:
                break
            idx, stamp, T_wl = frames[f]
            if only is not None and idx not in only:
                continue
            tf = time.time()
            scan = np.fromfile(frames_dir / "frames" / f"{idx:06d}.bin", dtype=np.float32).reshape(-1, 3)
            T_gt = T_map_world @ T_wl
            n_local = int((((map_pts - T_gt[:3, 3]) ** 2).sum(axis=1) <= a.crop_radius ** 2).sum())
            if n_local < 100:
                print(f"frame {idx}: only {n_local} map points nearby, skipped", file=sys.stderr)
                continue
            scan_cloud, _ = prepare(scan.astype(np.float64))
            if a.no_refine:
                T_ref, ref_conv, ref_corr = T_gt, True, np.zeros(6)
            else:
                T_ref, ref_conv, ref_corr = refine(map_cloud, map_tree, scan_cloud, T_gt, "GICP")
            T_icp, icp_conv, icp_corr = T_ref, ref_conv, ref_corr
            if per_solver:
                T_icp, icp_conv, icp_corr = refine(map_cloud, map_tree, scan_cloud, T_gt, "PLANE_ICP")

            gscan = Scan(np.asarray(scan_cloud.points()), np.asarray(scan_cloud.covs()))
            d2 = engine.nearest_sq(gscan, T_ref)
            coverage = float((d2 <= a.coverage_distance ** 2).sum()) / gscan.size

            # One batch: every probe x both solvers x all samples.
            inits, modes, refs = [], [], []
            for P in offset_poses:
                for mode, Tr in ((0, T_icp), (1, T_ref)):
                    inits.append(Tr[None] @ P)
                    modes.append(np.full(len(P), mode))
                    refs.append(np.repeat(Tr[None], len(P), axis=0))
            T_fin, _, _, _ = engine.align(gscan, np.concatenate(inits), np.concatenate(modes))
            refs = np.concatenate(refs)
            errs = pose_error(refs, T_fin)
            n = a.samples
            labels = [frame_label(errs[j * n:(j + 1) * n]) for j in range(len(inits))]
            icp, gicp = labels[0], labels[1]
            angle = max_principal_angle_deg(icp["basis"], gicp["basis"])

            row = [str(idx), f"{stamp:.6f}", str(n_local), f"{coverage:.6f}", str(int(ref_conv)),
                   f"{np.linalg.norm(ref_corr[:3]):.6f}", f"{math.degrees(np.linalg.norm(ref_corr[3:])):.6f}",
                   str(icp["k"]), str(gicp["k"]), f"{angle:.6f}", str(int(angle <= 15.0)),
                   icp["axes"], gicp["axes"]]
            row += [f"{v:.6e}" for l in (icp, gicp) for v in l["eig"]]
            row += [f"{v:.6e}" for l in (icp, gicp) for v in l["rms"]]
            if a.robustness:
                ri, rg = labels[2], labels[3]
                ra = max_principal_angle_deg(ri["basis"], rg["basis"])
                row += [str(ri["k"]), str(rg["k"]), g(ra), str(int(ra <= 15.0))]
            if per_solver:
                off = pose_error(T_ref, T_icp[None])[0]
                row += [str(int(icp_conv)), f"{np.linalg.norm(icp_corr[:3]):.6f}",
                        f"{math.degrees(np.linalg.norm(icp_corr[3:])):.6f}",
                        f"{np.linalg.norm(off[:3]):.6f}", f"{math.degrees(np.linalg.norm(off[3:])):.6f}"]
            out.write(",".join(row) + "\n")
            for name, l in (("icp", icp), ("gicp", gicp)):
                sub.write(f"{idx},{name}" + "".join("," + g(l["vec"][r, c]) for c in range(6) for r in range(6)) + "\n")
            out.flush()
            sub.flush()
            done += 1
            print(f"frame {idx}: refine {np.linalg.norm(ref_corr[:3]):.4f} m, coverage {coverage:.3f}, "
                  f"k icp/gicp {icp['k']}/{gicp['k']}, angle {angle:.2f} deg, {time.time() - tf:.2f} s",
                  file=sys.stderr)

    print(f"labelled {done} frames in {time.time() - t0:.1f} s", file=sys.stderr)
    return 0 if done > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
