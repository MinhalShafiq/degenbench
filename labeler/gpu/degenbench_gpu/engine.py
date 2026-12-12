"""Batched point-to-plane ICP and GICP on the GPU, mirroring small_gicp 1.0.0.

Each registration is small_gicp's Registration<Factor, Reduction,
NullFactor, DistanceRejector, LevenbergMarquardtOptimizer>::align, as called
through small_gicp::align with a RegistrationSetting:

- correspondence: the nearest target point to T * source, rejected when its
  squared distance exceeds max_correspondence_distance^2;
- PLANE_ICP factor: err = n (elementwise) (p_t - T p_s), J = diag(n) [R skew(p_s), -R],
  H = J^T J, b = J^T err, e = 0.5 |err|^2 (small_gicp's elementwise form,
  not the scalar n . r);
- GICP factor: M = (C_t + R C_s R^T)^-1 fixed at linearization,
  J = [R skew(p_s), -R], H = J^T M J, b = J^T M r, e = 0.5 r^T M r;
- tangent order [rot; trans], update T <- T * se3_exp(delta);
- LM: lambda starts at 1e-3, up to 10 inner tries per iteration, lambda /= 10
  on accept and *= 10 on reject; the error of a trial pose reuses the
  linearization's correspondences; convergence when |delta_rot| <= 0.1 deg
  and |delta_trans| <= 1e-3 m; stop when 10 inner tries all fail.

All registrations of a frame run in one batch. Nearest neighbours come from a
hashed voxel grid searched in growing cube shells until the best distance is
provably the nearest within the correspondence radius, so correspondences are
exact up to float32 rounding of near-ties. Per-point terms are computed in
double and reduced in a fixed order, so results are deterministic.
"""

from __future__ import annotations

import math

import cupy as cp
import numpy as np

_OFF = 1 << 20
_HASH_MUL = np.uint64(0x9E3779B97F4A7C15)
_NSUM = 29  # 21 upper-triangular H, 6 b, e, inliers
_THREADS = 128

_SOURCE = r"""
#define OFF 1048576LL
#define THREADS 128
#define NSUM 29

struct Grid {
  const float* pts;          // local float coords, sorted by cell
  const long long* tkeys;
  const int* tval;
  const int* cstart;
  const int* ccount;
  unsigned long long tmask;
  int tshift;
  float cell;
  float inv_cell;
  int rings;
};

__device__ __forceinline__ long long pack(long long x, long long y, long long z) {
  return ((x + OFF) << 42) | ((y + OFF) << 21) | (z + OFF);
}

__device__ int lookup(const Grid& g, long long key) {
  unsigned long long h = ((unsigned long long)key * 0x9E3779B97F4A7C15ULL) >> g.tshift;
  while (true) {
    long long k = g.tkeys[h];
    if (k == key) return g.tval[h];
    if (k == -1) return -1;
    h = (h + 1) & g.tmask;
  }
}

// Nearest map point to q (local float coords); returns index or -1.
__device__ int nearest(const Grid& g, float qx, float qy, float qz) {
  const long long cx = (long long)floorf(qx * g.inv_cell);
  const long long cy = (long long)floorf(qy * g.inv_cell);
  const long long cz = (long long)floorf(qz * g.inv_cell);
  float best = 3.0e38f;
  int bi = -1;
  for (int R = 0; R <= g.rings; ++R) {
    for (int dx = -R; dx <= R; ++dx)
      for (int dy = -R; dy <= R; ++dy)
        for (int dz = -R; dz <= R; ++dz) {
          const int m = max(abs(dx), max(abs(dy), abs(dz)));
          if (m != R) continue;  // only the new shell
          const int c = lookup(g, pack(cx + dx, cy + dy, cz + dz));
          if (c < 0) continue;
          const int s = g.cstart[c], e = s + g.ccount[c];
          for (int k = s; k < e; ++k) {
            const float ax = g.pts[3 * k] - qx, ay = g.pts[3 * k + 1] - qy, az = g.pts[3 * k + 2] - qz;
            const float d2 = ax * ax + ay * ay + az * az;
            if (d2 < best || (d2 == best && k < bi)) { best = d2; bi = k; }
          }
        }
    // Every unsearched point is farther than R cells from q.
    const float reach = R * g.cell;
    if (R >= 1 && bi >= 0 && best <= reach * reach) break;
  }
  return bi;
}

__device__ void block_sum(double* sh, double* v, int n, double* out) {
  const int t = threadIdx.x;
  for (int j = 0; j < n; ++j) sh[j * THREADS + t] = v[j];
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int j = 0; j < n; ++j) sh[j * THREADS + t] += sh[j * THREADS + t + s];
    __syncthreads();
  }
  if (t == 0)
    for (int j = 0; j < n; ++j) out[j] = sh[j * THREADS];
}

__device__ void load_pose(const double* P, double R[9], double t[3]) {
  for (int k = 0; k < 9; ++k) R[k] = P[k];
  for (int k = 0; k < 3; ++k) t[k] = P[9 + k];
}

// M = inverse(Ct + R Cs R^T); covariances packed xx xy xz yy yz zz.
__device__ void fused_precision(const double* Ct, const double* Cs, const double R[9], double M[9]) {
  const double S[9] = {Cs[0], Cs[1], Cs[2], Cs[1], Cs[3], Cs[4], Cs[2], Cs[4], Cs[5]};
  double RS[9], C[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double a = 0;
      for (int k = 0; k < 3; ++k) a += R[3 * i + k] * S[3 * k + j];
      RS[3 * i + j] = a;
    }
  const double T[9] = {Ct[0], Ct[1], Ct[2], Ct[1], Ct[3], Ct[4], Ct[2], Ct[4], Ct[5]};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double a = T[3 * i + j];
      for (int k = 0; k < 3; ++k) a += RS[3 * i + k] * R[3 * j + k];
      C[3 * i + j] = a;
    }
  const double c00 = C[4] * C[8] - C[5] * C[7], c01 = C[5] * C[6] - C[3] * C[8], c02 = C[3] * C[7] - C[4] * C[6];
  const double inv = 1.0 / (C[0] * c00 + C[1] * c01 + C[2] * c02);
  M[0] = c00 * inv;
  M[1] = (C[2] * C[7] - C[1] * C[8]) * inv;
  M[2] = (C[1] * C[5] - C[2] * C[4]) * inv;
  M[3] = c01 * inv;
  M[4] = (C[0] * C[8] - C[2] * C[6]) * inv;
  M[5] = (C[2] * C[3] - C[0] * C[5]) * inv;
  M[6] = c02 * inv;
  M[7] = (C[1] * C[6] - C[0] * C[7]) * inv;
  M[8] = (C[0] * C[4] - C[1] * C[3]) * inv;
}

extern "C" __global__ void linearize(
    const float* g_pts, const long long* g_tkeys, const int* g_tval, const int* g_cstart, const int* g_ccount, unsigned long long g_tmask, int g_tshift, float g_cell, int g_rings,
    const double* tgt, const double* tnrm, const double* tcov, const double* origin,
    const double* src, const double* scov, int ns,
    const double* poses, const int* mode, const int* pid, int* corr, double max_sq,
    double* partial) {
  const Grid g = {g_pts, g_tkeys, g_tval, g_cstart, g_ccount, g_tmask, g_tshift, g_cell, 1.0f / g_cell, g_rings};
  __shared__ double sh[NSUM * THREADS];
  const int j = blockIdx.y;  // active pose
  const int i = blockIdx.x * THREADS + threadIdx.x;
  double v[NSUM];
  for (int k = 0; k < NSUM; ++k) v[k] = 0;
  if (i < ns) {
    double R[9], t[3];
    load_pose(poses + 12 * j, R, t);
    const double* s = src + 3 * i;
    double q[3];
    for (int a = 0; a < 3; ++a) q[a] = R[3 * a] * s[0] + R[3 * a + 1] * s[1] + R[3 * a + 2] * s[2] + t[a];
    const int k = nearest(g, (float)(q[0] - origin[0]), (float)(q[1] - origin[1]), (float)(q[2] - origin[2]));
    int c = -1;
    if (k >= 0) {
      const double* p = tgt + 3 * k;
      const double r[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
      if (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] <= max_sq) {
        c = k;
        // A = R skew(s); J = [A, -R] (3 x 6)
        double J[18];
        for (int a = 0; a < 3; ++a) {
          J[6 * a + 0] = R[3 * a + 1] * s[2] - R[3 * a + 2] * s[1];
          J[6 * a + 1] = R[3 * a + 2] * s[0] - R[3 * a + 0] * s[2];
          J[6 * a + 2] = R[3 * a + 0] * s[1] - R[3 * a + 1] * s[0];
          J[6 * a + 3] = -R[3 * a];
          J[6 * a + 4] = -R[3 * a + 1];
          J[6 * a + 5] = -R[3 * a + 2];
        }
        double W[18];  // weighted Jacobian rows: H = J^T W, b = W^T r
        double wr[3];
        if (mode[j] == 0) {
          const double* n = tnrm + 3 * k;
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 6; ++b) { J[6 * a + b] *= n[a]; W[6 * a + b] = J[6 * a + b]; }
            wr[a] = n[a] * r[a];
          }
          v[27] = 0.5 * (wr[0] * wr[0] + wr[1] * wr[1] + wr[2] * wr[2]);
        } else {
          double M[9];
          fused_precision(tcov + 6 * k, scov + 6 * i, R, M);
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 6; ++b)
              W[6 * a + b] = M[3 * a] * J[b] + M[3 * a + 1] * J[6 + b] + M[3 * a + 2] * J[12 + b];
          for (int a = 0; a < 3; ++a) wr[a] = r[a];
          double Mr[3];
          for (int a = 0; a < 3; ++a) Mr[a] = M[3 * a] * r[0] + M[3 * a + 1] * r[1] + M[3 * a + 2] * r[2];
          v[27] = 0.5 * (r[0] * Mr[0] + r[1] * Mr[1] + r[2] * Mr[2]);
        }
        int u = 0;
        for (int a = 0; a < 6; ++a)
          for (int b = a; b < 6; ++b, ++u)
            v[u] = J[a] * W[b] + J[6 + a] * W[6 + b] + J[12 + a] * W[12 + b];
        for (int a = 0; a < 6; ++a) v[21 + a] = W[a] * wr[0] + W[6 + a] * wr[1] + W[12 + a] * wr[2];
        v[28] = 1.0;
      }
    }
    corr[(long long)pid[j] * ns + i] = c;
  }
  block_sum(sh, v, NSUM, partial + ((long long)j * gridDim.x + blockIdx.x) * NSUM);
}

extern "C" __global__ void error(
    const double* tgt, const double* tnrm, const double* tcov, const double* src, const double* scov, int ns,
    const double* poses, const double* lin_poses, const int* mode, const int* pid,
    const int* corr, double* partial) {
  __shared__ double sh[THREADS];
  const int j = blockIdx.y;
  const int i = blockIdx.x * THREADS + threadIdx.x;
  double v = 0;
  if (i < ns) {
    const int k = corr[(long long)pid[j] * ns + i];
    if (k >= 0) {
      double R[9], t[3];
      load_pose(poses + 12 * j, R, t);
      const double* s = src + 3 * i;
      const double* p = tgt + 3 * k;
      double r[3];
      for (int a = 0; a < 3; ++a)
        r[a] = p[a] - (R[3 * a] * s[0] + R[3 * a + 1] * s[1] + R[3 * a + 2] * s[2] + t[a]);
      if (mode[j] == 0) {
        const double* nn = tnrm + 3 * k;
        const double e0 = nn[0] * r[0], e1 = nn[1] * r[1], e2 = nn[2] * r[2];
        v = 0.5 * (e0 * e0 + e1 * e1 + e2 * e2);
      } else {
        double RL[9], tl[3], M[9];
        load_pose(lin_poses + 12 * j, RL, tl);
        fused_precision(tcov + 6 * k, scov + 6 * i, RL, M);
        double Mr[3];
        for (int a = 0; a < 3; ++a) Mr[a] = M[3 * a] * r[0] + M[3 * a + 1] * r[1] + M[3 * a + 2] * r[2];
        v = 0.5 * (r[0] * Mr[0] + r[1] * Mr[1] + r[2] * Mr[2]);
      }
    }
  }
  block_sum(sh, &v, 1, partial + (long long)j * gridDim.x + blockIdx.x);
}

extern "C" __global__ void nearest_sq(
    const float* g_pts, const long long* g_tkeys, const int* g_tval, const int* g_cstart, const int* g_ccount, unsigned long long g_tmask, int g_tshift, float g_cell, int g_rings,
    const double* tgt, const double* origin, const double* src, int ns,
    const double* pose, double* out) {
  const Grid g = {g_pts, g_tkeys, g_tval, g_cstart, g_ccount, g_tmask, g_tshift, g_cell, 1.0f / g_cell, g_rings};
  const int i = blockIdx.x * THREADS + threadIdx.x;
  if (i >= ns) return;
  double R[9], t[3];
  load_pose(pose, R, t);
  const double* s = src + 3 * i;
  double q[3];
  for (int a = 0; a < 3; ++a) q[a] = R[3 * a] * s[0] + R[3 * a + 1] * s[1] + R[3 * a + 2] * s[2] + t[a];
  const int k = nearest(g, (float)(q[0] - origin[0]), (float)(q[1] - origin[1]), (float)(q[2] - origin[2]));
  double d = 1e300;
  if (k >= 0) {
    const double* p = tgt + 3 * k;
    d = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
  }
  out[i] = d;
}
"""

_module = None


def _kernels():
    global _module
    if _module is None:
        _module = cp.RawModule(code=_SOURCE, options=("-std=c++14",))
    return _module


def _pack_cov(c4: np.ndarray) -> np.ndarray:
    c = c4[:, :3, :3]
    return np.stack([c[:, 0, 0], c[:, 0, 1], c[:, 0, 2], c[:, 1, 1], c[:, 1, 2], c[:, 2, 2]], axis=1)


def _hash_slots(keys: np.ndarray, shift: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        return (keys.astype(np.uint64) * _HASH_MUL) >> np.uint64(shift)


class MapIndex:
    """The prepared map on the GPU with a hashed voxel grid for exact 1-NN."""

    def __init__(self, points: np.ndarray, normals: np.ndarray, covs4: np.ndarray,
                 max_correspondence_distance: float, cell: float = 0.5) -> None:
        pts = np.ascontiguousarray(points[:, :3], dtype=np.float64)
        self.origin = pts.mean(axis=0)
        local = pts - self.origin
        ijk = np.floor(local.astype(np.float32) * np.float32(1.0 / cell)).astype(np.int64)
        keys = ((ijk[:, 0] + _OFF) << 42) | ((ijk[:, 1] + _OFF) << 21) | (ijk[:, 2] + _OFF)
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        uniq, start, count = np.unique(keys, return_index=True, return_counts=True)
        size = 1 << max(4, int(math.ceil(math.log2(2 * len(uniq)))))
        shift = 64 - int(math.log2(size))
        tkeys = np.full(size, -1, dtype=np.int64)
        tval = np.full(size, -1, dtype=np.int32)
        home = _hash_slots(uniq, shift).astype(np.int64)
        probe = np.zeros(len(uniq), dtype=np.int64)
        pending = np.arange(len(uniq))
        while pending.size:
            slot = (home[pending] + probe[pending]) & (size - 1)
            free = tkeys[slot] == -1
            cand, cslot = pending[free], slot[free]
            _, first = np.unique(cslot, return_index=True)
            win = cand[first]
            tkeys[cslot[first]] = uniq[win]
            tval[cslot[first]] = win
            placed = np.zeros(len(uniq), dtype=bool)
            placed[win] = True
            pending = pending[~placed[pending]]
            probe[pending] += 1

        self.size = len(pts)
        self.cell = cell
        self.rings = int(math.ceil(max_correspondence_distance / cell - 1e-9))
        self.d_pts_f = cp.asarray(local[order].astype(np.float32).ravel())
        self.d_pts = cp.asarray(pts[order].ravel())
        self.d_nrm = cp.asarray(np.ascontiguousarray(normals[order, :3], dtype=np.float64).ravel())
        self.d_cov = cp.asarray(_pack_cov(covs4[order]).ravel())
        self.d_origin = cp.asarray(self.origin)
        self.d_tkeys = cp.asarray(tkeys)
        self.d_tval = cp.asarray(tval)
        self.d_cstart = cp.asarray(start.astype(np.int32))
        self.d_ccount = cp.asarray(count.astype(np.int32))
        self.tmask = size - 1
        self.tshift = shift



def se3_exp(d: np.ndarray) -> np.ndarray:
    """small_gicp se3_exp for a batch of [rot; trans] tangent vectors -> (B, 4, 4)."""
    d = np.atleast_2d(d)
    w, v = d[:, :3], d[:, 3:]
    th2 = np.einsum("ij,ij->i", w, w)
    th = np.sqrt(th2)
    # so3_exp via the quaternion, as small_gicp does.
    small = th2 < 1e-10
    half = 0.5 * th
    with np.errstate(divide="ignore", invalid="ignore"):
        imag = np.where(small, 0.5 - th2 / 48.0, np.sin(half) / np.where(small, 1.0, th))
    real = np.where(small, 1.0 - th2 / 8.0, np.cos(half))
    q = np.concatenate([real[:, None], imag[:, None] * w], axis=1)
    if np.any(small):
        q[small] /= np.linalg.norm(q[small], axis=1, keepdims=True)
    a, b, c, e = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(d), 3, 3))
    R[:, 0, 0] = 1 - 2 * (c * c + e * e); R[:, 0, 1] = 2 * (b * c - e * a); R[:, 0, 2] = 2 * (b * e + c * a)
    R[:, 1, 0] = 2 * (b * c + e * a); R[:, 1, 1] = 1 - 2 * (b * b + e * e); R[:, 1, 2] = 2 * (c * e - b * a)
    R[:, 2, 0] = 2 * (b * e - c * a); R[:, 2, 1] = 2 * (c * e + b * a); R[:, 2, 2] = 1 - 2 * (b * b + c * c)
    W = np.zeros((len(d), 3, 3))
    W[:, 0, 1], W[:, 0, 2], W[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    W[:, 1, 0], W[:, 2, 0], W[:, 2, 1] = w[:, 2], -w[:, 1], w[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(small, 0.0, (1 - np.cos(th)) / np.where(small, 1.0, th2))
        f2 = np.where(small, 0.0, (th - np.sin(th)) / np.where(small, 1.0, th2 * th))
    V = np.eye(3)[None] + f1[:, None, None] * W + f2[:, None, None] * (W @ W)
    t = np.where(small[:, None], np.einsum("bij,bj->bi", R, v), np.einsum("bij,bj->bi", V, v))
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, t
    return T


def _pose_rows(T: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([T[:, :3, :3].reshape(-1, 9), T[:, :3, 3]], axis=1)).ravel()


_IU = np.triu_indices(6)


class Scan:
    def __init__(self, points: np.ndarray, covs4: np.ndarray) -> None:
        self.size = len(points)
        self.d_pts = cp.asarray(np.ascontiguousarray(points[:, :3], dtype=np.float64).ravel())
        self.d_cov = cp.asarray(_pack_cov(covs4).ravel())


class Engine:
    def __init__(self, map_index: MapIndex, max_correspondence_distance: float = 1.0,
                 max_iterations: int = 50, rotation_eps: float = 0.1 * math.pi / 180.0,
                 translation_eps: float = 1e-3) -> None:
        self.m = map_index
        self.max_sq = max_correspondence_distance ** 2
        self.max_iterations = max_iterations
        self.rot_eps, self.trans_eps = rotation_eps, translation_eps
        mod = _kernels()
        self.k_lin, self.k_err, self.k_nn = (mod.get_function(n) for n in ("linearize", "error", "nearest_sq"))

    def nearest_sq(self, scan: Scan, T: np.ndarray) -> np.ndarray:
        out = cp.empty(scan.size)
        blocks = (scan.size + _THREADS - 1) // _THREADS
        self.k_nn((blocks,), (_THREADS,), (*self._grid_args(), self.m.d_pts, self.m.d_origin, scan.d_pts,
                                           np.int32(scan.size), cp.asarray(_pose_rows(T[None])), out))
        return cp.asnumpy(out)

    def _grid_args(self):
        m = self.m
        return (m.d_pts_f, m.d_tkeys, m.d_tval, m.d_cstart, m.d_ccount, np.uint64(m.tmask),
                np.int32(m.tshift), np.float32(m.cell), np.int32(m.rings))

    def _linearize(self, scan, T, mode, pid, corr):
        nb = (scan.size + _THREADS - 1) // _THREADS
        n = len(T)
        part = cp.empty((n, nb, _NSUM))
        m = self.m
        self.k_lin((nb, n), (_THREADS,), (
            *self._grid_args(), m.d_pts, m.d_nrm, m.d_cov, m.d_origin, scan.d_pts, scan.d_cov,
            np.int32(scan.size), cp.asarray(_pose_rows(T)), cp.asarray(mode.astype(np.int32)),
            cp.asarray(pid.astype(np.int32)), corr, np.float64(self.max_sq), part))
        s = cp.asnumpy(part.sum(axis=1))
        H = np.zeros((n, 6, 6))
        H[:, _IU[0], _IU[1]] = s[:, :21]
        H = H + np.triu(H, 1).transpose(0, 2, 1)
        return H, s[:, 21:27], s[:, 27], s[:, 28].round().astype(int)

    def _error(self, scan, T, T_lin, mode, pid, corr):
        nb = (scan.size + _THREADS - 1) // _THREADS
        n = len(T)
        part = cp.empty((n, nb))
        m = self.m
        self.k_err((nb, n), (_THREADS,), (
            m.d_pts, m.d_nrm, m.d_cov, scan.d_pts, scan.d_cov, np.int32(scan.size),
            cp.asarray(_pose_rows(T)), cp.asarray(_pose_rows(T_lin)),
            cp.asarray(mode.astype(np.int32)), cp.asarray(pid.astype(np.int32)), corr, part))
        return cp.asnumpy(part.sum(axis=1))

    def align(self, scan: Scan, T_init: np.ndarray, mode: np.ndarray):
        """Run len(T_init) registrations. mode: 0 PLANE_ICP, 1 GICP.

        Returns (T_final, converged, iterations, inliers).
        """
        B = len(T_init)
        T = T_init.copy()
        lam = np.full(B, 1e-3)
        active = np.ones(B, dtype=bool)
        conv = np.zeros(B, dtype=bool)
        iters = np.zeros(B, dtype=int)
        inl = np.zeros(B, dtype=int)
        corr = cp.empty(B * scan.size, dtype=cp.int32)
        eye = np.eye(6)
        for i in range(self.max_iterations):
            act = np.flatnonzero(active)
            if act.size == 0:
                break
            H, b, e, n_in = self._linearize(scan, T[act], mode[act], act, corr)
            inl[act], iters[act] = n_in, i
            T_lin = T[act].copy()
            success = np.zeros(act.size, dtype=bool)
            pend = np.arange(act.size)
            for _ in range(10):
                if pend.size == 0:
                    break
                g = act[pend]
                A = H[pend] + lam[g][:, None, None] * eye
                delta = np.linalg.solve(A, -b[pend][:, :, None])[:, :, 0]
                Tn = T_lin[pend] @ se3_exp(delta)
                ne = self._error(scan, Tn, T_lin[pend], mode[g], g, corr)
                ok = ne <= e[pend]
                okg = g[ok]
                conv[okg] = (np.linalg.norm(delta[ok, :3], axis=1) <= self.rot_eps) & \
                            (np.linalg.norm(delta[ok, 3:], axis=1) <= self.trans_eps)
                T[okg] = Tn[ok]
                lam[okg] /= 10.0
                lam[g[~ok]] *= 10.0
                success[pend[ok]] = True
                pend = pend[~ok]
            active[act[~success]] = False
            active[conv] = False
        return T, conv, iters, inl
