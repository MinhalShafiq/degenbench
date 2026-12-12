"""Monte Carlo offsets, bit-identical to the C++ labeler.

label_frame draws every offset up front from std::mt19937_64(seed) through
std::uniform_real_distribution<double>, in the order tx ty tz rx ry rz per
sample. libstdc++ turns one 64-bit draw x into (double(x) / 2^64), clamped
below 1, then a + (b - a) * u. Reproducing that here keeps the GPU labeler on
exactly the offsets the CPU labeler uses.
"""

from __future__ import annotations

import numpy as np

_MASK = (1 << 64) - 1


class MT19937_64:
    """The 64-bit Mersenne Twister of the C++ standard library."""

    _N, _M = 312, 156
    _A = 0xB5026F5AA96619E9
    _UPPER, _LOWER = 0xFFFFFFFF80000000, 0x7FFFFFFF

    def __init__(self, seed: int) -> None:
        mt = [seed & _MASK]
        for i in range(1, self._N):
            prev = mt[-1]
            mt.append((6364136223846793005 * (prev ^ (prev >> 62)) + i) & _MASK)
        self._mt = mt
        self._i = self._N

    def _twist(self) -> None:
        mt, n, m = self._mt, self._N, self._M
        for i in range(n):
            y = (mt[i] & self._UPPER) | (mt[(i + 1) % n] & self._LOWER)
            mt[i] = mt[(i + m) % n] ^ (y >> 1) ^ (self._A if y & 1 else 0)
        self._i = 0

    def __call__(self) -> int:
        if self._i >= self._N:
            self._twist()
        y = self._mt[self._i]
        self._i += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & _MASK


def _canonical(x: int) -> float:
    u = float(x) / 18446744073709551616.0  # 2^64, exact in binary
    return u if u < 1.0 else float(np.nextafter(1.0, 0.0))


def draw_offsets(num_samples: int, max_trans: float, max_rot: float, seed: int = 42) -> np.ndarray:
    """(num_samples, 6) offsets [tx ty tz rx ry rz], metres and radians."""
    g = MT19937_64(seed)
    out = np.empty((num_samples, 6))
    for s in range(num_samples):
        for a in range(6):
            b = max_trans if a < 3 else max_rot
            out[s, a] = (b - (-b)) * _canonical(g()) + (-b)
    return out
