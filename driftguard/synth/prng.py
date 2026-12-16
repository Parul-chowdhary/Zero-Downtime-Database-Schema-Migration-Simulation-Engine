"""Deterministic SplitMix64/Xorshift PRNG and statistical distribution samplers."""

from __future__ import annotations

import bisect
import math
from typing import Sequence, TypeVar

T = TypeVar("T")

_MASK64 = (1 << 64) - 1


class DeterministicRNG:
    """Reproducible 64-bit PRNG independent of Python version or hash randomization."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._state = (seed ^ 0x9E3779B97F4A7C15) & _MASK64
        if self._state == 0:
            self._state = 0xD1B54A32D192ED03
        self._zipf_cache: dict[tuple[int, float], list[float]] = {}

    def getstate(self) -> int:
        """Return the current deterministic generator checkpoint."""
        return self._state

    def setstate(self, state: int) -> None:
        """Restore a valid unsigned 64-bit generator checkpoint."""
        if type(state) is not int or not 0 < state <= _MASK64:
            raise ValueError("PRNG state must be a non-zero unsigned 64-bit integer")
        self._state = state

    def next_u64(self) -> int:
        """Advance SplitMix64 state and return an unsigned 64-bit integer."""
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def random(self) -> float:
        """Return uniform float in [0.0, 1.0)."""
        return (self.next_u64() >> 11) / float(1 << 53)

    def rand_bool(self, true_prob: float = 0.5) -> bool:
        """Bernoulli trial returning True with probability true_prob."""
        return self.random() < true_prob

    def randint(self, low: int, high: int) -> int:
        """Return integer N such that low <= N <= high."""
        if high <= low:
            return low
        span = high - low + 1
        return low + (self.next_u64() % span)

    def uniform(self, low: float, high: float) -> float:
        """Return uniform float in [low, high]."""
        return low + (high - low) * self.random()

    def normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        """Box-Muller Gaussian sampler."""
        u1 = max(1e-12, self.random())
        u2 = self.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + std * z

    def exponential(self, rate: float = 1.0) -> float:
        """Inverse-transform exponential sampler."""
        u = max(1e-12, 1.0 - self.random())
        return -math.log(u) / max(1e-9, rate)

    def lognormal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """Log-normal sampler."""
        return math.exp(self.normal(mu, sigma))

    def zipf_index(self, n: int, skew: float = 1.15) -> int:
        """Sample 0-based index in [0, n-1] following a Zipfian power-law distribution."""
        if n <= 1:
            return 0
        key = (n, round(skew, 3))
        cdf = self._zipf_cache.get(key)
        if cdf is None:
            # Cap precomputed bucket resolution for huge n while preserving power-law tail
            eff_n = min(n, 4096)
            weights = [1.0 / ((i + 1) ** max(0.01, skew)) for i in range(eff_n)]
            total = sum(weights)
            cdf = []
            acc = 0.0
            for w in weights:
                acc += w / total
                cdf.append(acc)
            cdf[-1] = 1.0
            self._zipf_cache[key] = cdf
        r = self.random()
        idx = bisect.bisect_left(cdf, r)
        if n <= len(cdf):
            return min(n - 1, idx)
        # Map bucket proportionally into [0, n-1]
        bucket_size = max(1, n // len(cdf))
        base = idx * bucket_size
        return min(n - 1, base + self.randint(0, bucket_size - 1))

    def choice(self, seq: Sequence[T]) -> T:
        """Uniformly pick one element from a non-empty sequence."""
        if not seq:
            raise ValueError("Cannot choose from an empty sequence")
        return seq[self.randint(0, len(seq) - 1)]

    def weighted_choice(self, items: Sequence[T], weights: Sequence[float]) -> T:
        """Sample an element proportionally to non-negative weights."""
        if not items or len(items) != len(weights):
            raise ValueError("Items and weights must be non-empty and equal length")
        total = sum(max(0.0, w) for w in weights)
        if total <= 0.0:
            return self.choice(items)
        target = self.random() * total
        acc = 0.0
        for item, w in zip(items, weights):
            acc += max(0.0, w)
            if acc >= target:
                return item
        return items[-1]

    def shuffle(self, items: list[T]) -> list[T]:
        """Fisher-Yates in-place shuffle returning the list."""
        for i in range(len(items) - 1, 0, -1):
            j = self.randint(0, i)
            items[i], items[j] = items[j], items[i]
        return items

    def hex_bytes(self, nbytes: int) -> str:
        """Return deterministic lowercase hex string of length 2 * nbytes."""
        out: list[str] = []
        while len(out) * 16 < nbytes * 2:
            out.append(f"{self.next_u64():016x}")
        return "".join(out)[: nbytes * 2]

    def uuid4_str(self) -> str:
        """Generate deterministic RFC-4122 version-4 formatted UUID string."""
        raw = bytearray.fromhex(self.hex_bytes(16))
        raw[6] = (raw[6] & 0x0F) | 0x40
        raw[8] = (raw[8] & 0x3F) | 0x80
        h = raw.hex()
        return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
