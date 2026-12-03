"""A tiny random generator that gives the same numbers in Python, JavaScript and Rust.

The npm and crates.io packages replay the same runs as the desktop app, so the data
they start from must be bit-for-bit identical. NumPy's generators cannot be reproduced
in the other languages; this one (mulberry32) uses only 32-bit integer arithmetic and
one division, which every language does the same way.
"""
from __future__ import annotations

MASK = 0xFFFFFFFF


class Rng:
    def __init__(self, seed: int) -> None:
        self.state = int(seed) & MASK

    def next_u32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & MASK
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & MASK
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) & MASK
        return (t ^ (t >> 14)) & MASK

    def uniform(self, lo: float = 0.0, hi: float = 1.0) -> float:
        return lo + (hi - lo) * (self.next_u32() / 4294967296.0)
