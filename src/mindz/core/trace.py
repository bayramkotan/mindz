"""Frames and traces: a model run recorded step by step.

Every model in neurz runs once with real NumPy arithmetic and writes down each
small operation as a Frame. The GUI player only moves through these frames, so
playing, pausing, stepping back and scrubbing never recompute anything and
every number on screen is the number the model actually produced.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Frame:
    """One small step of a model run.

    phase   key of the operation (``forget_gate``, ``conv`` ...); the GUI turns
            it into a title and a "what is happening now" text.
    t       time step (RNN/LSTM/GRU) or position index (CNN); -1 if none.
    active  element keys lit up on the canvas during this frame.
    wires   wire keys along which a pulse travels during this frame.
    values  every vector/matrix known up to this frame (cumulative snapshot).
    formula the operation written out with the frame's own numbers.
    concept glossary key explaining this frame's operation.
    extra   view-specific data (e.g. the CNN window position).
    """

    phase: str
    t: int
    active: list[str]
    wires: list[str]
    values: dict[str, Any]
    formula: str
    concept: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    model: str
    frames: list[Frame]
    meta: dict[str, Any]

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> Frame:
        return self.frames[i]


def fmt_vec(v, digits: int = 2, limit: int = 6) -> str:
    """Short, readable vector text: ``[0.12, -0.53, 0.88, 0.01]``."""
    a = np.asarray(v, dtype=float).ravel()
    parts = [f"{x:+.{digits}f}".replace("+", " ").strip() for x in a[:limit]]
    if a.size > limit:
        parts.append("…")
    return "[" + ", ".join(parts) + "]"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class Recorder:
    """Builds frames while a model runs; keeps the running value snapshot."""

    def __init__(self) -> None:
        self.frames: list[Frame] = []
        self.values: dict[str, Any] = {}

    def set(self, **kv) -> None:
        for k, v in kv.items():
            self.values[k] = np.array(v, dtype=float) if not np.isscalar(v) else float(v)

    def clear(self, *keys) -> None:
        for k in keys:
            self.values.pop(k, None)

    def add(self, phase, t, active, wires, formula, concept, **extra) -> None:
        snap = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.values.items()}
        self.frames.append(Frame(phase, t, list(active), list(wires), snap, formula, concept, dict(extra)))
