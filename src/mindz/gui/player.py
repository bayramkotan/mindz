"""Playback clock: play, pause, step, scrub, loop and speed over a recorded trace."""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QTimer, Signal

SPEEDS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


class Player(QObject):
    frameChanged = Signal(int, float)     # index, progress (0…1 pulse animation; 1 = settled)
    stateChanged = Signal(bool)           # playing?
    indexChanged = Signal(int)            # only when the frame index changes

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.count = 0
        self.index = 0
        self.progress = 1.0
        self.playing = False
        self.loop = False
        self.speed_i = 3
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._last = time.perf_counter()
        self._hold = 0.0

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_i]

    # ---------------------------------------------------------- control
    def load(self, count: int) -> None:
        self.count = count
        self.index = 0
        self.progress = 1.0
        self.pause()
        self.frameChanged.emit(0, 1.0)
        self.indexChanged.emit(0)

    def play(self) -> None:
        if self.count == 0:
            return
        if self.index >= self.count - 1 and not self.loop:
            self.index = 0
            self.indexChanged.emit(0)
        self.playing = True
        self.progress = 0.0
        self._hold = 0.0
        self._last = time.perf_counter()
        self._timer.start()
        self.stateChanged.emit(True)

    def pause(self) -> None:
        self.playing = False
        if self.progress >= 1.0:
            self._timer.stop()
        self.stateChanged.emit(False)

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def seek(self, index: int, animate: bool = True) -> None:
        index = max(0, min(self.count - 1, index))
        changed = index != self.index
        self.index = index
        self.progress = 0.0 if animate else 1.0
        self._hold = 0.0
        self._last = time.perf_counter()
        if animate:
            self._timer.start()
        self.frameChanged.emit(self.index, self.progress)
        if changed:
            self.indexChanged.emit(self.index)

    def step(self, d: int) -> None:
        if self.playing:
            self.pause()
        self.seek(self.index + d, animate=d > 0)

    def first(self) -> None:
        self.step(-self.count)

    def last(self) -> None:
        self.pause()
        self.seek(self.count - 1, animate=False)

    def faster(self) -> None:
        self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)

    def slower(self) -> None:
        self.speed_i = max(0, self.speed_i - 1)

    # ---------------------------------------------------------- clock
    def _tick(self) -> None:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        # a frame lasts 1/speed s: 70% pulse travel, 30% settled hold
        dur = 1.0 / self.speed
        if self.progress < 1.0:
            self.progress = min(1.0, self.progress + dt / (0.7 * dur))
            self.frameChanged.emit(self.index, self.progress)
            return
        if not self.playing:
            self._timer.stop()
            return
        self._hold += dt
        if self._hold < 0.3 * dur:
            return
        if self.index >= self.count - 1:
            if self.loop:
                self.seek(0)
                return
            self.pause()
            return
        self.seek(self.index + 1)
