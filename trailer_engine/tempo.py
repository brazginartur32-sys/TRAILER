"""Музыкальная сетка: перевод тактов/долей в секунды.

Трейлер монтируется «в бит»: все склейки задаются в долях и тактах,
а не в секундах. Музыка анимации — 118 BPM, первая сильная доля на 0.065 с
(измерено по onset-энергии, см. SCENARIO.md).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    """Сетка темпа внутри исходного аудио (время ИСХОДНИКА)."""
    bpm: float
    offset: float = 0.0      # время первой сильной доли
    beats_per_bar: int = 4

    @property
    def beat_len(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_len(self) -> float:
        return self.beat_len * self.beats_per_bar

    def beat(self, n: float) -> float:
        """Время n-й доли (может быть дробной)."""
        return self.offset + n * self.beat_len

    def bar(self, n: float, beat: float = 0.0) -> float:
        """Время начала такта n (+ beat долей)."""
        return self.offset + (n * self.beats_per_bar + beat) * self.beat_len

    def beats(self, n: float) -> float:
        """Длительность n долей в секундах."""
        return n * self.beat_len

    def bars(self, n: float) -> float:
        return n * self.bar_len

    def snap(self, t: float) -> float:
        """Привязать время к ближайшей доле."""
        k = round((t - self.offset) / self.beat_len)
        return self.offset + k * self.beat_len


class Cursor:
    """Курсор на ВЫХОДНОЙ шкале трейлера, шагающий долями заданного темпа.

    >>> c = Cursor(start=35.0, bpm=118)
    >>> a = c.take(4)   # (35.0, 37.03)  — 4 доли
    >>> b = c.take(2)   # следующие 2 доли
    """

    def __init__(self, start: float, bpm: float):
        self.t = float(start)
        self.beat_len = 60.0 / bpm

    def take(self, beats: float) -> tuple[float, float]:
        a = self.t
        self.t = a + beats * self.beat_len
        return a, self.t

    def take_sec(self, sec: float) -> tuple[float, float]:
        a = self.t
        self.t = a + sec
        return a, self.t

    def at(self, beats: float) -> float:
        return self.t + beats * self.beat_len
