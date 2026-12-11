"""Кривые сглаживания (easing) для камеры, переходов и автоматизации.

Все функции принимают t в [0, 1] и возвращают значение в [0, 1]
(кроме back/elastic, которые могут слегка выходить за границы).
"""
from __future__ import annotations

import math
from typing import Callable

EaseFn = Callable[[float], float]


def _clamp(t: float) -> float:
    return 0.0 if t < 0.0 else 1.0 if t > 1.0 else t


def linear(t: float) -> float:
    return _clamp(t)


def in_quad(t):
    t = _clamp(t); return t * t


def out_quad(t):
    t = _clamp(t); return 1 - (1 - t) * (1 - t)


def in_out_quad(t):
    t = _clamp(t)
    return 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2


def in_cubic(t):
    t = _clamp(t); return t ** 3


def out_cubic(t):
    t = _clamp(t); return 1 - (1 - t) ** 3


def in_out_cubic(t):
    t = _clamp(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def in_expo(t):
    t = _clamp(t); return 0.0 if t == 0 else 2 ** (10 * t - 10)


def out_expo(t):
    t = _clamp(t); return 1.0 if t == 1 else 1 - 2 ** (-10 * t)


def in_out_expo(t):
    t = _clamp(t)
    if t in (0.0, 1.0):
        return t
    return 2 ** (20 * t - 10) / 2 if t < 0.5 else (2 - 2 ** (-20 * t + 10)) / 2


def in_sine(t):
    t = _clamp(t); return 1 - math.cos(t * math.pi / 2)


def out_sine(t):
    t = _clamp(t); return math.sin(t * math.pi / 2)


def in_out_sine(t):
    t = _clamp(t); return -(math.cos(math.pi * t) - 1) / 2


def out_back(t, s: float = 1.4):
    t = _clamp(t) - 1
    return 1 + (s + 1) * t ** 3 + s * t ** 2


def smoothstep(e0: float, e1: float, x):
    """Векторизуемый smoothstep (работает и с numpy-массивами)."""
    import numpy as np
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


EASINGS: dict[str, EaseFn] = {
    "linear": linear,
    "in_quad": in_quad, "out_quad": out_quad, "in_out_quad": in_out_quad,
    "in_cubic": in_cubic, "out_cubic": out_cubic, "in_out_cubic": in_out_cubic,
    "in_expo": in_expo, "out_expo": out_expo, "in_out_expo": in_out_expo,
    "in_sine": in_sine, "out_sine": out_sine, "in_out_sine": in_out_sine,
    "out_back": out_back,
    "hold": lambda t: 0.0 if t < 1.0 else 1.0,
}


def get(name_or_fn) -> EaseFn:
    if callable(name_or_fn):
        return name_or_fn
    try:
        return EASINGS[name_or_fn]
    except KeyError as e:  # pragma: no cover - ошибка автора таймлайна
        raise ValueError(f"Неизвестная кривая '{name_or_fn}'. Есть: {sorted(EASINGS)}") from e
