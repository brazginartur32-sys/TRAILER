"""Виртуальная камера: что из исходного кадра попадает в 16:9 выход.

Камера задаётся ключами (время шота, центр, зум, поворот) с кривыми
сглаживания между ключами. Координаты центра нормированы к подготовленному
кадру исходника (0..1), зум = 1 означает «окно во всю ширину безопасной зоны».

Пример:
    Cam(0.5, 0.45, 1.0).to(2.0, zoom=1.15, ease="in_out_sine")
    Cam(410, 300, 2.2, px=True)   # центр в пикселях подготовленного кадра
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from . import easing


@dataclass
class Key:
    t: float
    cx: float
    cy: float
    zoom: float
    rot: float = 0.0          # градусы
    ease: str = "in_out_sine"  # кривая ПРИХОДА в этот ключ


@dataclass
class Shake:
    """Тряска камеры (удар, падение). amp — в долях ширины окна."""
    t0: float
    dur: float
    amp: float = 0.012
    freq: float = 18.0
    decay: float = 4.0


@dataclass
class Cam:
    cx: float = 0.5
    cy: float = 0.5
    zoom: float = 1.0
    rot: float = 0.0
    keys: list[Key] = field(default_factory=list)
    shakes: list[Shake] = field(default_factory=list)
    clamp: bool = True          # не выезжать за безопасную зону
    px: bool = False            # cx, cy заданы в пикселях подготовленного кадра

    def __post_init__(self):
        if not self.keys:
            self.keys = [Key(0.0, self.cx, self.cy, self.zoom, self.rot, "linear")]

    # ---- построение ----
    def to(self, t: float, cx: Optional[float] = None, cy: Optional[float] = None,
           zoom: Optional[float] = None, rot: Optional[float] = None, ease: str = "in_out_sine") -> "Cam":
        last = self.keys[-1]
        self.keys.append(Key(t,
                             last.cx if cx is None else cx,
                             last.cy if cy is None else cy,
                             last.zoom if zoom is None else zoom,
                             last.rot if rot is None else rot, ease))
        self.keys.sort(key=lambda k: k.t)
        return self

    def hold(self, t: float) -> "Cam":
        """Держать текущий ракурс до момента t (точка начала следующего движения)."""
        return self.to(t, ease="linear")

    def shake(self, t0: float, dur: float, amp: float = 0.012, freq: float = 18.0, decay: float = 4.0) -> "Cam":
        self.shakes.append(Shake(t0, dur, amp, freq, decay))
        return self

    # ---- вычисление ----
    def at(self, t: float) -> tuple[float, float, float, float, float, float]:
        """(cx, cy, zoom, rot, shake_x, shake_y) в момент t шота."""
        ks = self.keys
        if t <= ks[0].t:
            k = ks[0]
            cx, cy, z, r = k.cx, k.cy, k.zoom, k.rot
        elif t >= ks[-1].t:
            k = ks[-1]
            cx, cy, z, r = k.cx, k.cy, k.zoom, k.rot
        else:
            for a, b in zip(ks, ks[1:]):
                if a.t <= t <= b.t:
                    p = easing.get(b.ease)((t - a.t) / max(b.t - a.t, 1e-9))
                    # зум интерполируем в логарифме — визуально равномерно
                    z = math.exp(math.log(a.zoom) + (math.log(b.zoom) - math.log(a.zoom)) * p)
                    # центр интерполируем так, чтобы точка в кадре двигалась «по-камерному»
                    cx = a.cx + (b.cx - a.cx) * p
                    cy = a.cy + (b.cy - a.cy) * p
                    r = a.rot + (b.rot - a.rot) * p
                    break
        sx = sy = 0.0
        for s in self.shakes:
            u = t - s.t0
            if 0 <= u <= s.dur:
                env = math.exp(-s.decay * u / max(s.dur, 1e-6)) * (1 - u / s.dur)
                sx += s.amp * env * math.sin(2 * math.pi * s.freq * u)
                sy += s.amp * env * math.sin(2 * math.pi * s.freq * 1.37 * u + 1.1)
        return cx, cy, z, r + 0.0, sx, sy

    @staticmethod
    def static(cx=0.5, cy=0.5, zoom=1.0) -> "Cam":
        return Cam(cx, cy, zoom)


def window_for(cam_state, src, out_w: int, out_h: int, clamp: bool = True, px: bool = False):
    """Окно исходника (x0, y0, w, h) в пикселях подготовленного кадра для состояния камеры."""
    cx, cy, zoom, rot, sx, sy = cam_state
    fx, fy, fw, fh = src.safe
    aspect = out_w / out_h
    w = fw / max(zoom, 1e-6)
    h = w / aspect
    if h > fh and clamp:            # высокий кадр: подгоняем по высоте
        h = fh / max(zoom, 1e-6) if zoom >= 1 else fh
        w = h * aspect
    if px:                            # центр задан в пикселях подготовленного кадра
        ux, uy = cx, cy
    else:                             # нормированные координаты (весь подготовленный кадр)
        ux, uy = cx * src.w, cy * src.h
    ux += sx * w
    uy += sy * w
    x0, y0 = ux - w / 2, uy - h / 2
    if clamp:
        x0 = min(max(x0, fx), fx + fw - w) if w <= fw else fx + (fw - w) / 2
        y0 = min(max(y0, fy), fy + fh - h) if h <= fh else fy + (fh - h) / 2
    return x0, y0, w, h, rot
