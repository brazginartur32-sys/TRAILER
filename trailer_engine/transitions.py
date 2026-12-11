"""Переходы между шотами.

Философия: никаких «пресетов из видеоредактора». Каждый переход здесь —
монтажный приём, оправданный содержанием кадра:

* Cut        — обычная склейка (в бит).
* Dissolve   — растворение (используется коротко, как «match dissolve»).
* Dip        — уход в цвет и выход из него (затемнение между временами).
* Flash      — склейка через вспышку (удар музыки, «Deltarune-вспышка»).
* LumaFlood  — «свет заливает кадр»: новый кадр проступает сначала там, где
               в старом светлее всего (дверь со светом в анимации → игра).
* Dither     — пиксельное растворение упорядоченным дизерингом Байера с шагом
               в игровой пиксель: так делали переходы в 8/16-битных играх.
* Whip       — «хлыст»-панорама по направлению движения героя со смазом.
* Iris       — раскрытие/закрытие маской-«зрачком» (круг или кошачий зрачок).
* Pixelate   — мозаика: кадр рассыпается в крупные пиксели и собирается в новый.
* Push       — «наезд сквозь кадр»: старый кадр улетает в камеру, новый
               приближается из глубины (с радиальным смазом).

Время перехода задаётся относительно точки склейки `align`:
  'center' — половина до склейки, половина после;
  'before' — весь переход до склейки; 'after' — весь после.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import easing
from .easing import smoothstep
from .raster import bloom, luminance, motion_blur, translate, zoom_about


@dataclass
class Transition:
    dur: float = 0.0
    align: str = "center"
    ease: str = "linear"

    def window(self, cut: float) -> tuple[float, float]:
        if self.align == "before":
            return cut - self.dur, cut
        if self.align == "after":
            return cut, cut + self.dur
        return cut - self.dur / 2, cut + self.dur / 2

    def progress(self, t: float, cut: float) -> float:
        a, b = self.window(cut)
        if b <= a:
            return 1.0 if t >= cut else 0.0
        return easing.get(self.ease)((t - a) / (b - a))

    def blend(self, a: np.ndarray, b: np.ndarray, p: float, ctx: dict) -> np.ndarray:
        raise NotImplementedError

    # нужны ли оба кадра одновременно (у Cut/Flash — нет)
    needs_both = True


@dataclass
class Cut(Transition):
    needs_both = False

    def blend(self, a, b, p, ctx):
        return b if ctx["t"] >= ctx["cut"] else a


@dataclass
class Dissolve(Transition):
    ease: str = "in_out_sine"

    def blend(self, a, b, p, ctx):
        return a + (b - a) * p


@dataclass
class Dip(Transition):
    """Уход в цвет: A гаснет в color, затем B проявляется. hold — доля паузы в цвете."""
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hold: float = 0.0
    ease: str = "linear"

    def blend(self, a, b, p, ctx):
        c = np.float32(self.color)
        h = min(max(self.hold, 0.0), 0.9)
        p1 = (1 - h) / 2
        if p < p1:
            k = easing.in_out_sine(p / p1)
            return a + (c - a) * k
        if p < p1 + h:
            return np.broadcast_to(c, a.shape).copy()
        k = easing.in_out_sine((p - p1 - h) / max(p1, 1e-6))
        return c + (b - c) * k


@dataclass
class Flash(Transition):
    """Склейка во вспышку. peak — доля окна, где вспышка максимальна (обычно в точке склейки)."""
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    strength: float = 1.0
    align: str = "center"
    needs_both = False

    def blend(self, a, b, p, ctx):
        base = b if ctx["t"] >= ctx["cut"] else a
        a0, b0 = self.window(ctx["cut"])
        pc = (ctx["cut"] - a0) / max(b0 - a0, 1e-6)
        if p < pc:
            k = easing.in_expo(p / max(pc, 1e-6))
        else:
            k = 1 - easing.out_cubic((p - pc) / max(1 - pc, 1e-6))
        k *= self.strength
        c = np.float32(self.color)
        return base + (c - base) * k


@dataclass
class LumaFlood(Transition):
    """Новый кадр «заливается» в старый через яркие участки старого.

    soft   — мягкость фронта; bloom — свечение светлых областей во время перехода;
    invert — сначала через тёмные участки (уход «в тень»).
    """
    soft: float = 0.25
    glow: float = 0.8
    invert: bool = False
    blur: float = 0.012     # размытие матта (доля ширины кадра)
    tail: float = 0.45      # последняя доля перехода: тёмные «остатки» A растворяются целиком
    ease: str = "in_out_sine"

    def blend(self, a, b, p, ctx):
        h, w = a.shape[:2]
        small = cv2.resize(a, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        lum = luminance(small)
        lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(1.0, self.blur * w / 4))
        lo, hi = np.percentile(lum, 2), np.percentile(lum, 99.5)
        lum = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
        if self.invert:
            lum = 1 - lum
        th = 1.0 - p * (1.0 + 2 * self.soft) + self.soft
        m = smoothstep(th - self.soft, th + self.soft, lum)
        if self.tail > 0:   # без этого самые тёмные места (силуэт) висят «призраком» до конца
            m = np.maximum(m, smoothstep(1.0 - self.tail, 1.0, p))
        m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        aa = bloom(a, self.glow * math.sin(math.pi * min(p * 1.6, 1.0))) if self.glow else a
        out = aa + (b - aa) * m
        # лёгкое общее «пересвечивание» в середине — свет, а не маска
        if self.glow:
            k = 0.35 * self.glow * math.sin(math.pi * p) ** 2
            out = out + (1 - out) * k * m * (1 - m) * 4
        return np.clip(out, 0, 1)


def _bayer(n: int) -> np.ndarray:
    m = np.array([[0, 2], [3, 1]], np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m + 0, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (m.size)


@dataclass
class Dither(Transition):
    """Упорядоченный дизеринг. cell — размер «игрового пикселя» на выходе (px)."""
    cell: int = 6
    order: int = 8
    ease: str = "linear"

    def blend(self, a, b, p, ctx):
        h, w = a.shape[:2]
        key = (h, w, self.cell, self.order)
        cache = ctx.setdefault("_dither", {})
        if key not in cache:
            bay = _bayer(self.order)
            tile = np.kron(bay, np.ones((self.cell, self.cell), np.float32))
            reps = (h // tile.shape[0] + 1, w // tile.shape[1] + 1)
            cache[key] = np.tile(tile, reps)[:h, :w]
        m = (cache[key] < p).astype(np.float32)[..., None]
        return a + (b - a) * m


@dataclass
class Whip(Transition):
    """Хлыст-панорама. direction=+1: камера уходит вправо (картинка едет влево)."""
    direction: int = 1
    vertical: bool = False
    blur: float = 0.55        # длина смаза относительно пройденного за кадр пути
    ease: str = "in_out_cubic"
    fps: float = 30.0

    def blend(self, a, b, p, ctx):
        h, w = a.shape[:2]
        L = h if self.vertical else w
        s = p  # уже со сглаживанием
        # скорость (для смаза): численная производная кривой
        p_lin = ctx["p_lin"]
        dp = 1.0 / max(self.dur * self.fps, 1.0)
        f = easing.get(self.ease)
        v = abs(f(min(p_lin + dp, 1.0)) - f(max(p_lin - dp, 0.0))) / 2 * L
        smear = v * self.blur * 2.2
        d = -self.direction
        if self.vertical:
            A = translate(a, 0, d * s * L, cv2.BORDER_REPLICATE)
            B = translate(b, 0, d * (s - 1) * L, cv2.BORDER_REPLICATE)
            A = motion_blur(A, 0, smear); B = motion_blur(B, 0, smear)
            coord = np.arange(h, dtype=np.float32)[:, None, None]
        else:
            A = translate(a, d * s * L, 0, cv2.BORDER_REPLICATE)
            B = translate(b, d * (s - 1) * L, 0, cv2.BORDER_REPLICATE)
            A = motion_blur(A, smear, 0); B = motion_blur(B, smear, 0)
            coord = np.arange(w, dtype=np.float32)[None, :, None]
        seam = (1 - s) * L if d < 0 else s * L
        band = max(smear, 0.06 * L)
        if d < 0:   # B входит справа
            m = smoothstep(seam - band, seam + band, coord)
        else:
            m = 1 - smoothstep(seam - band, seam + band, coord)
        return A + (B - A) * m


@dataclass
class Iris(Transition):
    """Маска-«зрачок»: B раскрывается из точки (open=True) или A схлопывается в точку.

    shape='cat' — вертикальный кошачий зрачок (узкий эллипс, раскрывается в круг).
    """
    center: tuple[float, float] = (0.5, 0.5)
    shape: str = "circle"
    feather: float = 0.02
    ease: str = "in_out_cubic"

    def blend(self, a, b, p, ctx):
        h, w = a.shape[:2]
        key = (h, w)
        cache = ctx.setdefault("_iris", {})
        if key not in cache:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cache[key] = (xx, yy)
        xx, yy = cache[key]
        cx, cy = self.center[0] * w, self.center[1] * h
        rmax = math.hypot(max(cx, w - cx), max(cy, h - cy)) * 1.05
        r = max(p * rmax, 1e-3)
        if self.shape == "cat":
            # в начале зрачок узкий (x растянут в 5 раз), к концу — круг
            squeeze = 1 + 4 * (1 - p) ** 2
            d = np.sqrt(((xx - cx) * squeeze) ** 2 + (yy - cy) ** 2)
        else:
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        f = self.feather * w
        m = 1 - smoothstep(r - f, r + f, d)
        return a + (b - a) * m[..., None]


@dataclass
class Pixelate(Transition):
    max_block: int = 40
    ease: str = "linear"

    def blend(self, a, b, p, ctx):
        h, w = a.shape[:2]
        k = math.sin(math.pi * p)          # 0 → 1 → 0
        block = max(1, int(round(1 + (self.max_block - 1) * k ** 1.5)))
        img = a if p < 0.5 else b
        if block <= 1:
            return img
        sw, sh = max(1, w // block), max(1, h // block)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


@dataclass
class Push(Transition):
    """Наезд сквозь кадр: A резко увеличивается к центру, B прилетает из глубины."""
    center: tuple[float, float] = (0.5, 0.5)
    amount: float = 2.2
    ease: str = "in_out_expo"

    def blend(self, a, b, p, ctx):
        cx, cy = self.center
        if p < 0.5:
            k = p / 0.5
            img = zoom_about(a, 1 + (self.amount - 1) * easing.in_expo(k), cx, cy)
            return _radial_blur(img, 0.08 * k, cx, cy)
        k = (p - 0.5) / 0.5
        # B «догоняет» движение: стартует увеличенным и оседает в 1.0
        img = zoom_about(b, 1 + (self.amount - 1) * 0.5 * (1 - easing.out_expo(k)), cx, cy)
        return _radial_blur(img, 0.08 * (1 - k), cx, cy)


def _radial_blur(img, strength, cx=0.5, cy=0.5, n=6):
    if strength <= 0.002:
        return img
    acc = img.copy()
    for i in range(1, n):
        acc += zoom_about(img, 1 + strength * i / n, cx, cy)
    return acc / n
