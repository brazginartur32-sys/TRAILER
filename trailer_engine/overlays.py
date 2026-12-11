"""Оверлеи поверх кадра: пиксельный текст, игровое окно диалога, вспышки,
затемнения, «киношные» полосы.

Текст рисуется пиксельным шрифтом (Press Start 2P, OFL) в родном размере 8px
без сглаживания и увеличивается nearest'ом в целое число раз — поэтому
буквы получаются такими же «квадратными», как пиксели игры.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import easing

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
DEFAULT_FONT = FONT_DIR / "PressStart2P-Regular.ttf"


@lru_cache(maxsize=8)
def _font(path: str, size: int):
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=256)
def render_text_bitmap(text: str, font_path: str = str(DEFAULT_FONT), size: int = 8,
                       line_gap: int = 4, align: str = "left") -> np.ndarray:
    """Однобитный (0/1) битмап многострочного текста в родном размере шрифта."""
    f = _font(font_path, size)
    lines = text.split("\n")
    widths = [int(f.getlength(l)) for l in lines]
    W = max(widths + [1]) + 2
    H = len(lines) * (size + line_gap) + 2
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    d.fontmode = "1"               # без сглаживания
    for i, (l, lw) in enumerate(zip(lines, widths)):
        x = {"left": 0, "center": (W - 2 - lw) // 2, "right": W - 2 - lw}[align]
        d.text((x + 1, 1 + i * (size + line_gap)), l, font=f, fill=255)
    return (np.asarray(img) > 127).astype(np.float32)


def _paste(dst: np.ndarray, src_rgb: np.ndarray, alpha: np.ndarray, x: int, y: int):
    H, W = dst.shape[:2]
    h, w = alpha.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    s = src_rgb[y0 - y:y1 - y, x0 - x:x1 - x] if src_rgb.ndim == 3 else src_rgb
    dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1 - a) + s * a


class Overlay:
    start: float
    end: float

    def active(self, t: float) -> bool:
        return self.start <= t < self.end

    def draw(self, img: np.ndarray, t: float, ctx: dict) -> np.ndarray:
        raise NotImplementedError


def _env(t, start, end, fade_in, fade_out):
    a = 1.0
    if fade_in > 0:
        a = min(a, (t - start) / fade_in)
    if fade_out > 0:
        a = min(a, (end - t) / fade_out)
    return float(min(max(a, 0.0), 1.0))


@dataclass
class Text(Overlay):
    """Пиксельный текст. pos — центр (нормированный). scale — px на пиксель шрифта
    для выхода 1080p (масштабируется под разрешение рендера автоматически).

    type_cps — скорость «печати» (символов/с), 0 = сразу целиком.
    """
    text: str
    start: float
    end: float
    pos: tuple[float, float] = (0.5, 0.5)
    scale: int = 5
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    align: str = "center"
    type_cps: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.25
    shadow: bool = True
    line_gap: int = 6
    font: str = str(DEFAULT_FONT)

    def draw(self, img, t, ctx):
        alpha_env = _env(t, self.start, self.end, self.fade_in, self.fade_out)
        if alpha_env <= 0:
            return img
        txt = self.text
        if self.type_cps > 0:
            n = int((t - self.start) * self.type_cps)
            txt = _reveal(self.text, n)
        if not txt.strip():
            return img
        k = max(1, int(round(self.scale * img.shape[0] / 1080)))
        # раскладка по ПОЛНОМУ тексту, чтобы при «печати» строки не прыгали
        if txt != self.text:
            canvas = _typed_mask(self.text, txt, self.font, self.line_gap, self.align)
        else:
            canvas = render_text_bitmap(self.text, self.font, 8, self.line_gap, self.align)
        big = cv2.resize(canvas, (canvas.shape[1] * k, canvas.shape[0] * k), interpolation=cv2.INTER_NEAREST)
        H, W = img.shape[:2]
        x = int(self.pos[0] * W - big.shape[1] / 2)
        y = int(self.pos[1] * H - big.shape[0] / 2)
        if self.shadow:
            _paste(img, np.zeros(3, np.float32), big * 0.85 * alpha_env, x + k, y + k)
        _paste(img, np.float32(self.color), big * alpha_env, x, y)
        return img


def _reveal(text: str, n: int) -> str:
    """Первые n видимых символов (переводы строк не считаются)."""
    out, cnt = [], 0
    for ch in text:
        if ch == "\n":
            out.append(ch); continue
        if cnt >= n:
            break
        out.append(ch); cnt += 1
    return "".join(out)


def _typed_mask(full: str, typed: str, font, gap, align):
    """Маска полного текста, где видны только напечатанные символы (раскладка фиксирована)."""
    fb = render_text_bitmap(full, font, 8, gap, align)
    f = _font(font, 8)
    mask = np.zeros_like(fb)
    lines_full = full.split("\n")
    lines_typed = typed.split("\n")
    W = fb.shape[1]
    for i, lf in enumerate(lines_full):
        if i >= len(lines_typed):
            break
        lt = lines_typed[i]
        lw = int(f.getlength(lf))
        x0 = {"left": 0, "center": (W - 2 - lw) // 2, "right": W - 2 - lw}[align] + 1
        x1 = x0 + int(f.getlength(lt))
        y0 = 1 + i * (8 + gap)
        mask[y0:y0 + 8 + gap, x0:x1 + 1] = 1
    return fb * mask


@dataclass
class DialogBox(Overlay):
    """Окно диалога в стиле игры: чёрная плашка с белой рамкой, «* текст».

    Используется, когда надо «подписать» кадр анимации игровой репликой
    (графический мост между анимацией и геймплеем).
    """
    text: str
    start: float
    end: float
    type_cps: float = 28.0
    y: float = 0.74            # верх окна (доля высоты)
    width: float = 0.86
    height: float = 0.22
    scale: int = 4
    fade_out: float = 0.15
    pop_in: float = 0.08

    def draw(self, img, t, ctx):
        a_env = _env(t, self.start, self.end, 0.0, self.fade_out)
        if a_env <= 0:
            return img
        H, W = img.shape[:2]
        k = max(1, int(round(self.scale * H / 1080)))
        bw, bh = int(W * self.width), int(H * self.height)
        x0, y0 = (W - bw) // 2, int(H * self.y)
        grow = easing.out_cubic(min((t - self.start) / max(self.pop_in, 1e-6), 1.0))
        cy = y0 + bh // 2
        hh = max(2, int(bh * grow / 2))
        sub = img[cy - hh:cy + hh, x0:x0 + bw]
        sub[:] = sub * (1 - a_env)
        border = max(2, k * 1)
        white = np.float32((1, 1, 1)) * a_env
        img[cy - hh:cy - hh + border, x0:x0 + bw] = img[cy - hh:cy - hh + border, x0:x0 + bw] * (1 - a_env) + white
        img[cy + hh - border:cy + hh, x0:x0 + bw] = img[cy + hh - border:cy + hh, x0:x0 + bw] * (1 - a_env) + white
        img[cy - hh:cy + hh, x0:x0 + border] = img[cy - hh:cy + hh, x0:x0 + border] * (1 - a_env) + white
        img[cy - hh:cy + hh, x0 + bw - border:x0 + bw] = img[cy - hh:cy + hh, x0 + bw - border:x0 + bw] * (1 - a_env) + white
        if grow < 1.0:
            return img
        n = int((t - self.start - self.pop_in) * self.type_cps) if self.type_cps > 0 else 10 ** 6
        full = "* " + self.text.replace("\n", "\n  ")
        typed = _reveal(full, max(n, 0))
        mask = _typed_mask(full, typed, str(DEFAULT_FONT), 6, "left")
        big = cv2.resize(mask, (mask.shape[1] * k, mask.shape[0] * k), interpolation=cv2.INTER_NEAREST)
        _paste(img, np.float32((1, 1, 1)), big * a_env, x0 + 10 * k, y0 + 8 * k)
        return img


@dataclass
class Solid(Overlay):
    """Сплошной цвет поверх кадра с огибающей (затемнение, белый лист)."""
    start: float
    end: float
    color: tuple[float, float, float] = (0, 0, 0)
    opacity: float = 1.0
    fade_in: float = 0.0
    fade_out: float = 0.0

    def draw(self, img, t, ctx):
        a = _env(t, self.start, self.end, self.fade_in, self.fade_out) * self.opacity
        if a <= 0:
            return img
        return img * (1 - a) + np.float32(self.color) * a


@dataclass
class FlashHit(Overlay):
    """Вспышка-удар: мгновенный пик и затухание (под удар музыки)."""
    start: float
    end: float
    color: tuple[float, float, float] = (1, 1, 1)
    strength: float = 0.85

    def draw(self, img, t, ctx):
        p = (t - self.start) / max(self.end - self.start, 1e-6)
        k = self.strength * (1 - easing.out_cubic(p))
        return img + (np.float32(self.color) - img) * k


@dataclass
class Letterbox(Overlay):
    """Кинополосы. size — доля высоты каждой полосы. Въезжают/уезжают за ramp секунд."""
    start: float
    end: float
    size: float = 0.1
    ramp: float = 0.4

    def draw(self, img, t, ctx):
        H = img.shape[0]
        a = _env(t, self.start, self.end, self.ramp, self.ramp)
        hb = int(round(H * self.size * easing.in_out_sine(a)))
        if hb > 0:
            img[:hb] = 0
            img[H - hb:] = 0
        return img
