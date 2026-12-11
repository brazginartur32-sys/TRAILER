"""Растровые операции: выборка окна камеры, грейдинг, эффекты кадра.

Все кадры внутри движка — float32 BGR в [0, 1], размер выхода (H, W, 3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


# ------------------------------------------------------------------ выборка окна
def sample_window(frame: np.ndarray, win, out_w: int, out_h: int, interp: str = "lanczos",
                  sharpen: float = 0.0) -> np.ndarray:
    """Вырезать окно (x0, y0, w, h, rot) из кадра и привести к out_w x out_h.

    - увеличение: warpAffine (lanczos / nearest / sharp-bilinear);
    - уменьшение: INTER_AREA по чуть большему целочисленному куску + субпиксельный сдвиг,
      чтобы медленные проезды камеры не «дрожали».
    """
    x0, y0, w, h, rot = win
    scale = out_w / w
    if rot == 0.0 and scale < 0.999:
        ix0, iy0 = int(math.floor(x0)), int(math.floor(y0))
        ix1, iy1 = int(math.ceil(x0 + w)) + 1, int(math.ceil(y0 + h)) + 1
        pad = _pad_to(frame, ix0, iy0, ix1, iy1)
        tw, th = max(1, int(round((ix1 - ix0) * scale))), max(1, int(round((iy1 - iy0) * scale)))
        small = cv2.resize(pad, (tw, th), interpolation=cv2.INTER_AREA)
        sx, sy = tw / (ix1 - ix0), th / (iy1 - iy0)
        M = np.float32([[1, 0, -(x0 - ix0) * sx], [0, 1, -(y0 - iy0) * sy]])
        out = cv2.warpAffine(small, M, (out_w, out_h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        return _to_float(out)

    if interp == "sharp" and scale >= 2.0:
        # sharp-bilinear: целочисленный nearest-апскейл ROI, затем линейная доводка
        k = int(math.floor(scale))
        ix0, iy0 = int(math.floor(x0)) - 1, int(math.floor(y0)) - 1
        ix1, iy1 = int(math.ceil(x0 + w)) + 2, int(math.ceil(y0 + h)) + 2
        roi = _pad_to(frame, ix0, iy0, ix1, iy1)
        big = cv2.resize(roi, ((ix1 - ix0) * k, (iy1 - iy0) * k), interpolation=cv2.INTER_NEAREST)
        s2 = scale / k
        M = _affine(x0 - ix0, y0 - iy0, w, h, out_w, out_h, rot, pre=k)
        out = cv2.warpAffine(big, M, (out_w, out_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT)
        _ = s2
    else:
        flag = {"lanczos": cv2.INTER_LANCZOS4, "nearest": cv2.INTER_NEAREST,
                "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "sharp": cv2.INTER_LANCZOS4}[interp]
        # работаем только с нужным куском кадра — быстрее
        ix0, iy0 = int(math.floor(x0)) - 4, int(math.floor(y0)) - 4
        ix1, iy1 = int(math.ceil(x0 + w)) + 5, int(math.ceil(y0 + h)) + 5
        if rot != 0.0:
            r = int(math.hypot(w, h) / 2) + 4
            ccx, ccy = x0 + w / 2, y0 + h / 2
            ix0, iy0, ix1, iy1 = int(ccx - r), int(ccy - r), int(ccx + r) + 1, int(ccy + r) + 1
        roi = _pad_to(frame, ix0, iy0, ix1, iy1)
        M = _affine(x0 - ix0, y0 - iy0, w, h, out_w, out_h, rot)
        out = cv2.warpAffine(roi, M, (out_w, out_h), flags=flag | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT)
    out = _to_float(out)
    if sharpen > 0 and scale > 1.2:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=0.6 * scale)
        out = np.clip(out + sharpen * (out - blur), 0, 1)
    return out


def _affine(x0, y0, w, h, out_w, out_h, rot, pre: float = 1.0):
    """Матрица: пиксель выхода → пиксель (возможно предувеличенного) исходника."""
    s = w / out_w
    cx_o, cy_o = out_w / 2, out_h / 2
    cx_s, cy_s = x0 + w / 2, y0 + h / 2
    a = math.radians(rot)
    ca, sa = math.cos(a) * s, math.sin(a) * s
    # src = R*S*(out - c_o) + c_s
    M = np.float32([[ca, -sa, cx_s - ca * cx_o + sa * cy_o],
                    [sa, ca, cy_s - sa * cx_o - ca * cy_o]])
    if pre != 1.0:
        M = M * pre
        # центры пикселей при nearest-апскейле в k раз: x_big = x*k + (k-1)/2
        M[:, 2] += (pre - 1) / 2
    return M


def _pad_to(frame, x0, y0, x1, y1):
    H, W = frame.shape[:2]
    if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H:
        return frame[y0:y1, x0:x1]
    out = np.zeros((y1 - y0, x1 - x0, 3), frame.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out


def _to_float(img):
    if img.dtype == np.uint8:
        return img.astype(np.float32) * (1.0 / 255.0)
    return img.astype(np.float32)


def to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ грейдинг
@dataclass
class Grade:
    """Цветокоррекция шота. Всё опционально; значения по умолчанию = без изменений.

    exposure  — в стопах (+1 = вдвое светлее);
    contrast  — 1.0 = без изменений, вокруг серого 0.5;
    saturation— 1.0 = без изменений, 0 = ч/б;
    tint      — множители BGR;
    lift      — подъём теней (добавка к чёрному, BGR или число);
    vignette  — 0..1 сила виньетки;
    fade      — 0..1 затемнение к чёрному;
    bloom     — 0..1 мягкое свечение светлых участков;
    keys      — автоматизация: [(t, {параметр: значение})], интерполяция линейная.
    """
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lift: float | tuple[float, float, float] = 0.0
    vignette: float = 0.0
    fade: float = 0.0
    bloom: float = 0.0
    keys: list[tuple[float, dict]] = field(default_factory=list)

    def at(self, t: float) -> "Grade":
        """Значения параметров в момент t шота (кусочно-линейно по keys;
        до первого ключа параметр равен значению первого ключа)."""
        if not self.keys:
            return self
        vals = {}
        ks = sorted(self.keys, key=lambda kv: kv[0])
        names = set().union(*[set(d) for _, d in ks])
        for name in names:
            seq = [(tt, float(d[name])) for tt, d in ks if name in d]
            if t <= seq[0][0]:
                vals[name] = seq[0][1]
            elif t >= seq[-1][0]:
                vals[name] = seq[-1][1]
            else:
                for (ta, va), (tb, vb) in zip(seq, seq[1:]):
                    if ta <= t <= tb:
                        vals[name] = va + (vb - va) * (t - ta) / max(tb - ta, 1e-9)
                        break
        g = Grade(**{**self.__dict__, **vals, "keys": []})
        return g

    def is_identity(self) -> bool:
        return (self.exposure == 0 and self.contrast == 1 and self.saturation == 1
                and tuple(self.tint) == (1, 1, 1) and self.lift == 0 and self.vignette == 0
                and self.fade == 0 and self.bloom == 0 and not self.keys)


_vig_cache: dict = {}


def vignette_mask(w: int, h: int, strength: float) -> np.ndarray:
    key = (w, h)
    if key not in _vig_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
        r = np.sqrt(nx * nx * 0.85 + ny * ny * 1.0)
        _vig_cache[key] = np.clip((r - 0.55) / 0.85, 0, 1) ** 1.6
    return 1.0 - strength * _vig_cache[key][..., None]


def apply_grade(img: np.ndarray, g: Grade) -> np.ndarray:
    if g.is_identity():
        return img
    out = img
    if g.exposure:
        out = out * (2.0 ** g.exposure)
    if g.saturation != 1.0:
        lum = out @ np.float32([0.114, 0.587, 0.299])
        out = lum[..., None] + (out - lum[..., None]) * g.saturation
    if g.contrast != 1.0:
        out = (out - 0.5) * g.contrast + 0.5
    if tuple(g.tint) != (1.0, 1.0, 1.0):
        out = out * np.float32(g.tint)
    if g.lift:
        lift = np.float32(g.lift if isinstance(g.lift, (tuple, list)) else (g.lift,) * 3)
        out = out + lift * (1.0 - out)
    if g.bloom:
        out = bloom(out, g.bloom)
    if g.vignette:
        out = out * vignette_mask(out.shape[1], out.shape[0], g.vignette)
    if g.fade:
        out = out * (1.0 - g.fade)
    return np.clip(out, 0, 1)


def bloom(img: np.ndarray, amount: float, threshold: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    bright = np.clip(small - threshold, 0, None) / (1 - threshold)
    glow = cv2.GaussianBlur(bright, (0, 0), sigmaX=w / 160)
    glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(img + amount * glow, 0, 1)


def motion_blur(img: np.ndarray, dx: float, dy: float, samples: int = 9) -> np.ndarray:
    """Направленное размытие (для whip-панорамы). dx, dy — длина смаза в пикселях."""
    n = abs(dx) + abs(dy)
    if n < 1.0:
        return img
    length = int(max(3, min(n, 400)))
    if abs(dy) < 1e-3:
        k = np.ones((1, length), np.float32) / length
        return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    if abs(dx) < 1e-3:
        k = np.ones((length, 1), np.float32) / length
        return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)
    acc = np.zeros_like(img)
    for i in range(samples):
        f = (i / (samples - 1) - 0.5)
        M = np.float32([[1, 0, dx * f], [0, 1, dy * f]])
        acc += cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return acc / samples


def translate(img: np.ndarray, dx: float, dy: float, border=cv2.BORDER_CONSTANT) -> np.ndarray:
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=border)


def zoom_about(img: np.ndarray, scale: float, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    h, w = img.shape[:2]
    px, py = cx * w, cy * h
    M = np.float32([[scale, 0, px - scale * px], [0, scale, py - scale * py]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def luminance(img: np.ndarray) -> np.ndarray:
    return img @ np.float32([0.114, 0.587, 0.299])
