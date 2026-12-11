"""Модель монтажа: шоты, переходы, оверлеи, звук → кадр в момент t.

Шот = кусок исходника + камера + цвет + переход «входа» (из предыдущего шота).
Шоты идут встык; перекрываются только на время перехода — для этого шоты
умеют отдавать кадры чуть до своего начала и после конца («ручки»).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from . import easing
from .audio import Mixer
from .camera import Cam, window_for
from .overlays import Overlay
from .raster import Grade, apply_grade, sample_window
from .sources import ReaderPool, VideoSource, load_audio
from .transitions import Cut, Transition


@dataclass
class ShotAudio:
    """Взять звук игры/анимации под этим шотом."""
    gain_db: float = 0.0
    duck_db: float = -9.0       # приглушение музыки, пока звучит
    fade_in: float = 0.06
    fade_out: float = 0.10
    pre: float = 0.0            # J-cut: звук начинается раньше картинки (сек)
    post: float = 0.0           # L-cut: звук тянется после склейки (сек)


@dataclass
class Shot:
    src: VideoSource
    start: float                       # начало на выходе (сек)
    end: float                         # конец на выходе (сек)
    src_in: float                      # время исходника в момент start
    cam: Cam = field(default_factory=Cam)
    grade: Grade = field(default_factory=Grade)
    trans_in: Transition = field(default_factory=Cut)
    speed: float = 1.0
    time_map: Optional[Callable[[float], float]] = None   # локальное t → смещение в исходнике
    audio: Optional[ShotAudio] = None
    label: str = ""
    interp: Optional[str] = None
    post: Optional[Callable] = None    # post(img, t_local, ctx) -> img: свой эффект шота
    check_zones: bool = True           # False — диалоговая сцена, игрок не двигает джойстик
    key: str = ""

    @property
    def dur(self) -> float:
        return self.end - self.start

    def src_time(self, t: float) -> float:
        local = t - self.start
        if self.time_map is not None:
            return self.src_in + self.time_map(local)
        return self.src_in + local * self.speed

    def src_range(self) -> tuple[float, float]:
        a = self.src_time(self.start)
        b = self.src_time(self.end)
        return min(a, b), max(a, b)


@dataclass
class Cell:
    """Ячейка мозаики: свой кусок исходника, своя камера, свой момент появления."""
    src: VideoSource
    src_in: float                      # время исходника в момент появления ячейки
    appear: float                      # когда ячейка появляется (сек от начала мозаики)
    cam: Cam = field(default_factory=Cam)
    grade: Grade = field(default_factory=Grade)
    interp: Optional[str] = None
    label: str = ""
    key: str = ""


@dataclass
class Mosaic(Shot):
    """Сетка cols×rows из живых клипов, которые появляются по очереди.

    Ячейки 16:9 с белой рамкой (как диалоговые окна игры) на чёрном фоне.
    Появление: «хлопок» масштаба (out_back) + короткая вспышка, клип сразу играет.
    """
    cells: list = field(default_factory=list)
    cols: int = 2
    rows: int = 2
    margin: float = 0.040              # поле сверху/снизу, доля высоты кадра
    gap: float = 0.030                 # зазор между ячейками, доля высоты кадра
    border: float = 0.0045             # толщина рамки, доля высоты кадра
    pop: float = 0.24                  # длительность «хлопка»
    pop_from: float = 0.86             # начальный масштаб ячейки
    flash: float = 0.20                # длительность вспышки появления
    flash_strength: float = 0.75
    drift: float = 0.0                 # общий медленный наезд на всю сетку (доля)

    def layout(self, W: int, H: int) -> list[tuple[int, int, int, int]]:
        m, g = self.margin * H, self.gap * H
        ch = (H - 2 * m - (self.rows - 1) * g) / self.rows
        cw = ch * 16 / 9
        total_w = self.cols * cw + (self.cols - 1) * g
        x_off = (W - total_w) / 2
        rects = []
        for i in range(self.cols * self.rows):
            r, c = divmod(i, self.cols)
            x = x_off + c * (cw + g)
            y = m + r * (ch + g)
            rects.append((int(round(x)), int(round(y)), int(round(cw)) // 2 * 2, int(round(ch)) // 2 * 2))
        return rects

    def cell_range(self, cell: Cell) -> tuple[float, float]:
        return cell.src_in, cell.src_in + max(self.dur - cell.appear, 0.0)

    def src_range(self) -> tuple[float, float]:
        return self.cell_range(self.cells[0]) if self.cells else (self.src_in, self.src_in)

    def render(self, tl: "Timeline", t: float, pool: ReaderPool) -> np.ndarray:
        W, H = tl.width, tl.height
        local = t - self.start
        canvas = np.zeros((H, W, 3), np.float32)
        bpx = max(1, int(round(self.border * H)))
        for cell, (x, y, cw, ch) in zip(self.cells, self.layout(W, H)):
            lc = local - cell.appear
            if lc < 0:
                continue
            reader = pool.get(cell.src, cell.key)
            frame = reader.get(cell.src.index_of(cell.src_in + lc))
            win = window_for(cell.cam.at(lc), cell.src, cw, ch, cell.cam.clamp, cell.cam.px)
            sub = sample_window(frame, win, cw, ch, cell.interp or cell.src.interp, cell.src.sharpen)
            sub = apply_grade(sub, cell.grade.at(lc))
            # рамка внутри ячейки — как у окон диалога в игре
            sub[:bpx], sub[-bpx:], sub[:, :bpx], sub[:, -bpx:] = 1.0, 1.0, 1.0, 1.0
            f = max(0.0, 1.0 - lc / self.flash) ** 2 * self.flash_strength if self.flash > 0 else 0.0
            if f > 0:
                sub = sub + (1.0 - sub) * f
            k = self.pop_from + (1 - self.pop_from) * easing.out_back(min(lc / self.pop, 1.0)) if self.pop > 0 else 1.0
            if abs(k - 1.0) > 1e-3:
                sw, sh = max(2, int(round(cw * k))), max(2, int(round(ch * k)))
                sub = cv2.resize(sub, (sw, sh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
                cx, cy = x + cw // 2, y + ch // 2
                x0, y0 = cx - sw // 2, cy - sh // 2
            else:
                sw, sh, x0, y0 = cw, ch, x, y
            # вклеиваем с обрезкой по краям кадра
            ax0, ay0 = max(x0, 0), max(y0, 0)
            ax1, ay1 = min(x0 + sw, W), min(y0 + sh, H)
            if ax1 > ax0 and ay1 > ay0:
                canvas[ay0:ay1, ax0:ax1] = sub[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        if self.drift:
            z = 1.0 + self.drift * min(max(local / max(self.dur, 1e-6), 0.0), 1.0)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, z)
            canvas = cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return apply_grade(canvas, self.grade.at(local))


class Timeline:
    def __init__(self, width: int = 1920, height: int = 1080, fps: float = 30.0):
        self.width, self.height, self.fps = width, height, fps
        self.shots: list[Shot] = []
        self.overlays: list[Overlay] = []
        self.mixer = Mixer()
        self.duration: float = 0.0
        self.notes: list[str] = []
        self._finalized = False

    # ------------------------------------------------------------ построение
    def add(self, shot: Shot) -> Shot:
        shot.key = shot.key or f"s{len(self.shots):02d}"
        if isinstance(shot, Mosaic):
            for i, c in enumerate(shot.cells):
                c.key = c.key or f"{shot.key}c{i}"
        self.shots.append(shot)
        self.duration = max(self.duration, shot.end)
        return shot

    def overlay(self, ov: Overlay) -> Overlay:
        self.overlays.append(ov)
        self.duration = max(self.duration, ov.end)
        return ov

    def finalize(self):
        if self._finalized:
            return
        self.shots.sort(key=lambda s: s.start)
        for sh in self.shots:
            if sh.audio and sh.src.has_audio:
                a = load_audio(sh.src.path)
                s0, s1 = sh.src_time(sh.start), sh.src_time(sh.end)
                self.mixer.clip(a, s0 - sh.audio.pre, s1 + sh.audio.post, sh.start - sh.audio.pre,
                                bus="game", gain_db=sh.audio.gain_db, fade_in=sh.audio.fade_in,
                                fade_out=sh.audio.fade_out, duck_db=sh.audio.duck_db,
                                rate=sh.speed if sh.speed > 0 else 1.0)
        self._finalized = True

    # ------------------------------------------------------------ рендер кадра
    def shot_frame(self, sh: Shot, t: float, pool: ReaderPool) -> np.ndarray:
        if isinstance(sh, Mosaic):
            return sh.render(self, t, pool)
        reader = pool.get(sh.src, sh.key)
        st = sh.src_time(t)
        frame = reader.get(sh.src.index_of(st))
        local = t - sh.start
        win = window_for(sh.cam.at(local), sh.src, self.width, self.height, sh.cam.clamp, sh.cam.px)
        img = sample_window(frame, win, self.width, self.height, sh.interp or sh.src.interp, sh.src.sharpen)
        g = sh.grade.at(local)
        img = apply_grade(img, g)
        if sh.post is not None:
            img = sh.post(img, local, {"t": t, "shot": sh, "tl": self})
        return img

    def frame(self, t: float, pool: ReaderPool, ctx: Optional[dict] = None) -> np.ndarray:
        ctx = ctx if ctx is not None else {}
        img = None
        shots = self.shots
        # 1) переход, в окно которого попадает t
        for k in range(1, len(shots)):
            tr = shots[k].trans_in
            if tr.dur <= 0:
                continue
            a, b = tr.window(shots[k].start)
            if a <= t < b:
                cut = shots[k].start
                c = dict(ctx, t=t, cut=cut, p_lin=(t - a) / max(b - a, 1e-9))
                p = tr.progress(t, cut)
                if tr.needs_both:
                    A = self.shot_frame(shots[k - 1], t, pool)
                    B = self.shot_frame(shots[k], t, pool)
                else:
                    base = shots[k] if t >= cut else shots[k - 1]
                    A = B = self.shot_frame(base, t, pool)
                img = tr.blend(A, B, p, c)
                break
        # 2) обычный кадр шота
        if img is None:
            sh = self.shot_at(t)
            img = self.shot_frame(sh, t, pool) if sh else np.zeros((self.height, self.width, 3), np.float32)
        img = np.ascontiguousarray(img, dtype=np.float32)
        for ov in self.overlays:
            if ov.active(t):
                img = ov.draw(img, t, ctx)
        return np.clip(img, 0, 1)

    def shot_at(self, t: float) -> Optional[Shot]:
        for sh in self.shots:
            if sh.start <= t < sh.end:
                return sh
        return None

    def live_keys(self, t: float, margin: float = 1.0) -> set[str]:
        """Ключи шотов, которые понадобятся около t (чтобы не закрывать их ридеры)."""
        keys = set()
        for s in self.shots:
            if s.start - margin <= t <= s.end + margin:
                keys.add(s.key)
                if isinstance(s, Mosaic):
                    keys.update(c.key for c in s.cells)
        return keys

    # ------------------------------------------------------------ проверки
    def validate(self) -> list[str]:
        msgs = []
        shots = sorted(self.shots, key=lambda s: s.start)
        for a, b in zip(shots, shots[1:]):
            if abs(a.end - b.start) > 1e-3:
                kind = "дыра" if b.start > a.end else "наложение"
                msgs.append(f"[{a.label}→{b.label}] {kind} {b.start - a.end:+.3f}s на {a.end:.3f}")
        for sh in shots:
            if isinstance(sh, Mosaic):
                for c in sh.cells:
                    c0, c1 = sh.cell_range(c)
                    if c0 < 0 or c1 > c.src.duration:
                        msgs.append(f"[{sh.label}/{c.label}] исходник вне диапазона: {c0:.2f}..{c1:.2f}")
                continue
            s0, s1 = sh.src_range()
            ta, tb = sh.trans_in.window(sh.start)
            pre = max(0.0, sh.start - ta)
            if s0 - pre < 0 or s1 > sh.src.duration:
                msgs.append(f"[{sh.label}] исходник вне диапазона: {s0:.2f}..{s1:.2f} / {sh.src.duration:.2f}")
            for u in (0.0, sh.dur * 0.5, max(sh.dur - 1e-3, 0)):
                x0, y0, w, h, _ = window_for(sh.cam.at(u), sh.src, self.width, self.height, sh.cam.clamp, sh.cam.px)
                for zx, zy, zw, zh in (sh.src.danger_zones if sh.check_zones else ()):
                    if x0 < zx + zw and x0 + w > zx and y0 < zy + zh and y0 + h > zy:
                        msgs.append(f"[{sh.label}] окно камеры задевает зону помех {zx, zy, zw, zh} (t={u:.2f})")
                        break
                scale = self.width / w
                if scale > 7.5:
                    msgs.append(f"[{sh.label}] очень сильное увеличение x{scale:.1f} (t={u:.2f})")
        return msgs

    def describe(self) -> str:
        rows = []
        for sh in sorted(self.shots, key=lambda s: s.start):
            s0, s1 = sh.src_range()
            tr = type(sh.trans_in).__name__
            if isinstance(sh, Mosaic):
                rows.append(f"{sh.start:7.3f}–{sh.end:7.3f} ({sh.dur:5.2f}s) мозаика {sh.cols}x{sh.rows}"
                            f"            in:{tr:9s} {sh.label}")
                for c in sh.cells:
                    c0, c1 = sh.cell_range(c)
                    rows.append(f"{'':17s}+{c.appear:5.2f}s {c.src.name:5s} src {c0:8.2f}–{c1:8.2f}"
                                f"               {c.label}")
                continue
            rows.append(f"{sh.start:7.3f}–{sh.end:7.3f} ({sh.dur:5.2f}s) {sh.src.name:5s} "
                        f"src {s0:8.2f}–{s1:8.2f}  in:{tr:9s} {sh.label}")
        return "\n".join(rows)
