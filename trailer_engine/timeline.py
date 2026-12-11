"""Модель монтажа: шоты, переходы, оверлеи, звук → кадр в момент t.

Шот = кусок исходника + камера + цвет + переход «входа» (из предыдущего шота).
Шоты идут встык; перекрываются только на время перехода — для этого шоты
умеют отдавать кадры чуть до своего начала и после конца («ручки»).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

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
        return {s.key for s in self.shots if s.start - margin <= t <= s.end + margin}

    # ------------------------------------------------------------ проверки
    def validate(self) -> list[str]:
        msgs = []
        shots = sorted(self.shots, key=lambda s: s.start)
        for a, b in zip(shots, shots[1:]):
            if abs(a.end - b.start) > 1e-3:
                kind = "дыра" if b.start > a.end else "наложение"
                msgs.append(f"[{a.label}→{b.label}] {kind} {b.start - a.end:+.3f}s на {a.end:.3f}")
        for sh in shots:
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
            rows.append(f"{sh.start:7.3f}–{sh.end:7.3f} ({sh.dur:5.2f}s) {sh.src.name:5s} "
                        f"src {s0:8.2f}–{s1:8.2f}  in:{tr:9s} {sh.label}")
        return "\n".join(rows)
