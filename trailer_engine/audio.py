"""Звук трейлера.

* Музыкальная подложка собирается из кусков музыки анимации, нарезанных
  ровно по тактам (сетка 118 BPM), с короткими равномощными кроссфейдами —
  так можно удлинить/переставить части трека без «щелчков» и сбоев ритма.
* Автоматизация: громкость (дБ) и срез ФНЧ (Гц) по времени — для «ухода
  музыки под воду» перед драмой и обрывом перед кульминацией.
* Звук игры кладётся клипами (реплики, «бип» печати текста, атмосфера),
  музыка под ними автоматически приглушается (ducking).
* Синтезированные SFX: низкий удар (boom), свист (whoosh), нарастание (riser),
  «бип» печати для своих титров.
* Мастер: мягкий лимитер + loudnorm (−14 LUFS, −1 dBTP — норма YouTube).
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal

SR = 48000


def db(x: float) -> float:
    return 10 ** (x / 20.0)


@dataclass
class Seg:
    src: np.ndarray
    src_start: float
    src_end: float
    out_start: float
    gain_db: float = 0.0
    fade_in: float = 0.012
    fade_out: float = 0.012
    bus: str = "music"
    duck_db: float = 0.0        # насколько приглушать музыку, пока звучит этот клип
    rate: float = 1.0           # скорость воспроизведения (смена высоты, «эффект плёнки»)
    pan: float = 0.0


@dataclass
class Auto:
    """Автоматизация параметра шины: [(t, value)], линейно между точками."""
    points: list[tuple[float, float]] = field(default_factory=list)

    def curve(self, n: int, default: float) -> np.ndarray:
        if not self.points:
            return np.full(n, default, np.float32)
        pts = sorted(self.points)
        ts = np.array([p[0] for p in pts]) * SR
        vs = np.array([p[1] for p in pts], np.float64)
        return np.interp(np.arange(n), ts, vs).astype(np.float32)


class Mixer:
    def __init__(self, sr: int = SR):
        self.sr = sr
        self.segs: list[Seg] = []
        self.sfx: list[tuple[float, np.ndarray, float]] = []
        self.music_gain = Auto()      # дБ
        self.music_lowpass = Auto()   # Гц
        self.master_gain = Auto()     # дБ
        self.duck_attack = 0.06
        self.duck_release = 0.30

    # ---------------------------------------------------------------- API
    def music(self, src, src_start, src_end, out_start, **kw) -> float:
        """Кусок музыки. Возвращает время конца куска на выходе."""
        self.segs.append(Seg(src, src_start, src_end, out_start, bus="music", **kw))
        return out_start + (src_end - src_start)

    def clip(self, src, src_start, src_end, out_start, bus="game", **kw):
        self.segs.append(Seg(src, src_start, src_end, out_start, bus=bus, **kw))

    def add_sfx(self, at: float, samples: np.ndarray, gain_db: float = 0.0):
        self.sfx.append((at, samples, gain_db))

    # ---------------------------------------------------------------- render
    def _render_seg(self, s: Seg, n_total: int) -> tuple[int, np.ndarray]:
        sr = self.sr
        a = int(round(s.src_start * sr))
        b = int(round(s.src_end * sr))
        a0 = max(a, 0)
        chunk = np.asarray(s.src[a0:max(b, a0)], np.float32)
        if a < 0:   # запрос до начала исходника — тишина
            chunk = np.concatenate([np.zeros((a0 - a, 2), np.float32), chunk])
        if s.rate != 1.0 and len(chunk) > 8:
            n_new = int(len(chunk) / s.rate)
            chunk = signal.resample(chunk, n_new, axis=0).astype(np.float32)
        n = len(chunk)
        env = np.ones(n, np.float32)
        fi, fo = int(s.fade_in * sr), int(s.fade_out * sr)
        if fi > 0:
            k = min(fi, n)
            env[:k] = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
        if fo > 0:
            k = min(fo, n)
            env[n - k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
        out = chunk * env[:, None] * db(s.gain_db)
        if s.pan:
            out[:, 0] *= np.sqrt(1 - max(s.pan, 0)); out[:, 1] *= np.sqrt(1 + min(s.pan, 0))
        start = int(round(s.out_start * sr))
        return start, out

    def mixdown(self, duration: float) -> np.ndarray:
        n = int(round(duration * self.sr))
        buses = {k: np.zeros((n, 2), np.float32) for k in ("music", "game", "sfx")}
        duck = np.zeros(n, np.float32)       # в дБ (отрицательные)
        for s in self.segs:
            start, data = self._render_seg(s, n)
            if start >= n:
                continue
            end = min(n, start + len(data))
            o0 = max(0, -start)
            buses[s.bus][max(start, 0):end] += data[o0:end - start]
            if s.duck_db:
                duck[max(start, 0):end] = np.minimum(duck[max(start, 0):end], s.duck_db)
        for at, smp, g in self.sfx:
            st = int(round(at * self.sr))
            if st >= n:
                continue
            smp = smp if smp.ndim == 2 else np.repeat(smp[:, None], 2, 1)
            end = min(n, st + len(smp))
            o0 = max(0, -st)
            buses["sfx"][max(st, 0):end] += smp[o0:end - st] * db(g)

        # музыка: громкость, приглушение, ФНЧ
        mg = self.music_gain.curve(n, 0.0)
        duck_s = _smooth_env(duck, self.sr, self.duck_attack, self.duck_release)
        music = buses["music"] * (10 ** ((mg + duck_s) / 20.0))[:, None]
        if self.music_lowpass.points:
            music = _lowpass_automated(music, self.music_lowpass.curve(n, 20000.0), self.sr)
        mix = music + buses["game"] + buses["sfx"]
        mix *= (10 ** (self.master_gain.curve(n, 0.0) / 20.0))[:, None]
        return _soft_limit(mix)

    def write(self, path: str, duration: float, loudness: float = -14.0, true_peak: float = -1.0):
        mix = self.mixdown(duration)
        raw = Path(path).with_suffix(".raw.wav")
        _write_wav(str(raw), mix, self.sr)
        loudnorm(str(raw), path, loudness, true_peak, self.sr)
        return path


# ---------------------------------------------------------------- DSP helpers
def _smooth_env(target_db: np.ndarray, sr: int, attack: float, release: float) -> np.ndarray:
    """Сглаживание огибающей приглушения: быстрее вниз (attack), медленнее вверх."""
    # уменьшенная частота дискретизации огибающей → быстро даже на минутах звука
    hop = 64
    t = target_db[::hop].astype(np.float64)
    out = np.zeros_like(t)
    ca = np.exp(-hop / (attack * sr))
    cr = np.exp(-hop / (release * sr))
    y = 0.0
    for i, v in enumerate(t):
        c = ca if v < y else cr
        y = v + (y - v) * c
        out[i] = y
    return np.interp(np.arange(len(target_db)), np.arange(len(out)) * hop, out).astype(np.float32)


def _lowpass_automated(x: np.ndarray, cutoff: np.ndarray, sr: int, block: int = 256) -> np.ndarray:
    """ФНЧ Баттерворта 2-го порядка (12 дБ/окт) с меняющимся срезом (поблочно)."""
    y = np.empty_like(x)
    zi = np.zeros((1, 2, 2))
    for i in range(0, len(x), block):
        fc = float(np.clip(cutoff[i], 30.0, sr * 0.45))
        sos = signal.butter(2, fc, btype="low", fs=sr, output="sos")
        y[i:i + block], zi = signal.sosfilt(sos, x[i:i + block], axis=0, zi=zi)
    return y


def _soft_limit(x: np.ndarray, ceiling: float = 0.97) -> np.ndarray:
    peak = np.max(np.abs(x)) if len(x) else 0
    if peak <= ceiling:
        return x
    # мягкое колено tanh только для пиков
    return (np.tanh(x / ceiling) * ceiling).astype(np.float32)


def _write_wav(path: str, data: np.ndarray, sr: int):
    import soundfile as sf
    sf.write(path, data, sr, subtype="FLOAT")


def loudnorm(src: str, dst: str, I: float = -14.0, TP: float = -1.0, sr: int = SR):
    """Двухпроходная нормализация громкости EBU R128."""
    first = subprocess.run(
        ["ffmpeg", "-v", "info", "-nostdin", "-i", src, "-af",
         f"loudnorm=I={I}:TP={TP}:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True).stderr
    js = json.loads(first[first.rindex("{"):first.rindex("}") + 1])
    af = (f"loudnorm=I={I}:TP={TP}:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:"
          f"offset={js['target_offset']}:linear=true,aresample={sr}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-i", src, "-af", af,
                    "-c:a", "pcm_s24le", dst], check=True)


# ---------------------------------------------------------------- синтез SFX
_rng = np.random.default_rng(7)


def _noise(n):
    return _rng.standard_normal((n, 2)).astype(np.float32)


def boom(dur: float = 2.2, f0: float = 62.0, f1: float = 30.0, sr: int = SR) -> np.ndarray:
    """Низкий кинематографический удар: синус с падающей частотой + «тело» шума."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = f1 + (f0 - f1) * np.exp(-t * 3.0)
    ph = 2 * np.pi * np.cumsum(f) / sr
    sub = np.sin(ph) * np.exp(-t * 2.2)
    sub = np.tanh(sub * 1.6) / np.tanh(1.6)
    thump = _noise(n)[:, 0]
    sos = signal.butter(2, 180, "low", fs=sr, output="sos")
    thump = signal.sosfilt(sos, thump) * np.exp(-t * 18) * 2.5
    click = np.zeros(n); k = int(0.004 * sr); click[:k] = np.hanning(2 * k)[k:] * 0.4
    x = (sub * 0.9 + thump + click).astype(np.float32)
    att = int(0.004 * sr); x[:att] *= np.linspace(0, 1, att)
    return np.stack([x, x], 1) * 0.8


def whoosh(dur: float = 0.55, f_lo: float = 250, f_hi: float = 3500, pan_from: float = -0.7,
           pan_to: float = 0.7, sr: int = SR) -> np.ndarray:
    """Свист пролёта: шум через полосовой фильтр с движущейся частотой + панорама."""
    n = int(dur * sr)
    x = _noise(n)[:, 0]
    y = np.zeros(n, np.float32)
    zi = np.zeros((2, 2))
    block = 256
    for i in range(0, n, block):
        p = i / n
        fc = f_lo * (f_hi / f_lo) ** np.sin(np.pi * p)
        sos = signal.butter(2, [fc * 0.7, min(fc * 1.4, sr * 0.45)], "band", fs=sr, output="sos")
        y[i:i + block], zi = signal.sosfilt(sos, x[i:i + block], zi=zi)
    env = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5
    y = y * env * 2.2
    pan = np.linspace(pan_from, pan_to, n)
    L = y * np.sqrt((1 - pan) / 2); R = y * np.sqrt((1 + pan) / 2)
    return np.stack([L, R], 1).astype(np.float32)


def riser(dur: float = 2.0, sr: int = SR) -> np.ndarray:
    """Нарастание перед ударом: шум с поднимающимся ФВЧ и растущей громкостью."""
    n = int(dur * sr)
    x = _noise(n)
    y = np.zeros_like(x)
    zi = np.zeros((1, 2, 2))   # 1 секция биквада, 2 состояния, 2 канала
    block = 256
    for i in range(0, n, block):
        p = i / n
        fc = 300 * (9000 / 300) ** p
        sos = signal.butter(2, fc, "high", fs=sr, output="sos")
        y[i:i + block], zi = signal.sosfilt(sos, x[i:i + block], axis=0, zi=zi)
    t = np.linspace(0, 1, n)
    env = t ** 2.5
    tone = np.sin(2 * np.pi * np.cumsum(220 * 2 ** (2 * t)) / sr) * 0.25
    y = y * env[:, None] * 0.6 + (tone * env)[:, None]
    return y.astype(np.float32)


def reverse_swell(dur: float = 1.2, sr: int = SR) -> np.ndarray:
    """«Обратная тарелка»: всасывающий подъём к склейке."""
    n = int(dur * sr)
    x = _noise(n)
    sos = signal.butter(2, 3500, "high", fs=sr, output="sos")
    x = signal.sosfilt(sos, x, axis=0)
    env = np.exp(np.linspace(-6, 0, n))
    env[-int(0.01 * sr):] *= np.linspace(1, 0, int(0.01 * sr))
    return (x * env[:, None] * 0.5).astype(np.float32)


def drone(dur: float = 3.0, f0: float = 55.0, fade_in: float = 0.8, fade_out: float = 0.3,
          sr: int = SR) -> np.ndarray:
    """Низкий гул напряжения: две слегка расстроенные синусоиды + «воздух» (тёмный шум).

    Нужен там, где музыка обрывается: настоящая цифровая тишина звучит как сбой,
    а гул держит зрителя в напряжении и передаёт эстафету райзеру.
    """
    n = int(dur * sr)
    t = np.arange(n) / sr
    tone = (np.sin(2 * np.pi * f0 * t) + 0.6 * np.sin(2 * np.pi * (f0 * 1.007) * t + 1.3)
            + 0.25 * np.sin(2 * np.pi * f0 * 2.003 * t))
    tone *= 1 + 0.15 * np.sin(2 * np.pi * 0.7 * t)              # медленная «дышащая» пульсация
    air = signal.sosfilt(signal.butter(2, 380, "low", fs=sr, output="sos"), _noise(n), axis=0)
    y = tone[:, None] * 0.22 + air * 0.9
    env = np.ones(n)
    fi, fo = int(fade_in * sr), int(fade_out * sr)
    if fi:
        env[:fi] = np.linspace(0, 1, fi) ** 2
    if fo:
        env[-fo:] *= np.linspace(1, 0, fo)
    return (y * env[:, None]).astype(np.float32)


def blip(freq: float = 560.0, dur: float = 0.045, sr: int = SR) -> np.ndarray:
    """«Бип» печати текста (квадратная волна, как в играх на Kristal/Deltarune)."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    sq = np.sign(np.sin(2 * np.pi * freq * t)) * 0.18
    env = np.exp(-t * 40)
    x = (sq * env).astype(np.float32)
    return np.stack([x, x], 1)


def typing_blips(text: str, cps: float, freq: float = 560.0, every: int = 2) -> list[tuple[float, np.ndarray]]:
    """Бипы для печатаемого текста: по одному на каждые `every` видимых символов."""
    out = []
    k = 0
    for i, ch in enumerate(c for c in text if c != "\n"):
        if ch.strip() and k % every == 0:
            out.append((i / cps, blip(freq * (1 + 0.03 * ((i * 7) % 3 - 1)))))
        k += 1
    return out
