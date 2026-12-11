"""Источники видео/аудио: чтение кадров через ffmpeg, подготовка исходников.

* `VideoSource` — описание исходника (путь, обрезка, «безопасная» зона кадра,
  способ масштабирования, очистка водяного знака).
* `FrameReader` — последовательное чтение кадров с кэшем и автоматической
  перемоткой (ffmpeg -ss перед -i = точный поиск по кадрам).
* `load_audio` — аудиодорожка исходника в float32 стерео (с кэшем .npy).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

CACHE_DIR = Path(os.environ.get("TRAILER_CACHE", "build/cache"))


def _probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _fps(stream: dict) -> float:
    num, den = stream.get("avg_frame_rate", "30/1").split("/")
    return float(num) / float(den or 1)


@dataclass
class Watermark:
    """Полупрозрачный водяной знак в фиксированном месте кадра (ibisPaint).

    Маска вычисляется автоматически: медиана нескольких кадров, где под знаком
    чёрный фон → всё светлое в ROI = знак. Затем знак закрашивается inpaint'ом.
    """
    roi: tuple[int, int, int, int]                 # x, y, w, h в координатах подготовленного кадра
    sample_times: tuple[float, ...] = (8.0, 9.0, 10.0, 11.0)
    threshold: float = 22.0
    dilate: int = 4
    _mask: Optional[np.ndarray] = field(default=None, repr=False)

    def build_mask(self, src: "VideoSource") -> np.ndarray:
        if self._mask is not None:
            return self._mask
        key = hashlib.md5(f"{src.path}{self.roi}{self.sample_times}{self.threshold}{self.dilate}".encode()).hexdigest()[:10]
        cache = CACHE_DIR / f"wm_{key}.png"
        if cache.exists():
            self._mask = cv2.imread(str(cache), cv2.IMREAD_GRAYSCALE)
            return self._mask
        x, y, w, h = self.roi
        frames = []
        for t in self.sample_times:
            r = FrameReader(src, raw=True)
            fr = r.get(src.index_of(t))
            r.close()
            frames.append(cv2.cvtColor(fr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32))
        med = np.median(np.stack(frames), axis=0)
        mask = (med > self.threshold).astype(np.uint8) * 255
        if self.dilate:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilate + 1,) * 2)
            mask = cv2.dilate(mask, k)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cache), mask)
        self._mask = mask
        return mask

    def apply(self, frame: np.ndarray, src: "VideoSource") -> np.ndarray:
        mask = self.build_mask(src)
        x, y, w, h = self.roi
        roi = np.ascontiguousarray(frame[y:y + h, x:x + w])
        frame[y:y + h, x:x + w] = cv2.inpaint(roi, mask, 5, cv2.INPAINT_TELEA)
        return frame


@dataclass
class VideoSource:
    """Исходное видео.

    crop      — вырезка «полезной» части кадра (для записи с телефона — игровое окно);
    safe      — прямоугольник внутри подготовленного кадра, куда камере можно
                смотреть (вне его — экранные кнопки телефона и т.п.);
    interp    — 'lanczos' (по умолчанию), 'sharp' (sharp-bilinear для пиксель-арта),
                'nearest';
    sharpen   — сила лёгкого unsharp-mask после увеличения (0 = выкл.);
    watermark — опциональная чистка водяного знака.
    """
    name: str
    path: str
    crop: Optional[tuple[int, int, int, int]] = None   # x, y, w, h
    safe: Optional[tuple[int, int, int, int]] = None   # x, y, w, h (в координатах после crop)
    interp: str = "lanczos"
    sharpen: float = 0.0
    watermark: Optional[Watermark] = None
    color_matrix: str = "bt709"
    danger_zones: tuple[tuple[int, int, int, int], ...] = ()  # для validate: где бывают помехи

    def __post_init__(self):
        if not Path(self.path).exists():
            raise FileNotFoundError(
                f"Нет исходника {self.path}. Запустите scripts/fetch_sources.sh")
        info = _probe(self.path)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        self.src_w, self.src_h = int(v["width"]), int(v["height"])
        self.fps = _fps(v)
        self.duration = float(info["format"]["duration"])
        self.has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
        if self.crop is None:
            self.crop = (0, 0, self.src_w, self.src_h)
        _, _, self.w, self.h = self.crop
        if self.safe is None:
            self.safe = (0, 0, self.w, self.h)

    # кадр с индексом i имеет pts = i / fps
    def index_of(self, t: float) -> int:
        return int(round(t * self.fps))

    def time_of(self, idx: int) -> float:
        return idx / self.fps

    def vf(self) -> str:
        x, y, w, h = self.crop
        parts = []
        if (x, y, w, h) != (0, 0, self.src_w, self.src_h):
            parts.append(f"crop={w}:{h}:{x}:{y}")
        parts.append(f"scale=in_color_matrix={self.color_matrix}:in_range=tv:out_range=pc"
                     ":flags=accurate_rnd+full_chroma_int+lanczos")
        parts.append("format=bgr24")
        return ",".join(parts)


class FrameReader:
    """Последовательный ридер кадров с LRU-кэшем.

    get(idx) отдаёт кадр с pts = idx/fps. Если просят кадр «назад» или сильно
    вперёд — ffmpeg перезапускается с точной перемоткой.
    """

    def __init__(self, src: VideoSource, cache_frames: int = 12, raw: bool = False):
        self.src = src
        self.raw = raw              # raw=True: без чистки водяного знака (для построения маски)
        self.proc: Optional[subprocess.Popen] = None
        self.next_idx = -1
        self.cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.cache_frames = cache_frames
        self.frame_bytes = src.w * src.h * 3
        self.max_idx = int(src.duration * src.fps) - 1

    def _start(self, idx: int):
        self.close()
        seek = max(0.0, (idx - 0.5) / self.src.fps)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{seek:.6f}", "-i", self.src.path,
               "-an", "-sn", "-vf", self.src.vf(), "-f", "rawvideo", "pipe:1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.frame_bytes * 2)
        self.next_idx = max(idx, 1) if seek > 0 else self._first_index()

    def _first_index(self) -> int:
        # первый кадр файла может иметь pts > 0 (у записи с телефона pts0 = 1/30)
        info = _probe(self.src.path)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        return int(round(float(v.get("start_time", 0) or 0) * self.src.fps))

    def _read_one(self) -> Optional[np.ndarray]:
        buf = self.proc.stdout.read(self.frame_bytes)
        if buf is None or len(buf) < self.frame_bytes:
            return None
        fr = np.frombuffer(buf, np.uint8).reshape(self.src.h, self.src.w, 3).copy()
        if self.src.watermark is not None and not self.raw:
            fr = self.src.watermark.apply(fr, self.src)
        return fr

    def get(self, idx: int) -> np.ndarray:
        idx = int(min(max(idx, 0), self.max_idx))
        if idx in self.cache:
            self.cache.move_to_end(idx)
            return self.cache[idx]
        if self.proc is None or idx < self.next_idx or idx > self.next_idx + 90:
            self._start(idx)
        frame = None
        while self.next_idx <= idx:
            fr = self._read_one()
            if fr is None:     # конец файла: отдаём последний известный кадр
                break
            frame = fr
            self.cache[self.next_idx] = fr
            self.next_idx += 1
            while len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)
        if idx in self.cache:
            return self.cache[idx]
        if frame is not None:
            return frame
        if self.cache:
            return next(reversed(self.cache.values()))
        return np.zeros((self.src.h, self.src.w, 3), np.uint8)

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdout.close()
            except Exception:
                pass
            self.proc.kill()
            self.proc.wait()
            self.proc = None


class ReaderPool:
    """Один ридер на (источник, шот) — чтобы два шота из одного исходника
    в переходе не дёргали перемотку друг у друга."""

    def __init__(self):
        self.readers: dict[tuple[str, str], FrameReader] = {}

    def get(self, src: VideoSource, key: str) -> FrameReader:
        k = (src.name, key)
        if k not in self.readers:
            self.readers[k] = FrameReader(src)
        return self.readers[k]

    def release_except(self, keys: set[str]):
        for k in list(self.readers):
            if k[1] not in keys:
                self.readers.pop(k).close()

    def close(self):
        for r in self.readers.values():
            r.close()
        self.readers.clear()


def load_audio(path: str, sr: int = 48000) -> np.ndarray:
    """Аудио исходника → float32 [n, 2], с кэшем."""
    st = os.stat(path)
    key = hashlib.md5(f"{path}{st.st_size}{st.st_mtime}{sr}".encode()).hexdigest()[:12]
    cache = CACHE_DIR / f"audio_{Path(path).stem}_{key}.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "2",
                          "-ar", str(sr), "-f", "f32le", "pipe:1"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).reshape(-1, 2)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, a)
    return a
