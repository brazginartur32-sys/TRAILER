"""Рендер: параллельно по кускам → склейка без перекодирования → звук.

Каждый воркер заново строит таймлайн из файла сценария (так проще, чем
передавать объекты между процессами), рендерит свой непрерывный диапазон
кадров и кодирует его тем же набором параметров x264. Куски склеиваются
concat-демуксером без перекодирования, затем подмешивается готовый звук.
"""
from __future__ import annotations

import importlib.util
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .raster import to_u8
from .sources import ReaderPool

BUILD = Path("build")


def load_timeline(script: str, **params):
    spec = importlib.util.spec_from_file_location("trailer_script", script)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(script).resolve().parent))
    spec.loader.exec_module(mod)
    tl = mod.build(**params)
    tl.finalize()
    return tl


def _encoder_cmd(path: str, w: int, h: int, fps: float, preset: str, crf: int, tune: str = "animation"):
    return ["ffmpeg", "-v", "error", "-y", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "pipe:0",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd,format=yuv420p",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-tune", tune,
            "-profile:v", "high", "-g", str(int(fps * 2)), "-bf", "3",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-an", path]


def _worker(args):
    script, params, i0, i1, out, preset, crf, scale = args
    tl = load_timeline(script, **params)
    if scale != 1.0:
        tl.width, tl.height = int(tl.width * scale) // 2 * 2, int(tl.height * scale) // 2 * 2
    pool = ReaderPool()
    enc = subprocess.Popen(_encoder_cmd(out, tl.width, tl.height, tl.fps, preset, crf), stdin=subprocess.PIPE)
    ctx: dict = {}
    t_start = time.time()
    for i in range(i0, i1):
        t = i / tl.fps
        img = tl.frame(t, pool, ctx)
        enc.stdin.write(to_u8(img).tobytes())
        if i % 30 == 0:
            pool.release_except(tl.live_keys(t))
    enc.stdin.close()
    enc.wait()
    pool.close()
    return out, i1 - i0, time.time() - t_start


def render(script: str, out_path: str, params: Optional[dict] = None, workers: int = 0,
           preset: str = "slow", crf: int = 15, scale: float = 1.0, t_from: float = 0.0,
           t_to: Optional[float] = None, audio: bool = True):
    params = params or {}
    BUILD.mkdir(exist_ok=True)
    tl = load_timeline(script, **params)
    for m in tl.validate():
        print("ВНИМАНИЕ:", m)
    dur = tl.duration if t_to is None else min(t_to, tl.duration)
    n0, n1 = int(round(t_from * tl.fps)), int(round(dur * tl.fps))
    workers = workers or max(1, os.cpu_count() or 1)
    step = math.ceil((n1 - n0) / workers)
    jobs = []
    stamp = f"{os.getpid()}"
    for k in range(workers):
        a, b = n0 + k * step, min(n1, n0 + (k + 1) * step)
        if a >= b:
            continue
        jobs.append((script, params, a, b, str(BUILD / f"seg_{stamp}_{k:02d}.mp4"), preset, crf, scale))
    print(f"Рендер {n1 - n0} кадров ({(n1 - n0) / tl.fps:.1f} с) в {len(jobs)} потоков…")
    t0 = time.time()
    if len(jobs) == 1:
        results = [_worker(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            results = pool.map(_worker, jobs)
    print(f"Кадры готовы за {time.time() - t0:.1f} с")
    lst = BUILD / f"segs_{stamp}.txt"
    lst.write_text("".join(f"file '{Path(r[0]).resolve()}'\n" for r in results))
    video_only = BUILD / f"video_{stamp}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(video_only)], check=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if audio:
        wav = BUILD / "audio_master.wav"
        tl.mixer.write(str(wav), tl.duration)
        a_off = t_from
        v_dur = (n1 - n0) / tl.fps
        # Не «-shortest»: в ffmpeg 6 он режет хвост видео на несколько кадров из-за буфера
        # чередования. Звук добиваем тишиной (apad) и режем выход ровно по длине видео.
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video_only), "-ss", f"{a_off:.3f}",
                        "-i", str(wav),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "apad",
                        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
                        "-t", f"{v_dur:.6f}", "-movflags", "+faststart", out_path], check=True)
        _check_frames(out_path, n1 - n0)
    else:
        os.replace(video_only, out_path)
    for r in results:
        Path(r[0]).unlink(missing_ok=True)
    lst.unlink(missing_ok=True)
    video_only.unlink(missing_ok=True)
    print(f"Готово: {out_path}")
    return out_path


def _check_frames(path: str, expected: int):
    """Сверка числа кадров в готовом файле с таймлайном (ловит потери при склейке/муксе)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        got = int(r.stdout.strip())
    except ValueError:
        return
    if got != expected:
        print(f"ВНИМАНИЕ: в {path} {got} кадров, ожидалось {expected}")


# ------------------------------------------------------------------ инструменты
def render_frames(script: str, times: list[float], out_dir: str, params: Optional[dict] = None,
                  scale: float = 1.0) -> list[str]:
    tl = load_timeline(script, **(params or {}))
    if scale != 1.0:
        tl.width, tl.height = int(tl.width * scale) // 2 * 2, int(tl.height * scale) // 2 * 2
    pool = ReaderPool()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = []
    for t in times:
        img = tl.frame(t, pool, {})
        p = str(Path(out_dir) / f"frame_{t:07.3f}.png")
        cv2.imwrite(p, to_u8(img))
        paths.append(p)
    pool.close()
    return paths


def storyboard(script: str, out_path: str, params: Optional[dict] = None, cols: int = 5,
               thumb_w: int = 384) -> str:
    """Раскадровка: середина каждого шота + середина каждого перехода, с подписями."""
    tl = load_timeline(script, **(params or {}))
    th = int(thumb_w * tl.height / tl.width)
    scale = thumb_w / tl.width
    tl.width, tl.height = thumb_w * 2, th * 2      # рендерим вдвое крупнее и уменьшаем
    pool = ReaderPool()
    cards = []
    for sh in sorted(tl.shots, key=lambda s: s.start):
        for frac, tag in ((0.5, ""),):
            t = sh.start + sh.dur * frac
            img = cv2.resize(to_u8(tl.frame(t, pool, {})), (thumb_w, th), interpolation=cv2.INTER_AREA)
            if sh.trans_in.dur > 0 or type(sh.trans_in).__name__ != "Cut":
                a, b = sh.trans_in.window(sh.start)
                tm = (a + b) / 2
                timg = cv2.resize(to_u8(tl.frame(tm, pool, {})), (thumb_w, th), interpolation=cv2.INTER_AREA)
                cards.append(_label(timg, f"{tm:6.2f}s  ⇢ {type(sh.trans_in).__name__}", (80, 200, 255)))
            s0, s1 = sh.src_range()
            cards.append(_label(img, f"{sh.start:6.2f}s {sh.src.name} {s0:.1f}  {sh.label}"[:60], (255, 255, 255)))
    pool.close()
    rows = []
    blank = np.zeros_like(cards[0])
    for i in range(0, len(cards), cols):
        row = cards[i:i + cols] + [blank] * (cols - len(cards[i:i + cols]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    cv2.imwrite(out_path, sheet)
    _ = scale
    return out_path


_LABEL_FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


def _label_font(size: int = 13):
    from PIL import ImageFont
    for f in _LABEL_FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _label(img, text, color):
    """Подпись карточки раскадровки (PIL — чтобы кириллица и «→» не превращались в «?»)."""
    from PIL import Image, ImageDraw
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    pil = Image.fromarray(img[..., ::-1])
    ImageDraw.Draw(pil).text((4, 3), text, font=_label_font(13), fill=tuple(color))
    return np.ascontiguousarray(np.asarray(pil)[..., ::-1])


def probe_sheet(src_path: str, t0: float, t1: float, step: float, out_path: str,
                crop: Optional[tuple] = None, cols: int = 6, thumb_w: int = 320) -> str:
    """Контактный лист исходника с таймкодами — для подбора точек входа."""
    vf = []
    if crop:
        x, y, w, h = crop
        vf.append(f"crop={w}:{h}:{x}:{y}")
    vf.append(f"fps=1/{step}")
    vf.append(f"scale={thumb_w}:-2")
    vf.append(f"drawtext=text='%{{pts\\:flt\\:{t0}}}':x=4:y=4:fontsize=16:fontcolor=yellow:box=1:boxcolor=black")
    n = int(math.ceil((t1 - t0) / step))
    rows = math.ceil(n / cols)
    vf.append(f"tile={cols}x{rows}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0}", "-t", f"{t1 - t0}", "-i", src_path,
                    "-vf", ",".join(vf), "-frames:v", "1", out_path], check=True)
    return out_path
