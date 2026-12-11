"""trailer_engine — движок монтажа трейлера DELTAPAW.

Сценарий трейлера — обычный Python-файл с функцией build() -> Timeline
(см. deltapaw_trailer.py). Запуск: `python -m trailer_engine --help`.
"""
from . import audio, easing
from .audio import Mixer, blip, boom, drone, reverse_swell, riser, typing_blips, whoosh
from .camera import Cam
from .overlays import DialogBox, FlashHit, Letterbox, Solid, Text
from .raster import Grade
from .sources import VideoSource, Watermark, load_audio
from .tempo import Cursor, Grid
from .timeline import Cell, Mosaic, Shot, ShotAudio, Timeline
from .transitions import (Cut, Dip, Dissolve, Dither, Flash, Iris, LumaFlood, Pixelate,
                          Push, Transition, Whip)

__all__ = [
    "audio", "easing", "Mixer", "blip", "boom", "drone", "reverse_swell", "riser", "typing_blips", "whoosh",
    "Cam", "DialogBox", "FlashHit", "Letterbox", "Solid", "Text", "Grade", "VideoSource",
    "Watermark", "load_audio", "Cursor", "Grid", "Cell", "Mosaic", "Shot", "ShotAudio", "Timeline", "Cut", "Dip",
    "Dissolve", "Dither", "Flash", "Iris", "LumaFlood", "Pixelate", "Push", "Transition", "Whip",
]
