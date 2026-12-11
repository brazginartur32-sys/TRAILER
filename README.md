# TRAILER: трейлер DELTAPAW

Трейлер игры **DELTAPAW** и движок, который собирает его из двух исходников: геймплея и анимации. Монтаж описан кодом, поэтому любую склейку, ракурс или переход можно поправить одной строкой и пересобрать видео.

- **[SCENARIO.md](SCENARIO.md):** полный сценарий. Таймкоды, кадры, реплики, музыка по тактам, зачем нужен каждый переход.
- **[deltapaw_trailer.py](deltapaw_trailer.py):** монтажный файл трейлера (EDL в виде кода).
- **[trailer_engine/](trailer_engine):** движок.

## Быстрый старт

```bash
pip install -r requirements.txt          # плюс ffmpeg/ffprobe в PATH
scripts/fetch_sources.sh                 # видео из релиза 1.0 → source/

python -m trailer_engine validate   deltapaw_trailer.py     # проверка монтажа
python -m trailer_engine storyboard deltapaw_trailer.py -o out/storyboard.jpg
python -m trailer_engine preview    deltapaw_trailer.py -o out/preview.mp4     # 540p, ~2 мин
python -m trailer_engine render     deltapaw_trailer.py -o out/DELTAPAW_trailer.mp4
python -m trailer_engine render     deltapaw_trailer.py -p res=2160 -o out/DELTAPAW_4k.mp4
```

Другие команды:

| Команда | Что делает |
|---|---|
| `edl` | список шотов с таймкодами исходников |
| `frames -t 8.2 14.3` | отдельные кадры в PNG |
| `audio` | только звуковая дорожка (WAV) |
| `probe source/DELTAPAW.mp4 --from 300 --to 330` | контактный лист исходника, чтобы искать моменты |
| `render --from 60 --to 72` | рендер куска |

## Как устроен движок

```
источники ─► виртуальная камера ─► грейдинг ─► переходы ─► оверлеи ─► x264 (параллельно, кусками)
                                                                    └► микшер звука ─► loudnorm ─► mux
```

| Модуль | Что внутри |
|---|---|
| `tempo.py` | Сетка темпа `Grid(bpm, offset)` и курсор `Cursor.take(beats)`: монтаж задаётся в долях и тактах, склейки сами попадают в бит. |
| `sources.py` | `VideoSource`: кроп (вырезает окно игры из записи телефона), безопасная зона, «опасные зоны» (джойстик), удаление водяного знака (`Watermark`: маска по медиане кадров + инпейнтинг). `FrameReader`: кадрово-точное чтение через ffmpeg, с кэшем и умным seek. |
| `camera.py` | Виртуальная камера `Cam(cx, cy, zoom).to(t, …, ease=…)`. Зум интерполируется в логарифме, поэтому наезды ровные. Есть поворот, тряска `shake`, координаты в долях кадра или в пикселях. Окно 16:9 внутри кадра 4:3 и игрового окна. |
| `raster.py` | Субпиксельная выборка окна (Lanczos / пиксельный «sharp» / area), резкость. `Grade`: экспозиция, контраст, насыщенность, оттенок, лифт, виньетка, bloom, затемнение; всё с ключами по времени. |
| `transitions.py` | `Cut`, `Dissolve`, `Dip`, `Flash`, `LumaFlood` (заливка по яркости, «хвост» дозаливает остатки без призрачных силуэтов), `Dither` (матрица Байера), `Whip` (хлыст с размытием движения), `Iris` (круглый и **кошачий зрачок**), `Pixelate`, `Push`. Выравнивание по склейке: `before` / `center` / `after`. |
| `overlays.py` | Пиксельный текст (Press Start 2P, кириллица) с печатью по буквам, диалоговое окно в стиле Deltarune, вспышки, леттербокс. |
| `audio.py` | Микшер: музыкальные куски с микрофейдами, звук шотов, дакинг музыки под репликами, автоматизация громкости и ФНЧ, мягкий лимитер, двухпроходный loudnorm (−14 LUFS, −1 dBTP). Синтез эффектов: `boom`, `whoosh`, `riser`, `reverse_swell`, `drone`, `blip`. |
| `timeline.py` | `Shot` / `Timeline`: сборка кадра в момент t, проверки (дыры, выход за исходник, опасные зоны, чрезмерный зум), EDL. `Mosaic` + `Cell`: сетка N×M из живых клипов, ячейки появляются по очереди (вспышка, «выпрыгивание» с отскоком, рамка), у каждой своя камера и цвет. |
| `render.py` | Параллельный рендер по кускам (по процессу на ядро), склейка без перекодирования, сверка числа кадров, мукс звука. Раскадровка и контактные листы. |

### Пример шота

```python
a, b = t.take(4)                                   # 4 доли от курсора
shot(game, a, b, 1303.0, "белая кошка исчезает в дупле",
     Cam(0.5, 0.33, 1.8).to(b - a, zoom=2.1, ease="linear"),
     trans=Whip(dur=0.34, direction=1, align="center"),
     grade=Grade(vignette=0.3),
     audio=ShotAudio(gain_db=-1, duck_db=0))
```

## Исходники

Видео лежат в релизе [`1.0`](../../releases/tag/1.0) и в git не хранятся (`.gitignore`):

| Файл | Что это |
|---|---|
| `DELTAPAW.mp4` | геймплей, 1280×720, 24:36 |
| `VID_20261211_142456_771.mp4` | анимация, 1920×1440, 0:55, с музыкой 118 BPM |

Шрифт Press Start 2P распространяется по лицензии SIL OFL 1.1 (`assets/fonts/OFL-PressStart2P.txt`).
