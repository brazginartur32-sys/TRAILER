"""DELTAPAW — трейлер. Монтажный сценарий для trailer_engine.

Структура (подробно и с объяснением каждого перехода — в SCENARIO.md):

  АКТ I   «Полночь»   0:00–0:22  музыка анимации, такты 0–10
  АКТ II  «Прощай»    0:22–0:36  музыка уходит «под воду»; одна непрерывная тема флешбэка из игры
  АКТ III «Город»     0:36–0:52  музыка анимации, такты 11–18 (вход на сильную долю)
  АКТ IV  «Кошки всё понимают»  0:52–1:00  такты 15–18, фильтр закрывается, обрыв
  ФИНАЛ   1:00–1:27  ОДНА музыка — тема игры «тутутуту» (136 BPM), под которую кот падает в дупло:
          дупло → падение и тёмный мир → бой → сетка 2×2 из клипов игры → логотип deltapaw

Звук игры (там играет своя фоновая музыка) под музыкой трейлера не используется нигде —
две музыки никогда не звучат одновременно.

Запуск:  python -m trailer_engine render deltapaw_trailer.py -o out/DELTAPAW_trailer.mp4
"""
from trailer_engine import (Cam, Cell, Cursor, Cut, Dip, Dissolve, Dither, Flash, FlashHit, Grade, Grid,
                            Iris, LumaFlood, Mosaic, Shot, Timeline, VideoSource, Watermark, Whip,
                            boom, load_audio, reverse_swell, riser, whoosh)

ANIM = "source/VID_20261211_142456_771.mp4"   # анимация 1920x1440, 30 fps, музыка 118 BPM
GAME = "source/DELTAPAW.mp4"                  # запись геймплея с телефона 1280x720

BPM = 118.0
G = Grid(bpm=BPM, offset=0.065)               # сетка музыки анимации (время исходника)
BEAT = G.beat_len

# Тема игры «тутутуту» (дупло и падение в тёмный мир): 135.98 BPM, время исходника DELTAPAW.mp4.
# Такт 0 = вступает пульс баса (1310.274). Такты -3..-1 — тихое вступление,
# 0..15 — четыре круга 4-тактовой петли, 16..19 — бридж с тарелками, с 20-го — уже другая музыка.
BPM2 = 135.98
G2 = Grid(bpm=BPM2, offset=1310.274)
BEAT2 = G2.beat_len


def sources():
    anim = VideoSource(
        "anim", ANIM,
        interp="lanczos",
        # ibisPaint-знак в правом нижнем углу: маска строится по кадрам с чёрным фоном
        watermark=Watermark(roi=(1500, 1280, 420, 150), sample_times=(8.0, 9.0, 10.0, 11.0)),
    )
    game = VideoSource(
        "game", GAME,
        crop=(256, 72, 768, 576),       # игровое окно 640x480 (x1.2) внутри записи
        safe=(36, 0, 720, 576),         # слева дуга джойстика, справа кнопка ALT
        interp="lanczos", sharpen=0.35,
        danger_zones=((0, 440, 76, 136),),   # куда заезжает «шляпка» джойстика при ходьбе
    )
    return anim, game


# Готовые ракурсы игрового окна 768x576.
# Рамка реплики занимает x 40..731 (центр 385.5). Зум 1.03 даёт окно 699x393, ровно по центру
# рамки: x 36..735 — рамка стоит симметрично, а кнопки телефона остаются за кадром.
_BOX_Z = 1.03
_BOX_H = 720 / _BOX_Z / (16 / 9)
BOX_BOTTOM = dict(cx=385.5 / 768, cy=(576 - _BOX_H / 2) / 576, zoom=_BOX_Z)   # реплика внизу экрана
BOX_TOP = dict(cx=385.5 / 768, cy=(_BOX_H / 2) / 576, zoom=_BOX_Z)            # реплика вверху экрана

FLASHBACK = Grade(saturation=0.55, contrast=1.06, tint=(0.92, 0.98, 1.06), vignette=0.55, lift=0.015)
DARKWORLD = Grade(contrast=1.08, vignette=0.35)


def cam(**kw):
    return Cam(kw.get("cx", 0.5), kw.get("cy", 0.5), kw.get("zoom", 1.0))


def build(res: int = 1080):
    W = {1080: 1920, 1440: 2560, 2160: 3840}[int(res)]
    H = int(res)
    tl = Timeline(W, H, fps=30)
    anim, game = sources()
    A_AUD = load_audio(ANIM)
    G_AUD = load_audio(GAME)
    mx = tl.mixer

    def shot(src, a, b, src_in, label, camera=None, trans=None, grade=None, **kw):
        # реплики («…») — диалоговые сцены: игрок стоит, джойстик в кадр не заезжает
        kw.setdefault("check_zones", "«" not in label)
        return tl.add(Shot(src, a, b, src_in, cam=camera or Cam(), grade=grade or Grade(),
                           trans_in=trans or Cut(), label=label, **kw))

    # ================================================================ АКТ I «Полночь»
    # Музыка анимации играет как есть: такты 0–10 (0.000 → 22.438).
    end_m1 = G.bar(11)
    mx.music(A_AUD, 0.0, end_m1 + 0.45, 0.0, fade_out=0.45)

    # 1. Глаза в темноте → прыжок на камеру → крупный план (анимация, без склеек)
    a, b = 0.0, G.bar(4)
    c1 = (Cam(0.47, 0.45, 1.0)
          .to(4.75, zoom=1.22, ease="in_out_sine")            # медленный наезд на глаза
          .to(5.30, cx=0.5, cy=0.40, zoom=1.0, ease="out_expo")  # прыжок кота — камера «отшатывается»
          .to(b, zoom=1.07, ease="in_out_sine")
          .shake(5.92, 0.35, amp=0.010, freq=16))
    shot(anim, a, b, 0.0, "глаза → прыжок → крупный", c1)

    # 2. Вход в игру через кошачий зрачок: Дэн будит кота «Эй, приятель! Пора вставать!»
    a, b = G.bar(4), G.bar(6)
    # Зрачок раскрывается из правого глаза кота (0.64, 0.31), а в нём — тот же кот, спящий на кровати:
    # игровая камера стартует крупно так, что кот в кровати стоит ровно в точке зрачка, и отъезжает.
    c2 = (Cam(0.594, 0.616, 2.2)
          .to(1.45, **BOX_BOTTOM, ease="in_out_cubic")
          .to(b - a, zoom=1.04))
    shot(game, a, b, 24.0, "кровать: «Эй, приятель! Пора вставать!»", c2,
         trans=Iris(dur=0.70, shape="cat", center=(0.64, 0.31), align="center"))

    # 3. Кот идёт на свет (анимация) — жёсткая склейка на сильную долю
    a, b = G.bar(6), G.bar(7)
    shot(anim, a, b, 13.30, "кот идёт в свет", Cam(0.5, 0.48, 1.0).to(b - a, zoom=1.09))

    # 4. Свет из двери заливает кадр и становится кухней игры
    a, b = G.bar(7), G.bar(8)
    shot(game, a, b, 43.62, "кухня: «Фух, ты же голоден, верно?»", cam(**BOX_TOP),
         trans=LumaFlood(dur=0.62, soft=0.22, glow=0.9, align="center"))

    # 5. Дэн насыпает корм (игра), камера влетает в миску…
    a, b = G.bar(8), G.bar(9)
    # Ракурс-совпадение: игровая миска (центр ≈ (95, 461) px, ширина ≈54 px) встаёт туда же и того же
    # размера, что миска в анимации в первом кадре шота 6 (центр (0.485, 0.59) кадра, ширина ≈0.59).
    bowl_x, bowl_y = 95.0, 461.0
    z0 = 7.6
    w0 = 720 / z0
    h0 = w0 * 9 / 16
    bowl = dict(cx=bowl_x - (0.485 - 0.5) * w0, cy=bowl_y - (0.52 - 0.5) * h0, zoom=z0)
    dur5 = b - a
    c5 = (Cam(262.0, 372.0, 1.58, px=True)
          .to(dur5 - 0.74, cx=215.0, cy=405.0, zoom=2.0, ease="in_out_sine")   # Дэн присел у миски
          .to(dur5 - 0.12, **bowl, ease="in_expo"))     # рывок в миску; на растворении миска уже стоит
    # (катсцена: игрок джойстик не трогает, поэтому зона помех слева не страшна)
    shot(game, a, b, 52.45 - dur5, "миска: Дэн насыпает корм", c5, interp="sharp", check_zones=False)

    # 6. …и та же миска в анимации: корм сыплется крупным планом (совмещение миска→миска)
    a, b = G.bar(9), G.bar(10)
    shot(anim, a, b, 17.90, "корм в миску (анимация)",
         Cam(0.5, 0.70, 1.15).to(b - a, cy=0.64, zoom=1.04, ease="in_out_sine"),
         trans=Dissolve(dur=0.22, align="center"))

    # 7. «Оранжевая пахнет кем-то, кого здесь давно нет.» — пиксельный дизеринг (прошло время)
    a, b = G.bar(10), G.bar(11)
    shot(game, a, b, 209.40, "куртка: «…кого здесь давно нет»", cam(**BOX_BOTTOM),
         trans=Dither(dur=0.42, cell=6, align="center"))
    # музыка «уходит под воду» и гаснет к флешбэку
    mx.music_lowpass.points += [(G.bar(10) + BEAT, 20000), (end_m1 - 0.05, 380), (end_m1 + 0.5, 200)]
    mx.music_gain.points += [(end_m1 - 0.6, 0.0), (end_m1 + 0.45, -30.0)]
    mx.add_sfx(end_m1 - 1.2, reverse_swell(1.2), gain_db=-17)

    # ================================================================ АКТ II «Прощай»
    # Одна непрерывная тема флешбэка из игры (без скачков на склейках). Берём плотный кусок
    # с начала фразы (309.65 исходника, нота вступает на 309.88): в первых фразах темы длинные паузы почти в тишину.
    a2 = end_m1
    t = Cursor(a2, BPM)
    a, b = t.take_sec(3.40)
    shot(game, a, b, 301.60, "флешбэк: «Всё. …Сегодня я ухожу.»", Cam(**BOX_BOTTOM).to(b - a, zoom=1.04),
         grade=FLASHBACK, trans=Dip(dur=0.50, align="center"))
    a, b = t.take_sec(2.90)
    shot(game, a, b, 367.00, "«Не бросай меня! Ты единственное…»", cam(**BOX_TOP), grade=FLASHBACK)
    a, b = t.take_sec(2.90)
    shot(game, a, b, 372.70, "«Тебя спасти я не смогла…»", cam(**BOX_TOP), grade=FLASHBACK)
    a, b = t.take_sec(1.95)
    g4 = Grade(**{**FLASHBACK.__dict__, "keys": [(1.35, {"fade": 0.0}), (1.95, {"fade": 0.55})]})
    shot(game, a, b, 376.00, "«Прощай, Дэн.»", Cam(**BOX_TOP).to(b - a, zoom=1.04), grade=g4)
    # Память рассыпается пикселями → утро, Дэн зовёт гулять.
    # Реплика доходит до «…оба одичаем.» и замирает (дальше игра начинает «Давай н…» — не берём).
    a, b = t.take_sec(2.60)
    s12 = 414.25
    shot(game, a, b, s12, "«Пойдём гулять, а то мы оба одичаем»", cam(**BOX_BOTTOM),
         trans=Dither(dur=0.55, cell=6, align="center"), time_map=lambda u: min(u, 416.78 - s12))
    a3 = t.t
    FB = 309.65
    mx.clip(G_AUD, FB, FB + (a3 - 0.1 - a2), a2, bus="game", gain_db=1.0,
            fade_in=0.05, fade_out=2.7)   # гаснет на «сейчас» (шот 12), к вступлению акта III — тишина
    # сброс автоматизации музыки к вступлению акта III (в паузе музыки не слышно)
    mx.music_gain.points += [(a3 - 0.5, -30.0), (a3 - 0.02, 0.0)]
    mx.music_lowpass.points += [(a3 - 0.5, 200), (a3 - 0.02, 20000)]

    # ================================================================ АКТ III «Город»
    # Музыка анимации возвращается с такта 11 точно на склейке (сильная доля).
    mx.music(A_AUD, G.bar(11), G.bar(19), a3, fade_in=0.01, fade_out=0.012)
    mx.add_sfx(a3 - 0.9, reverse_swell(0.9), gain_db=-15)
    t = Cursor(a3, BPM)

    a, b = t.take(4)
    shot(anim, a, b, 21.95, "мальчик выходит (анимация)", Cam(0.44, 0.40, 1.12).to(b - a, cx=0.58, ease="linear"))
    a, b = t.take(4)
    shot(anim, a, b, 23.10, "кот догоняет (анимация)", Cam(0.42, 0.625, 1.0).to(b - a, cx=0.60, ease="linear"))
    # Хлыст-панорама по ходу движения кота: из анимации — в игру
    a, b = t.take(3)
    shot(game, a, b, 435.02, "дом: Дэн и кот выходят", Cam(0.44, 0.40, 1.5).to(b - a, cx=0.48, zoom=1.42),
         trans=Whip(dur=0.34, direction=1, align="center"))
    mx.add_sfx(a - 0.22, whoosh(0.45, pan_from=-0.8, pan_to=0.8), gain_db=-14)
    town = [  # (src_in, cx, cy, zoom → zoom2, подпись)
        (493.80, 0.45, 0.36, 1.30, 1.38, "улица: прохожий с книгами"),
        (609.00, 0.50, 0.30, 1.30, 1.38, "кафе Ricardo's"),
        (670.40, 0.47, 0.42, 1.40, 1.48, "площадь со статуей, уличный певец"),
        (948.00, 0.47, 0.36, 1.25, 1.32, "музей"),
        (932.00, 0.50, 0.37, 1.25, 1.32, "школа с часами"),
        (1157.40, 0.50, 0.48, 1.22, 1.30, "пруд, белая кошка"),
    ]
    for src_in, cx, cy, z1, z2, label in town:
        a, b = t.take(2)
        shot(game, a, b, src_in, label, Cam(cx, cy, z1).to(b - a, zoom=z2, ease="linear"))
    a, b = t.take(4)
    shot(game, a, b, 1031.00, "«…в парк хочешь?» → «МЯЯЯУ (Да)»", cam(**BOX_BOTTOM))
    a, b = t.take(5)
    shot(game, a, b, 1044.62, "«Привет, Дэн!» (рыжая девушка)", cam(**BOX_BOTTOM))
    a4 = t.t

    # ================================================================ АКТ IV «Кошки всё понимают»
    mx.music(A_AUD, G.bar(15), G.bar(19), a4, fade_in=0.012, fade_out=0.06)
    t = Cursor(a4, BPM)
    # Графическое совпадение: в игре Дэн слева, девушка справа → в анимации так же
    a, b = t.take(3)
    shot(anim, a, b, 26.55, "встреча (анимация)", Cam(0.5, 0.375, 1.0).to(b - a, zoom=1.05))
    a, b = t.take(3)
    shot(anim, a, b, 29.90, "кошки знакомятся, белая подмигивает", Cam(0.5, 0.625, 1.0).to(b - a, zoom=1.06))
    a, b = t.take(4)
    shot(game, a, b, 1113.40, "«…кошки всё понимают, просто сказать ничего не могут»", cam(**BOX_BOTTOM))
    # Ответ кота: медленное моргание (кошачье «я тебя люблю»)
    a, b = t.take(2)
    shot(anim, a, b, 34.00, "чёрный кот медленно моргает", Cam(0.5, 0.40, 1.12).to(b - a, zoom=1.18))
    a, b = t.take(4)
    shot(game, a, b, 1257.00, "«Объявления о пропавших животных…»", cam(**BOX_BOTTOM))
    stop = t.t
    mx.music_lowpass.points += [(a4 + 8 * BEAT, 20000), (stop - 0.05, 700), (stop + 0.01, 20000)]
    mx.music_gain.points += [(a4 + 8 * BEAT, 0.0), (stop - 0.05, -3.0), (stop, -60.0), (stop + 0.01, 0.0)]

    # ================================================================ ФИНАЛ: одна музыка «тутутуту»
    # Тема игры идёт непрерывно с тихого вступления (1304.15 исходника — сразу после обрыва),
    # пульс баса вступает ровно на падении кота. Склейки финала стоят на её долях (136 BPM).
    S0 = 1304.15
    T = lambda S: stop + (S - S0)                 # время исходника темы → время трейлера (кусок 1)
    fall = T(G2.bar(0))
    battle = fall + 16 * BEAT2                     # = T(G2.bar(4)): сюда подклеен бридж (такт 16)
    logo = battle + 16 * BEAT2                     # = конец бриджа (такт 20)
    mx.music(G_AUD, S0, G2.bar(4), stop, fade_in=0.02, fade_out=0.006)
    mx.music(G_AUD, G2.bar(16), G2.bar(20), battle, fade_in=0.006, fade_out=0.015)
    # Под логотипом петля возвращается «из-за стены»: глухо (ФНЧ) и тает до самого конца
    # (последнюю секунду гасит общий фейд мастера).
    mx.music(G_AUD, G2.bar(0), G2.bar(4), logo, fade_in=0.006, fade_out=1.0, gain_db=-2.0)
    mx.music_lowpass.points += [(logo - 0.006, 20000), (logo + 0.004, 1100), (logo + 5.6, 320)]
    mx.music_gain.points += [(logo - 0.006, 0.0), (logo + 0.004, -2.0), (logo + 5.6, -13.0)]

    # Дупло: белая кошка исчезает, затем Полночь лезет следом (игра сама уходит в чёрное)
    a, b = stop, T(G2.bar(-2))
    shot(game, a, b, 1303.20, "белая кошка исчезает в дупле",
         Cam(0.5, 0.33, 1.8).to(b - a, zoom=2.1, ease="linear"), grade=Grade(vignette=0.3))
    a, b = b, fall
    shot(game, a, b, 1329.30 - (b - a), "Полночь лезет следом",
         Cam(0.54, 0.42, 2.1).to(b - a, cx=0.53, cy=0.28, zoom=2.6, ease="in_out_sine"),
         grade=Grade(exposure=0.25, vignette=0.4))
    mx.add_sfx(fall - 2.4, riser(2.4), gain_db=-17)

    # Падение: пульс «тутутуту» вступает вместе с ударом
    mx.add_sfx(fall, boom(2.4), gain_db=-6)
    mx.add_sfx(fall + 0.05, whoosh(0.9, f_lo=180, f_hi=2400, pan_from=-0.5, pan_to=0.4), gain_db=-14)
    t = Cursor(fall, BPM2)
    a, b = t.take(4)
    shot(game, a, b, 1331.45, "падение в луче света",
         Cam(0.38, 0.40, 1.40).to(b - a, cx=0.43, cy=0.47, zoom=1.55, ease="linear"), grade=DARKWORLD)
    tl.overlay(FlashHit(a, a + 0.35, strength=0.55))
    a, b = t.take(2)
    shot(game, a, b, 1335.50, "кот парит во тьме",
         Cam(0.58, 0.78, 2.0).to(b - a, cx=0.62, cy=0.52, zoom=2.2, rot=-4, ease="out_quad"), grade=DARKWORLD)
    a, b = t.take(4)
    shot(game, a, b, 1345.90, "тёмный мир: кот просыпается в гнезде",
         Cam(0.47, 0.50, 1.70).to(b - a, zoom=1.85, ease="linear"), grade=DARKWORLD)
    a, b = t.take(6)
    shot(game, a, b, 1375.05 - (b - a), "кот идёт, сверху спускается тень",
         Cam(0.50, 0.40, 1.15).to(b - a, zoom=1.30, ease="linear"), grade=DARKWORLD)

    # Бой — на вход бриджа с тарелками
    mx.add_sfx(battle, boom(1.4, f0=72, f1=40), gain_db=-11)
    a, b = t.take(2)
    shot(game, a, b, 1376.00, "БОЙ: рамка появляется", Cam(0.5, 0.38, 1.35).to(b - a, zoom=1.5), grade=DARKWORLD,
         trans=Flash(dur=0.16, strength=0.7))
    a, b = t.take(1)
    shot(game, a, b, 1377.00, "когти сыплются, сердце уворачивается", Cam(0.5, 0.354, 1.9).shake(0.02, 0.3, 0.008),
         grade=DARKWORLD)
    a, b = t.take(1)
    shot(game, a, b, 1378.95, "красные столбы", Cam(0.5, 0.354, 2.1).to(b - a, zoom=2.3).shake(0.0, 0.4, 0.012),
         grade=DARKWORLD)

    # Сетка 2×2: клипы игры появляются по одному на каждые две доли —
    # левый верхний → правый верхний → левый нижний → правый нижний, все играют.
    a, b = t.t, logo
    cells = [
        Cell(game, 270.60, 0 * BEAT2, Cam(0.50, 0.46, 1.53), label="мини-игра: рыбалка"),
        Cell(game, 824.00, 2 * BEAT2, Cam(0.53, 0.20, 2.00).to(4.5, zoom=2.1), label="музей"),
        Cell(game, 1171.00, 4 * BEAT2, Cam(0.52, 0.45, 1.25).to(3.6, zoom=1.32), label="площадка: девушка и кошки"),
        Cell(game, 1383.40, 6 * BEAT2, Cam(0.52, 0.47, 1.30), grade=DARKWORLD, label="бой: удар на 99, HP 1/100"),
    ]
    tl.add(Mosaic(game, a, b, cells[0].src_in, cells=cells, label="сетка 2×2: клипы игры", drift=0.02))
    for c in cells:
        mx.add_sfx(a + c.appear, boom(0.45, f0=120, f1=70), gain_db=-15)

    # Логотип deltapaw из анимации: проявляется, кот прыгает на лапку — и стоп (без «7»)
    mx.add_sfx(logo - 0.9, reverse_swell(0.9), gain_db=-16)
    mx.add_sfx(logo, boom(3.0, f0=52, f1=27), gain_db=-5)
    logo_src = 40.45                               # на ударе надпись уже проявляется
    logo_freeze = 44.68 - logo_src                 # кот приземлился; дальше в анимации наезд в лапку
    end = logo + logo_freeze + 1.4
    shot(anim, logo, end, logo_src, "логотип deltapaw", Cam(0.5, 0.43, 1.0).to(end - logo, zoom=1.03),
         time_map=lambda u: min(u, logo_freeze),
         grade=Grade(keys=[(end - logo - 0.9, {"fade": 0.0}), (end - logo, {"fade": 1.0})]))
    mx.master_gain.points += [(end - 1.2, 0.0), (end, -45.0)]
    tl.duration = end
    tl.notes.append(f"Длительность: {end:.2f} с")
    return tl
