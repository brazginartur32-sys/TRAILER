"""DELTAPAW — трейлер. Монтажный сценарий для trailer_engine.

Структура (подробно и с объяснением каждого перехода — в SCENARIO.md):

  АКТ I   «Полночь»   0:00–0:22  музыка анимации, такты 0–10
  АКТ II  «Прощай»    0:22–0:36  музыка уходит «под воду», звучит сама игра
  АКТ III «Город»     0:36–0:52  музыка, такты 11–18 (вход на сильную долю)
  АКТ IV  «Кошки всё понимают»  0:52–1:00  такты 15–18 + нарастающий ФНЧ
  ОБРЫВ   «Дупло»     1:00–1:05  музыка оборвана: звук игры, низкий гул, райзер
  АКТ V   «Падение»   1:05–1:10  такты 19–21, быстрые склейки в бит
  ФИНАЛ   логотип + «7» 1:10–1:25  анимация в родной синхронизации с музыкой

Запуск:  python -m trailer_engine render deltapaw_trailer.py -o out/DELTAPAW_trailer.mp4
"""
from trailer_engine import (Cam, Cursor, Cut, Dip, Dissolve, Dither, Flash, FlashHit, Grade, Grid,
                            Iris, LumaFlood, Shot, ShotAudio, Timeline, VideoSource, Watermark, Whip,
                            boom, drone, load_audio, reverse_swell, riser, whoosh)

ANIM = "source/VID_20261211_142456_771.mp4"   # анимация 1920x1440, 30 fps, музыка 118 BPM
GAME = "source/DELTAPAW.mp4"                  # запись геймплея с телефона 1280x720

BPM = 118.0
G = Grid(bpm=BPM, offset=0.065)               # сетка музыки анимации (время исходника)
BEAT = G.beat_len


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
    mx = tl.mixer
    blips = ShotAudio(gain_db=-7, duck_db=-7)            # «бипы» печати игровых реплик под музыкой
    ambience = ShotAudio(gain_db=-15, duck_db=-2)        # жизнь игры под монтажом

    def shot(src, a, b, src_in, label, camera=None, trans=None, grade=None, audio=None, **kw):
        # реплики («…») — диалоговые сцены: игрок стоит, джойстик в кадр не заезжает
        kw.setdefault("check_zones", "«" not in label)
        return tl.add(Shot(src, a, b, src_in, cam=camera or Cam(), grade=grade or Grade(),
                           trans_in=trans or Cut(), audio=audio, label=label, **kw))

    # ================================================================ АКТ I «Полночь»
    # Музыка анимации играет как есть: такты 0–10 (0.000 → 22.438).
    end_m1 = G.bar(11)
    mx.music(A_AUD, 0.0, end_m1 + 0.45, 0.0, fade_out=0.45)
    t = Cursor(0.0, BPM)

    # 1. Глаза в темноте → прыжок на камеру → крупный план (анимация, без склеек)
    a, b = 0.0, G.bar(4)
    c1 = (Cam(0.47, 0.45, 1.0)
          .to(4.75, zoom=1.22, ease="in_out_sine")            # медленный наезд на глаза
          .to(5.30, cx=0.5, cy=0.40, zoom=1.0, ease="out_expo")  # прыжок кота — камера «отшатывается»
          .to(b, zoom=1.07, ease="in_out_sine")
          .shake(5.92, 0.35, amp=0.010, freq=16))
    shot(anim, a, b, 0.0, "глаза → прыжок → крупный", c1)

    # 2. Вход в игру через кошачий зрачок: Dan будит кота «Эй, приятель! Пора вставать!»
    a, b = G.bar(4), G.bar(6)
    # Зрачок раскрывается из правого глаза кота (0.64, 0.31), а в нём — тот же кот, спящий на кровати:
    # игровая камера стартует крупно так, что кот в кровати стоит ровно в точке зрачка, и отъезжает.
    c2 = (Cam(0.594, 0.616, 2.2)
          .to(1.45, **BOX_BOTTOM, ease="in_out_cubic")
          .to(b - a, zoom=1.04))
    shot(game, a, b, 24.0, "кровать: «Эй, приятель! Пора вставать!»", c2,
         trans=Iris(dur=0.70, shape="cat", center=(0.64, 0.31), align="center"), audio=blips)

    # 3. Кот идёт на свет (анимация) — жёсткая склейка на сильную долю
    a, b = G.bar(6), G.bar(7)
    shot(anim, a, b, 13.30, "кот идёт в свет", Cam(0.5, 0.48, 1.0).to(b - a, zoom=1.09))

    # 4. Свет из двери заливает кадр и становится кухней игры
    a, b = G.bar(7), G.bar(8)
    shot(game, a, b, 43.62, "кухня: «Фух, ты же голоден, верно?»", cam(**BOX_TOP),
         trans=LumaFlood(dur=0.62, soft=0.22, glow=0.9, align="center"), audio=blips)

    # 5. Корм сыплется в миску (анимация) — камера подбирается к миске
    a, b = G.bar(8), G.bar(9)
    shot(anim, a, b, 17.90, "корм в миску", Cam(0.5, 0.625, 1.0).to(b - a, cy=0.70, zoom=1.15, ease="in_sine"))

    # 6. Совмещение миска→миска: игра стартует с огромного зума на ту же миску и отъезжает
    a, b = G.bar(9), G.bar(10)
    # Миска в анимации к концу шота: центр (0.485, 0.59) кадра, ширина ≈0.59 кадра
    # (поправка 0.52 вместо 0.59 подобрана по кадрам: у игровой миски центр ниже края).
    # Игровая миска (центр ≈ (95, 461) px, ширина ≈54 px) ставится туда же и того же размера.
    bowl_x, bowl_y = 95.0, 461.0
    z0 = 7.6
    w0 = 720 / z0
    h0 = w0 * 9 / 16
    c6 = (Cam(bowl_x - (0.485 - 0.5) * w0, bowl_y - (0.52 - 0.5) * h0, z0, px=True)
          .hold(0.14)                                   # держим совпадение, пока идёт растворение
          .to(1.25, cx=250.0, cy=372.0, zoom=1.65, ease="out_expo")
          .to(b - a, cx=262.0, cy=370.0, zoom=1.58, ease="linear"))
    c6.clamp = False
    # (катсцена: игрок джойстик не трогает, поэтому зона помех слева не страшна)
    shot(game, a, b, 51.05, "миска: Дэн насыпает корм", c6, interp="sharp", check_zones=False,
         trans=Dissolve(dur=0.26, align="center"), audio=ambience)

    # 7. «Оранжевая пахнет кем-то, кого здесь давно нет.» — пиксельный дизеринг (прошло время)
    a, b = G.bar(10), G.bar(11)
    shot(game, a, b, 209.40, "куртка: «…кого здесь давно нет»", cam(**BOX_BOTTOM),
         trans=Dither(dur=0.42, cell=6, align="center"), audio=ShotAudio(gain_db=-5, duck_db=-4))
    # музыка «уходит под воду» и гаснет к флешбэку
    mx.music_lowpass.points += [(G.bar(10) + BEAT, 20000), (end_m1 - 0.05, 380), (end_m1 + 0.5, 200)]
    mx.music_gain.points += [(end_m1 - 0.6, 0.0), (end_m1 + 0.45, -30.0)]
    mx.add_sfx(end_m1 - 1.2, reverse_swell(1.2), gain_db=-17)

    # ================================================================ АКТ II «Прощай»
    # Музыки нет: звучит сама игра (её музыка флешбэка + «бипы» реплик).
    drama = ShotAudio(gain_db=0.0, duck_db=0.0, fade_in=0.12, fade_out=0.12, pre=0.06, post=0.06)
    t = Cursor(end_m1, BPM)
    a, b = t.take_sec(3.40)
    shot(game, a, b, 301.60, "флешбэк: «Всё. …Сегодня я ухожу.»", Cam(**BOX_BOTTOM).to(b - a, zoom=1.04),
         grade=FLASHBACK, trans=Dip(dur=0.50, align="center"), audio=drama)
    a, b = t.take_sec(2.90)
    shot(game, a, b, 367.00, "«Не бросай меня! Ты единственное…»", cam(**BOX_TOP),
         grade=FLASHBACK, audio=drama)
    a, b = t.take_sec(2.90)
    shot(game, a, b, 372.70, "«Тебя спасти я не смогла…»", cam(**BOX_TOP), grade=FLASHBACK, audio=drama)
    a, b = t.take_sec(1.95)
    g4 = Grade(**{**FLASHBACK.__dict__, "keys": [(1.35, {"fade": 0.0}), (1.95, {"fade": 0.55})]})
    shot(game, a, b, 376.00, "«Прощай, Дэн.»", Cam(**BOX_TOP).to(b - a, zoom=1.04), grade=g4, audio=drama)
    # Память рассыпается пикселями → утро, Дэн зовёт гулять
    a, b = t.take_sec(2.60)
    shot(game, a, b, 414.40, "«Пойдём гулять, а то мы оба одичаем»", cam(**BOX_BOTTOM),
         trans=Dither(dur=0.55, cell=6, align="center"),
         audio=ShotAudio(gain_db=-2, duck_db=0, fade_in=0.15, fade_out=0.05))
    a3 = t.t
    # сброс автоматизации музыки к вступлению акта III (в паузе музыки не слышно)
    mx.music_gain.points += [(a3 - 0.5, -30.0), (a3 - 0.02, 0.0)]
    mx.music_lowpass.points += [(a3 - 0.5, 200), (a3 - 0.02, 20000)]

    # ================================================================ АКТ III «Город»
    # Музыка возвращается с такта 11 точно на склейке (сильная доля).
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
         trans=Whip(dur=0.34, direction=1, align="center"), audio=ambience)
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
        shot(game, a, b, src_in, label, Cam(cx, cy, z1).to(b - a, zoom=z2, ease="linear"), audio=ambience)
    a, b = t.take(4)
    shot(game, a, b, 1031.00, "«…в парк хочешь?» → «МЯЯЯУ (Да)»", cam(**BOX_BOTTOM), audio=blips)
    a, b = t.take(5)
    shot(game, a, b, 1044.62, "«Привет, Дэн!» (рыжая девушка)", cam(**BOX_BOTTOM), audio=blips)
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
    shot(game, a, b, 1113.40, "«…кошки всё понимают, просто сказать ничего не могут»", cam(**BOX_BOTTOM),
         audio=blips)
    # Ответ кота: медленное моргание (кошачье «я тебя люблю»)
    a, b = t.take(2)
    shot(anim, a, b, 34.00, "чёрный кот медленно моргает", Cam(0.5, 0.40, 1.12).to(b - a, zoom=1.18))
    a, b = t.take(4)
    shot(game, a, b, 1257.00, "«Объявления о пропавших животных…»", cam(**BOX_BOTTOM),
         audio=ShotAudio(gain_db=-4, duck_db=-6))
    stop = t.t
    mx.music_lowpass.points += [(a4 + 8 * BEAT, 20000), (stop - 0.05, 700), (stop + 0.01, 20000)]
    mx.music_gain.points += [(a4 + 8 * BEAT, 0.0), (stop - 0.05, -3.0), (stop, -60.0), (stop + 0.01, 0.0)]

    # ================================================================ ОБРЫВ «Дупло»
    t = Cursor(stop, BPM)
    quiet = ShotAudio(gain_db=-1, duck_db=0, fade_in=0.04, fade_out=0.2)
    a, b = t.take(4)
    shot(game, a, b, 1303.00, "белая кошка исчезает в дупле", Cam(0.5, 0.33, 1.8).to(b - a, zoom=2.1, ease="linear"),
         audio=quiet, grade=Grade(vignette=0.3))
    a, b = t.take(5)
    shot(game, a, b, 1326.00, "Полночь лезет следом",
         Cam(0.54, 0.42, 2.1).to(b - a, cx=0.53, cy=0.28, zoom=2.6, ease="in_out_sine"),
         audio=quiet, grade=Grade(exposure=0.25, vignette=0.4))
    a5 = t.t
    # Музыка оборвалась: под дуплом — низкий гул, он передаёт напряжение райзеру
    mx.add_sfx(stop + 0.05, drone(a5 - stop + 0.05, f0=55.0, fade_in=1.2, fade_out=0.12), gain_db=-24)
    mx.add_sfx(a5 - 2.4, riser(2.4), gain_db=-15)

    # ================================================================ АКТ V «Падение»
    mx.music(A_AUD, G.bar(19), G.bar(21, 2), a5, fade_in=0.008, fade_out=0.015)
    mx.add_sfx(a5, boom(2.4), gain_db=-5)
    mx.add_sfx(a5 + 0.05, whoosh(0.9, f_lo=180, f_hi=2400, pan_from=-0.5, pan_to=0.4), gain_db=-13)
    t = Cursor(a5, BPM)
    a, b = t.take(3)
    shot(game, a, b, 1331.45, "падение в луче света", Cam(0.38, 0.40, 1.40).to(b - a, cx=0.43, cy=0.47, zoom=1.55, ease="linear"),
         grade=DARKWORLD)
    tl.overlay(FlashHit(a, a + 0.35, strength=0.55))
    a, b = t.take(2)
    shot(game, a, b, 1335.50, "кот парит во тьме", Cam(0.58, 0.78, 2.0).to(b - a, cx=0.625, cy=0.50, zoom=2.2, rot=-4, ease="out_quad"),
         grade=DARKWORLD)
    a, b = t.take(2)
    shot(game, a, b, 1374.40, "тень приближается", Cam(0.5, 0.42, 1.15).to(b - a, zoom=1.28), grade=DARKWORLD)
    a, b = t.take(1)
    shot(game, a, b, 1376.00, "БОЙ: рамка появляется", Cam(0.5, 0.38, 1.35).to(b - a, zoom=1.5), grade=DARKWORLD,
         trans=Flash(dur=0.16, strength=0.7))
    a, b = t.take(1)
    shot(game, a, b, 1377.00, "когти сыплются, сердце уворачивается", Cam(0.5, 0.354, 1.9).shake(0.02, 0.3, 0.008),
         grade=DARKWORLD)
    a, b = t.take(1)
    shot(game, a, b, 1378.95, "красные столбы", Cam(0.5, 0.354, 2.1).to(b - a, zoom=2.3).shake(0.0, 0.4, 0.012),
         grade=DARKWORLD)
    a6 = t.t

    # ================================================================ ФИНАЛ: логотип и «7»
    # Анимация в родной синхронизации с музыкой (такт 19, доля 3 исходника).
    fin_src = G.bar(19, 2)
    fin_len = 55.03 - fin_src
    mx.music(A_AUD, fin_src, 55.03, a6, fade_in=0.012, fade_out=0.6)
    mx.add_sfx(a6, boom(2.8, f0=55, f1=28), gain_db=-6)
    shot(anim, a6, a6 + fin_len, fin_src, "логотип deltapaw → «7»", Cam(0.5, 0.43, 1.0),
         trans=Flash(dur=0.55, strength=1.0, align="center"))
    end = a6 + fin_len
    mx.master_gain.points += [(end - 1.6, 0.0), (end, -45.0)]
    tl.duration = end
    tl.notes.append(f"Длительность: {end:.2f} с")
    return tl
