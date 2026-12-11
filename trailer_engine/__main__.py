"""CLI движка.

  python -m trailer_engine render     deltapaw_trailer.py -o out/trailer.mp4
  python -m trailer_engine preview    deltapaw_trailer.py -o out/preview.mp4   (540p, быстро)
  python -m trailer_engine frames     deltapaw_trailer.py -t 10.2 14.3 -o build/frames
  python -m trailer_engine storyboard deltapaw_trailer.py -o out/storyboard.jpg
  python -m trailer_engine edl        deltapaw_trailer.py          (список шотов)
  python -m trailer_engine validate   deltapaw_trailer.py
  python -m trailer_engine audio      deltapaw_trailer.py -o out/trailer_audio.wav
  python -m trailer_engine probe      source/DELTAPAW.mp4 --from 300 --to 330 --step 1 --crop 256 72 768 576
"""
import argparse
import json
import sys

from . import render as R


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trailer_engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("script")
        p.add_argument("--param", "-p", action="append", default=[],
                       help="параметр сценария key=value (например res=2160)")

    p = sub.add_parser("render"); common(p)
    p.add_argument("-o", "--out", default="out/trailer.mp4")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--crf", type=int, default=15)
    p.add_argument("--preset", default="slow")
    p.add_argument("--from", dest="t_from", type=float, default=0.0)
    p.add_argument("--to", dest="t_to", type=float, default=None)
    p.add_argument("--no-audio", action="store_true")

    p = sub.add_parser("preview"); common(p)
    p.add_argument("-o", "--out", default="out/preview.mp4")
    p.add_argument("--from", dest="t_from", type=float, default=0.0)
    p.add_argument("--to", dest="t_to", type=float, default=None)

    p = sub.add_parser("frames"); common(p)
    p.add_argument("-t", "--times", type=float, nargs="+", required=True)
    p.add_argument("-o", "--out", default="build/frames")
    p.add_argument("--scale", type=float, default=1.0)

    p = sub.add_parser("storyboard"); common(p)
    p.add_argument("-o", "--out", default="out/storyboard.jpg")

    p = sub.add_parser("edl"); common(p)
    p = sub.add_parser("validate"); common(p)
    p = sub.add_parser("audio"); common(p)
    p.add_argument("-o", "--out", default="out/trailer_audio.wav")

    p = sub.add_parser("probe")
    p.add_argument("source")
    p.add_argument("--from", dest="t_from", type=float, required=True)
    p.add_argument("--to", dest="t_to", type=float, required=True)
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--crop", type=int, nargs=4, default=None)
    p.add_argument("-o", "--out", default="build/probe.jpg")

    a = ap.parse_args(argv)
    params = {}
    for kv in getattr(a, "param", []) or []:
        k, v = kv.split("=", 1)
        try:
            params[k] = json.loads(v)
        except json.JSONDecodeError:
            params[k] = v

    if a.cmd == "render":
        R.render(a.script, a.out, params, a.workers, a.preset, a.crf, 1.0, a.t_from, a.t_to, not a.no_audio)
    elif a.cmd == "preview":
        R.render(a.script, a.out, params, 0, "veryfast", 22, 0.5, a.t_from, a.t_to, True)
    elif a.cmd == "frames":
        for pth in R.render_frames(a.script, a.times, a.out, params, a.scale):
            print(pth)
    elif a.cmd == "storyboard":
        print(R.storyboard(a.script, a.out, params))
    elif a.cmd == "edl":
        tl = R.load_timeline(a.script, **params)
        print(tl.describe())
        print(f"Длительность: {tl.duration:.2f} с")
    elif a.cmd == "validate":
        tl = R.load_timeline(a.script, **params)
        msgs = tl.validate()
        print("\n".join(msgs) if msgs else "Проблем не найдено.")
        sys.exit(1 if msgs else 0)
    elif a.cmd == "audio":
        tl = R.load_timeline(a.script, **params)
        tl.mixer.write(a.out, tl.duration)
        print(a.out)
    elif a.cmd == "probe":
        print(R.probe_sheet(a.source, a.t_from, a.t_to, a.step, a.out, tuple(a.crop) if a.crop else None))


if __name__ == "__main__":
    main()
