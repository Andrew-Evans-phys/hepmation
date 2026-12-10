"""Render a scene script to video, manim style, on the native engine.

  python -m hepmation.render scenes/nucleus_hit.py              720p30 MP4 (default, -qm)
  python -m hepmation.render scenes/nucleus_hit.py -ql -p       480p15 quick pass, then open it
  python -m hepmation.render scenes/nucleus_hit.py -qh          1080p60
  python -m hepmation.render scenes/nucleus_hit.py --gif        a GIF instead of an MP4
  python -m hepmation.render scenes/nucleus_hit.py --live       play in a window (needs pygame), no file
  python -m hepmation.render scenes/demo.py PionCloud           one scene of a file with several

Output goes to media/<script name>/<Scene>_<quality>.mp4 (next to the
script's folder) unless -o is given. Scripts written for the old director
(`from color_charge.director import Scene`) run unchanged.
"""
import argparse
import importlib.util
import inspect
import os
import sys
import time
import types


def _alias_old_director():
    """Let `from color_charge.director import ...` load this director."""
    from . import director
    if 'color_charge.director' in sys.modules:
        return
    pkg = sys.modules.get('color_charge')
    if pkg is None:
        pkg = types.ModuleType('color_charge')
        pkg.__path__ = []
        sys.modules['color_charge'] = pkg
    pkg.director = director
    sys.modules['color_charge.director'] = director


def load_scenes(path):
    from .director import Scene
    _alias_old_director()
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    found = [c for _, c in inspect.getmembers(mod, inspect.isclass)
             if issubclass(c, Scene) and c is not Scene and c.__module__ == mod.__name__]
    found.sort(key=lambda c: inspect.getsourcelines(c)[1])     # file order
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m hepmation.render',
                                 description='Render a HEPmation scene to MP4 / GIF')
    ap.add_argument('script', help='a Python file with one or more Scene subclasses')
    ap.add_argument('scenes', nargs='*', help='which scenes to render (default: all in the file)')
    q = ap.add_mutually_exclusive_group()
    q.add_argument('-ql', dest='q', action='store_const', const='l', help='low quality: 854x480, 15 fps (fast)')
    q.add_argument('-qm', dest='q', action='store_const', const='m', help='medium (default): 1280x720, 30 fps')
    q.add_argument('-qh', dest='q', action='store_const', const='h', help='high quality: 1920x1080, 60 fps')
    ap.add_argument('--size', help='override the frame size, e.g. 1080x1080')
    ap.add_argument('--fps', type=int, help='override the frame rate')
    ap.add_argument('--gif', action='store_true', help='write a GIF (at most 30 fps)')
    ap.add_argument('-o', '--output', help='output file (.mp4 or .gif)')
    ap.add_argument('--media', help='output folder (default: media/ beside the script\'s folder)')
    ap.add_argument('-p', '--preview', action='store_true', help='open the file when done')
    ap.add_argument('--live', action='store_true', help='play in a window instead of writing a file')
    args = ap.parse_args(argv)

    from . import director as D
    qk = args.q or 'm'
    w, h, fps, crf, x264 = D.QUALITY[qk]
    tag = D.QUALITY_TAG[qk]
    if args.size:
        w, h = (int(v) for v in args.size.lower().split('x'))
        w, h = w - w % 2, h - h % 2
    if args.fps:
        fps = args.fps
    if args.size or args.fps:
        tag = f'{h}p{fps}'

    classes = load_scenes(args.script)
    if args.scenes:
        by = {c.__name__: c for c in classes}
        missing = [s for s in args.scenes if s not in by]
        if missing:
            sys.exit(f'no scene named {", ".join(missing)} in {args.script} (found: {", ".join(by) or "none"})')
        classes = [by[s] for s in args.scenes]
    if not classes:
        sys.exit(f'no Scene subclass found in {args.script}')
    if args.output and len(classes) > 1:
        sys.exit('-o names one file: pick one scene')

    stem = os.path.splitext(os.path.basename(args.script))[0]
    media = args.media or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.script))), 'media')
    for cls in classes:
        app = D.make_app(w, h, scale=cls.scale)
        scene = cls()
        if args.live:
            out = D.Window(app, fps, (w, h))
            path = None
        else:
            ext = '.gif' if args.gif else '.mp4'
            path = args.output or os.path.join(media, stem, f'{cls.__name__}_{tag}{ext}')
            out = D.Writer(path, (w, h), fps, crf=crf, preset=x264)
        t0 = time.perf_counter()
        print(f'{cls.__name__}: {w}x{h} @ {fps} fps' + (f' -> {path}' if path else ' (live)'))
        try:
            scene._bind(app, out, fps)
            scene.construct()
        except KeyboardInterrupt:
            print('  stopped')
        finally:
            out.close()
        dt = time.perf_counter() - t0
        print(f'  {scene.frames} frames, {scene.time:.1f} s of video, rendered in {dt:.0f} s')
        if path and args.preview:
            D.open_file(path)


if __name__ == '__main__':
    main()
