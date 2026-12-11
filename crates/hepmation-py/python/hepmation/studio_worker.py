"""Renders one director scene for the app's Studio, in its own process.

The app starts this ahead of time (`python -m hepmation.studio_worker`), so
Python and the engine are loaded when you press Run, then sends one JSON
command line on stdin:

  {"script": path, "display": path shown in errors, "scene": name or null,
   "size": [w, h], "fps": n, "mode": "preview" | "export",
   "out": video path (export), "crf": n, "x264": preset,
   "pdf": LHAPDF set folder or "" (the toy densities)}

Messages go back on stdout as a type byte, a 4-byte big-endian length and a
payload:

  R ready         {}
  S started       {scene, size, fps, scenes: [names]}
  F frame         raw RGBA, w*h*4 bytes (preview runs)
  E event         {name, t, dur, line, text, track}: one director call
  P progress      {frame, t}
  X error         {msg, line, tb}
  D done          {frames, t, path, ok}

Anything the scene prints goes to stderr, which the Studio shows in its console.
"""
import functools
import inspect
import json
import linecache
import os
import struct
import sys
import time
import traceback

# director calls shown on the timeline: name -> track
TRACKS = {'caption': 'text', 'title': 'text',
          'camera': 'camera', 'unfollow': 'camera', 'view': 'camera', 'orbit': 'camera',
          'set': 'params', 'ramp': 'params', 'cool': 'params', 'layers': 'params', 'collider': 'params',
          'loops': 'params',
          'spawn': 'actions', 'launch': 'actions', 'quark': 'actions', 'fire': 'actions', 'load': 'actions',
          'wait': 'time', 'wait_until': 'time', 'hold': 'time'}
DUR_ARG = {'caption': 'duration', 'title': 'duration', 'camera': 'over', 'ramp': 'over', 'view': 'over', 'orbit': 'over'}
TIMED = {'wait', 'wait_until', 'hold'}


class Out:
    def __init__(self):
        self.f = os.fdopen(os.dup(1), 'wb', buffering=0)
        os.dup2(2, 1)                  # C-level and print() output: to stderr
        sys.stdout = sys.stderr

    def send(self, kind, payload=b''):
        if not isinstance(payload, (bytes, bytearray)):
            payload = json.dumps(payload).encode()
        self.f.write(kind.encode() + struct.pack('>I', len(payload)) + payload)


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def instrument(D, script, out):
    """Wrap the Scene methods so each call from the script becomes an event."""

    def caller_line():
        f = sys._getframe(2)
        while f is not None:
            if _same(f.f_code.co_filename, script):
                return f.f_lineno
            f = f.f_back
        return None

    for name, track in TRACKS.items():
        orig = getattr(D.Scene, name, None)
        if orig is None or getattr(orig, '_studio', False):
            continue
        sig = inspect.signature(orig)

        def wrap(orig=orig, name=name, track=track, sig=sig):
            @functools.wraps(orig)
            def call(self, *a, **kw):
                if self.__dict__.get('_studio_depth', 0):
                    return orig(self, *a, **kw)
                line = caller_line()
                t0 = self.time
                self._studio_depth = 1
                try:
                    res = orig(self, *a, **kw)
                finally:
                    self._studio_depth = 0
                dur = 0.0
                if name in TIMED:
                    dur = self.time - t0
                elif name in DUR_ARG:
                    try:
                        b = sig.bind(self, *a, **kw)
                        b.apply_defaults()
                        dur = float(b.arguments.get(DUR_ARG[name]) or 0.0)
                    except Exception:
                        dur = 0.0
                if line is None:        # called by the director itself, not the script
                    return res
                text = linecache.getline(script, line).strip()
                out.send('E', {'name': name, 't': round(t0, 4), 'dur': round(dur, 4), 'line': line,
                               'text': text[:160], 'track': track})
                return res
            call._studio = True
            return call
        setattr(D.Scene, name, wrap())


def error_payload(e, script, display):
    tb = traceback.extract_tb(e.__traceback__)
    line = None
    for fr in tb:
        if _same(fr.filename, script):
            line = fr.lineno
    if isinstance(e, SyntaxError) and e.filename and _same(e.filename, script):
        line = e.lineno
    text = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
    if display:
        text = text.replace(script, display)
    return {'msg': f'{type(e).__name__}: {e}', 'line': line, 'tb': text}


def main():
    out = Out()
    try:
        from . import director as D
        from . import render as R
        from ._native import Engine
        e = Engine.load('mix', 1.0, 0)          # warm: tables and allocator
        for _ in range(3):
            e.step(0.5)
    except Exception as e:
        out.send('X', {'msg': f'the simulation did not start: {e}', 'line': None, 'tb': traceback.format_exc()})
        return
    out.send('R', {})
    line = sys.stdin.readline()
    if not line.strip():
        return
    cmd = json.loads(line)
    script = cmd['script']
    display = cmd.get('display') or script
    sys.path.insert(0, os.path.dirname(os.path.abspath(display)))
    sys.argv = [display]
    try:
        classes = R.load_scenes(script)
    except BaseException as e:
        out.send('X', error_payload(e, script, display))
        out.send('D', {'frames': 0, 't': 0.0, 'path': None, 'ok': False})
        return
    if not classes:
        out.send('X', {'msg': 'no Scene subclass in this file', 'line': None, 'tb': ''})
        out.send('D', {'frames': 0, 't': 0.0, 'path': None, 'ok': False})
        return
    # the parton densities the app uses: the user's LHAPDF set, or the toy
    try:
        from ._native import load_pdf_set, use_toy_pdf
        if cmd.get('pdf'):
            load_pdf_set(cmd['pdf'])
        else:
            use_toy_pdf()
    except Exception as e:
        out.send('X', {'msg': f'could not load the PDF set: {e}', 'line': None, 'tb': ''})
        out.send('D', {'frames': 0, 't': 0.0, 'path': None, 'ok': False})
        return
    by = {c.__name__: c for c in classes}
    cls = by.get(cmd.get('scene')) or classes[0]
    w, h = cmd['size']
    fps = int(cmd['fps'])
    instrument(D, script, out)
    app = D.make_app(w, h, scale=cls.scale)
    preview = cmd.get('mode', 'preview') == 'preview'
    writer = None
    if not preview:
        try:
            writer = D.Writer(cmd['out'], (w, h), fps, crf=cmd.get('crf', 20), preset=cmd.get('x264', 'medium'))
        except Exception as e:
            out.send('X', {'msg': f'could not start the video writer: {e}', 'line': None, 'tb': traceback.format_exc()})
            out.send('D', {'frames': 0, 't': 0.0, 'path': None, 'ok': False})
            return
    state = {'n': 0, 't_last': 0.0}

    def frame_out(frame):
        state['n'] += 1
        if preview:
            out.send('F', frame)
        else:
            writer(frame)
        now = time.perf_counter()
        if now - state['t_last'] > 0.1:
            state['t_last'] = now
            out.send('P', {'frame': state['n'], 't': state['n'] / fps})

    scene = cls()
    out.send('S', {'scene': cls.__name__, 'size': [w, h], 'fps': fps, 'scenes': list(by)})
    ok = True
    try:
        scene._bind(app, frame_out, fps)
        scene.construct()
    except BrokenPipeError:
        return
    except BaseException as e:
        ok = False
        out.send('X', error_payload(e, script, display))
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception as e:
                ok = False
                out.send('X', {'msg': f'could not write the video: {e}', 'line': None, 'tb': ''})
    out.send('D', {'frames': scene.frames, 't': scene.time, 'path': cmd.get('out') if ok else None, 'ok': ok})


if __name__ == '__main__':
    main()
