"""Phase 6 parity of the renderer: the Python app's GPU stage drawing
(app.py _draw_stage on a headless moderngl context) against hepmation-render
(hepmation.Renderer) from the same state: E.Engine(preset, seed) in Python
and Engine.load(preset, seed) natively, stepped on their own (bit-exact).
Text is left out on both sides. Writes side-by-side PNGs to /tmp/frame_*.png.

  PRESETS=mix,collider NSTEP=200 ZOOM=1 python3 tools/parity/frame_eq.py
"""
import os, sys
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_eq import *
import pygame, moderngl
from color_charge import gpu as G, warm, app as APP

warm.start = lambda *a, **k: None
warm.mark_early = lambda *a, **k: None
SW = int(os.environ.get('SW', 960))


_APP = None


def make_app(S):
    app = _APP
    ctx = moderngl.create_standalone_context(backend='egl')
    app.gl = G.GL(ctx)
    app.gl.btex = getattr(app.gl, 'btex', {})
    app.G = G
    G.install_draw_hooks()
    app.S, app.P = S, S.P
    SH = int(round(SW * S.P['H'] / S.P['W']))
    app.stage_rect = pygame.Rect(16, 58, SW, SH)
    app.bg = app.make_bg((SW, SH))
    app.stage = G.GLLayer(app.gl, (SW, SH), 'alpha')
    app.addl = G.GLLayer(app.gl, (SW, SH), 'max')
    blank = pygame.Surface((1, 1), pygame.SRCALPHA)
    app.text = lambda *a, **k: blank
    app.show.update(ledger=False, decays=False, hud=False)
    app.zoom, app.cam = 1.0, (0.0, 0.0)
    return app, ctx, (SW, SH)


def py_frame(app, ctx, size):
    with ctx:
        return _py_frame(app, ctx, size)


def _py_frame(app, ctx, size):
    app.draw_stage()
    app.stage.flush()
    W, H = size
    st = np.frombuffer(app.stage.tex.read(), np.uint8).reshape(H, W, 4)[::-1]
    ft = ctx.texture((W, H), 4)
    fb = ctx.framebuffer(color_attachments=[ft])
    fb.use()
    ctx.clear(0, 0, 0, 1)
    app.gl.composite(fb, (W, H), app.stage.tex, (0, 0, W, H), 'copy', flip=True)
    app.gl.bloom_onto(fb, (W, H), app.stage.tex, (0, 0, W, H))
    fi = np.frombuffer(ft.read(), np.uint8).reshape(H, W, 4)[::-1]
    fb.release(); ft.release()
    return st, fi


def stats(name, p, r):
    d = np.abs(p[..., :3].astype(int) - r[..., :3].astype(int))
    lit = (p[..., :3].max(-1) > 8) | (r[..., :3].max(-1) > 8)
    print(f'  {name}: mean diff {d.mean():.3f}, lit px {lit.mean() * 100:.1f}%, '
          f'off >16: {(d.max(-1) > 16).mean() * 100:.3f}%, off >64: {(d.max(-1) > 64).mean() * 100:.3f}%')


def run(preset, seed, nstep, zoom):
    eng = E.Engine(preset, seed=seed)
    S = eng.sim
    ne = hepmation.Engine.load(preset, 1.0, seed)
    for _ in range(nstep):
        S.step(); ne.step()
    bad = compare(S, ne)
    app, ctx, size = make_app(S)
    if zoom > 1:
        W, H = S.P['W'], S.P['H']
        app.zoom, app.cam = zoom, (0.5 * W * (1 - 1 / zoom), 0.5 * H * (1 - 1 / zoom))
    st_p, fi_p = py_frame(app, ctx, size)
    rr = hepmation.Renderer(*size)
    rr.set_view(dict(zoom=app.zoom, cam=app.cam))
    st_r, fi_r = rr.draw(ne, text=False)
    W, H = size
    st_r = np.frombuffer(st_r, np.uint8).reshape(H, W, 4)
    fi_r = np.frombuffer(fi_r, np.uint8).reshape(H, W, 4)
    print(f'{preset} seed {seed} steps {nstep} zoom {zoom}: state {"same" if not bad else "DIFFERS"}, n {S.n}')
    stats('stage', st_p, st_r)
    stats('final', fi_p, fi_r)
    img = np.ascontiguousarray(np.concatenate([fi_p, fi_r], 1)[..., :3])
    pygame.image.save(pygame.image.frombuffer(img.tobytes(), (2 * W, H), 'RGB'), f'/tmp/frame_{preset}_z{zoom:g}.png')
    d = np.clip(np.abs(st_p[..., :3].astype(int) - st_r[..., :3].astype(int)) * 4, 0, 255).astype(np.uint8)
    pygame.image.save(pygame.image.frombuffer(np.ascontiguousarray(d).tobytes(), (W, H), 'RGB'), f'/tmp/frame_{preset}_z{zoom:g}_diff.png')
    np.save(f'/tmp/frame_{preset}_z{zoom:g}.npy', np.stack([st_p, st_r]))


def run_case(case, seed, nstep, every, zoom):
    eng = E.Engine('collider', seed=seed)
    S = eng.sim
    S.P.update(dict(colAuto=1.0, **CASES[case]))
    for _ in range(5):
        S.step(0.15)
    ne = to_native(S)
    app, ctx, size = make_app(S)
    W, H = size
    rr = None
    worst = 0.0
    for k in range(nstep):
        S.step(0.15); ne.step(0.15)
        if (k + 1) % every:
            continue
        st_p, fi_p = py_frame(app, ctx, size)
        if rr is None:
            rr = hepmation.Renderer(*size)
        st_r, fi_r = rr.draw(ne, text=False)
        st_r = np.frombuffer(st_r, np.uint8).reshape(H, W, 4)
        d = np.abs(st_p[..., :3].astype(int) - st_r[..., :3].astype(int)).max(-1)
        lit = (st_p[..., :3].max(-1) > 8).mean() * 100
        off = (d > 16).mean() * 100
        print(f'  {case} step {k + 1}: n {S.n}, bosons {len(S.col.flying)}, lit {lit:.1f}%, off >16 {off:.3f}%')
        if off >= worst:
            worst = off
            img = np.ascontiguousarray(np.concatenate([st_p, st_r], 1)[..., :3])
            pygame.image.save(pygame.image.frombuffer(img.tobytes(), (2 * W, H), 'RGB'), f'/tmp/frame_case_{case}.png')
            np.save(f'/tmp/frame_case_{case}.npy', np.stack([st_p, st_r]))
    bad = compare(S, ne)
    print(f'{case}: state {"same" if not bad else "DIFFERS"}; worst frame {worst:.3f}% of px off by >16')
    for b in bad[:4]:
        print("   ", str(b)[:300])


if __name__ == '__main__':
    # the App first: building it loads a scenario, which reseeds numpy
    _APP = APP.App(size=(1400, 900), preset='blank')
    for c in [c for c in os.environ.get('CASES', '').split(',') if c]:
        run_case(c, int(os.environ.get('SEED', 7)), int(os.environ.get('NSTEP', 300)), int(os.environ.get('EVERY', 30)),
                 float(os.environ.get('ZOOM', 1)))
    if os.environ.get('CASES'):
        sys.exit()
    for pr in os.environ.get('PRESETS', 'mix').split(','):
        run(pr, int(os.environ.get('SEED', 7)), int(os.environ.get('NSTEP', 100)), float(os.environ.get('ZOOM', 1)))
