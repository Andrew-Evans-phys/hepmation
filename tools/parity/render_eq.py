"""Render the same drawing ops with the Python GPU path (color_charge/gpu.py on
a headless moderngl context) and with hepmation-render (examples/ops.rs), and
compare the stage and the final frame (stage + bloom) pixel by pixel.

  PYTHONPATH=~/qcd python3 tools/parity/render_eq.py
"""
import json, os, subprocess, sys
import numpy as np
import pygame, moderngl
from color_charge import gpu as G

W, H = 640, 400
rng = np.random.default_rng(5)


def L(a):
    return np.asarray(a, float).tolist()


def sprite_img(r, col):
    s = 2 * r + 2
    y, x = np.mgrid[0:s, 0:s] + 0.5 - (r + 1)
    d = np.hypot(x, y)
    a = np.clip(1.0 - d / r, 0, 1) ** 0.7
    img = np.zeros((s, s, 4), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = col
    img[..., 3] = (255 * a).astype(np.uint8)
    img[d < r * 0.35, :3] = 255
    return img


imgs = [sprite_img(9, (255, 60, 60)), sprite_img(14, (60, 255, 90)), sprite_img(6, (90, 120, 255))]
ops = []
n = 40
ops.append(dict(op='segments', layer='stage', x0=L(rng.uniform(0, W, n)), y0=L(rng.uniform(0, H, n)),
                x1=L(rng.uniform(0, W, n)), y1=L(rng.uniform(0, H, n)), cols=L(rng.integers(40, 255, (n, 3))),
                width=L(rng.uniform(0.5, 6, n))))
ops.append(dict(op='halos', layer='stage', cx=L(rng.uniform(0, W, 12)), cy=L(rng.uniform(0, H, 12)), r0=6.0,
                r1=30.0, col=[255, 200, 120], alpha=0.6))
ops.append(dict(op='rings', layer='stage', cx=L(rng.uniform(0, W, 10)), cy=L(rng.uniform(0, H, 10)),
                r=L(rng.uniform(4, 40, 10)), cols=L(rng.integers(40, 255, (10, 3))), width=2.0, dashes=8.0,
                centered=True))
ops.append(dict(op='rings', layer='stage', cx=L(rng.uniform(0, W, 6)), cy=L(rng.uniform(0, H, 6)),
                r=L(rng.uniform(4, 20, 6)), cols=[200, 220, 255], width=0.0, dashes=0.0, centered=False))
ops.append(dict(op='sprites', layer='stage', k=rng.integers(0, 3, 30).tolist(), x=L(rng.uniform(0, W, 30)),
                y=L(rng.uniform(0, H, 30)), mode='alpha', scale=[1.0]))
ops.append(dict(op='sprites', layer='add', k=rng.integers(0, 3, 20).tolist(), x=L(rng.uniform(0, W, 20)),
                y=L(rng.uniform(0, H, 20)), mode='add', scale=L(rng.uniform(1, 3, 20))))
ops.append(dict(op='segments', layer='add', x0=L(rng.uniform(0, W, n)), y0=L(rng.uniform(0, H, n)),
                x1=L(rng.uniform(0, W, n)), y1=L(rng.uniform(0, H, n)), cols=L(rng.integers(40, 255, (n, 3))),
                width=[3.0]))
ops.append(dict(op='line', layer='stage', col=[255, 255, 255, 180], a=[10, 10], b=[300, 50], width=2))
ops.append(dict(op='lines', layer='stage', col=[120, 255, 255], closed=True,
                pts=[[400, 300], [500, 320], [470, 390], [390, 370]], width=3))
ops.append(dict(op='circle', layer='stage', col=[255, 120, 255, 200], c=[320, 200], r=25, width=3))
ops.append(dict(op='circle', layer='stage', col=[90, 90, 255], c=[100, 330], r=18, width=0))
ops.append(dict(op='rect', layer='stage', col=[255, 255, 0, 120], r=[500, 20, 100, 60], width=0))
ops.append(dict(op='rect', layer='stage', col=[0, 255, 255], r=[480, 100, 120, 70], width=2))

# ---- Python ----
ctx = moderngl.create_standalone_context(backend='egl')
gl = G.GL(ctx)
gl.btex = getattr(gl, 'btex', {})
surfs = [pygame.image.frombuffer(im.tobytes(), im.shape[1::-1], 'RGBA') for im in imgs]
stage = G.GLLayer(gl, (W, H), 'alpha')
add = G.GLLayer(gl, (W, H), 'max')
for o in ops:
    ly = add if o['layer'] == 'add' else stage
    a = lambda k: np.asarray(o[k], np.float32)
    t = o['op']
    if t == 'segments':
        wd = a('width')
        ly.segments(a('x0'), a('y0'), a('x1'), a('y1'), a('cols'), wd if len(wd) > 1 else float(wd[0]))
    elif t == 'rings':
        ly.rings(a('cx'), a('cy'), a('r'), a('cols'), o['width'], o['dashes'], o['centered'])
    elif t == 'halos':
        ly.halos(a('cx'), a('cy'), o['r0'], o['r1'], o['col'], o['alpha'])
    elif t == 'line':
        ly.d_line(o['col'], o['a'], o['b'], o['width'])
    elif t == 'lines':
        ly.d_lines(o['col'], o['closed'], o['pts'], o['width'])
    elif t == 'circle':
        ly.d_circle(o['col'], o['c'], o['r'], o['width'])
    elif t == 'rect':
        ly.d_rect(o['col'], o['r'], o['width'])
    elif t == 'sprites':
        sc = a('scale')
        ly.sprites(surfs, np.asarray(o['k']), a('x'), a('y'), o['mode'], sc if len(sc) > 1 else 1.0)
stage.blit(add, (0, 0), None, pygame.BLEND_ADD)
stage.flush()
py_stage = np.frombuffer(stage.tex.read(), np.uint8).reshape(H, W, 4)
ft = ctx.texture((W, H), 4)
fb = ctx.framebuffer(color_attachments=[ft])
fb.use()
ctx.clear(0, 0, 0, 1)
gl.composite(fb, (W, H), stage.tex, (0, 0, W, H), 'copy', flip=True)
gl.bloom_onto(fb, (W, H), stage.tex, (0, 0, W, H))
py_final = np.frombuffer(ft.read(), np.uint8).reshape(H, W, 4)

# ---- Rust ----
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = dict(w=W, h=H, ops=ops, images=[dict(w=im.shape[1], h=im.shape[0], rgba=im.ravel().tolist()) for im in imgs])
json.dump(spec, open('/tmp/render_ops.json', 'w'))
subprocess.run(['cargo', 'run', '-q', '--release', '-p', 'hepmation-render', '--example', 'ops', '--',
                '/tmp/render_ops.json', '/tmp/render_rs'], cwd=root, check=True)
rs_stage = np.fromfile('/tmp/render_rs.stage', np.uint8).reshape(H, W, 4)
rs_final = np.fromfile('/tmp/render_rs.final', np.uint8).reshape(H, W, 4)


def cmp(name, p, r):
    best = None
    for tag, pp in (('as is', p), ('flipped', p[::-1])):
        d = np.abs(pp[..., :3].astype(int) - r[..., :3].astype(int))
        if best is None or d.mean() < best[1].mean():
            best = (tag, d, pp)
    tag, d, pp = best
    print(f'{name}: python {tag}; max diff {d.max()}, mean {d.mean():.4f}, '
          f'pixels off >2: {(d.max(-1) > 2).mean() * 100:.3f}%, off >16: {(d.max(-1) > 16).mean() * 100:.3f}%')
    pygame.image.save(pygame.image.frombuffer(np.ascontiguousarray(np.concatenate([pp, r], 1)[..., :3]).tobytes(),
                                              (2 * W, H), 'RGB'), f'/tmp/render_{name}.png')
    return d


cmp('stage', py_stage, rs_stage)
cmp('final', py_final, rs_final)
