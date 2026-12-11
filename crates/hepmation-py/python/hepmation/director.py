"""Scene director: script an animation in Python and render it to MP4 or GIF,
on the native engine (hepmation.Engine) and renderer (hepmation.Renderer).

A scene is a subclass of Scene with a construct() method, in the spirit of
manim. Commands inside construct() take effect at the current scene time;
camera moves and parameter ramps run in the background; wait() advances the
simulation and records frames. Render with

    python -m hepmation.render my_scenes.py [SceneName] [-ql | -qm | -qh] [--gif] [-p]

Time: one second of video is always the same amount of simulation (the live
app's pace at the same speed), whatever the frame rate, so -ql and -qh show the
same motion; a frame is a fixed number of fixed-size steps, so a slow render
never stutters.

This is color_charge/director.py's API on the native engine. What the native
engine does not expose (raw Sim arrays such as gl_n, S.bind, S.bonds) is not
available to scenes.
"""
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

from . import _native as N

STEPS_PER_SECOND = 360          # sim steps per second of video (6 steps x 60 fps, as v0.1.0's live app)
SPEED_UNIT = 0.3                # speed 1 = a step of 0.3 x DT (the app's Speed; v0.1.0's time speed 0.3)
FM = 10.0                       # world units per femtometer
ZOOM_MAX = 40.0                 # camera zoom: 1 is the app's starting view
# camera angles (degrees) of the named views, as the app's View menu
VIEWS = {
    'front': dict(yaw=0.0, pitch=0.0, persp=False),
    'beam': dict(yaw=90.0, pitch=0.0, persp=False),
    'top': dict(yaw=0.0, pitch=90.0, persp=False),
    'side': dict(yaw=-35.0, pitch=20.0, persp=False),
    'orbit': dict(yaw=-35.0, pitch=20.0, persp=True),
}

QUALITY = {                     # name: (width, height, fps, x264 crf, x264 preset)
    'l': (854, 480, 15, 26, 'veryfast'),
    'm': (1280, 720, 30, 20, 'medium'),
    'h': (1920, 1080, 60, 17, 'slow'),
}
QUALITY_TAG = {'l': '480p15', 'm': '720p30', 'h': '1080p60'}

EASES = {
    'linear': lambda u: u,
    'smooth': lambda u: u * u * (3 - 2 * u),
    'in': lambda u: u * u * u,
    'out': lambda u: 1 - (1 - u) ** 3,
    'inout': lambda u: 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2,
}

DATA = json.loads(N.CONSTS_JSON)
DT = DATA['sim']['DT']
DEPTH = DATA['sim']['DEPTH']
PRESETS = [p[0] for p in DATA['presets']]

# display layers the renderer knows (others, such as trails, are ignored)
LAYERS = ('tubes gluons halos grid sea bosons quarks photons leptons neutrinos virtual pions atoms '
          'flashes bloom letters loops hud ledger decays far').split()


def ease_fn(e):
    if callable(e):
        return e
    if e not in EASES:
        raise ValueError(f'unknown ease {e!r}; use one of {", ".join(EASES)}')
    return EASES[e]


def wrap_delta(d, L):
    """Shortest periodic difference."""
    return (d + L / 2) % L - L / 2


# ---------------------------------------------------------------- the stage
class Params:
    """P: the engine's parameters as a dict-like view."""

    def __init__(self, stage):
        self._s = stage

    def __getitem__(self, k):
        e = self._s.e
        v = e.get(k, float('nan'))
        if v != v:
            raise KeyError(k)
        return v

    def __setitem__(self, k, v):
        self._s.e.set(k, float(v))

    def get(self, k, default=None):
        v = self._s.e.get(k, float('nan'))
        return default if v != v else v

    def __contains__(self, k):
        return self.get(k) is not None

    def items(self):
        return self._s.e.params().items()


class _Col:
    """sim.col: the collider's state that scenes look at."""

    def __init__(self, stage):
        self._s = stage

    @property
    def pending(self):
        return self._s.e.col_pending

    @property
    def events(self):
        return self._s.e.events()

    def fire(self):
        return self._s.e.fire()

    def reset_stats(self):
        self._s.e.reset_stats()


class Sim:
    """self.sim: a read-mostly view of the engine in the old Sim's names
    (n, t, x, y, z, vx, vy, vz, uid, c, a, fl, hg, label, nlabel; arrays are
    copies of the live first n entries)."""

    _ARRAYS = ('x', 'y', 'z', 'vx', 'vy', 'vz', 'uid', 'c', 'a', 'fl', 'hg', 'label', 'nlabel')

    def __init__(self, stage):
        self._s = stage
        self.col = _Col(stage)

    @property
    def e(self):
        return self._s.e

    def __getattr__(self, k):
        if k in Sim._ARRAYS:
            return self._s.e.array(k)
        raise AttributeError(k)

    @property
    def n(self):
        return self._s.e.n

    @property
    def t(self):
        return self._s.e.t

    def classify(self):
        self._s.e.classify()

    def spawn(self, name, x, y, z=None, anti=False):
        return self._s.e.spawn(name, x, y, z, anti)

    def launch(self, name, x, y, dx, dy, energy, anti=False, z=None, dz=0.0):
        return self._s.e.launch(name, x, y, dx, dy, energy, anti, z, dz)

    def add(self, x, y, c, anti, vx=0.0, vy=0.0, flav=0, spin=0, z=None, vz=0.0):
        return self._s.e.add(x, y, int(c), bool(anti), vx, vy, int(flav), int(spin), z, vz)

    def remove(self, i):
        self._s.e.remove(int(i))

    def ledger(self):
        return self._s.e.ledger()


class Stage:
    """What the old director called the app: the engine, the renderer, the
    display layers, the time speed and the Cool ramp."""

    def __init__(self, width, height, scale=1.0):
        self.w, self.h = int(width), int(height)
        self.scale = float(scale)
        self.r = N.Renderer(self.w, self.h)
        self.show = {k: True for k in LAYERS}
        self.show.update(grid=False, letters=False)
        self.timescale = 0.3
        self.coolT = None
        self.box = 1.0
        self.preset = 'blank'
        self.e = None
        self.frame = 0
        self.P = Params(self)
        self.S = Sim(self)

    def load(self, preset, seed=0):
        if preset not in PRESETS:
            raise ValueError(f'unknown preset {preset!r}; one of {", ".join(PRESETS)}')
        b = DATA['box_scale'].get(preset, 1.0)
        W = 800.0 * math.sqrt(self.scale) * b
        H = float(round(W * self.h / self.w))          # Python round: half to even, as the app
        self.e = N.Engine.load(preset, self.scale, int(seed), dict(W=W, H=H, D=DEPTH * b))
        self.coolT = self.e.cool_t
        self.box = b
        self.preset = preset
        return self.S

    def tick(self, k):
        """k sim steps at the current time speed (App.tick_on)."""
        e = self.e
        dt = DT * self.timescale
        for _ in range(k):
            if self.coolT is not None:
                t = e.get('T', 0.0)
                nt = max(self.coolT, t * 0.9985 ** self.timescale)
                e.set('T', nt)
                if nt <= self.coolT + 1e-4:
                    self.coolT = None
            e.step(dt)

    def draw(self, zoom, cam, overlay, camera=None):
        """One finished frame, RGBA bytes. camera: None (head-on) or a dict of
        yaw, pitch, persp, target (Renderer.set_view)."""
        view = {k: bool(v) for k, v in self.show.items() if k in LAYERS}
        self.r.set_view(dict(zoom=float(zoom), cam=(float(cam[0]), float(cam[1])), kick=None, aim=None,
                             mouse_w=(-1e4, -1e4), camera=camera, **view))
        return self.r.frame(self.e, True, overlay)


# ---------------------------------------------------------------- targets
class Group:
    """Particles made by one spawn / launch / add call, tracked by their
    persistent ids (so it survives the engine compacting its arrays). Quarks
    and antiquarks only: leptons, photons and bosons have no persistent id."""

    def __init__(self, director, uids, name=''):
        self.d = director
        self.uids = np.asarray(uids, dtype=np.int64)
        self.name = name
        self._last = None

    def indices(self):
        if len(self.uids) == 0:
            return np.zeros(0, np.int64)
        return np.nonzero(np.isin(self.d.sim.uid, self.uids))[0]

    @property
    def alive(self):
        return len(self.indices()) > 0

    @property
    def pos(self):
        """Center (x, y) in world units (periodic mean); the last known one once gone."""
        idx = self.indices()
        if len(idx) == 0:
            return self._last
        S, W, H = self.d.sim, self.d.W, self.d.H
        x, y = S.x[idx], S.y[idx]
        cx = x[0] + wrap_delta(x - x[0], W).mean()
        cy = y[0] + wrap_delta(y - y[0], H).mean()
        self._last = (cx % W, cy % H)
        return self._last

    def kick(self, dvx, dvy, dvz=0.0):
        self.d.sim.e.kick([int(i) for i in self.indices()], dvx, dvy, dvz)

    def __repr__(self):
        return f'<Group {self.name} {len(self.uids)} particles>'


class Largest:
    """Camera target: the biggest bound cluster right now: the biggest nucleus
    (2 or more nucleons), or else the biggest hadron or quark cluster."""

    def __init__(self, director):
        self.d = director
        self._last = None

    @property
    def pos(self):
        S, P, W, H = self.d.sim, self.d.P, self.d.W, self.d.H
        if S.n == 0:
            return self._last
        if P.get('strings', 0.0) > 0.5 and P.get('flavor', 0.0) > 0.5:
            nuc = [t for t in S.e.nuclei() if t[3] >= 2]
            if nuc:
                self._last = (nuc[0][0] % W, nuc[0][1] % H)
                return self._last
        lab = S.nlabel
        if not (lab >= 0).any():
            return self._last
        cnt = np.bincount(lab[lab >= 0])
        if cnt.max() < 2:
            return self._last
        idx = np.nonzero(lab == int(np.argmax(cnt)))[0]
        x, y = S.x[idx], S.y[idx]
        self._last = ((x[0] + wrap_delta(x - x[0], W).mean()) % W, (y[0] + wrap_delta(y - y[0], H).mean()) % H)
        return self._last


# ---------------------------------------------------------------- animations
class _Tween:
    def __init__(self, t0, dur, ease, apply):
        self.t0, self.dur, self.ease, self.apply = t0, max(dur, 1e-9), ease_fn(ease), apply

    def update(self, t):
        u = min(1.0, max(0.0, (t - self.t0) / self.dur))
        self.apply(self.ease(u))
        return u >= 1.0


class _Text:
    def __init__(self, text, t0, dur, kind, fade, size, pos, color):
        self.text, self.t0, self.dur, self.kind = text, t0, dur, kind
        self.fade, self.size, self.pos, self.color = fade, size, pos, color


class Scene:
    """Subclass this and write construct(). Class attributes set the start."""
    preset = 'blank'        # a scenario name from the app
    seed = 0                # makes the take repeatable
    scale = 1.0             # box area multiplier (as the app's particle scale)
    speed = 1.0             # simulation speed (the app's "Speed" slider; 1 = v0.1.0's time speed 0.3)
    show = {}               # display layers, e.g. dict(halos=False, letters=True)
    params = {}             # sim parameters to set after loading the preset

    # ---- set up by the renderer ----
    def _bind(self, app, out, fps):
        self.app = app
        self.fps = fps
        self.out = out                  # callable(rgba bytes) per frame, or None
        self.time = 0.0                 # scene seconds
        self.frames = 0
        self._step_acc = 0.0
        self._anims = []
        self._texts = []
        self._frozen = False
        self._cam = None
        self._view = dict(VIEWS['front'])
        self._follow = None
        self._follow_lag = 0.25
        self.load(self.preset, seed=self.seed)
        # the conservation ledger is a HUD (opt in with show); the coordinate
        # grid is on, to give the motion a scale (opt out with show)
        self.app.show.update(dict(ledger=False, grid=True))
        self.app.show.update(dict(self.show))
        self.app.show['hud'] = False
        for k, v in self.params.items():
            self.set(**{k: v})
        self.app.timescale = SPEED_UNIT * self.speed

    # ---- shortcuts ----
    @property
    def sim(self):
        return self.app.S

    @property
    def P(self):
        return self.app.P

    @property
    def W(self):
        return self.app.P['W']

    @property
    def H(self):
        return self.app.P['H']

    @property
    def center(self):
        return (0.5 * self.W, 0.5 * self.H)

    def construct(self):
        raise NotImplementedError('write construct() in your Scene subclass')

    # ---- scenario and parameters ----
    @property
    def box(self):
        """The box size as a multiple of the base box (3 for the nuclear presets)."""
        return self.app.box

    def load(self, preset, seed=None):
        """Start a scenario afresh, the camera on the app's starting view."""
        seed = self.seed if seed is None else seed
        self.app.load(preset, seed=seed)
        self.sim.classify()
        self._cam = [0.5 * self.W, 0.5 * self.H, 1.0]
        self._view = dict(VIEWS['front'])
        self._follow = None
        return self.sim

    def _set1(self, key, v):
        if key == 'speed':
            self.app.timescale = SPEED_UNIT * float(v)
        else:
            self.P[key] = float(v)

    def _get1(self, key):
        return self.app.timescale / SPEED_UNIT if key == 'speed' else self.P.get(key, 0.0)

    def set(self, **params):
        """Set sim parameters now (any slider key, e.g. T, gamma, sigmaS; and speed)."""
        for k, v in params.items():
            self._set1(k, v)

    def ramp(self, key, to, over=1.0, ease='smooth'):
        """Move a parameter to `to` over `over` seconds, in the background."""
        a = float(self._get1(key))
        b = float(to)
        self._anims.append(_Tween(self.time, over, ease, lambda u: self._set1(key, a + (b - a) * u)))

    def cool(self, to=0.04):
        """The app's Cool button: anneal the temperature down to `to`."""
        self.app.coolT = float(to)

    def loops(self, on=True):
        """Loop effects on or off: every off-shell (virtual) particle, drawn as a
        gray ghost (vacuum bubbles, virtual photons); the app's Loops toggle."""
        self.app.show['loops'] = bool(on)

    def layers(self, **on):
        """Show or hide display layers (tubes, gluons, halos, grid, ledger, ...)."""
        for k, v in on.items():
            self.app.show[k] = bool(v)

    # ---- particles ----
    def _new_group(self, n0, name):
        return Group(self, self.sim.uid[n0:], name)

    def spawn(self, name, at=None, anti=False, z=None):
        """Place a particle at rest (any name from the app's Spawn buttons: 'p',
        'n', 'pi+', 'J/psi', 'e-', 'gamma', 'Z', ...). Returns a Group."""
        S = self.sim
        x, y = at if at is not None else self.center
        n0 = S.n
        S.spawn(name, x, y, z=z, anti=anti)
        S.classify()
        return self._new_group(n0, name)

    def launch(self, name, at, toward=None, direction=None, energy_mev=None, anti=False, z=None):
        """Spawn a particle moving with kinetic energy energy_mev (default: the
        app's launch slider) toward a point or a Group, or along `direction`."""
        S = self.sim
        x, y = at
        if toward is not None:
            tx, ty = toward.pos if hasattr(toward, 'pos') else toward
            dx, dy = wrap_delta(tx - x, self.W), wrap_delta(ty - y, self.H)
        elif direction is not None:
            dx, dy = direction
        else:
            raise ValueError('launch needs toward= or direction=')
        E = self.P.get('launchE', 100.0) if energy_mev is None else energy_mev
        n0 = S.n
        S.launch(name, x, y, dx, dy, E, anti=anti, z=z)
        S.classify()
        return self._new_group(n0, name)

    def quark(self, color, at, anti=False, flavor=0, v=(0.0, 0.0)):
        """Add one quark: color 0/1/2 = r/g/b, flavor 0 u, 1 d, 2 s, 3 c, 4 b."""
        S = self.sim
        n0 = S.n
        S.add(at[0], at[1], int(color), anti, vx=v[0], vy=v[1], flav=int(flavor))
        S.classify()
        return self._new_group(n0, 'q')

    def largest(self):
        """A camera target that tracks the biggest bound cluster."""
        return Largest(self)

    # ---- collider ----
    def collider(self, mode=None, energy_gev=None, beams=None, process=None, auto=None, fixed=None, trigger=None):
        """Configure the collider (load preset 'collider' first). mode 'ee',
        'pp' or 'custom'; beams=('p', 'p-bar') style names for custom; process
        for pp: 'all' (W, Z, H, tt by cross section), 'W', 'Z', 'H', 'tt',
        'jets', or 'hard' (every hard process, jets included, by cross
        section); trigger: the share of collisions the trigger fills with that
        process (0 = real rates, the default); fixed=True: pp on a proton at
        rest (energy_gev is still √s, up to 90 GeV)."""
        P = self.P
        if P.get('collider', 0.0) < 0.5:
            raise RuntimeError("collider() needs the 'collider' preset: set preset = 'collider' or call self.load('collider')")
        if mode is not None:
            P['colMode'] = float({'ee': 0, 'pp': 1, 'custom': 2}[mode])
            self.sim.col.reset_stats()
        if energy_gev is not None:
            P['colE'] = float(energy_gev)
        if beams is not None:
            names = N.beam_labels()
            alias = {'e+': 'e⁺', 'e-': 'e⁻', 'mu+': 'μ⁺', 'mu-': 'μ⁻', 'p-bar': 'p̄', 'pbar': 'p̄',
                     'n-bar': 'n̄', 'pi+': 'π⁺', 'pi-': 'π⁻', 'K+': 'K⁺', 'K-': 'K⁻'}
            for key, b in zip(('colA', 'colB'), beams):
                P[key] = float(names.index(alias.get(b, b)))
        if process is not None:
            P['ppProc'] = float({'all': 0, 'W': 1, 'Z': 2, 'H': 3, 'tt': 4, 'jets': 5, 'hard': 6}[process])
            if trigger is None and P.get('ppHard', 0.0) <= 0.0:
                P['ppHard'] = 1.0
        if trigger is not None:
            P['ppHard'] = float(trigger)
        if fixed is not None:
            P['colFixed'] = 1.0 if fixed else 0.0
        if auto is not None:
            P['colAuto'] = 1.0 if auto else 0.0

    def fire(self):
        """Fire one beam crossing. Returns False if one is still in flight."""
        return bool(self.sim.col.fire())

    def replay(self, event_id):
        """Fire a collision again by its ID (the app's collider panel shows the
        last one, e.g. 'pp-900-3141592653~ppHard=1,ppProc=5'): its beams,
        energy and settings are applied, the box is emptied and the collider
        fires with the ID's seed, so the same collision happens again."""
        if self.P.get('collider', 0.0) < 0.5:
            raise RuntimeError("replay() needs the 'collider' preset: set preset = 'collider'")
        self.sim.col._s.e.replay(event_id)

    @property
    def event_id(self):
        """The ID of the last collision fired (None before the first)."""
        return self.sim.col._s.e.event_id

    # ---- camera ----
    def camera(self, center=None, zoom=None, follow=None, over=0.0, ease='smooth', lag=0.25):
        """Move the camera. center: a world point (x, y) or a Group / target;
        follow: keep a Group (or self.largest()) centered afterwards; zoom: 1
        is the app's starting view (the whole box for the small presets; in a
        bigger box, zoom 1 / self.box shows all of it). With over > 0 the move
        is animated in the background."""
        cam = self._cam
        x0, y0, z0 = cam
        if follow is not None:
            self._follow = None
        tgt = follow if follow is not None else center
        z1 = z0 if zoom is None else min(ZOOM_MAX, max(1.0 / self.box, float(zoom)))
        self._follow_lag = lag

        def target():
            if tgt is None:
                return x0, y0
            p = tgt.pos if hasattr(tgt, 'pos') else tgt
            return (x0, y0) if p is None else p

        lz0, lz1 = math.log(z0), math.log(z1)

        def apply(u):
            tx, ty = target()
            cam[0] = x0 + wrap_delta(tx - x0, self.W) * u
            cam[1] = y0 + wrap_delta(ty - y0, self.H) * u
            cam[2] = math.exp(lz0 + (lz1 - lz0) * u)     # zoom eases in log, so it feels even
            if u >= 1.0 and follow is not None:
                self._follow = follow

        if over <= 0:
            apply(1.0)
        else:
            self._anims = [a for a in self._anims if getattr(a, 'is_cam', False) is False]
            tw = _Tween(self.time, over, ease, apply)
            tw.is_cam = True
            self._anims.append(tw)

    def unfollow(self):
        self._follow = None

    def view(self, name=None, yaw=None, pitch=None, perspective=None, over=0.0, ease='smooth'):
        """Turn the camera. name: 'front' (head-on, the default), 'beam' (down
        the beam, along x), 'top', 'side' (three-quarter) or 'orbit' (three-
        quarter with perspective); or set yaw (turn about the vertical, degrees),
        pitch (tilt, positive looks down from above) and perspective directly.
        The camera turns about the point it is centered on (camera(center=...)
        and follow keep working). With over > 0 the turn is animated; yaw takes
        the short way round."""
        if name is not None and name not in VIEWS:
            raise ValueError(f'unknown view {name!r}; one of {", ".join(VIEWS)}')
        to = dict(VIEWS[name]) if name is not None else dict(self._view)
        if yaw is not None:
            to['yaw'] = float(yaw)
        if pitch is not None:
            to['pitch'] = max(-90.0, min(90.0, float(pitch)))
        if perspective is not None:
            to['persp'] = bool(perspective)
        y0 = self._view['yaw']
        to['yaw'] = y0 + ((to['yaw'] - y0 + 180.0) % 360.0 - 180.0)
        self._turn(to, over, ease)

    def orbit(self, degrees=360.0, over=6.0, ease='linear', pitch=None):
        """Swing the camera `degrees` about the vertical over `over` seconds
        (full turns allowed), optionally tilting to `pitch` on the way."""
        to = dict(self._view)
        to['yaw'] = self._view['yaw'] + float(degrees)
        if pitch is not None:
            to['pitch'] = max(-90.0, min(90.0, float(pitch)))
        self._turn(to, over, ease)

    def _turn(self, to, over, ease):
        v0 = dict(self._view)

        def apply(u):
            for k in ('yaw', 'pitch'):
                self._view[k] = v0[k] + (to[k] - v0[k]) * u
            self._view['persp'] = to['persp'] if u >= 0.5 else v0['persp']
            if u >= 1.0:
                self._view['yaw'] = (to['yaw'] + 180.0) % 360.0 - 180.0

        if over <= 0:
            apply(1.0)
        else:
            self._anims = [a for a in self._anims if getattr(a, 'is_view', False) is False]
            tw = _Tween(self.time, over, ease, apply)
            tw.is_view = True
            self._anims.append(tw)

    # ---- text ----
    def caption(self, text, duration=3.0, size=0.045, pos='bottom', fade=0.4, color=(233, 234, 242)):
        """Text over the video for `duration` seconds (size: fraction of the height)."""
        self._texts.append(_Text(text, self.time, duration, 'caption', fade, size, pos, color))

    def title(self, text, sub=None, duration=3.0, fade=0.5):
        """A centered title card over a dimmed frame (the sim keeps running)."""
        self._texts.append(_Text((text, sub), self.time, duration, 'title', fade, 0.085, 'center',
                                 (255, 255, 255)))

    # ---- time ----
    def wait(self, seconds=None):
        """Advance the scene by `seconds`, recording frames. With no argument,
        wait until every background animation has finished."""
        if seconds is None:
            seconds = max([a.t0 + a.dur - self.time for a in self._anims] + [0.0])
        n = int(round(seconds * self.fps))
        for _ in range(n):
            self._frame()

    def wait_until(self, cond, timeout=30.0, check_every=0.1):
        """Advance until cond() is true (checked every check_every seconds)."""
        t_end = self.time + timeout
        k = max(1, int(round(check_every * self.fps)))
        while self.time < t_end:
            if cond():
                return True
            for _ in range(k):
                self._frame()
        return False

    def hold(self, seconds):
        """Freeze the simulation for `seconds` (camera moves and text continue)."""
        self._frozen = True
        try:
            self.wait(seconds)
        finally:
            self._frozen = False

    # ---- per frame ----
    def _frame(self):
        app = self.app
        self._anims = [a for a in self._anims if not a.update(self.time)]
        if not self._frozen:
            self._step_acc += STEPS_PER_SECOND / self.fps
            k = int(self._step_acc)
            self._step_acc -= k
            app.tick(k)
            app.frame += 1
            self.sim.classify()
        if self._follow is not None:
            p = self._follow.pos
            if p is not None:
                a = 1.0 - math.exp(-1.0 / (self.fps * max(self._follow_lag, 1e-3)))
                self._cam[0] += wrap_delta(p[0] - self._cam[0], self.W) * a
                self._cam[1] += wrap_delta(p[1] - self._cam[1], self.H) * a
        cx, cy, z = self._cam
        W, H = self.W, self.H
        # always "zoomed" (by a hair at 1) so the view keeps its wrap offset
        # continuously instead of jumping back to the box origin at zoom 1
        zoom = max(z * self.box, 1.0 + 1e-9)
        v = self._view
        if v['yaw'] == 0.0 and v['pitch'] == 0.0 and not v['persp']:
            cam = ((cx - 0.5 * W / zoom) % W, (cy - 0.5 * H / zoom) % H)
            camera = None
        else:
            # a turned camera looks at the camera center from its angle
            cam = (0.5 * W * (1.0 - 1.0 / zoom), 0.5 * H * (1.0 - 1.0 / zoom))
            camera = dict(yaw=v['yaw'], pitch=v['pitch'], persp=v['persp'],
                          target=(cx % W, cy % H, 0.5 * app.e.get('D', 0.0)))
        frame = app.draw(zoom, cam, self._overlay(), camera)
        if self.out is not None:
            self.out(frame)
        self.time += 1.0 / self.fps
        self.frames += 1

    def _overlay(self):
        """Captions and title cards as overlay items for Renderer.frame."""
        w, h = self.app.w, self.app.h
        r = self.app.r
        items = []
        live = []
        for tx in self._texts:
            age = self.time - tx.t0
            if age > tx.dur:
                continue
            live.append(tx)
            a = 1.0
            if tx.fade > 0:
                a = min(1.0, age / tx.fade, (tx.dur - age) / tx.fade)
            a = max(0.0, a)
            if tx.kind == 'title':
                items.append(('rect', 0, 0, w, h, 0, 0, 0, 150 * a))
                main, sub = tx.text
                px = max(12, int(tx.size * h))
                tw, th = r.text_size(main, px, True)
                y = h // 2 - th // 2 - (int(0.03 * h) if sub else 0)
                items.append(('text', w / 2, y, main, px, *tx.color, 255 * a, True, True))
                if sub:
                    px2 = max(10, int(0.04 * h))
                    items.append(('text', w / 2, y + th + int(0.01 * h), sub, px2, 190, 194, 215, 255 * a, False, True))
            else:
                px = max(10, int(tx.size * h))
                tw, th = r.text_size(tx.text, px, False)
                pad = int(0.012 * h)
                bw, bh = tw + 3 * pad, th + pad
                if tx.pos == 'top':
                    y = int(0.05 * h)
                elif tx.pos == 'center':
                    y = h // 2 - bh // 2
                else:
                    y = h - bh - int(0.06 * h)
                items.append(('rect', w // 2 - bw // 2, y, bw, bh, 0, 0, 0, 150 * a))
                items.append(('text', w / 2, y + pad // 2, tx.text, px, *tx.color, 255 * a, False, True))
        self._texts = live
        return items


def make_app(width, height, scale=1.0, window=False):
    """The stage at exactly width x height (window: ignored, kept for scripts
    written for the old director)."""
    return Stage(width, height, scale)


# ---------------------------------------------------------------- output
def find_ffmpeg():
    """ffmpeg: $HEPMATION_FFMPEG, then imageio-ffmpeg's bundled one, then PATH."""
    p = os.environ.get('HEPMATION_FFMPEG')
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    p = shutil.which('ffmpeg')
    if p:
        return p
    raise RuntimeError('ffmpeg not found: install it (or pip install imageio-ffmpeg), or set HEPMATION_FFMPEG')


class Writer:
    """RGBA frames piped to ffmpeg: an MP4 (H.264) or a GIF (two-pass palette)."""

    def __init__(self, path, size, fps, crf=20, preset='medium'):
        self.path, self.size, self.fps = path, size, fps
        self.gif = path.lower().endswith('.gif')
        self.ffmpeg = find_ffmpeg()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if self.gif:
            fd, self.tmp = tempfile.mkstemp(suffix='.mp4')
            os.close(fd)
            target, crf, preset = self.tmp, 10, 'veryfast'
        else:
            target = path
        w, h = size
        cmd = [self.ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
               '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
               '-crf', str(crf), '-preset', preset, '-movflags', '+faststart', target]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def __call__(self, frame):
        self.proc.stdin.write(frame)

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f'ffmpeg failed writing {self.path}')
        if self.gif:
            fps = min(self.fps, 30)
            vf = (f'fps={fps},split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];'
                  f'[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle')
            subprocess.run([self.ffmpeg, '-y', '-loglevel', 'error', '-i', self.tmp, '-vf', vf,
                            '-loop', '0', self.path], check=True)
            os.remove(self.tmp)


class Window:
    """Live preview in a pygame window at the render's frame rate (needs pygame)."""

    def __init__(self, app, fps, size):
        import pygame
        pygame.init()
        self.pg = pygame
        self.fps = fps
        self.size = size
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
        except Exception:
            dw, dh = 1920, 1080
        f = min(1.0, 0.9 * dw / size[0], 0.85 * dh / size[1])
        self.view = (int(size[0] * f), int(size[1] * f))
        self.screen = pygame.display.set_mode(self.view)
        pygame.display.set_caption('Scene preview  (space: pause, Esc: stop)')
        self.clock = pygame.time.Clock()
        self.paused = False

    def __call__(self, frame):
        pg = self.pg
        while True:
            for ev in pg.event.get():
                if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                    raise KeyboardInterrupt
                if ev.type == pg.KEYDOWN and ev.key == pg.K_SPACE:
                    self.paused = not self.paused
            if not self.paused:
                break
            self.clock.tick(30)
        surf = pg.image.frombuffer(frame, self.size, 'RGBA')
        if self.size != self.view:
            surf = pg.transform.smoothscale(surf, self.view)
        self.screen.blit(surf, (0, 0))
        pg.display.flip()
        self.clock.tick(self.fps)

    def close(self):
        pass


def open_file(path):
    if hasattr(os, 'startfile'):
        os.startfile(path)
    elif shutil.which('open'):
        subprocess.Popen(['open', path])
    elif shutil.which('xdg-open'):
        subprocess.Popen(['xdg-open', path])
