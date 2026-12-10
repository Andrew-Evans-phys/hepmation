"""Scenes that make the animations and stills of MODEL.md, on the real engine.

    python -m hepmation.render docs/model/src/scenes.py ZEvent -ql -o z.mp4

then GIFs with ffmpeg (fps 12, 480-600 px wide, palettegen). Stills are the last
frame of a -qm render. Plots of the model's potentials: docs/model/src/plots.py.
"""
from hepmation.director import Scene
FM = 10.0

class Hadrons(Scene):
    preset = 'blank'
    speed = 0.004
    show = dict(grid=False, letters=True)
    params = dict(T=0.0)
    def construct(self):
        cx, cy = self.center
        names = ['pi+', 'rho+', 'p', 'Delta++']
        for i, nm in enumerate(names):
            self.spawn(nm, at=(cx + (i - 1.5) * 32, cy))
        self.camera(center=self.center, zoom=5.5)
        self.wait(0.2)

class StringBreak(Scene):
    preset = 'collider'
    speed = 0.02
    seed = 38
    show = dict(grid=True)
    def construct(self):
        self.collider(mode='ee', energy_gev=10.0)
        self.P['shower'] = 0
        self.camera(center=self.center, zoom=1.6)
        self.fire()
        self.wait(1.5)
        self.camera(zoom=0.5, over=7.0)
        self.wait(8.0)

class PPbar(Scene):
    preset = 'blank'
    speed = 0.08
    show = dict(grid=True)
    params = dict(thermo=2, T=0.0)
    def construct(self):
        cx, cy = self.center
        p = self.spawn('p', at=(cx + 12, cy))
        self.launch('p', at=(cx - 25, cy + 2), toward=(cx + 12, cy), energy_mev=30, anti=True)
        self.camera(center=self.center, zoom=3.0)
        self.wait(1.0)
        self.camera(zoom=1.0, over=4.0)
        self.wait(6.0)

class Deuteron(Scene):
    preset = 'deuteron'
    speed = 0.15
    def construct(self):
        self.camera(follow=self.largest(), zoom=4.0)
        self.wait(5.0)

class Nucleus(Scene):
    preset = 'nucleus'
    def construct(self):
        self.wait(4.0)
        self.camera(follow=self.largest(), zoom=1.6, over=0.5)
        self.wait(1.0)

class Plasma(Scene):
    preset = 'plasma'
    def construct(self):
        self.wait(2.0)

class PlasmaCool(Scene):
    preset = 'plasma'
    speed = 0.3
    def construct(self):
        self.wait(0.5)
        self.cool(0.04)
        self.wait(9.0)

class Atoms(Scene):
    preset = 'atoms'
    def construct(self):
        self.wait(6.0)


def skip_to_collision(sc, extra_steps=0):
    """advance (no frames) until the beams have met"""
    e = sc.sim.e
    sc.fire()
    for _ in range(4000):
        if e.events():
            break
        sc.app.tick(1)
    sc.app.tick(extra_steps)

class StringBreak2(Scene):
    preset = 'collider'
    speed = 0.02
    seed = 38
    show = dict(grid=True)
    def construct(self):
        self.collider(mode='ee', energy_gev=30.0)
        self.P['shower'] = 0
        self.camera(center=self.center, zoom=4.0)
        skip_to_collision(self)
        self.camera(zoom=1.3, over=9.0, ease='linear')
        self.wait(10.0)

class ZEvent(Scene):
    preset = 'collider'
    speed = 0.03
    seed = 21
    show = dict(grid=False)
    def construct(self):
        self.collider(mode='ee', energy_gev=91.2)
        self.camera(center=self.center, zoom=3.0)
        skip_to_collision(self)
        self.camera(zoom=1.0, over=9.0, ease='linear')
        self.wait(10.0)

class ZKinks(Scene):
    preset = 'collider'
    speed = 0.01
    seed = 21
    show = dict(grid=True)
    def construct(self):
        self.collider(mode='ee', energy_gev=91.2)
        self.camera(center=self.center, zoom=3.0)
        skip_to_collision(self, 200)
        self.wait(1.0)

class PPEvent(Scene):
    preset = 'collider'
    speed = 0.03
    seed = 3
    show = dict(grid=False)
    def construct(self):
        self.collider(mode='pp', energy_gev=500)
        self.P['ppHard'] = 0.0
        self.camera(center=self.center, zoom=3.0)
        skip_to_collision(self)
        self.camera(zoom=1.0, over=9.0, ease='linear')
        self.wait(10.0)

class JPsi(Scene):
    preset = 'collider'
    speed = 0.03
    seed = 0
    show = dict(grid=True)
    def construct(self):
        self.collider(mode='ee', energy_gev=3.097)
        self.camera(center=self.center, zoom=3.5)
        skip_to_collision(self)
        e = self.sim.e
        for _ in range(20000):
            if any('J/ψ' in str(x) for x in (e.log() or [])):
                break
            self.app.tick(1)
        self.camera(zoom=1.5, over=8.0, ease='linear')
        self.wait(8.0)

class ZKinks2(Scene):
    preset = 'collider'
    speed = 0.01
    seed = 21
    show = dict(grid=True)
    def construct(self):
        self.collider(mode='ee', energy_gev=91.2)
        self.camera(center=self.center, zoom=7.0)
        skip_to_collision(self, 120)
        self.wait(0.3)

class PlasmaHot(Scene):
    preset = 'plasma'
    def construct(self):
        self.camera(zoom=2.0)
        self.wait(1.0)

class PlasmaCold(Scene):
    preset = 'plasma'
    def construct(self):
        self.app.coolT = 0.04
        self.app.tick(2400)
        self.camera(zoom=2.0)
        self.wait(0.3)

class JPsiLoop(Scene):
    preset = 'collider'
    speed = 0.01
    seed = 0
    show = dict(grid=True, loops=False, sea=False, halos=False)
    def construct(self):
        self.collider(mode='ee', energy_gev=3.097)
        self.camera(center=self.center, zoom=5.0)
        skip_to_collision(self)
        e = self.sim.e
        for _ in range(40000):
            if any('J/ψ' in str(x) for x in (e.log() or [])):
                break
            self.app.tick(1)
        self.app.tick(int(__import__('os').environ.get('EXTRA', '40')))
        self.wait(0.3)
