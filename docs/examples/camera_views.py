"""Camera examples: the head-on view, then the same event from other angles.

  python -m hepmation.render docs/examples/camera_views.py OrbitZ -ql
"""
from hepmation.director import Scene, FM


class OrbitZ(Scene):
    """e+ e- -> Z -> two jets. Starts head-on, swings round to look down the
    beam, then orbits in perspective while the strings break."""
    preset = 'collider'
    seed = 7
    show = dict(flashes=False)
    params = dict(jetPlane=0)   # jets at a random angle about the beam: they show in depth

    def construct(self):
        self.collider(mode='ee', energy_gev=91.19)
        self.caption('e⁺e⁻ → Z at √s = 91.2 GeV', duration=3)
        self.camera(zoom=2.5)
        self.fire()
        self.wait_until(lambda: self.sim.col.pending is None, timeout=10)
        self.set(speed=0.03)
        self.camera(zoom=1.6, over=6)
        self.view('beam', over=3)                 # down the beam pipe
        self.wait(4)
        self.view('orbit', over=2)                # three-quarter, with perspective
        self.orbit(120, over=8)                   # swing round while the strings break
        self.ramp("speed", 0.15, over=8, ease="in")
        self.wait(8.5)
        self.view('front', over=2)                # and back to head-on
        self.wait(2.5)
