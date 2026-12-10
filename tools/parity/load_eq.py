"""Phase 6 parity: native Engine.load(preset, seed) against the Python
engine's E.Engine(preset, seed=...), then N steps of each on its own."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_eq import *

def run_load(preset, seed, nstep, scale=1.0, spawn=None):
    eng = E.Engine(preset, scale=scale, seed=seed)
    S = eng.sim
    ne = hepmation.Engine.load(preset, scale, seed)
    if spawn:
        for args in spawn:
            if args[0] == 'launch':
                S.launch(*args[1:]); ne.launch(*args[1:])
            else:
                nm, x, y = args[1:4]
                z = args[4] if len(args) > 4 else None
                an = args[5] if len(args) > 5 else False
                S.spawn(nm, x, y, z=z, anti=an); ne.spawn(nm, x, y, z=z, anti=an)
    bad = compare(S, ne)
    d = ne.export()
    pb = [k for k in S.P if isinstance(S.P[k], (int, float)) and float(S.P[k]) != d['P'].get(k)]
    if pb:
        bad.append(('P', pb))
    k = 0
    while not bad and k < nstep:
        S.step(); ne.step(); k += 1
        bad = compare(S, ne)
    print(f'{preset:11s} x{scale} seed {seed} n {S.n:4d} steps {k:4d}', 'OK' if not bad else 'DIFF')
    for b in bad[:8]:
        print('   ', b)
    return not bad

if __name__ == '__main__':
    ok = True
    for pr in os.environ.get('PRESETS', 'soup,mix,nucleons,deuteron,nucleus,collide,atoms,positronium,plasma,collider,blank').split(','):
        ok &= run_load(pr, int(os.environ.get('SEED', 7)), int(os.environ.get('NSTEP', 50)),
                       float(os.environ.get('SCALE', 1.0)))
    print('ALL OK' if ok else 'FAIL')
