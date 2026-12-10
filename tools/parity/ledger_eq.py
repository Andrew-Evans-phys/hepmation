"""Phase 6 parity: Engine.ledger() (the HUD's conserved numbers) against
Sim.ledger() on imported states, every EVERY steps."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import native_eq as N

def check(preset, P=None, nstep=300, every=20, dt=0.5):
    eng = N.E.Engine(preset, seed=7)
    S = eng.sim
    if P:
        S.P.update(P)
    bad = 0
    for k in range(nstep):
        S.step(dt)
        if (k + 1) % every == 0:
            ne = N.to_native(S)
            a, b = dict(ne.ledger()), {kk: tuple(float(x) for x in v) for kk, v in S.ledger().items()}
            if a != b:
                bad += 1
                print('  step', k + 1, {kk: (a[kk], b[kk]) for kk in a if a[kk] != b[kk]})
    print(f'{preset:10s} {P or ""} ledger', 'OK' if not bad else f'{bad} DIFF')
    return not bad

ok = True
for pr in ('mix', 'atoms', 'positronium', 'plasma'):
    ok &= check(pr)
for c in ('z', 'ww', 'tt', 'pphard', 'mumuH', 'jpsi'):
    ok &= check('collider', dict(colAuto=1.0, **N.CASES[c]), nstep=600, every=25, dt=0.15)
print('ALL OK' if ok else 'FAIL')
