"""Phase 6 parity: the native engine (hepmation.Engine, whole steps in Rust)
against the Python Sim on the Rust physics (QCD_PHYS=rust), from one state
and one pair of random states, step by step."""
import os, sys, ctypes
os.environ['QCD_PHYS'] = 'rust'
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
sys.path.insert(0, os.path.expanduser('~/qcd'))
import numpy as np, hepmation
from numba import _helperlib as HL
from color_charge import engine as E, atoms as AT, collider as CO

FA = ('x y z vx vy vz age near gl_t fx_x fx_y fx_t pv_x0 pv_y0 pv_x1 pv_y1 pv_t pv_L ph_x ph_y ph_z ph_px ph_py '
      'ph_pz ph_t lx ly lz lvx lvy lvz prm _vx0 _vy0 _vz0 _thf _thn').split()
IA = ('c a fl sp uid hg nearJ gl_a gl_b gl_ca gl_cb fx_c fx_k pv_k pv_c pv_q pv_ua pv_ub lk esc lout label kinds '
      'sub first stats_arr nlabel nkinds nsub nfirst nstats_arr _hg0 _uid0').split()

def gather(S):
    arrs = {k: np.ascontiguousarray(getattr(S, k)).reshape(-1) for k in FA + IA}
    vg = [(float(v[0]), float(v[1]), (v[2][0] == 1, int(v[2][1]), float(v[2][2]), float(v[2][3])),
           (v[3][0] == 1, int(v[3][1]), float(v[3][2]), float(v[3][3]))) for v in S.vg]
    A = S.atoms
    sc = dict(n=S.n, uidc=int(S.uidc[0]), hc=int(S.hc[0]), gl_n=int(S.gl_n[0]), fx_n=int(S.fx_n[0]),
              pv_n=int(S.pv_n[0]), ph_n=int(S.ph_n[0]), ln=int(S.ln[0]), near_n=int(S.near_n),
              tubes_valid=bool(S.tubes_valid), t=float(S.t), stepc=int(S.stepc), carried=[int(v) for v in S.carried],
              flip_hold=float(S.flip_hold), class_n=int(S.class_n), string_energy=float(S.string_energy),
              screen_len=float(S.screen_len), eg_key=getattr(S, '_eg_key', None),
              counts=[(k, int(v)) for k, v in S.counts.items()], vg=vg,
              bonds=[tuple(int(u) for u in b) for b in (getattr(S, 'bonds', None) or [])],
              be=[[float(v) for v in r] for r in A.be], ap=[[float(v) for v in r] for r in A.ap],
              atoms=[A.lines, A.absorbed, A.ionized, A.escaped], log=[(float(a), b, c) for a, b, c in S.dec.log],
              out=[int(v) for v in S.out], pout=[int(v) for v in S.pout], gout=[int(v) for v in S.gout],
              hout=[int(v) for v in S.hout], heo=[float(v) for v in S.heo], life_h=float(CO.LIFE_FMC['H']))
    return arrs, sc

ptr = HL.rnd_get_np_state_ptr()

def to_native(S):
    arrs, sc = gather(S)
    P = {k: float(v) for k, v in S.P.items() if isinstance(v, (int, float, np.integer, np.floating))}
    ne = hepmation.Engine(P)
    buf = AT._np_state_in()
    ne.import_sim(P, arrs, sc, S._phys, ptr, buf.ctypes.data)
    return ne

def compare(S, ne, tol=0.0):
    arrs, sc = gather(S)
    d = ne.export()
    bad = []
    for k, v in arrs.items():
        g = d[k]
        if v.dtype.kind == 'f':
            if not np.allclose(g, v, rtol=tol, atol=tol, equal_nan=True) if tol else not np.array_equal(g, v, equal_nan=True):
                i = np.flatnonzero(~np.isclose(g, v, rtol=tol, atol=tol) if tol else g != v)[:3]
                bad.append((k, i.tolist(), g[i].tolist(), v[i].tolist()))
        elif not np.array_equal(g, v):
            i = np.flatnonzero(g != v)[:3]
            bad.append((k, i.tolist(), g[i].tolist(), v[i].tolist()))
    for k, v in sc.items():
        if k in ('life_h',):
            continue
        g = d[k]
        if k == 'counts':
            if dict(g) != dict(v):
                bad.append((k, set(dict(g).items()) ^ set(dict(v).items())))
            continue
        if k == 'eg_key':
            g = None if g is None else tuple(g)
        if k in ('carried', 'out', 'pout', 'gout', 'hout', 'heo'):
            g = list(g)
        if k == 'bonds':
            g = [tuple(b) for b in g]
        if k == 'log':
            g = [tuple(e) for e in g]
        if k == 'vg':
            g = [(a, b, tuple(c), tuple(e)) for a, b, c, e in g]
        if g != v:
            bad.append((k, str(g)[:200], str(v)[:200]))
    nb = np.zeros(315); npb = np.zeros(315)
    ne.rng_out(nb.ctypes.data, npb.ctypes.data)
    if nb.tobytes()[:2520] != ctypes.string_at(ptr, 2520):
        bad.append(('rng_numba',))
    if npb.tobytes()[:2512] != AT._np_state_in().tobytes()[:2512]:
        bad.append(('rng_numpy',))
    return bad

def run(preset, seed=7, warm=5, nstep=200, setup=None, every=1, tol=0.0, dt=0.5, P=None):
    eng = E.Engine(preset, seed=seed)
    S = eng.sim
    if P:
        S.P.update(P)
    if setup:
        exec(setup, dict(S=S, eng=eng, np=np))
    for _ in range(warm):
        S.step(dt)
    ne = to_native(S)
    first = None
    for k in range(nstep):
        S.step(dt)
        ne.step(dt)
        if (k + 1) % every == 0 or k == nstep - 1:
            bad = compare(S, ne, tol)
            if bad:
                first = (k + 1, bad)
                break
    print(f'{preset:10s} seed {seed} n {S.n:4d} steps {k + 1:4d}', 'OK' if first is None else f'DIFF at step {first[0]}')
    if first:
        for b in first[1][:8]:
            print('   ', b)
    return first is None

CASES = {
    'z': dict(colMode=0.0, colE=91.19),
    'ee10': dict(colMode=0.0, colE=10.0),
    'jpsi': dict(colMode=0.0, colE=3.0969, isr=0.0),
    'ups': dict(colMode=0.0, colE=9.4603, isr=0.0),
    'psi3770': dict(colMode=0.0, colE=3.7737, isr=0.0),
    'ww': dict(colMode=0.0, colE=200.0),
    'zh': dict(colMode=0.0, colE=250.0),
    'tt': dict(colMode=0.0, colE=400.0),
    'ee500': dict(colMode=0.0, colE=500.0),
    'pp': dict(colMode=1.0, colE=200.0),
    'pphard': dict(colMode=1.0, colE=1000.0, ppHard=1.0),
    'ppw': dict(colMode=1.0, colE=1000.0, ppHard=1.0, ppProc=1.0),
    'pptt': dict(colMode=1.0, colE=1000.0, ppHard=1.0, ppProc=4.0),
    'mumuH': dict(colMode=2.0, colE=125.25, colA=2.0, colB=3.0, isr=0.0),
    'gp': dict(colMode=2.0, colE=50.0, colA=19.0, colB=6.0, lumi=4.0),
    'ppbar': dict(colMode=2.0, colE=20.0, colA=6.0, colB=7.0, lumi=2.0),
    'pipi': dict(colMode=2.0, colE=30.0, colA=10.0, colB=11.0, lumi=2.0),
    'kp': dict(colMode=2.0, colE=30.0, colA=12.0, colB=6.0, lumi=2.0),
    'zz': dict(colMode=2.0, colE=200.0, colA=20.0, colB=20.0),
}

if __name__ == '__main__':
    ok = True
    for c in [c for c in os.environ.get('CASES', '').split(',') if c]:
        print('case', c, end=' ')
        ok &= run('collider', seed=int(os.environ.get('SEED', 7)), nstep=int(os.environ.get('NSTEP', 200)), dt=0.15,
                  P=dict(colAuto=1.0, **CASES[c]), setup=os.environ.get('SET'), tol=float(os.environ.get('TOL', 0)))
    for pr in [p for p in os.environ.get('PRESETS', '' if os.environ.get('CASES') else 'mix').split(',') if p]:
        ok &= run(pr, seed=int(os.environ.get('SEED', 7)), nstep=int(os.environ.get('NSTEP', 200)),
                  setup=os.environ.get('SET'), tol=float(os.environ.get('TOL', 0)))
    print('ALL OK' if ok else 'FAIL')
