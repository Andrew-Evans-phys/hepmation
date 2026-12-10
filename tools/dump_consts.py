"""Dump the Python engine's constants for the native engine
(crates/hepmation-engine/data/consts.json).

Run from the Python engine's folder (the one holding color_charge/):
    python3 /path/to/hepmation/tools/dump_consts.py > crates/hepmation-engine/data/consts.json
The native engine embeds the file, so it needs no Python at run time; the
dump keeps the two engines' constants identical while both exist.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
from color_charge import kernels as K          # noqa: E402
from color_charge import sim as SM             # noqa: E402
from color_charge import weak as WK            # noqa: E402
from color_charge import atoms as AT           # noqa: E402

scal = {k: float(v) for k, v in vars(K).items()
        if k.isupper() and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)}
tables = {k: np.asarray(v, float).ravel().tolist() for k, v in vars(K).items()
          if k.isupper() and isinstance(v, np.ndarray)}
out = dict(
    consts=scal,
    tables=tables,
    param_order=list(K.PARAM_ORDER),
    stat_keys=list(K.STAT_KEYS),
    default_p={k: float(v) for k, v in SM.DEFAULT_P.items()},
    sim=dict(DT=SM.DT, PION_EVERY=SM.PION_EVERY, ATOM_EVERY=AT.ATOM_EVERY, DEC_EVERY=WK.DEC_EVERY,
             PHX_EVERY=SM.PHX_EVERY, SUB_LEN=SM.SUB_LEN, NSUB_MAX=SM.NSUB_MAX, R_PHX=SM.R_PHX, DEPTH=SM.DEPTH),
    presets=[list(p) for p in SM.PRESETS],
    preset_base={k: float(v) for k, v in SM.PRESET_BASE.items()},
    preset_p={n: {k: float(v) for k, v in d.items()} for n, d in SM.PRESET_P.items()},
    box_scale={k: float(v) for k, v in SM.BOX_SCALE.items()},
    sliders=[[k, lab, float(lo), float(hi), float(st), tip, bool(g)] for k, lab, lo, hi, st, tip, g in SM.SLIDERS],
    log_sliders=sorted(SM.LOG_SLIDERS),
    unit_of={k: [u, float(f)] for k, (u, f) in SM.UNIT_OF.items()},
    baryon_spawn={n: [int(a), [int(f) for f in fs], [int(v) for v in WK.spins_for(fs, t)]]
                  for n, (a, fs, t) in SM.BARYON_SPAWN.items()},
    meson_spawn={n: [-1 if fq is None else int(fq), -1 if fa is None else int(fa), bool(al)]
                 for n, (fq, fa, al) in SM.MESON_SPAWN.items()},
    lepton_spawn={n: int(k) for n, k in SM.LEPTON_SPAWN.items()},
    boson_spawn=dict(SM.BOSON_SPAWN),
    weak=dict(SM_K0=int(WK.SM_K0), SM_K0B=int(WK.SM_K0B),
              B_PARTNER=[[int(a), int(b), float(WK.X_B[a])] for a, b in WK.B_PARTNER.items()]),
)
json.dump(out, sys.stdout, separators=(',', ':'), sort_keys=True)
