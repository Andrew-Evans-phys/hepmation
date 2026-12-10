"""Validation harness: the collider against published data.

Runs the native engine (cargo example pp_shape) for every beam and energy that
data/validation/reference.json needs, turns the hadrons at the walls into the
charged particles a detector records (decay.py), applies each experiment's
trigger, and compares.

  python tools/validate/validate.py                    # full run, writes docs/validation/
  python tools/validate/validate.py --quick --check    # CI: small run, compare with the baseline
  python tools/validate/validate.py --update-baseline  # store this run as the baseline

Outputs: docs/validation/results.json, docs/validation/README.md and, when
matplotlib is installed, docs/validation/*.png.
"""
import argparse, concurrent.futures as cf, json, math, os, random, subprocess, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from decay import final_charged  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REF = os.path.join(ROOT, 'data', 'validation', 'reference.json')
BASE = os.path.join(ROOT, 'data', 'validation', 'baseline.json')
OUT = os.path.join(ROOT, 'docs', 'validation')
EXE = os.path.join(ROOT, 'target', 'release', 'examples', 'pp_shape' + ('.exe' if os.name == 'nt' else ''))

# the sim's pp beams stand in for p p-bar (the difference is a few % at these energies)
PP_MAX = 1000.0


def build():
    subprocess.run(['cargo', 'build', '--release', '-q', '-p', 'hepmation-engine', '--example', 'pp_shape'], cwd=ROOT, check=True)


def run_one(args):
    mode, rs, n, seed = args
    # PP_SHAPE_ARGS: extra pp_shape arguments (ppHard ppProc jetPt jets) for studies
    extra = os.environ.get('PP_SHAPE_ARGS', '').split()
    r = subprocess.run([EXE, str(mode), str(rs), str(n), str(seed)] + extra, capture_output=True, text=True, check=True)
    return r.stdout


def parse(text, tag):
    evs = {}
    for line in text.splitlines():
        t = line.split(' ', 4) if line.startswith('E ') else line.split()
        if not t:
            continue
        if t[0] == 'E':
            k = (tag, int(t[1]))
            evs.setdefault(k, {'had': False, 'tracks': 0.0, 'text': '', 'h': []})
            evs[k].update(had=t[2] == '1', tracks=float(t[3]), text=t[4] if len(t) > 4 else '')
        elif t[0] == 'H':
            k = (tag, int(t[1]))
            evs.setdefault(k, {'had': False, 'tracks': 0.0, 'text': '', 'h': []})
            evs[k]['h'].append((t[2], int(t[3]), float(t[4]), tuple(map(float, t[5:9])), float(t[9])))
    return evs


def charged(ev, rng, v0=False):
    """[(eta, pT GeV)] of the event's detector-level charged particles."""
    out = []
    for name, q3, tr, p4, m in ev['h']:
        for q, E, px, py, pz in final_charged(name, q3, tr, p4, m, rng, v0):
            pt = math.hypot(py, pz)
            p = math.hypot(px, pt)
            if p <= abs(px) + 1e-9:
                eta = math.copysign(20.0, px)
            else:
                eta = 0.5 * math.log((p + px) / (p - px))
            out.append((eta, pt / 1000.0))
    return out


TRIG = {
    'ua5_nsd': lambda tr: any(2.0 < e < 5.6 for e, _ in tr) and any(-5.6 < e < -2.0 for e, _ in tr),
    'cdf_mb': lambda tr: any(3.2 < e < 5.9 for e, _ in tr) and any(-5.9 < e < -3.2 for e, _ in tr),
    'alice_inel0': lambda tr: any(abs(e) < 1.0 for e, _ in tr),
    'ua1_mb': lambda tr: any(1.5 < e < 5.5 for e, _ in tr) and any(-5.5 < e < -1.5 for e, _ in tr),
}


def binned(edges, xs, ws=None):
    h = [0.0] * (len(edges) - 1)
    for i, x in enumerate(xs):
        for b in range(len(edges) - 1):
            if edges[b] <= x < edges[b + 1]:
                h[b] += 1.0 if ws is None else ws[i]
                break
    return h


def observe(o, events):
    """Model value(s) and statistical error(s) for one observable."""
    sel = [tr for ev, tr in events if (ev['had'] if o['trigger'] == 'hadronic' else TRIG[o['trigger']](tr))]
    n = len(sel)
    res = {'n_events': n, 'n_generated': len(events)}
    if n == 0:
        return res
    k = o['kind']
    if k == 'mean_nch':
        em = o.get('eta_max')
        cnt = [sum(1 for e, _ in tr if em is None or abs(e) < em) for tr in sel]
        mu = sum(cnt) / n
        sd = math.sqrt(sum((c - mu) ** 2 for c in cnt) / max(1, n - 1))
        res.update(value=mu, error=sd / math.sqrt(n))
    elif k in ('dndeta_abs', 'dndeta'):
        ed = o['edges']
        vals, errs = [], []
        per = [binned(ed, [abs(e) if k == 'dndeta_abs' else e for e, _ in tr]) for tr in sel]
        for b in range(len(ed) - 1):
            w = (ed[b + 1] - ed[b]) * (2.0 if k == 'dndeta_abs' else 1.0)
            xs = [p[b] / w for p in per]
            mu = sum(xs) / n
            sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / max(1, n - 1))
            vals.append(mu)
            errs.append(sd / math.sqrt(n))
        res.update(values=vals, errors=errs)
    elif k == 'meanpt_vs_nch':
        ed = o['edges']
        sums = [[0.0, 0.0, 0] for _ in range(len(ed) - 1)]
        nev_bin = [0] * (len(ed) - 1)
        for tr in sel:
            c = [pt for e, pt in tr if abs(e) < o['eta_max']]
            for b in range(len(ed) - 1):
                if ed[b] <= len(c) < ed[b + 1]:
                    nev_bin[b] += 1
                    for pt in c:
                        sums[b][0] += pt
                        sums[b][1] += pt * pt
                        sums[b][2] += 1
        vals, errs = [], []
        for (s1, s2, m), ne in zip(sums, nev_bin):
            # a bin needs a few events: the tracks of one event are correlated,
            # so with fewer the error below is far too small
            if m < 2 or ne < 5:
                vals.append(None)
                errs.append(None)
                continue
            mu = s1 / m
            vals.append(mu)
            errs.append(math.sqrt(max(0.0, s2 / m - mu * mu) / m))
        res.update(values=vals, errors=errs)
    elif k == 'pt_shape':
        ed = o['edges']
        pts = [pt for tr in sel for e, pt in tr if abs(e) < o['eta_max']]
        ws = [1.0 / max(pt, 1e-6) for pt in pts]
        h = binned(ed, pts, ws)
        hc = binned(ed, pts)
        dens = [h[b] / (ed[b + 1] - ed[b]) for b in range(len(h))]
        area = sum(h)
        vals = [d / area if area > 0 else 0.0 for d in dens]
        errs = [vals[b] / math.sqrt(hc[b]) if hc[b] > 0 else None for b in range(len(h))]
        res.update(values=vals, errors=errs)
    return res


def data_shape(o):
    """pt_shape data normalized like the model (unit area over the bins)."""
    ed = o['edges']
    area = sum(v * (ed[b + 1] - ed[b]) for b, v in enumerate(o['values']))
    return [v / area for v in o['values']], [e / area for e in o['errors']]


def chi2(o, m):
    """chi2 / ndf and the largest pull between model and data."""
    if 'value' in o:
        if 'value' not in m:
            return None
        d = (m['value'] - o['value']) / math.hypot(m['error'], o['error'])
        return {'chi2_ndf': d * d, 'ndf': 1, 'max_pull': d}
    dv, de = (data_shape(o) if o['kind'] == 'pt_shape' else (o['values'], o['errors']))
    c, nd, mp = 0.0, 0, 0.0
    for b in range(len(dv)):
        if m.get('values') is None or b >= len(m['values']) or m['values'][b] is None or m['errors'][b] is None:
            continue
        s = math.hypot(de[b], m['errors'][b])
        if s <= 0:
            continue
        d = (m['values'][b] - dv[b]) / s
        c += d * d
        nd += 1
        if abs(d) > abs(mp):
            mp = d
    return {'chi2_ndf': c / max(1, nd), 'ndf': nd, 'max_pull': mp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=int, default=400, help='events per beam and energy')
    ap.add_argument('--quick', action='store_true', help='60 events per point (CI)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--check', action='store_true', help='fail if the model moved from the baseline by > 4 sigma')
    ap.add_argument('--update-baseline', action='store_true')
    ap.add_argument('--no-build', action='store_true')
    ap.add_argument('--out', help='report folder (default docs/validation; --quick defaults to build/validation)')
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = a.out
    elif a.quick:
        OUT = os.path.join(ROOT, 'build', 'validation')
    nev = 60 if a.quick else a.events
    ref = json.load(open(REF))
    if not a.no_build:
        build()
    points = sorted({(0 if o['beams'] == 'ee' else 1, o['rs']) for o in ref['observables']})
    per_job = 20
    jobs = []
    for mode, rs in points:
        rs_run = min(rs, PP_MAX) if mode == 1 else rs
        for k in range(math.ceil(nev / per_job)):
            jobs.append((mode, rs_run, per_job, a.seed * 1000 + k))
    t0 = time.time()
    evs = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for args, txt in zip(jobs, ex.map(run_one, jobs)):
            evs.update(parse(txt, args))
    print(f'{len(jobs)} runs, {len(evs)} events, {time.time() - t0:.0f} s', file=sys.stderr)
    rng = random.Random(a.seed)
    by_point = {}
    for (args, i), ev in sorted(evs.items()):
        mode, rs = args[0], args[1]
        # e+e- data (LEP) count K0S and Lambda decay products; hadron colliders do not
        by_point.setdefault((mode, rs), []).append((ev, charged(ev, rng, v0=mode == 0)))
    results = []
    for o in ref['observables']:
        mode = 0 if o['beams'] == 'ee' else 1
        rs_run = min(o['rs'], PP_MAX) if mode == 1 else o['rs']
        m = observe(o, by_point.get((mode, rs_run), []))
        m['rs_run'] = rs_run
        results.append({'id': o['id'], 'model': m, 'cmp': chi2(o, m)})
    os.makedirs(OUT, exist_ok=True)
    json.dump({'events_per_point': nev, 'seed': a.seed, 'results': results}, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
    write_report(ref, results, nev)
    plots(ref, results)
    if a.update_baseline:
        json.dump({'events_per_point': nev, 'results': results}, open(BASE, 'w'), indent=1)
    if a.check:
        sys.exit(check(results))


def check(results):
    """Regression gate: each scalar and each bin may move by at most 4 sigma
    (the two runs' statistical errors in quadrature) from the baseline."""
    base = {r['id']: r['model'] for r in json.load(open(BASE))['results']}
    bad = []
    for r in results:
        b, m = base.get(r['id']), r['model']
        if not b:
            continue
        if 'value' in b and 'value' in m:
            s = math.hypot(b['error'], m['error'])
            if s > 0 and abs(m['value'] - b['value']) > 4 * s:
                bad.append(f"{r['id']}: {m['value']:.3f} vs baseline {b['value']:.3f}")
        elif b.get('values') and m.get('values'):
            for k, (x, y) in enumerate(zip(m['values'], b['values'])):
                ex, ey = m['errors'][k], b['errors'][k]
                if None in (x, y, ex, ey):
                    continue
                # sparse bins (relative error above 30%, about ten entries) are
                # too noisy for a gate on a short run
                if ex > 0.3 * abs(x) or ey > 0.3 * abs(y):
                    continue
                s = math.hypot(ex, ey)
                if s > 0 and abs(x - y) > 4 * s:
                    bad.append(f"{r['id']} bin {k}: {x:.3f} vs baseline {y:.3f}")
    for line in bad:
        print('MOVED', line)
    print('baseline check:', 'FAIL' if bad else 'ok', file=sys.stderr)
    return 1 if bad else 0


def write_report(ref, results, nev):
    R = {r['id']: r for r in results}
    lines = ['# Validation against data', '',
             'Generated by `python tools/validate/validate.py` '
             f'({nev} generated events per beam and energy). Charged particles are those with cτ > 10 mm; '
             'short-lived hadrons reaching the walls are decayed with PDG branching fractions; '
             'for e⁺e⁻ (LEP convention) K⁰S and Λ decay products are counted too '
             '(`tools/validate/decay.py`). Each experiment\'s trigger is applied to the sim events. '
             'The sim collides pp; p p̄ data are compared directly.', '',
             '| Observable | √s (GeV) | Model | Data | χ²/ndf | Largest pull | Source |', '|---|---|---|---|---|---|---|']
    for o in ref['observables']:
        r = R[o['id']]
        m, c = r['model'], r['cmp']
        if 'value' in o:
            mv = f"{m['value']:.2f} ± {m['error']:.2f}" if 'value' in m else '–'
            dv = f"{o['value']:.2f} ± {o['error']:.2f}"
        else:
            mv, dv = 'plot', 'plot'
        rs = f"{o['rs']:g}" + (f" (run at {m['rs_run']:g})" if m.get('rs_run') != o['rs'] else '')
        cc = f"{c['chi2_ndf']:.1f}" if c else '–'
        mp = f"{c['max_pull']:+.1f}" if c else '–'
        lines.append(f"| `{o['id']}` {o['kind']} | {rs} | {mv} | {dv} | {cc} | {mp} | {o['source']} |")
    lines += ['', 'Plots: `docs/validation/*.png`. The regression gate (`--check`) compares a run with '
              '`data/validation/baseline.json`, not with data, so physics changes that move the model must update the baseline.']
    open(os.path.join(OUT, 'README.md'), 'w').write('\n'.join(lines) + '\n')


def plots(ref, results):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    R = {r['id']: r['model'] for r in results}
    groups = [('dndeta', [o for o in ref['observables'] if o['kind'] in ('dndeta_abs', 'dndeta')], 'η', 'dN_ch/dη'),
              ('meanpt', [o for o in ref['observables'] if o['kind'] == 'meanpt_vs_nch'], 'N_ch (|η| < 2.5)', '⟨p⊥⟩ (GeV)'),
              ('pt', [o for o in ref['observables'] if o['kind'] == 'pt_shape'], 'p⊥ (GeV)', 'shape (unit area)')]
    for name, obs, xl, yl in groups:
        if not obs:
            continue
        fig, axs = plt.subplots(1, len(obs), figsize=(4.2 * len(obs), 3.6), dpi=110, squeeze=False)
        for ax, o in zip(axs[0], obs):
            m = R[o['id']]
            ed = o['edges']
            xs = [0.5 * (ed[b] + ed[b + 1]) for b in range(len(ed) - 1)]
            dv, de = (data_shape(o) if o['kind'] == 'pt_shape' else (o['values'], o['errors']))
            ax.errorbar(xs, dv, yerr=de, fmt='o', color='k', ms=3, label='data')
            if m.get('values'):
                pts = [(x, v, e) for x, v, e in zip(xs, m['values'], m['errors']) if v is not None]
                ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] or 0 for p in pts], fmt='s-', color='#2a7fd4', ms=3, label='HEPmation')
            if o['kind'] == 'pt_shape':
                ax.set_yscale('log')
            ax.set_title(f"{o['id']} ({o['rs']:g} GeV)", fontsize=9)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.legend(fontsize=8)
            ax.set_ylim(bottom=0 if o['kind'] != 'pt_shape' else None)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, f'{name}.png'))
        plt.close(fig)
    sc = [o for o in ref['observables'] if o['kind'] == 'mean_nch' and o['beams'] != 'ee']
    if sc:
        fig, ax = plt.subplots(figsize=(5, 3.6), dpi=110)
        ax.errorbar([o['rs'] for o in sc], [o['value'] for o in sc], yerr=[o['error'] for o in sc], fmt='o', color='k', label='data (UA5 NSD)')
        ms = [(o['rs'], R[o['id']]) for o in sc if 'value' in R[o['id']]]
        ax.errorbar([x for x, _ in ms], [m['value'] for _, m in ms], yerr=[m['error'] for _, m in ms], fmt='s-', color='#2a7fd4', label='HEPmation')
        ax.set_xscale('log')
        ax.set_xlabel('√s (GeV)')
        ax.set_ylabel('⟨N_ch⟩, NSD')
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, 'nch.png'))
        plt.close(fig)


if __name__ == '__main__':
    main()
