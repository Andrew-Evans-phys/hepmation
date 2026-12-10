"""Build data/validation/reference.json from Rivet reference files (YODA).

The numbers are the published measurements (HEPData records, CC0), read from the
Rivet reference files of the analyses named below. Fetch the files first, e.g.
  curl -o UA5_1986_I233599.yoda.gz "https://gitlab.com/api/v4/projects/hepcedar%2Frivet/repository/files/analyses%2FpluginSPS%2FUA5_1986_I233599.yoda.gz/raw?ref=main"
then: python tools/validate/extract_ref.py <dir with .yoda files> data/validation/reference.json
"""
import json, math, os, sys


def read_yoda(path):
    out, cur = {}, None
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('BEGIN'):
            cur = {'path': line.split()[-1], 'edges': None, 'rows': []}
        elif line.startswith('END'):
            out[cur['path'].split('/')[-1]] = cur
            cur = None
        elif cur is not None:
            if line.startswith('Edges'):
                cur['edges'] = json.loads(line.split(':', 1)[1].replace("'", '"'))
            elif line and not line[0].isalpha() and not line.startswith('#') and not line.startswith('---'):
                t = line.split()
                if t[0] == 'nan':
                    continue
                v = float(t[0])
                errs = [abs(float(x)) for x in t[1:] if x != '---']
                # total error: quadrature of (dn, up) pairs, symmetrized
                e2 = 0.0
                for k in range(0, len(errs), 2):
                    e2 += (0.5 * (errs[k] + errs[k + 1])) ** 2
                cur['rows'].append((v, math.sqrt(e2)))
    return out


def hist(y, key):
    h = y[key]
    ed = [float(e) for e in h['edges']]
    return {'edges': ed, 'values': [r[0] for r in h['rows']], 'errors': [r[1] for r in h['rows']]}


def scalar(y, key):
    r = y[key]['rows'][0]
    return {'value': r[0], 'error': r[1]}


def main(d, out):
    Y = lambda n: read_yoda(os.path.join(d, n + '.yoda'))
    ua5_82, ua5_86, ua5_87, ua5_89 = Y('UA5_1982_I176647'), Y('UA5_1986_I233599'), Y('UA5_1987_I244829'), Y('UA5_1989_I267179')
    ua1, cdf, alice = Y('UA1_1990_I280412'), Y('CDF_1990_I283352'), Y('ALICE_2010_I852264')
    obs = []
    def add(id_, beams, rs, kind, trig, src, **kw):
        obs.append(dict(id=id_, beams=beams, rs=rs, kind=kind, trigger=trig, source=src, **kw))
    s82 = 'UA5, Phys. Lett. B 112 (1982) 183 (Inspire 176647; Rivet UA5_1982_I176647)'
    s86 = 'UA5, Z. Phys. C 33 (1986) 1 (Inspire 233599; Rivet UA5_1986_I233599)'
    s87 = 'UA5, Phys. Rept. 154 (1987) 247 (Inspire 244829; Rivet UA5_1987_I244829)'
    s89 = 'UA5, Z. Phys. C 43 (1989) 357 (Inspire 267179; Rivet UA5_1989_I267179)'
    s1 = 'UA1, Nucl. Phys. B 353 (1990) 261 (Inspire 280412; Rivet UA1_1990_I280412)'
    sc = 'CDF, Phys. Rev. D 41 (1990) 2330 (Inspire 283352; Rivet CDF_1990_I283352)'
    sa = 'ALICE, Eur. Phys. J. C 68 (2010) 345, arXiv:1004.3514 (Inspire 852264; Rivet ALICE_2010_I852264)'
    add('ua5_53_dndeta', 'pp', 53, 'dndeta_abs', 'ua5_nsd', s82, eta_max=5.0, **hist(ua5_82, 'd03-x01-y01'))
    add('ua5_53_nch', 'pp', 53, 'mean_nch', 'ua5_nsd', s82, eta_max=5.0, **scalar(ua5_82, 'd02-x01-y01'))
    add('ua5_200_dndeta', 'ppbar', 200, 'dndeta_abs', 'ua5_nsd', s86, eta_max=5.0, **hist(ua5_86, 'd01-x01-y01'))
    add('ua5_900_dndeta', 'ppbar', 900, 'dndeta_abs', 'ua5_nsd', s86, eta_max=5.0, **hist(ua5_86, 'd01-x01-y03'))
    add('ua5_200_nch', 'ppbar', 200, 'mean_nch', 'ua5_nsd', s89, eta_max=None, **scalar(ua5_89, 'd11-x01-y01'))
    add('ua5_546_nch', 'ppbar', 546, 'mean_nch', 'ua5_nsd', s87, eta_max=None, **scalar(ua5_87, 'd01-x01-y01'))
    add('ua5_900_nch', 'ppbar', 900, 'mean_nch', 'ua5_nsd', s89, eta_max=None, **scalar(ua5_89, 'd12-x01-y01'))
    add('cdf_630_dndeta', 'ppbar', 630, 'dndeta_abs', 'cdf_mb', sc, eta_max=3.5, **hist(cdf, 'd04-x01-y01'))
    add('alice_900_dndeta', 'pp', 900, 'dndeta', 'alice_inel0', sa, eta_max=1.0, **hist(alice, 'd04-x01-y01'))
    for rs, k in ((63, 'd08-x01-y01'), (200, 'd06-x01-y01'), (900, 'd07-x01-y01')):
        add(f'ua1_{rs}_meanpt_nch', 'ppbar', rs, 'meanpt_vs_nch', 'ua1_mb', s1, eta_max=2.5, **hist(ua1, k))
    for rs, k in ((200, 'd02-x01-y01'), (900, 'd02-x01-y03')):
        add(f'ua1_{rs}_pt', 'ppbar', rs, 'pt_shape', 'ua1_mb', s1, eta_max=2.5, **hist(ua1, k))
    add('pdg_z_nch', 'ee', 91.1876, 'mean_nch', 'hadronic', 'PDG, average charged multiplicity in hadronic Z decay (S044CHG), 20.76 +- 0.16', eta_max=None, value=20.76, error=0.16)
    json.dump({'note': 'Published measurements (HEPData, CC0) as stored in the Rivet reference files named in each source. '
               'Charged particles are those with c*tau > 10 mm (K0S, Lambda undecayed). pp-bar data are compared with pp in the sim.',
               'observables': obs}, open(out, 'w'), indent=1, ensure_ascii=False)
    print(len(obs), 'observables')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
