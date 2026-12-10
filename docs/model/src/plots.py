import os, json, math, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erfc
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
d = json.load(open(os.path.join(ROOT, 'crates/hepmation-engine/data/consts.json')))
K = d['consts']; T = d['tables']; P = d['default_p']
P = dict(P); P.update(d['preset_base'])
E0 = K['E0_MEV']; HB = K['HBAR']; HBC = K['HBARC']
OUT = os.path.join(ROOT, 'docs/model/')
plt.rcParams.update({'figure.facecolor': 'white', 'axes.grid': True, 'grid.alpha': 0.3, 'font.size': 11})

# ---------- meson internal potential ----------
sig = P['sigmaS']; ac = P['alphaS'] * HBC; zp = K['KZP'] * HB * HB
eps2 = K['EPS_Q2']; dmin2 = K['DMIN2']; R = K['R_HFS']; rc4 = K['RC_HF'] ** 4
def g(r2): return np.exp(-np.sqrt(r2 * r2 + rc4) / R ** 2)
d_ = np.linspace(0.5, 30, 600)  # sim units (0.1 fm)
parts = {'string σr': sig * d_, 'Coulomb −(4/3)αs ħc/r': -4 / 3 * ac / np.sqrt(d_ ** 2 + eps2),
         'zero point': zp / (d_ ** 2 + dmin2)}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for nm, c in parts.items():
    ax[0].plot(d_ / 10, c * E0, label=nm)
for nm, hf, col in (('hyperfine, π', T['MES_HF'][0], 'C3'), ('hyperfine, ρ', T['MES_HF'][3], 'C4')):
    ax[0].plot(d_ / 10, hf * g(d_ ** 2) * E0, label=nm, color=col, ls='--')
ax[0].set_xlabel('q–q̄ distance r (fm)'); ax[0].set_ylabel('MeV'); ax[0].set_ylim(-1500, 2500)
ax[0].set_title('Terms of a meson\'s internal energy'); ax[0].legend(fontsize=9)
base = sum(parts.values())
for nm, hf, col in (('π (spins opposite)', T['MES_HF'][0], 'C3'), ('ρ (spins aligned)', T['MES_HF'][3], 'C4')):
    V = (base + hf * g(d_ ** 2)) * E0
    i = np.argmin(V)
    ax[1].plot(d_ / 10, V - V[i], color=col, label=f'{nm}: minimum at {d_[i]/10:.2f} fm')
    ax[1].plot([d_[i] / 10], [0], 'o', color=col)
ax[1].axvline(P['rBreak'] / 10, color='gray', ls=':', label='rBreak 1.4 fm (string may break)')
ax[1].set_ylim(-50, 1500); ax[1].set_xlabel('q–q̄ distance r (fm)'); ax[1].set_ylabel('V(r) − V_min (MeV)')
ax[1].set_title('Total, relative to each ground state'); ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT + 'meson_potential.png', dpi=110); plt.close(fig)

# ---------- NN potential ----------
W = K['W_MS']
def yf(r, lam):
    r = np.maximum(r, 0.05); a = W / lam; s2 = math.sqrt(2)
    em = np.exp(-r / lam) * erfc((a - r / W) / s2); ep = np.exp(r / lam) * erfc((a + r / W) / s2)
    return np.exp(0.5 * a * a) * (em - ep) / (2 * r)
def dyf(r, lam, h=1e-4): return (yf(r + h, lam) - yf(r - h, lam)) / (2 * h)
r = np.linspace(0.2, 40, 800)
rs = K['R_SOC']
def so(r):
    rr = np.maximum(r, rs)
    vs = -HBC * K['G_SIG'] * yf(rr, K['LAM_SIG']); vw = HBC * K['G_OME'] * yf(rr, K['LAM_OME'])
    dv = -HBC * K['G_SIG'] * dyf(rs, K['LAM_SIG']) + HBC * K['G_OME'] * dyf(rs, K['LAM_OME'])
    return vs + vw + np.where(r < rs, dv * (r - rs), 0.0), vs, vw
vpi = -P['gPi'] * yf(r, K['LAM_PI'])
vso, vs, vw = so(r)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(r / 10, vpi * E0, label='one-pion exchange (p n, spins parallel)')
ax[0].plot(r / 10, vs * E0, label='σ exchange (550 MeV)')
ax[0].plot(r / 10, vw * E0, label='ω exchange (783 MeV)')
ax[0].plot(r / 10, vso * E0, 'k--', label='σ + ω (with linear core inside 0.73 fm)')
ax[0].set_ylim(-600, 900); ax[0].set_xlabel('distance between nucleon centers (fm)'); ax[0].set_ylabel('MeV')
ax[0].set_title('Meson-exchange pieces (folded Yukawas)'); ax[0].legend(fontsize=8.5)
for c, lab in ((1.0, 'p n, spins parallel (deuteron channel)'), (K['CH_S'], 'every other N N pair (×0.7 pion)')):
    ax[1].plot(r / 10, (c * vpi + vso) * E0, label=lab)
ax[1].plot(r / 10, vpi * E0, ':', color='gray', label='N N̄: pion only, no core')
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_ylim(-40, 120); ax[1].set_xlim(0, 4)
ax[1].set_xlabel('distance between nucleon centers (fm)'); ax[1].set_ylabel('MeV')
ax[1].set_title('Pair potential (before Pauli, zero-point, 3-body terms)'); ax[1].legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + 'nn_potential.png', dpi=110); plt.close(fig)

# ---------- Debye-screened loose string ----------
gco = math.sqrt(4 * math.pi * P['alphaS'])
dd = np.linspace(0, 4, 400)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(dd, 900 * dd, 'k--', label='unscreened, σ r (T = 0, no loose color nearby)')
for Tm in (50, 100, 155, 250):
    mD = gco * Tm * math.sqrt(1 + 2 / 6)
    lam = 197.327 / mD
    ax.plot(dd, 900 * lam * (1 - np.exp(-dd / lam)), label=f'T = {Tm} MeV: λ = {lam:.2f} fm')
ax.set_ylim(0, 2000); ax.set_xlabel('distance between color clusters (fm)'); ax.set_ylabel('U (MeV)')
ax.set_title('String on loose color: U = σλ(1 − e^(−r/λ))'); ax.legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + 'debye_string.png', dpi=110); plt.close(fig)

# ---------- hyperfine splittings ----------
labels = ['ρ−π', 'Δ−N', 'Σ⁰−Λ', 'Σ*−Σ', 'B*−B', 'φ−η(ss̄)', 'Ds*−Ds', 'J/ψ−ηc', 'Υ−ηb']
model = [636, 304, 75, 198, 41, 270, 85, 27, 3]
real = [636, 294, 77, 193, 45, 472, 144, 113, 62]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(x - 0.2, model, 0.4, label='model'); ax.bar(x + 0.2, real, 0.4, label='PDG')
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('MeV')
ax.set_title('Spin splittings: ρ−π and Δ−N are fitted, the rest predicted'); ax.legend()
fig.tight_layout(); fig.savefig(OUT + 'hyperfine.png', dpi=110); plt.close(fig)

# ---------- multiplicity ----------
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot([10, 30, 91.2, 250], [6.6, 10.5, 16.5, 16], 'o-', color='C0', label='e⁺e⁻, model')
ax.plot([10, 30, 91.2, 250], [8, 13, 21, 28], 's--', color='C0', mfc='none', label='e⁺e⁻, data')
ax.plot([18.8, 62, 200, 500, 1000], [6.9, 10.6, 15.5, 18.1, 18.1], 'o-', color='C1', label='pp, model')
ax.plot([20, 62, 200, 546, 900], [7.7, 12.5, 21, 29, 35], 's--', color='C1', mfc='none', label='pp, data (ISR, UA5 NSD)')
ax.set_xscale('log'); ax.set_xlabel('√s (GeV)'); ax.set_ylabel('mean charged multiplicity')
ax.set_title('Charged tracks per event (after decays)'); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT + 'multiplicity.png', dpi=110); plt.close(fig)

# ---------- weak lifetimes ----------
names = ['π±', 'K±', 'n', 'Λ', 'Σ⁺', 'Σ⁻', 'Ξ⁻', 'Ξ⁰', 'Ω⁻', 'D⁰', 'D⁺', 'Ds⁺', 'Λc⁺']
mod = [2.66e-8, 1.16e-8, 692, 2.36e-10, 2.02e-10, 1.30e-10, 0.93e-10, 1.93e-10, 1.0e-11, 7.8e-13, 9.1e-13, 6.9e-13, 2.7e-13]
rea = [2.60e-8, 1.24e-8, 879, 2.63e-10, 0.80e-10, 1.48e-10, 1.64e-10, 2.90e-10, 8.2e-11, 4.1e-13, 10.4e-13, 5.0e-13, 2.0e-13]
fig, ax = plt.subplots(figsize=(5.6, 5))
ax.loglog(rea, mod, 'o')
for n_, a, b in zip(names, rea, mod): ax.annotate(n_, (a, b), textcoords='offset points', xytext=(5, -3), fontsize=9)
lim = [1e-13, 3e3]; ax.plot(lim, lim, 'k:', lw=0.8)
ax.set_xlabel('measured lifetime (s)'); ax.set_ylabel('model lifetime (s), before compression')
ax.set_title('Weak lifetimes from W-vertex rates')
fig.tight_layout(); fig.savefig(OUT + 'weak_lifetimes.png', dpi=110); plt.close(fig)

# ---------- weak rate compression ----------
G = np.logspace(-30, -11, 200)  # width / GeV
Gn = 6.582e-25 / 879
rate = P['weakN'] * (G / Gn) ** P['weakExp']  # per sim time unit (0.4 fm/c)
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(6.582e-25 / G, 0.4 / rate, label=f'sim: weakN·(Γ/Γn)^{P["weakExp"]}')
for nm_, tau in (('n', 879), ('π±', 2.6e-8), ('Λ', 2.6e-10), ('D⁰', 4.1e-13)):
    gg = 6.582e-25 / tau; rr = P['weakN'] * (gg / Gn) ** P['weakExp']
    ax.plot(tau, 0.4 / rr, 'o'); ax.annotate(nm_, (tau, 0.4 / rr), textcoords='offset points', xytext=(5, 4))
ax.set_xlabel('real lifetime (s)'); ax.set_ylabel('lifetime in the sim (fm/c)')
ax.set_title('Weak lifetimes are compressed, order kept'); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT + 'weak_compression.png', dpi=110); plt.close(fig)
print('ok')
