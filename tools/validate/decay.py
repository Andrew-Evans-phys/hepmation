"""Detector-level final states for the validation harness.

The sim hands hadrons to the detector walls, some of them short-lived (rho, K*,
eta, Delta, D, B, ...). Experiments count the charged particles with
c*tau > 10 mm (pi, K, p, e, mu, Sigma+-, Xi-, Omega-; K0S and Lambda left
undecayed, as in the Rivet convention). This module decays the short-lived ones
with PDG branching fractions, isotropically in the parent's rest frame. Hadrons
missing from the table (heavy flavour) fall back to the engine's mean track count:
that many charged pions from a sequence of isotropic two-body splits.
"""
import math
import random

# name -> (charge, mass MeV)
P = {
    'π⁺': (1, 139.57), 'π⁻': (-1, 139.57), 'π⁰': (0, 134.98), 'γ': (0, 0.0),
    'K⁺': (1, 493.68), 'K⁻': (-1, 493.68), 'K⁰': (0, 497.61), 'K̄⁰': (0, 497.61),
    'p': (1, 938.27), 'p̄': (-1, 938.27), 'n': (0, 939.57), 'n̄': (0, 939.57),
    'Λ': (0, 1115.68), 'Λ̄': (0, 1115.68), 'η': (0, 547.86),
}
CONJ = {'π⁺': 'π⁻', 'π⁻': 'π⁺', 'K⁺': 'K⁻', 'K⁻': 'K⁺', 'K⁰': 'K̄⁰', 'K̄⁰': 'K⁰', 'p': 'p̄', 'p̄': 'p',
        'n': 'n̄', 'n̄': 'n', 'Λ': 'Λ̄', 'Λ̄': 'Λ', 'π⁰': 'π⁰', 'γ': 'γ', 'η': 'η'}

# charged particles an experiment sees as tracks (c*tau > 10 mm)
STABLE_CHARGED = {'π⁺', 'π⁻', 'K⁺', 'K⁻', 'p', 'p̄', 'e⁺', 'e⁻', 'μ⁺', 'μ⁻',
                  'Σ⁺', 'Σ⁻', 'Σ̄⁺', 'Σ̄⁻', 'Ξ⁻', 'Ξ̄⁺', 'Ω⁻', 'Ω̄⁺'}

# PDG branching fractions (main modes, renormalized)
D = {
    'ρ⁰': [(1.0, ['π⁺', 'π⁻'])],
    'ρ⁺': [(1.0, ['π⁺', 'π⁰'])],
    'ρ⁻': [(1.0, ['π⁻', 'π⁰'])],
    'ω': [(0.892, ['π⁺', 'π⁻', 'π⁰']), (0.084, ['π⁰', 'γ']), (0.024, ['π⁺', 'π⁻'])],
    'φ': [(0.491, ['K⁺', 'K⁻']), (0.339, ['K⁰', 'K̄⁰']), (0.154, ['π⁺', 'π⁻', 'π⁰']), (0.016, ['η', 'γ'])],
    'K*⁺': [(2 / 3, ['K⁰', 'π⁺']), (1 / 3, ['K⁺', 'π⁰'])],
    'K*⁻': [(2 / 3, ['K̄⁰', 'π⁻']), (1 / 3, ['K⁻', 'π⁰'])],
    'K*⁰': [(2 / 3, ['K⁺', 'π⁻']), (1 / 3, ['K⁰', 'π⁰'])],
    'K̄*⁰': [(2 / 3, ['K⁻', 'π⁺']), (1 / 3, ['K̄⁰', 'π⁰'])],
    'η': [(0.394, ['γ', 'γ']), (0.327, ['π⁰', 'π⁰', 'π⁰']), (0.229, ['π⁺', 'π⁻', 'π⁰']), (0.05, ['π⁺', 'π⁻', 'γ'])],
    "η′": [(0.425, ['π⁺', 'π⁻', 'η']), (0.289, ['π⁺', 'π⁻', 'γ']), (0.224, ['π⁰', 'π⁰', 'η']), (0.062, ['γ', 'γ'])],
    'Δ⁺⁺': [(1.0, ['p', 'π⁺'])],
    'Δ⁺': [(2 / 3, ['p', 'π⁰']), (1 / 3, ['n', 'π⁺'])],
    'Δ⁰': [(2 / 3, ['n', 'π⁰']), (1 / 3, ['p', 'π⁻'])],
    'Δ⁻': [(1.0, ['n', 'π⁻'])],
    'Σ⁰': [(1.0, ['Λ', 'γ'])],
}
_ANTI = {'Δ̄⁻⁻': 'Δ⁺⁺', 'Δ̄⁻': 'Δ⁺', 'Δ̄⁰': 'Δ⁰', 'Δ̄⁺': 'Δ⁻', 'Σ̄⁰': 'Σ⁰'}
for a, b in _ANTI.items():
    D[a] = [(br, [CONJ[x] for x in ds]) for br, ds in D[b]]


def boost(p4, b):
    """Boost 4-vector p4 = (E, px, py, pz) by velocity b (3-vector)."""
    b2 = b[0] ** 2 + b[1] ** 2 + b[2] ** 2
    if b2 < 1e-18:
        return p4
    g = 1.0 / math.sqrt(max(1e-18, 1.0 - b2))
    bp = b[0] * p4[1] + b[1] * p4[2] + b[2] * p4[3]
    f = (g - 1.0) * bp / b2 + g * p4[0]
    return (g * (p4[0] + bp), p4[1] + f * b[0], p4[2] + f * b[1], p4[3] + f * b[2])


def iso(rng):
    c = 2 * rng.random() - 1
    s = math.sqrt(max(0.0, 1 - c * c))
    ph = 2 * math.pi * rng.random()
    return (s * math.cos(ph), s * math.sin(ph), c)


def two_body(p4, M, m1, m2, rng):
    """Isotropic two-body decay of p4 (mass M) in its rest frame."""
    if M <= m1 + m2:
        M = m1 + m2 + 1e-6
    ps = math.sqrt(max(0.0, (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2))) / (2 * M)
    n = iso(rng)
    b = (p4[1] / p4[0], p4[2] / p4[0], p4[3] / p4[0])
    a = boost((math.hypot(ps, m1), ps * n[0], ps * n[1], ps * n[2]), b)
    c = boost((math.hypot(ps, m2), -ps * n[0], -ps * n[1], -ps * n[2]), b)
    return a, c


def n_body(p4, M, masses, rng):
    """Sequential isotropic two-body splits (not exact phase space)."""
    out = []
    cur, cm = p4, M
    for k, m in enumerate(masses[:-1]):
        rest = sum(masses[k + 1:])
        avail = cm - m - rest
        if avail <= 0:
            avail = 1e-6
        mr = rest + avail * rng.random() if k < len(masses) - 2 else masses[-1]
        a, cur = two_body(cur, cm, m, mr, rng)
        out.append(a)
        cm = mr
    out.append(cur)
    return out


# LEP convention: charged multiplicities include the products of K0S and Lambda decays
V0 = {
    'K⁰': [(0.5 * 0.692, ['π⁺', 'π⁻']), (0.5 * 0.308 + 0.5, [])],
    'K̄⁰': [(0.5 * 0.692, ['π⁺', 'π⁻']), (0.5 * 0.308 + 0.5, [])],
    'Λ': [(0.639, ['p', 'π⁻']), (0.361, [])],
    'Λ̄': [(0.639, ['p̄', 'π⁺']), (0.361, [])],
}


def final_charged(name, q3, tracks, p4, m, rng, v0=False):
    """[(charge, E, px, py, pz)] of the charged particles a detector sees.
    v0: also decay K0S and Lambda (the LEP convention)."""
    if v0 and name in V0:
        r = rng.random()
        for br, ds in V0[name]:
            r -= br
            if r <= 0:
                break
        if not ds:
            return []
        out = []
        for nm, k in zip(ds, two_body(p4, m, P[ds[0]][1], P[ds[1]][1], rng)):
            out.append((P[nm][0], *k))
        return out
    if name in STABLE_CHARGED:
        return [(1 if q3 > 0 else -1, *p4[:4])]
    if name in D:
        r = rng.random()
        for br, ds in D[name]:
            r -= br
            if r <= 0:
                break
        masses = [P[x][1] for x in ds]
        kids = n_body(p4, m, masses, rng) if len(ds) > 2 else list(two_body(p4, m, masses[0], masses[1], rng))
        out = []
        for nm, k in zip(ds, kids):
            out += final_charged(nm, 3 * P[nm][0], 0.0, k, P[nm][1], rng, v0)
        return out
    if name in P:  # stable neutral or a neutral the detector does not track
        return []
    # fallback (D, B, tau, rare baryons): the engine's mean charged count as pions
    n = int(tracks) + (1 if rng.random() < tracks - int(tracks) else 0)
    if n == 0:
        return []
    masses = [139.57] * n + [max(0.0, m - 139.57 * n) * 0.5]
    if sum(masses) >= m:
        masses[-1] = max(0.0, m - 139.57 * n - 1.0)
        if masses[-1] <= 0:
            masses = [139.57] * n
    kids = n_body(p4, m, masses, rng) if len(masses) > 1 else [p4]
    qs = [(-1) ** i for i in range(n)]
    return [(qs[i], *kids[i]) for i in range(n)]
