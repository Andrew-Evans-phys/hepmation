//! What the strong-event code reads besides the particles: the Python
//! engine's parameter array (prm, with its species tables and gluon bonds in
//! the tail) and the constants of kernels.py, handed over by name so nothing
//! is copied by hand.

use hepmation_core::species::Lookup;
use std::collections::HashMap;

/// Constants and prm offsets of kernels.py, by name.
#[derive(Clone, Debug, Default)]
pub struct Consts(pub HashMap<String, f64>);

impl Consts {
    pub fn get(&self, k: &str) -> f64 {
        *self.0.get(k).unwrap_or_else(|| panic!("kernels constant {k} not handed over"))
    }
    pub fn idx(&self, k: &str) -> usize {
        self.get(k) as usize
    }
}

/// Everything constant during one call.
pub struct Env<'a> {
    pub prm: &'a [f64],
    pub k: &'a Fixed,
    pub lk: &'a Lookup,
}

/// The constants the code needs, resolved once.
#[derive(Clone, Debug, Default)]
pub struct Fixed {
    // prm indices
    pub pw: usize,
    pub ph: usize,
    pub pd: usize,
    pub rc: usize,
    pub r0: usize,
    pub core: usize,
    pub pauli: usize,
    pub rpauli: usize,
    pub alphas: usize,
    pub sigmas: usize,
    pub temp: usize,
    pub fliprate: usize,
    pub flavor: usize,
    pub peg_m: usize,
    pub peg_b: usize,
    pub pgs_m: usize,
    pub pbond_n: usize,
    pub pbond: usize,
    // constants
    pub hbarc: f64,
    pub hbar: f64,
    pub kzp: f64,
    pub eps_q2: f64,
    pub dmin2: f64,
    pub r_hfs: f64,
    pub rc_hf4: f64,
    pub sig_adj: f64,
    pub eps_bond: f64,
    pub c_light: f64,
    pub r_flip: f64,
    pub r_form: f64,
    pub beta_flip: f64,
    pub cvx: [f64; 3],
    pub cvy: [f64; 3],
    pub mes_hf: Vec<f64>,
    pub bar_hf: Vec<f64>,
    pub all: Consts,
    /// the kernels' constant arrays (QF3, LEPTON_Q, ...), as f64
    pub tables: HashMap<String, Vec<f64>>,
}

impl Fixed {
    pub fn new(c: Consts, cvx: [f64; 3], cvy: [f64; 3], mes_hf: Vec<f64>, bar_hf: Vec<f64>) -> Self {
        let rch = c.get("RC_HF");
        Fixed {
            pw: c.idx("PW"),
            ph: c.idx("PH"),
            pd: c.idx("PD"),
            rc: c.idx("RC"),
            r0: c.idx("R0"),
            core: c.idx("CORE"),
            pauli: c.idx("PAULI"),
            rpauli: c.idx("RPAULI"),
            alphas: c.idx("ALPHAS"),
            sigmas: c.idx("SIGMAS"),
            temp: c.idx("TEMP"),
            fliprate: c.idx("FLIPRATE"),
            flavor: c.idx("FLAVOR"),
            peg_m: c.idx("PEG_M"),
            peg_b: c.idx("PEG_B"),
            pgs_m: c.idx("PGS_M"),
            pbond_n: c.idx("PBOND_N"),
            pbond: c.idx("PBOND"),
            hbarc: c.get("HBARC"),
            hbar: c.get("HBAR"),
            kzp: c.get("KZP"),
            eps_q2: c.get("EPS_Q2"),
            dmin2: c.get("DMIN2"),
            r_hfs: c.get("R_HFS"),
            rc_hf4: (rch * rch) * (rch * rch),
            sig_adj: c.get("SIG_ADJ"),
            eps_bond: c.get("EPS_BOND"),
            c_light: c.get("C_LIGHT"),
            r_flip: c.get("R_FLIP"),
            r_form: c.get("R_FORM"),
            beta_flip: c.get("BETA_FLIP"),
            cvx,
            cvy,
            mes_hf,
            bar_hf,
            all: c,
            tables: HashMap::new(),
        }
    }
}

impl Fixed {
    /// A constant array of the kernels by name.
    pub fn table(&self, k: &str) -> &[f64] {
        self.tables.get(k).unwrap_or_else(|| panic!("kernels table {k} not handed over"))
    }
}

impl Env<'_> {
    #[inline]
    pub fn p(&self, i: usize) -> f64 {
        self.prm[i]
    }
    pub fn w(&self) -> f64 {
        self.prm[self.k.pw]
    }
    pub fn h(&self) -> f64 {
        self.prm[self.k.ph]
    }
    pub fn d(&self) -> f64 {
        self.prm[self.k.pd]
    }
    /// alpha_s hbar c
    pub fn ac(&self) -> f64 {
        self.prm[self.k.alphas] * self.k.hbarc
    }
    /// zero-point coefficient KZP hbar^2
    pub fn zp(&self) -> f64 {
        self.k.kzp * self.k.hbar * self.k.hbar
    }
    pub fn nbonds(&self) -> usize {
        self.prm[self.k.pbond_n] as usize
    }
    pub fn bond(&self, b: usize) -> (i64, i64) {
        (self.prm[self.k.pbond + 2 * b] as i64, self.prm[self.k.pbond + 2 * b + 1] as i64)
    }
    /// kernels.bond_of: the particle bonded to i, or -1.
    pub fn bond_of(&self, i: i64) -> i64 {
        for b in 0..self.nbonds() {
            let (p, q) = self.bond(b);
            if p == i {
                return q;
            }
            if q == i {
                return p;
            }
        }
        -1
    }
}

/// The particle arrays (length = capacity; n live).
pub struct St<'a> {
    pub n: usize,
    pub x: &'a mut [f64],
    pub y: &'a mut [f64],
    pub z: &'a mut [f64],
    pub vx: &'a mut [f64],
    pub vy: &'a mut [f64],
    pub vz: &'a mut [f64],
    pub c: &'a mut [i64],
    pub a: &'a mut [i64],
    pub fl: &'a mut [i64],
    pub sp: &'a mut [i64],
    pub hg: &'a mut [i64],
    pub uid: &'a mut [i64],
    pub age: &'a mut [f64],
}
