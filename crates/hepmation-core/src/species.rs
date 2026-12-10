//! Species tables (data/species.toml): baryons, mesons, leptons, flavors.
//! The tables are data, loaded and checked at startup, so adding a species is
//! a data edit.

use serde::Deserialize;

pub const SPECIES_TOML: &str = include_str!("../../../data/species.toml");

#[derive(Deserialize, Clone, Debug)]
pub struct Flavors {
    pub names: Vec<String>,
    pub charge3: Vec<i32>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Baryon {
    pub name: String,
    pub quarks: String,
    /// 0 Lambda-like, 1 spin 1/2, 2 spin 3/2 (MODEL.md section 2)
    pub spin_type: u8,
    pub mass_mev: f64,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Meson {
    pub name: String,
    pub quark: String,
    pub antiquark: String,
    /// 0 pseudoscalar, 1 vector
    pub spin: u8,
    pub mass_mev: f64,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Lepton {
    pub name: String,
    pub charge: i32,
    pub l_e: i32,
    pub l_mu: i32,
    pub l_tau: i32,
    pub antiparticle: usize,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Species {
    pub flavors: Flavors,
    #[serde(rename = "baryon")]
    pub baryons: Vec<Baryon>,
    #[serde(rename = "meson")]
    pub mesons: Vec<Meson>,
    #[serde(rename = "lepton")]
    pub leptons: Vec<Lepton>,
}

impl Species {
    /// The built-in tables.
    pub fn builtin() -> Self {
        Self::parse(SPECIES_TOML).expect("built-in species table")
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let s: Species = toml::from_str(text).map_err(|e| e.to_string())?;
        s.check()?;
        Ok(s)
    }

    pub fn flavor(&self, c: char) -> Option<usize> {
        self.flavors.names.iter().position(|n| n.starts_with(c))
    }

    /// Consistency checks run at load.
    pub fn check(&self) -> Result<(), String> {
        if self.flavors.names.len() != self.flavors.charge3.len() {
            return Err("flavors: names and charges differ in length".into());
        }
        for b in &self.baryons {
            if b.quarks.chars().count() != 3 || b.quarks.chars().any(|c| self.flavor(c).is_none()) {
                return Err(format!("baryon {}: bad quarks {}", b.name, b.quarks));
            }
            if b.spin_type > 2 || !(b.mass_mev > 0.0) {
                return Err(format!("baryon {}: bad spin type or mass", b.name));
            }
        }
        for m in &self.mesons {
            for q in [&m.quark, &m.antiquark] {
                if q.chars().count() != 1 || self.flavor(q.chars().next().unwrap()).is_none() {
                    return Err(format!("meson {}: bad quark {}", m.name, q));
                }
            }
            if m.spin > 1 || !(m.mass_mev > 0.0) {
                return Err(format!("meson {}: bad spin or mass", m.name));
            }
        }
        for (k, l) in self.leptons.iter().enumerate() {
            let a = self.leptons.get(l.antiparticle).ok_or(format!("lepton {}: no antiparticle", l.name))?;
            if a.antiparticle != k || a.charge != -l.charge || a.l_e != -l.l_e {
                return Err(format!("lepton {}: antiparticle does not mirror it", l.name));
            }
        }
        Ok(())
    }

    /// Charge x 3 of a baryon (sum of its quarks').
    pub fn baryon_charge3(&self, b: &Baryon) -> i32 {
        b.quarks.chars().map(|c| self.flavors.charge3[self.flavor(c).unwrap()]).sum()
    }

    /// Charge x 3 of a meson.
    pub fn meson_charge3(&self, m: &Meson) -> i32 {
        let q = self.flavors.charge3[self.flavor(m.quark.chars().next().unwrap()).unwrap()];
        let a = self.flavors.charge3[self.flavor(m.antiquark.chars().next().unwrap()).unwrap()];
        q - a
    }

    pub fn baryon(&self, name: &str) -> Option<&Baryon> {
        self.baryons.iter().find(|b| b.name == name)
    }

    pub fn meson(&self, name: &str) -> Option<&Meson> {
        self.mesons.iter().find(|m| m.name == name)
    }
}

/// Species lookup by quark content, as the Python engine's species_id: built
/// once from the tables.
#[derive(Clone, Debug)]
pub struct Lookup {
    nfl: usize,
    /// baryon index by (flavor code = sum of 4^flavor, spin type)
    bar_id: Vec<[i32; 3]>,
    /// meson index by (quark flavor, antiquark flavor, vector)
    mes_id: Vec<i32>,
    /// masses in MeV
    pub bar_m: Vec<f64>,
    pub mes_m: Vec<f64>,
}

/// Spin type of three quarks: 2 if all spins are aligned; for three different
/// flavors 0 if the two lighter quarks' spins are opposite, else 1; else 1.
pub fn baryon_type(f0: i64, f1: i64, f2: i64, s0: i64, s1: i64, s2: i64) -> usize {
    if s0 == s1 && s1 == s2 {
        return 2;
    }
    if f0 != f1 && f1 != f2 && f0 != f2 {
        let opp = if f0 > f1 && f0 > f2 {
            s1 != s2
        } else if f1 > f0 && f1 > f2 {
            s0 != s2
        } else {
            s0 != s1
        };
        return if opp { 0 } else { 1 };
    }
    1
}

impl Lookup {
    pub fn new(s: &Species) -> Self {
        let nfl = s.flavors.names.len();
        let mut bar_id = vec![[-1i32; 3]; 1 << (2 * nfl)];
        let mut bar_m = Vec::new();
        for (k, b) in s.baryons.iter().enumerate() {
            let fls: Vec<usize> = b.quarks.chars().map(|c| s.flavor(c).unwrap()).collect();
            let code: usize = fls.iter().map(|&f| 1usize << (2 * f)).sum();
            let mut d = fls.clone();
            d.sort();
            d.dedup();
            let t = b.spin_type as usize;
            let types: Vec<usize> = match d.len() {
                1 => vec![0, 1, 2],
                3 => vec![t],
                _ => if t == 1 { vec![0, 1] } else { vec![2] },
            };
            for tt in types {
                bar_id[code][tt] = k as i32;
            }
            bar_m.push(b.mass_mev);
        }
        let mut mes_id = vec![-1i32; nfl * nfl * 2];
        let mut mes_m = Vec::new();
        for (k, m) in s.mesons.iter().enumerate() {
            let q = s.flavor(m.quark.chars().next().unwrap()).unwrap();
            let qb = s.flavor(m.antiquark.chars().next().unwrap()).unwrap();
            mes_id[(q * nfl + qb) * 2 + m.spin as usize] = k as i32;
            mes_m.push(m.mass_mev);
        }
        // d d-bar shares u u-bar's pi0 / rho0
        let (u, d) = (s.flavor('u').unwrap(), s.flavor('d').unwrap());
        for v in 0..2 {
            mes_id[(d * nfl + d) * 2 + v] = mes_id[(u * nfl + u) * 2 + v];
        }
        Lookup { nfl, bar_id, mes_id, bar_m, mes_m }
    }

    /// Baryon species by flavor code (sum of 4^flavor) and spin type (-1 if none).
    pub fn baryon_code(&self, code: usize, t: usize) -> i32 {
        self.bar_id[code][t]
    }

    /// Meson species of quark flavor q, antiquark flavor qb, spins aligned or not.
    pub fn meson(&self, q: i64, qb: i64, aligned: bool) -> i32 {
        self.mes_id[((q as usize) * self.nfl + qb as usize) * 2 + aligned as usize]
    }

    /// Baryon species of three quark flavors and spins.
    pub fn baryon(&self, f: [i64; 3], s: [i64; 3]) -> i32 {
        let code: usize = f.iter().map(|&x| 1usize << (2 * x)).sum();
        self.bar_id[code][baryon_type(f[0], f[1], f[2], s[0], s[1], s[2])]
    }

    /// Species of the hadron made of members m (m[2] < 0 for a meson): an
    /// index into the baryon or meson table, as the Python species_id.
    pub fn species_id(&self, m: [i64; 3], a: &[i64], fl: &[i64], sp: &[i64]) -> i32 {
        let g = |i: i64| i as usize;
        if m[2] < 0 {
            let (mut q, mut qb) = (m[0], m[1]);
            if a[g(m[0])] == 1 && a[g(m[1])] == 0 {
                q = m[1];
                qb = m[0];
            }
            return self.meson(fl[g(q)], fl[g(qb)], sp[g(q)] == sp[g(qb)]);
        }
        self.baryon([fl[g(m[0])], fl[g(m[1])], fl[g(m[2])]], [sp[g(m[0])], sp[g(m[1])], sp[g(m[2])]])
    }

    /// PDG mass in E0 of the hadron made of members m.
    pub fn species_mass(&self, m: [i64; 3], a: &[i64], fl: &[i64], sp: &[i64]) -> f64 {
        let k = self.species_id(m, a, fl, sp) as usize;
        if m[2] < 0 {
            self.mes_m[k] / crate::units::E0_MEV
        } else {
            self.bar_m[k] / crate::units::E0_MEV
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_tables() {
        let s = Species::builtin();
        assert_eq!(s.baryons.len(), 75);
        assert_eq!(s.mesons.len(), 48);
        assert_eq!(s.leptons.len(), 12);
        let p = s.baryon("p").unwrap();
        assert_eq!(s.baryon_charge3(p), 3);
        assert!((p.mass_mev - 938.272).abs() < 1e-9);
        assert_eq!(s.baryon_charge3(s.baryon("n").unwrap()), 0);
        assert_eq!(s.meson_charge3(s.meson("π⁺").unwrap()), 3);
        assert_eq!(s.meson_charge3(s.meson("K⁻").unwrap()), -3);
    }

    #[test]
    fn rejects_bad_data() {
        let bad = SPECIES_TOML.replacen("quarks = \"uud\"", "quarks = \"uux\"", 1);
        assert!(Species::parse(&bad).is_err());
    }
}
