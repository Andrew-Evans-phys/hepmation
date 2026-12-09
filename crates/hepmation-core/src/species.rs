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

    fn flavor(&self, c: char) -> Option<usize> {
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
