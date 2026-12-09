//! Sim units (MODEL.md section 1). The engine computes in these; conversions
//! to MeV, fm and seconds happen only at the edges (UI, API, tests).
//!
//! Length 1 = 0.1 fm. Speed of light = 4 per time unit. Quark (constituent)
//! mass 1 = 330 MeV, so the energy unit E0 = 330 MeV / c^2 = 20.6 MeV.

/// One length unit in fm.
pub const L0_FM: f64 = 0.1;
/// Speed of light in length units per time unit.
pub const C_LIGHT: f64 = 4.0;
/// Constituent quark mass in MeV (the unit of mass).
pub const MQ_MEV: f64 = 330.0;
/// Energy unit E0 in MeV.
pub const E0_MEV: f64 = MQ_MEV / (C_LIGHT * C_LIGHT);
/// Momentum unit in MeV/c (mass 1 times speed 1).
pub const P0_MEV: f64 = MQ_MEV / C_LIGHT;
/// Quark rest energy in E0 (m = 1).
pub const MQ_E0: f64 = C_LIGHT * C_LIGHT;
/// hbar c in E0 times length units.
pub const HBARC: f64 = 197.327 / (E0_MEV * L0_FM);
/// hbar in sim units.
pub const HBAR: f64 = HBARC / C_LIGHT;
/// alpha hbar c in E0 times length units.
pub const AEM_HBARC: f64 = 1.43996 / (E0_MEV * L0_FM);
/// One time unit in fm/c.
pub const T0_FMC: f64 = L0_FM * C_LIGHT;

/// MeV to E0.
#[inline]
pub fn mev_to_e0(mev: f64) -> f64 {
    mev / E0_MEV
}

/// E0 to MeV.
#[inline]
pub fn e0_to_mev(e: f64) -> f64 {
    e * E0_MEV
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_of_model_md() {
        assert!((E0_MEV - 20.625).abs() < 1e-12);
        assert!((P0_MEV - 82.5).abs() < 1e-12);
        assert!((HBARC - 95.67).abs() < 0.01);
        assert!((HBAR - 23.92).abs() < 0.01);
        assert!((T0_FMC - 0.4).abs() < 1e-12);
    }
}
