//! The collider's resonance picker: every resonance and hadron the engine
//! knows (the meson levels of weak::levels, every species of the tables, the
//! electroweak bosons), grouped by how collisions make it (straight from the
//! beams, in the decays of those, by hadronization, or not at all: then only
//! "Make at rest" gives it), then by family, and searchable. Each can be made
//! at rest at the vertex (and repeated), and the ones e⁺e⁻ (or μ⁺μ⁻) beams
//! make directly can be sat on: √s set to the mass.
//!
//! The grouping follows the engine's tables and was checked against a survey
//! of about 8,000 collider events (examples/produced.rs, Dec 2026).

use eframe::egui::{self, RichText};
use hepmation_engine::Engine;
use hepmation_physics::collider::beams::BEAMS;
use hepmation_physics::collider::col::species;
use hepmation_physics::weak::levels::{Dk, Level, LEVELS};

/// How an entry is made at rest.
#[derive(Clone, Debug, PartialEq)]
enum Rest {
    Level(&'static str),
    Species(String),
}

/// How collisions make an entry.
#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    /// e⁺e⁻ (μ⁺μ⁻) beams make it directly on its peak
    Beam,
    /// in the decays of a beam resonance
    Decay,
    /// by string breaking (hadronization) in ordinary events
    Hadron,
    /// collisions do not make it: only "Make at rest"
    Rest,
}

const HOWS: [(How, &str, &str); 4] = [
    (How::Beam, "Beam peaks", "Made straight from the beams: sit √s on the peak and fire"),
    (How::Decay, "From the decays of beam peaks", "Fire at the parent's peak: they appear in its decays"),
    (How::Hadron, "From hadronization", "Made when strings break, in ordinary e⁺e⁻ and pp events"),
    (How::Rest, "Only made at rest", "Collisions in the sim do not make these: use Make at rest"),
];

#[derive(Clone, Debug)]
struct Entry {
    how: How,
    /// where collisions make it (one line)
    origin: String,
    name: String,
    family: &'static str,
    /// MeV
    mass: f64,
    /// quark content, J^PC, width ...
    info: String,
    /// decays (levels)
    decays: Vec<String>,
    rest: Option<Rest>,
    /// e⁺e⁻ √s (GeV) that sits on it
    ee: Option<f64>,
    /// μ⁺μ⁻ √s (GeV), custom beams (s-channel H)
    mumu: Option<f64>,
    /// lowercase text the search matches
    key: String,
}

const FAMILIES: [&str; 11] = [
    "Electroweak", "Light unflavored", "Strange mesons", "Charm mesons", "Charmonium (c c̄)", "Bottom mesons",
    "Bottomonium (b b̄)", "Light baryons", "Charm baryons", "Bottom baryons", "Doubly and triply heavy baryons",
];

/// Latin spellings so "psi", "upsilon", "chi_c1", "lambda" find the Greek names.
fn latin(s: &str) -> String {
    let mut o = String::new();
    for ch in s.chars() {
        let r = match ch {
            'α' => "alpha", 'β' => "beta", 'γ' => "gamma", 'Δ' => "delta", 'η' => "eta", 'Λ' => "lambda",
            'μ' => "mu", 'ν' => "nu", 'Ξ' => "xi", 'π' => "pi", 'ρ' => "rho", 'Σ' => "sigma", 'τ' => "tau",
            'Υ' => "upsilon", 'φ' => "phi", 'χ' => "chi", 'ψ' => "psi", 'Ω' => "omega", 'ω' => "omega",
            '⁺' => "+", '⁻' => "-", '−' => "-", '⁰' => "0", '′' => "'", '₀' => "0", '₁' => "1", '₂' => "2",
            '\u{304}' => "bar", '_' => "",
            c => {
                o.extend(c.to_lowercase());
                continue;
            }
        };
        o.push_str(r);
    }
    o
}

/// `t` occurs in `key` at the start of a word (so "psi" does not find "upsilon").
fn word_match(key: &str, t: &str) -> bool {
    key.match_indices(t).any(|(i, _)| key[..i].chars().next_back().is_none_or(|c| !c.is_alphabetic()))
}

fn sign(v: i64) -> &'static str {
    if v > 0 { "+" } else { "−" }
}

fn dk_text(d: &Dk) -> String {
    match d {
        Dk::Ll(0) => "e⁺e⁻".into(),
        Dk::Ll(4) => "μ⁺μ⁻".into(),
        Dk::Ll(_) => "τ⁺τ⁻".into(),
        Dk::Tr(t, ng, hs) => {
            let mut s = t.to_string();
            for _ in 0..*ng {
                s += " γ";
            }
            for h in hs.iter() {
                s += &format!(" {h}");
            }
            s
        }
        Dk::Gg => "g g (gluon loop)".into(),
        Dk::Ggg => "g g g (gluon loop)".into(),
        Dk::GamGg => "γ g g (gluon loop)".into(),
        Dk::Gstar => "γ* → q q̄".into(),
        Dk::Qqg => "q q̄ g (light string)".into(),
        Dk::GamGam => "γ γ".into(),
        Dk::Strong(l) => format!("two hadrons by string breaking (ℓ = {l})"),
    }
}

/// Where collisions make level lv: on its e⁺e⁻ peak, in the transitions of a
/// level that is (followed down the decay table), or not at all.
fn level_origin(lv: &Level) -> (How, String) {
    if lv.gee > 0.0 {
        return (How::Beam, format!("e⁺e⁻ at √s = {}", fmt_gev(lv.m / 1000.0)));
    }
    // parents: beam levels whose decay chains reach lv
    let mut parents: Vec<&str> = Vec::new();
    for top in LEVELS.iter().filter(|l| l.gee > 0.0) {
        let mut stack = vec![top.name];
        let mut seen: Vec<&str> = Vec::new();
        while let Some(n) = stack.pop() {
            if seen.contains(&n) {
                continue;
            }
            seen.push(n);
            if let Some(l) = LEVELS.iter().find(|l| l.name == n) {
                for (d, _) in l.decays {
                    if let Dk::Tr(t, ..) = d {
                        stack.push(t);
                    }
                }
            }
        }
        if seen[1..].contains(&lv.name) {
            parents.push(top.name);
        }
    }
    if !parents.is_empty() {
        return (How::Decay, format!("Decays of {} (fire at {})", parents.join(", "), if parents.len() > 1 { "their peaks" } else { "its peak" }));
    }
    if lv.ground {
        let q = lv.quarks();
        return (How::Hadron, format!("{q} pairs that end up bound after string breaking"));
    }
    if lv.heavy() {
        return (How::Rest, "No decay in the tables leads here; a heavy pair left near this mass is recognised as it only rarely".into());
    }
    (How::Rest, "Strings break into ground-state hadrons: the sim names a light excited meson only when it is made as one \
                 (real hadronization makes these at the percent level)".into())
}

/// Where hadronization makes a hadron of quark content q.
fn hadron_origin(q: &str, rare: bool) -> String {
    let base = if q.contains('b') {
        "b b̄ events: e⁺e⁻ above 10.6 GeV (Υ(4S), Z), pp jets, W, Z, tt̄"
    } else if q.contains('c') {
        "c c̄ events: e⁺e⁻ above 3.8 GeV, Z, pp jets, W decays"
    } else if q.contains('s') {
        "String breaking (s s̄ pairs) in e⁺e⁻ and pp events"
    } else {
        "String breaking in every e⁺e⁻ and pp event"
    };
    if rare { format!("{base}; rare (under 1 event in 100)") } else { base.into() }
}

fn catalog() -> Vec<Entry> {
    let mut out = Vec::new();
    let ew = |name: &str, m: f64, info: &str, ee: Option<f64>, mumu: Option<f64>| Entry {
        how: How::Beam,
        origin: String::new(),
        name: name.into(),
        family: "Electroweak",
        mass: m * 1000.0,
        info: info.into(),
        decays: vec![],
        rest: None,
        ee,
        mumu,
        key: String::new(),
    };
    out.push(ew("Z", 91.1876, "Γ = 2.50 GeV, e⁺e⁻ → Z", Some(91.1876), None));
    out.push(ew("H", 125.25, "μ⁺μ⁻ → H in the s channel (custom beams)", None, Some(125.25)));
    out.push(ew("W⁺W⁻ (threshold region)", 190.0, "e⁺e⁻ → W⁺W⁻", Some(190.0), None));
    out.push(ew("ZH", 250.0, "e⁺e⁻ → ZH (Higgsstrahlung)", Some(250.0), None));
    out.push(ew("t t̄", 400.0, "e⁺e⁻ → t t̄", Some(400.0), None));
    let mut have: Vec<&str> = Vec::new();
    for lv in LEVELS {
        have.push(lv.name);
        let mut info = format!("{}, J^PC = {}{}{}", lv.quarks(), lv.j, sign(lv.p), sign(lv.c));
        if lv.l > 0 || lv.n > 1 {
            let ll = ["S", "P", "D", "F"][lv.l as usize];
            let sup = ["⁰", "¹", "²", "³"][(2 * lv.s + 1) as usize];
            let sub = ["₀", "₁", "₂", "₃"][lv.j as usize];
            info += &format!(", {}{sup}{ll}{sub}", lv.n);
        }
        if lv.width > 0.0 {
            info += &if lv.width >= 1.0 { format!(", Γ = {} MeV", lv.width) } else { format!(", Γ = {} keV", lv.width * 1e3) };
        }
        let known: f64 = lv.decays.iter().filter(|d| d.1 >= 0.0).map(|d| d.1).sum();
        let decays = lv
            .decays
            .iter()
            .map(|(d, b)| {
                let b = if *b < 0.0 { 1.0 - known } else { *b };
                format!("{:>5.1}%  {}", 100.0 * b, dk_text(d))
            })
            .collect();
        let family = match lv.fl {
            3 => FAMILIES[4],
            4 => FAMILIES[6],
            _ => FAMILIES[1],
        };
        let (how, origin) = level_origin(lv);
        out.push(Entry {
            how,
            origin,
            name: lv.name.into(),
            family,
            mass: lv.m,
            info,
            decays,
            rest: Some(Rest::Level(lv.name)),
            ee: if lv.gee > 0.0 { Some(lv.m / 1000.0) } else { None },
            mumu: None,
            key: String::new(),
        });
    }
    let sp = species();
    let fam_of = |q: &str| {
        if q.contains('b') {
            if q.matches(['c', 'b']).count() >= 2 && q.len() == 3 { 10 } else { 9 }
        } else if q.contains('c') {
            if q.matches('c').count() >= 2 && q.len() == 3 { 10 } else { 8 }
        } else {
            7
        }
    };
    for m in &sp.mesons {
        if have.contains(&m.name.as_str()) || m.name == "π⁰" || m.name == "ρ⁰" {
            continue;
        }
        let q = format!("{}{}", m.quark, m.antiquark);
        let f = if q.contains('b') {
            if q == "bb" { 6 } else { 5 }
        } else if q.contains('c') {
            if q == "cc" { 4 } else { 3 }
        } else if q.contains('s') {
            2
        } else {
            1
        };
        let jp = if m.spin == 1 { "1⁻" } else { "0⁻" };
        let rare = q == "cb" || q == "bc";
        out.push(Entry {
            how: How::Hadron,
            origin: hadron_origin(&q, rare),
            name: m.name.clone(),
            family: FAMILIES[f],
            mass: m.mass_mev,
            info: format!("{} {}\u{304}, J^P = {jp}", m.quark, m.antiquark),
            decays: vec![],
            rest: Some(Rest::Species(m.name.clone())),
            ee: None,
            mumu: None,
            key: String::new(),
        });
    }
    for b in &sp.baryons {
        let jp = if b.spin_type == 2 { "3/2⁺" } else { "1/2⁺" };
        let fam = fam_of(&b.quarks);
        let heavy = b.quarks.contains(['c', 'b']);
        let (how, origin) = if fam == 10 {
            (How::Rest, "Needs two heavy quarks from different pairs in one baryon: about 10⁻⁴ of the B rate in nature, \
                         never seen in the sim's events".to_string())
        } else {
            let rare = heavy && (b.spin_type == 2 || b.quarks.matches('s').count() >= 2);
            (How::Hadron, hadron_origin(&b.quarks, rare))
        };
        out.push(Entry {
            how,
            origin,
            name: b.name.clone(),
            family: FAMILIES[fam_of(&b.quarks)],
            mass: b.mass_mev,
            info: format!("{}, J^P = {jp}", b.quarks),
            decays: vec![],
            rest: Some(Rest::Species(b.name.clone())),
            ee: None,
            mumu: None,
            key: String::new(),
        });
    }
    for e in out.iter_mut() {
        e.key = format!("{} {} {} {}", e.name.to_lowercase(), latin(&e.name), e.family.to_lowercase(), latin(&e.info));
    }
    for e in out.iter_mut().filter(|e| e.family == "Electroweak") {
        e.origin = if e.mumu.is_some() { "μ⁺μ⁻ beams (custom beams) in the s channel".into() } else { "e⁺e⁻ beams".into() };
    }
    out.sort_by(|a, b| {
        let fa = FAMILIES.iter().position(|f| *f == a.family).unwrap_or(99);
        let fb = FAMILIES.iter().position(|f| *f == b.family).unwrap_or(99);
        (fa, a.mass).partial_cmp(&(fb, b.mass)).unwrap()
    });
    out
}

/// The picker's state (kept by the app between frames).
pub struct Picker {
    all: Vec<Entry>,
    query: String,
    sel: Option<usize>,
    anti: bool,
    repeat: bool,
}

impl Default for Picker {
    fn default() -> Self {
        Picker { all: catalog(), query: String::new(), sel: None, anti: false, repeat: false }
    }
}

impl Picker {
    fn make(&self, e: &mut Engine, k: usize) -> bool {
        match &self.all[k].rest {
            Some(Rest::Level(n)) => e.make_level(n),
            Some(Rest::Species(n)) => e.make_species(n, self.anti),
            None => false,
        }
    }

    /// "Repeat": make the selected one again once the box is empty.
    fn tick(&mut self, e: &mut Engine) {
        let Some(k) = self.sel else { return };
        if !self.repeat || self.all[k].rest.is_none() || e.col.busy() {
            return;
        }
        let clear = e.w.n == 0 && e.w.lep.n == 0 && e.w.ph.n == 0;
        if (clear && e.w.t - e.col.last_fire > 4.0) || e.w.t - e.col.last_fire > 160.0 {
            self.make(e, k);
        }
    }

    /// One row of the list.
    fn row(&mut self, ui: &mut egui::Ui, k: usize) {
        let en = &self.all[k];
        let m = if en.mass >= 10000.0 { format!("{:.1} GeV", en.mass / 1000.0) } else { format!("{:.0} MeV", en.mass) };
        let mut lab = format!("{}   {m}", en.name);
        if en.ee.is_some() || en.mumu.is_some() {
            lab += "  ●";
        }
        if en.origin.contains("rare") {
            lab += "  (rare)";
        }
        let tip = en.origin.clone();
        if ui.selectable_label(self.sel == Some(k), lab).on_hover_text(tip).clicked() {
            self.sel = Some(k);
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, e: &mut Engine) {
        self.tick(e);
        ui.label(RichText::new("Resonances and hadrons").strong());
        ui.add(
            egui::TextEdit::singleline(&mut self.query)
                .hint_text("Search: psi, chi_c1, Υ(3S), charm baryons, 1--, f2 …")
                .desired_width(f32::INFINITY),
        );
        let terms: Vec<String> = self.query.split_whitespace().map(|t| latin(t)).collect();
        let hits: Vec<usize> =
            (0..self.all.len()).filter(|&k| terms.iter().all(|t| word_match(&self.all[k].key, t))).collect();
        let searching = !terms.is_empty();
        egui::ScrollArea::vertical().id_salt("res_picker").max_height(380.0).show(ui, |ui| {
            for (how, title, tip) in HOWS {
                let in_how: Vec<usize> = hits.iter().copied().filter(|&k| self.all[k].how == how).collect();
                if in_how.is_empty() {
                    continue;
                }
                egui::CollapsingHeader::new(RichText::new(format!("{title} ({})", in_how.len())).strong())
                    .id_salt(("how", title))
                    .open(if searching { Some(true) } else { None })
                    .default_open(how == How::Beam)
                    .show(ui, |ui| {
                        ui.label(RichText::new(tip).weak().small());
                        for fam in FAMILIES {
                            let ks: Vec<usize> = in_how.iter().copied().filter(|&k| self.all[k].family == fam).collect();
                            if ks.is_empty() {
                                continue;
                            }
                            // short groups are listed flat; long ones fold by family
                            if in_how.len() <= 16 {
                                for k in ks {
                                    self.row(ui, k);
                                }
                                continue;
                            }
                            egui::CollapsingHeader::new(format!("{fam} ({})", ks.len()))
                                .id_salt((title, fam))
                                .open(if searching { Some(true) } else { None })
                                .default_open(false)
                                .show(ui, |ui| {
                                    for k in ks {
                                        self.row(ui, k);
                                    }
                                });
                        }
                    });
            }
        });
        let Some(k) = self.sel else {
            ui.weak("Pick one to make it at rest or sit on it with the beams.");
            return;
        };
        let en = self.all[k].clone();
        ui.separator();
        ui.label(RichText::new(&en.name).strong().size(16.0));
        ui.label(format!("{:.2} MeV · {}", en.mass, en.info));
        let how = HOWS.iter().find(|h| h.0 == en.how).map(|h| h.1).unwrap_or("");
        ui.label(RichText::new(format!("{how}: {}", en.origin)).weak());
        if !en.decays.is_empty() {
            egui::CollapsingHeader::new("Decays in the sim").id_salt("res_decays").show(ui, |ui| {
                for d in &en.decays {
                    ui.monospace(d);
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            if let Some(s) = en.ee {
                if ui.button(format!("e⁺e⁻ at √s = {}", fmt_gev(s))).on_hover_text("Beams on the peak; then Fire or Auto-fire")
                    .clicked()
                {
                    e.w.p.set("colMode", 0.0);
                    e.w.p.set("colE", s);
                }
            }
            if let Some(s) = en.mumu {
                if ui.button(format!("μ⁺μ⁻ at √s = {}", fmt_gev(s))).clicked() {
                    let ix = |lab: &str| BEAMS.iter().position(|b| b.2 == lab).unwrap_or(0) as f64;
                    e.w.p.set("colMode", 2.0);
                    e.w.p.set("colA", ix("μ⁻"));
                    e.w.p.set("colB", ix("μ⁺"));
                    e.w.p.set("colE", s);
                }
            }
            if en.rest.is_some() {
                if ui.button(RichText::new("Make at rest").strong())
                    .on_hover_text("Put it at the vertex at rest; the sim decays it").clicked()
                {
                    self.make(e, k);
                }
                ui.checkbox(&mut self.repeat, "Repeat").on_hover_text("Make it again each time the box is empty");
                if matches!(en.rest, Some(Rest::Species(_))) && en.family.contains("baryons") {
                    ui.checkbox(&mut self.anti, "anti");
                }
            }
        });
    }
}

fn fmt_gev(s: f64) -> String {
    if s < 20.0 { format!("{s:.4} GeV") } else { format!("{s} GeV") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_everything_and_search_works() {
        let all = catalog();
        let sp = species();
        assert!(all.len() >= LEVELS.len() + sp.baryons.len());
        let find = |q: &str| {
            let t = latin(q);
            all.iter().filter(|e| word_match(&e.key, &t)).map(|e| e.name.clone()).collect::<Vec<_>>()
        };
        assert!(find("psi(2s)").contains(&"ψ(2S)".to_string()));
        assert!(find("chic1").contains(&"χc1(1P)".to_string()));
        assert!(find("lambdac").iter().any(|n| n.starts_with("Λc")));
        assert!(all.iter().all(|e| FAMILIES.contains(&e.family)));
        assert!(!find("psi").iter().any(|n| n.starts_with('Υ')));
        assert!(find("1--").contains(&"Υ(3S)".to_string()));
    }

    #[test]
    fn grouped_by_how_collisions_make_them() {
        let all = catalog();
        let how = |n: &str| all.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("{n}")).how;
        assert_eq!(how("J/ψ"), How::Beam);
        assert_eq!(how("Υ(3S)"), How::Beam);
        assert_eq!(how("Z"), How::Beam);
        assert_eq!(how("χc1(1P)"), How::Decay);
        assert_eq!(how("χb2(2P)"), How::Decay);
        assert_eq!(how("D⁰"), How::Hadron);
        assert_eq!(how("Λb⁰"), How::Hadron);
        assert_eq!(how("f₂(1270)"), How::Rest);
        assert_eq!(how("η′(958)"), How::Rest);
        assert_eq!(how("Υ₂(1D)"), How::Rest);
        assert!(all.iter().filter(|e| e.family.starts_with("Doubly")).all(|e| e.how == How::Rest));
        assert!(all.iter().all(|e| !e.origin.is_empty()), "every entry says where it comes from");
    }
}
