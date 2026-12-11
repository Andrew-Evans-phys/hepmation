//! The Collider tab's side panel (qt/panels.py ColliderPanel): beam mode,
//! √s, Fire / Auto / Clear, jumps, R scans, pp processes, custom beams.
//! Everything here lives in the engine's parameters, so Reset keeps it.

use eframe::egui::{self, RichText};
use hepmation_engine::Engine;
use hepmation_physics::collider::beams::BEAMS;
use hepmation_physics::collider::xsec;

/// e⁺e⁻ R scans: (label, lo GeV, hi GeV, points)
const SCANS: [(&str, f64, f64, usize); 8] = [
    ("0.6–6 GeV", 0.6, 6.0, 271), ("φ", 0.99, 1.05, 121), ("J/ψ", 3.085, 3.109, 121), ("ψ(2S)", 3.6, 3.85, 251),
    ("Υ", 9.43, 9.49, 121), ("Υ(1–4S)", 9.4, 10.65, 501), ("Z", 86.0, 96.0, 201), ("10–200", 10.0, 200.0, 381),
];
/// pp hard processes: (ppProc code, label, √s it needs to be common enough)
const PP_PROC: [(i64, &str, f64); 6] =
    [(5, "QCD jets", 0.0), (0, "W, Z, H, tt̄ by σ", 0.0), (1, "W", 500.0), (2, "Z", 500.0), (3, "H", 1000.0), (4, "tt̄", 1000.0)];
/// √s each mode starts at
const MODE_E: [f64; 3] = [3.0, 10.0, 125.25];

fn range(mode: i64) -> (f64, f64) {
    match mode {
        0 => xsec::EE_RANGE,
        1 => xsec::PP_RANGE,
        _ => xsec::CUSTOM_RANGE,
    }
}

/// "Jump to" energies of pp and custom beams (e⁺e⁻ peaks are in the resonance picker).
fn jumps(mode: i64) -> &'static [(&'static str, f64)] {
    match mode {
        0 => &[("ρ", 0.7753), ("ω", 0.78266), ("φ", 1.0195), ("J/ψ", 3.0969), ("ψ(2S)", 3.6861), ("ψ(3770)", 3.7737),
               ("Υ", 9.4603), ("Υ(2S)", 10.0233), ("Υ(3S)", 10.3552), ("Υ(4S)", 10.5794), ("Z", 91.1876), ("WW 190", 190.0),
               ("ZH 250", 250.0), ("tt̄ 400", 400.0), ("500", 500.0)],
        // real machines: SPS fixed target, ISR, RHIC, SppS, LHC injection
        1 => &[("19.4", 19.4), ("62", 62.0), ("200", 200.0), ("630", 630.0), ("900", 900.0)],
        _ => &[("√s = m_Z", 91.1876), ("√s = m_H", 125.25)],
    }
}

/// Fire one collision (the Return key and the Fire button).
pub fn fire(e: &mut Engine) {
    if e.w.p.get("collider", 0.0) > 0.5 {
        e.col_op(|col, c| col.fire(c));
    }
}

pub fn panel(ui: &mut egui::Ui, e: &mut Engine, picker: &mut crate::res_picker::Picker,
             slider: &mut dyn FnMut(&mut egui::Ui, &mut Engine, &str)) {
    if e.w.p.get("collider", 0.0) < 0.5 {
        ui.label("This scene has no collider.");
        return;
    }
    let mut mode = e.w.p.get("colMode", 0.0).round() as i64;
    ui.horizontal(|ui| {
        for (m, label) in [(0, "e⁺e⁻"), (1, "pp"), (2, "Custom")] {
            if ui.selectable_label(mode == m, RichText::new(label).strong().size(15.0)).clicked() && m != mode {
                mode = m;
                e.w.p.set("colMode", m as f64);
                e.w.p.set("colE", MODE_E[m as usize]);
                e.col_op(|col, _| col.reset_stats());
            }
        }
    });
    let (lo, hi) = range(mode);
    let mut en = e.w.p.get("colE", MODE_E[mode as usize]).clamp(lo, hi);
    if ui.add(egui::Slider::new(&mut en, lo..=hi).logarithmic(true).text("√s GeV").max_decimals(4)).changed() {
        e.w.p.set("colE", en);
    }
    ui.horizontal(|ui| {
        let step = |up: bool| {
            if mode == 0 {
                // 5 MeV steps for the resonances, 1 GeV up where the Z and W live
                let s = if en < 12.0 { 0.005 } else { 1.0 };
                if up { en + s } else { en - s }
            } else if up {
                en * 1.1
            } else {
                en / 1.1
            }
        };
        if ui.button("− step").clicked() {
            e.w.p.set("colE", ((step(false) * 1e4).round() / 1e4).clamp(lo, hi));
        }
        if ui.button("+ step").clicked() {
            e.w.p.set("colE", ((step(true) * 1e4).round() / 1e4).clamp(lo, hi));
        }
    });
    let mut auto = e.w.p.get("colAuto", 0.0) > 0.5;
    ui.horizontal(|ui| {
        if ui.button(RichText::new("Fire").strong()).on_hover_text("Return").clicked() {
            fire(e);
        }
        if ui.checkbox(&mut auto, "Auto-fire").changed() {
            e.w.p.set("colAuto", if auto { 1.0 } else { 0.0 });
        }
        if ui.button("Clear").on_hover_text("Forget the event counts and the R scan").clicked() {
            e.col_op(|col, _| {
                col.reset_stats();
                col.scan = None;
            });
        }
    });
    ui.add_space(4.0);
    if mode != 0 {
        ui.label(RichText::new("Jump to").strong());
        ui.horizontal_wrapped(|ui| {
            for (label, v) in jumps(mode) {
                if ui.button(*label).clicked() {
                    e.w.p.set("colE", *v);
                }
            }
        });
    }
    // every resonance and hadron of the engine, searchable (e⁺e⁻ peaks, the
    // Higgs with μ⁺μ⁻ beams, anything made at rest)
    picker.ui(ui, e);
    ui.separator();
    match mode {
        0 => {
            ui.label(RichText::new("Scan R = σ(hadrons) / σ(μμ)").strong());
            ui.horizontal_wrapped(|ui| {
                for (label, lo, hi, n) in SCANS {
                    if ui.button(label).clicked() {
                        e.col_op(|col, c| col.run_scan(c, lo, hi, n, 400.0));
                    }
                }
            });
        }
        1 => {
            slider(ui, e, "ppHard");
            ui.label(RichText::new("Hard collisions make").strong());
            let cur = e.w.p.get("ppProc", 0.0) as i64;
            ui.horizontal_wrapped(|ui| {
                for (code, label, need) in PP_PROC {
                    if ui.selectable_label(cur == code, label).clicked() {
                        e.w.p.set("ppProc", code as f64);
                        if e.w.p.get("colE", 0.0) < need {
                            e.w.p.set("colE", need);
                        }
                    }
                }
            });
            jet_controls(ui, e);
        }
        _ => {
            ui.label(RichText::new("Beams (A flies right, B left)").strong());
            let nb = BEAMS.len() as i64;
            for (s, key, def) in [("A", "colA", 2.0), ("B", "colB", 3.0)] {
                let k = (e.w.p.get(key, def) as i64).rem_euclid(nb);
                ui.horizontal(|ui| {
                    if ui.button("◂").clicked() {
                        e.w.p.set(key, (k - 1).rem_euclid(nb) as f64);
                    }
                    ui.label(RichText::new(format!("{s}: {}", BEAMS[k as usize].2)).size(15.0));
                    if ui.button("▸").clicked() {
                        e.w.p.set(key, (k + 1).rem_euclid(nb) as f64);
                    }
                });
            }
            if ui.button("Swap A, B").clicked() {
                let (a, b) = (e.w.p.get("colA", 2.0), e.w.p.get("colB", 3.0));
                e.w.p.set("colA", b);
                e.w.p.set("colB", a);
            }
            slider(ui, e, "ppHard");
            slider(ui, e, "lumi");
        }
    }
    ui.separator();
    slider(ui, e, "shower");
    slider(ui, e, "lundWarn");
}

/// QCD jets: p⊥ min, jets at their real rate in every collision, and the
/// viewing angle about the beam.
fn jet_controls(ui: &mut egui::Ui, e: &mut Engine) {
    ui.label(RichText::new("QCD jets").strong());
    let mut pt = e.w.p.get("jetPt", 5.0);
    ui.horizontal(|ui| {
        ui.label("Jet p⊥ min (GeV)").on_hover_text(
            "Smallest transverse momentum of the two outgoing partons of a hard QCD scattering \
             (q q, q g, g g → two jets). Used by the QCD jets trigger above and by jets at their real rate",
        );
    });
    if ui.add(egui::Slider::new(&mut pt, 2.0..=100.0).logarithmic(true)).changed() {
        e.w.p.set("jetPt", pt);
    }
    let mut real = e.w.p.get("jets", 1.0) > 0.5;
    if ui.checkbox(&mut real, "Jets at their real rate").on_hover_text(
        "Every colliding proton pair scatters hard with probability σ(jets, p⊥ > min) / σ(inelastic), \
         as in real collisions (a few percent at 900 GeV for 5 GeV jets)",
    ).changed() {
        e.w.p.set("jets", if real { 1.0 } else { 0.0 });
    }
    let mut mpi = e.w.p.get("mpi", 1.0) > 0.5;
    if ui.checkbox(&mut mpi, "Multiparton interactions").on_hover_text(
        "After the first interaction, the same two protons scatter again at a few GeV: the number is drawn \
         from the damped 2 → 2 cross section and the protons' overlap, and each scatter's gluons become kinks \
         on the strings they stretch least (about 2.5 extra at 900 GeV)",
    ).changed() {
        e.w.p.set("mpi", if mpi { 1.0 } else { 0.0 });
    }
    let mut plane = e.w.p.get("jetPlane", 1.0) > 0.5;
    if ui.checkbox(&mut plane, "Turn jets into the screen plane").on_hover_text(
        "Collisions look the same from every angle about the beam, so the event is turned about the beam \
         until the jets lie in the screen plane, where the box is widest. Off: the azimuth is random \
         (better when the camera is turned, e.g. looking down the beam)",
    ).changed() {
        e.w.p.set("jetPlane", if plane { 1.0 } else { 0.0 });
    }
}

/// The parton densities of pp collisions: the built-in toy densities, or an
/// LHAPDF set the user downloaded and points at. Returns true when the chosen
/// set changed (the caller saves the setting).
pub fn pdf_panel(ui: &mut egui::Ui, path: &mut String, err: &mut Option<String>) -> bool {
    use hepmation_physics::pdf;
    let mut changed = false;
    match pdf::user_set() {
        Some(p) => {
            ui.label(RichText::new(format!("Using {}", p.info.name)).strong());
            if !p.info.desc.is_empty() {
                ui.label(&p.info.desc);
            }
            if !p.info.reference.is_empty() {
                ui.label(format!("Reference: {}", p.info.reference));
            }
            ui.label(RichText::new("Pictures and videos made now carry a label naming this set.").weak());
        }
        None => {
            ui.label(RichText::new("Using the built-in toy densities").strong());
            ui.label("HEPmation's own leading-order densities, evolved from 1.3 GeV (MODEL.md 15.4).");
        }
    }
    ui.horizontal(|ui| {
        if ui.button("Load PDF set…").on_hover_text(
            "Choose the folder of an LHAPDF 6 set you downloaded (it holds NAME.info and NAME_0000.dat). \
             HEPmation reads the central member with its own reader and ships no sets.",
        ).clicked() {
            if let Some(dir) = rfd::FileDialog::new().set_title("Choose an LHAPDF set folder").pick_folder() {
                match pdf::load_set(&dir) {
                    Ok(_) => {
                        *path = dir.to_string_lossy().into_owned();
                        *err = None;
                        changed = true;
                    }
                    Err(e) => *err = Some(e),
                }
            }
        }
        if pdf::user_set().is_some() && ui.button("Use built-in toy").clicked() {
            pdf::use_toy();
            path.clear();
            *err = None;
            changed = true;
        }
    });
    if let Some(e) = err {
        ui.colored_label(egui::Color32::from_rgb(230, 120, 110), e.as_str());
    }
    changed
}
