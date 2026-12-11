//! The Collider tab's side panel (qt/panels.py ColliderPanel): beam mode,
//! √s, Fire / Auto / Clear, jumps, R scans, pp processes, custom beams.
//! Everything here lives in the engine's parameters, so Reset keeps it.

use eframe::egui::{self, RichText};
use hepmation_engine::Engine;
use hepmation_physics::collider::beams::BEAMS;
use hepmation_physics::collider::xsec;
use hepmation_physics::collider::fmt_g;

/// e⁺e⁻ R scans: (label, lo GeV, hi GeV, points). Every resonance inside a
/// range gets extra points across its peak (xsec::scan_grid).
const SCANS: [(&str, f64, f64, usize); 9] = [
    ("0.6–12 GeV (all)", 0.6, 12.0, 400), ("ρ, ω", 0.6, 0.95, 141), ("φ", 0.99, 1.05, 121), ("J/ψ", 3.085, 3.109, 121),
    ("ψ(2S), ψ(3770)", 3.6, 3.85, 251), ("Υ", 9.43, 9.49, 121), ("Υ(1–4S)", 9.4, 10.65, 501), ("Z", 86.0, 96.0, 201),
    ("10–200 GeV", 10.0, 200.0, 381),
];
/// What the pp trigger can keep: (ppTrig bit, label, hover)
const TRIG: [(i64, &str, &str); 5] = [
    (1, "QCD jets", "q q, q g, g g → two jets above the jet p⊥ min"),
    (2, "W", "q q̄′ → W⁺ or W⁻ (Drell–Yan)"),
    (4, "Z", "q q̄ → Z (Drell–Yan)"),
    (8, "H", "g g → H (gluon fusion)"),
    (16, "tt̄", "g g, q q̄ → t t̄"),
];
/// The ppTrig mask an old ppProc choice means.
fn mask_of(proc_: i64, trig: i64) -> i64 {
    match proc_ {
        0 => 30,
        1 => 2,
        2 => 4,
        3 => 8,
        4 => 16,
        5 => 1,
        _ => trig,
    }
}
/// √s each mode starts at
const MODE_E: [f64; 3] = [3.0, 10.0, 125.25];

fn range(mode: i64, fixed: bool) -> (f64, f64) {
    match mode {
        0 => xsec::EE_RANGE,
        1 if fixed => xsec::PP_FIXED_RANGE,
        1 => xsec::PP_RANGE,
        _ => xsec::CUSTOM_RANGE,
    }
}

/// Fixed-target machines: (label, beam energy GeV)
const FIXED_JUMPS: [(&str, f64); 5] =
    [("AGS 33 GeV", 33.0), ("SPS 158 GeV", 158.0), ("SPS 400 GeV", 400.0), ("Fermilab 800 GeV", 800.0), ("4 TeV", 4000.0)];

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

/// What the panel asks of the app.
pub enum Ask {
    /// open the Studio with this scene added
    Studio(String),
}

/// The collider panel's own state (kept by the app between frames).
#[derive(Default)]
pub struct PanelState {
    /// the ID typed into "Replay"
    replay: String,
    /// why the last replay failed
    err: Option<String>,
}

/// Studio scene text that replays collision `id`.
pub fn scene_for(id: &str) -> String {
    let name: String = id.split('~').next().unwrap_or(id).chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!(
        "\n\n\nclass Collision_{name}(Scene):\n    \"\"\"Collision {id}, replayed from its ID.\"\"\"\n    preset = 'collider'\n\n    \
         def construct(self):\n        self.replay('{id}')\n        self.wait(6)\n"
    )
}

pub fn panel(ui: &mut egui::Ui, e: &mut Engine, picker: &mut crate::res_picker::Picker, st: &mut PanelState,
             slider: &mut dyn FnMut(&mut egui::Ui, &mut Engine, &str)) -> Option<Ask> {
    let mut ask = None;
    if e.w.p.get("collider", 0.0) < 0.5 {
        ui.label("This scene has no collider.");
        return None;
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
    let mut fixed = mode == 1 && e.w.p.get("colFixed", 0.0) > 0.5;
    if mode == 1 {
        let mut f = fixed;
        if ui.checkbox(&mut f, "Fixed target").on_hover_text(
            "The beam proton hits a proton at rest, as at the SPS or Fermilab fixed-target lines: the same √s \
             needs a far bigger beam (√s = √(2 m E)), and everything flies on in the beam's direction. \
             √s up to 90 GeV (a 4.3 TeV beam)",
        ).changed() {
            e.w.p.set("colFixed", if f { 1.0 } else { 0.0 });
            if f {
                let (lo, hi) = xsec::PP_FIXED_RANGE;
                e.w.p.set("colE", e.w.p.get("colE", 27.4).clamp(lo, hi));
            }
            e.col_op(|col, _| col.reset_stats());
            fixed = f;
        }
    }
    let (lo, hi) = range(mode, fixed);
    let mut en = e.w.p.get("colE", MODE_E[mode as usize]).clamp(lo, hi);
    if ui.add(egui::Slider::new(&mut en, lo..=hi).logarithmic(true).text("√s GeV").max_decimals(4)).changed() {
        e.w.p.set("colE", en);
    }
    let mp = 0.938272;
    if fixed {
        ui.label(RichText::new(format!("Beam {} GeV on a proton at rest", fmt_g(xsec::fixed_beam_e(en, mp), 4))).weak());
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
    id_controls(ui, e, st, &mut ask);
    ui.add_space(4.0);
    if fixed {
        ui.label(RichText::new("Jump to (beam energy)").strong());
        ui.horizontal_wrapped(|ui| {
            for (label, eb) in FIXED_JUMPS {
                let rs = xsec::fixed_rs(eb, mp);
                if ui.button(label).on_hover_text(format!("√s = {} GeV", fmt_g(rs, 3))).clicked() {
                    e.w.p.set("colE", (rs * 1e4).round() / 1e4);
                }
            }
        });
    } else if mode != 0 {
        ui.label(RichText::new("Jump to").strong());
        ui.horizontal_wrapped(|ui| {
            for (label, v) in jumps(mode) {
                if ui.button(*label).clicked() {
                    e.w.p.set("colE", *v);
                }
            }
        });
    }
    // every resonance and hadron of the engine, by how it is made
    picker.ui(ui, e);
    ui.separator();
    match mode {
        0 => {
            ui.label(RichText::new("Scan R = σ(hadrons) / σ(μμ)").strong()).on_hover_text(
                "Measures R step by step across an energy range, with extra points across every resonance peak \
                 (the narrow ones are only about 1 MeV wide with the beams' energy spread)",
            );
            ui.horizontal_wrapped(|ui| {
                for (label, lo, hi, n) in SCANS {
                    if ui.button(label).clicked() {
                        e.col_op(|col, c| col.run_scan(c, lo, hi, n, 400.0));
                    }
                }
            });
            if e.col.scan.is_some() && ui.button("✕ Close the scan plot").clicked() {
                e.col.scan = None;
            }
        }
        1 => pp_controls(ui, e, slider),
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
    if mode != 1 {
        slider(ui, e, "shower");
    }
    slider(ui, e, "lundWarn");
    ask
}

/// The last collision's ID: copy it, replay it, send it to the Studio, or
/// replay one typed in.
fn id_controls(ui: &mut egui::Ui, e: &mut Engine, st: &mut PanelState, ask: &mut Option<Ask>) {
    let id = e.event_id().map(str::to_string);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Collision ID").strong()).on_hover_text(
            "Every collision gets a seed when it fires; with the beams, √s and the settings that differ from \
             the defaults it names the collision. The same ID in an empty box gives the same collision, here \
             or in a Studio scene (self.replay). Only the last one is kept: copy one you like",
        );
        match &id {
            Some(id) => {
                ui.add(egui::Label::new(RichText::new(id).monospace()).selectable(true));
            }
            None => {
                ui.weak("none yet");
            }
        }
    });
    if let Some(id) = &id {
        ui.horizontal(|ui| {
            if ui.button("Copy").clicked() {
                ui.ctx().copy_text(id.clone());
            }
            if ui.button("Replay").on_hover_text("Empty the box and fire this collision again").clicked() {
                st.err = e.replay(id).err();
            }
            if ui.button("Open in Studio").on_hover_text("Add a scene that replays this collision to the Studio's file")
                .clicked()
            {
                *ask = Some(Ask::Studio(scene_for(id)));
            }
        });
    }
    ui.horizontal(|ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut st.replay).hint_text("paste an ID, e.g. pp-900-3141592653")
            .desired_width(220.0));
        let go = ui.button("Replay").clicked() || (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
        if go && !st.replay.trim().is_empty() {
            st.err = e.replay(st.replay.trim()).err();
        }
    });
    if let Some(err) = &st.err {
        ui.colored_label(egui::Color32::from_rgb(230, 120, 110), err.as_str());
    }
}

/// pp: real physics by default; a trigger for hard processes; what the
/// collisions include.
fn pp_controls(ui: &mut egui::Ui, e: &mut Engine, slider: &mut dyn FnMut(&mut egui::Ui, &mut Engine, &str)) {
    let set = |e: &mut Engine, k: &str, on: bool| e.w.p.set(k, if on { 1.0 } else { 0.0 });
    let mut trig = e.w.p.get("ppHard", 0.0) > 0.0;
    ui.label(RichText::new("Collisions").strong());
    ui.horizontal_wrapped(|ui| {
        if ui.radio(!trig, "As in nature").on_hover_text(
            "Every process at its real rate: soft color exchange, QCD jets a few percent of the time at 900 GeV, \
             multiparton interactions, and W, Z, H, tt̄ as rarely as in a real detector (a W in about 10⁶ \
             collisions at 1 TeV)",
        ).clicked() {
            e.w.p.set("ppHard", 0.0);
            trig = false;
        }
        if ui.radio(trig, "Triggered").on_hover_text(
            "A trigger keeps the rare hard collisions you tick below, as a real detector's trigger does: a share \
             of the collisions is made of them, each drawn as often as its cross section says",
        ).clicked() && !trig {
            let p = &mut e.w.p;
            // from "as in nature": every hard process (an old ppProc choice is kept)
            let pr = p.get("ppProc", 0.0) as i64;
            let mask = if pr == 0 { 31 } else { mask_of(pr, p.get("ppTrig", 31.0) as i64) };
            p.set("ppTrig", mask as f64);
            p.set("ppProc", 6.0);
            p.set("ppHard", 1.0);
            trig = true;
        }
    });
    if trig {
        let mask = mask_of(e.w.p.get("ppProc", 0.0) as i64, e.w.p.get("ppTrig", 31.0) as i64);
        ui.horizontal_wrapped(|ui| {
            ui.label("Keep:");
            for (bit, label, tip) in TRIG {
                let mut on = mask & bit != 0;
                if ui.checkbox(&mut on, label).on_hover_text(tip).changed() {
                    let m = if on { mask | bit } else { mask & !bit };
                    e.w.p.set("ppTrig", m.max(0) as f64);
                    e.w.p.set("ppProc", 6.0);
                }
            }
        });
        let all = mask & 31 == 31;
        if !all && ui.small_button("All hard processes").clicked() {
            e.w.p.set("ppTrig", 31.0);
            e.w.p.set("ppProc", 6.0);
        }
        if mask & 1 != 0 && mask & 30 != 0 {
            ui.label(RichText::new("Jets outnumber W, Z, H and tt̄ by about 10⁴ to 1; untick QCD jets to see those.").weak());
        }
        if mask & 30 != 0 && e.w.p.get("colE", 0.0) < 300.0 {
            ui.label(RichText::new("W, Z, H and tt̄ need √s of several hundred GeV to be made at all.").weak());
        }
        slider(ui, e, "ppHard");
    }
    let mut pt = e.w.p.get("jetPt", 5.0);
    ui.label("Jet p⊥ min (GeV)").on_hover_text(
        "Smallest transverse momentum of the two outgoing partons of a hard QCD scattering (q q, q g, g g → two \
         jets). Below it, collisions are soft (color exchange and multiparton interactions)",
    );
    if ui.add(egui::Slider::new(&mut pt, 2.0..=100.0).logarithmic(true)).changed() {
        e.w.p.set("jetPt", pt);
    }
    egui::CollapsingHeader::new("Physics in each collision").id_salt("pp_phys").default_open(false).show(ui, |ui| {
        let real = e.w.p.get("jets", 1.0) > 0.5 && e.w.p.get("mpi", 1.0) > 0.5 && e.w.p.get("shower", 1.0) > 0.5
            && e.w.p.get("isr", 1.0) > 0.5 && e.w.p.get("kinks", 1.0) > 0.5;
        ui.label(RichText::new(if real { "All on: as close to real collisions as the sim gets." } else {
            "Some effects are off: collisions are simplified."
        }).weak());
        for (key, label, tip) in [
            ("jets", "Hard scatters at their real rate",
             "QCD jets (and W, Z, H, tt̄) happen in ordinary collisions as often as σ / σ_inel says"),
            ("mpi", "Multiparton interactions",
             "After the first interaction the same two protons scatter again at a few GeV (about 2.5 extra at \
              900 GeV); each scatter's gluons become kinks on the strings"),
            ("shower", "Parton shower", "Fast quarks and gluons radiate gluons before they hadronize (QCD dipole cascade)"),
            ("isr", "Initial-state radiation", "The incoming partons radiate, giving W, Z and H their transverse momentum"),
            ("kinks", "Gluons as string kinks", "A gluon is a kink on a string (two string pieces), as in the Lund picture"),
        ] {
            let mut on = e.w.p.get(key, 1.0) > 0.5;
            if ui.checkbox(&mut on, label).on_hover_text(tip).changed() {
                set(e, key, on);
            }
        }
        if !real && ui.button("Back to real physics").clicked() {
            for k in ["jets", "mpi", "shower", "isr", "kinks"] {
                set(e, k, true);
            }
        }
    });
    let mut plane = e.w.p.get("jetPlane", 1.0) > 0.5;
    if ui.checkbox(&mut plane, "Turn jets into the screen plane").on_hover_text(
        "Display only. Collisions look the same from every angle about the beam, so the event is turned about the \
         beam until the jets lie in the screen plane, where the box is widest. Off: the azimuth is random (better \
         when the camera is turned, e.g. looking down the beam)",
    ).changed() {
        set(e, "jetPlane", plane);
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
