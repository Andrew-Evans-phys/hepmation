//! Live plots under the stage (plots.py): time series of counts, temperature
//! and event rates, sampled every few frames. Drawing only.

use eframe::egui::{self, Color32};
use egui_plot::{Legend, Line, Plot, PlotPoints};
use hepmation_engine::consts::{data, k, table};
use hepmation_engine::Engine;
use std::collections::HashMap;

const NPTS: usize = 400;

pub struct Group {
    pub title: &'static str,
    pub series: &'static [(&'static str, &'static str, [u8; 3])],
}

pub const GROUPS: [Group; 4] = [
    Group { title: "Hadrons", series: &[("p", "p", [255, 255, 255]), ("n", "n", [143, 166, 216]), ("pi", "π", [255, 170, 80]),
                                         ("nuclei", "nuclei", [255, 198, 92]), ("strange", "strange", [168, 224, 90]),
                                         ("colored", "colored", [255, 138, 149])] },
    Group { title: "Particles", series: &[("q", "quarks", [233, 234, 242]), ("qbar", "antiquarks", [62, 232, 255]),
                                           ("gam", "γ", [255, 243, 160]), ("e", "e⁻ e⁺", [127, 216, 255]),
                                           ("mu", "μ τ", [143, 232, 176]), ("nu", "ν", [170, 160, 230])] },
    Group { title: "Temperature (MeV)", series: &[("T_set", "thermostat", [154, 157, 179])] },
    Group { title: "Events per fm/c", series: &[("r_swap", "gluon swaps", [255, 77, 94]), ("r_pair", "pairs made", [62, 232, 255]),
                                                 ("r_pi", "π exchanged", [255, 170, 80]), ("r_gam", "γ absorbed", [255, 243, 160]),
                                                 ("r_dec", "decays", [200, 160, 255])] },
];

const RATE_KEYS: [(&str, &[&str]); 5] = [("r_swap", &["swap"]), ("r_pair", &["pair"]), ("r_pi", &["pi_ex"]),
                                          ("r_gam", &["gam_abs"]), ("r_dec", &["dec_weak", "dec_strong", "dec_em", "alpha"])];

#[derive(Default)]
pub struct Plots {
    pub sel: Vec<usize>,
    t: Vec<f64>,
    data: HashMap<&'static str, Vec<f64>>,
    last: Option<(f64, HashMap<&'static str, i64>)>,
}

impl Plots {
    pub fn new() -> Self {
        Plots { sel: vec![0, 1, 3], ..Default::default() }
    }

    pub fn clear(&mut self) {
        self.t.clear();
        self.data.clear();
        self.last = None;
    }

    /// Record one point of every series (e classified already).
    pub fn sample(&mut self, e: &Engine, t_fm: f64) {
        // Paused: sim time has not moved, so add no point (the plots hold still).
        if self.t.last() == Some(&t_fm) {
            return;
        }
        let w = &e.w;
        let keys = &data().stat_keys;
        let stat = |arr: &[i64], name: &str| keys.iter().position(|s| s == name).map_or(0, |i| arr.get(i).copied().unwrap_or(0)) as f64;
        let (st, ns) = (&w.cl.stats, &w.ncl_n.stats);
        let mut v: Vec<(&'static str, f64)> = vec![
            ("p", stat(ns, "proton")),
            ("n", stat(ns, "neutron")),
            ("pi", stat(ns, "pip") + stat(ns, "pim") + stat(ns, "pi0")),
            ("strange", stat(st, "strange")),
            ("nuclei", stat(st, "multi")),
            ("colored", stat(st, "colored")),
            ("q", stat(st, "quarks")),
            ("qbar", stat(st, "antiquarks")),
            ("gam", w.ph.n as f64),
        ];
        let nl = w.lep.n as usize;
        let lq = table("LEPTON_Q");
        let ne = (0..nl).filter(|&i| w.lep.k[i] == 0 || w.lep.k[i] == 1).count();
        let nnu = (0..nl).filter(|&i| lq[w.lep.k[i] as usize] == 0.0).count();
        v.push(("e", ne as f64));
        v.push(("nu", nnu as f64));
        v.push(("mu", (nl - ne - nnu) as f64));
        v.push(("T_set", w.p.get("T", 0.0) * k("E0_MEV")));
        let cnt: HashMap<&'static str, i64> = RATE_KEYS.iter().map(|(key, cs)| {
            (*key, cs.iter().map(|c| w.counts.0.iter().find(|(n, _)| n == c).map_or(0, |x| x.1)).sum())
        }).collect();
        match &self.last {
            Some((t0, c0)) if t_fm > *t0 => {
                let dt = t_fm - t0;
                for (key, _) in RATE_KEYS {
                    v.push((key, ((cnt[key] - c0[key]) as f64 / dt).max(0.0)));
                }
            }
            _ => {
                for (key, _) in RATE_KEYS {
                    v.push((key, self.data.get(key).and_then(|a| a.last().copied()).unwrap_or(0.0)));
                }
            }
        }
        self.last = Some((t_fm, cnt));
        self.t.push(t_fm);
        for (key, val) in v {
            self.data.entry(key).or_default().push(val);
        }
        if self.t.len() > NPTS {
            let drop = self.t.len() - NPTS;
            self.t.drain(..drop);
            for a in self.data.values_mut() {
                let d = a.len().saturating_sub(NPTS);
                a.drain(..d);
            }
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let n = self.sel.len();
        let w = (ui.available_width() - 8.0 * (n as f32 - 1.0)) / n as f32;
        let h = ui.available_height();
        ui.horizontal(|ui| {
            for slot in 0..n {
                let g = &GROUPS[self.sel[slot]];
                ui.vertical(|ui| {
                    ui.set_width(w);
                    if ui.add(egui::Label::new(egui::RichText::new(g.title).strong()).sense(egui::Sense::click()))
                        .on_hover_text("Click to show another plot")
                        .clicked()
                    {
                        let mut nx = (self.sel[slot] + 1) % GROUPS.len();
                        while self.sel.contains(&nx) && nx != self.sel[slot] {
                            nx = (nx + 1) % GROUPS.len();
                        }
                        self.sel[slot] = nx;
                    }
                    Plot::new(("plot", slot)).height(h - 22.0).width(w).legend(Legend::default())
                        .allow_drag(false).allow_zoom(false).allow_scroll(false).show_axes([false, true])
                        .show(ui, |pu| {
                            for (key, label, c) in g.series {
                                let Some(ys) = self.data.get(key) else { continue };
                                let pts: PlotPoints = self.t.iter().zip(ys).map(|(&x, &y)| [x, y]).collect();
                                pu.line(Line::new(*label, pts).color(Color32::from_rgb(c[0], c[1], c[2])));
                            }
                        });
                });
            }
        });
    }
}
