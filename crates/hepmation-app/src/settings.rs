//! Settings (qt/settings.py): kept in settings.json in the user's config
//! folder (HEPmation/settings.json), edited in the Settings window. Changes
//! apply at once and are saved right away.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// settings.json layout: 0 = v0.1.0 (speed in old time-speed units);
    /// missing in a file means 0
    #[serde(default)]
    pub version: u32,
    /// speed a scene starts with (1 = the old time speed 0.3)
    pub speed: f64,
    /// sim steps per frame (Settings, Advanced)
    pub substeps: usize,
    /// scene shown at start
    pub start: String,
    /// particle-count scale of every scene (box area grows with it)
    pub scale: f64,
    /// display toggles by name (Display panel); missing = the default
    pub layers: BTreeMap<String, bool>,
    /// named physics presets: slider key -> value
    pub presets: BTreeMap<String, BTreeMap<String, f64>>,
    /// Studio folders
    pub scenes_dir: String,
    pub media_dir: String,
    /// Python that runs scene scripts (needs the hepmation wheel)
    pub python: String,
    /// last script open in Studio
    pub last_file: String,
    /// live plots under the stage shown (off by default; P or the Plots button)
    pub plots: bool,
    /// folder of the user's LHAPDF set for the collider ("" = the built-in
    /// toy densities)
    pub pdf_set: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            version: VERSION,
            speed: 1.0,
            substeps: 1,
            start: "blank".into(),
            scale: 1.0,
            layers: BTreeMap::new(),
            presets: BTreeMap::new(),
            scenes_dir: String::new(),
            media_dir: String::new(),
            python: String::new(),
            last_file: String::new(),
            plots: false,
            pdf_set: String::new(),
        }
    }
}

const VERSION: u32 = 2;

pub fn path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("HEPMATION_SETTINGS") {
        return Some(PathBuf::from(p));
    }
    dirs::config_dir().map(|d| d.join("HEPmation").join("settings.json"))
}

impl Settings {
    pub fn load() -> Self {
        let Some(p) = path() else { return Settings::default() };
        match std::fs::read_to_string(&p) {
            Ok(s) => match serde_json::from_str::<Settings>(&s) {
                Ok(mut st) => {
                    st.migrate();
                    st
                }
                Err(e) => {
                    eprintln!("settings.json unreadable ({e}); using defaults");
                    Settings::default()
                }
            },
            Err(_) => Settings::default(),
        }
    }

    pub fn save(&self) {
        let Some(p) = path() else { return };
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let tmp = p.with_extension("json.tmp");
        if let Ok(s) = serde_json::to_string_pretty(self) {
            if std::fs::write(&tmp, s).is_ok() {
                let _ = std::fs::rename(&tmp, &p);
            }
        }
    }
}

impl Settings {
    /// v0.1.0 kept the speed in old units (0.3 = today's 1) and ran 6 steps
    /// per frame by default; now speed 1 = old 0.3 and 1 step per frame.
    /// Layout 1 saved the old default start scene (soup) in every file; the
    /// default is now the blank Sandbox.
    fn migrate(&mut self) {
        if self.version >= VERSION {
            return;
        }
        if self.version < 1 {
            self.speed /= crate::app::SPEED_UNIT;
            self.substeps = 1;
        }
        if self.version < 2 && self.start == "soup" {
            self.start = "blank".into();
        }
        self.version = VERSION;
        self.save();
    }

    /// Python for Studio: HEPMATION_PYTHON, then the setting, then the default.
    pub fn python_cmd(&self) -> String {
        if let Ok(p) = std::env::var("HEPMATION_PYTHON") {
            if !p.is_empty() {
                return p;
            }
        }
        if !self.python.is_empty() {
            return self.python.clone();
        }
        if cfg!(windows) { "python".into() } else { "python3".into() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_file_migrates() {
        let mut st: Settings = serde_json::from_str(r#"{"speed": 0.3, "substeps": 6, "start": "soup"}"#).unwrap();
        assert_eq!(st.version, 0);
        std::env::set_var("HEPMATION_SETTINGS", std::env::temp_dir().join("hep_mig_test.json"));
        st.migrate();
        assert!((st.speed - 1.0).abs() < 1e-12);
        assert_eq!(st.substeps, 1);
        assert_eq!(st.start, "blank");
        assert!(!st.plots);
        let new: Settings = serde_json::from_str(r#"{"version": 1, "speed": 0.5, "substeps": 3}"#).unwrap();
        assert_eq!((new.speed, new.substeps), (0.5, 3));
        let mut v1: Settings = serde_json::from_str(r#"{"version": 1, "speed": 0.5, "start": "soup"}"#).unwrap();
        v1.migrate();
        assert_eq!((v1.speed, v1.start.as_str(), v1.version), (0.5, "blank", VERSION));
        let mut kept: Settings = serde_json::from_str(r#"{"version": 1, "start": "nucleus"}"#).unwrap();
        kept.migrate();
        assert_eq!(kept.start, "nucleus");
    }
}
