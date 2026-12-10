//! Settings (qt/settings.py): kept in settings.json in the user's config
//! folder (HEPmation/settings.json), edited in the Settings window. Changes
//! apply at once and are saved right away.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// time speed a scene starts with
    pub speed: f64,
    /// sim steps per frame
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
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            speed: 0.3,
            substeps: 6,
            start: "soup".into(),
            scale: 1.0,
            layers: BTreeMap::new(),
            presets: BTreeMap::new(),
            scenes_dir: String::new(),
            media_dir: String::new(),
            python: String::new(),
            last_file: String::new(),
        }
    }
}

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
            Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| {
                eprintln!("settings.json unreadable ({e}); using defaults");
                Settings::default()
            }),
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
