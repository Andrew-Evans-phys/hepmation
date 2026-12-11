//! Studio (qt/studio.py): write a director scene, watch it, render it.
//!
//! Ctrl+Enter saves the editor's text to a temporary copy and renders the
//! scene at the cursor in a background Python process (`python -m
//! hepmation.studio_worker`, on the native engine); frames stream into the
//! viewer as they are made, so playback starts at once and the timeline can be
//! scrubbed over everything rendered so far. Each director call is a bar on
//! the timeline: click one to jump there and to its line. Errors show in the
//! console with a link to the line. Export renders a video in another
//! background process while you keep working.

use eframe::egui::{self, text::CCursor, text::CCursorRange, Color32, FontId, Key, Modifiers, RichText, Sense, Vec2};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

/// preview frames kept (JPEG, ~40-80 kB each)
const MAX_FRAMES: usize = 8000;
const PREVIEWS: [(&str, u32, u32, u32); 3] = [("480p15", 854, 480, 15), ("480p30", 854, 480, 30), ("720p30", 1280, 720, 30)];
/// export qualities (director.QUALITY): key, label, w, h, fps, crf, x264 preset
const QUALITY: [(&str, &str, u32, u32, u32, u32, &str); 3] = [
    ("l", "480p15", 854, 480, 15, 26, "veryfast"),
    ("m", "720p30", 1280, 720, 30, 20, "medium"),
    ("h", "1080p60", 1920, 1080, 60, 17, "slow"),
];
const TRACKS: [(&str, &str, Color32); 5] = [
    ("text", "Text", Color32::from_rgb(255, 210, 120)),
    ("camera", "Camera", Color32::from_rgb(110, 200, 255)),
    ("params", "Params", Color32::from_rgb(200, 150, 255)),
    ("actions", "Actions", Color32::from_rgb(120, 230, 150)),
    ("time", "Time", Color32::from_rgb(110, 114, 140)),
];
const MUTE: Color32 = Color32::from_rgb(154, 157, 179);

pub const NEW_SCENE: &str = r#""""My scenes. Ctrl+Enter renders the scene the cursor is in."""
from hepmation.director import FM, Scene


class MyScene(Scene):
    preset = 'nucleus'
    seed = 1

    def construct(self):
        self.title('A nucleus', 'held together by pion exchange', duration=2.5)
        nucleus = self.largest()
        self.camera(center=nucleus, zoom=1.6, over=2.0)
        self.wait(3)
        self.view('orbit', over=2.0)      # front, beam, top, side, orbit
        self.orbit(90, over=4.0)
        self.wait(4)
"#;

// ------------------------------------------------------------------ worker

enum Msg {
    Ready,
    Started,
    Frame(Vec<u8>),
    Event(Value),
    Progress(Value),
    Error(Value),
    Done(Value),
    Stderr(String),
    Ended,
}

/// One `python -m hepmation.studio_worker` process.
struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Msg>,
    ready: bool,
    done: bool,
}

impl Worker {
    fn start(python: &str) -> Result<Worker, String> {
        let mut cmd = Command::new(python);
        cmd.args(["-u", "-m", "hepmation.studio_worker"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = cmd.spawn().map_err(|e| format!("could not start {python}: {e}"))?;
        let (tx, rx) = channel();
        let mut out = child.stdout.take().unwrap();
        let err = child.stderr.take().unwrap();
        let tx2 = tx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if tx2.send(Msg::Stderr(line)).is_err() {
                    break;
                }
            }
        });
        std::thread::spawn(move || {
            let mut size = (0u32, 0u32);
            loop {
                let mut head = [0u8; 5];
                if out.read_exact(&mut head).is_err() {
                    break;
                }
                let n = u32::from_be_bytes([head[1], head[2], head[3], head[4]]) as usize;
                let mut buf = vec![0u8; n];
                if out.read_exact(&mut buf).is_err() {
                    break;
                }
                let js = || serde_json::from_slice::<Value>(&buf).unwrap_or(Value::Null);
                let m = match head[0] {
                    b'R' => Msg::Ready,
                    b'S' => {
                        let v = js();
                        if let Some(s) = v["size"].as_array() {
                            size = (s[0].as_u64().unwrap_or(0) as u32, s[1].as_u64().unwrap_or(0) as u32);
                        }
                        Msg::Started
                    }
                    b'F' => match jpeg(&buf, size) {
                        Some(j) => Msg::Frame(j),
                        None => continue,
                    },
                    b'E' => Msg::Event(js()),
                    b'P' => Msg::Progress(js()),
                    b'X' => Msg::Error(js()),
                    b'D' => Msg::Done(js()),
                    _ => continue,
                };
                if tx.send(m).is_err() {
                    return;
                }
            }
            let _ = tx.send(Msg::Ended);
        });
        let stdin = Some(child_stdin(&mut child));
        Ok(Worker { child, stdin, rx, ready: false, done: false })
    }

    fn send(&mut self, cmd: &Value) {
        if let Some(mut s) = self.stdin.take() {
            let _ = writeln!(s, "{cmd}");
            let _ = s.flush();
        }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn child_stdin(c: &mut Child) -> ChildStdin {
    c.stdin.take().unwrap()
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.kill();
    }
}

/// RGBA frame -> JPEG (quality 88).
fn jpeg(rgba: &[u8], (w, h): (u32, u32)) -> Option<Vec<u8>> {
    if w == 0 || rgba.len() != (w * h * 4) as usize {
        return None;
    }
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 88)
        .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
        .ok()?;
    Some(out)
}

// ------------------------------------------------------------------ model

#[derive(Clone)]
struct Ev {
    name: String,
    t: f64,
    dur: f64,
    line: usize,
    text: String,
    track: String,
}

#[derive(Clone, Copy, PartialEq)]
enum LogKind {
    Out,
    Info,
    Ok,
    Err,
    Link(usize),
}

struct Export {
    open: bool,
    scene: String,
    q: usize,
    gif: bool,
    path: String,
    w: Option<Worker>,
    progress: f64,
    frames: u64,
    total: Option<f64>,
}

pub struct Studio {
    pub python: String,
    path: Option<PathBuf>,
    text: String,
    saved_text: String,
    scenes: Vec<(String, usize)>,
    pick: Option<String>,
    cursor_line: usize,
    preview: usize,
    spare: Option<Worker>,
    run: Option<Worker>,
    run_scene: String,
    frames: Vec<Vec<u8>>,
    fps: u32,
    cur: i64,
    shown: i64,
    tex: Option<egui::TextureHandle>,
    playing: bool,
    looping: bool,
    last_adv: Instant,
    t_run: Instant,
    events: Vec<Ev>,
    total_t: Option<f64>,
    durations: HashMap<String, f64>,
    console: Vec<(String, LogKind)>,
    error_line: Option<usize>,
    event_line: Option<usize>,
    jump: Option<usize>,
    note: String,
    badge: String,
    drag_tl: bool,
    exp: Export,
    status: Option<String>,
    pub media_dir: String,
    /// the user's LHAPDF set folder ("" = the toy densities), for the worker
    pub pdf_set: String,
}

impl Studio {
    pub fn new(python: String, last_file: &str) -> Self {
        let mut s = Studio {
            python,
            path: None,
            text: NEW_SCENE.to_string(),
            saved_text: NEW_SCENE.to_string(),
            scenes: Vec::new(),
            pick: None,
            cursor_line: 1,
            preview: 0,
            spare: None,
            run: None,
            run_scene: String::new(),
            frames: Vec::new(),
            fps: 15,
            cur: -1,
            shown: -2,
            tex: None,
            playing: false,
            looping: false,
            last_adv: Instant::now(),
            t_run: Instant::now(),
            events: Vec::new(),
            total_t: None,
            durations: HashMap::new(),
            console: Vec::new(),
            error_line: None,
            event_line: None,
            jump: None,
            note: "Ctrl+Enter renders the scene the cursor is in.".into(),
            badge: String::new(),
            drag_tl: false,
            exp: Export { open: false, scene: String::new(), q: 1, gif: false, path: String::new(), w: None,
                          progress: 0.0, frames: 0, total: None },
            status: None,
            media_dir: String::new(),
            pdf_set: String::new(),
        };
        if !last_file.is_empty() && Path::new(last_file).is_file() {
            s.open_file(Path::new(last_file));
        }
        s.parse();
        s
    }

    /// Append a scene (the collider's "Open in Studio") and put the cursor on
    /// it; the file is left unsaved for the user to keep or not.
    pub fn add_scene(&mut self, code: &str) {
        let line = self.text.lines().count() + 3;
        self.text = format!("{}{code}", self.text.trim_end());
        self.parse();
        self.jump = Some(line);
        self.cursor_line = line;
        self.note = "Added a scene that replays the collision. Ctrl+Enter renders it.".into();
    }

    pub fn file(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Start the warm spare worker if there is none (Python and the engine
    /// load while you type).
    pub fn warm(&mut self) {
        if self.spare.is_none() && self.status.is_none() {
            match Worker::start(&self.python) {
                Ok(w) => self.spare = Some(w),
                Err(e) => self.status = Some(e),
            }
        }
    }

    pub fn shutdown(&mut self) {
        self.spare = None;
        self.run = None;
        self.exp.w = None;
    }

    fn log(&mut self, s: impl Into<String>, k: LogKind) {
        let s = s.into();
        for line in s.trim_end_matches('\n').split('\n') {
            self.console.push((line.to_string(), k));
        }
        if self.console.len() > 2000 {
            self.console.drain(..500);
        }
    }

    // ---------------------------------------------------------- files

    fn dirty(&self) -> bool {
        self.text != self.saved_text
    }

    fn open_file(&mut self, p: &Path) {
        match std::fs::read_to_string(p) {
            Ok(t) => {
                self.text = t.replace("\r\n", "\n");
                self.saved_text = self.text.clone();
                self.path = Some(p.to_path_buf());
                self.error_line = None;
                self.event_line = None;
                self.parse();
            }
            Err(e) => self.log(format!("could not open {}: {e}", p.display()), LogKind::Err),
        }
    }

    fn save_to(&mut self, p: &Path) -> bool {
        // keep the file's line endings: CRLF files stay CRLF
        let crlf = std::fs::read(p).map(|b| b.windows(2).any(|w| w == b"\r\n")).unwrap_or(cfg!(windows));
        let body = if crlf { self.text.replace('\n', "\r\n") } else { self.text.clone() };
        match std::fs::write(p, body) {
            Ok(()) => {
                self.saved_text = self.text.clone();
                self.path = Some(p.to_path_buf());
                true
            }
            Err(e) => {
                self.log(format!("could not save {}: {e}", p.display()), LogKind::Err);
                false
            }
        }
    }

    fn save(&mut self) -> bool {
        match self.path.clone() {
            Some(p) => self.save_to(&p),
            None => self.save_as(),
        }
    }

    fn save_as(&mut self) -> bool {
        let mut d = rfd::FileDialog::new().add_filter("Python scene", &["py"]).set_file_name("my_scenes.py");
        if let Some(dir) = self.path.as_ref().and_then(|p| p.parent()) {
            d = d.set_directory(dir);
        }
        match d.save_file() {
            Some(p) => self.save_to(&p),
            None => false,
        }
    }

    fn open_dialog(&mut self) {
        let mut d = rfd::FileDialog::new().add_filter("Python scene", &["py"]);
        if let Some(dir) = self.path.as_ref().and_then(|p| p.parent()) {
            d = d.set_directory(dir);
        }
        if let Some(p) = d.pick_file() {
            self.open_file(&p);
        }
    }

    fn new_file(&mut self) {
        self.text = NEW_SCENE.to_string();
        self.saved_text = String::new();
        self.path = None;
        self.parse();
    }

    /// Scene classes in the text: (name, 1-based line).
    fn parse(&mut self) {
        self.scenes.clear();
        for (i, l) in self.text.lines().enumerate() {
            let Some(rest) = l.strip_prefix("class ") else { continue };
            let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            let bases = rest[name.len()..].trim_start();
            if !name.is_empty() && bases.starts_with('(') && bases.contains("Scene") {
                self.scenes.push((name, i + 1));
            }
        }
    }

    fn scene_at_cursor(&self) -> Option<String> {
        self.scenes.iter().rev().find(|s| s.1 <= self.cursor_line).or(self.scenes.first()).map(|s| s.0.clone())
    }

    fn chosen_scene(&self) -> Option<String> {
        self.pick.clone().filter(|p| self.scenes.iter().any(|s| &s.0 == p)).or_else(|| self.scene_at_cursor())
    }

    /// The editor text in a temporary file (unsaved edits run too).
    fn write_copy(&mut self, sub: &str) -> Option<String> {
        let stem = self.path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "scene".into());
        let dir = std::env::temp_dir().join("hepmation-studio").join(sub);
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join(format!("{stem}.py"));
        match std::fs::write(&p, &self.text) {
            Ok(()) => Some(p.to_string_lossy().to_string()),
            Err(e) => {
                self.log(format!("could not write {}: {e}", p.display()), LogKind::Err);
                None
            }
        }
    }

    fn take_worker(&mut self) -> Option<Worker> {
        let w = self.spare.take().or_else(|| match Worker::start(&self.python) {
            Ok(w) => Some(w),
            Err(e) => {
                self.log(e, LogKind::Err);
                None
            }
        });
        self.warm();
        w
    }

    // ---------------------------------------------------------- run

    fn run(&mut self) {
        self.parse();
        let Some(scene) = self.chosen_scene() else {
            self.log("No Scene subclass in this file yet (class MyScene(Scene): ...).", LogKind::Err);
            return;
        };
        self.run = None;
        self.status = None;
        let Some(script) = self.write_copy("run") else { return };
        let (_, w, h, fps) = PREVIEWS[self.preview];
        let Some(mut wk) = self.take_worker() else { return };
        let display = self.path.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or(script.clone());
        wk.send(&serde_json::json!({"script": script, "display": display, "scene": scene, "mode": "preview",
                                    "size": [w, h], "fps": fps, "pdf": self.pdf_set}));
        self.note = if wk.ready { "Starting…".into() } else { "Starting the simulation…".into() };
        self.run = Some(wk);
        self.run_scene = scene.clone();
        self.frames.clear();
        self.fps = fps;
        self.cur = -1;
        self.shown = -2;
        self.events.clear();
        self.total_t = self.durations.get(&scene).copied();
        self.error_line = None;
        self.event_line = None;
        self.tex = None;
        self.badge.clear();
        self.console.clear();
        self.log(format!("▶ {scene}  ({w}x{h}, {fps} fps)"), LogKind::Info);
        self.t_run = Instant::now();
        self.playing = true;
    }

    fn stop(&mut self) {
        if self.run.take().is_some() {
            self.log("■ stopped", LogKind::Info);
            self.badge.clear();
            if !self.frames.is_empty() {
                self.total_t = Some(self.frames.len() as f64 / self.fps as f64);
            }
        }
        self.playing = false;
    }

    fn poll(&mut self) {
        // the spare: ready, or its errors
        if let Some(sp) = self.spare.as_mut() {
            let mut died = None;
            loop {
                match sp.rx.try_recv() {
                    Ok(Msg::Ready) => sp.ready = true,
                    Ok(Msg::Error(v)) => died = Some(v["msg"].as_str().unwrap_or("error").to_string()),
                    Ok(Msg::Ended) => {
                        died.get_or_insert_with(|| "the background renderer quit while starting".into());
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            if let Some(m) = died {
                self.spare = None;
                self.status = Some(format!(
                    "{m}. Studio needs Python with the hepmation package (pip install hepmation); \
                     set the Python program in Settings."));
            }
        }
        let mut msgs = Vec::new();
        if let Some(w) = self.run.as_mut() {
            loop {
                match w.rx.try_recv() {
                    Ok(m) => msgs.push(m),
                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
                }
            }
        }
        for m in msgs {
            self.run_msg(m);
        }
        let mut emsgs = Vec::new();
        if let Some(w) = self.exp.w.as_mut() {
            while let Ok(m) = w.rx.try_recv() {
                emsgs.push(m);
            }
        }
        for m in emsgs {
            self.exp_msg(m);
        }
    }

    fn run_msg(&mut self, m: Msg) {
        match m {
            Msg::Ready => {
                if let Some(w) = self.run.as_mut() {
                    w.ready = true;
                }
            }
            Msg::Frame(j) => {
                if self.frames.len() < MAX_FRAMES {
                    self.frames.push(j);
                } else {
                    self.log(format!("Preview keeps {MAX_FRAMES} frames; stopping here."), LogKind::Err);
                    self.stop();
                    return;
                }
                self.badge = format!("rendering {:.1} s", self.avail_t());
                if self.frames.len() == 1 {
                    self.note.clear();
                }
            }
            Msg::Started => self.note = "Rendering the first frame…".into(),
            Msg::Event(v) => self.events.push(Ev {
                name: v["name"].as_str().unwrap_or("").into(),
                t: v["t"].as_f64().unwrap_or(0.0),
                dur: v["dur"].as_f64().unwrap_or(0.0),
                line: v["line"].as_u64().unwrap_or(0) as usize,
                text: v["text"].as_str().unwrap_or("").into(),
                track: v["track"].as_str().unwrap_or("actions").into(),
            }),
            Msg::Progress(_) => {}
            Msg::Error(v) => {
                let tb = v["tb"].as_str().filter(|s| !s.is_empty()).or(v["msg"].as_str()).unwrap_or("error").to_string();
                self.log(tb, LogKind::Err);
                if let Some(l) = v["line"].as_u64() {
                    self.log(format!("→ go to line {l}"), LogKind::Link(l as usize));
                    self.error_line = Some(l as usize);
                }
                self.note = v["msg"].as_str().unwrap_or("error").into();
            }
            Msg::Done(v) => {
                let t = self.avail_t();
                if v["ok"].as_bool().unwrap_or(false) {
                    self.durations.insert(self.run_scene.clone(), t);
                    self.log(format!("✓ {}: {t:.1} s of video, {} frames, rendered in {:.1} s", self.run_scene,
                                     self.frames.len(), self.t_run.elapsed().as_secs_f64()), LogKind::Ok);
                }
                self.total_t = Some(t);
                self.badge.clear();
                if let Some(w) = self.run.as_mut() {
                    w.done = true;
                }
                self.run = None;
            }
            Msg::Stderr(l) => self.log(l, LogKind::Out),
            Msg::Ended => {
                if self.run.as_ref().is_some_and(|w| !w.done) {
                    self.log("The renderer quit.", LogKind::Err);
                    self.run = None;
                }
            }
        }
    }

    fn avail_t(&self) -> f64 {
        self.frames.len() as f64 / self.fps.max(1) as f64
    }

    // ---------------------------------------------------------- export

    fn export_open(&mut self) {
        self.parse();
        let Some(scene) = self.chosen_scene() else {
            self.log("No Scene subclass in this file yet.", LogKind::Err);
            return;
        };
        self.exp.scene = scene;
        self.exp.open = true;
        self.export_auto_path();
    }

    fn export_auto_path(&mut self) {
        let (_, tag, ..) = QUALITY[self.exp.q];
        let ext = if self.exp.gif { "gif" } else { "mp4" };
        let stem = self.path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "scene".into());
        let media = if !self.media_dir.is_empty() {
            PathBuf::from(&self.media_dir)
        } else if let Some(dir) = self.path.as_ref().and_then(|p| p.parent()).and_then(|d| d.parent()) {
            dir.join("media")
        } else {
            dirs::video_dir().or_else(dirs::home_dir).unwrap_or_default().join("HEPmation")
        };
        self.exp.path = media.join(&stem).join(format!("{}_{tag}.{ext}", self.exp.scene)).to_string_lossy().to_string();
    }

    fn export_start(&mut self) {
        let Some(script) = self.write_copy("export") else { return };
        let (_, tag, w, h, fps, crf, x264) = QUALITY[self.exp.q];
        let Some(mut wk) = self.take_worker() else { return };
        let display = self.path.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or(script.clone());
        wk.send(&serde_json::json!({"script": script, "display": display, "scene": self.exp.scene, "mode": "export",
                                    "size": [w, h], "fps": fps, "out": self.exp.path, "crf": crf, "x264": x264,
                                    "pdf": self.pdf_set}));
        self.exp.w = Some(wk);
        self.exp.progress = 0.0;
        self.exp.frames = 0;
        self.exp.total = self.durations.get(&self.exp.scene).copied();
        self.log(format!("⇩ exporting {} at {tag} to {}", self.exp.scene, self.exp.path), LogKind::Info);
    }

    fn exp_msg(&mut self, m: Msg) {
        match m {
            Msg::Progress(v) => {
                self.exp.progress = v["t"].as_f64().unwrap_or(0.0);
                self.exp.frames = v["frame"].as_u64().unwrap_or(0);
            }
            Msg::Error(v) => {
                let tb = v["tb"].as_str().filter(|s| !s.is_empty()).or(v["msg"].as_str()).unwrap_or("error").to_string();
                self.log(tb, LogKind::Err);
            }
            Msg::Done(v) => {
                if let Some(p) = v["path"].as_str() {
                    self.log(format!("✓ exported {p}"), LogKind::Ok);
                } else {
                    self.log("export failed", LogKind::Err);
                }
                if let Some(w) = self.exp.w.as_mut() {
                    w.done = true;
                }
                self.exp.w = None;
            }
            Msg::Stderr(l) => self.log(l, LogKind::Out),
            Msg::Ended => {
                if self.exp.w.as_ref().is_some_and(|w| !w.done) {
                    self.log("The export renderer quit.", LogKind::Err);
                    self.exp.w = None;
                }
            }
            _ => {}
        }
    }

    // ---------------------------------------------------------- playback

    fn advance(&mut self) {
        let n = self.frames.len() as i64;
        if !self.playing || n == 0 {
            return;
        }
        let step = 1.0 / self.fps.max(1) as f64;
        if self.last_adv.elapsed().as_secs_f64() < step {
            return;
        }
        self.last_adv = Instant::now();
        if self.cur + 1 < n {
            self.cur += 1;
        } else if self.run.is_none() {
            if self.looping && n > 1 {
                self.cur = 0;
            } else {
                self.playing = false;
            }
        }
    }

    fn seek_t(&mut self, t: f64) {
        if self.frames.is_empty() {
            return;
        }
        self.cur = ((t * self.fps as f64).round() as i64).clamp(0, self.frames.len() as i64 - 1);
    }

    fn toggle_play(&mut self) {
        if self.frames.is_empty() {
            return;
        }
        self.playing = !self.playing;
        if self.playing && self.cur >= self.frames.len() as i64 - 1 && self.run.is_none() {
            self.cur = -1;
        }
    }

    fn show_frame(&mut self, ctx: &egui::Context) {
        if self.cur == self.shown || self.cur < 0 || self.cur as usize >= self.frames.len() {
            return;
        }
        if let Ok(img) = image::load_from_memory_with_format(&self.frames[self.cur as usize], image::ImageFormat::Jpeg) {
            let rgba = img.to_rgba8();
            let ci = egui::ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], rgba.as_raw());
            match self.tex.as_mut() {
                Some(t) => t.set(ci, egui::TextureOptions::LINEAR),
                None => self.tex = Some(ctx.load_texture("studio-frame", ci, egui::TextureOptions::LINEAR)),
            }
        }
        self.shown = self.cur;
        // the director call running at this frame, marked in the editor
        let t = self.cur as f64 / self.fps as f64;
        let mut best: Option<&Ev> = None;
        for e in &self.events {
            if e.t <= t + 1e-6 && (e.track != "time" || e.t + e.dur >= t) && best.is_none_or(|b| e.t >= b.t) {
                best = Some(e);
            }
        }
        self.event_line = best.map(|e| e.line);
    }

    // ---------------------------------------------------------- UI

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.poll();
        self.advance();
        self.show_frame(&ctx);
        if self.run.is_some() || self.exp.w.is_some() || self.playing || self.spare.as_ref().is_some_and(|s| !s.ready) {
            ctx.request_repaint();
        }
        // shortcuts
        let (run, save, open, new) = ui.input_mut(|i| {
            (i.consume_key(Modifiers::COMMAND, Key::Enter), i.consume_key(Modifiers::COMMAND, Key::S),
             i.consume_key(Modifiers::COMMAND, Key::O), i.consume_key(Modifiers::COMMAND, Key::N))
        });
        if run {
            self.run();
        }
        if save {
            self.save();
        }
        if open {
            self.open_dialog();
        }
        if new {
            self.new_file();
        }
        self.toolbar(ui);
        if let Some(s) = self.status.clone() {
            ui.label(RichText::new(s).color(Color32::from_rgb(255, 120, 120)));
        }
        ui.separator();
        let avail = ui.available_size();
        let left_w = (avail.x * 0.46).max(320.0);
        ui.horizontal_top(|ui| {
            ui.allocate_ui(Vec2::new(left_w, avail.y), |ui| {
                ui.vertical(|ui| {
                    let ed_h = (avail.y - 170.0).max(120.0);
                    self.editor(ui, ed_h);
                    ui.separator();
                    self.console_ui(ui);
                });
            });
            ui.separator();
            ui.vertical(|ui| {
                let tl_h = 20.0 + 17.0 * TRACKS.len() as f32 + 8.0;
                let view_h = (ui.available_height() - tl_h - 40.0).max(100.0);
                self.viewer(ui, view_h);
                self.transport(ui);
                self.timeline(ui, tl_h);
            });
        });
        self.export_window(&ctx);
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let name = self.path.as_ref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "untitled.py".into());
            ui.label(RichText::new(format!("{name}{}", if self.dirty() { " •" } else { "" })).strong().color(Color32::WHITE));
            if ui.button("New").on_hover_text("Ctrl+N").clicked() {
                self.new_file();
            }
            if ui.button("Open…").on_hover_text("Ctrl+O").clicked() {
                self.open_dialog();
            }
            if ui.button("Save").on_hover_text("Ctrl+S").clicked() {
                self.save();
            }
            if ui.button("Save as…").clicked() {
                self.save_as();
            }
            ui.separator();
            let cur = self.chosen_scene().unwrap_or_else(|| "(no scene)".into());
            let lab = if self.pick.is_some() { cur.clone() } else { format!("{cur} (at cursor)") };
            egui::ComboBox::from_id_salt("studio-scene").selected_text(lab).show_ui(ui, |ui| {
                if ui.selectable_label(self.pick.is_none(), "Scene at the cursor").clicked() {
                    self.pick = None;
                }
                for (s, _) in self.scenes.clone() {
                    if ui.selectable_label(self.pick.as_deref() == Some(&s), &s).clicked() {
                        self.pick = Some(s);
                    }
                }
            });
            egui::ComboBox::from_id_salt("studio-preview").selected_text(PREVIEWS[self.preview].0).width(80.0)
                .show_ui(ui, |ui| {
                    for (i, p) in PREVIEWS.iter().enumerate() {
                        ui.selectable_value(&mut self.preview, i, p.0);
                    }
                });
            if ui.button(RichText::new("▶ Run").strong()).on_hover_text("Ctrl+Enter: render the scene").clicked() {
                self.run();
            }
            if ui.add_enabled(self.run.is_some(), egui::Button::new("■ Stop")).clicked() {
                self.stop();
            }
            if ui.button("Export…").clicked() {
                self.export_open();
            }
            if let Some(w) = &self.exp.w {
                let _ = w;
                let frac = self.exp.total.map(|t| (self.exp.progress / t.max(1e-6)) as f32);
                let mut pb = egui::ProgressBar::new(frac.unwrap_or(0.0).min(1.0)).desired_width(140.0)
                    .text(format!("export {:.1} s", self.exp.progress));
                if frac.is_none() {
                    pb = pb.animate(true);
                }
                ui.add(pb);
                if ui.small_button("Cancel").clicked() {
                    self.exp.w = None;
                    self.log("export cancelled", LogKind::Info);
                }
            }
            if self.spare.as_ref().is_some_and(|s| !s.ready) {
                ui.label(RichText::new("starting Python…").small().color(MUTE));
            }
        });
    }

    fn editor(&mut self, ui: &mut egui::Ui, h: f32) {
        let id = egui::Id::unique("studio-editor");
        let marks = (self.error_line, self.event_line);
        let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
            let mut job = highlight(buf.as_str(), marks);
            job.wrap.max_width = wrap;
            ui.fonts_mut(|f| f.layout_job(job))
        };
        // Tab and Shift+Tab: indent by four spaces
        let focused = ui.memory(|m| m.has_focus(id));
        let (tab, untab) = if focused {
            ui.input_mut(|i| (i.consume_key(Modifiers::NONE, Key::Tab), i.consume_key(Modifiers::SHIFT, Key::Tab)))
        } else {
            (false, false)
        };
        if tab || untab {
            if let Some(mut st) = egui::TextEdit::load_state(ui.ctx(), id) {
                if let Some(r) = st.cursor.char_range() {
                    let c = r.primary.index.0;
                    let line_start = self.char_line_start(c);
                    let bi = byte_at(&self.text, line_start);
                    if tab {
                        self.text.insert_str(bi, "    ");
                        st.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(c + 4))));
                    } else {
                        let n = self.text[bi..].chars().take(4).take_while(|ch| *ch == ' ').count();
                        self.text.replace_range(bi..bi + n, "");
                        st.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(c.saturating_sub(n).max(line_start)))));
                    }
                    st.store(ui.ctx(), id);
                }
            }
        }
        if let Some(line) = self.jump {
            if let Some(mut st) = egui::TextEdit::load_state(ui.ctx(), id) {
                let c = self.line_char(line);
                st.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(c))));
                st.store(ui.ctx(), id);
            }
        }
        let gutter = 40.0;
        let mut scroll_to = None;
        egui::ScrollArea::vertical().id_salt("studio-editor-scroll").max_height(h).min_scrolled_height(h)
            .auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    let (gr, _) = ui.allocate_exact_size(Vec2::new(gutter, 0.0), Sense::hover());
                    let out = egui::TextEdit::multiline(&mut self.text)
                        .id(id)
                        .font(egui::TextStyle::Monospace)
                        .code_editor()
                        .desired_width(f32::INFINITY)
                        .desired_rows(((h / 15.0) as usize).max(8))
                        .layouter(&mut layouter)
                        .show(ui);
                    if out.response.response.changed() {
                        self.parse();
                    }
                    if let Some(r) = out.cursor_range {
                        self.cursor_line = self.text.chars().take(r.primary.index.0).filter(|c| *c == '\n').count() + 1;
                    }
                    // line numbers
                    let p = ui.painter();
                    let mut line = 1;
                    let mut new_par = true;
                    for pr in &out.galley.rows {
                        let y = out.galley_pos.y + pr.pos.y;
                        if new_par {
                            let col = if Some(line) == self.error_line { Color32::from_rgb(255, 120, 120) } else { Color32::from_gray(90) };
                            p.text(egui::pos2(gr.left() + gutter - 6.0, y), egui::Align2::RIGHT_TOP, line.to_string(),
                                   FontId::monospace(12.0), col);
                            if self.jump == Some(line) {
                                scroll_to = Some(egui::Rect::from_min_size(egui::pos2(gr.left(), y - 60.0), Vec2::new(10.0, 140.0)));
                            }
                        }
                        new_par = pr.ends_with_newline;
                        if pr.ends_with_newline {
                            line += 1;
                        }
                    }
                });
                if let Some(r) = scroll_to {
                    ui.scroll_to_rect(r, Some(egui::Align::Center));
                }
            });
        if scroll_to.is_some() || self.jump.is_some() {
            self.jump = None;
        }
    }

    /// char index of the start of 1-based line `line`
    fn line_char(&self, line: usize) -> usize {
        let mut c = 0;
        for (i, l) in self.text.split('\n').enumerate() {
            if i + 1 == line {
                return c;
            }
            c += l.chars().count() + 1;
        }
        c.min(self.text.chars().count())
    }

    fn char_line_start(&self, c: usize) -> usize {
        let before: Vec<char> = self.text.chars().take(c).collect();
        before.iter().rposition(|ch| *ch == '\n').map_or(0, |p| p + 1)
    }

    fn console_ui(&mut self, ui: &mut egui::Ui) {
        let mut goto = None;
        egui::ScrollArea::vertical().id_salt("studio-console").max_height(150.0).min_scrolled_height(150.0)
            .stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                for (t, k) in &self.console {
                    let col = match k {
                        LogKind::Out => Color32::from_gray(200),
                        LogKind::Info => Color32::from_rgb(143, 155, 255),
                        LogKind::Ok => Color32::from_rgb(120, 230, 150),
                        LogKind::Err => Color32::from_rgb(255, 130, 130),
                        LogKind::Link(_) => Color32::from_rgb(255, 210, 63),
                    };
                    let rt = RichText::new(t).monospace().size(12.0).color(col);
                    if let LogKind::Link(l) = k {
                        if ui.link(rt).clicked() {
                            goto = Some(*l);
                        }
                    } else {
                        ui.label(rt);
                    }
                }
            });
        if let Some(l) = goto {
            self.jump = Some(l);
        }
    }

    fn viewer(&mut self, ui: &mut egui::Ui, h: f32) {
        let w = ui.available_width();
        let (_, pw, ph, _) = PREVIEWS[self.preview];
        let aspect = pw as f32 / ph as f32;
        let (vw, vh) = if w / h > aspect { (h * aspect, h) } else { (w, w / aspect) };
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, Color32::BLACK);
        let r = egui::Rect::from_center_size(rect.center(), Vec2::new(vw, vh));
        if let Some(t) = &self.tex {
            p.image(t.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
        }
        if !self.note.is_empty() {
            p.text(rect.center(), egui::Align2::CENTER_CENTER, &self.note, FontId::proportional(16.0), MUTE);
        }
        if !self.badge.is_empty() {
            p.text(rect.right_top() + Vec2::new(-8.0, 8.0), egui::Align2::RIGHT_TOP, &self.badge, FontId::proportional(13.0),
                   Color32::from_rgb(255, 210, 63));
        }
        if resp.clicked() {
            self.toggle_play();
        }
    }

    fn transport(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button(if self.playing { "❚❚" } else { "▶" }).clicked() {
                self.toggle_play();
            }
            ui.checkbox(&mut self.looping, "Loop");
            let t = self.cur.max(0) as f64 / self.fps.max(1) as f64;
            let tot = match self.total_t {
                Some(t) => format!("{t:.2} s"),
                None => format!("{:.1} s so far", self.avail_t()),
            };
            ui.label(RichText::new(format!("{t:6.2} s  / {tot}")).monospace().color(MUTE));
        });
    }

    fn timeline(&mut self, ui: &mut egui::Ui, h: f32) {
        const GUT: f32 = 64.0;
        const RULER: f32 = 20.0;
        const ROW: f32 = 17.0;
        let w = ui.available_width();
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, Color32::from_rgb(13, 14, 21));
        let span = self.total_t.unwrap_or(0.0).max(self.avail_t())
            .max(self.events.iter().map(|e| e.t + e.dur).fold(0.0, f64::max)).max(5.0);
        let x_of = |t: f64| rect.left() + GUT + (w - GUT - 10.0) * (t / span) as f32;
        let t_of = |x: f32| (((x - rect.left() - GUT) / (w - GUT - 10.0).max(1.0)) as f64 * span).max(0.0);
        p.rect_filled(egui::Rect::from_min_max(egui::pos2(rect.left() + GUT, rect.top()), egui::pos2(x_of(self.avail_t()), rect.top() + RULER)),
                      0.0, Color32::from_rgb(36, 40, 64));
        let step = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0].into_iter()
            .find(|s| (w - GUT) as f64 / span * s > 46.0).unwrap_or(300.0);
        let mut k = 0.0;
        while k * step <= span + 1e-6 {
            let x = x_of(k * step);
            p.line_segment([egui::pos2(x, rect.top() + RULER - 5.0), egui::pos2(x, rect.top() + RULER)],
                           (1.0, Color32::from_rgb(90, 94, 120)));
            p.text(egui::pos2(x + 3.0, rect.top() + 2.0), egui::Align2::LEFT_TOP, format!("{}s", k * step),
                   FontId::proportional(10.0), Color32::from_rgb(90, 94, 120));
            k += 1.0;
        }
        let row_of = |tr: &str| TRACKS.iter().position(|t| t.0 == tr).unwrap_or(3);
        for (i, (_, name, _)) in TRACKS.iter().enumerate() {
            let y = rect.top() + RULER + 4.0 + i as f32 * ROW;
            if i % 2 == 0 {
                p.rect_filled(egui::Rect::from_min_size(egui::pos2(rect.left(), y), Vec2::new(w, ROW)), 0.0,
                              Color32::from_rgb(17, 19, 28));
            }
            p.text(egui::pos2(rect.left() + 6.0, y + ROW / 2.0), egui::Align2::LEFT_CENTER, *name, FontId::proportional(12.0),
                   Color32::from_rgb(130, 134, 160));
        }
        let bar = |e: &Ev| {
            let y = rect.top() + RULER + 4.0 + row_of(&e.track) as f32 * ROW;
            let x0 = x_of(e.t);
            let x1 = (x0 + 5.0).max(x_of(e.t + e.dur));
            egui::Rect::from_min_max(egui::pos2(x0, y + 2.0), egui::pos2(x1, y + ROW - 2.0))
        };
        for e in &self.events {
            let r = bar(e);
            let c = TRACKS[row_of(&e.track)].2;
            if e.dur <= 0.0 {
                let (cx, cy) = (r.left() + 2.5, r.center().y);
                p.add(egui::Shape::convex_polygon(
                    vec![egui::pos2(cx, cy - 5.0), egui::pos2(cx + 4.0, cy), egui::pos2(cx, cy + 5.0), egui::pos2(cx - 4.0, cy)],
                    c, egui::Stroke::NONE));
                continue;
            }
            let fill = Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), if e.track == "time" { 70 } else { 110 });
            p.rect(r, 3.0, fill, (1.0, c), egui::StrokeKind::Inside);
            if r.width() > 40.0 && e.track != "time" {
                let lab = if e.track == "text" {
                    e.text.split_once('(').map(|x| x.1.trim_start_matches(['\'', '"'])).unwrap_or(&e.text).to_string()
                } else {
                    e.name.clone()
                };
                let max_chars = ((r.width() - 6.0) / 6.0) as usize;
                let lab: String = if lab.chars().count() > max_chars { lab.chars().take(max_chars.saturating_sub(1)).chain(['…']).collect() } else { lab };
                p.text(egui::pos2(r.left() + 4.0, r.center().y), egui::Align2::LEFT_CENTER, lab, FontId::proportional(11.0),
                       Color32::from_rgb(240, 240, 245));
            }
        }
        // playhead
        let x = x_of(self.cur.max(0) as f64 / self.fps.max(1) as f64);
        p.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())], (1.5, Color32::WHITE));
        p.add(egui::Shape::convex_polygon(
            vec![egui::pos2(x - 5.0, rect.top()), egui::pos2(x + 5.0, rect.top()), egui::pos2(x, rect.top() + 7.0)],
            Color32::WHITE, egui::Stroke::NONE));
        // input
        let hit = |pos: egui::Pos2| -> Option<Ev> {
            if pos.y <= rect.top() + RULER {
                return None;
            }
            let mut best: Option<&Ev> = None;
            for e in &self.events {
                if bar(e).expand2(Vec2::new(2.0, 1.0)).contains(pos) && best.is_none_or(|b| e.dur < b.dur) {
                    best = Some(e);
                }
            }
            best.cloned()
        };
        if let Some(pos) = resp.hover_pos() {
            if let Some(e) = hit(pos) {
                let d = if e.dur > 0.0 { format!(" for {:.2} s", e.dur) } else { String::new() };
                resp.clone().on_hover_text(format!("{:.2} s{d}, line {}\n{}", e.t, e.line, e.text));
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        }
        if resp.drag_started() {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.drag_tl = hit(pos).is_none();
            }
        }
        if resp.clicked() || (resp.dragged() && self.drag_tl) {
            if let Some(pos) = resp.interact_pointer_pos() {
                match hit(pos).filter(|_| resp.clicked()) {
                    Some(e) => {
                        self.seek_t(e.t);
                        if e.line > 0 {
                            self.jump = Some(e.line);
                            self.event_line = Some(e.line);
                        }
                    }
                    None => self.seek_t(t_of(pos.x)),
                }
            }
        }
        if resp.drag_stopped() {
            self.drag_tl = false;
        }
    }

    fn export_window(&mut self, ctx: &egui::Context) {
        if !self.exp.open {
            return;
        }
        let mut open = true;
        let mut start = false;
        let mut repath = false;
        egui::Window::new("Export video").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
            egui::Grid::new("exp").num_columns(2).show(ui, |ui| {
                ui.label("Scene");
                egui::ComboBox::from_id_salt("exp-scene").selected_text(self.exp.scene.clone()).show_ui(ui, |ui| {
                    for (s, _) in self.scenes.clone() {
                        repath |= ui.selectable_value(&mut self.exp.scene, s.clone(), &s).changed();
                    }
                });
                ui.end_row();
                ui.label("Quality");
                egui::ComboBox::from_id_salt("exp-q").selected_text(QUALITY[self.exp.q].1).show_ui(ui, |ui| {
                    for (i, q) in QUALITY.iter().enumerate() {
                        repath |= ui.selectable_value(&mut self.exp.q, i, format!("{} ({}x{}, {} fps)", q.1, q.2, q.3, q.4)).changed();
                    }
                });
                ui.end_row();
                ui.label("Format");
                ui.horizontal(|ui| {
                    repath |= ui.radio_value(&mut self.exp.gif, false, "MP4 (H.264)").changed();
                    repath |= ui.radio_value(&mut self.exp.gif, true, "GIF").changed();
                });
                ui.end_row();
                ui.label("File");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.exp.path).desired_width(360.0));
                    if ui.button("…").clicked() {
                        let ext = if self.exp.gif { "gif" } else { "mp4" };
                        if let Some(p) = rfd::FileDialog::new().add_filter("Video", &[ext]).save_file() {
                            self.exp.path = p.to_string_lossy().to_string();
                        }
                    }
                });
                ui.end_row();
            });
            ui.add_space(6.0);
            if ui.add_enabled(self.exp.w.is_none(), egui::Button::new("Export")).clicked() {
                start = true;
            }
        });
        if repath {
            self.export_auto_path();
        }
        if start {
            self.export_start();
            open = false;
        }
        self.exp.open = open;
    }
}

fn byte_at(s: &str, char_idx: usize) -> usize {
    s.char_indices().nth(char_idx).map_or(s.len(), |(b, _)| b)
}

// ------------------------------------------------------------------ highlighting

const KEYWORDS: &[&str] = &["False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
    "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield"];

/// Python syntax colors, with the error line and the line of the director call
/// at the playhead marked.
fn highlight(text: &str, (err, ev): (Option<usize>, Option<usize>)) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let font = FontId::monospace(13.0);
    let c_def = Color32::from_rgb(220, 222, 235);
    let c_kw = Color32::from_rgb(200, 150, 255);
    let c_str = Color32::from_rgb(160, 220, 140);
    let c_com = Color32::from_rgb(110, 116, 140);
    let c_num = Color32::from_rgb(255, 190, 120);
    let c_self = Color32::from_rgb(110, 200, 255);
    let c_call = Color32::from_rgb(255, 210, 120);
    let bg_err = Color32::from_rgb(70, 24, 28);
    let bg_ev = Color32::from_rgb(28, 36, 70);
    for (li, line) in text.split_inclusive('\n').enumerate() {
        let ln = li + 1;
        let bg = if Some(ln) == err { bg_err } else if Some(ln) == ev { bg_ev } else { Color32::TRANSPARENT };
        let fmt = |c: Color32| egui::TextFormat { font_id: font.clone(), color: c, background: bg, ..Default::default() };
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        let mut prev_dot = false;
        while i < chars.len() {
            let c = chars[i];
            let start = i;
            let color;
            if c == '#' {
                i = chars.len();
                if chars.last() == Some(&'\n') {
                    i -= 1;
                }
                color = c_com;
            } else if c == '\'' || c == '"' {
                let triple = i + 2 < chars.len() && chars[i + 1] == c && chars[i + 2] == c;
                i += if triple { 3 } else { 1 };
                while i < chars.len() && chars[i] != '\n' {
                    if chars[i] == '\\' {
                        i += 2;
                        continue;
                    }
                    if chars[i] == c {
                        if triple {
                            if i + 2 < chars.len() && chars[i + 1] == c && chars[i + 2] == c {
                                i += 3;
                                break;
                            }
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
                i = i.min(chars.len());
                color = c_str;
            } else if c.is_ascii_digit() {
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_') {
                    i += 1;
                }
                color = c_num;
            } else if c.is_alphabetic() || c == '_' {
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let w: String = chars[start..i].iter().collect();
                color = if KEYWORDS.contains(&w.as_str()) {
                    c_kw
                } else if w == "self" {
                    c_self
                } else if prev_dot && chars.get(i) == Some(&'(') {
                    c_call
                } else {
                    c_def
                };
            } else {
                i += 1;
                color = c_def;
            }
            prev_dot = c == '.';
            let s: String = chars[start..i].iter().collect();
            job.append(&s, 0.0, fmt(color));
        }
    }
    if text.is_empty() {
        job.append("", 0.0, egui::TextFormat { font_id: font, ..Default::default() });
    }
    job
}

#[allow(dead_code)]
fn _arc(_: Arc<()>) {}
