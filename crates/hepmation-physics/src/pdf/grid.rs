//! Parton densities on an (x, Q) grid in the LHAPDF 6 "lhagrid1" layout, with
//! log-bicubic interpolation; reading and writing sets in that format.
//!
//! The reader is our own (MODEL.md section 15.4): it needs no LHAPDF code.
//! A set is a folder `NAME/` holding `NAME.info` (YAML metadata) and member
//! files `NAME_0000.dat` (the central member, the only one read here). A
//! member file is a header, then one block per subgrid, each block
//!
//! ```text
//! x knots
//! Q knots (GeV)
//! flavor ids (PDG; 21 or 0 the gluon)
//! one row per (x, Q) knot, Q running fastest: x f(x, Q) for each flavor
//! ---
//! ```
//!
//! Subgrids split the Q range at the heavy-quark thresholds; at a shared knot
//! the upper subgrid is used.

use std::path::{Path, PathBuf};

/// Flavor slots: index = PDG id + 6 for quarks (−6..6), the gluon at 6.
pub const NFL: usize = 13;
pub const G: usize = 6;

pub fn slot(pid: i32) -> Option<usize> {
    match pid {
        21 | 0 => Some(G),
        -6..=6 => Some((pid + 6) as usize),
        _ => None,
    }
}

/// One subgrid: knots in ln x and ln Q², values x f per knot.
#[derive(Clone, Debug)]
pub struct SubGrid {
    pub x: Vec<f64>,
    pub q: Vec<f64>,
    lx: Vec<f64>,
    lq2: Vec<f64>,
    /// index ix · nq + iq
    pub v: Vec<[f64; NFL]>,
}

impl SubGrid {
    pub fn new(x: Vec<f64>, q: Vec<f64>, v: Vec<[f64; NFL]>) -> Result<SubGrid, String> {
        if x.len() < 2 || q.is_empty() || v.len() != x.len() * q.len() {
            return Err(format!("subgrid shape: {} x knots, {} Q knots, {} rows", x.len(), q.len(), v.len()));
        }
        if x.windows(2).any(|w| w[1] <= w[0]) || q.windows(2).any(|w| w[1] <= w[0]) || x[0] <= 0.0 || q[0] <= 0.0 {
            return Err("knots must be positive and increasing".into());
        }
        let lx = x.iter().map(|v| v.ln()).collect();
        let lq2 = q.iter().map(|v| 2.0 * v.ln()).collect();
        Ok(SubGrid { x, q, lx, lq2, v })
    }

    fn at(&self, ix: usize, iq: usize) -> &[f64; NFL] {
        &self.v[ix * self.q.len() + iq]
    }

    /// cubic Hermite in ln x at Q knot iq, x between knots ix and ix + 1
    fn in_x(&self, ix: usize, iq: usize, lx: f64) -> [f64; NFL] {
        let n = self.x.len();
        let (t0, t1) = (self.lx[ix], self.lx[ix + 1]);
        let h = t1 - t0;
        let s = (lx - t0) / h;
        let (h00, h10, h01, h11) = hermite(s);
        let (v0, v1) = (self.at(ix, iq), self.at(ix + 1, iq));
        let mut out = [0.0; NFL];
        for f in 0..NFL {
            let d0 = ddx(&self.lx, |k| self.at(k, iq)[f], ix, n);
            let d1 = ddx(&self.lx, |k| self.at(k, iq)[f], ix + 1, n);
            out[f] = h00 * v0[f] + h10 * h * d0 + h01 * v1[f] + h11 * h * d1;
        }
        out
    }

    /// log-bicubic interpolation, x and Q² inside the subgrid
    fn eval(&self, lx: f64, lq2: f64) -> [f64; NFL] {
        let ix = bracket(&self.lx, lx);
        let nq = self.q.len();
        if nq == 1 {
            return self.in_x(ix, 0, lx);
        }
        let iq = bracket(&self.lq2, lq2);
        // the x-interpolated rows at Q knots iq − 1 .. iq + 2 (where they exist)
        let lo = iq.saturating_sub(1);
        let hi = (iq + 2).min(nq - 1);
        let rows: Vec<[f64; NFL]> = (lo..=hi).map(|k| self.in_x(ix, k, lx)).collect();
        let kq: Vec<f64> = self.lq2[lo..=hi].to_vec();
        let j = iq - lo;
        let m = rows.len();
        let (t0, t1) = (kq[j], kq[j + 1]);
        let h = t1 - t0;
        let (h00, h10, h01, h11) = hermite((lq2 - t0) / h);
        let mut out = [0.0; NFL];
        for f in 0..NFL {
            let d0 = ddx(&kq, |k| rows[k][f], j, m);
            let d1 = ddx(&kq, |k| rows[k][f], j + 1, m);
            out[f] = h00 * rows[j][f] + h10 * h * d0 + h01 * rows[j + 1][f] + h11 * h * d1;
        }
        out
    }
}

fn hermite(s: f64) -> (f64, f64, f64, f64) {
    let (s2, s3) = (s * s, s * s * s);
    (2.0 * s3 - 3.0 * s2 + 1.0, s3 - 2.0 * s2 + s, -2.0 * s3 + 3.0 * s2, s3 - s2)
}

/// the derivative at knot i: the mean of the two neighboring slopes (one
/// slope at an edge), as LHAPDF's bicubic interpolator takes it
fn ddx(t: &[f64], v: impl Fn(usize) -> f64, i: usize, n: usize) -> f64 {
    if i == 0 {
        (v(1) - v(0)) / (t[1] - t[0])
    } else if i == n - 1 {
        (v(i) - v(i - 1)) / (t[i] - t[i - 1])
    } else {
        0.5 * ((v(i + 1) - v(i)) / (t[i + 1] - t[i]) + (v(i) - v(i - 1)) / (t[i] - t[i - 1]))
    }
}

/// k with t[k] <= v < t[k + 1], clamped to 0 .. len − 2
fn bracket(t: &[f64], v: f64) -> usize {
    let n = t.len();
    let k = t.partition_point(|&a| a <= v);
    k.saturating_sub(1).min(n - 2)
}

/// A whole member: subgrids in increasing Q.
#[derive(Clone, Debug)]
pub struct Grid {
    pub subs: Vec<SubGrid>,
}

impl Grid {
    pub fn new(subs: Vec<SubGrid>) -> Result<Grid, String> {
        if subs.is_empty() {
            return Err("no subgrids".into());
        }
        Ok(Grid { subs })
    }

    pub fn x_min(&self) -> f64 {
        self.subs.iter().map(|s| s.x[0]).fold(f64::INFINITY, f64::min)
    }
    pub fn q_min(&self) -> f64 {
        self.subs[0].q[0]
    }
    pub fn q_max(&self) -> f64 {
        *self.subs.last().unwrap().q.last().unwrap()
    }

    fn sub(&self, q2: f64) -> &SubGrid {
        let lq = 0.5 * q2.ln();
        for (k, s) in self.subs.iter().enumerate() {
            let top = s.q.last().unwrap().ln();
            if lq < top || k == self.subs.len() - 1 {
                return s;
            }
        }
        self.subs.last().unwrap()
    }

    /// x f(x, Q²) of every flavor slot. Q² outside the grid is frozen at its
    /// edge; below the smallest x knot each density continues as the power
    /// law through the two smallest knots; x ≥ 1 gives zero.
    pub fn xfx_all(&self, x: f64, q2: f64) -> [f64; NFL] {
        if !(x > 0.0) || x >= 1.0 {
            return [0.0; NFL];
        }
        let q2 = q2.clamp(self.q_min().powi(2), self.q_max().powi(2));
        let s = self.sub(q2);
        let lq2 = q2.ln().clamp(s.lq2[0], *s.lq2.last().unwrap());
        let lx = x.ln();
        if lx >= s.lx[0] {
            return s.eval(lx.min(*s.lx.last().unwrap()), lq2);
        }
        let (a, b) = (s.eval(s.lx[0], lq2), s.eval(s.lx[1], lq2));
        let mut out = [0.0; NFL];
        for f in 0..NFL {
            out[f] = if a[f] > 0.0 && b[f] > 0.0 {
                let p = (b[f] / a[f]).ln() / (s.lx[1] - s.lx[0]);
                a[f] * (p * (lx - s.lx[0])).exp()
            } else {
                a[f]
            };
        }
        out
    }

    pub fn xfx(&self, pid: i32, x: f64, q2: f64) -> f64 {
        slot(pid).map_or(0.0, |k| self.xfx_all(x, q2)[k])
    }
}

/// The metadata of a set we use: from NAME.info.
#[derive(Clone, Debug, Default)]
pub struct Info {
    pub name: String,
    pub desc: String,
    pub reference: String,
    pub authors: String,
    pub order_qcd: Option<i64>,
    pub alpha_s_mz: Option<f64>,
    pub format: String,
}

/// The value of a top-level `Key: value` line of the .info YAML (quotes
/// stripped; a value continued on indented lines is joined).
fn yaml_value(text: &str, key: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    for (k, l) in lines.iter().enumerate() {
        if l.starts_with(' ') || l.starts_with('\t') {
            continue;
        }
        let Some(rest) = l.strip_prefix(key).and_then(|r| r.strip_prefix(':')) else { continue };
        let mut v = rest.trim().to_string();
        for m in &lines[k + 1..] {
            if m.starts_with(' ') || m.starts_with('\t') {
                v.push(' ');
                v.push_str(m.trim());
            } else {
                break;
            }
        }
        let v = v.trim();
        let v = v.strip_prefix('"').and_then(|s| s.strip_suffix('"')).or_else(|| {
            v.strip_prefix('\'').and_then(|s| s.strip_suffix('\''))
        }).unwrap_or(v);
        return Some(v.trim().to_string());
    }
    None
}

pub fn parse_info(name: &str, text: &str) -> Info {
    Info {
        name: name.to_string(),
        desc: yaml_value(text, "SetDesc").unwrap_or_default(),
        reference: yaml_value(text, "Reference").unwrap_or_default(),
        authors: yaml_value(text, "Authors").unwrap_or_default(),
        order_qcd: yaml_value(text, "OrderQCD").and_then(|v| v.parse().ok()),
        alpha_s_mz: yaml_value(text, "AlphaS_MZ").and_then(|v| v.parse().ok()),
        format: yaml_value(text, "Format").unwrap_or_else(|| "lhagrid1".into()),
    }
}

fn floats(line: &str) -> Result<Vec<f64>, String> {
    line.split_whitespace()
        .map(|t| t.replace(['D', 'd'], "e").parse::<f64>().map_err(|_| format!("not a number: {t}")))
        .collect()
}

/// Parse an lhagrid1 member file.
pub fn parse_member(text: &str) -> Result<Grid, String> {
    let mut blocks = text.split("\n---").map(|b| b.trim_matches(|c| c == '\n' || c == '\r' || c == ' '));
    // the header (PdfType, Format, ...) comes first
    let head = blocks.next().unwrap_or("");
    if let Some(f) = yaml_value(head, "Format") {
        if f != "lhagrid1" {
            return Err(format!("member format '{f}' is not supported (only lhagrid1)"));
        }
    }
    let mut subs = Vec::new();
    for b in blocks {
        let mut lines = b.lines().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with('#'));
        let Some(lx) = lines.next() else { continue };
        let x = floats(lx)?;
        let q = floats(lines.next().ok_or("subgrid without Q knots")?)?;
        let ids: Vec<i32> = floats(lines.next().ok_or("subgrid without flavors")?)?.iter().map(|&v| v as i32).collect();
        let mut v = Vec::with_capacity(x.len() * q.len());
        for l in lines {
            let r = floats(l)?;
            if r.len() != ids.len() {
                return Err(format!("row with {} values for {} flavors", r.len(), ids.len()));
            }
            let mut row = [0.0; NFL];
            for (k, &id) in ids.iter().enumerate() {
                if let Some(s) = slot(id) {
                    row[s] = r[k];
                }
            }
            v.push(row);
        }
        subs.push(SubGrid::new(x, q, v)?);
    }
    Grid::new(subs)
}

/// Find NAME.info and NAME_0000.dat from a path the user chose: the set
/// folder, its .info file or one of its member files.
pub fn locate(path: &Path) -> Result<(String, PathBuf, PathBuf), String> {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let mut name = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if !dir.join(format!("{name}.info")).is_file() {
        // the folder may have been renamed: take the one .info inside
        let infos: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "info"))
            .collect();
        if infos.len() != 1 {
            return Err(format!("{} is not an LHAPDF set folder (no single .info file in it)", dir.display()));
        }
        name = infos[0].file_stem().unwrap().to_string_lossy().to_string();
    }
    let info = dir.join(format!("{name}.info"));
    let dat = dir.join(format!("{name}_0000.dat"));
    if !dat.is_file() {
        return Err(format!("{} has no central member {name}_0000.dat", dir.display()));
    }
    Ok((name, info, dat))
}

/// Read a set's metadata and central member.
pub fn read_set(path: &Path) -> Result<(Info, Grid), String> {
    let (name, info, dat) = locate(path)?;
    let it = std::fs::read_to_string(&info).map_err(|e| format!("cannot read {}: {e}", info.display()))?;
    let inf = parse_info(&name, &it);
    if inf.format != "lhagrid1" {
        return Err(format!("{name}: format '{}' is not supported (only lhagrid1)", inf.format));
    }
    let dt = std::fs::read_to_string(&dat).map_err(|e| format!("cannot read {}: {e}", dat.display()))?;
    let g = parse_member(&dt).map_err(|e| format!("{name}: {e}"))?;
    Ok((inf, g))
}

/// Write a grid as an lhagrid1 set NAME in dir/NAME (flavors −5..5 and the
/// gluon), to compare with other programs.
pub fn write_set(dir: &Path, name: &str, desc: &str, g: &Grid, alpha_s_mz: f64) -> std::io::Result<PathBuf> {
    use std::fmt::Write;
    let d = dir.join(name);
    std::fs::create_dir_all(&d)?;
    let ids: [i32; 11] = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 21];
    let info = format!(
        "SetDesc: \"{desc}\"\nAuthors: HEPmation\nReference: HEPmation MODEL.md section 15.4\nFormat: lhagrid1\n\
         DataVersion: 1\nNumMembers: 1\nParticle: 2212\nFlavors: [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 21]\n\
         OrderQCD: 0\nAlphaS_MZ: {alpha_s_mz}\nXMin: {:e}\nXMax: 1\nQMin: {}\nQMax: {}\n",
        g.x_min(), g.q_min(), g.q_max());
    std::fs::write(d.join(format!("{name}.info")), info)?;
    let mut s = String::from("PdfType: central\nFormat: lhagrid1\n---\n");
    for sg in &g.subs {
        let j = |v: &[f64]| v.iter().map(|a| format!("{a:.8e}")).collect::<Vec<_>>().join(" ");
        writeln!(s, "{}", j(&sg.x)).unwrap();
        writeln!(s, "{}", j(&sg.q)).unwrap();
        writeln!(s, "{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
        for ix in 0..sg.x.len() {
            for iq in 0..sg.q.len() {
                let r = sg.at(ix, iq);
                let row: Vec<String> = ids.iter().map(|&i| format!("{:.8e}", r[slot(i).unwrap()])).collect();
                writeln!(s, "{}", row.join(" ")).unwrap();
            }
        }
        s.push_str("---\n");
    }
    std::fs::write(d.join(format!("{name}_0000.dat")), s)?;
    Ok(d)
}
