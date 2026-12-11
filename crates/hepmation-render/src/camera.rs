//! The camera: how the 3D box is turned into the 2D stage.
//!
//! The front camera (yaw 0, pitch 0, flat) is the original view: world x
//! right, y down, z toward the viewer, the periodic box wrapping at its
//! edges. Every other camera turns the scene about a target point (the box
//! center unless set), unwrapped around that point, and can add perspective.
//! Points are projected into "plane" coordinates in world units, so the rest
//! of the renderer (px = plane * px_per_unit, pan and zoom) is unchanged, and
//! into a depth in [0, D) that drives the depth shading and draw order the
//! same way z does in the front view.

/// A camera. Angles in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// turn about the vertical (screen y) axis; 90 looks down the beam (x)
    pub yaw: f64,
    /// tilt about the screen's horizontal axis; positive looks down from above
    pub pitch: f64,
    /// perspective on (false: flat, orthographic)
    pub persp: bool,
    /// eye distance from the target, in half-diagonals of the box (perspective only)
    pub dist: f64,
    /// world point the camera turns about and looks at (None: box center)
    pub target: Option<[f64; 3]>,
}

impl Default for Camera {
    fn default() -> Self {
        Camera::FRONT
    }
}

/// The named views of the menu and the director.
pub const PRESETS: [(&str, &str); 5] = [
    ("front", "Front (head-on)"),
    ("beam", "Down the beam"),
    ("top", "Top"),
    ("side", "Three-quarter"),
    ("orbit", "Perspective orbit"),
];

impl Camera {
    pub const FRONT: Camera = Camera { yaw: 0.0, pitch: 0.0, persp: false, dist: 3.0, target: None };

    pub fn preset(name: &str) -> Option<Camera> {
        let c = Camera::FRONT;
        Some(match name {
            "front" => c,
            "beam" => Camera { yaw: 90.0, ..c },
            "top" => Camera { pitch: 90.0, ..c },
            "side" => Camera { yaw: -35.0, pitch: 20.0, ..c },
            "orbit" => Camera { yaw: -35.0, pitch: 20.0, persp: true, ..c },
            _ => return None,
        })
    }

    /// The name of the preset this camera is, if any.
    pub fn preset_name(&self) -> Option<&'static str> {
        PRESETS.iter().map(|p| p.0).find(|n| Camera::preset(n).as_ref() == Some(self))
    }

    /// The original head-on view: drawn by the renderer's exact old path.
    pub fn is_front(&self) -> bool {
        self.yaw == 0.0 && self.pitch == 0.0 && !self.persp && self.target.is_none()
    }

    /// Blend toward another camera (t in 0..1): angles along the short way,
    /// perspective switching at the half-way point.
    pub fn lerp(&self, b: &Camera, t: f64) -> Camera {
        let t = t.clamp(0.0, 1.0);
        let ang = |a: f64, b: f64| {
            let d = (b - a + 180.0).rem_euclid(360.0) - 180.0;
            a + d * t
        };
        let target = match (self.target, b.target) {
            (Some(p), Some(q)) => Some([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t]),
            (a, b) => if t < 0.5 { a } else { b },
        };
        let r = Camera {
            yaw: ang(self.yaw, b.yaw),
            pitch: self.pitch + (b.pitch - self.pitch) * t,
            persp: if t < 0.5 { self.persp } else { b.persp },
            dist: self.dist + (b.dist - self.dist) * t,
            target,
        };
        if t >= 1.0 { *b } else { r }
    }

    /// The projection for a box of size (w, h, d).
    pub fn proj(&self, w: f64, h: f64, d: f64) -> Proj {
        let (cy, sy) = (self.yaw.to_radians().cos(), self.yaw.to_radians().sin());
        let (cp, sp) = (self.pitch.to_radians().cos(), self.pitch.to_radians().sin());
        // R = Rx(pitch) * Ry(yaw); rows are the camera axes in world coordinates
        // (x right, y down, z toward the viewer).
        let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
        let rx = [[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]];
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| rx[i][k] * ry[k][j]).sum();
            }
        }
        let half_diag = 0.5 * (w * w + h * h + d * d).sqrt();
        let t = self.target.unwrap_or([0.5 * w, 0.5 * h, 0.5 * d]);
        Proj { r, t, w, h, d, eye: if self.persp { self.dist.max(1.2) * half_diag } else { 0.0 }, rd: half_diag.max(1e-9) }
    }
}

/// A camera fixed to one box: projects points and turns vectors.
#[derive(Clone, Copy, Debug)]
pub struct Proj {
    r: [[f64; 3]; 3],
    t: [f64; 3],
    w: f64,
    h: f64,
    d: f64,
    /// eye distance (0: flat)
    eye: f64,
    rd: f64,
}

fn wrap_h(d: f64, l: f64) -> f64 {
    if l > 0.0 { (d + l / 2.0).rem_euclid(l) - l / 2.0 } else { d }
}

impl Proj {
    /// world vector into camera axes
    pub fn rot(&self, v: [f64; 3]) -> [f64; 3] {
        let r = &self.r;
        [r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
         r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
         r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2]]
    }

    /// camera axes back to a world vector
    pub fn unrot(&self, v: [f64; 3]) -> [f64; 3] {
        let r = &self.r;
        [r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
         r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
         r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2]]
    }

    /// perspective magnification at camera depth qz (1 at the target)
    fn mag(&self, qz: f64) -> f64 {
        if self.eye > 0.0 { self.eye / (self.eye - qz).max(0.1 * self.eye) } else { 1.0 }
    }

    /// World point -> (plane x, plane y, depth in [0, D) scale, magnification).
    /// The target lands at the box center of the plane.
    pub fn point(&self, x: f64, y: f64, z: f64) -> (f64, f64, f64, f64) {
        self.point_off(self.offset(x, y, z))
    }

    /// Offsets from the target for a set of points kept together by group:
    /// each point's nearest image to its group's first member, that member's
    /// nearest image to the target (group < 0: on its own).
    pub fn offsets_grouped(&self, x: &[f64], y: &[f64], z: &[f64], group: &[i64]) -> Vec<[f64; 3]> {
        let mut first: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        (0..x.len())
            .map(|i| {
                let g = group[i];
                let a = if g < 0 { i } else { *first.entry(g).or_insert(i) };
                let o = self.offset(x[a], y[a], z[a]);
                if a == i {
                    return o;
                }
                [o[0] + wrap_h(x[i] - x[a], self.w), o[1] + wrap_h(y[i] - y[a], self.h), o[2] + wrap_h(z[i] - z[a], self.d)]
            })
            .collect()
    }

    /// The point the camera turns about (world units).
    pub fn target(&self) -> [f64; 3] {
        self.t
    }

    /// The world point's offset from the target, nearest periodic image.
    pub fn offset(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        [wrap_h(x - self.t[0], self.w), wrap_h(y - self.t[1], self.h), wrap_h(z - self.t[2], self.d)]
    }

    /// `point` for an offset from the target that is already unwrapped
    /// (a hadron's quarks kept together across the box edge).
    pub fn point_off(&self, dv: [f64; 3]) -> (f64, f64, f64, f64) {
        let q = self.rot(dv);
        let m = self.mag(q[2]);
        let dd = if self.d > 0.0 { self.d } else { 1.0 };
        (0.5 * self.w + q[0] * m, 0.5 * self.h + q[1] * m, 0.5 * dd + q[2] * (0.5 * dd / self.rd) * 2.0f64.sqrt(), m)
    }

    /// Plane point (at the target's depth) -> world point, wrapped into the box.
    pub fn unproject(&self, px: f64, py: f64) -> [f64; 3] {
        let v = self.unrot([px - 0.5 * self.w, py - 0.5 * self.h, 0.0]);
        let m = |a: f64, l: f64| if l > 0.0 { a.rem_euclid(l) } else { a };
        [m(self.t[0] + v[0], self.w), m(self.t[1] + v[1], self.h), m(self.t[2] + v[2], self.d)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_round_trip() {
        for (n, _) in PRESETS {
            assert_eq!(Camera::preset(n).unwrap().preset_name(), Some(n));
        }
        assert!(Camera::FRONT.is_front());
        assert!(!Camera::preset("beam").unwrap().is_front());
    }

    #[test]
    fn beam_view_looks_along_x() {
        let p = Camera::preset("beam").unwrap().proj(1000.0, 600.0, 600.0);
        // a point further along +x goes into the screen (depth falls), plane x stays at the center
        let (x0, _, z0, _) = p.point(500.0, 300.0, 300.0);
        let (x1, _, z1, _) = p.point(700.0, 300.0, 300.0);
        assert!((x1 - x0).abs() < 1e-9 && z1 != z0);
        // +z (toward the front viewer) now runs across the screen
        let (x2, _, _, _) = p.point(500.0, 300.0, 400.0);
        assert!((x2 - x0).abs() > 99.0);
    }

    #[test]
    fn unproject_inverts_point_on_target_plane() {
        let p = Camera::preset("side").unwrap().proj(1000.0, 600.0, 600.0);
        let w = p.unproject(420.0, 250.0);
        let (x, y, _, _) = p.point(w[0], w[1], w[2]);
        assert!((x - 420.0).abs() < 1e-6 && (y - 250.0).abs() < 1e-6);
    }

    #[test]
    fn top_view_looks_down() {
        // pitch 90: world -y (up on the front screen) comes toward the viewer
        let p = Camera::preset("top").unwrap().proj(1000.0, 600.0, 600.0);
        let (_, _, za, _) = p.point(500.0, 100.0, 300.0);
        let (_, _, zb, _) = p.point(500.0, 500.0, 300.0);
        assert!(za > zb);
    }
}
