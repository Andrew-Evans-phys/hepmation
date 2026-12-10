//! Text and boxes drawn over a finished frame, after bloom (the director's
//! captions and title cards).

use crate::gpu::{Blend, Gpu, Image, Layer};
use crate::look::{font, font_regular, text_mask_in};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum Item {
    /// filled box (x, y, w, h), straight-alpha color 0..255
    Rect { r: [f32; 4], col: [f32; 4] },
    /// a line of text with its top-left at (x, y) (centered on x when center)
    Text { x: f32, y: f32, text: String, size: f64, col: [f32; 4], bold: bool, center: bool },
}

#[derive(Default)]
pub struct Overlay {
    cache: HashMap<(String, u32, bool, [u8; 4]), Image>,
}

impl Overlay {
    /// (width, height) of a line of text in px.
    pub fn text_size(&self, s: &str, size: f64, bold: bool) -> (u32, u32) {
        let m = text_mask_in(if bold { font() } else { font_regular() }, s, size);
        (m.w as u32, m.h as u32)
    }

    fn image(&mut self, s: &str, size: f64, bold: bool, col: [f32; 4]) -> Image {
        let c = col.map(|v| v.clamp(0.0, 255.0).round() as u8);
        let key = (s.to_string(), (size * 10.0) as u32, bold, c);
        if let Some(i) = self.cache.get(&key) {
            return i.clone();
        }
        if self.cache.len() > 2000 {
            self.cache.clear();
        }
        let m = text_mask_in(if bold { font() } else { font_regular() }, s, size);
        let mut px = Vec::with_capacity((m.w * m.h * 4) as usize);
        for a in &m.a {
            px.extend_from_slice(&[c[0], c[1], c[2], (a * c[3] as f32).round() as u8]);
        }
        let img = Image::new(m.w as u32, m.h as u32, px);
        self.cache.insert(key, img.clone());
        img
    }

    /// Draw the items onto layer `ly` (alpha blending), in order.
    pub fn draw(&mut self, gpu: &mut Gpu, ly: &mut Layer, items: &[Item]) {
        for it in items {
            match it {
                Item::Rect { r, col } => ly.rect(*col, *r, 0.0),
                Item::Text { x, y, text, size, col, bold, center } => {
                    let img = self.image(text, *size, *bold, *col);
                    let x = if *center { x - img.w as f32 / 2.0 } else { *x };
                    ly.sprites(gpu, &[&img], &[0], &[x.round()], &[y.round()], Blend::Alpha, &[1.0]);
                }
            }
        }
    }
}
