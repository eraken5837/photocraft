//! `file.exportUvPrn`: prints the active document to a UV flatbed printer's raster file (`.prn`),
//! the file a print controller (GT1H3800A3 and alike) loads, in place of a RIP's print step.
//!
//! The file, as the reference RIP writes it for a TX800 with CMYK + spot white W1, W2:
//!
//! | offset | type | meaning                                             |
//! |-------:|------|-----------------------------------------------------|
//! | 0      | 4 B  | magic `87 67 48 53`                                 |
//! | 4      | u32  | horizontal resolution (dpi)                         |
//! | 8      | u32  | vertical resolution (dpi)                           |
//! | 12     | u32  | bytes per line of one channel (pixels / 8, rounded up to 4 bytes) |
//! | 16     | u32  | lines                                               |
//! | 20     | u32  | width in pixels                                     |
//! | 24     | f32  | width in metres                                     |
//! | 28     | u32  | channels (6)                                        |
//! | 32     | u32  | bits per pixel (1)                                  |
//! | 36     | 12 B | zero                                                |
//!
//! then, line after line from the top, each line's channels one after another in the order
//! K, C, M, Y, W1, W2, one bit per pixel, most significant bit first, 1 = a drop. All integers
//! little-endian; nothing is compressed.
//!
//! The image is screened with error diffusion (an FM screen). Before screening each ink goes
//! through the RIP's curve, `dots = density × ink^gamma`: the defaults are fitted to the RIP's own
//! output (intensity 1.997, K 0.553, C 0.367, M 0.637, Y 0.586, white 0.971) and every value is a
//! parameter, so a calibration chart can refine them.

use photocraft_color::ColorMode;
use photocraft_doc::Document;
use serde_json::{Value, json};

use super::enabled::has_doc;
use super::{CommandSpec, EngineError, Result, Session};

pub const CMD: &str = "file.exportUvPrn";
pub const MAGIC: [u8; 4] = [0x87, 0x67, 0x48, 0x53];
pub const HEADER_LEN: usize = 48;
/// Channel order in the file.
pub const CHANNELS: [&str; 6] = ["K", "C", "M", "Y", "W1", "W2"];
/// Defaults fitted to the reference RIP's TX800 output ("Intensity 1.997").
pub const DEFAULT_GAMMA: f32 = 1.997;
pub const DEFAULT_DENSITY: [f32; 6] = [0.553, 0.367, 0.637, 0.586, 0.971, 0.971];
/// The white channels print this far from the colour by default: 0.1 mm to the right.
pub const DEFAULT_WHITE_OFFSET_MM: (f64, f64) = (0.1, 0.0);
/// Largest print accepted: one channel line and the line count stay well inside the header's
/// 32-bit fields, and a run stays within a few gigabytes of output.
const MAX_SIDE_PX: u64 = 200_000;
const MAX_FILE_BYTES: u64 = 4_000_000_000;
/// Largest source composite held in memory (pixels).
const MAX_SOURCE_PX: u64 = 400_000_000;
/// Device lines screened per band (each band's six channels run in parallel).
const BAND: usize = 256;

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn other(msg: impl Into<String>) -> EngineError {
    EngineError::Other(msg.into())
}

/// The fixed part of a `.prn` file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub xdpi: u32,
    pub ydpi: u32,
    pub bytes_per_line: u32,
    pub lines: u32,
    pub width_px: u32,
    pub width_m: f32,
    pub channels: u32,
    pub bits: u32,
}

impl Header {
    /// The header of a `width_px` x `lines` print. The width in metres is the dots' own width
    /// (`width_px / xdpi` inches), as the reference RIP writes it.
    pub fn new(xdpi: u32, ydpi: u32, width_px: u32, lines: u32) -> Header {
        let width_m = (f64::from(width_px) / f64::from(xdpi.max(1)) * 0.0254) as f32;
        Header { xdpi, ydpi, bytes_per_line: width_px.div_ceil(32).saturating_mul(4), lines, width_px, width_m, channels: 6, bits: 1 }
    }

    pub fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[..4].copy_from_slice(&MAGIC);
        for (i, v) in [self.xdpi, self.ydpi, self.bytes_per_line, self.lines, self.width_px].iter().enumerate() {
            b[4 + i * 4..8 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        b[24..28].copy_from_slice(&self.width_m.to_le_bytes());
        b[28..32].copy_from_slice(&self.channels.to_le_bytes());
        b[32..36].copy_from_slice(&self.bits.to_le_bytes());
        b
    }

    /// The header of a `.prn` file's first bytes, or `None` when they are not one.
    pub fn parse(b: &[u8]) -> Option<Header> {
        if b.len() < HEADER_LEN || b[..4] != MAGIC {
            return None;
        }
        let u = |o: usize| b.get(o..o + 4).and_then(|s| s.try_into().ok()).map(u32::from_le_bytes);
        let f = b.get(24..28).and_then(|s| s.try_into().ok()).map(f32::from_le_bytes)?;
        Some(Header { xdpi: u(4)?, ydpi: u(8)?, bytes_per_line: u(12)?, lines: u(16)?, width_px: u(20)?, width_m: f, channels: u(28)?, bits: u(32)? })
    }

    /// Bytes of the whole file.
    pub fn file_len(&self) -> u64 {
        HEADER_LEN as u64 + u64::from(self.bytes_per_line) * u64::from(self.lines) * u64::from(self.channels)
    }
}

/// Where a white channel's ink comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum White {
    /// The document's spot channel of that name (W1, W2; for W1 also any spot channel called
    /// White / 白); nothing when there is none.
    Spot,
    /// Under everything the image covers: the composite's opacity.
    Alpha,
    /// The same as W1.
    SameAsW1,
    None,
}

#[derive(Clone, Debug)]
struct Settings {
    path: String,
    xdpi: u32,
    ydpi: u32,
    width_mm: f64,
    height_mm: f64,
    mirror: bool,
    flip: bool,
    negative: bool,
    gamma: f32,
    density: [f32; 6],
    /// Measured curves (ink → dots), one per channel, replacing `density × ink^gamma`.
    curves: [Option<Vec<(f32, f32)>>; 6],
    /// Largest K + C + M + Y dot total; a pixel over it has its four inks scaled down together.
    ink_limit: Option<f32>,
    /// Where the white channels (W1, W2) print relative to the colour, in mm on the printed
    /// output: positive x to the right, positive y down.
    white_offset_mm: (f64, f64),
    w1: White,
    w2: White,
}

fn white(p: &Value, key: &str, default: White) -> Result<White> {
    Ok(match p.get(key).and_then(Value::as_str) {
        None => default,
        Some("spot") => White::Spot,
        Some("alpha") => White::Alpha,
        Some("w1") if key == "w2" => White::SameAsW1,
        Some("none") => White::None,
        Some(o) => return Err(bad(format!("`{key}` must be spot, alpha{}, or none, not `{o}`", if key == "w2" { ", w1" } else { "" }))),
    })
}

fn positive(p: &Value, key: &str) -> Result<Option<f64>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().filter(|f| f.is_finite() && *f > 0.0 && *f <= 100_000.0).map(Some).ok_or_else(|| bad(format!("`{key}` must be a positive size"))),
    }
}

fn settings(doc: &Document, p: &Value) -> Result<Settings> {
    let path = p.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).ok_or_else(|| bad("missing non-empty `path`"))?.to_string();
    let dpi = |key: &str, default: u32| -> Result<u32> {
        match p.get(key) {
            None => Ok(default),
            Some(v) => v.as_u64().filter(|d| (36..=5760).contains(d)).map(|d| d as u32).ok_or_else(|| bad(format!("`{key}` must be 36..=5760 dpi"))),
        }
    };
    let (xdpi, ydpi) = (dpi("xdpi", 720)?, dpi("ydpi", 2160)?);
    // The document's printed size, unless asked otherwise; one side given keeps the proportions.
    let res = f64::from(doc.resolution_dpi.max(1.0));
    let doc_w = f64::from(doc.size.width) / res * 25.4;
    let doc_h = f64::from(doc.size.height) / res * 25.4;
    let scale = positive(p, "scale")?.unwrap_or(100.0) / 100.0;
    let (width_mm, height_mm) = match (positive(p, "width_mm")?, positive(p, "height_mm")?) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, w * doc_h / doc_w.max(1e-9)),
        (None, Some(h)) => (h * doc_w / doc_h.max(1e-9), h),
        (None, None) => (doc_w * scale, doc_h * scale),
    };
    let gamma = match p.get("gamma") {
        None => DEFAULT_GAMMA,
        Some(v) => v.as_f64().filter(|g| (0.1..=10.0).contains(g)).ok_or_else(|| bad("`gamma` must be 0.1..=10"))? as f32,
    };
    let mut density = DEFAULT_DENSITY;
    if let Some(d) = p.get("density") {
        let o = d.as_object().ok_or_else(|| bad("`density` must be an object like {\"K\":0.55}"))?;
        for (k, v) in o {
            let i = CHANNELS.iter().position(|c| c.eq_ignore_ascii_case(k)).ok_or_else(|| bad(format!("unknown ink `{k}` in `density`")))?;
            density[i] = v.as_f64().filter(|f| (0.0..=1.0).contains(f)).ok_or_else(|| bad(format!("density of {k} must be 0..=1")))? as f32;
        }
    }
    let mut curves: [Option<Vec<(f32, f32)>>; 6] = Default::default();
    if let Some(c) = p.get("curves").filter(|v| !v.is_null()) {
        let o = c.as_object().ok_or_else(|| bad("`curves` must be an object like {\"K\":[[0,0],[1,0.55]]}"))?;
        for (k, v) in o {
            let i = CHANNELS.iter().position(|c| c.eq_ignore_ascii_case(k)).ok_or_else(|| bad(format!("unknown ink `{k}` in `curves`")))?;
            curves[i] = Some(parse_curve(k, v)?);
        }
    }
    let ink_limit = match p.get("ink_limit") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_f64().filter(|f| (0.05..=4.0).contains(f)).ok_or_else(|| bad("`ink_limit` must be 0.05..=4 (sum of K, C, M, Y dot coverage)"))? as f32),
    };
    let white_offset_mm = match p.get("white_offset_mm") {
        None | Some(Value::Null) => DEFAULT_WHITE_OFFSET_MM,
        Some(v) => {
            let a = v.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad("`white_offset_mm` must be [x, y] in mm"))?;
            let n = |i: usize| a.get(i).and_then(Value::as_f64).filter(|f| f.is_finite() && f.abs() <= 50.0);
            n(0).zip(n(1)).ok_or_else(|| bad("`white_offset_mm` values must be -50..=50 mm"))?
        }
    };
    let flag = |k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    Ok(Settings {
        path,
        xdpi,
        ydpi,
        width_mm,
        height_mm,
        mirror: flag("mirror"),
        flip: flag("flip"),
        negative: flag("negative"),
        gamma,
        density,
        curves,
        ink_limit,
        white_offset_mm,
        w1: white(p, "w1", White::Spot)?,
        w2: white(p, "w2", White::Spot)?,
    })
}

/// A curve `[[ink, dots], …]`: 2..=256 points, ink rising from 0 to 1, dots in 0..=1.
fn parse_curve(name: &str, v: &Value) -> Result<Vec<(f32, f32)>> {
    let arr = v.as_array().filter(|a| (2..=256).contains(&a.len())).ok_or_else(|| bad(format!("curve of {name} must have 2..=256 points")))?;
    let mut out = Vec::with_capacity(arr.len());
    for pt in arr {
        let xy = pt.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad(format!("curve of {name}: each point is [ink, dots]")))?;
        let n = |i: usize| xy.get(i).and_then(Value::as_f64).filter(|f| (0.0..=1.0).contains(f)).map(|f| f as f32);
        let (x, y) = n(0).zip(n(1)).ok_or_else(|| bad(format!("curve of {name}: values must be 0..=1")))?;
        if out.last().is_some_and(|&(px, _)| x <= px) {
            return Err(bad(format!("curve of {name}: ink values must rise")));
        }
        out.push((x, y));
    }
    Ok(out)
}

/// Piecewise-linear lookup of `v` on a curve (flat beyond its ends).
fn lookup(curve: &[(f32, f32)], v: f32) -> f32 {
    let Some(&(x0, y0)) = curve.first() else { return v };
    if v <= x0 {
        return y0;
    }
    for w in curve.windows(2) {
        let ((xa, ya), (xb, yb)) = (w[0], w[1]);
        if v <= xb {
            return ya + (yb - ya) * (v - xa) / (xb - xa).max(1e-9);
        }
    }
    curve.last().map_or(v, |c| c.1)
}

/// The document's dots at its own resolution: six planes (K, C, M, Y, W1, W2) of 0..1 dot
/// coverage, each ink already through its curve and the ink limit.
struct Source {
    w: usize,
    h: usize,
    planes: [Vec<f32>; 6],
    /// Which spot channel each white came from, for the report.
    white_from: [Option<String>; 2],
}

fn is_white_name(name: &str, which: usize) -> bool {
    let n = name.trim().to_uppercase();
    let exact = if which == 0 { "W1" } else { "W2" };
    n == exact || (which == 0 && (n == "W" || n.contains("WHITE") || name.contains('白')))
}

fn source(doc: &Document, s: &Settings) -> Result<Source> {
    let (w, h) = (doc.size.width as usize, doc.size.height as usize);
    let n = (w as u64).saturating_mul(h as u64);
    if n == 0 {
        return Err(bad("the document is empty"));
    }
    if n > MAX_SOURCE_PX {
        return Err(bad(format!("the document is larger than {MAX_SOURCE_PX} pixels")));
    }
    let n = n as usize;
    let bounds = doc.bounds();
    let mut planes: [Vec<f32>; 6] = std::array::from_fn(|_| vec![0.0f32; n]);
    let mut alpha = vec![0.0f32; n];
    // Process inks: a CMYK document's own ink values when the compositor can mix them natively,
    // else the display composite converted through the document's CMYK profile.
    let native = (doc.mode == ColorMode::Cmyk).then(|| photocraft_compose::cmyk::render_cmyk(doc, bounds)).flatten();
    if let Some(buf) = native {
        for (i, p) in buf.px.iter().enumerate().take(n) {
            let a = p[4].clamp(0.0, 1.0);
            alpha[i] = a;
            // K, C, M, Y; transparent pixels print no ink.
            for (plane, v) in [p[3], p[0], p[1], p[2]].into_iter().enumerate() {
                planes[plane][i] = (v * a).clamp(0.0, 1.0);
            }
        }
    } else {
        let rgb = photocraft_compose::render(doc, bounds);
        let space = photocraft_compose::cmyk_space(doc);
        photocraft_color::convert::with_cmyk_space(space.as_ref(), || {
            for (i, p) in rgb.px.iter().enumerate().take(n) {
                let a = p[3].clamp(0.0, 1.0);
                alpha[i] = a;
                if a <= 0.0 {
                    continue;
                }
                let [c, m, y, k] = photocraft_color::convert::rgb_to_cmyk([p[0], p[1], p[2]]);
                for (plane, v) in [k, c, m, y].into_iter().enumerate() {
                    planes[plane][i] = (v * a).clamp(0.0, 1.0);
                }
            }
        });
    }
    if s.negative {
        for plane in planes.iter_mut().take(4) {
            for (v, a) in plane.iter_mut().zip(&alpha) {
                *v = (*a - *v).clamp(0.0, 1.0);
            }
        }
    }
    let mut white_from: [Option<String>; 2] = [None, None];
    for (which, mode) in [s.w1, s.w2].into_iter().enumerate() {
        let plane = 4 + which;
        match mode {
            White::None => {}
            White::SameAsW1 => {
                planes[plane] = planes[4].clone();
                white_from[which] = Some("W1".into());
            }
            White::Alpha => {
                planes[plane] = alpha.clone();
                white_from[which] = Some("alpha".into());
            }
            White::Spot => {
                let Some(ch) = doc.channels.iter().find(|c| c.spot.is_some() && is_white_name(&c.name, which)) else { continue };
                let chans = ch.surface.channels().max(1);
                let vals = ch.surface.read_region(bounds);
                for (i, v) in vals.chunks_exact(chans).take(n).enumerate() {
                    planes[plane][i] = v.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
                }
                white_from[which] = Some(ch.name.clone());
            }
        }
    }
    // Ink → dots: a measured curve, or `density × ink^gamma`.
    for (c, plane) in planes.iter_mut().enumerate() {
        match &s.curves[c] {
            Some(curve) => plane.iter_mut().for_each(|v| *v = lookup(curve, *v)),
            None => {
                let f = curve(s.gamma, s.density[c]);
                plane.iter_mut().for_each(|v| *v = f(*v));
            }
        }
    }
    if let Some(limit) = s.ink_limit {
        let (head, _) = planes.split_at_mut(4);
        let [k, c, m, y] = head else { return Err(other("ink planes")) };
        for i in 0..n {
            let total = k[i] + c[i] + m[i] + y[i];
            if total > limit {
                let f = limit / total;
                k[i] *= f;
                c[i] *= f;
                m[i] *= f;
                y[i] *= f;
            }
        }
    }
    Ok(Source { w, h, planes, white_from })
}

/// One bilinear sample position: source index, next index, weight of the next, and whether
/// the device pixel lies on the image at all (0 where a shift moved the image away).
type Tap = (usize, usize, f32, f32);

/// Bilinear sample positions of `out` device pixels over `src` source pixels, the image moved
/// by `shift` device pixels (positive: towards higher device coordinates, after mirroring).
fn taps(out: usize, src: usize, mirror: bool, shift: f64) -> Vec<Tap> {
    let last = src.saturating_sub(1);
    (0..out)
        .map(|o| {
            let pos = o as f64 - shift;
            if pos < -0.5 || pos > out as f64 - 0.5 {
                return (0, 0, 0.0, 0.0);
            }
            let pos = if mirror { out as f64 - 1.0 - pos } else { pos };
            let x = ((pos + 0.5) * src as f64 / out as f64 - 0.5).clamp(0.0, last as f64);
            let i = x.floor() as usize;
            (i.min(last), (i + 1).min(last), (x - i as f64) as f32, 1.0)
        })
        .collect()
}

/// Error-diffusion screen of one channel, line by line (Floyd–Steinberg, serpentine).
struct Screen {
    width: usize,
    cur: Vec<f32>,
    next: Vec<f32>,
    serp: bool,
    rng: u32,
}

impl Screen {
    fn new(width: usize, seed: u32) -> Screen {
        Screen { width, cur: vec![0.0; width + 2], next: vec![0.0; width + 2], serp: false, rng: seed | 1 }
    }

    /// Screens one line of dot amounts (0..1) into `bits` (MSB first, `bits` zeroed by the caller).
    fn line(&mut self, vals: &[f32], bits: &mut [u8]) {
        std::mem::swap(&mut self.cur, &mut self.next);
        self.next.iter_mut().for_each(|e| *e = 0.0);
        let w = self.width;
        for step in 0..w {
            let x = if self.serp { w - 1 - step } else { step };
            let v = vals.get(x).copied().unwrap_or(0.0) + self.cur[x + 1];
            // A whisper of threshold noise breaks up the worms plain error diffusion draws in
            // light, even tints.
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let t = 0.5 + ((self.rng >> 8) as f32 / 16_777_216.0 - 0.5) * 0.1;
            let dot = v >= t;
            if dot && let Some(b) = bits.get_mut(x / 8) {
                *b |= 0x80 >> (x % 8);
            }
            let e = v - if dot { 1.0 } else { 0.0 };
            let (ahead, behind) = if self.serp { (x, x + 2) } else { (x + 2, x) };
            self.cur[ahead] += e * 7.0 / 16.0;
            self.next[behind] += e * 3.0 / 16.0;
            self.next[x + 1] += e * 5.0 / 16.0;
            self.next[ahead] += e * 1.0 / 16.0;
        }
        self.serp = !self.serp;
    }
}

/// The curve every ink goes through before screening: `density × ink^gamma`.
fn curve(gamma: f32, density: f32) -> impl Fn(f32) -> f32 {
    move |v: f32| if v <= 0.0 { 0.0 } else { density * v.min(1.0).powf(gamma) }
}

/// Screens `src` into the file's channel lines, handing each band of lines (channel-interleaved,
/// `bpl` bytes per channel line) to `sink`; returns the dots set per channel.
fn screen_all(src: &Source, s: &Settings, header: &Header, mut sink: impl FnMut(&[u8]) -> std::io::Result<()>) -> Result<[u64; 6]> {
    let (wd, hd) = (header.width_px as usize, header.lines as usize);
    let bpl = header.bytes_per_line as usize;
    let xt = taps(wd, src.w, s.mirror, 0.0);
    let yt = taps(hd, src.h, s.flip, 0.0);
    // The white channels can sit a little off the colour (the printer's white head is offset).
    let (dx, dy) = s.white_offset_mm;
    let xw = taps(wd, src.w, s.mirror, dx / 25.4 * f64::from(header.xdpi));
    let yw = taps(hd, src.h, s.flip, dy / 25.4 * f64::from(header.ydpi));
    let mut screens: Vec<Screen> = (0..6).map(|c| Screen::new(wd, 0x9E37_79B9u32.wrapping_mul(c as u32 + 1))).collect();
    let mut counts = [0u64; 6];
    let mut out = Vec::new();
    let mut y0 = 0;
    while y0 < hd {
        let y1 = (y0 + BAND).min(hd);
        let rows = y1 - y0;
        // One buffer per channel for this band, filled in parallel, then interleaved.
        let mut bands: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; rows * bpl]).collect();
        let work = |c: usize, screen: &mut Screen, band: &mut Vec<u8>| -> u64 {
            let plane = &src.planes[c];
            let (xt, yt) = if c >= 4 { (&xw, &yw) } else { (&xt, &yt) };
            let mut line = vec![0.0f32; wd];
            let mut dots = 0u64;
            for (r, bits) in band.chunks_exact_mut(bpl).enumerate() {
                let (ya, yb, fy, yin) = yt[y0 + r];
                let (ra, rb) = (ya * src.w, yb * src.w);
                for (x, &(xa, xb, fx, xin)) in xt.iter().enumerate() {
                    let g = |i: usize| plane.get(i).copied().unwrap_or(0.0);
                    let top = g(ra + xa) * (1.0 - fx) + g(ra + xb) * fx;
                    let bot = g(rb + xa) * (1.0 - fx) + g(rb + xb) * fx;
                    line[x] = ((top * (1.0 - fy) + bot * fy) * xin * yin).clamp(0.0, 1.0);
                }
                screen.line(&line, bits);
                dots += bits.iter().map(|b| u64::from(b.count_ones())).sum::<u64>();
            }
            dots
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let done: Vec<u64> = std::thread::scope(|scope| {
                let handles: Vec<_> = screens.iter_mut().zip(bands.iter_mut()).enumerate().map(|(c, (sc, b))| scope.spawn(move || work(c, sc, b))).collect();
                handles.into_iter().map(|h| h.join().unwrap_or(0)).collect()
            });
            for (c, d) in done.into_iter().enumerate() {
                counts[c] += d;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (c, (sc, b)) in screens.iter_mut().zip(bands.iter_mut()).enumerate() {
            counts[c] += work(c, sc, b);
        }
        out.clear();
        out.reserve(rows * bpl * 6);
        for r in 0..rows {
            for band in &bands {
                out.extend_from_slice(band.get(r * bpl..(r + 1) * bpl).unwrap_or(&[]));
            }
        }
        sink(&out).map_err(|e| other(format!("writing the print file: {e}")))?;
        y0 = y1;
    }
    Ok(counts)
}

fn export(s: &mut Session, p: &Value) -> Result<Value> {
    let doc = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    let set = settings(&doc, p)?;
    let px = |mm: f64, dpi: u32| (mm / 25.4 * f64::from(dpi)).round();
    let (wd, hd) = (px(set.width_mm, set.xdpi), px(set.height_mm, set.ydpi));
    if !(1.0..=MAX_SIDE_PX as f64).contains(&wd) || !(1.0..=MAX_SIDE_PX as f64).contains(&hd) {
        return Err(bad(format!("the print is {wd} x {hd} dots; each side must be 1..={MAX_SIDE_PX}")));
    }
    let header = Header::new(set.xdpi, set.ydpi, wd as u32, hd as u32);
    if header.file_len() > MAX_FILE_BYTES {
        return Err(bad(format!("the print file would be {} bytes, over the {MAX_FILE_BYTES} limit", header.file_len())));
    }
    let src = source(&doc, &set)?;
    let counts = write_file(&set.path, &header, &src, &set)?;
    let total = f64::from(header.width_px) * f64::from(header.lines);
    let coverage: serde_json::Map<String, Value> = CHANNELS.iter().zip(counts).map(|(n, c)| ((*n).to_string(), json!((c as f64 / total * 1e4).round() / 1e4))).collect();
    Ok(json!({
        "path": set.path,
        "xdpi": header.xdpi,
        "ydpi": header.ydpi,
        "width_px": header.width_px,
        "lines": header.lines,
        "width_mm": set.width_mm,
        "height_mm": set.height_mm,
        "bytes": header.file_len(),
        "coverage": coverage,
        "white": {"W1": src.white_from[0], "W2": src.white_from[1]},
        "white_offset_mm": [set.white_offset_mm.0, set.white_offset_mm.1],
    }))
}

/// Writes the file next to its final name first and moves it into place once complete, so a
/// failed or cancelled print never leaves a half-written `.prn` for the controller to load.
#[cfg(not(target_arch = "wasm32"))]
fn write_file(path: &str, header: &Header, src: &Source, set: &Settings) -> Result<[u64; 6]> {
    use std::io::Write;
    let final_path = std::path::Path::new(path);
    if let Some(dir) = final_path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| other(format!("creating `{}`: {e}", dir.display())))?;
    }
    let tmp = final_path.with_extension("prn.part");
    let file = std::fs::File::create(&tmp).map_err(|e| other(format!("creating `{}`: {e}", tmp.display())))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    let result = w
        .write_all(&header.to_bytes())
        .map_err(|e| other(format!("writing the print file: {e}")))
        .and_then(|()| screen_all(src, set, header, |band| w.write_all(band)))
        .and_then(|counts| w.flush().map(|()| counts).map_err(|e| other(format!("writing the print file: {e}"))));
    drop(w);
    match result {
        Ok(counts) => {
            std::fs::rename(&tmp, final_path).map_err(|e| other(format!("moving the print file into place: {e}")))?;
            Ok(counts)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn write_file(_path: &str, _header: &Header, _src: &Source, _set: &Settings) -> Result<[u64; 6]> {
    Err(other("printing to a .prn file requires the desktop app"))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Export UV Printer File (.prn)…",
        menu: &[],
        shortcut: None,
        params: r##"{"path":str,"xdpi":u32=720,"ydpi":u32=2160,"width_mm":num?,"height_mm":num?,"scale":%=100,"mirror":bool=false,"flip":bool=false,"negative":bool=false,"gamma":num=1.997,"density":{"K":0..1,"C":…,"M":…,"Y":…,"W1":…,"W2":…}?,"curves":{"K":[[ink,dots],…],…}? (measured, replaces gamma/density for that ink),"ink_limit":0.05..4?,"white_offset_mm":[x,y]=[0.1,0] (W1/W2 shift on the print, mm; +x right, +y down),"w1":"spot|alpha|none"="spot","w2":"spot|alpha|w1|none"="spot"}"##,
        enabled: has_doc,
        run: export,
        journal: false,
    }]
}

#[cfg(test)]
mod tests;
