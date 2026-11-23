//! `ai.applyExtractedText`: turns the text blocks the AI worker read off the image into editable
//! type layers, one layer per block. One history step; no existing layer changes.
//!
//! A block is either
//! - **straight**: one or more parallel lines (rows, or vertical columns) at an angle. Each line is
//!   first fitted on its own against PhotoCraft's rendering (size from the ink's cross-axis extent,
//!   tracking from its main-axis extent, position from its ink box), then the lines are joined into
//!   one point-text layer with per-line styles, the measured line spacing as leading, and the
//!   block's alignment; the joined layer is placed on the block's ink and turned to its angle.
//! - **path**: one line set around a circle (`center`, baseline `radius`, `start_deg`,
//!   `clockwise`), which becomes type on a circular path.
//!
//! Straight-block geometry arrives in the block's own frame: `u = x cos θ + y sin θ`,
//! `v = -x sin θ + y cos θ` (document px), so a block at angle θ is laid out level and then turned.

use photocraft_doc::text::{Orientation, TextShape};
use photocraft_doc::{Knot, PathOp, Subpath};
use photocraft_doc::{Affine, Document, Layer, LayerContent, TextLayer};
use photocraft_geom::{Point, Rect};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use super::enabled::has_doc;
use super::{CommandSpec, EngineError, Result, Session};
use crate::layer_place::{Place, insert_new};

const CMD: &str = "ai.applyExtractedText";
/// More blocks or lines than any page holds; caps the work one call can ask for.
const MAX_BLOCKS: usize = 200;
const MAX_LINES: usize = 500;
/// Fitting passes per line: size, then tracking.
const FIT_PASSES: usize = 2;
/// Largest coordinate accepted, in document px (the canvas limit with room for turned frames).
const MAX_COORD: f64 = 1.0e6;

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

/// One line of a block, validated.
#[derive(Clone, Debug)]
struct Line {
    text: String,
    /// Ink box in the block frame (straight blocks), `[u0, v0, u1, v1]`.
    ink: Option<[f64; 4]>,
    font: Option<String>,
    font_style: Option<String>,
    weight: Option<f64>,
    faux_bold: bool,
    size_px: Option<f64>,
    tracking: f64,
    color: Option<String>,
    /// OCR confidence or font match below what a reader would trust without looking.
    doubtful: bool,
}

#[derive(Clone, Debug)]
enum Kind {
    Straight { vertical: bool, angle: f64, align: &'static str },
    Path { cx: f64, cy: f64, r: f64, start: f64, cw: bool },
}

#[derive(Clone, Debug)]
struct Block {
    kind: Kind,
    lines: Vec<Line>,
}

fn finite(v: Option<&Value>, what: &str) -> Result<f64> {
    v.and_then(Value::as_f64).filter(|f| f.is_finite() && f.abs() <= MAX_COORD).ok_or_else(|| bad(format!("`{what}` must be a finite number")))
}

fn quad(v: Option<&Value>, what: &str) -> Result<[f64; 4]> {
    let a = v.and_then(Value::as_array).filter(|a| a.len() == 4).ok_or_else(|| bad(format!("`{what}` must be [x0,y0,x1,y1]")))?;
    let mut out = [0.0; 4];
    for (slot, x) in out.iter_mut().zip(a) {
        *slot = finite(Some(x), what)?;
    }
    if out[2] <= out[0] || out[3] <= out[1] {
        return Err(bad(format!("`{what}` is empty")));
    }
    Ok(out)
}

fn parse_line(it: &Value, needs_ink: bool, i: usize) -> Result<Line> {
    let text = it.get("text").and_then(Value::as_str).map(str::trim).unwrap_or("").to_string();
    if text.is_empty() || text.chars().count() > 2000 {
        return Err(bad(format!("line {i}: `text` must be 1..=2000 characters")));
    }
    let num = |k: &str| it.get(k).and_then(Value::as_f64).filter(|f| f.is_finite());
    let ink = match it.get("ink_box") {
        None | Some(Value::Null) if !needs_ink => None,
        v => Some(quad(v, "ink_box")?),
    };
    Ok(Line {
        text,
        ink,
        font: it.get("font").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
        font_style: it.get("font_style").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string),
        weight: num("weight").map(|w| w.clamp(1.0, 1000.0)),
        faux_bold: it.get("faux_bold").and_then(Value::as_bool).unwrap_or(false),
        size_px: num("size_px").map(|s| s.clamp(1.0, 4000.0)),
        tracking: num("tracking").unwrap_or(0.0).clamp(-1000.0, 10000.0),
        color: it.get("color").and_then(Value::as_str).map(str::to_string),
        doubtful: num("confidence").is_some_and(|c| c < 0.8) || num("font_score").is_some_and(|f| f < 0.6),
    })
}

fn parse_blocks(p: &Value) -> Result<Vec<Block>> {
    let arr = p.get("blocks").and_then(Value::as_array).ok_or_else(|| bad("missing `blocks` array"))?;
    if arr.is_empty() {
        return Err(bad("圖片中沒有偵測到文字"));
    }
    if arr.len() > MAX_BLOCKS {
        return Err(bad(format!("at most {MAX_BLOCKS} text blocks per call")));
    }
    let mut total = 0usize;
    let mut out = Vec::with_capacity(arr.len());
    for (b, blk) in arr.iter().enumerate() {
        let kind = match blk.get("kind").and_then(Value::as_str) {
            Some("straight") => {
                let vertical = match blk.get("orientation").and_then(Value::as_str) {
                    None | Some("horizontal") => false,
                    Some("vertical") => true,
                    Some(o) => return Err(bad(format!("block {b}: unknown orientation `{o}`"))),
                };
                let angle = blk.get("angle_deg").map_or(Ok(0.0), |v| finite(Some(v), "angle_deg"))?;
                let align = match blk.get("align").and_then(Value::as_str) {
                    None | Some("left") => "left",
                    Some("center") => "center",
                    Some("right") => "right",
                    Some(a) => return Err(bad(format!("block {b}: unknown align `{a}`"))),
                };
                Kind::Straight { vertical, angle, align }
            }
            Some("path") => {
                let c = blk.get("center").and_then(Value::as_array).filter(|a| a.len() == 2).ok_or_else(|| bad(format!("block {b}: `center` must be [x,y]")))?;
                let r = finite(blk.get("radius"), "radius")?;
                if r < 1.0 {
                    return Err(bad(format!("block {b}: `radius` must be at least 1 px")));
                }
                Kind::Path {
                    cx: finite(c.first(), "center")?,
                    cy: finite(c.get(1), "center")?,
                    r,
                    start: finite(blk.get("start_deg"), "start_deg")?.to_radians(),
                    cw: blk.get("clockwise").and_then(Value::as_bool).unwrap_or(true),
                }
            }
            other => return Err(bad(format!("block {b}: `kind` must be straight or path, not {other:?}"))),
        };
        let lines_v = blk.get("lines").and_then(Value::as_array).ok_or_else(|| bad(format!("block {b}: missing `lines`")))?;
        if lines_v.is_empty() {
            return Err(bad(format!("block {b}: no lines")));
        }
        if matches!(kind, Kind::Path { .. }) && lines_v.len() != 1 {
            return Err(bad(format!("block {b}: path text has exactly one line")));
        }
        total = total.saturating_add(lines_v.len());
        if total > MAX_LINES {
            return Err(bad(format!("at most {MAX_LINES} text lines per call")));
        }
        let needs_ink = matches!(kind, Kind::Straight { .. });
        let lines = lines_v.iter().enumerate().map(|(i, l)| parse_line(l, needs_ink, i)).collect::<Result<Vec<_>>>()?;
        out.push(Block { kind, lines });
    }
    Ok(out)
}

/// Bounds of the pixels of `s` at least half covered: the same split the worker's ink mask makes.
fn ink_bounds(s: &Surface) -> Option<Rect> {
    let cb = s.content_bounds();
    if cb.width() == 0 || cb.height() == 0 {
        return None;
    }
    let (w, h) = (cb.width() as usize, cb.height() as usize);
    let px = s.read_region(cb);
    let ch = px.len().checked_div(w.checked_mul(h)?)?;
    if ch == 0 {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let a = px.get((y * w + x) * ch + ch - 1).copied().unwrap_or(0.0);
            if a >= 0.5 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    (x0 < x1).then(|| Rect::new(cb.x0 + x0 as i32, cb.y0 + y0 as i32, cb.x0 + x1 as i32, cb.y0 + y1 as i32))
}

fn rendered_ink(t: &TextLayer) -> Option<Rect> {
    t.cache.as_ref().and_then(ink_bounds)
}

/// `type.create` params for a line: its text, character style and orientation.
fn line_params(line: &Line, vertical: bool, pt_per_px: f64, fallback: Option<&Line>) -> Value {
    let size_px = line.size_px.or(fallback.and_then(|f| f.size_px)).unwrap_or(24.0);
    let mut p = json!({
        "text": line.text,
        "size": (size_px * pt_per_px).clamp(0.1, 1296.0),
        "tracking": line.tracking.round(),
        "orientation": if vertical { "vertical" } else { "horizontal" },
        "fauxBold": line.faux_bold,
    });
    let styled = if line.font.is_some() { Some(line) } else { fallback };
    if let Some(s) = styled {
        if let Some(c) = s.color.as_ref().or(line.color.as_ref()) {
            p["color"] = json!(c);
        }
        if let Some(f) = &s.font {
            p["font"] = json!(f);
            match (&s.font_style, s.weight) {
                (Some(style), _) => p["fontStyle"] = json!(style),
                (None, Some(w)) => p["weight"] = json!(w),
                _ => {}
            }
        }
    }
    if let Some(c) = &line.color {
        p["color"] = json!(c);
    }
    p
}

/// A one-line layer fitted, in the block frame, to `ink`; returns it with its pen origin.
fn fitted_line(s: &Session, doc: &Document, params: &Value, ink: [f64; 4], vertical: bool) -> Result<(TextLayer, f64, f64)> {
    let pt_per_px = 72.0 / f64::from(doc.resolution_dpi.max(1.0));
    let mut t = crate::type_cmds::new_text_layer(s, params, CMD)?;
    let (tw, th) = (ink[2] - ink[0], ink[3] - ink[1]);
    let n = t.text.chars().filter(|c| !(vertical && c.is_whitespace())).count().max(1);
    let (mut x, mut y) = (ink[0], ink[3]);
    t.transform = Affine::translate(x, y);
    for _ in 0..FIT_PASSES {
        crate::type_cmds::refresh(doc, &mut t);
        let Some(r) = rendered_ink(&t) else { break };
        let Some(run) = t.runs.first_mut() else { break };
        let (rw, rh) = (f64::from(r.width()), f64::from(r.height()));
        let (cross_t, cross_r) = if vertical { (tw, rw) } else { (th, rh) };
        if cross_r > 0.0 {
            run.style.size_pt = ((f64::from(run.style.size_pt) * cross_t / cross_r).clamp(0.1, 1296.0)) as f32;
        }
        let main_t = if vertical { th } else { tw };
        let main_r = if vertical { rh } else { rw } * cross_t / cross_r.max(1.0);
        if n > 1 {
            let em_px = f64::from(run.style.size_pt) / pt_per_px;
            let gap_px = (main_t - main_r) / (n - 1) as f64;
            let tracking = f64::from(run.style.tracking) + gap_px / em_px.max(0.01) * 1000.0;
            run.style.tracking = tracking.clamp(-1000.0, 10000.0).round() as f32;
        }
        t.sync_summary();
    }
    crate::type_cmds::refresh(doc, &mut t);
    if let Some(r) = rendered_ink(&t) {
        x += ink[0] - f64::from(r.x0);
        y += ink[1] - f64::from(r.y0);
        t.transform = Affine::translate(x, y);
        crate::type_cmds::refresh(doc, &mut t);
    }
    Ok((t, x, y))
}

/// `R(θ) · T(tx, ty)`: lay out level at (tx, ty) in the block frame, then turn by θ.
fn turned(angle_deg: f64, tx: f64, ty: f64) -> Affine {
    let (s, c) = angle_deg.to_radians().sin_cos();
    Affine { m: [c, s, -s, c, c * tx - s * ty, s * tx + c * ty] }
}

fn straight_layer(s: &Session, doc: &Document, lines: &[Line], vertical: bool, angle: f64, align: &str) -> Result<TextLayer> {
    let pt_per_px = 72.0 / f64::from(doc.resolution_dpi.max(1.0));
    let fallback = lines.iter().find(|l| l.font.is_some());
    let mut fitted = Vec::with_capacity(lines.len());
    for line in lines {
        let ink = line.ink.ok_or_else(|| bad("straight lines need `ink_box`"))?;
        fitted.push(fitted_line(s, doc, &line_params(line, vertical, pt_per_px, fallback), ink, vertical)?);
    }
    let union = lines.iter().filter_map(|l| l.ink).fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
    let (mut t, mut x, mut y) = match fitted.len() {
        0 => return Err(bad("empty block")),
        1 => fitted.swap_remove(0),
        _ => {
            // One point-text layer: lines joined by paragraph breaks, each with the style it was
            // fitted with and the measured distance from the line before as its leading.
            let text: String = lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n");
            let mut params = line_params(&lines[0], vertical, pt_per_px, fallback);
            params["text"] = json!(text);
            params["align"] = json!(align);
            let mut t = crate::type_cmds::new_text_layer(s, &params, CMD)?;
            let spacing = |i: usize| -> f64 {
                let (a, b) = (&fitted[i - 1], &fitted[i]);
                if vertical { a.1 - b.1 } else { b.2 - a.2 }
            };
            let mut runs = Vec::with_capacity(fitted.len());
            for (i, (lt, _, _)) in fitted.iter().enumerate() {
                let Some(first) = lt.runs.first() else { continue };
                let mut style = first.style.clone();
                let lead = if i == 0 { spacing(1) } else { spacing(i) };
                style.leading_pt = Some((lead.abs() * pt_per_px).clamp(0.1, 5000.0) as f32);
                let len = lt.text.len() + usize::from(i + 1 < fitted.len());
                runs.push(photocraft_doc::text::TextRun { len, style });
            }
            if runs.iter().map(|r| r.len).sum::<usize>() == t.text.len() {
                t.runs = runs;
            }
            t.sync_summary();
            let (x0, y0) = (fitted[0].1, fitted[0].2);
            (t, x0, y0)
        }
    };
    // Land the layer's ink on the block's ink (the anchor of centred or right-aligned text is
    // not its ink's corner), then turn it.
    t.transform = Affine::translate(x, y);
    crate::type_cmds::refresh(doc, &mut t);
    if let Some(r) = rendered_ink(&t) {
        x += union[0] - f64::from(r.x0);
        y += union[1] - f64::from(r.y0);
    }
    t.transform = turned(angle, x, y);
    crate::type_cmds::refresh(doc, &mut t);
    Ok(t)
}

/// A closed circle of radius `r` around (cx, cy) starting at angle `start` (radians, y down)
/// and running clockwise on screen (`cw`) or counter-clockwise: four cubic quarter arcs.
fn circle(cx: f64, cy: f64, r: f64, start: f64, cw: bool) -> Subpath {
    let k = 4.0 / 3.0 * (std::f64::consts::PI / 8.0).tan() * r;
    let dir = if cw { 1.0 } else { -1.0 };
    let knots = (0..4)
        .map(|i| {
            let a = start + dir * f64::from(i) * std::f64::consts::FRAC_PI_2;
            let (s, c) = a.sin_cos();
            let (px, py) = (cx + r * c, cy + r * s);
            // Tangent in the direction of travel.
            let (tx, ty) = (-s * dir, c * dir);
            Knot::smooth(Point::new(px, py), Point::new(px - k * tx, py - k * ty), Point::new(px + k * tx, py + k * ty))
        })
        .collect();
    Subpath { closed: true, knots, op: PathOp::Combine }
}

fn path_layer(s: &Session, doc: &Document, line: &Line, kind: &Kind) -> Result<TextLayer> {
    let Kind::Path { cx, cy, r, start, cw } = *kind else { return Err(bad("not a path block")) };
    let pt_per_px = 72.0 / f64::from(doc.resolution_dpi.max(1.0));
    let mut t = crate::type_cmds::new_text_layer(s, &line_params(line, false, pt_per_px, None), CMD)?;
    t.shape = TextShape::Path { path: circle(cx, cy, r, start, cw), start: 0.0, end: None, flip: false };
    t.transform = Affine::IDENTITY;
    t.orientation = Orientation::Horizontal;
    t.sync_summary();
    crate::type_cmds::refresh(doc, &mut t);
    Ok(t)
}

fn layer_name(lines: &[Line]) -> String {
    let text: String = lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" ");
    let head: String = text.chars().take(24).collect();
    let mut name = if text.chars().count() > 24 { format!("{head}…") } else { head };
    if lines.iter().any(|l| l.doubtful) {
        name.push_str("（待確認）");
    }
    name
}

fn apply_extracted_text(s: &mut Session, p: &Value) -> Result<Value> {
    let doc = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
    let blocks = parse_blocks(p)?;
    let label = p.get("name").and_then(Value::as_str).filter(|n| !n.trim().is_empty()).unwrap_or("擷取文字").to_string();

    let mut layers: Vec<(String, &'static str, TextLayer)> = Vec::new();
    let mut skipped = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        if b.lines.iter().all(|l| l.font.is_none()) {
            skipped.push(json!({"block": i, "text": layer_name(&b.lines), "reason": "no matching font"}));
            continue;
        }
        let (t, kind) = match b.kind {
            Kind::Straight { vertical, angle, align } => (straight_layer(s, &doc, &b.lines, vertical, angle, align)?, "straight"),
            Kind::Path { .. } => (path_layer(s, &doc, &b.lines[0], &b.kind)?, "path"),
        };
        layers.push((layer_name(&b.lines), kind, t));
    }
    if layers.is_empty() {
        return Err(bad("沒有可建立的文字圖層（找不到相符字型）"));
    }

    let mut ids = Vec::new();
    s.edit(&format!("AI: {label}"), |doc, active| {
        let mut anchor = *active;
        for (name, _, t) in layers.iter().cloned() {
            let id = insert_new(doc, anchor, Layer::new(name, LayerContent::Text(t)), Place::Above);
            ids.push(id);
            anchor = Some(id);
        }
        *active = anchor;
        Ok(())
    })?;

    let st = s.active().ok_or(EngineError::NoDocument)?;
    let report: Vec<Value> = ids
        .iter()
        .zip(&layers)
        .filter_map(|(id, (_, kind, _))| st.doc.layer(*id).map(|l| (id, kind, l)))
        .map(|(id, kind, l)| {
            let bounds = l.surface().map(|c| c.content_bounds()).map(|r| [r.x0, r.y0, r.x1, r.y1]);
            json!({"layer": id.0, "name": l.name, "kind": kind, "bounds": bounds})
        })
        .collect();
    Ok(json!({"layers": report, "skipped": skipped}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Apply Extracted Text as Type Layers",
        menu: &[],
        shortcut: None,
        params: r##"{"blocks":[{"kind":"straight","orientation":"horizontal|vertical","angle_deg":num,"align":"left|center|right","lines":[{"text":str,"ink_box":[u0,v0,u1,v1],"font":str?,"font_style":str?,"weight":num?,"faux_bold":bool?,"size_px":num?,"tracking":num?,"color":"#rrggbb"?,"confidence":num?,"font_score":num?}]}|{"kind":"path","center":[x,y],"radius":px,"start_deg":num,"clockwise":bool,"lines":[{…one line…}]}],"name":str?}"##,
        enabled: has_doc,
        run: apply_extracted_text,
        journal: true,
    }]
}

#[cfg(test)]
mod tests;
