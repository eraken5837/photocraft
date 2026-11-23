//! AI integration document commands: non-destructive layer import, source snapshot export,
//! and native selection / layer-mask export for local AI inference workers.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Document, Layer, LayerContent, LayerId, Size};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use super::enabled::has_doc;
use super::{CommandSpec, EngineError, Result, Session};
use crate::layer_place::{Place, insert_new};

const CMD_APPLY: &str = "ai.applyLayer";
const CMD_EXPORT_SOURCE: &str = "ai.exportSource";
const CMD_EXPORT_MASK: &str = "ai.exportMask";
const CMD_EXTRACT_SELECTION: &str = "ai.extractSelection";

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn other(msg: impl Into<String>) -> EngineError {
    EngineError::Other(msg.into())
}

#[cfg(not(target_arch = "wasm32"))]
fn read_bytes(path: &str) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| other(format!("failed to read `{path}`: {e}")))
}

#[cfg(target_arch = "wasm32")]
fn read_bytes(_path: &str) -> Result<Vec<u8>> {
    Err(other("local AI file import requires the desktop app"))
}

#[cfg(not(target_arch = "wasm32"))]
fn write_bytes(path: &str, bytes: &[u8]) -> Result<()> {
    let p = std::path::Path::new(path);
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| other(format!("failed to create dir for `{path}`: {e}")))?;
    }
    std::fs::write(p, bytes).map_err(|e| other(format!("failed to write `{path}`: {e}")))
}

#[cfg(target_arch = "wasm32")]
fn write_bytes(_path: &str, _bytes: &[u8]) -> Result<()> {
    Err(other("local AI file export requires the desktop app"))
}

/// An AI super-resolution result of exactly `width` x `height` pixels, in `format` (an RGB
/// format with alpha), for Image Size to put in place of a layer's resampled pixels.
pub(crate) fn decode_upscaled(cmd: &str, path: &str, width: u32, height: u32, format: PixelFormat) -> Result<Surface> {
    if format.mode != ColorMode::Rgb || !format.alpha {
        return Err(bad(cmd, "AI super-resolution needs an RGB document"));
    }
    let bytes = read_bytes(path)?;
    let imported = photocraft_io::import(path, &bytes).map_err(|e| other(format!("decode `{path}`: {e}")))?.document;
    if (imported.size.width, imported.size.height) != (width, height) {
        return Err(bad(cmd, format!("`{path}` is {} x {} px, not the new size {width} x {height} px", imported.size.width, imported.size.height)));
    }
    let surface = first_raster_surface(&imported).ok_or_else(|| other(format!("`{path}` contained no raster layer")))?;
    let canvas = Rect::from_xywh(0, 0, width, height);
    let px = surface.read_region(canvas);
    if px.len() != (width as usize).saturating_mul(height as usize).saturating_mul(4) {
        return Err(bad(cmd, format!("`{path}` is not an RGBA image")));
    }
    let mut out = Surface::new(format);
    out.write_region(canvas, &px);
    out.prune();
    Ok(out)
}

fn first_raster_surface(doc: &Document) -> Option<Surface> {
    for layer in &doc.layers {
        if let LayerContent::Raster(s) = &layer.content {
            return Some(s.clone());
        }
    }
    None
}

/// Imports a verified image file as a new raster layer above the active layer,
/// preserving the original layers and recording one Undo/Redo history entry.
fn apply_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    if let Some(document) = p.get("document").and_then(Value::as_u64)
        && st.doc.id.0 != document
    {
        return Err(bad(CMD_APPLY, "請切回生成任務的原始文件後再套用"));
    }
    let anchor = p.get("source_layer").and_then(Value::as_u64).map(LayerId);
    if anchor.is_some_and(|id| st.doc.layer(id).is_none()) {
        return Err(bad(CMD_APPLY, "生成來源圖層已不存在"));
    }
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| bad(CMD_APPLY, "missing non-empty `path`"))?;
    let name = p
        .get("name")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .unwrap_or("AI Result")
        .to_string();

    let bytes = read_bytes(path)?;
    let mut imported = photocraft_io::import(path, &bytes).map_err(|e| other(format!("decode `{path}`: {e}")))?.document;
    // `fit_canvas`: the model renders at a size it supports; stretch the result to the full canvas.
    if p.get("fit_canvas").and_then(Value::as_bool) == Some(true) {
        let (cw, ch) = (st.doc.size.width, st.doc.size.height);
        if (imported.size.width, imported.size.height) != (cw, ch) {
            crate::image_cmds::resample_doc(&mut imported, CMD_APPLY, cw, ch, photocraft_algo::resample::Resample::Bicubic)?;
        }
    }
    let width = imported.size.width;
    let height = imported.size.height;
    let surface = first_raster_surface(&imported).ok_or_else(|| other(format!("`{path}` contained no raster layer")))?;

    let mut inserted_id = LayerId(0);
    let fmt = surface.format();
    s.edit(&format!("AI: {name}"), |doc, active| {
        let mut layer = Layer::raster(name.clone(), fmt);
        layer.content = LayerContent::Raster(surface.clone());
        if p.get("prompt").and_then(Value::as_str).is_some() {
            let metadata = serde_json::to_vec(p).map_err(|e| other(e.to_string()))?;
            layer.psd_blocks.push((*b"aiPr", std::sync::Arc::new(metadata)));
        }
        let anchor = anchor.or(*active);
        inserted_id = insert_new(doc, anchor, layer, Place::Above);
        *active = Some(inserted_id);
        Ok(())
    })?;

    Ok(json!({
        "layer": inserted_id.0,
        "name": name,
        "width": width,
        "height": height,
    }))
}

/// Exports the active layer or full visible composite as a PNG snapshot for AI input.
fn export_source(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| bad(CMD_EXPORT_SOURCE, "missing non-empty `path`"))?;
    let source = p.get("source").and_then(Value::as_str).unwrap_or("composite");
    let d = s.active().ok_or(EngineError::NoDocument)?;

    let export_doc = match source {
        "composite" => (*d.doc).clone(),
        "activeLayer" => {
            let id = p
                .get("layer")
                .and_then(Value::as_u64)
                .map(LayerId)
                .or(d.active_layer)
                .ok_or_else(|| bad(CMD_EXPORT_SOURCE, "no active layer to export"))?;
            crate::layer_menu_cmds::layer_document(&d.doc, id)?
        }
        other_src => return Err(bad(CMD_EXPORT_SOURCE, format!("unknown `source`: `{other_src}` (use `composite` or `activeLayer`)"))),
    };

    let out = photocraft_io::export(&export_doc, path, &Default::default()).map_err(|e| other(e.to_string()))?;
    write_bytes(path, &out.bytes)?;
    Ok(json!({
        "path": path,
        "source": source,
        "width": export_doc.size.width,
        "height": export_doc.size.height,
        "bytes": out.bytes.len(),
    }))
}

/// Renders a single-channel mask surface (selection or layer mask) into a document-sized
/// grayscale 8-bit PNG (white=255 editable, black=0 preserved).
fn export_mask(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| bad(CMD_EXPORT_MASK, "missing non-empty `path`"))?;
    let source = p.get("source").and_then(Value::as_str).unwrap_or("auto");
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let w = d.doc.size.width;
    let h = d.doc.size.height;
    let area = Rect::new(0, 0, w as i32, h as i32);

    let layer_mask = d
        .active_layer
        .and_then(|id| d.doc.layer(id))
        .and_then(|l| l.mask.as_ref())
        .map(|m| &m.surface);
    let doc_sel = d.doc.selection.as_ref();

    let (chosen_surface, used_kind) = match source {
        "selection" => (doc_sel.ok_or_else(|| bad(CMD_EXPORT_MASK, "document has no active selection"))?, "selection"),
        "layerMask" => (layer_mask.ok_or_else(|| bad(CMD_EXPORT_MASK, "active layer has no layer mask"))?, "layerMask"),
        "auto" => {
            if let Some(sel) = doc_sel {
                (sel, "selection")
            } else if let Some(lm) = layer_mask {
                (lm, "layerMask")
            } else {
                return Err(bad(CMD_EXPORT_MASK, "no active selection or layer mask found"));
            }
        }
        other_src => return Err(bad(CMD_EXPORT_MASK, format!("unknown `source`: `{other_src}` (use `auto`, `selection`, or `layerMask`)"))),
    };

    let mask_buf = photocraft_algo::selection::mask_from_surface(Some(chosen_surface), area);
    let mut rgb_surface = Surface::new(PixelFormat::RGBA8);
    let mut rgba_pixels: Vec<f32> = Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(4));
    for &v in &mask_buf {
        let c = v.clamp(0.0, 1.0);
        rgba_pixels.extend_from_slice(&[c, c, c, 1.0]);
    }
    rgb_surface.write_region(area, &rgba_pixels);

    let mut mask_doc = Document::new("ai-mask", Size::new(w, h), ColorMode::Rgb, SampleType::U8);
    let mut mask_layer = Layer::raster("Mask", PixelFormat::RGBA8);
    mask_layer.content = LayerContent::Raster(rgb_surface);
    mask_doc.layers.push(mask_layer);

    let out = photocraft_io::export(&mask_doc, path, &Default::default()).map_err(|e| other(e.to_string()))?;
    write_bytes(path, &out.bytes)?;
    Ok(json!({
        "path": path,
        "kind": used_kind,
        "width": w,
        "height": h,
        "bytes": out.bytes.len(),
    }))
}

/// Copies the current canvas selection into a new raster layer (preserving its position and
/// alpha/mask) and exports the cropped selection region as PNG for AI reverse-prompting.
fn extract_selection(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| bad(CMD_EXTRACT_SELECTION, "missing non-empty `path`"))?;
    let name = p
        .get("name")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .unwrap_or("反推框選圖層")
        .to_string();

    let (doc_clone, doc_w, doc_h) = {
        let d = s.active().ok_or(EngineError::NoDocument)?;
        (d.doc.clone(), d.doc.size.width, d.doc.size.height)
    };
    let sel_surface = doc_clone.selection.as_ref().ok_or_else(|| bad(CMD_EXTRACT_SELECTION, "請先在畫布上框選範圍"))?;
    let full_area = Rect::new(0, 0, doc_w as i32, doc_h as i32);
    let full_mask = photocraft_algo::selection::mask_from_surface(Some(sel_surface), full_area);

    let (mut min_x, mut min_y) = (i32::MAX, i32::MAX);
    let (mut max_x, mut max_y) = (i32::MIN, i32::MIN);
    for y in 0..(doc_h as i32) {
        let row = (y as usize).saturating_mul(doc_w as usize);
        for x in 0..(doc_w as i32) {
            if full_mask.get(row.saturating_add(x as usize)).copied().unwrap_or(0.0) > 0.002 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return Err(bad(CMD_EXTRACT_SELECTION, "框選範圍為空，請重新框選"));
    }

    let bounds = Rect::new(min_x, min_y, max_x + 1, max_y + 1);
    let bw = bounds.width() as u32;
    let bh = bounds.height() as u32;
    let comp = photocraft_compose::render(&doc_clone, bounds);

    let mut rgba = Vec::with_capacity((bw as usize).saturating_mul(bh as usize).saturating_mul(4));
    for ly in 0..(bh as i32) {
        let doc_y = (bounds.y0 + ly) as usize;
        for lx in 0..(bw as i32) {
            let doc_x = (bounds.x0 + lx) as usize;
            let m = full_mask.get(doc_y.saturating_mul(doc_w as usize).saturating_add(doc_x)).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let idx = (ly as usize).saturating_mul(bw as usize).saturating_add(lx as usize);
            let px = comp.px.get(idx).copied().unwrap_or([0.0, 0.0, 0.0, 0.0]);
            rgba.extend_from_slice(&[px[0], px[1], px[2], (px[3] * m).clamp(0.0, 1.0)]);
        }
    }

    // 1. Create the new layer placed at the exact document bounds of the selection
    let mut layer_surface = Surface::new(PixelFormat::RGBA8);
    layer_surface.write_region(bounds, &rgba);

    let mut inserted_id = LayerId(0);
    s.edit(&format!("AI: {name}"), |doc, active| {
        let mut layer = Layer::raster(name.clone(), PixelFormat::RGBA8);
        layer.content = LayerContent::Raster(layer_surface.clone());
        let anchor = *active;
        inserted_id = insert_new(doc, anchor, layer, Place::Above);
        *active = Some(inserted_id);
        Ok(())
    })?;

    // 2. Export the cropped selection region (0, 0, bw, bh) as PNG for JoyCaption + Gemma 4
    let mut crop_surface = Surface::new(PixelFormat::RGBA8);
    crop_surface.write_region(Rect::new(0, 0, bw as i32, bh as i32), &rgba);
    let mut crop_doc = Document::new("ai-selection-crop", Size::new(bw, bh), ColorMode::Rgb, SampleType::U8);
    let mut crop_layer = Layer::raster("Selection", PixelFormat::RGBA8);
    crop_layer.content = LayerContent::Raster(crop_surface);
    crop_doc.layers.push(crop_layer);

    let out = photocraft_io::export(&crop_doc, path, &Default::default()).map_err(|e| other(e.to_string()))?;
    write_bytes(path, &out.bytes)?;

    Ok(json!({
        "layer": inserted_id.0,
        "name": name,
        "path": path,
        "width": bw,
        "height": bh,
        "bounds": [bounds.x0, bounds.y0, bounds.x1, bounds.y1],
        "bytes": out.bytes.len(),
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: CMD_APPLY,
            label: "Apply AI Result as New Layer",
            menu: &[],
            shortcut: None,
            params: r#"{"path":str,"name":str?,"fit_canvas":bool=false}"#,
            enabled: has_doc,
            run: apply_layer,
            journal: true,
        },
        CommandSpec {
            id: CMD_EXPORT_SOURCE,
            label: "Export Source Snapshot for AI",
            menu: &[],
            shortcut: None,
            params: r#"{"path":str,"source":"composite|activeLayer"="composite","layer":u64?}"#,
            enabled: has_doc,
            run: export_source,
            journal: false,
        },
        CommandSpec {
            id: CMD_EXPORT_MASK,
            label: "Export Selection or Layer Mask for AI",
            menu: &[],
            shortcut: None,
            params: r#"{"path":str,"source":"auto|selection|layerMask"="auto"}"#,
            enabled: has_doc,
            run: export_mask,
            journal: false,
        },
        CommandSpec {
            id: CMD_EXTRACT_SELECTION,
            label: "Copy Selection to New Layer and Export for AI Reverse Prompt",
            menu: &[],
            shortcut: None,
            params: r#"{"path":str,"name":str?}"#,
            enabled: has_doc,
            run: extract_selection,
            journal: true,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_layer_adds_new_layer_supports_undo_redo_and_psd_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let src_png = dir.path().join("ai_out.png");
        let psd_path = dir.path().join("roundtrip.psd");

        // Create a tiny source PNG using PhotoCraft's own exporter
        let mut img_doc = Document::new("src", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        let px = [0.8_f32, 0.2, 0.3, 1.0].repeat(32 * 32);
        surf.write_region(Rect::new(0, 0, 32, 32), &px);
        let mut gen_layer = Layer::raster("Gen", PixelFormat::RGBA8);
        gen_layer.content = LayerContent::Raster(surf);
        img_doc.layers.push(gen_layer);
        let png_bytes = photocraft_io::export(&img_doc, "ai_out.png", &Default::default()).unwrap().bytes;
        std::fs::write(&src_png, &png_bytes).unwrap();

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        let before_count = s.active().unwrap().doc.layers.len();

        let res = s
            .execute(CMD_APPLY, json!({"path": src_png.to_string_lossy(), "name": "Qwen Result"}))
            .unwrap();
        assert_eq!(res["width"], 32);
        assert_eq!(res["height"], 32);
        assert_eq!(s.active().unwrap().doc.layers.len(), before_count + 1);

        // Undo restores original layer count
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(s.active().unwrap().doc.layers.len(), before_count);

        // Redo brings AI layer back
        s.execute("edit.redo", json!({})).unwrap();
        assert_eq!(s.active().unwrap().doc.layers.len(), before_count + 1);

        // PSD save and reload preserves the AI layer
        let psd_bytes = photocraft_io::export(&s.active().unwrap().doc, "roundtrip.psd", &Default::default()).unwrap().bytes;
        std::fs::write(&psd_path, &psd_bytes).unwrap();
        let reloaded = photocraft_io::import("roundtrip.psd", &psd_bytes).unwrap().document;
        assert_eq!(reloaded.layers.len(), before_count + 1);
        assert!(reloaded.layers.iter().any(|l| l.name == "Qwen Result"));
    }

    /// A result rendered at the model's size is stretched to cover the whole canvas.
    #[test]
    fn apply_layer_fit_canvas_resamples_result_to_canvas_size() {
        let dir = tempfile::tempdir().unwrap();
        let src_png = dir.path().join("small.png");
        let mut img_doc = Document::new("src", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.write_region(Rect::new(0, 0, 32, 32), &[0.1_f32, 0.6, 0.9, 1.0].repeat(32 * 32));
        let mut gen_layer = Layer::raster("Gen", PixelFormat::RGBA8);
        gen_layer.content = LayerContent::Raster(surf);
        img_doc.layers.push(gen_layer);
        let png_bytes = photocraft_io::export(&img_doc, "small.png", &Default::default()).unwrap().bytes;
        std::fs::write(&src_png, &png_bytes).unwrap();

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 80, "height": 48})).unwrap();
        let res = s
            .execute(CMD_APPLY, json!({"path": src_png.to_string_lossy(), "fit_canvas": true, "prompt": "p"}))
            .unwrap();
        assert_eq!((res["width"].as_u64(), res["height"].as_u64()), (Some(80), Some(48)));
        let st = s.active().unwrap();
        let layer = st.doc.layer(LayerId(res["layer"].as_u64().unwrap())).unwrap();
        let LayerContent::Raster(surface) = &layer.content else { panic!("raster layer") };
        assert_eq!(surface.content_bounds(), Rect::new(0, 0, 80, 48));

        // Without the flag the result keeps its own size.
        let res = s.execute(CMD_APPLY, json!({"path": src_png.to_string_lossy()})).unwrap();
        assert_eq!((res["width"].as_u64(), res["height"].as_u64()), (Some(32), Some(32)));
    }

    #[test]
    fn apply_layer_and_export_reject_invalid_params_without_panicking() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        assert!(s.execute(CMD_APPLY, json!({})).is_err());
        assert!(s.execute(CMD_APPLY, json!({"path": "Z:/nonexistent/file.png"})).is_err());
        assert!(s.execute(CMD_EXPORT_SOURCE, json!({"path": "x.png", "source": "bogus"})).is_err());
        assert!(s.execute(CMD_EXPORT_MASK, json!({"path": "m.png", "source": "selection"})).is_err());
    }
}
