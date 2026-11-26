//! PDF import: craft-pdf (a Rust PDF reader and renderer built on Hayro) rasterizes the
//! selected pages, and each page becomes one artboard.
//!
//! Raster pages only: editable text and vector import would need craft-pdf's `interpret`
//! device and is not part of this importer. The renderer's hard output bounds (8192 px per
//! side and 64M px per page) and a document-wide strip budget are respected by lowering the
//! effective DPI, so each page keeps its physical size: pixels / resolution * 72 pt.
//!
//! The renderer is pure Rust and runs on every desktop platform: no shared library is loaded
//! or shipped, and a malformed file is reported as an error rather than taking the process down.
//!
//! Pages are drawn with the interpreter's default annotation settings, so annotations and
//! filled-in form fields are rendered; comments are not hidden.

use crate::{ImportOptions, ImportResult, IoError};
#[cfg(not(target_arch = "wasm32"))]
use craft_pdf::interpret::InterpreterSettings;
#[cfg(not(target_arch = "wasm32"))]
use craft_pdf::raster::{self, RenderCache};
#[cfg(not(target_arch = "wasm32"))]
use photocraft_color::{ColorMode, PixelFormat, SampleType};
#[cfg(not(target_arch = "wasm32"))]
use photocraft_doc::{Artboard, Document, Group, Layer, LayerContent};
#[cfg(not(target_arch = "wasm32"))]
use photocraft_geom::{Rect, Size};
use photocraft_raster::Interrupt;
#[cfg(not(target_arch = "wasm32"))]
use photocraft_raster::Surface;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
mod layers;

/// `%PDF-` magic. `.ai` files that start with it are PDFs and render through this importer.
#[cfg(test)]
pub fn is_pdf(bytes: &[u8]) -> bool {
    bytes.starts_with(b"%PDF-")
}

/// PDF import is not available in the web build.
#[cfg(target_arch = "wasm32")]
pub fn import(_name: &str, _bytes: &[u8], _opts: &ImportOptions, _ctl: &Interrupt) -> Result<ImportResult, IoError> {
    Err(IoError::Unsupported("PDF import needs the desktop build".into()))
}

/// Renders the selected PDF pages and opens each as one artboard.
#[cfg(not(target_arch = "wasm32"))]
pub fn import(name: &str, bytes: &[u8], opts: &ImportOptions, ctl: &Interrupt) -> Result<ImportResult, IoError> {
    /// The most pages one import renders.
    const MAX_PAGES: usize = 16;
    /// Gap between the artboards, in document pixels.
    const GAP: u32 = 80;
    /// The document-wide raster budget across every imported page, in pixels.
    const MAX_UNION_PIXELS: u64 = 200_000_000;
    /// The default pixel-memory budget when the caller sets none: a zero
    /// [`ImportOptions::flat_max_pixel_bytes`] still bounds the import.
    const DEFAULT_MAX_PIXEL_BYTES: u64 = 2 << 30;

    ctl.check().map_err(|_| IoError::Cancelled)?;
    let requested = if opts.pdf_dpi.is_finite() && opts.pdf_dpi > 0.0 { f64::from(opts.pdf_dpi) } else { 300.0 };
    let pdf = craft_pdf::open_slice_with_options(bytes, None, &craft_pdf::OpenOptions::default()).map_err(open_error)?;
    let total = pdf.pages().len();
    if total == 0 {
        return Err(IoError::Unsupported("PDF has no pages".into()));
    }
    let (first, last) = match opts.pdf_pages {
        Some((a, b)) => {
            let a = a.max(1);
            let b = if b == 0 { u32::MAX } else { b.max(a) };
            if u64::from(a) > total as u64 {
                return Err(IoError::Unsupported(format!("PDF page range starts at {a}, but the PDF has {total} pages")));
            }
            ((a as usize).min(total), (b as usize).min(total))
        }
        None => (1, total),
    };
    let page_count = last - first + 1;
    let count = page_count.min(MAX_PAGES);

    // Page sizes in points first: the effective DPI must fit the renderer's bounds without
    // changing any page's physical size.
    let mut sizes = Vec::with_capacity(count);
    for index in 0..count {
        let page = &pdf.pages()[first - 1 + index];
        let (width, height) = page.render_dimensions();
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(IoError::Unsupported(format!("PDF page {} has no area", first + index)));
        }
        sizes.push((f64::from(width), f64::from(height)));
        ctl.check().map_err(|_| IoError::Cancelled)?;
    }
    let dpi = effective_dpi(requested, &sizes, u64::from(raster::MAX_SIDE), raster::MAX_PIXELS, MAX_UNION_PIXELS);

    // PDF layers (optional content groups; an Illustrator file's top-level layers): each page
    // that marks some in its content opens as one pixel layer per group, bottom to top.
    let groups = layers::document_groups(&pdf);
    let mut page_orders: Vec<Vec<craft_pdf::syntax::object::ObjRef>> = Vec::with_capacity(count);
    let mut warnings = Vec::new();
    for index in 0..count {
        ctl.check().map_err(|_| IoError::Cancelled)?;
        let mut order = layers::page_order(&pdf.pages()[first - 1 + index], &groups);
        if order.len() > layers::MAX_PAGE_LAYERS {
            warnings.push(format!("PDF page {}: more than {} layers; the page was opened as one picture", first + index, layers::MAX_PAGE_LAYERS));
            order.clear();
        }
        page_orders.push(order);
    }

    let mut doc_width: u64 = 0;
    let mut doc_height: u64 = 0;
    let mut retained: u64 = 0;
    let mut layered_retained: u64 = 0;
    for (index, &(width_pt, height_pt)) in sizes.iter().enumerate() {
        let width = page_pixels(width_pt, dpi);
        let height = page_pixels(height_pt, dpi);
        doc_width = doc_width.saturating_add(u64::from(width)).saturating_add(if index + 1 < count { u64::from(GAP) } else { 0 });
        doc_height = doc_height.max(u64::from(height));
        let tiles_x = (u64::from(width)).div_ceil(256);
        let tiles_y = (u64::from(height)).div_ceil(256);
        let page_bytes = tiles_x.saturating_mul(tiles_y).saturating_mul(256 * 256 * 4);
        retained = retained.saturating_add(page_bytes);
        // Worst case: every layer and the unlayered remainder cover the whole page.
        let surfaces = match page_orders.get(index).map_or(0, Vec::len) {
            0 => 1,
            n => n as u64 + 1,
        };
        layered_retained = layered_retained.saturating_add(page_bytes.saturating_mul(surfaces));
    }
    if doc_width == 0 || doc_height == 0 {
        return Err(IoError::Unsupported("PDF pages have no area".into()));
    }
    if doc_width > u64::from(u32::MAX) || doc_height > u64::from(u32::MAX) {
        return Err(IoError::Unsupported("PDF import is too large at this DPI; lower the import DPI".into()));
    }
    // Retained tiles plus the converting page's raster (4 B/px); the f32 conversion runs in
    // 256-row bands, so it adds only a constant-sized buffer rather than a second full page.
    let max_page = sizes.iter().map(|&(w, h)| u64::from(page_pixels(w, dpi)) * u64::from(page_pixels(h, dpi))).max().unwrap_or(0);
    let estimate = retained.saturating_add(max_page.saturating_mul(4));
    let budget = if opts.flat_max_pixel_bytes > 0 { opts.flat_max_pixel_bytes } else { DEFAULT_MAX_PIXEL_BYTES };
    if estimate > budget {
        return Err(IoError::Unsupported(format!(
            "PDF import needs about {} MB of pixel memory; the limit is {} MB (lower the import DPI)",
            estimate >> 20,
            budget >> 20
        )));
    }
    if page_orders.iter().any(|order| !order.is_empty()) && layered_retained.saturating_add(max_page.saturating_mul(4)) > budget {
        warnings.push(format!(
            "PDF layers need up to {} MB of pixel memory (the limit is {} MB); the pages were opened as single pictures (lower the import DPI to keep the layers)",
            layered_retained >> 20,
            budget >> 20
        ));
        page_orders.iter_mut().for_each(Vec::clear);
    }

    if first > 1 || last < total || count < page_count {
        let shown_last = first + count - 1;
        let reason = if count < page_count { " (the page limit is 16)" } else { "" };
        warnings.push(format!("PDF has {total} pages; imported pages {first}-{shown_last}{reason}"));
    }
    if dpi + 0.5 < requested {
        warnings.push(format!("PDF was rendered at {:.0} dpi to fit the import limits", dpi.max(1.0)));
    }

    let mut doc = Document::new(name, Size::new(doc_width as u32, doc_height as u32), ColorMode::Rgb, SampleType::U8);
    doc.resolution_dpi = dpi as f32;
    #[cfg(feature = "pdf-editable")]
    let mut editable_text = false;
    let mut x: u32 = 0;
    for (index, &(width_pt, height_pt)) in sizes.iter().enumerate() {
        ctl.check().map_err(|_| IoError::Cancelled)?;
        let page_number = first + index;
        let page = &pdf.pages()[page_number - 1];
        let width = page_pixels(width_pt, dpi);
        let height = page_pixels(height_pt, dpi);
        // The DPI solve keeps these inside the renderer's bounds; re-check rather than panic if
        // rounding on an edge moves one pixel past them.
        if width > raster::MAX_SIDE || height > raster::MAX_SIDE || u64::from(width) * u64::from(height) > raster::MAX_PIXELS {
            return Err(IoError::Unsupported(format!("PDF page {page_number} is too large at {dpi:.0} dpi; lower the import DPI")));
        }
        let rect = Rect::new(x as i32, 0, (x + width) as i32, height as i32);
        #[cfg(feature = "pdf-editable")]
        if opts.pdf_editable {
            match crate::pdf_editable::page(page, rect, ctl, opts.pdf_placed_text) {
                Ok(layers) => {
                    if layers.iter().any(|layer| matches!(&layer.content, LayerContent::Text(_))) {
                        editable_text = true;
                    }
                    let group = Group { children: layers, expanded: true, artboard: Some(Artboard::new(rect)), frame_stroke: None };
                    doc.layers.push(Layer::new(format!("Page {page_number}"), LayerContent::Group(group)));
                    x = x.saturating_add(width).saturating_add(GAP);
                    ctl.progress((index + 1) as f32 / count as f32);
                    continue;
                }
                Err(crate::pdf_editable::EditableError::Cancelled) => return Err(IoError::Cancelled),
                Err(crate::pdf_editable::EditableError::Unsupported(reason)) => {
                    warnings.push(format!("PDF page {page_number}: {reason}; the page was rasterised"));
                }
            }
        }
        #[cfg(not(feature = "pdf-editable"))]
        if opts.pdf_editable {
            warnings.push(format!("PDF page {page_number}: editable PDF import is not built into this binary; the page was rasterised"));
        }
        // A cache per page, deliberately: a shared one would keep decoded images and fonts alive
        // across up to 16 pages outside the pixel budget, and would hide an image-decode warning
        // on a later page after the page that first hit it.
        let cache = RenderCache::new();
        if let Some(order) = page_orders.get(index).filter(|order| !order.is_empty()) {
            let mut diagnostics = raster::Diagnostics::default();
            let layer_rect = (x, width, height);
            // Content outside every layer is drawn whatever the layer toggles say, so it would be
            // repeated in each layer's render. Such a page (unlike an Illustrator file, which keeps
            // everything in layers) opens as one picture instead.
            let remainder = layers::overrides(&groups, order, None);
            let outside = render_transparent(page, &cache, dpi, layer_rect, remainder, ctl, &mut diagnostics).map_err(|e| render_error(page_number, dpi, e))?;
            if outside.is_none() {
                let mut children = Vec::with_capacity(order.len());
                for &id in order {
                    let shown = layers::overrides(&groups, order, Some(id));
                    let Some(surface) =
                        render_transparent(page, &cache, dpi, layer_rect, shown, ctl, &mut diagnostics).map_err(|e| render_error(page_number, dpi, e))?
                    else {
                        continue;
                    };
                    let Some(info) = groups.get(&id) else { continue };
                    let mut layer = Layer::new(info.name.clone(), LayerContent::Raster(surface));
                    layer.visible = info.visible;
                    children.push(layer);
                }
                push_diagnostics(&mut warnings, page_number, diagnostics);
                let group = Group { children, expanded: true, artboard: Some(Artboard::new(rect)), frame_stroke: None };
                doc.layers.push(Layer::new(format!("Page {page_number}"), LayerContent::Group(group)));
                x = x.saturating_add(width).saturating_add(GAP);
                ctl.progress((index + 1) as f32 / count as f32);
                continue;
            }
            warnings.push(format!("PDF page {page_number}: some content is outside the PDF layers; the page was opened as one picture"));
        }
        let options = raster::Options {
            scale: [(dpi / 72.0) as f32; 2],
            size: Some([width, height]),
            offset: [0.0, 0.0],
            // PDF pages composite onto white, as every PDF viewer and the previous importer did.
            // craft-pdf returns premultiplied RGBA8; an opaque background makes alpha 1, so the
            // bytes below can be written as straight alpha. A transparent background would need
            // un-premultiplying (dividing each colour by alpha) first.
            background: [255, 255, 255, 255],
            color_replacement: None,
        };
        let rendered = render_page(page, &cache, &options, Vec::new(), ctl).map_err(|error| render_error(page_number, dpi, error))?;
        push_diagnostics(&mut warnings, page_number, rendered.diagnostics);
        ctl.check().map_err(|_| IoError::Cancelled)?;

        let mut surface = Surface::new(PixelFormat::new(ColorMode::Rgb, SampleType::U8, true));
        let bytes = rendered.bytes();
        // Convert and write in row bands: the f32 buffer stays bounded instead of a second
        // 16-bytes-per-pixel copy of the whole page, and cancellation is polled per band.
        const BAND_ROWS: usize = 256;
        let row_bytes = width as usize * 4;
        let band_bytes = row_bytes.saturating_mul(BAND_ROWS);
        let mut data: Vec<f32> = Vec::new();
        if data.try_reserve_exact(band_bytes).is_err() {
            return Err(IoError::Unsupported(format!("PDF page {page_number} needs more memory than is available")));
        }
        for (band, rows) in bytes.chunks(band_bytes).enumerate() {
            ctl.check().map_err(|_| IoError::Cancelled)?;
            data.clear();
            data.extend(rows.iter().map(|&value| f32::from(value) / 255.0));
            let top = (band * BAND_ROWS) as i32;
            let band_height = (rows.len() / row_bytes) as u32;
            surface.write_region(Rect::from_xywh(x as i32, top, width, band_height), &data);
        }
        let layer = Layer::new(format!("Page {page_number}"), LayerContent::Raster(surface));
        let group = Group { children: vec![layer], expanded: true, artboard: Some(Artboard::new(rect)), frame_stroke: None };
        doc.layers.push(Layer::new(format!("Page {page_number}"), LayerContent::Group(group)));
        x = x.saturating_add(width).saturating_add(GAP);
        ctl.progress((index + 1) as f32 / count as f32);
    }
    #[cfg(feature = "pdf-editable")]
    if editable_text {
        warnings.push("PDF text uses fonts embedded in the PDF; it may change font when edited or reopened".into());
    }

    Ok(ImportResult { warnings, document: doc, source_read_only: false, preview_only: false })
}

/// Renders one page, forwarding `ctl`'s cancellation to craft-pdf while it interprets content.
///
/// craft-pdf checks `InterpreterSettings::cancelled` between content operators, so a dense
/// vector page (CAD, maps) can be stopped part-way through. `Interrupt` is a borrowed callback
/// while the setting needs an owned flag, so a scoped watcher thread copies one into the other
/// every few milliseconds until the render returns.
///
/// `ocg_overrides` (object number, generation, visible) turn PDF layers on or off on top of the
/// document's default configuration; empty keeps the defaults.
#[cfg(not(target_arch = "wasm32"))]
fn render_page<'a>(
    page: &'a craft_pdf::syntax::page::Page<'a>,
    cache: &RenderCache<'a>,
    options: &raster::Options,
    ocg_overrides: Vec<(i32, i32, bool)>,
    ctl: &Interrupt,
) -> Result<raster::Raster, raster::Error> {
    if ctl.cancelled() {
        return Err(raster::Error::Cancelled);
    }
    let cancelled = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let settings = InterpreterSettings { cancelled: Some(Arc::clone(&cancelled)), ocg_overrides: Arc::new(ocg_overrides), ..InterpreterSettings::default() };
    std::thread::scope(|scope| {
        let flag = Arc::clone(&cancelled);
        let done = Arc::clone(&finished);
        let ctl = *ctl;
        scope.spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if ctl.cancelled() {
                    flag.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        let rendered = raster::render(page, cache, &settings, options);
        finished.store(true, Ordering::Relaxed);
        rendered
    })
}

/// Adds a page's render warnings to the import's.
#[cfg(not(target_arch = "wasm32"))]
fn push_diagnostics(warnings: &mut Vec<String>, page_number: usize, diagnostics: raster::Diagnostics) {
    if diagnostics.image_decode_failed {
        warnings.push(format!("PDF page {page_number}: an image could not be decoded and is missing"));
    }
    // craft-pdf's hayro backend does not emit this flag yet (its README says so); keep the
    // warning ready so a backend that starts reporting font substitution needs no change here.
    if diagnostics.unsupported_font {
        warnings.push(format!("PDF page {page_number}: a font could not be used and was substituted, so text may look different"));
    }
    if diagnostics.content_truncated {
        warnings.push(format!("PDF page {page_number}: some content was omitted (a decode or memory limit)"));
    }
}

/// Renders the page with `ocg_overrides` onto transparency and returns the painted part as a
/// straight-alpha RGBA surface placed at `x` in the document, or `None` when nothing was painted.
/// Only the painted bounds are written, so a small layer keeps few tiles.
#[cfg(not(target_arch = "wasm32"))]
fn render_transparent<'a>(
    page: &'a craft_pdf::syntax::page::Page<'a>,
    cache: &RenderCache<'a>,
    dpi: f64,
    (x, width, height): (u32, u32, u32),
    ocg_overrides: Vec<(i32, i32, bool)>,
    ctl: &Interrupt,
    diagnostics: &mut raster::Diagnostics,
) -> Result<Option<Surface>, raster::Error> {
    let options =
        raster::Options { scale: [(dpi / 72.0) as f32; 2], size: Some([width, height]), offset: [0.0, 0.0], background: [0, 0, 0, 0], color_replacement: None };
    let rendered = render_page(page, cache, &options, ocg_overrides, ctl)?;
    diagnostics.image_decode_failed |= rendered.diagnostics.image_decode_failed;
    diagnostics.unsupported_font |= rendered.diagnostics.unsupported_font;
    diagnostics.content_truncated |= rendered.diagnostics.content_truncated;
    let bytes = rendered.bytes();
    let Some((x0, y0, x1, y1)) = layers::alpha_bounds(bytes, width) else {
        return Ok(None);
    };
    let mut surface = Surface::new(PixelFormat::new(ColorMode::Rgb, SampleType::U8, true));
    // Row bands keep the f32 buffer bounded, as in the opaque path; cancellation is polled per band.
    const BAND_ROWS: u32 = 256;
    let row_bytes = width as usize * 4;
    let span = (x1 - x0) as usize;
    let mut data: Vec<f32> = Vec::new();
    if data.try_reserve_exact(span.saturating_mul(4).saturating_mul(BAND_ROWS as usize)).is_err() {
        return Err(raster::Error::Allocation);
    }
    let mut top = y0;
    while top < y1 {
        if ctl.cancelled() {
            return Err(raster::Error::Cancelled);
        }
        let rows = BAND_ROWS.min(y1 - top);
        data.clear();
        for y in top..top + rows {
            let start = y as usize * row_bytes + x0 as usize * 4;
            let Some(row) = bytes.get(start..start + span * 4) else {
                return Err(raster::Error::BufferLength);
            };
            for &[r, g, b, a] in row.as_chunks::<4>().0 {
                if a == 0 {
                    data.extend([0.0; 4]);
                } else {
                    // craft-pdf hands back premultiplied colour; layers hold straight alpha.
                    let alpha = f32::from(a) / 255.0;
                    let straight = |c: u8| (f32::from(c) / 255.0 / alpha).min(1.0);
                    data.extend([straight(r), straight(g), straight(b), alpha]);
                }
            }
        }
        surface.write_region(Rect::from_xywh((x + x0) as i32, top as i32, x1 - x0, rows), &data);
        top += rows;
    }
    Ok(Some(surface))
}

/// One page's raster width or height in pixels at `dpi`, at least one.
#[cfg(not(target_arch = "wasm32"))]
fn page_pixels(points: f64, dpi: f64) -> u32 {
    (points * dpi / 72.0).round().max(1.0) as u32
}

/// The highest DPI not above `requested` that keeps every page inside the renderer's side and
/// pixel bounds and the whole strip inside `max_union_pixels`. Rendering at that DPI keeps each
/// page's physical size unchanged; unreachable bounds report 1 DPI and the render call then fails
/// with a clear message.
#[cfg(not(target_arch = "wasm32"))]
fn effective_dpi(requested: f64, sizes: &[(f64, f64)], max_side: u64, max_page_pixels: u64, max_union_pixels: u64) -> f64 {
    let mut dpi = requested.clamp(1.0, 2400.0);
    loop {
        let mut union = 0u64;
        let mut fits = true;
        for &(width_pt, height_pt) in sizes {
            let width = u64::from(page_pixels(width_pt, dpi));
            let height = u64::from(page_pixels(height_pt, dpi));
            if width > max_side || height > max_side || width.saturating_mul(height) > max_page_pixels {
                fits = false;
                break;
            }
            union = union.saturating_add(width.saturating_mul(height));
        }
        if fits && union <= max_union_pixels {
            return dpi;
        }
        if dpi <= 1.0 {
            return 1.0;
        }
        // The strip's gaps contribute a constant width, so a geometric step converges without
        // needing a closed form per page.
        dpi = (dpi * 0.9).max(1.0);
    }
}

/// Maps a craft-pdf open failure to the importer's error.
#[cfg(not(target_arch = "wasm32"))]
fn open_error(error: craft_pdf::OpenError) -> IoError {
    use craft_pdf::OpenError;
    match error {
        OpenError::InputLimit { limit } => IoError::Unsupported(format!("PDF is larger than the {limit}-byte input limit")),
        OpenError::Allocation => IoError::Unsupported("PDF needs more memory than is available".into()),
        OpenError::BackendPanic => IoError::Unsupported("PDF reader failed on this file; it may be damaged".into()),
        OpenError::Load(error) => IoError::Unsupported(format!("PDF: {error:?}")),
    }
}

/// Maps a craft-pdf render failure to the importer's error.
#[cfg(not(target_arch = "wasm32"))]
fn render_error(page: usize, dpi: f64, error: raster::Error) -> IoError {
    use raster::Error;
    match error {
        Error::Cancelled => IoError::Cancelled,
        Error::OutputLimit => IoError::Unsupported(format!("PDF page {page} is too large at {dpi:.0} dpi; lower the import DPI")),
        Error::InvalidPage => IoError::Unsupported(format!("PDF page {page} has an empty or invalid page box")),
        Error::Allocation => IoError::Unsupported(format!("PDF page {page} needs more memory than is available")),
        Error::BackendPanic => IoError::Unsupported(format!("PDF renderer failed on page {page}; it may be damaged")),
        Error::InvalidOptions | Error::BufferLength => IoError::Unsupported(format!("PDF page {page} could not be rendered")),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use lopdf::{Document as PdfDocument, Object, Stream, dictionary};

    use super::*;

    /// A one-page PDF whose content stream is `operators` short strokes: rendering costs time
    /// per operator, not per pixel.
    fn dense_operator_pdf(operators: usize) -> Result<Vec<u8>, lopdf::Error> {
        let mut pdf = PdfDocument::with_version("1.5");
        let pages_id = pdf.new_object_id();
        let mut content = String::with_capacity(operators.saturating_mul(24));
        content.push_str("0 0 1 RG 0.5 w\n");
        for i in 0..operators {
            let x = (i % 200) as f32 * 0.5;
            let y = ((i / 200) % 100) as f32 * 0.5;
            content.push_str(&format!("{x:.1} {y:.1} m {:.1} {y:.1} l S\n", x + 0.4));
        }
        let content_id = pdf.add_object(Stream::new(dictionary! {}, content.into_bytes()));
        let page_id = pdf.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => Object::Array(vec![Object::Real(0.0), Object::Real(0.0), Object::Real(200.0), Object::Real(100.0)]),
            "Contents" => content_id,
            "Resources" => dictionary! {},
        });
        pdf.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => Object::Array(vec![Object::Reference(page_id)]),
                "Count" => 1,
            }),
        );
        let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes)?;
        Ok(bytes)
    }

    /// A 100 × 80 pt page with layer "Back" (red, on) and layer "裁切" (half-transparent blue
    /// over the red, off by default, named in UTF-16), and with `outside` a grey band drawn
    /// outside both layers.
    fn layered_pdf(outside: bool) -> Result<Vec<u8>, lopdf::Error> {
        use lopdf::StringFormat;
        let mut pdf = PdfDocument::with_version("1.6");
        let pages_id = pdf.new_object_id();
        let back = pdf.add_object(dictionary! { "Type" => "OCG", "Name" => Object::String(b"Back".to_vec(), StringFormat::Literal) });
        let cut_name: Vec<u8> = [0xFE, 0xFF].into_iter().chain("裁切".encode_utf16().flat_map(u16::to_be_bytes)).collect();
        let cut = pdf.add_object(dictionary! { "Type" => "OCG", "Name" => Object::String(cut_name, StringFormat::Hexadecimal) });
        let alpha = pdf.add_object(dictionary! { "Type" => "ExtGState", "ca" => 0.5 });
        let mut content = if outside { b"0.5 g 0 0 100 20 re f\n".to_vec() } else { Vec::new() };
        content.extend_from_slice(b"/OC /MC0 BDC 1 0 0 rg 10 10 50 50 re f EMC\n/OC /MC1 BDC /GS0 gs 0 0 1 rg 40 30 50 40 re f EMC\n");
        let content_id = pdf.add_object(Stream::new(dictionary! {}, content));
        let page_id = pdf.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => Object::Array(vec![0.into(), 0.into(), 100.into(), 80.into()]),
            "Contents" => content_id,
            "Resources" => dictionary! {
                "Properties" => dictionary! { "MC0" => back, "MC1" => cut },
                "ExtGState" => dictionary! { "GS0" => alpha },
            },
        });
        pdf.objects.insert(pages_id, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => vec![page_id.into()], "Count" => 1 }));
        let catalog = pdf.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
            "OCProperties" => dictionary! {
                "OCGs" => vec![back.into(), cut.into()],
                "D" => dictionary! { "Order" => vec![cut.into(), back.into()], "OFF" => vec![cut.into()] },
            },
        });
        pdf.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes)?;
        Ok(bytes)
    }

    fn page_children(result: &ImportResult) -> &[Layer] {
        match result.document.layers.first().map(|layer| &layer.content) {
            Some(LayerContent::Group(group)) => &group.children,
            _ => &[],
        }
    }

    #[test]
    fn pdf_layers_open_as_separate_layers_in_drawing_order() {
        let bytes = layered_pdf(false).expect("writing the layered PDF");
        let opts = ImportOptions { pdf_dpi: 72.0, ..ImportOptions::default() };
        let result = import("layers.ai", &bytes, &opts, &Interrupt::NONE).expect("the layered PDF imports");
        let children = page_children(&result);
        let names: Vec<&str> = children.iter().map(|layer| layer.name.as_str()).collect();
        assert_eq!(names, ["Back", "裁切"], "bottom to top, in content order rather than /Order");
        let visible: Vec<bool> = children.iter().map(|layer| layer.visible).collect();
        assert_eq!(visible, [true, false], "a layer the file hides by default stays hidden");
        assert!(result.warnings.is_empty(), "no warnings: {:?}", result.warnings);
    }

    /// Stacking the split layers (all shown) over white gives the same picture as rendering the
    /// page with every layer on, so splitting loses or doubles nothing.
    #[test]
    fn split_layers_composite_to_the_whole_page() {
        let bytes = layered_pdf(false).expect("writing the layered PDF");
        let opts = ImportOptions { pdf_dpi: 72.0, ..ImportOptions::default() };
        let result = import("layers.ai", &bytes, &opts, &Interrupt::NONE).expect("the layered PDF imports");
        let (w, h) = (100u32, 80u32);
        let mut composite = vec![1.0f32; (w * h * 3) as usize];
        for layer in page_children(&result) {
            let LayerContent::Raster(surface) = &layer.content else { panic!("layers are pixel layers") };
            let px = surface.read_region(Rect::from_xywh(0, 0, w, h));
            for (out, src) in composite.as_chunks_mut::<3>().0.iter_mut().zip(px.as_chunks::<4>().0) {
                for c in 0..3 {
                    out[c] = src[c] * src[3] + out[c] * (1.0 - src[3]);
                }
            }
        }
        let document = craft_pdf::open_slice_with_options(&bytes, None, &craft_pdf::OpenOptions::default()).expect("opens");
        let page = &document.pages()[0];
        let groups = layers::document_groups(&document);
        let all_on: Vec<_> = groups.keys().map(|id| (id.obj_number, id.gen_number, true)).collect();
        let options = raster::Options { scale: [1.0, 1.0], size: Some([w, h]), offset: [0.0, 0.0], background: [255; 4], color_replacement: None };
        let whole = render_page(page, &RenderCache::new(), &options, all_on, &Interrupt::NONE).expect("renders");
        let mut worst = (0.0f32, 0usize);
        for (i, (out, px)) in composite.as_chunks::<3>().0.iter().zip(whole.bytes().as_chunks::<4>().0).enumerate() {
            for c in 0..3 {
                let d = (out[c] - f32::from(px[c]) / 255.0).abs();
                if d > worst.0 {
                    worst = (d, i);
                }
            }
        }
        let (at_x, at_y) = (worst.1 as u32 % w, worst.1 as u32 / w);
        let at = worst.1 * 3;
        assert!(
            worst.0 <= 2.5 / 255.0,
            "split layers differ from the whole page by {} at ({at_x}, {at_y}): composite {:?}, page {:?}",
            worst.0,
            &composite[at..at + 3],
            &whole.bytes()[worst.1 * 4..worst.1 * 4 + 4]
        );
        // The half-transparent blue really is in its own layer: it overlaps the red.
        let cut = &page_children(&result)[1];
        let LayerContent::Raster(surface) = &cut.content else { panic!() };
        let px = surface.pixel(50, 30);
        assert!((px[3] - 0.5).abs() < 0.02 && px[2] > 0.98 && px[0] < 0.02, "blue at half alpha, got {px:?}");
    }

    /// Local check on real files: `PHOTOCRAFT_AI_SAMPLES=<a.ai>;<b.ai>` then
    /// `cargo test -p photocraft-io --lib real_layered_files -- --ignored --nocapture`. For each
    /// file it lists the layers and compares their stack over white with the whole page.
    #[test]
    #[ignore = "needs local sample files"]
    fn real_layered_files_split_and_stack_back() {
        let Ok(list) = std::env::var("PHOTOCRAFT_AI_SAMPLES") else { return };
        let dpi = std::env::var("PHOTOCRAFT_AI_DPI").ok().and_then(|v| v.parse().ok()).unwrap_or(150.0f32);
        for path in list.split(';').filter(|p| !p.is_empty()) {
            let bytes = std::fs::read(path).expect("reading the sample");
            let started = std::time::Instant::now();
            let result = import(path, &bytes, &ImportOptions { pdf_dpi: dpi, ..ImportOptions::default() }, &Interrupt::NONE).expect("imports");
            let took = started.elapsed();
            let document = craft_pdf::open_slice_with_options(&bytes, None, &craft_pdf::OpenOptions::default()).expect("opens");
            let groups = layers::document_groups(&document);
            let all_on: Vec<_> = groups.keys().map(|id| (id.obj_number, id.gen_number, true)).collect();
            println!("{path}: {:.2}s at {:.0} dpi, warnings {:?}", took.as_secs_f32(), result.document.resolution_dpi, result.warnings);
            let mut x0 = 0i32;
            for (page_index, page_layer) in result.document.layers.iter().enumerate() {
                let LayerContent::Group(group) = &page_layer.content else { continue };
                let Some(artboard) = &group.artboard else { continue };
                let r = artboard.rect;
                let (w, h) = ((r.x1 - r.x0) as u32, (r.y1 - r.y0) as u32);
                let mut composite = vec![1.0f32; (w * h * 3) as usize];
                for layer in &group.children {
                    let LayerContent::Raster(surface) = &layer.content else { continue };
                    println!("  page {} layer {:?} visible={} bounds={:?}", page_index + 1, layer.name, layer.visible, surface.content_bounds());
                    let px = surface.read_region(Rect::from_xywh(r.x0, r.y0, w, h));
                    for (out, src) in composite.as_chunks_mut::<3>().0.iter_mut().zip(px.as_chunks::<4>().0) {
                        for c in 0..3 {
                            out[c] = src[c] * src[3] + out[c] * (1.0 - src[3]);
                        }
                    }
                }
                let page = &document.pages()[page_index];
                let scale = (f64::from(result.document.resolution_dpi) / 72.0) as f32;
                let options = raster::Options { scale: [scale; 2], size: Some([w, h]), offset: [0.0, 0.0], background: [255; 4], color_replacement: None };
                let whole = render_page(page, &RenderCache::new(), &options, all_on.clone(), &Interrupt::NONE).expect("renders");
                let (mut worst, mut off) = (0.0f32, 0usize);
                for (out, px) in composite.as_chunks::<3>().0.iter().zip(whole.bytes().as_chunks::<4>().0) {
                    let d = (0..3).map(|c| (out[c] - f32::from(px[c]) / 255.0).abs()).fold(0.0, f32::max);
                    worst = worst.max(d);
                    if d > 2.5 / 255.0 {
                        off += 1;
                    }
                }
                println!("  page {} stack vs whole page: max diff {:.4}, {} of {} pixels over 2.5/255", page_index + 1, worst, off, w * h);
                x0 += w as i32;
            }
            let _ = x0;
        }
    }

    /// Content outside the layers would show in every layer's render, so the page stays whole.
    #[test]
    fn content_outside_the_layers_keeps_the_page_whole() {
        let bytes = layered_pdf(true).expect("writing the layered PDF");
        let result = import("mixed.pdf", &bytes, &ImportOptions { pdf_dpi: 72.0, ..ImportOptions::default() }, &Interrupt::NONE).expect("imports");
        let names: Vec<&str> = page_children(&result).iter().map(|layer| layer.name.as_str()).collect();
        assert_eq!(names, ["Page 1"]);
        assert!(result.warnings.iter().any(|w| w.contains("outside the PDF layers")), "warned: {:?}", result.warnings);
    }

    #[test]
    fn a_pdf_without_layers_still_opens_as_one_picture() {
        let bytes = dense_operator_pdf(10).expect("writing the PDF");
        let result = import("flat.pdf", &bytes, &ImportOptions { pdf_dpi: 72.0, ..ImportOptions::default() }, &Interrupt::NONE).expect("imports");
        let names: Vec<&str> = page_children(&result).iter().map(|layer| layer.name.as_str()).collect();
        assert_eq!(names, ["Page 1"]);
    }

    /// Hundreds of thousands of path operators take far longer than the watcher's polling
    /// interval, so the interrupt lands mid-render and the page reports Cancelled. A million
    /// strokes leaves a wide margin even on a fast, optimised test build.
    #[test]
    fn a_dense_page_stops_when_the_interrupt_fires_mid_render() {
        let pdf = dense_operator_pdf(1_000_000).expect("writing the dense PDF");
        let document = craft_pdf::open_slice_with_options(&pdf, None, &craft_pdf::OpenOptions::default()).expect("the dense PDF opens");
        let cache = RenderCache::new();
        let options =
            raster::Options { scale: [1.0, 1.0], size: Some([200, 100]), offset: [0.0, 0.0], background: [255, 255, 255, 255], color_replacement: None };
        let polls = AtomicUsize::new(0);
        // `render_page` checks once before spawning; the watcher then polls every 5 ms. Ten
        // polls put the cancellation about 45 ms into a render that takes much longer.
        let cancel = || polls.fetch_add(1, Ordering::SeqCst) >= 9;
        let ctl = Interrupt::cancel_only(&cancel);
        let error = match render_page(&document.pages()[0], &cache, &options, Vec::new(), &ctl) {
            Err(error) => error,
            Ok(_) => panic!("the dense page rendered to completion before the interrupt fired"),
        };
        assert!(matches!(render_error(1, 72.0, error), IoError::Cancelled), "the render error maps to Cancelled");
        assert!(polls.load(Ordering::SeqCst) >= 10, "the watcher must keep polling the interrupt");
    }
}
