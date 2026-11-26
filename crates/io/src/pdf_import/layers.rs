//! PDF layers (optional content groups) for the importer: which groups a page draws, bottom to
//! top, with their names and default visibility, so each can open as its own pixel layer.
//!
//! Illustrator writes every top-level layer of a `.ai` as one optional content group in the
//! file's PDF part and marks its content with `/OC /Name BDC … EMC` in the page's content
//! stream, bottom layer first. The page stream order is therefore the stacking order.

use std::collections::HashMap;

use craft_pdf::syntax::Pdf;
use craft_pdf::syntax::content::TypedIter;
use craft_pdf::syntax::content::ops::TypedInstruction;
use craft_pdf::syntax::object::{Array, Dict, Name, ObjRef, String as PdfString};
use craft_pdf::syntax::page::Page;

/// Most layers one page splits into; a page with more opens as one picture instead, so a
/// file with thousands of groups cannot cost thousands of renders.
pub const MAX_PAGE_LAYERS: usize = 64;

/// Most groups read from `/OCProperties /OCGs`; the rest are left at their defaults.
const MAX_GROUPS: usize = 4096;

/// One optional content group of the document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupInfo {
    /// The group's `/Name`, or a numbered fallback when it has none.
    pub name: String,
    /// Whether the document's default configuration shows it.
    pub visible: bool,
}

/// Every optional content group the document lists, by object reference.
pub fn document_groups(pdf: &Pdf) -> HashMap<ObjRef, GroupInfo> {
    let mut groups = HashMap::new();
    let xref = pdf.xref();
    let Some(catalog) = xref.get::<Dict<'_>>(xref.root_id()) else {
        return groups;
    };
    let Some(properties) = catalog.get::<Dict<'_>>(b"OCProperties") else {
        return groups;
    };
    let Some(list) = properties.get::<Array<'_>>(b"OCGs") else {
        return groups;
    };
    let config = properties.get::<Dict<'_>>(b"D");
    let base_off = config.as_ref().and_then(|d| d.get::<Name<'_>>(b"BaseState")).is_some_and(|n| n.as_ref() == b"OFF");
    for item in list.raw_iter().take(MAX_GROUPS) {
        let Some(id) = item.as_obj_ref() else { continue };
        let name = xref
            .get::<Dict<'_>>(id.into())
            .and_then(|group| group.get::<PdfString<'_>>(b"Name"))
            .map(|name| text_string(name.as_bytes()))
            .map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("Layer {}", groups.len() + 1));
        groups.insert(id, GroupInfo { name, visible: !base_off });
    }
    if let Some(config) = config {
        for (key, visible) in [(&b"ON"[..], true), (&b"OFF"[..], false)] {
            let Some(ids) = config.get::<Array<'_>>(key) else { continue };
            for item in ids.raw_iter().take(MAX_GROUPS) {
                if let Some(group) = item.as_obj_ref().and_then(|id| groups.get_mut(&id)) {
                    group.visible = visible;
                }
            }
        }
    }
    groups
}

/// The known groups `page` marks in its own content stream, in the order they first appear
/// (bottom to top). Groups used only inside form XObjects or annotations are not listed and
/// stay in the page's unlayered remainder.
pub fn page_order(page: &Page<'_>, groups: &HashMap<ObjRef, GroupInfo>) -> Vec<ObjRef> {
    let mut order = Vec::new();
    if groups.is_empty() {
        return order;
    }
    let Some(stream) = page.page_stream() else {
        return order;
    };
    let properties = &page.resources().properties;
    let mut ops = TypedIter::new(stream);
    while let Some(op) = ops.next() {
        let TypedInstruction::BeginMarkedContentWithProperties(bdc) = op else { continue };
        if bdc.0.as_ref() != b"OC" {
            continue;
        }
        let Some(id) = bdc.1.clone().into_name().and_then(|name| properties.get_ref(name.as_ref())) else { continue };
        if groups.contains_key(&id) && !order.contains(&id) {
            order.push(id);
            // One past the cap is enough for the caller to see the page has too many.
            if order.len() > MAX_PAGE_LAYERS {
                break;
            }
        }
    }
    order
}

/// Visibility overrides that show only `only` (or, with `None`, hide every group in `split`
/// and leave the others at their defaults: the page's unlayered remainder).
pub fn overrides(groups: &HashMap<ObjRef, GroupInfo>, split: &[ObjRef], only: Option<ObjRef>) -> Vec<(i32, i32, bool)> {
    match only {
        Some(shown) => groups.keys().map(|id| (id.obj_number, id.gen_number, *id == shown)).collect(),
        None => split.iter().map(|id| (id.obj_number, id.gen_number, false)).collect(),
    }
}

/// A PDF text string: UTF-16BE or UTF-8 with a byte-order mark, else PDFDocEncoding (read as
/// Latin-1, which matches it for the printable range layer names use).
pub fn text_string(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest.as_chunks::<2>().0.iter().map(|pair| u16::from_be_bytes(*pair)).collect();
        return String::from_utf16_lossy(&units);
    }
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(rest).into_owned();
    }
    bytes.iter().map(|&b| char::from(b)).collect()
}

/// Straight-alpha pixel bounds `(x0, y0, x1, y1)` (exclusive ends) of a premultiplied RGBA8
/// raster `width` pixels wide, or `None` when every pixel is transparent.
pub fn alpha_bounds(bytes: &[u8], width: u32) -> Option<(u32, u32, u32, u32)> {
    let row_bytes = (width as usize).checked_mul(4)?;
    if row_bytes == 0 {
        return None;
    }
    let mut bounds: Option<(u32, u32, u32, u32)> = None;
    for (y, row) in bytes.chunks_exact(row_bytes).enumerate() {
        let mut first = None;
        let mut last = 0;
        for (x, &[_, _, _, alpha]) in row.as_chunks::<4>().0.iter().enumerate() {
            if alpha != 0 {
                first.get_or_insert(x);
                last = x;
            }
        }
        if let Some(first) = first {
            let (x0, x1, y) = (first as u32, last as u32 + 1, y as u32);
            bounds = Some(match bounds {
                None => (x0, y, x1, y + 1),
                Some((a, b, c, _)) => (a.min(x0), b, c.max(x1), y + 1),
            });
        }
    }
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_strings_decode_with_and_without_a_byte_order_mark() {
        let utf16: Vec<u8> = [0xFE, 0xFF].into_iter().chain("圖層 1".encode_utf16().flat_map(u16::to_be_bytes)).collect();
        assert_eq!(text_string(&utf16), "圖層 1");
        assert_eq!(text_string("\u{FEFF}裁切".as_bytes()), "裁切");
        assert_eq!(text_string(b"Layer 1"), "Layer 1");
        // An odd trailing byte is dropped rather than read past the end.
        assert_eq!(text_string(&[0xFE, 0xFF, 0x00, 0x41, 0x00]), "A");
    }

    #[test]
    fn alpha_bounds_cover_only_painted_pixels() {
        let mut px = vec![0u8; 4 * 4 * 3];
        assert_eq!(alpha_bounds(&px, 4), None);
        px[(4 + 1) * 4 + 3] = 255; // (1, 1)
        px[(2 * 4 + 3) * 4 + 3] = 10; // (3, 2)
        assert_eq!(alpha_bounds(&px, 4), Some((1, 1, 4, 3)));
        assert_eq!(alpha_bounds(&px, 0), None);
    }
}
