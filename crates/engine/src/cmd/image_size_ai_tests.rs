//! Image Size with AI super-resolution: the worker's results at the new size take the place of
//! the listed pixel layers' resampled pixels, in one Undo step; anything off is refused before the
//! document changes.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Document, Layer, LayerContent, LayerId, Size};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::json;

use crate::Session;

/// Writes a `w` x `h` PNG of one colour into `dir` and returns its path.
fn png(dir: &std::path::Path, name: &str, w: u32, h: u32, rgba: [f32; 4]) -> String {
    let mut doc = Document::new("ai", Size::new(w, h), ColorMode::Rgb, SampleType::U8);
    let mut surface = Surface::new(PixelFormat::RGBA8);
    surface.write_region(Rect::from_xywh(0, 0, w, h), &rgba.repeat((w * h) as usize));
    let mut layer = Layer::raster("ai", PixelFormat::RGBA8);
    layer.content = LayerContent::Raster(surface);
    doc.layers.push(layer);
    let path = dir.join(name);
    std::fs::write(&path, photocraft_io::export(&doc, name, &Default::default()).unwrap().bytes).unwrap();
    path.to_string_lossy().into_owned()
}

fn session() -> (Session, LayerId) {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    (s, id)
}

fn pixel(s: &Session, id: LayerId, x: i32, y: i32) -> Vec<f32> {
    let st = s.active().unwrap();
    let LayerContent::Raster(surface) = &st.doc.layer(id).unwrap().content else { panic!("pixel layer") };
    surface.pixel(x, y)
}

#[test]
fn ai_results_replace_the_listed_layers_in_one_undo_step() {
    let dir = tempfile::tempdir().unwrap();
    let path = png(dir.path(), "up.png", 64, 64, [0.0, 0.0, 1.0, 1.0]);
    let (mut s, id) = session();
    let before = s.active().unwrap().history.past_len();
    s.execute("image.imageSize", json!({"width": 64, "height": 64, "resample": "lanczos", "aiUpscaled": {id.0.to_string(): path}})).unwrap();
    let st = s.active().unwrap();
    assert_eq!((st.doc.size.width, st.doc.size.height), (64, 64));
    assert_eq!(st.history.past_len(), before + 1);
    assert_eq!(&pixel(&s, id, 40, 40)[..3], &[0.0, 0.0, 1.0], "the AI result's pixels");
    s.execute("history.undo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.size.width, 16);
    assert_eq!(&pixel(&s, id, 8, 8)[..3], &[1.0, 0.0, 0.0], "undo brings back the original");
}

#[test]
fn ai_results_that_do_not_fit_are_refused_before_the_document_changes() {
    let dir = tempfile::tempdir().unwrap();
    let small = png(dir.path(), "small.png", 32, 32, [0.0, 0.0, 1.0, 1.0]);
    let right = png(dir.path(), "right.png", 64, 64, [0.0, 0.0, 1.0, 1.0]);
    let (mut s, id) = session();
    let key = id.0.to_string();
    let refused = [
        json!({"width": 64, "height": 64, "resample": "lanczos", "aiUpscaled": {key.clone(): small}}),
        json!({"width": 8, "height": 8, "resample": "lanczos", "aiUpscaled": {key.clone(): right.clone()}}),
        json!({"width": 64, "height": 64, "resample": "none", "aiUpscaled": {key.clone(): right.clone()}}),
        json!({"width": 64, "height": 64, "resample": "lanczos", "aiUpscaled": {"999999": right.clone()}}),
        json!({"width": 64, "height": 64, "resample": "lanczos", "aiUpscaled": {"layer": right.clone()}}),
        json!({"width": 64, "height": 64, "resample": "lanczos", "aiUpscaled": {key.clone(): dir.path().join("missing.png").to_string_lossy()}}),
        json!({"width": 64, "height": 64, "resample": "lanczos", "aiUpscaled": [right]}),
    ];
    for params in refused {
        let before = s.active().unwrap().history.past_len();
        assert!(s.execute("image.imageSize", params.clone()).is_err(), "{params}");
        let st = s.active().unwrap();
        assert_eq!((st.doc.size.width, st.history.past_len()), (16, before), "{params}");
    }
}
