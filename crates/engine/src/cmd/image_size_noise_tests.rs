//! Image Size's Reduce Noise: Preserve Details' enlargement smooths sampled noise when asked, and
//! leaves every other resize as it was.

use serde_json::json;

use crate::Session;

/// A 32 x 32 grey document with a fixed checker of ±0.08 noise on its pixel layer.
fn noisy() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#808080"})).unwrap();
    let st = s.active_mut().unwrap();
    let id = st.active_layer.unwrap();
    let doc = std::sync::Arc::make_mut(&mut st.doc);
    let layer = doc.layer_mut(id).unwrap();
    let photocraft_doc::LayerContent::Raster(surface) = &mut layer.content else { panic!("pixel layer") };
    let mut px = surface.read_region(photocraft_geom::Rect::from_xywh(0, 0, 32, 32));
    for (i, p) in px.chunks_exact_mut(4).enumerate() {
        let d = if (i + i / 32) % 2 == 0 { 0.08 } else { -0.08 };
        for c in &mut p[..3] {
            *c += d;
        }
    }
    surface.write_region(photocraft_geom::Rect::from_xywh(0, 0, 32, 32), &px);
    s
}

/// The mean absolute difference between neighbouring pixels of the result's red channel.
fn roughness(s: &Session) -> f32 {
    let st = s.active().unwrap();
    let (w, h) = (st.doc.size.width as usize, st.doc.size.height as usize);
    let layer = st.doc.layers.iter().find(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_))).unwrap();
    let photocraft_doc::LayerContent::Raster(surface) = &layer.content else { unreachable!() };
    let px = surface.read_region(photocraft_geom::Rect::from_xywh(0, 0, w as u32, h as u32));
    let red = |x: usize, y: usize| px[(y * w + x) * 4];
    let mut sum = 0.0;
    for y in 4..h - 4 {
        for x in 4..w - 5 {
            sum += (red(x + 1, y) - red(x, y)).abs();
        }
    }
    sum / ((h - 8) * (w - 9)) as f32
}

#[test]
fn reduce_noise_smooths_a_preserve_details_enlargement() {
    let mut plain = noisy();
    plain.execute("image.imageSize", json!({"width": 64, "height": 64, "resample": "preserveDetails"})).unwrap();
    let mut cleaned = noisy();
    cleaned.execute("image.imageSize", json!({"width": 64, "height": 64, "resample": "preserveDetails", "noiseReduction": 100})).unwrap();
    let (before, after) = (roughness(&plain), roughness(&cleaned));
    assert!(after < before * 0.8, "Reduce Noise should smooth the enlargement: {before} → {after}");
}

#[test]
fn reduce_noise_does_nothing_outside_a_preserve_details_enlargement() {
    for (resample, size) in [("bicubic", 64), ("preserveDetails", 16)] {
        let mut plain = noisy();
        plain.execute("image.imageSize", json!({"width": size, "height": size, "resample": resample})).unwrap();
        let mut asked = noisy();
        asked.execute("image.imageSize", json!({"width": size, "height": size, "resample": resample, "noiseReduction": 100})).unwrap();
        assert_eq!(roughness(&plain), roughness(&asked), "{resample} to {size}");
    }
}

#[test]
fn reduce_noise_refuses_values_out_of_range_without_changing_the_document() {
    for bad in [json!(-1), json!(101), json!("lots"), json!(f64::MAX)] {
        let mut s = noisy();
        let before = s.active().unwrap().history.past_len();
        assert!(s.execute("image.imageSize", json!({"width": 64, "height": 64, "resample": "preserveDetails", "noiseReduction": bad})).is_err());
        assert_eq!(s.active().unwrap().history.past_len(), before);
    }
}
