use photocraft_doc::LayerId;
use serde_json::json;

use super::*;

fn session() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 640, "height": 480})).unwrap();
    s
}

/// Ink box of a reference type layer made with `params` in a scratch document.
fn reference_ink(params: Value) -> [f64; 4] {
    let mut s = session();
    let id = LayerId(s.execute("type.create", params).unwrap()["layer"].as_u64().unwrap());
    let st = s.active().unwrap();
    let r = ink_bounds(st.doc.layer(id).unwrap().surface().unwrap()).unwrap();
    [f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1)]
}

fn line(text: &str, ink: [f64; 4], extra: Value) -> Value {
    let mut v = json!({"text": text, "ink_box": ink, "font": "Inter", "font_style": "Regular", "color": "#c03020"});
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        o.extend(e.clone());
    }
    v
}

fn straight(lines: Vec<Value>, extra: Value) -> Value {
    let mut b = json!({"kind": "straight", "orientation": "horizontal", "angle_deg": 0.0, "align": "left", "lines": lines});
    if let (Some(o), Some(e)) = (b.as_object_mut(), extra.as_object()) {
        o.extend(e.clone());
    }
    b
}

fn only_layer(s: &Session, res: &Value) -> TextLayer {
    assert_eq!(res["layers"].as_array().unwrap().len(), 1, "{res}");
    let id = LayerId(res["layers"][0]["layer"].as_u64().unwrap());
    let LayerContent::Text(t) = &s.active().unwrap().doc.layer(id).unwrap().content else { panic!("type layer") };
    t.clone()
}

fn near(a: Rect, b: [f64; 4], tol: f64) -> bool {
    (f64::from(a.x0) - b[0]).abs() <= tol && (f64::from(a.y0) - b[1]).abs() <= tol && (f64::from(a.x1) - b[2]).abs() <= tol && (f64::from(a.y1) - b[3]).abs() <= tol
}

#[test]
fn one_line_is_fitted_in_size_tracking_and_place() {
    let ink = reference_ink(json!({"x": 40, "y": 120, "text": "Hello Craft", "font": "Inter", "size": 36, "tracking": 80}));
    let mut s = session();
    let res = s.execute(CMD, json!({"blocks": [straight(vec![line("Hello Craft", ink, json!({"size_px": 27.0}))], json!({}))]})).unwrap();
    let t = only_layer(&s, &res);
    let got = rendered_ink(&t).unwrap();
    assert!(near(got, ink, 2.0), "ink {got:?} should cover {ink:?}");
    assert!((t.runs[0].style.size_pt - 36.0).abs() < 1.5, "size {}", t.runs[0].style.size_pt);
    assert!((t.runs[0].style.tracking - 80.0).abs() < 25.0, "tracking {}", t.runs[0].style.tracking);
    assert_eq!(res["layers"][0]["kind"], "straight");
}

#[test]
fn several_lines_become_one_layer_with_their_spacing() {
    let inks = [
        reference_ink(json!({"x": 60, "y": 100, "text": "First line", "font": "Inter", "size": 30})),
        reference_ink(json!({"x": 60, "y": 160, "text": "Second", "font": "Inter", "size": 30})),
        reference_ink(json!({"x": 60, "y": 220, "text": "Third one", "font": "Inter", "size": 30})),
    ];
    let mut s = session();
    let lines = vec![line("First line", inks[0], json!({})), line("Second", inks[1], json!({})), line("Third one", inks[2], json!({}))];
    let res = s.execute(CMD, json!({"blocks": [straight(lines, json!({}))]})).unwrap();
    let t = only_layer(&s, &res);
    assert_eq!(t.text.matches('\n').count(), 2, "{:?}", t.text);
    assert_eq!(t.runs.len(), 3);
    for run in &t.runs[1..] {
        let lead = run.style.leading_pt.unwrap();
        assert!((lead - 60.0).abs() < 2.0, "leading {lead}");
    }
    let union = [inks[0][0].min(inks[1][0]).min(inks[2][0]), inks[0][1], inks[0][2].max(inks[1][2]).max(inks[2][2]), inks[2][3]];
    let got = rendered_ink(&t).unwrap();
    assert!(near(got, union, 3.0), "ink {got:?} should cover {union:?}");
}

#[test]
fn centred_lines_keep_their_alignment() {
    let a = reference_ink(json!({"x": 320, "y": 100, "text": "Wide first line", "font": "Inter", "size": 30, "align": "center"}));
    let b = reference_ink(json!({"x": 320, "y": 150, "text": "Short", "font": "Inter", "size": 30, "align": "center"}));
    let mut s = session();
    let res = s
        .execute(CMD, json!({"blocks": [straight(vec![line("Wide first line", a, json!({})), line("Short", b, json!({}))], json!({"align": "center"}))]}))
        .unwrap();
    let t = only_layer(&s, &res);
    let got = rendered_ink(&t).unwrap();
    let union = [a[0].min(b[0]), a[1], a[2].max(b[2]), b[3]];
    assert!(near(got, union, 3.0), "ink {got:?} should cover {union:?}");
}

#[test]
fn vertical_columns_join_right_to_left() {
    let r = reference_ink(json!({"x": 400, "y": 40, "text": "ABCD", "font": "Inter", "size": 30, "orientation": "vertical"}));
    let l = reference_ink(json!({"x": 350, "y": 40, "text": "EFGH", "font": "Inter", "size": 30, "orientation": "vertical"}));
    let mut s = session();
    let res = s
        .execute(CMD, json!({"blocks": [straight(vec![line("ABCD", r, json!({})), line("EFGH", l, json!({}))], json!({"orientation": "vertical"}))]}))
        .unwrap();
    let t = only_layer(&s, &res);
    assert_eq!(t.orientation, Orientation::Vertical);
    assert_eq!(t.text, "ABCD\nEFGH");
    let got = rendered_ink(&t).unwrap();
    let union = [l[0], r[1].min(l[1]), r[2], r[3].max(l[3])];
    assert!(near(got, union, 4.0), "ink {got:?} should cover {union:?}");
}

#[test]
fn an_angled_block_is_turned_onto_its_ink() {
    // The block frame's ink box, and where its corners land on the document at 30 degrees.
    let ink = reference_ink(json!({"x": 200, "y": 0, "text": "Angled", "font": "Inter", "size": 40}));
    let (sn, cs) = 30f64.to_radians().sin_cos();
    let corners = [(ink[0], ink[1]), (ink[2], ink[1]), (ink[2], ink[3]), (ink[0], ink[3])].map(|(u, v)| (cs * u - sn * v, sn * u + cs * v));
    let want = [
        corners.iter().map(|c| c.0).fold(f64::MAX, f64::min),
        corners.iter().map(|c| c.1).fold(f64::MAX, f64::min),
        corners.iter().map(|c| c.0).fold(f64::MIN, f64::max),
        corners.iter().map(|c| c.1).fold(f64::MIN, f64::max),
    ];
    let mut s = session();
    let res = s.execute(CMD, json!({"blocks": [straight(vec![line("Angled", ink, json!({}))], json!({"angle_deg": 30.0}))]})).unwrap();
    let t = only_layer(&s, &res);
    let got = rendered_ink(&t).unwrap();
    // Glyph ink does not fill the turned box's corners: its centre matches, and it stays inside.
    let (gx, gy) = (f64::from(got.x0 + got.x1) / 2.0, f64::from(got.y0 + got.y1) / 2.0);
    let (wx, wy) = ((want[0] + want[2]) / 2.0, (want[1] + want[3]) / 2.0);
    assert!((gx - wx).abs() < 4.0 && (gy - wy).abs() < 4.0, "turned ink {got:?} centred in {want:?}");
    assert!(f64::from(got.x0) >= want[0] - 2.0 && f64::from(got.x1) <= want[2] + 2.0 && f64::from(got.y0) >= want[1] - 2.0 && f64::from(got.y1) <= want[3] + 2.0);
    assert!((t.transform.m[1] - sn).abs() < 1e-9, "the layer itself carries the angle");
}

fn polar_extent(t: &TextLayer, cx: f64, cy: f64) -> (f64, f64) {
    let surf = t.cache.as_ref().unwrap();
    let r = surf.content_bounds();
    let px = surf.read_region(r);
    let (w, h) = (r.width() as usize, r.height() as usize);
    let ch = px.len() / (w * h);
    let (mut sum, mut n, mut min_phi) = (0.0, 0.0, f64::MAX);
    for y in 0..h {
        for x in 0..w {
            if px[(y * w + x) * ch + ch - 1] >= 0.5 {
                let (dx, dy) = (f64::from(r.x0) + x as f64 + 0.5 - cx, f64::from(r.y0) + y as f64 + 0.5 - cy);
                sum += dx.hypot(dy);
                n += 1.0;
                min_phi = min_phi.min(dy.atan2(dx).to_degrees());
            }
        }
    }
    (sum / n, min_phi)
}

#[test]
fn clockwise_path_text_stands_outside_its_circle() {
    let mut s = session();
    let block = json!({"kind": "path", "center": [320, 300], "radius": 150, "start_deg": -150, "clockwise": true,
        "lines": [{"text": "AROUND THE TOP", "font": "Inter", "font_style": "Regular", "size_px": 30, "color": "#205030"}]});
    let res = s.execute(CMD, json!({"blocks": [block]})).unwrap();
    let t = only_layer(&s, &res);
    assert!(matches!(t.shape, TextShape::Path { .. }));
    assert_eq!(res["layers"][0]["kind"], "path");
    let (rho, min_phi) = polar_extent(&t, 320.0, 300.0);
    assert!(rho > 150.0 && rho < 180.0, "glyphs stand on the outside: mean radius {rho}");
    assert!((min_phi + 150.0).abs() < 6.0, "text starts at -150 degrees: {min_phi}");
}

#[test]
fn counter_clockwise_path_text_hangs_inside_its_circle() {
    let mut s = session();
    let block = json!({"kind": "path", "center": [320, 200], "radius": 150, "start_deg": 150, "clockwise": false,
        "lines": [{"text": "ALONG THE BOTTOM", "font": "Inter", "size_px": 30}]});
    let res = s.execute(CMD, json!({"blocks": [block]})).unwrap();
    let t = only_layer(&s, &res);
    let (rho, _) = polar_extent(&t, 320.0, 200.0);
    assert!(rho < 150.0 && rho > 120.0, "upright bottom text sits inside: mean radius {rho}");
}

#[test]
fn several_blocks_are_one_undo_step_and_nothing_else_changes() {
    let ink = reference_ink(json!({"x": 40, "y": 120, "text": "Block", "font": "Inter", "size": 30}));
    let mut s = session();
    let before = s.active().unwrap().doc.clone();
    let blocks = json!([straight(vec![line("Block", ink, json!({}))], json!({})),
        {"kind": "path", "center": [320, 300], "radius": 100, "start_deg": -120, "clockwise": true, "lines": [{"text": "RING", "font": "Inter"}]}]);
    let res = s.execute(CMD, json!({"blocks": blocks})).unwrap();
    assert_eq!(res["layers"].as_array().unwrap().len(), 2);
    let after = s.active().unwrap().doc.clone();
    assert_eq!(after.layers.len(), before.layers.len() + 2, "no comparison layer, only the text");
    assert_eq!(after.layers[0].content, before.layers[0].content, "the image is untouched");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.len(), before.layers.len());
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.layers.len(), before.layers.len() + 2);
}

#[test]
fn fontless_lines_borrow_the_block_style_and_fontless_blocks_are_skipped() {
    let a = reference_ink(json!({"x": 40, "y": 100, "text": "Known", "font": "Inter", "size": 30}));
    let b = reference_ink(json!({"x": 40, "y": 150, "text": "Odd", "font": "Inter", "size": 30}));
    let mut s = session();
    let blocks = json!([
        straight(vec![line("Known", a, json!({})), line("Odd", b, json!({"font": null, "size_px": null}))], json!({})),
        straight(vec![line("Lost", a, json!({"font": null}))], json!({})),
    ]);
    let res = s.execute(CMD, json!({"blocks": blocks})).unwrap();
    assert_eq!(res["layers"].as_array().unwrap().len(), 1);
    assert_eq!(res["skipped"][0]["text"], "Lost");
    let t = only_layer(&s, &res);
    assert_eq!(t.text, "Known\nOdd");
    assert_eq!(t.runs[1].style.font_family, "Inter");
    let all_fontless = json!([straight(vec![line("Lost", a, json!({"font": null}))], json!({}))]);
    assert!(s.execute(CMD, json!({"blocks": all_fontless})).is_err());
}

#[test]
fn doubtful_blocks_are_named_for_review() {
    let ink = reference_ink(json!({"x": 40, "y": 120, "text": "Maybe", "font": "Inter", "size": 30}));
    let mut s = session();
    let res = s
        .execute(CMD, json!({"blocks": [straight(vec![line("Maybe", ink, json!({"confidence": 0.5}))], json!({})), straight(vec![line("Sure", ink, json!({"font_score": 0.95}))], json!({}))]}))
        .unwrap();
    assert_eq!(res["layers"][0]["name"], "Maybe（待確認）");
    assert_eq!(res["layers"][1]["name"], "Sure");
}

#[test]
fn bad_params_are_errors_not_panics() {
    let ink = [10.0, 10.0, 60.0, 40.0];
    let ok = line("X", ink, json!({}));
    let mut s = session();
    let cases = vec![
        json!({}),
        json!({"blocks": []}),
        json!({"blocks": "x"}),
        json!({"blocks": [{"kind": "spiral", "lines": [ok.clone()]}]}),
        json!({"blocks": [straight(vec![], json!({}))]}),
        json!({"blocks": [straight(vec![json!({"text": ""})], json!({}))]}),
        json!({"blocks": [straight(vec![json!({"text": "a"})], json!({}))]}),
        json!({"blocks": [straight(vec![line("a", [5.0, 5.0, 1.0, 1.0], json!({}))], json!({}))]}),
        json!({"blocks": [straight(vec![ok.clone()], json!({"orientation": "diagonal"}))]}),
        json!({"blocks": [straight(vec![ok.clone()], json!({"align": "justify-all"}))]}),
        json!({"blocks": [straight(vec![ok.clone()], json!({"angle_deg": "x"}))]}),
        json!({"blocks": [straight(vec![line("a", [f64::MAX, 0.0, f64::MAX, 1.0], json!({}))], json!({}))]}),
        json!({"blocks": [{"kind": "path", "center": [0], "radius": 10, "start_deg": 0, "lines": [ok.clone()]}]}),
        json!({"blocks": [{"kind": "path", "center": [0, 0], "radius": 0.2, "start_deg": 0, "lines": [ok.clone()]}]}),
        json!({"blocks": [{"kind": "path", "center": [0, 0], "radius": 10, "start_deg": 0, "lines": [ok.clone(), ok.clone()]}]}),
        json!({"blocks": vec![straight(vec![ok.clone()], json!({})); MAX_BLOCKS + 1]}),
        json!({"blocks": [straight(vec![ok.clone(); MAX_LINES + 1], json!({}))]}),
    ];
    let layers = s.active().unwrap().doc.layers.len();
    for c in cases {
        assert!(s.execute(CMD, c.clone()).is_err(), "{c} must be refused");
    }
    assert_eq!(s.active().unwrap().doc.layers.len(), layers, "a refused call changes nothing");
    // Absurd numbers are clamped, not trusted.
    let wild = line("X", ink, json!({"size_px": 1.0e30, "tracking": -1.0e30, "weight": 1.0e9}));
    assert!(s.execute(CMD, json!({"blocks": [straight(vec![wild], json!({"angle_deg": 1.0e5}))]})).is_ok());
}

/// End to end on a real worker result: `PHOTOCRAFT_TEXT_E2E=<image>;<worker json>;<out png>`.
/// Opens the image, applies the worker's blocks, saves a PSD, reopens it and writes the
/// composite of only the new text layers. Ignored by default: it needs files the worker made.
#[test]
#[ignore = "needs a worker /extract_text result; see the doc comment"]
fn end_to_end_on_a_worker_result() {
    let spec = std::env::var("PHOTOCRAFT_TEXT_E2E").expect("PHOTOCRAFT_TEXT_E2E");
    let parts: Vec<&str> = spec.split(';').collect();
    let (image, result, out) = (parts[0], parts[1], parts[2]);
    let worker: Value = serde_json::from_str(std::fs::read_to_string(result).unwrap().trim_start_matches('\u{feff}')).unwrap();
    let mut s = Session::new();
    let bytes = std::fs::read(image).unwrap();
    s.add_document(photocraft_io::import(image, &bytes).unwrap().document, Some(image.to_string()));
    let before = s.active().unwrap().doc.layers.len();
    let res = s.execute(CMD, json!({"blocks": worker["blocks"], "name": "擷取文字 1"})).unwrap();
    println!("{}", serde_json::to_string(&res).unwrap());
    let doc = s.active().unwrap().doc.clone();
    let psd = photocraft_io::export(&doc, "x.psd", &Default::default()).unwrap().bytes;
    let back = photocraft_io::import("x.psd", &psd).unwrap().document;
    assert_eq!(back.layers.len(), before + res["layers"].as_array().unwrap().len());
    let mut only = (*doc).clone();
    for l in only.layers.iter_mut() {
        l.visible = matches!(l.content, LayerContent::Text(_));
    }
    std::fs::write(out, photocraft_io::export(&only, "x.png", &Default::default()).unwrap().bytes).unwrap();
}
