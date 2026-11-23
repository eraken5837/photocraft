use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::{AlphaChannel, Document, Layer, LayerContent, Size};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::json;

use super::*;

/// A CMYK document, 300 dpi: left half `left` inks, right half transparent, plus a W1 spot
/// channel over the top half when `spot` is set.
fn cmyk_doc(w: u32, h: u32, left: [f32; 4], spot: bool) -> Document {
    let mut doc = Document::new("uv", Size::new(w, h), ColorMode::Cmyk, SampleType::U8);
    doc.resolution_dpi = 300.0;
    let fmt = PixelFormat::new(ColorMode::Cmyk, SampleType::U8, true);
    let mut s = Surface::new(fmt);
    let half = w / 2;
    let px: Vec<f32> = (0..half * h).flat_map(|_| [left[0], left[1], left[2], left[3], 1.0]).collect();
    s.write_region(Rect::new(0, 0, half as i32, h as i32), &px);
    let mut layer = Layer::raster("ink", fmt);
    layer.content = LayerContent::Raster(s);
    doc.layers.push(layer);
    if spot {
        let mut ch = Surface::new(PixelFormat::new(ColorMode::Grayscale, SampleType::U8, false));
        ch.write_region(Rect::new(0, 0, w as i32, (h / 2) as i32), &vec![1.0; (w * (h / 2)) as usize]);
        doc.channels.push(AlphaChannel { spot: Some((Color::rgb(1.0, 1.0, 1.0), 0.0)), ..AlphaChannel::new("W1", ch) });
    }
    doc
}

fn session_with(doc: Document) -> Session {
    let mut s = Session::new();
    s.add_document(doc, None);
    s
}

struct Prn {
    h: Header,
    body: Vec<u8>,
}

impl Prn {
    fn read(path: &std::path::Path) -> Prn {
        let b = std::fs::read(path).unwrap();
        let h = Header::parse(&b).expect("a prn header");
        assert_eq!(b.len() as u64, h.file_len(), "file length matches the header");
        Prn { h, body: b[HEADER_LEN..].to_vec() }
    }

    fn dot(&self, ch: usize, x: u32, y: u32) -> bool {
        let bpl = self.h.bytes_per_line as usize;
        let i = (y as usize * 6 + ch) * bpl + x as usize / 8;
        self.body[i] & (0x80 >> (x % 8)) != 0
    }

    /// Fraction of dots of channel `ch` over the device rectangle.
    fn coverage(&self, ch: usize, x0: u32, x1: u32, y0: u32, y1: u32) -> f64 {
        let mut n = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                n += u64::from(self.dot(ch, x, y));
            }
        }
        n as f64 / f64::from((x1 - x0) * (y1 - y0))
    }
}

#[test]
fn header_round_trips_and_matches_the_reference_layout() {
    // The reference RIP's header for a 57.9966 x 140.5466 mm print at 720 x 2160 dpi.
    let h = Header::new(720, 2160, 1644, 11952);
    let b = h.to_bytes();
    let want = "87674853d002000070080000d0000000b02e00006c060000ea8d6d3d0600000001000000000000000000000000000000";
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    assert_eq!(hex, want);
    assert_eq!(Header::parse(&b), Some(h));
    assert_eq!(h.file_len(), 14_916_144);
    assert_eq!(Header::parse(&b[..40]), None);
    assert_eq!(Header::parse(&[0u8; 48]), None);
}

#[test]
fn inks_follow_the_curve_and_transparency_prints_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.prn");
    // 1 x 1 inch at 300 dpi -> 720 x 720 dots.
    let mut s = session_with(cmyk_doc(300, 300, [0.5, 0.9, 0.0, 1.0], false));
    let res = s.execute(CMD, json!({"path": path.to_string_lossy(), "ydpi": 720})).unwrap();
    assert_eq!((res["width_px"].as_u64(), res["lines"].as_u64()), (Some(720), Some(720)));
    let prn = Prn::read(&path);
    assert_eq!((prn.h.xdpi, prn.h.ydpi, prn.h.channels, prn.h.bits), (720, 720, 6, 1));
    let want = |c: usize, v: f32| f64::from(DEFAULT_DENSITY[c] * v.powf(DEFAULT_GAMMA));
    // K, C, M, Y over the inked half (away from the edge).
    for (c, v) in [(0, 1.0), (1, 0.5), (2, 0.9), (3, 0.0)] {
        let got = prn.coverage(c, 40, 320, 40, 680);
        assert!((got - want(c, v)).abs() < 0.01, "{}: {got} vs {}", CHANNELS[c], want(c, v));
    }
    // The transparent half and the whites stay empty.
    for (c, name) in CHANNELS.iter().enumerate() {
        assert_eq!(prn.coverage(c, 400, 720, 0, 720), 0.0, "{name} prints nothing where the image is transparent");
    }
    assert_eq!(prn.coverage(4, 0, 720, 0, 720), 0.0, "no spot channel, no white");
}

#[test]
fn white_comes_from_the_spot_channel_or_the_opacity() {
    let dir = tempfile::tempdir().unwrap();
    let doc = cmyk_doc(150, 150, [0.0, 0.0, 0.0, 0.5], true);
    let mut s = session_with(doc);
    let spot = dir.path().join("spot.prn");
    let res = s.execute(CMD, json!({"path": spot.to_string_lossy(), "ydpi": 720})).unwrap();
    assert_eq!(res["white"]["W1"], "W1");
    let prn = Prn::read(&spot);
    // W1 covers the top half, whatever the inks; W2 has no channel.
    assert!((prn.coverage(4, 20, 340, 20, 160) - f64::from(DEFAULT_DENSITY[4])).abs() < 0.01);
    assert_eq!(prn.coverage(4, 0, 360, 200, 360), 0.0);
    assert_eq!(prn.coverage(5, 0, 360, 0, 360), 0.0);

    let alpha = dir.path().join("alpha.prn");
    s.execute(CMD, json!({"path": alpha.to_string_lossy(), "ydpi": 720, "w1": "alpha", "w2": "w1", "density": {"W1": 1.0, "W2": 1.0}})).unwrap();
    let prn = Prn::read(&alpha);
    // Under the inked left half only, on both white channels.
    for c in [4, 5] {
        assert!(prn.coverage(c, 10, 170, 10, 350) > 0.99, "{} under the image", CHANNELS[c]);
        assert_eq!(prn.coverage(c, 190, 360, 0, 360), 0.0, "{} not where the image is transparent", CHANNELS[c]);
    }
}

#[test]
fn mirror_flip_size_and_resolution() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = session_with(cmyk_doc(300, 600, [0.0, 0.0, 0.0, 1.0], false));
    let m = dir.path().join("m.prn");
    let res = s.execute(CMD, json!({"path": m.to_string_lossy(), "mirror": true, "width_mm": 50.8, "ydpi": 1440})).unwrap();
    // 50.8 mm wide at 720 dpi; the height keeps the 1:2 proportion at 1440 dpi.
    assert_eq!((res["width_px"].as_u64(), res["lines"].as_u64()), (Some(1440), Some(5760)));
    let prn = Prn::read(&m);
    assert_eq!(prn.h.bytes_per_line, 180);
    assert!(prn.coverage(0, 760, 1400, 100, 5600) > 0.5, "mirrored: the ink is on the right");
    assert_eq!(prn.coverage(0, 0, 680, 0, 5760), 0.0);
    let n = dir.path().join("n.prn");
    s.execute(CMD, json!({"path": n.to_string_lossy(), "negative": true, "ydpi": 720})).unwrap();
    let prn = Prn::read(&n);
    assert_eq!(prn.coverage(0, 20, 340, 20, 1400), 0.0, "negative: full K becomes none");
}

#[test]
fn rgb_documents_print_through_the_cmyk_profile() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
    s.execute("tools.setColors", json!({"foreground": "#000000"})).unwrap();
    s.execute("edit.fill", json!({"use": "foreground"})).unwrap();
    let p = dir.path().join("rgb.prn");
    s.execute(CMD, json!({"path": p.to_string_lossy(), "ydpi": 720})).unwrap();
    let prn = Prn::read(&p);
    let (w, h) = (prn.h.width_px, prn.h.lines);
    assert!(prn.coverage(0, 0, w, 0, h) > 0.3, "black prints K");
}

#[test]
fn a_failed_print_leaves_no_file_and_bad_params_are_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = session_with(cmyk_doc(50, 50, [0.2; 4], false));
    let p = dir.path().join("x.prn").to_string_lossy().into_owned();
    for bad in [
        json!({}),
        json!({"path": ""}),
        json!({"path": p, "xdpi": 0}),
        json!({"path": p, "ydpi": 99999}),
        json!({"path": p, "width_mm": -1}),
        json!({"path": p, "width_mm": "wide"}),
        json!({"path": p, "gamma": 0}),
        json!({"path": p, "density": {"Q": 0.5}}),
        json!({"path": p, "density": {"K": 2}}),
        json!({"path": p, "w1": "chalk"}),
        json!({"path": p, "w1": "w1"}),
        json!({"path": p, "width_mm": 99999, "height_mm": 99999}),
    ] {
        assert!(s.execute(CMD, bad.clone()).is_err(), "{bad} must be refused");
    }
    assert!(!std::path::Path::new(&p).exists());
    assert!(!dir.path().join("x.prn.part").exists());
}

/// The reference: `PHOTOCRAFT_PRN_REF=<psd>;<reference prn>;<out prn>` prints the PSD the
/// reference RIP printed, at the same size and resolution, and compares the two files: identical
/// header and length, and each ink's dot coverage over the image within 2 points.
#[test]
#[ignore = "needs the reference PSD and the RIP's .prn; see the doc comment"]
fn matches_the_reference_rip() {
    let spec = std::env::var("PHOTOCRAFT_PRN_REF").expect("PHOTOCRAFT_PRN_REF");
    let parts: Vec<&str> = spec.split(';').collect();
    let (psd, reference, out) = (parts[0], parts[1], parts[2]);
    let bytes = std::fs::read(psd).unwrap();
    let mut s = Session::new();
    s.add_document(photocraft_io::import(psd, &bytes).unwrap().document, Some(psd.into()));
    let want = Prn::read(std::path::Path::new(reference));
    let res = s
        .execute(CMD, json!({"path": out, "xdpi": want.h.xdpi, "ydpi": want.h.ydpi, "width_mm": f64::from(want.h.width_m) * 1000.0, "height_mm": f64::from(want.h.lines) / f64::from(want.h.ydpi) * 25.4}))
        .unwrap();
    println!("{res}");
    let got = Prn::read(std::path::Path::new(out));
    assert_eq!(got.h, want.h, "same header");
    let (w, h) = (got.h.width_px, got.h.lines);
    for (c, name) in CHANNELS.iter().enumerate() {
        let (a, b) = (got.coverage(c, 0, w, 0, h), want.coverage(c, 0, w, 0, h));
        println!("{name}: ours {a:.4} RIP {b:.4}");
        assert!((a - b).abs() < 0.02, "{name}: ours {a} vs RIP {b}");
    }
}

#[test]
fn measured_curves_replace_the_formula_and_the_ink_limit_holds_back_piles() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = session_with(cmyk_doc(300, 300, [1.0, 1.0, 1.0, 0.5], false));
    let p = dir.path().join("c.prn");
    // K follows a measured curve: 50 % ink -> 30 % dots; C, M, Y stay on the formula.
    s.execute(CMD, json!({"path": p.to_string_lossy(), "ydpi": 720, "curves": {"K": [[0, 0], [0.5, 0.3], [1, 0.6]]}})).unwrap();
    let prn = Prn::read(&p);
    assert!((prn.coverage(0, 40, 320, 40, 680) - 0.3).abs() < 0.01, "K on its curve");
    assert!((prn.coverage(1, 40, 320, 40, 680) - f64::from(DEFAULT_DENSITY[1])).abs() < 0.01, "C on the formula");
    // An ink limit of 1.0 scales the four inks down together.
    let l = dir.path().join("l.prn");
    s.execute(CMD, json!({"path": l.to_string_lossy(), "ydpi": 720, "curves": {"K": [[0, 0], [1, 1]], "C": [[0, 0], [1, 1]], "M": [[0, 0], [1, 1]], "Y": [[0, 0], [1, 1]]}, "ink_limit": 1.0})).unwrap();
    let prn = Prn::read(&l);
    let total: f64 = (0..4).map(|c| prn.coverage(c, 40, 320, 40, 680)).sum();
    assert!((total - 1.0).abs() < 0.02, "total dots held at the limit: {total}");
    let k = prn.coverage(0, 40, 320, 40, 680);
    assert!((k - 0.5 / 3.5).abs() < 0.01, "K keeps its share: {k}");
    for bad in [
        json!({"curves": {"K": [[0, 0]]}}),
        json!({"curves": {"K": [[0, 0], [0, 1]]}}),
        json!({"curves": {"K": [[0, 0], [1, 2]]}}),
        json!({"curves": {"Z": [[0, 0], [1, 1]]}}),
        json!({"curves": "x"}),
        json!({"ink_limit": 9}),
    ] {
        let mut q = bad.clone();
        q["path"] = json!(l.to_string_lossy());
        assert!(s.execute(CMD, q).is_err(), "{bad} must be refused");
    }
}

#[test]
fn lookup_is_piecewise_linear_and_flat_past_its_ends() {
    let c = [(0.1, 0.0), (0.5, 0.2), (1.0, 0.6)];
    assert_eq!(lookup(&c, 0.0), 0.0);
    assert!((lookup(&c, 0.3) - 0.1).abs() < 1e-6);
    assert!((lookup(&c, 0.75) - 0.4).abs() < 1e-6);
    assert_eq!(lookup(&c, 1.0), 0.6);
}

/// First device column and row where channel `ch` has a dot.
fn first_dot(prn: &Prn, ch: usize) -> (u32, u32) {
    let (w, h) = (prn.h.width_px, prn.h.lines);
    let col = (0..w).find(|&x| (0..h).any(|y| prn.dot(ch, x, y))).unwrap();
    let row = (0..h).find(|&y| (0..w).any(|x| prn.dot(ch, x, y))).unwrap();
    (col, row)
}

#[test]
fn white_shifts_by_its_offset_and_colour_stays() {
    let dir = tempfile::tempdir().unwrap();
    // K over the left half, W1 over the top half, both from the top-left corner.
    let mut s = session_with(cmyk_doc(300, 300, [0.0, 0.0, 0.0, 1.0], true));
    let full = json!({"K": 1.0, "W1": 1.0});
    let at = |s: &mut Session, name: &str, extra: Value| {
        let p = dir.path().join(name);
        let mut q = json!({"path": p.to_string_lossy(), "ydpi": 720, "density": full});
        if let (Some(o), Some(e)) = (q.as_object_mut(), extra.as_object()) {
            o.extend(e.clone());
        }
        let res = s.execute(CMD, q).unwrap();
        (Prn::read(&p), res)
    };
    // Default: 0.1 mm right = 2.83 dots at 720 dpi; no vertical shift.
    let (prn, res) = at(&mut s, "default.prn", json!({}));
    assert_eq!(res["white_offset_mm"], json!([0.1, 0.0]));
    assert_eq!(first_dot(&prn, 0), (0, 0), "K stays where it is");
    let (wx, wy) = first_dot(&prn, 4);
    assert!((2..=4).contains(&wx) && wy == 0, "W1 starts 0.1 mm right: {wx}, {wy}");
    // Any offset: 1 mm right (28.3 dots), 0.5 mm down (14.2 dots).
    let (prn, _) = at(&mut s, "moved.prn", json!({"white_offset_mm": [1.0, 0.5]}));
    let (wx, wy) = first_dot(&prn, 4);
    assert!((27..=30).contains(&wx) && (13..=16).contains(&wy), "W1 moved to {wx}, {wy}");
    assert_eq!(first_dot(&prn, 0), (0, 0));
    // Left and up move it the other way; zero leaves it in register.
    let (prn, _) = at(&mut s, "zero.prn", json!({"white_offset_mm": [0, 0]}));
    assert_eq!(first_dot(&prn, 4), (0, 0));
    let (prn, _) = at(&mut s, "up.prn", json!({"white_offset_mm": [0, -0.5]}));
    let last_row = (0..prn.h.lines).rev().find(|&y| (0..prn.h.width_px).any(|x| prn.dot(4, x, y))).unwrap();
    // The top half is rows 0..360; 0.5 mm up is 14.2 rows.
    assert!((344..=347).contains(&last_row), "W1 ends 0.5 mm higher: {last_row}");
    // Mirrored, the offset is still on the printed output: the white's right edge moves right.
    let (prn, _) = at(&mut s, "mirror.prn", json!({"mirror": true, "white_offset_mm": [1.0, 0]}));
    let right = (0..prn.h.width_px).rev().find(|&x| (0..prn.h.lines).any(|y| prn.dot(4, x, y))).unwrap();
    assert_eq!(right, prn.h.width_px - 1, "shifted right, the white runs off the right edge");
    let left = first_dot(&prn, 4).0;
    assert!((27..=30).contains(&left), "and leaves 1 mm bare on the left: {left}");
    for bad in [json!([1]), json!([0, 99]), json!("1mm"), json!([0, "x"])] {
        let q = json!({"path": dir.path().join("bad.prn").to_string_lossy(), "white_offset_mm": bad});
        assert!(s.execute(CMD, q).is_err(), "{bad} must be refused");
    }
}
