//! UV 輸出: prints the active document to the UV flatbed printer's raster file (`.prn`) with
//! `file.exportUvPrn`, in place of a RIP's print step. The settings mirror the RIP's print
//! dialog (resolution / print mode, size, mirror, negative, white ink, intensity and per-ink
//! density); the file is written off the UI thread from a copy of the document, so the canvas
//! stays live while a large print screens.

use std::sync::mpsc::{self, Receiver};

use egui::{Color32, Ui};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use photocraft_engine::uvprn_cmds::{CHANNELS, CMD, DEFAULT_DENSITY, DEFAULT_GAMMA, DEFAULT_WHITE_OFFSET_MM};

/// The printer's print modes: label, horizontal and vertical resolution.
const MODES: [(&str, u32, u32); 3] = [("UV 720×2160 12PASS", 720, 2160), ("UV 720×1440 8PASS", 720, 1440), ("720×720", 720, 720)];
const WHITE1: [(&str, &str); 3] = [("spot", "特別色色版 W1"), ("alpha", "圖像不透明區"), ("none", "不印白墨")];
const WHITE2: [(&str, &str); 4] = [("spot", "特別色色版 W2"), ("w1", "同 W1"), ("alpha", "圖像不透明區"), ("none", "不印白墨")];

/// What the background print sends back: the command's result or its error.
type PrintResult = Result<Value, String>;

pub struct UvPrnState {
    mode: usize,
    /// Print size in mm; `None` until a document's size has been read.
    size: Option<(f64, f64)>,
    keep_ratio: bool,
    /// The document (id, revision of its size) the size was last read from.
    sized_for: Option<(u64, u32, u32)>,
    mirror: bool,
    flip: bool,
    negative: bool,
    w1: usize,
    w2: usize,
    /// W1/W2 offset on the print, mm: +x right, +y down.
    white_offset: (f64, f64),
    gamma: f32,
    density: [f32; 6],
    /// Use the measured curves of the chosen mode (when the calibration file has them).
    use_curves: bool,
    /// The calibration loaded for a mode key ("720x2160"): its entry, or `None` when the file has none.
    calibration: Option<(String, Option<Value>)>,
    running: bool,
    status: Option<String>,
    error: Option<String>,
    rx: Option<Receiver<PrintResult>>,
}

impl Default for UvPrnState {
    fn default() -> Self {
        Self {
            mode: 0,
            size: None,
            keep_ratio: true,
            sized_for: None,
            mirror: false,
            flip: false,
            negative: false,
            w1: 0,
            w2: 0,
            white_offset: DEFAULT_WHITE_OFFSET_MM,
            gamma: DEFAULT_GAMMA,
            density: DEFAULT_DENSITY,
            use_curves: true,
            calibration: None,
            running: false,
            status: None,
            error: None,
            rx: None,
        }
    }
}

/// A printed size in mm (width, height).
type Mm = (f64, f64);
/// Which document (id, pixel width, pixel height) a size was read from.
type DocKey = (u64, u32, u32);

/// The active document's printed size in mm at its own resolution, and its identity.
fn doc_size(app: &PhotocraftApp) -> Option<(Mm, DocKey)> {
    let st = app.session.active()?;
    let d = &st.doc;
    let res = f64::from(d.resolution_dpi.max(1.0));
    let mm = |px: u32| f64::from(px) / res * 25.4;
    Some(((mm(d.size.width), mm(d.size.height)), (d.id.0, d.size.width, d.size.height)))
}

/// Where `tools\uvprn_calibrate.py` writes the measured curves.
fn calibration_path() -> std::path::PathBuf {
    std::path::Path::new(&crate::ai_client::ai_root_dir()).join("ai").join("config").join("uvprn_curves.json")
}

fn mode_key(mode: usize) -> String {
    let (_, x, y) = MODES[mode.min(MODES.len() - 1)];
    format!("{x}x{y}")
}

/// The calibration file's entry for `key`, if any.
fn load_calibration(key: &str) -> Option<Value> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let text = std::fs::read_to_string(calibration_path()).ok()?;
        let all: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
        all.get(key).filter(|e| e.get("curves").is_some_and(Value::is_object)).cloned()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = key;
        None
    }
}

/// The loaded calibration of the chosen mode, loading it the first time a mode is shown.
fn calibration(st: &mut UvPrnState) -> Option<&Value> {
    let key = mode_key(st.mode);
    if st.calibration.as_ref().map(|(k, _)| k) != Some(&key) {
        let entry = load_calibration(&key);
        st.calibration = Some((key, entry));
    }
    st.calibration.as_ref().and_then(|(_, e)| e.as_ref())
}

fn params(st: &UvPrnState, path: &str) -> Value {
    let (_, xdpi, ydpi) = MODES[st.mode.min(MODES.len() - 1)];
    let density: serde_json::Map<String, Value> = CHANNELS.iter().zip(st.density).map(|(n, d)| ((*n).to_string(), json!(d))).collect();
    let mut p = json!({
        "path": path,
        "xdpi": xdpi,
        "ydpi": ydpi,
        "mirror": st.mirror,
        "flip": st.flip,
        "negative": st.negative,
        "gamma": st.gamma,
        "density": density,
        "w1": WHITE1[st.w1.min(WHITE1.len() - 1)].0,
        "w2": WHITE2[st.w2.min(WHITE2.len() - 1)].0,
        "white_offset_mm": [st.white_offset.0, st.white_offset.1],
    });
    if let Some((w, h)) = st.size {
        p["width_mm"] = json!(w);
        p["height_mm"] = json!(h);
    }
    if st.use_curves
        && let Some((_, Some(cal))) = &st.calibration
    {
        p["curves"] = cal["curves"].clone();
        if cal["ink_limit"].is_number() {
            p["ink_limit"] = cal["ink_limit"].clone();
        }
    }
    p
}

/// Asks where to save, then prints a copy of the document there in the background.
fn start(app: &mut PhotocraftApp) {
    if app.ai.uvprn.running {
        return;
    }
    let Some(st) = app.session.active() else {
        app.ai.uvprn.error = Some("請先開啟文件".into());
        return;
    };
    let stem = st.path.as_deref().and_then(|p| std::path::Path::new(p).file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| st.doc.name.clone());
    let suggested = format!("{stem}.prn");
    let result = app.pick_export(&suggested, move |app, path| {
        let Some(doc) = app.session.active().map(|d| (*d.doc).clone()) else { return Err("請先開啟文件".into()) };
        let _ = calibration(&mut app.ai.uvprn);
        let p = params(&app.ai.uvprn, &path);
        let (tx, rx) = mpsc::channel();
        let st = &mut app.ai.uvprn;
        st.running = true;
        st.error = None;
        let name = std::path::Path::new(&path).file_name().map_or_else(|| path.clone(), |n| n.to_string_lossy().into_owned());
        st.status = Some(format!("輸出中：{name}"));
        st.rx = Some(rx);
        let job = move || {
            let mut s = photocraft_engine::Session::new();
            s.add_document(doc, None);
            let _ = tx.send(s.execute(CMD, p).map_err(|e| e.to_string()));
        };
        #[cfg(not(target_arch = "wasm32"))]
        if std::thread::Builder::new().name("photocraft-uvprn".into()).spawn(job).is_err() {
            app.ai.uvprn.running = false;
            return Err("無法啟動背景輸出".into());
        }
        #[cfg(target_arch = "wasm32")]
        job();
        Ok(json!({}))
    });
    if let Err(e) = result {
        app.ai.uvprn.error = Some(e);
    }
}

/// Collects a finished print.
fn tick(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(rx) = &app.ai.uvprn.rx else { return };
    let got = match rx.try_recv() {
        Ok(r) => r,
        Err(mpsc::TryRecvError::Empty) => {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
            return;
        }
        Err(mpsc::TryRecvError::Disconnected) => Err("輸出工作意外結束".into()),
    };
    let st = &mut app.ai.uvprn;
    st.rx = None;
    st.running = false;
    match got {
        Ok(v) => {
            let mb = v["bytes"].as_f64().unwrap_or(0.0) / 1_048_576.0;
            let white = match (v["white"]["W1"].as_str(), v["white"]["W2"].as_str()) {
                (None, None) => "無白墨".to_string(),
                (a, b) => format!("白墨 W1：{}、W2：{}", a.unwrap_or("無"), b.unwrap_or("無")),
            };
            // The file name only: the full path ran to three lines under the pinned button.
            let path = v["path"].as_str().unwrap_or("");
            let name = std::path::Path::new(path).file_name().map_or_else(|| path.to_owned(), |n| n.to_string_lossy().into_owned());
            st.status = Some(format!(
                "完成：{name}（{}×{} 點，{:.1} MB，{white}）",
                v["width_px"].as_u64().unwrap_or(0),
                v["lines"].as_u64().unwrap_or(0),
                mb
            ));
            st.error = None;
        }
        Err(e) => {
            st.status = None;
            st.error = Some(format!("輸出失敗：{e}"));
        }
    }
}

/// The dockable UV 輸出 panel.
pub fn panel(app: &mut PhotocraftApp, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    if !ui.is_sizing_pass() {
        tick(app, &ctx);
    }
    // Follow the active document: a new one (or a resized one) starts at its own printed size.
    let doc = doc_size(app);
    if let Some((mm, key)) = doc
        && app.ai.uvprn.sized_for != Some(key)
    {
        app.ai.uvprn.size = Some(mm);
        app.ai.uvprn.sized_for = Some(key);
    }
    let doc_mm = doc.map(|d| d.0);
    // The print button and its result stay pinned under the settings: the panel's group is short by default, and the
    // settings scroll above it.
    egui::Panel::bottom("uvprn_panel_footer")
        .frame(egui::Frame::NONE.inner_margin(egui::Margin::symmetric(0, 4)))
        .show(ui, |ui| ui.push_id("uvprn_panel_actions", |ui| actions(app, ui, doc_mm)));
    // No minimum height: in a group shorter than the footer needs, the settings shrink rather than slide under it.
    egui::ScrollArea::vertical().id_salt("uvprn_panel_scroll").auto_shrink([false, false]).min_scrolled_height(0.0).show(ui, |ui| {
        ui.push_id("uvprn_panel_body", |ui| body(app, ui, doc_mm));
    });
}

fn body(app: &mut PhotocraftApp, ui: &mut Ui, doc_mm: Option<(f64, f64)>) {
    let st = &mut app.ai.uvprn;
    ui.strong("UV 印表機輸出（.prn）");
    ui.small("直接產生印表機控制軟體可讀的 PRN 檔：K、C、M、Y、W1、W2 六色版，FM 網點。");
    ui.separator();
    egui::Grid::new("uvprn_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
        ui.label("列印模式");
        ui.vertical(|ui| {
            for (i, m) in MODES.iter().enumerate() {
                ui.radio_value(&mut st.mode, i, m.0);
            }
        });
        ui.end_row();

        let (mut w, mut h) = st.size.unwrap_or((0.0, 0.0));
        let ratio = doc_mm.map_or(1.0, |(dw, dh)| dh / dw.max(1e-9));
        ui.label("寬度 (mm)");
        if ui.add(egui::DragValue::new(&mut w).range(1.0..=5000.0).speed(0.1).max_decimals(4)).changed() {
            if st.keep_ratio {
                h = w * ratio;
            }
            st.size = Some((w, h));
        }
        ui.end_row();
        ui.label("高度 (mm)");
        if ui.add(egui::DragValue::new(&mut h).range(1.0..=5000.0).speed(0.1).max_decimals(4)).changed() {
            if st.keep_ratio {
                w = h / ratio.max(1e-9);
            }
            st.size = Some((w, h));
        }
        ui.end_row();
        ui.label("");
        ui.horizontal(|ui| {
            ui.checkbox(&mut st.keep_ratio, "保持比例");
            if ui.small_button("原始尺寸").clicked()
                && let Some(mm) = doc_mm
            {
                st.size = Some(mm);
            }
        });
        ui.end_row();

        ui.label("白墨 W1");
        ui.vertical(|ui| {
            for (i, (_, l)) in WHITE1.iter().enumerate() {
                ui.radio_value(&mut st.w1, i, *l);
            }
        });
        ui.end_row();
        ui.label("白墨 W2");
        ui.vertical(|ui| {
            for (i, (_, l)) in WHITE2.iter().enumerate() {
                ui.radio_value(&mut st.w2, i, *l);
            }
        });
        ui.end_row();
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("白墨位移 (mm)");
        ui.label("左右");
        ui.add(egui::DragValue::new(&mut st.white_offset.0).range(-50.0..=50.0).speed(0.01).max_decimals(3))
            .on_hover_text("正值向右、負值向左（以印出的成品為準）");
        ui.label("上下");
        ui.add(egui::DragValue::new(&mut st.white_offset.1).range(-50.0..=50.0).speed(0.01).max_decimals(3))
            .on_hover_text("正值向下、負值向上（以印出的成品為準）");
        if ui.small_button("預設").on_hover_text("向右 0.1 mm").clicked() {
            st.white_offset = DEFAULT_WHITE_OFFSET_MM;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut st.mirror, "鏡像");
        ui.checkbox(&mut st.flip, "上下翻轉");
        ui.checkbox(&mut st.negative, "負片");
    });
    let cal = calibration(st).map(|c| (c["measured"].as_str().unwrap_or("").replace('T', " "), c["ink_limit"].as_f64()));
    ui.horizontal_wrapped(|ui| match &cal {
        Some((when, limit)) => {
            ui.checkbox(&mut st.use_curves, "套用校正曲線");
            let lim = limit.map_or(String::new(), |l| format!("，總墨量上限 {:.0}%", l * 100.0));
            ui.small(format!("（{} 量測{lim}）", when));
        }
        None => {
            ui.small(format!("{} 尚無校正曲線，使用下方公式", mode_key(st.mode)));
        }
    });
    if ui.small_button("重新載入校正曲線").clicked() {
        st.calibration = None;
    }
    ui.collapsing("墨量曲線（Intensity 與各色濃度）", |ui| {
        if cal.is_some() && st.use_curves {
            ui.small("目前套用校正曲線；以下設定只用於沒有校正曲線的色版。");
        }
        ui.small("網點覆蓋率 = 濃度 × 墨量^Intensity。預設值依 RIP 範例輸出擬合。");
        ui.add(egui::Slider::new(&mut st.gamma, 0.5..=4.0).text("Intensity").max_decimals(3));
        for (i, name) in CHANNELS.iter().enumerate() {
            ui.add(egui::Slider::new(&mut st.density[i], 0.0..=1.0).text(format!("{name} 濃度")).max_decimals(3));
        }
        if ui.small_button("恢復預設").clicked() {
            st.gamma = DEFAULT_GAMMA;
            st.density = DEFAULT_DENSITY;
        }
    });
}

/// The print button, the output size it will write and the last print's result.
fn actions(app: &mut PhotocraftApp, ui: &mut Ui, doc_mm: Option<(f64, f64)>) {
    let st = &app.ai.uvprn;
    if let Some((w, h)) = st.size {
        let (_, xdpi, ydpi) = MODES[st.mode.min(MODES.len() - 1)];
        let (wd, hd) = ((w / 25.4 * f64::from(xdpi)).round(), (h / 25.4 * f64::from(ydpi)).round());
        let bytes = 48.0 + ((wd as u64).div_ceil(32) * 4) as f64 * hd * 6.0;
        ui.small(format!("輸出 {wd}×{hd} 點，約 {:.1} MB", bytes / 1_048_576.0));
    }
    let running = st.running;
    let has_doc = doc_mm.is_some();
    ui.horizontal(|ui| {
        ui.add_enabled_ui(has_doc && !running, |ui| {
            if ui.button("輸出 PRN…").clicked() {
                start(app);
            }
        });
        if running {
            ui.spinner();
        }
    });
    let st = &app.ai.uvprn;
    if let Some(s) = &st.status {
        ui.small(s);
    }
    if let Some(e) = &st.error {
        ui.colored_label(Color32::from_rgb(235, 100, 90), e);
    }
}

#[cfg(test)]
mod tests {
    use egui::vec2;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    use crate::PhotocraftApp;

    /// 輸出 PRN… stays on screen in a short group: it used to sit under every setting, out of view until the panel was
    /// scrolled to its end (the Properties group is about 200 points tall by default).
    #[test]
    fn print_button_shows_without_scrolling() {
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", serde_json::json!({"width": 64, "height": 48})).unwrap();
        let app = PhotocraftApp::new(session, crate::Services::default());
        PhotocraftApp::setup_context(app.ctx(), Default::default());
        let ctx = app.ctx().clone();
        let mut h = Harness::builder().allow_missing_glyphs().with_accessibility_check(false)
            .with_context(ctx)
            .with_size(vec2(300.0, 200.0))
            .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| super::panel(app, ui), app);
        h.run_steps(3);
        let button = h.get_by_label("輸出 PRN…").rect();
        assert!(button.top() >= 0.0 && button.bottom() <= 200.0, "{button:?}");
        // The output size it will write shows with it.
        assert!(h.query_by_label_contains("約").is_some());
    }

    /// In a group shorter than the footer and a finished print's line need, the settings shrink: they used to keep a
    /// minimum height and slide under the pinned button.
    #[test]
    fn settings_do_not_slide_under_the_footer() {
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", serde_json::json!({"width": 64, "height": 48})).unwrap();
        let mut app = PhotocraftApp::new(session, crate::Services::default());
        app.ai.uvprn.status = Some("完成：a.prn（5669×12499 點，50.9 MB，白墨 W1：W1、W2：無）".into());
        PhotocraftApp::setup_context(app.ctx(), Default::default());
        let ctx = app.ctx().clone();
        let mut h = Harness::builder()
            .allow_missing_glyphs()
            .with_accessibility_check(false)
            .with_context(ctx)
            .with_size(vec2(300.0, 150.0))
            .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| super::panel(app, ui), app);
        h.run_steps(3);
        let footer = h.get_by_label_contains("約").rect().top();
        // The settings' scroll area clips its shapes to its viewport: the shortest clip rect that starts at the top.
        let viewport = h
            .output()
            .shapes
            .iter()
            .map(|shape| shape.clip_rect)
            .filter(|clip| clip.top() < 20.0)
            .min_by(|a, b| a.height().total_cmp(&b.height()))
            .expect("the settings draw");
        assert!(viewport.bottom() <= footer + 0.5, "the settings show down to {} under the footer at {footer}", viewport.bottom());
    }
}
