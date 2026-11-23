//! 擷取文字: reads the text in the image with the AI worker's local OCR and recreates it as
//! editable type layers in the same font, colour, size, tracking and weight. The text inside a
//! selection becomes one text layer, laid out as the image shows it: horizontal, vertical, at an
//! angle, or around a curve. Without a selection, each group of nearby parallel lines becomes one.
//!
//! The composite is exported with `ai.exportSource`, the worker call runs off the UI thread, and
//! the result is applied through `ai.applyExtractedText`: one undoable step that changes no
//! existing layer.

use std::sync::mpsc::{self, Receiver};

use egui::{Color32, Ui};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::ai_client;

/// What the background call sends back.
struct Done {
    /// The document the text was read from; the result applies only to it.
    document: u64,
    seq: u32,
    result: Result<Value, String>,
}

#[derive(Default)]
pub struct TextExtractState {
    pub running: bool,
    pub status: Option<String>,
    pub error: Option<String>,
    pub seq: u32,
    rx: Option<Receiver<Done>>,
}

/// Selection bounds `[x0, y0, x1, y1]`, or `None` for the whole canvas.
fn region(app: &PhotocraftApp) -> Option<[i32; 4]> {
    let st = app.session.active()?;
    let r = st.doc.selection.as_ref()?.content_bounds();
    (r.width() > 0 && r.height() > 0).then_some([r.x0, r.y0, r.x1, r.y1])
}

/// Starts an extraction of the active document.
pub fn trigger(app: &mut PhotocraftApp) {
    let st = &mut app.ai.text_extract;
    if st.running {
        return;
    }
    st.error = None;
    let Some(document) = app.session.active().map(|d| d.doc.id.0) else {
        app.ai.text_extract.error = Some("請先開啟文件".into());
        return;
    };
    if app.ai.health.is_none() {
        // Check again, so a worker that has started since answers the next click.
        super::ai_panel::recheck_worker(app);
        app.ai.text_extract.error = Some("AI Worker 未連線，已重新檢查；請稍候再試，或在「AI 繪圖」面板啟動 Worker".into());
        return;
    }
    let seq = app.ai.text_extract.seq.saturating_add(1);
    let path = format!(r"{}\cache\text_extract_src_{seq}_{}.png", ai_client::ai_root_dir(), app.frame);
    if let Err(e) = app.run("ai.exportSource", json!({"path": path, "source": "composite"})) {
        app.ai.text_extract.error = Some(format!("匯出畫面失敗：{e}"));
        return;
    }
    let region = region(app);
    let families = photocraft_text::shared().lock().unwrap_or_else(std::sync::PoisonError::into_inner).fonts.families();
    let url = app.ai.worker_url.clone();
    let (tx, rx) = mpsc::channel();
    let st = &mut app.ai.text_extract;
    st.seq = seq;
    st.running = true;
    st.status = Some(if region.is_some() { "辨識選取範圍內的文字…".into() } else { "辨識整張圖片的文字…".into() });
    st.rx = Some(rx);
    let task = move || {
        let result = ai_client::extract_text(&url, &path, region, &families);
        let _ = tx.send(Done { document, seq, result });
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        if std::thread::Builder::new().name("photocraft-ai-text-extract".into()).spawn(task).is_err() {
            app.ai.text_extract.running = false;
            app.ai.text_extract.error = Some("無法啟動背景工作".into());
        }
    }
    #[cfg(target_arch = "wasm32")]
    task();
}

/// Pumps the background call; applies a finished result to the document it was read from.
pub fn tick(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(rx) = &app.ai.text_extract.rx else { return };
    let done = match rx.try_recv() {
        Ok(done) => done,
        Err(mpsc::TryRecvError::Empty) => {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
            return;
        }
        Err(mpsc::TryRecvError::Disconnected) => {
            let st = &mut app.ai.text_extract;
            st.rx = None;
            st.running = false;
            st.error = Some("擷取文字的背景工作意外結束".into());
            return;
        }
    };
    app.ai.text_extract.rx = None;
    app.ai.text_extract.running = false;
    let value = match done.result {
        Ok(v) => v,
        Err(e) => {
            app.ai.text_extract.status = None;
            app.ai.text_extract.error = Some(format!("擷取文字失敗：{e}"));
            return;
        }
    };
    let (status, error) = apply(app, done.document, done.seq, &value);
    app.ai.text_extract.status = status;
    app.ai.text_extract.error = error;
}

/// How a block was laid out, for the status line.
fn layout_label(block: &Value) -> String {
    match block.get("kind").and_then(Value::as_str) {
        Some("path") => "曲線圍繞".into(),
        _ => {
            let vertical = block.get("orientation").and_then(Value::as_str) == Some("vertical");
            let angle = block.get("angle_deg").and_then(Value::as_f64).unwrap_or(0.0);
            let base = if vertical { "垂直" } else { "水平" };
            if angle.abs() >= 0.5 { format!("{base}・旋轉 {:.1}°", -angle) } else { base.into() }
        }
    }
}

/// Applies the worker's text blocks; returns the status line and the error, if any.
fn apply(app: &mut PhotocraftApp, document: u64, seq: u32, value: &Value) -> (Option<String>, Option<String>) {
    if app.session.active().map(|d| d.doc.id.0) != Some(document) {
        return (None, Some("請切回擷取文字的原始文件後再試一次".into()));
    }
    let blocks = value.get("blocks").cloned().unwrap_or_else(|| json!([]));
    let Some(list) = blocks.as_array().filter(|b| !b.is_empty()) else {
        return (None, Some("圖片中沒有偵測到文字".into()));
    };
    let lines: usize = list.iter().map(|b| b.get("lines").and_then(Value::as_array).map_or(0, Vec::len)).sum();
    let layouts: Vec<String> = list.iter().map(layout_label).collect();
    let secs = value.get("seconds").and_then(Value::as_f64).unwrap_or(0.0);
    match app.run("ai.applyExtractedText", json!({"blocks": blocks, "name": format!("擷取文字 {seq}")})) {
        Ok(res) => {
            let made = res.get("layers").and_then(Value::as_array).map_or(0, Vec::len);
            let skipped = res.get("skipped").and_then(Value::as_array).map_or(0, Vec::len);
            let mut msg = format!("完成：{lines} 行文字，建立 {made} 個文字圖層（{}；{secs:.1} 秒）", layouts.join("、"));
            if skipped > 0 {
                msg.push_str(&format!("；{skipped} 段找不到相符字型，未建立"));
            }
            (Some(msg), None)
        }
        Err(e) => (None, Some(format!("建立文字圖層失敗：{e}"))),
    }
}

/// The 擷取文字 section of the 圖片反推 panel.
pub fn draw(app: &mut PhotocraftApp, ui: &mut Ui) {
    ui.strong("擷取文字");
    let has_doc = app.session.active().is_some();
    let has_sel = region(app).is_some();
    let running = app.ai.text_extract.running;
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(has_doc && !running, |ui| {
            let label = if has_sel { "擷取文字（選取範圍）" } else { "擷取文字（整張圖片）" };
            if ui.button(label).on_hover_text("辨識圖片中的文字，以相同字體、顏色、大小、間距與粗細建立文字圖層。選取範圍內的文字合併成一個文字框，並自動設定水平、垂直、旋轉角度或曲線圍繞").clicked() {
                trigger(app);
            }
        });
    });
    let st = &app.ai.text_extract;
    if st.running {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.small(st.status.as_deref().unwrap_or(""));
        });
    } else if let Some(s) = &st.status {
        ui.small(s);
    }
    if let Some(e) = &st.error {
        ui.colored_label(Color32::from_rgb(235, 100, 90), e);
    }
}
