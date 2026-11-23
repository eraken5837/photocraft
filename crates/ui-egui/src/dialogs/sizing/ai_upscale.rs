//! Image Size with an AI super-resolution model.
//!
//! OK with an AI model in the Resample list does not run `image.imageSize` at once: each pixel layer
//! is exported, the local AI worker enlarges it to the new size (one task per layer, in turn), and
//! then `image.imageSize` runs once with the results as `aiUpscaled`, so the whole change is one
//! Undo step. Masks, type, shapes and the rest resample with Lanczos as usual. A window shows the
//! real progress (layer and worker step) and cancels the work; the document changes only at the end.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::ai_client;

/// What the background work reports.
enum Msg {
    /// Layer `layer` of `total` is at `percent` (None: the worker gave no step count).
    Progress { layer: usize, total: usize, percent: Option<u32>, stage: String },
    /// Every layer's result, by layer id; or why it stopped.
    Done(Result<Vec<(u64, String)>, String>),
}

/// A running AI Image Size.
pub(crate) struct UpscaleJob {
    rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    /// The `image.imageSize` parameters the results go with.
    params: Value,
    document: u64,
    model: String,
    layer: usize,
    total: usize,
    percent: Option<u32>,
    stage: String,
}

/// The pixel layers with pixels, in the document (groups included).
fn pixel_layers(layers: &[photocraft_doc::Layer], depth: usize, out: &mut Vec<u64>) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers {
        match &layer.content {
            photocraft_doc::LayerContent::Raster(surface) if !surface.content_bounds().is_empty() => out.push(layer.id.0),
            photocraft_doc::LayerContent::Group(group) => pixel_layers(&group.children, depth + 1, out),
            _ => {}
        }
    }
}

/// Starts the AI Image Size for `params` (an `image.imageSize` step) with the worker's model `index`.
pub(crate) fn start(app: &mut PhotocraftApp, index: u8, params: Value) -> Result<(), String> {
    if app.ai.upscale_job.is_some() {
        return Err("AI 超解析度正在進行中，請等待目前的工作完成".into());
    }
    let model = app
        .ai
        .upscalers
        .read()
        .ok()
        .and_then(|list| list.get(usize::from(index)).cloned())
        .ok_or_else(|| "找不到選取的 AI 放大模型，請重新開啟影像尺寸".to_string())?;
    if !model.ready {
        return Err(format!("AI 放大模型 {} 的檔案不完整", model.display_name));
    }
    let st = app.session.active().ok_or_else(|| "沒有開啟的文件".to_string())?;
    let (ow, oh) = (st.doc.size.width, st.doc.size.height);
    let (nw, nh) = (params["width"].as_u64().unwrap_or(0) as u32, params["height"].as_u64().unwrap_or(0) as u32);
    if nw < ow || nh < oh || (nw, nh) == (ow, oh) {
        return Err("AI 超解析度只能放大影像：請把尺寸調大，或改用其他重新取樣方式".into());
    }
    if st.doc.mode != photocraft_color::ColorMode::Rgb {
        return Err("AI 超解析度只支援 RGB 色彩模式的文件".into());
    }
    let document = st.doc.id.0;
    let mut layers = Vec::new();
    pixel_layers(&st.doc.layers, 0, &mut layers);
    if layers.is_empty() {
        return Err("文件中沒有可放大的像素圖層".into());
    }
    // Each layer's pixels, as the worker reads them (canvas-sized PNGs).
    let root = ai_client::ai_root_dir();
    let stamp = app.frame;
    let mut sources = Vec::with_capacity(layers.len());
    for id in &layers {
        let path = format!(r"{root}\cache\sr_src_{stamp}_{id}.png");
        app.run("ai.exportSource", json!({"path": path, "source": "activeLayer", "layer": id})).map_err(|e| format!("匯出圖層失敗：{e}"))?;
        sources.push((*id, path));
    }
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job_cancel = cancel.clone();
    let url = app.ai.worker_url.clone();
    let upscaler_id = model.upscaler_id.clone();
    let out_dir = format!(r"{root}\cache\outputs");
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::Builder::new()
        .name("photocraft-ai-upscale".into())
        .spawn(move || {
            let result = run(&url, &upscaler_id, &sources, (nw, nh), &out_dir, &job_cancel, &tx);
            for (_, path) in &sources {
                let _ = std::fs::remove_file(path);
            }
            let _ = tx.send(Msg::Done(result));
        })
        .map_err(|e| format!("無法啟動 AI 放大工作：{e}"))?;
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (url, upscaler_id, out_dir, job_cancel, sources, tx);
        return Err("AI 超解析度需要桌面版".into());
    }
    let total = layers.len();
    app.ai.upscale_job = Some(UpscaleJob {
        rx,
        cancel,
        params,
        document,
        model: model.display_name,
        layer: 1,
        total,
        percent: None,
        stage: "準備中".into(),
    });
    Ok(())
}

/// The worker loop: starts the worker if it is not running, then enlarges each layer in turn.
#[cfg(not(target_arch = "wasm32"))]
fn run(
    url: &str,
    upscaler_id: &str,
    sources: &[(u64, String)],
    size: (u32, u32),
    out_dir: &str,
    cancel: &AtomicBool,
    tx: &Sender<Msg>,
) -> Result<Vec<(u64, String)>, String> {
    use std::time::{Duration, Instant};
    let total = sources.len();
    if ai_client::worker_health(url).is_err() {
        let _ = tx.send(Msg::Progress { layer: 1, total, percent: None, stage: "啟動 AI Worker".into() });
        ai_client::spawn_local_worker()?;
        let started = Instant::now();
        while ai_client::worker_health(url).is_err() {
            if cancel.load(Ordering::Relaxed) {
                return Err("已取消".into());
            }
            if started.elapsed() > Duration::from_secs(90) {
                return Err("AI Worker 沒有回應，請檢查 logs 資料夾中的 worker 記錄".into());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }
    let mut results = Vec::with_capacity(total);
    for (n, (layer, path)) in sources.iter().enumerate() {
        let task = ai_client::submit_upscale(url, upscaler_id, path, size.0, size.1, out_dir)?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = ai_client::cancel_task(url, &task.task_id);
                return Err("已取消".into());
            }
            std::thread::sleep(Duration::from_millis(300));
            let now = ai_client::poll_task(url, &task.task_id)?;
            let percent = (now.progress.kind == "determinate").then_some(now.progress.percent).flatten();
            let stage = match now.status.as_str() {
                "queued" => "排隊中",
                "loading" => "載入模型",
                "running" => "放大中",
                "validating" => "驗證結果",
                _ => "",
            };
            let _ = tx.send(Msg::Progress { layer: n + 1, total, percent, stage: stage.into() });
            match now.status.as_str() {
                "completed" => {
                    let out = now.outputs.first().map(|o| o.path.clone()).ok_or_else(|| "AI Worker 沒有傳回結果".to_string())?;
                    results.push((*layer, out));
                    break;
                }
                "failed" => {
                    let e = now.error.map(|e| format!("[{}] {}", e.code, e.message)).unwrap_or_else(|| "AI 放大失敗".into());
                    return Err(e);
                }
                "cancelled" => return Err("已取消".into()),
                _ => {}
            }
        }
    }
    Ok(results)
}

/// Shows the progress window while the job runs, and applies the results when it ends.
pub(crate) fn tick(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(job) = app.ai.upscale_job.as_mut() else { return };
    let mut done = None;
    while let Ok(msg) = job.rx.try_recv() {
        match msg {
            Msg::Progress { layer, total, percent, stage } => {
                (job.layer, job.total, job.percent, job.stage) = (layer, total, percent, stage);
            }
            Msg::Done(result) => done = Some(result),
        }
    }
    if done.is_none() {
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
        let mut cancel = false;
        egui::Window::new("AI 超解析度").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
            ui.label(format!("{}：第 {} / {} 個圖層 — {}", job.model, job.layer, job.total, job.stage));
            match job.percent {
                Some(p) => ui.add(egui::ProgressBar::new(p as f32 / 100.0).show_percentage()),
                None => ui.add(egui::Spinner::new()),
            };
            cancel = ui.button("取消").clicked();
        });
        if cancel {
            job.cancel.store(true, Ordering::Relaxed);
            job.stage = "取消中".into();
        }
        return;
    }
    let Some(job) = app.ai.upscale_job.take() else { return };
    match done {
        Some(Ok(results)) => {
            if app.session.active().map(|st| st.doc.id.0) != Some(job.document) {
                app.ui.status = "AI 放大完成，但目前文件已不是原本的文件，未套用".into();
                app.ui.status_error = true;
                return;
            }
            let mut params = job.params;
            params["aiUpscaled"] = Value::Object(results.iter().map(|(id, path)| (id.to_string(), json!(path))).collect());
            match app.run("image.imageSize", params) {
                Ok(_) => {
                    app.ui.status = format!("已用 {} 放大影像（可復原）", job.model);
                    app.ui.status_error = false;
                }
                Err(e) => {
                    app.ui.status = format!("套用 AI 放大結果失敗：{e}");
                    app.ui.status_error = true;
                }
            }
            for (_, path) in results {
                let _ = std::fs::remove_file(path);
            }
        }
        Some(Err(e)) => {
            app.ui.status = format!("AI 超解析度：{e}");
            app.ui.status_error = e != "已取消";
        }
        None => {}
    }
}
