//! Native egui AI Generation & Editing panel docked in PhotoCraft's right-side panel group.
//!
//! All network / worker I/O runs off the UI thread via `std::sync::mpsc` so canvas editing
//! never blocks. Applying any generated result dispatches `ai.applyLayer` through the engine's
//! Command system for full Undo/Redo and PSD compatibility.

use std::sync::mpsc::{self, Receiver};
use craft::ui::contract::{Props as _, Show as _, clicked};

use egui::{Color32, ColorImage, TextureHandle, TextureOptions, Ui};
use serde_json::json;

use crate::PhotocraftApp;
use crate::ai_client::{
    self, AiHealthResponse, AiLoraEntry, AiModelCapabilities, AiModelEntry, AiOutputItem, AiTaskResponse, DEFAULT_PROMPT_API_URL, PromptExpandResult,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiMode {
    TextToImage,
    ImageToImage,
    MaskedEdit,
    MultiImageEdit,
}

impl AiMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TextToImage => "text_to_image",
            Self::ImageToImage => "image_to_image",
            Self::MaskedEdit => "masked_edit",
            Self::MultiImageEdit => "multi_image_edit",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TextToImage => "文生圖",
            Self::ImageToImage => "圖生圖",
            Self::MaskedEdit => "遮罩生圖",
            Self::MultiImageEdit => "多圖編輯",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Composite,
    ActiveLayer,
    ExternalFile,
}

impl SourceKind {
    fn label(self) -> &'static str {
        match self {
            Self::Composite => "可見合成",
            Self::ActiveLayer => "目前圖層",
            Self::ExternalFile => "外部檔案",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskSourceKind {
    Auto,
    Selection,
    LayerMask,
}

impl MaskSourceKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Selection => "selection",
            Self::LayerMask => "layerMask",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "自動 (選取/遮罩)",
            Self::Selection => "目前選取",
            Self::LayerMask => "圖層遮罩",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MultiImageRef {
    pub path: String,
    pub label: String,
    pub role: String,
}

#[derive(Clone, Debug)]
pub struct SelectedLora {
    pub lora_id: String,
    pub weight: f32,
}

enum BgEvent {
    Refreshed {
        health: Result<AiHealthResponse, String>,
        models: Result<(String, Vec<AiModelEntry>), String>,
        loras: Result<Vec<AiLoraEntry>, String>,
        upscalers: Result<Vec<ai_client::AiUpscalerEntry>, String>,
    },
    Switched(Result<String, String>),
    PromptExpanded(Result<PromptExpandResult, String>),
    PromptApiTested(Result<Vec<String>, String>),
    TaskUpdate(Result<AiTaskResponse, String>),
}

enum ReverseBgEvent {
    Done {
        layer_id: u64,
        result: Result<ai_client::ReversePromptResult, String>,
    },
}

#[derive(Clone, Debug, Default)]
pub struct LayerReverseRecord {
    pub layer_id: u64,
    pub layer_name: String,
    pub running: bool,
    pub stage: String,
    pub final_prompt: String,
    pub error: Option<String>,
}

pub struct PreviewTexture {
    pub item: AiOutputItem,
    pub texture: Option<TextureHandle>,
}

pub struct AiPanelState {
    pub worker_url: String,
    pub prompt_api_url: String,
    pub initialized: bool,
    pub health: Option<AiHealthResponse>,
    pub worker_error: Option<String>,
    pub models: Vec<AiModelEntry>,
    pub active_model_id: String,
    pub loras: Vec<AiLoraEntry>,
    /// The AI super-resolution models the worker offers to Image Size's Resample list; shared, so an open dialog
    /// sees a refresh that lands while it is open.
    pub upscalers: std::sync::Arc<std::sync::RwLock<Vec<ai_client::AiUpscalerEntry>>>,
    /// Image Size's running AI super-resolution, when one is.
    pub(crate) upscale_job: Option<crate::sizing::UpscaleJob>,
    pub selected_loras: Vec<SelectedLora>,

    pub mode: AiMode,
    pub prompt: String,
    pub original_prompt_backup: Option<String>,
    pub expanded_prompt_preview: Option<String>,
    pub expanded_model_name: Option<String>,
    pub prompt_expanding: bool,
    pub prompt_status: Option<String>,
    /// Scroll the finished result into view once: it sits under every setting, and the status line under the start
    /// button asks to preview and apply it.
    pub reveal_preview: bool,
    pub negative_prompt: String,

    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance: f32,
    pub batch_count: u32,
    pub use_fixed_seed: bool,
    pub seed: i64,

    pub i2i_source: SourceKind,
    pub i2i_external_path: String,
    pub use_strength: bool,
    pub strength: f32,

    pub mask_source: MaskSourceKind,
    pub feather_px: f32,
    pending_apply: Option<serde_json::Value>,
    prompt_view: Option<String>,
    masked_start_pending: bool,
    auto_apply_requested: bool,
    /// A Layers-footer AI generate waiting for the worker connection.
    quick_pending: Option<QuickJob>,

    pub multi_refs: Vec<MultiImageRef>,
    pub multi_external_input: String,

    pub lifecycle: String,
    pub current_task_id: Option<String>,
    pub last_task: Option<AiTaskResponse>,
    pub previews: Vec<PreviewTexture>,
    pub selected_preview: usize,
    pub status_banner: Option<String>,
    pub error_banner: Option<String>,

    pub show_settings: bool,
    pub show_lora_section: bool,
    pub show_params_section: bool,
    pub draft_model: AiModelEntry,
    pub settings_status: Option<String>,

    pub reverse_auto_mode: bool,
    pub reverse_running: bool,
    pub reverse_stage: String,
    pub reverse_final_prompt: String,
    pub reverse_error: Option<String>,
    pub reverse_rev: u64,
    pub reverse_seq: u32,
    pub layer_reverse_records: std::collections::HashMap<u64, LayerReverseRecord>,
    last_selection_key: Option<(u64, u64)>,
    reverse_rx: Option<Receiver<ReverseBgEvent>>,
    pub text_extract: super::ai_text_extract::TextExtractState,
    pub uvprn: super::uvprn_panel::UvPrnState,

    rx: Option<Receiver<BgEvent>>,
    last_poll_secs: f64,
}

impl Default for AiPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl AiPanelState {
    pub fn new() -> Self {
        Self {
            worker_url: ai_client::default_worker_url(),
            prompt_api_url: DEFAULT_PROMPT_API_URL.to_string(),
            initialized: false,
            health: None,
            worker_error: None,
            models: Vec::new(),
            active_model_id: String::new(),
            loras: Vec::new(),
            upscalers: Default::default(),
            upscale_job: None,
            selected_loras: Vec::new(),
            mode: AiMode::TextToImage,
            prompt: String::new(),
            original_prompt_backup: None,
            expanded_prompt_preview: None,
            expanded_model_name: None,
            prompt_expanding: false,
            prompt_status: None,
            reveal_preview: false,
            negative_prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 8,
            guidance: 1.0,
            batch_count: 1,
            use_fixed_seed: false,
            seed: 42,
            i2i_source: SourceKind::Composite,
            i2i_external_path: String::new(),
            use_strength: false,
            strength: 0.75,
            mask_source: MaskSourceKind::Auto,
            feather_px: 2.0,
            pending_apply: None,
            prompt_view: None,
            masked_start_pending: false,
            auto_apply_requested: false,
            quick_pending: None,
            multi_refs: Vec::new(),
            multi_external_input: String::new(),
            lifecycle: "idle".to_string(),
            current_task_id: None,
            last_task: None,
            previews: Vec::new(),
            selected_preview: 0,
            status_banner: None,
            error_banner: None,
            show_settings: false,
            show_lora_section: false,
            show_params_section: true,
            draft_model: AiModelEntry::default(),
            settings_status: None,
            reverse_auto_mode: false,
            reverse_running: false,
            reverse_stage: "待命".to_string(),
            reverse_final_prompt: String::new(),
            reverse_error: None,
            reverse_rev: 0,
            reverse_seq: 0,
            layer_reverse_records: std::collections::HashMap::new(),
            last_selection_key: None,
            reverse_rx: None,
            text_extract: Default::default(),
            uvprn: Default::default(),
            rx: None,
            last_poll_secs: 0.0,
        }
    }

    fn active_model(&self) -> Option<&AiModelEntry> {
        self.models.iter().find(|m| m.model_id == self.active_model_id).or_else(|| self.models.first())
    }

    fn active_caps(&self) -> AiModelCapabilities {
        self.active_model().map(|m| m.capabilities.clone()).unwrap_or_default()
    }

    fn is_busy(&self) -> bool {
        matches!(self.lifecycle.as_str(), "queued" | "loading" | "running" | "validating")
    }

    fn spawn_bg(&mut self, task: impl FnOnce() -> BgEvent + Send + 'static) {
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = std::thread::Builder::new().name("photocraft-ai-bg".into()).spawn(move || {
                let ev = task();
                let _ = tx.send(ev);
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = tx.send(task());
        }
    }

    /// Ensures Image Size has the upscaler list immediately (loaded from local `models.json`
    /// and refreshed asynchronously from the worker).
    pub(crate) fn ensure_upscalers(&mut self) {
        let empty = self.upscalers.read().map_or(true, |list| list.is_empty());
        if empty {
            let local = ai_client::load_upscalers_from_config();
            if !local.is_empty() {
                *self.upscalers.write().unwrap_or_else(std::sync::PoisonError::into_inner) = local;
            }
            if self.rx.is_none() {
                self.initialized = true;
                self.trigger_refresh();
            }
        }
    }

    pub(crate) fn poll_bg(&mut self, ctx: &egui::Context) {
        self.pump_events(ctx);
    }

    fn trigger_refresh(&mut self) {
        let url = self.worker_url.clone();
        self.spawn_bg(move || {
            let health = ai_client::worker_health(&url);
            let models = ai_client::list_models(&url);
            let active_id = models.as_ref().map(|(a, _)| a.clone()).unwrap_or_default();
            let loras = if active_id.is_empty() { Ok(Vec::new()) } else { ai_client::list_loras(&url, &active_id) };
            let upscalers = ai_client::list_upscalers(&url);
            BgEvent::Refreshed { health, models, loras, upscalers }
        });
    }

    fn pump_events(&mut self, ctx: &egui::Context) {
        let mut received = None;
        if let Some(rx) = &self.rx {
            match rx.try_recv() {
                Ok(ev) => received = Some(ev),
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(120));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.rx = None;
                }
            }
        }
        if let Some(ev) = received {
            self.rx = None;
            self.handle_event(ev, ctx);
        }

        // Poll running task every 0.4s
        if self.is_busy() && self.rx.is_none() {
            let now = ctx.input(|i| i.time);
            if now - self.last_poll_secs >= 0.4 {
                self.last_poll_secs = now;
                if let Some(tid) = self.current_task_id.clone() {
                    let url = self.worker_url.clone();
                    self.spawn_bg(move || BgEvent::TaskUpdate(ai_client::poll_task(&url, &tid)));
                }
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    fn handle_event(&mut self, ev: BgEvent, ctx: &egui::Context) {
        match ev {
            BgEvent::Refreshed { health, models, loras, upscalers } => match health {
                Ok(h) => {
                    self.health = Some(h);
                    self.worker_error = None;
                    if let Ok((active, list)) = models {
                        self.active_model_id = active;
                        self.models = list;
                        if let Some(m) = self.active_model().cloned() {
                            self.draft_model = m;
                        }
                    }
                    if let Ok(l) = loras {
                        self.loras = l;
                    }
                    if let Ok(u) = upscalers {
                        *self.upscalers.write().unwrap_or_else(std::sync::PoisonError::into_inner) = u;
                    }
                }
                Err(e) => {
                    self.health = None;
                    self.worker_error = Some(e);
                }
            },
            BgEvent::Switched(res) => match res {
                Ok(id) => {
                    self.active_model_id = id;
                    self.selected_loras.clear();
                    self.status_banner = Some("模型已切換並通過健康檢查".to_string());
                    self.error_banner = None;
                    self.trigger_refresh();
                }
                Err(e) => self.error_banner = Some(e),
            },
            BgEvent::PromptExpanded(res) => {
                self.prompt_expanding = false;
                match res {
                    Ok(r) => {
                        self.expanded_prompt_preview = Some(r.expanded_prompt);
                        self.expanded_model_name = Some(r.model_id);
                        self.prompt_status = Some("提示詞擴寫完成，可套用或還原".to_string());
                    }
                    Err(e) => {
                        self.prompt_status = Some(format!("提示詞擴寫失敗（原提示詞已保留）：{e}"));
                    }
                }
            }
            BgEvent::PromptApiTested(res) => match res {
                Ok(ids) => self.settings_status = Some(format!("Prompt API 連線成功，可用模型：{}", ids.join(", "))),
                Err(e) => self.settings_status = Some(format!("Prompt API 連線失敗：{e}")),
            },
            BgEvent::TaskUpdate(res) => match res {
                Ok(task) => self.apply_task_update(task, ctx),
                Err(e) => {
                    self.lifecycle = "failed".to_string();
                    self.error_banner = Some(format!("Worker 通訊失敗：{e}"));
                }
            },
        }
    }

    fn apply_task_update(&mut self, task: AiTaskResponse, ctx: &egui::Context) {
        if !task.task_id.is_empty() {
            self.current_task_id = Some(task.task_id.clone());
        }
        self.lifecycle = if task.status == "completed" { "preview".to_string() } else { task.status.clone() };
        if task.status == "completed" {
            self.previews = task
                .outputs
                .iter()
                .map(|item| PreviewTexture { item: item.clone(), texture: load_preview_texture(ctx, &item.path) })
                .collect();
            self.selected_preview = 0;
            self.error_banner = None;
            let elapsed = task.metadata.get("elapsed_sec").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let vram = task.metadata.get("peak_vram_mb").and_then(serde_json::Value::as_u64).unwrap_or(0);
            self.reveal_preview = true;
            self.status_banner = Some(format!("生成完成（耗時 {elapsed:.1}s，峰值 VRAM {vram} MiB），請預覽後套用為新圖層"));
        } else if task.status == "failed" {
            let msg = task
                .error
                .as_ref()
                .map(|e| {
                    if e.recovery_hint.is_empty() {
                        format!("[{}] {}", e.code, e.message)
                    } else {
                        format!("[{}] {} — {}", e.code, e.message, e.recovery_hint)
                    }
                })
                .unwrap_or_else(|| "生成失敗".to_string());
            self.error_banner = Some(msg);
        } else if task.status == "cancelled" {
            self.status_banner = Some("任務已取消".to_string());
        }
        self.last_task = Some(task);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_preview_texture(ctx: &egui::Context, path: &str) -> Option<TextureHandle> {
    let bytes = std::fs::read(path).ok()?;
    let doc = photocraft_io::import(path, &bytes).ok()?.document;
    let w = doc.size.width as usize;
    let h = doc.size.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let buf = photocraft_compose::render(&doc, doc.bounds());
    let mut rgba = Vec::with_capacity(w.saturating_mul(h).saturating_mul(4));
    for px in &buf.px {
        rgba.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgba.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgba.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgba.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let img = ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    Some(ctx.load_texture(format!("ai_preview:{path}"), img, TextureOptions::LINEAR))
}

#[cfg(target_arch = "wasm32")]
fn load_preview_texture(_ctx: &egui::Context, _path: &str) -> Option<TextureHandle> {
    None
}

/// Draws the dockable AI panel inside PhotoCraft's right-hand dock column.
pub fn panel(app: &mut PhotocraftApp, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    ensure_worker_checked(app);
    if !ui.is_sizing_pass() {
        tick_reverse_prompt(app, &ctx);
    }
    // The start button, the task state and its progress stay pinned under the settings: the panel's group is short by
    // default, and the settings scroll above it.
    egui::Panel::bottom("ai_panel_footer")
        .frame(egui::Frame::NONE.inner_margin(egui::Margin::symmetric(0, 4)))
        .show(ui, |ui| {
            ui.push_id("ai_panel_actions", |ui| {
                draw_action_bar(app, ui);
                draw_banners(app, ui);
            })
        });

    // Self-scroll directly via egui::ScrollArea with a single stable ID namespace so TextEdit
    // never loses keyboard focus or triggers duplicate-ID warnings in flyouts.
    egui::ScrollArea::vertical()
        .id_salt("ai_panel_scroll")
        .auto_shrink([false, false])
        .min_scrolled_height(0.0)
        .show(ui, |ui| {
            ui.push_id("ai_panel_body", |ui| {
                draw_worker_header(app, ui);
                ui.separator();
                draw_model_row(app, ui);
                if app.ai.show_settings {
                    draw_model_settings(app, ui);
                    ui.separator();
                }
                draw_mode_tabs(app, ui);
                ui.separator();
                draw_prompt_section(app, ui);
                draw_mode_inputs(app, ui);
                draw_lora_section(app, ui);
                draw_params_section(app, ui);
                draw_status_and_preview(app, ui);
            });
        });
}

/// Checks the worker once, the first time either AI panel shows: 擷取文字 in 圖片反推 needs the worker as much as
/// AI 繪圖 does, and it used to refuse ("尚未就緒") until AI 繪圖 had been opened once.
fn ensure_worker_checked(app: &mut PhotocraftApp) {
    if !app.ai.initialized && app.ai.rx.is_none() {
        app.ai.initialized = true;
        app.ai.trigger_refresh();
    }
}

/// Checks the worker again, unless another worker call is in flight (it shares the one channel).
pub(crate) fn recheck_worker(app: &mut PhotocraftApp) {
    if app.ai.rx.is_none() {
        app.ai.initialized = true;
        app.ai.trigger_refresh();
    }
}

/// Puts `prompt` in AI 繪圖 and brings that panel forward, as every 送至 AI 繪圖 button does.
fn send_to_ai_panel(app: &mut PhotocraftApp, prompt: String) {
    app.ai.prompt = prompt;
    let _ = crate::panel_docking::show_panel(app, "ai", Some(true));
}

/// Narrows the next slider so it and its value field fit in the room left on the row.
fn fit_slider(ui: &mut Ui) {
    let value = ui.spacing().interact_size.x + 2.0 * ui.spacing().item_spacing.x + 12.0;
    ui.spacing_mut().slider_width = (ui.available_width() - value).max(40.0);
}

fn draw_worker_header(app: &mut PhotocraftApp, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        if let Some(h) = &app.ai.health {
            ui.colored_label(Color32::from_rgb(90, 200, 120), "● Worker 連線正常");
            if !h.gpu.name.is_empty() {
                let vram = match (h.gpu.memory_used_mb, h.gpu.memory_total_mb) {
                    (Some(u), Some(t)) => format!(" ({u}/{t} MiB)"),
                    _ => String::new(),
                };
                ui.small(format!("{}{vram}", h.gpu.name));
            }
        } else {
            ui.colored_label(Color32::from_rgb(230, 110, 90), "● Worker 未連線");
            if ui.small_button("啟動 Worker").clicked() {
                match ai_client::spawn_local_worker() {
                    Ok(()) => {
                        app.ai.status_banner = Some("正在啟動本機 Worker，請稍候點擊重整".to_string());
                        app.ai.trigger_refresh();
                    }
                    Err(e) => app.ai.error_banner = Some(e),
                }
            }
        }
        if ui.small_button("重整").clicked() {
            app.ai.trigger_refresh();
        }
    });
    if let Some(err) = &app.ai.worker_error {
        ui.small(err);
    }
}

fn draw_model_row(app: &mut PhotocraftApp, ui: &mut Ui) {
    let busy = app.ai.is_busy();
    let models = app.ai.models.clone();
    let mut switch_to: Option<String> = None;

    ui.horizontal_wrapped(|ui| {
        ui.label("模型：");
        let current_label = app
            .ai
            .active_model()
            .map(|m| if m.display_name.is_empty() { m.model_id.as_str() } else { m.display_name.as_str() })
            .unwrap_or("（無已載入模型）");
        let combo_w = (ui.available_width() - 80.0).clamp(110.0, 220.0);
        ui.add_enabled_ui(!busy, |ui| {
            egui::ComboBox::from_id_salt("ai_model_select")
                .width(combo_w)
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                for m in &models {
                    let label = if m.display_name.is_empty() { m.model_id.as_str() } else { m.display_name.as_str() };
                    let suffix = if m.ready { "" } else { " [異常]" };
                    if ui.selectable_label(m.model_id == app.ai.active_model_id, format!("{label}{suffix}")).clicked()
                        && m.model_id != app.ai.active_model_id
                    {
                        switch_to = Some(m.model_id.clone());
                    }
                }
            });
        });
        if ui.button(if app.ai.show_settings { "收合設定" } else { "模型設定" }).clicked() {
            app.ai.show_settings = !app.ai.show_settings;
            if let Some(m) = app.ai.active_model().cloned() {
                app.ai.draft_model = m;
            }
        }
    });

    if let Some(target_id) = switch_to {
        let url = app.ai.worker_url.clone();
        app.ai.spawn_bg(move || BgEvent::Switched(ai_client::switch_model(&url, &target_id).map(|()| target_id)));
    }
}

fn draw_model_settings(app: &mut PhotocraftApp, ui: &mut Ui) {
    ui.group(|ui| {
        ui.strong("AI 模型與 API 設定");
        // 測試連線 is laid first, right to left, and the field takes the room left: after a default-width field the
        // button ran past the dock's edge and widened the whole group. The other fields fill their row the same way.
        ui.horizontal(|ui| {
            ui.label("提示詞 API：");
            let row = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
            ui.allocate_ui_with_layout(row, egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("測試連線").clicked() {
                    let url = app.ai.prompt_api_url.clone();
                    app.ai.spawn_bg(move || BgEvent::PromptApiTested(ai_client::test_prompt_api(&url)));
                }
                ui.add(egui::TextEdit::singleline(&mut app.ai.prompt_api_url).desired_width(ui.available_width()));
            });
        });
        ui.horizontal(|ui| {
            ui.label("模型 ID：");
            ui.add(egui::TextEdit::singleline(&mut app.ai.draft_model.model_id).desired_width(ui.available_width()));
        });
        ui.horizontal(|ui| {
            ui.label("顯示名稱：");
            ui.add(egui::TextEdit::singleline(&mut app.ai.draft_model.display_name).desired_width(ui.available_width()));
        });
        ui.horizontal(|ui| {
            ui.label("權重檔：");
            ui.add(egui::TextEdit::singleline(&mut app.ai.draft_model.diffusion_model_path).desired_width(ui.available_width()));
        });
        ui.horizontal(|ui| {
            ui.label("LoRA 目錄：");
            ui.add(egui::TextEdit::singleline(&mut app.ai.draft_model.lora_dir).desired_width(ui.available_width()));
        });
        ui.horizontal(|ui| {
            ui.label("VRAM 策略：");
            egui::ComboBox::from_id_salt("ai_vram_strategy")
                .selected_text(if app.ai.draft_model.vram_strategy.is_empty() { "auto" } else { &app.ai.draft_model.vram_strategy })
                .show_ui(ui, |ui| {
                    for opt in ["auto", "offload", "keep_in_vram"] {
                        if ui.selectable_label(app.ai.draft_model.vram_strategy == opt, opt).clicked() {
                            app.ai.draft_model.vram_strategy = opt.to_string();
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            if ui.button("儲存設定並重載").clicked() {
                match ai_client::save_model_config_entry(&app.ai.draft_model, &app.ai.prompt_api_url) {
                    Ok(()) => {
                        let _ = ai_client::reload_models(&app.ai.worker_url);
                        app.ai.settings_status = Some("設定已持久化並通知 Worker 重載".to_string());
                        app.ai.trigger_refresh();
                    }
                    Err(e) => app.ai.settings_status = Some(format!("儲存失敗：{e}")),
                }
            }
        });
        if let Some(st) = &app.ai.settings_status {
            ui.small(st);
        }
    });
}

fn draw_mode_tabs(app: &mut PhotocraftApp, ui: &mut Ui) {
    let caps = app.ai.active_caps();
    ui.horizontal_wrapped(|ui| {
        for mode in [AiMode::TextToImage, AiMode::ImageToImage, AiMode::MaskedEdit, AiMode::MultiImageEdit] {
            let supported = caps.modes.is_empty() || caps.supports_mode(mode.as_str());
            ui.add_enabled_ui(supported, |ui| {
                if ui.selectable_label(app.ai.mode == mode, mode.label()).clicked() {
                    app.ai.mode = mode;
                }
            });
        }
    });
}

fn draw_prompt_section(app: &mut PhotocraftApp, ui: &mut Ui) {
    let caps = app.ai.active_caps();
    ui.horizontal(|ui| {
        ui.label("正向提示詞：");
        ui.add_enabled_ui(!app.ai.prompt_expanding && !app.ai.prompt.trim().is_empty(), |ui| {
            if ui.small_button(if app.ai.prompt_expanding { "擴寫中…" } else { "擴寫／優化 (Qwen3.6)" }).clicked() {
                app.ai.prompt_expanding = true;
                app.ai.original_prompt_backup = Some(app.ai.prompt.clone());
                let url = app.ai.prompt_api_url.clone();
                let text = app.ai.prompt.clone();
                app.ai.spawn_bg(move || BgEvent::PromptExpanded(ai_client::expand_prompt(&url, &text, None)));
            }
        });
    });
    ui.add(
        egui::TextEdit::multiline(&mut app.ai.prompt)
            .id_salt("ai_prompt_multiline")
            .hint_text("輸入圖片描述提示詞（支援中英文）…")
            .desired_width(f32::INFINITY)
            .desired_rows(4),
    );

    if let Some(expanded) = app.ai.expanded_prompt_preview.clone() {
        ui.group(|ui| {
            let model_tag = app.ai.expanded_model_name.as_deref().unwrap_or("Qwen3.6");
            ui.small(format!("擴寫結果 ({model_tag})："));
            ui.label(&expanded);
            ui.horizontal(|ui| {
                if ui.small_button("套用擴寫").clicked() {
                    app.ai.prompt = expanded;
                    app.ai.expanded_prompt_preview = None;
                    app.ai.prompt_status = None;
                }
                if ui.small_button("還原原文").clicked() {
                    if let Some(orig) = app.ai.original_prompt_backup.take() {
                        app.ai.prompt = orig;
                    }
                    app.ai.expanded_prompt_preview = None;
                    app.ai.prompt_status = None;
                }
            });
        });
    }
    if let Some(st) = &app.ai.prompt_status {
        ui.small(st);
    }

    if caps.supports_negative_prompt {
        ui.label("負向提示詞 (可選)：");
        ui.add(egui::TextEdit::singleline(&mut app.ai.negative_prompt).desired_width(f32::INFINITY));
    }
}

fn draw_mode_inputs(app: &mut PhotocraftApp, ui: &mut Ui) {
    let caps = app.ai.active_caps();
    match app.ai.mode {
        AiMode::TextToImage => {}
        AiMode::ImageToImage => {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label("來源影像：");
                for src in [SourceKind::Composite, SourceKind::ActiveLayer, SourceKind::ExternalFile] {
                    ui.selectable_value(&mut app.ai.i2i_source, src, src.label());
                }
            });
            if app.ai.i2i_source == SourceKind::ExternalFile {
                ui.add(egui::TextEdit::singleline(&mut app.ai.i2i_external_path).hint_text("輸入本機圖片絕對路徑…").desired_width(f32::INFINITY));
            }
            if caps.supports_strength {
                ui.checkbox(&mut app.ai.use_strength, "指定重繪幅度（Denoising Strength）");
                fit_slider(ui);
                ui.add_enabled(app.ai.use_strength, egui::Slider::new(&mut app.ai.strength, 0.01..=1.0).fixed_decimals(2));
            }
        }
        AiMode::MaskedEdit => {
            ui.separator();
            if caps.supports_strength {
                ui.checkbox(&mut app.ai.use_strength, "指定重繪幅度（Denoising Strength）");
                fit_slider(ui);
                ui.add_enabled(app.ai.use_strength, egui::Slider::new(&mut app.ai.strength, 0.01..=1.0).fixed_decimals(2));
            }
            ui.small("遮罩語義：白色=允許修改、黑色=保留原像素、灰色=部分混合");
            ui.horizontal_wrapped(|ui| {
                ui.label("遮罩來源：");
                for ms in [MaskSourceKind::Auto, MaskSourceKind::Selection, MaskSourceKind::LayerMask] {
                    ui.selectable_value(&mut app.ai.mask_source, ms, ms.label());
                }
            });
            ui.horizontal(|ui| {
                ui.label("邊緣羽化 (px)：");
                fit_slider(ui);
                ui.add(egui::Slider::new(&mut app.ai.feather_px, 0.0..=32.0).fixed_decimals(1));
            });
        }
        AiMode::MultiImageEdit => {
            ui.separator();
            let max_refs = caps.max_reference_images.max(2);
            ui.small(format!("多圖參考來源（上限 {max_refs} 張，目前 {} 張）：", app.ai.multi_refs.len()));
            ui.horizontal(|ui| {
                if ui.small_button("+ 合成畫布").clicked() {
                    add_canvas_snapshot_ref(app, "composite", "合成畫布");
                }
                if ui.small_button("+ 目前圖層").clicked() {
                    add_canvas_snapshot_ref(app, "activeLayer", "目前圖層");
                }
            });
            // Right to left: the button first, then the path field takes the room left, so neither runs off the edge.
            let row = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
            ui.allocate_ui_with_layout(row, egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("+ 加入").clicked() && !app.ai.multi_external_input.trim().is_empty() {
                    let p = app.ai.multi_external_input.trim().to_string();
                    app.ai.multi_refs.push(MultiImageRef { path: p, label: "外部圖片".to_string(), role: String::new() });
                    app.ai.multi_external_input.clear();
                }
                ui.add(egui::TextEdit::singleline(&mut app.ai.multi_external_input).hint_text("外部參考圖路徑…").desired_width(ui.available_width()));
            });
            let mut move_up: Option<usize> = None;
            let mut remove_idx: Option<usize> = None;
            for (idx, item) in app.ai.multi_refs.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.small(format!("#{}: {}", idx + 1, item.label));
                    ui.add(egui::TextEdit::singleline(&mut item.role).hint_text("角色/用途說明").desired_width(110.0));
                    if idx > 0 && ui.small_button("↑").on_hover_text("上移").clicked() {
                        move_up = Some(idx);
                    }
                    // "×": the interface font has no "✕", which drew as an empty box.
                    if ui.small_button("×").on_hover_text("移除").clicked() {
                        remove_idx = Some(idx);
                    }
                });
            }
            if let Some(i) = move_up {
                app.ai.multi_refs.swap(i - 1, i);
            }
            if let Some(i) = remove_idx {
                app.ai.multi_refs.remove(i);
            }
        }
    }
}

fn add_canvas_snapshot_ref(app: &mut PhotocraftApp, source: &str, label: &str) {
    let idx = app.ai.multi_refs.len() + 1;
    let cache_path = format!(r"{}\cache\multi_ref_{}_{}.png", ai_client::ai_root_dir(), source, idx);
    match app.run("ai.exportSource", json!({"path": cache_path, "source": source})) {
        Ok(_) => {
            app.ai.multi_refs.push(MultiImageRef { path: cache_path, label: label.to_string(), role: String::new() });
            app.ai.error_banner = None;
        }
        Err(e) => app.ai.error_banner = Some(format!("匯出參考圖失敗：{e}")),
    }
}

fn draw_lora_section(app: &mut PhotocraftApp, ui: &mut Ui) {
    let caps = app.ai.active_caps();
    if !caps.supports_loras {
        return;
    }
    let arrow = if app.ai.show_lora_section { "▼" } else { "▶" };
    let title = format!("{arrow} LoRA（已選 {} / 可用 {}）", app.ai.selected_loras.len(), app.ai.loras.len());
    if ui.selectable_label(false, title).clicked() {
        app.ai.show_lora_section = !app.ai.show_lora_section;
    }
    if app.ai.show_lora_section {
        ui.indent("ai_lora_body", |ui| {
            let loras = app.ai.loras.clone();
            for item in &loras {
                let mut checked = app.ai.selected_loras.iter().any(|s| s.lora_id == item.lora_id);
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(item.compatible, |ui| {
                        if ui.checkbox(&mut checked, &item.display_name).changed() {
                            if checked {
                                if !caps.supports_multi_lora {
                                    app.ai.selected_loras.clear();
                                }
                                app.ai.selected_loras.push(SelectedLora { lora_id: item.lora_id.clone(), weight: 1.0 });
                            } else {
                                app.ai.selected_loras.retain(|s| s.lora_id != item.lora_id);
                            }
                        }
                    });
                    if !item.compatible {
                        ui.colored_label(Color32::from_rgb(230, 110, 90), format!("[不相容: {}]", item.compatibility_reason));
                    }
                });
                if let Some(sel) = app.ai.selected_loras.iter_mut().find(|s| s.lora_id == item.lora_id) {
                    ui.horizontal(|ui| {
                        ui.small("權重：");
                        fit_slider(ui);
                        ui.add(egui::Slider::new(&mut sel.weight, item.weight_min..=item.weight_max).fixed_decimals(2));
                    });
                }
            }
        });
    }
}

fn draw_params_section(app: &mut PhotocraftApp, ui: &mut Ui) {
    let caps = app.ai.active_caps();
    let arrow = if app.ai.show_params_section { "▼" } else { "▶" };
    if ui.selectable_label(false, format!("{arrow} 尺寸與推論參數")).clicked() {
        app.ai.show_params_section = !app.ai.show_params_section;
    }
    if app.ai.show_params_section {
        ui.indent("ai_params_body", |ui| {
            ui.horizontal_wrapped(|ui| {
                for (label, w, h) in [("512²", 512, 512), ("768²", 768, 768), ("1024²", 1024, 1024), ("4:3", 1024, 768), ("16:9", 1280, 720)] {
                    if ui.small_button(label).clicked() {
                        app.ai.width = w;
                        app.ai.height = h;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("寬：");
                ui.add(egui::DragValue::new(&mut app.ai.width).range(256..=caps.max_dimension.max(2048)).speed(16));
                ui.label("高：");
                ui.add(egui::DragValue::new(&mut app.ai.height).range(256..=caps.max_dimension.max(2048)).speed(16));
            });
            if caps.supports_steps {
                ui.horizontal(|ui| {
                    ui.label("排程步數 (Steps)：");
                    fit_slider(ui);
                    ui.add(egui::Slider::new(&mut app.ai.steps, 1..=50));
                });
                if let Some(task) = &app.ai.last_task {
                    let eff = task.progress.effective_steps
                        .or_else(|| task.metadata.get("effective_steps").and_then(|v| v.as_u64()).map(|v| v as u32));
                    let sched = task.progress.scheduled_steps
                        .or_else(|| task.metadata.get("steps").and_then(|v| v.as_u64()).map(|v| v as u32))
                        .unwrap_or(app.ai.steps);
                    // Only when the scheduler ran a different count: "8 步（排程 8 步）" repeated the slider.
                    if let Some(eff_steps) = eff.filter(|eff| *eff != sched) {
                        ui.small(format!("實際去噪 {eff_steps} 步（排程 {sched} 步）"));
                    }
                }
            }
            if caps.supports_guidance {
                ui.horizontal(|ui| {
                    ui.label("引導強度：");
                    fit_slider(ui);
                    ui.add(egui::Slider::new(&mut app.ai.guidance, 0.5..=12.0).fixed_decimals(1));
                });
            }
            if caps.supports_batch {
                ui.horizontal(|ui| {
                    ui.label("張數：");
                    fit_slider(ui);
                    ui.add(egui::Slider::new(&mut app.ai.batch_count, 1..=caps.max_batch_count.max(1)));
                });
            }
            if caps.supports_seed {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut app.ai.use_fixed_seed, "固定隨機種子");
                    if app.ai.use_fixed_seed {
                        ui.add(egui::DragValue::new(&mut app.ai.seed));
                    }
                });
            }
        });
    }
}

fn draw_action_bar(app: &mut PhotocraftApp, ui: &mut Ui) {
    let busy = app.ai.is_busy();
    ui.horizontal(|ui| {
        ui.add_enabled_ui(!busy && app.ai.health.is_some(), |ui| {
            if ui.button("開始生成").clicked() {
                app.ai.auto_apply_requested = false;
                start_generation(app);
            }
        });
        if busy && ui.button("取消任務").clicked()
            && let Some(tid) = app.ai.current_task_id.clone()
        {
            let url = app.ai.worker_url.clone();
            app.ai.spawn_bg(move || BgEvent::TaskUpdate(ai_client::cancel_task(&url, &tid)));
        }
        let state_zh = match app.ai.lifecycle.as_str() {
            "idle" => "待命",
            "queued" => "排隊中",
            "loading" => "載入模型",
            "running" => "推論中",
            "validating" => "驗證中",
            "preview" => "待預覽套用",
            "applied" => "已套用",
            "failed" => "失敗",
            "cancelled" => "已取消",
            other => other,
        };
        ui.small(format!("狀態：{state_zh}"));
    });

    if let Some(task) = &app.ai.last_task
        && busy
    {
        if task.progress.kind == "determinate" {
            let cur = task.progress.current.unwrap_or(0);
            let tot = task.progress.total.unwrap_or(1).max(1);
            let frac = (cur as f32 / tot as f32).clamp(0.0, 1.0);
            let sched = task.progress.scheduled_steps.unwrap_or(app.ai.steps);
            let label = if tot != sched {
                format!("實際去噪步驟 {cur}/{tot}（排程 {sched} 步）")
            } else {
                format!("推論步驟 {cur}/{tot}")
            };
            ui.add(egui::ProgressBar::new(frac).text(label));
        } else {
            let stage_zh = match task.progress.stage.as_str() {
                "queued" => "排隊中",
                "loading_model" => "載入模型中",
                "validating" => "驗證與合成中",
                other if !other.is_empty() => other,
                _ => "處理中",
            };
            // Unknown progress: a spinner, not an empty bar (whose zero-width fill drew a dot over the text).
            ui.horizontal(|ui| {
                ui.spinner();
                ui.small(format!("{stage_zh}…"));
            });
        }
    }
}

/// Shared options-bar action for all three selection tools.
pub(crate) fn masked_generation_button(app: &mut PhotocraftApp, ui: &mut Ui) {
    let has_mask = app.session.active().is_some_and(|st| {
        st.doc.selection.is_some() || st.active_layer.and_then(|id| st.doc.layer(id)).is_some_and(|l| l.mask.is_some())
    });
    let supported = app.ai.models.is_empty() || app.ai.active_caps().supports_mode("masked_edit");
    let enabled = has_mask && supported && !app.ai.is_busy() && app.ai.rx.is_none();
    if clicked(&craft::ui::buttons::Button::new("遮罩生圖").enabled(enabled).show(ui)) {
        app.ai.auto_apply_requested = true;
        app.ai.mode = AiMode::MaskedEdit;
        app.ai.mask_source = MaskSourceKind::Auto;
        app.ai.use_strength = true;
        if app.ai.prompt.trim().is_empty() {
            app.ai.prompt = app.ai.reverse_final_prompt.clone();
        }
        let _ = crate::panel_docking::show_panel(app, "ai", Some(true));
        if app.ai.health.is_none() {
            app.ai.initialized = true;
            app.ai.masked_start_pending = true;
            app.ai.trigger_refresh();
        } else {
            start_generation(app);
        }
    }
}

/// What the Layers-footer AI button renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QuickJob {
    mode: AiMode,
    width: u32,
    height: u32,
}

/// The Layers-footer AI button works on the whole canvas, so it is live only without a selection
/// (a selection goes through 遮罩生圖) and while no other AI task is running.
pub(crate) fn quick_generate_enabled(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|st| st.doc.selection.is_none())
        && !app.ai.is_busy()
        && app.ai.rx.is_none()
        && app.ai.quick_pending.is_none()
}

/// A size the model accepts for a `cw`×`ch` canvas: same aspect, within the model's longest side
/// and megapixel limits, at least 512 on the long side, in multiples of 16. The result is
/// resampled back to the canvas size when it is placed (`fit_canvas`).
fn quick_size(cw: u32, ch: u32, max_dimension: u32, max_megapixels: f32) -> (u32, u32) {
    let max_dim = if max_dimension == 0 { 2048.0 } else { f64::from(max_dimension) };
    let max_px = if max_megapixels > 0.0 { f64::from(max_megapixels) * 1_000_000.0 } else { 4_000_000.0 };
    let (w, h) = (f64::from(cw.max(1)), f64::from(ch.max(1)));
    let long = w.max(h);
    let mut scale = (max_dim / long).min((max_px / (w * h)).sqrt()).min(1.0);
    if long * scale < 512.0 {
        scale = (512.0 / long).min(max_dim / long);
    }
    let snap = |v: f64| (((v * scale) / 16.0).floor() as u32 * 16).max(256);
    (snap(w), snap(h))
}

/// True when the exported composite shows nothing: fully transparent, or one flat colour.
fn composite_is_blank(path: &str) -> Result<bool, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("讀取畫面快照失敗：{e}"))?;
    let doc = photocraft_io::import(path, &bytes).map_err(|e| format!("解碼畫面快照失敗：{e}"))?.document;
    let (w, h) = (doc.size.width, doc.size.height);
    let surface = doc.layers.iter().find_map(|l| match &l.content {
        photocraft_doc::LayerContent::Raster(s) => Some(s),
        _ => None,
    });
    let Some(surface) = surface else { return Ok(true) };
    let px = surface.read_region(photocraft_geom::Rect::from_xywh(0, 0, w, h));
    let count = (w as usize).saturating_mul(h as usize);
    if count == 0 || px.is_empty() {
        return Ok(true);
    }
    let ch = (px.len() / count).max(1);
    let Some(first) = px.get(..ch) else { return Ok(true) };
    let transparent = ch == 4 && px.chunks_exact(ch).all(|p| p.get(3).is_some_and(|a| *a <= 1.0 / 255.0));
    let flat = px.chunks_exact(ch).all(|p| p.iter().zip(first).all(|(a, b)| (a - b).abs() <= 1.0 / 255.0));
    Ok(transparent || flat)
}

/// Layers-footer AI button: renders at the full canvas size and puts the result straight onto a
/// new layer (one Undo step) that keeps its prompt. The visible composite is the image-to-image
/// source; a canvas with nothing visible, or a blank one, is text-to-image.
pub(crate) fn quick_generate(app: &mut PhotocraftApp) {
    if !quick_generate_enabled(app) {
        return;
    }
    if app.ai.prompt.trim().is_empty() {
        app.ai.prompt = app.ai.reverse_final_prompt.clone();
    }
    let _ = crate::panel_docking::show_panel(app, "ai", Some(true));
    if app.ai.prompt.trim().is_empty() {
        app.ai.error_banner = Some("請先在 AI 繪圖面板輸入提示詞，再按圖層面板的 AI 生圖".into());
        return;
    }
    let Some(st) = app.session.active() else { return };
    let (cw, ch) = (st.doc.size.width, st.doc.size.height);
    let probe = format!(r"{}\cache\quick_probe_{}.png", ai_client::ai_root_dir(), app.frame);
    let blank = match app.run("ai.exportSource", json!({"path": probe, "source": "composite"})) {
        Ok(_) => composite_is_blank(&probe),
        Err(e) => Err(format!("匯出畫面快照失敗：{e}")),
    };
    let _ = std::fs::remove_file(&probe);
    let blank = match blank {
        Ok(b) => b,
        Err(e) => {
            app.ai.error_banner = Some(e);
            return;
        }
    };
    let caps = app.ai.active_caps();
    let (width, height) = quick_size(cw, ch, caps.max_dimension, caps.max_megapixels);
    let mode = if blank { AiMode::TextToImage } else { AiMode::ImageToImage };
    let job = QuickJob { mode, width, height };
    if app.ai.health.is_none() {
        app.ai.initialized = true;
        app.ai.quick_pending = Some(job);
        app.ai.trigger_refresh();
    } else {
        run_quick_job(app, job);
    }
}

/// Submits a footer AI job with its own mode, source and size, leaving the panel's settings as
/// the person set them.
fn run_quick_job(app: &mut PhotocraftApp, job: QuickJob) {
    let saved = (app.ai.mode, app.ai.i2i_source, app.ai.width, app.ai.height);
    app.ai.mode = job.mode;
    app.ai.i2i_source = SourceKind::Composite;
    app.ai.width = job.width;
    app.ai.height = job.height;
    app.ai.auto_apply_requested = true;
    app.ai.lifecycle = "idle".into();
    start_generation(app);
    (app.ai.mode, app.ai.i2i_source, app.ai.width, app.ai.height) = saved;
    // Only a submitted job (start_generation marks it queued) carries the footer's placement.
    if app.ai.lifecycle == "queued"
        && let Some(p) = app.ai.pending_apply.as_mut()
    {
        p["fit_canvas"] = json!(true);
        p["name"] = json!(if job.mode == AiMode::TextToImage { "AI 文生圖" } else { "AI 圖生圖" });
    }
}

pub(crate) fn generation_prompt(layer: &photocraft_doc::Layer) -> Option<String> {
    layer.psd_blocks.iter().find(|(key, _)| key == b"aiPr")
        .and_then(|(_, bytes)| {
            // PSD layer blocks include their alignment padding in the stored length.
            let end = bytes.iter().rposition(|byte| *byte != 0).map_or(0, |at| at + 1);
            serde_json::from_slice::<serde_json::Value>(&bytes[..end]).ok()
        })
        .and_then(|metadata| metadata["prompt"].as_str().map(str::to_owned))
}

/// Reads the prompt from the layer's PSD metadata, including after reopening a document.
pub(crate) fn draw_generation_prompt_in_properties(app: &mut PhotocraftApp, ui: &mut Ui, layer: &photocraft_doc::Layer) {
    let Some(prompt) = generation_prompt(layer) else { return };
    ui.push_id(("generation_prompt_properties", layer.id.0, ui.is_sizing_pass()), |ui| {
        ui.strong("生圖提示詞");
        let mut text = prompt.clone();
        ui.add(egui::TextEdit::multiline(&mut text)
            .id_salt("stored_generation_prompt")
            .desired_width(f32::INFINITY)
            .desired_rows(5)
            .interactive(false));
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("複製提示詞").clicked() {
                ui.ctx().copy_text(prompt.clone());
            }
            if ui.small_button("送至 AI 繪圖").clicked() {
                send_to_ai_panel(app, prompt.clone());
            }
        });
        ui.small("提示詞隨圖層儲存於 PSD 文件");
        ui.separator();
    });
}

pub(crate) fn show_generation_prompt(app: &mut PhotocraftApp, prompt: String) {
    app.ai.prompt_view = Some(prompt);
}

pub(crate) fn generation_prompt_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let mut open = app.ai.prompt_view.is_some();
    if let Some(prompt) = app.ai.prompt_view.as_ref() {
        let mut text = prompt.clone();
        egui::Window::new("生圖提示詞").open(&mut open).show(ctx, |ui| {
            ui.add(egui::TextEdit::multiline(&mut text).desired_width(440.0).desired_rows(10).interactive(false));
            if ui.button("複製提示詞").clicked() { ctx.copy_text(prompt.clone()); }
        });
    }
    if !open { app.ai.prompt_view = None; }
}

fn start_generation(app: &mut PhotocraftApp) {
    let auto_apply = std::mem::take(&mut app.ai.auto_apply_requested);
    if app.ai.is_busy() || app.ai.rx.is_some() {
        app.ai.error_banner = Some("請等待目前任務完成".into());
        return;
    }
    if app.ai.prompt.trim().is_empty() {
        app.ai.error_banner = Some("請輸入提示詞".to_string());
        return;
    }
    if !app.ai.active_caps().supports_mode(app.ai.mode.as_str()) {
        app.ai.error_banner = Some("目前模型不支援此生成模式".into());
        return;
    }
    let root = ai_client::ai_root_dir();
    let out_dir = format!(r"{root}\cache\outputs");
    let stamp = app.frame;
    let mut input_assets: Vec<String> = Vec::new();
    let mut mask_asset: Option<String> = None;
    let mut ref_roles: Vec<String> = Vec::new();

    match app.ai.mode {
        AiMode::TextToImage => {}
        AiMode::ImageToImage => {
            let src_path = match app.ai.i2i_source {
                SourceKind::ExternalFile => app.ai.i2i_external_path.trim().to_string(),
                SourceKind::Composite | SourceKind::ActiveLayer => {
                    let p = format!(r"{root}\cache\i2i_src_{stamp}.png");
                    let src_key = if app.ai.i2i_source == SourceKind::ActiveLayer { "activeLayer" } else { "composite" };
                    if let Err(e) = app.run("ai.exportSource", json!({"path": p, "source": src_key})) {
                        app.ai.error_banner = Some(format!("匯出圖生圖來源失敗：{e}"));
                        return;
                    }
                    p
                }
            };
            input_assets.push(src_path);
        }
        AiMode::MaskedEdit => {
            let src_p = format!(r"{root}\cache\mask_src_{stamp}.png");
            let msk_p = format!(r"{root}\cache\mask_alpha_{stamp}.png");
            if let Err(e) = app.run("ai.exportSource", json!({"path": src_p, "source": "composite"})) {
                app.ai.error_banner = Some(format!("匯出原圖失敗：{e}"));
                return;
            }
            if let Err(e) = app.run("ai.exportMask", json!({"path": msk_p, "source": app.ai.mask_source.as_str()})) {
                app.ai.error_banner = Some(format!("匯出遮罩失敗：{e}"));
                return;
            }
            input_assets.push(src_p);
            mask_asset = Some(msk_p);
        }
        AiMode::MultiImageEdit => {
            let max_refs = app.ai.active_caps().max_reference_images.max(2);
            if app.ai.multi_refs.len() < 2 {
                app.ai.error_banner = Some("多圖編輯至少需要 2 張參考圖".to_string());
                return;
            }
            if app.ai.multi_refs.len() > max_refs {
                app.ai.error_banner = Some(format!("參考圖數量超出模型上限（最多 {max_refs} 張）"));
                return;
            }
            for r in &app.ai.multi_refs {
                input_assets.push(r.path.clone());
                ref_roles.push(r.role.clone());
            }
        }
    }

    let loras_json: Vec<serde_json::Value> = app
        .ai
        .selected_loras
        .iter()
        .map(|l| json!({"lora_id": l.lora_id, "weight": l.weight}))
        .collect();

    let mut payload = json!({
        "model_id": app.ai.active_model_id,
        "mode": app.ai.mode.as_str(),
        "prompt": app.ai.prompt,
        "negative_prompt": app.ai.negative_prompt,
        "width": app.ai.width,
        "height": app.ai.height,
        "steps": app.ai.steps,
        "guidance": app.ai.guidance,
        "batch_count": app.ai.batch_count,
        "input_assets": input_assets,
        "loras": loras_json,
        "reference_roles": ref_roles,
        "feather_px": app.ai.feather_px,
        "output_dir": out_dir,
    });
    if app.ai.use_fixed_seed
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("seed".to_string(), json!(app.ai.seed));
    }
    if matches!(app.ai.mode, AiMode::ImageToImage | AiMode::MaskedEdit) && app.ai.use_strength && app.ai.active_caps().supports_strength
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("strength".to_string(), json!(app.ai.strength));
    }
    if let Some(m) = mask_asset
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("mask_asset".to_string(), json!(m));
    }

    payload["masked_layer_only"] = json!(app.ai.mode == AiMode::MaskedEdit);
    app.ai.pending_apply = app.session.active().map(|st| json!({
        "document": st.doc.id.0,
        "source_layer": st.active_layer.map(|id| id.0),
        "prompt": app.ai.prompt,
        "model_id": app.ai.active_model_id,
        "mode": app.ai.mode.as_str(),
        "strength": payload.get("strength"),
        "auto_apply": auto_apply,
    }));
    app.ai.previews.clear();
    app.ai.error_banner = None;
    app.ai.status_banner = Some("已提交任務至本機 AI Worker…".to_string());
    app.ai.lifecycle = "queued".to_string();
    let url = app.ai.worker_url.clone();
    app.ai.spawn_bg(move || {
        let res = ai_client::submit_generate(&url, &payload);
        BgEvent::TaskUpdate(res)
    });
}

/// The result of the last start, apply or worker call, under the start button.
fn draw_banners(app: &PhotocraftApp, ui: &mut Ui) {
    if let Some(err) = &app.ai.error_banner {
        ui.colored_label(Color32::from_rgb(235, 100, 90), err);
    }
    if let Some(msg) = &app.ai.status_banner {
        ui.small(msg);
    }
}

fn draw_status_and_preview(app: &mut PhotocraftApp, ui: &mut Ui) {
    if app.ai.previews.is_empty() {
        return;
    }
    ui.separator();
    ui.strong("結果預覽（確認後建立新圖層，不覆蓋原圖）");
    if app.ai.previews.len() > 1 {
        ui.horizontal(|ui| {
            for idx in 0..app.ai.previews.len() {
                if ui.selectable_label(app.ai.selected_preview == idx, format!("#{}", idx + 1)).clicked() {
                    app.ai.selected_preview = idx;
                }
            }
        });
    }

    let sel = app.ai.selected_preview.min(app.ai.previews.len().saturating_sub(1));
    let chosen_path = app.ai.previews.get(sel).map(|p| p.item.path.clone()).unwrap_or_default();
    if let Some(prev) = app.ai.previews.get(sel) {
        if let Some(tex) = &prev.texture {
            let max_w = ui.available_width().clamp(140.0, 280.0);
            let size = tex.size_vec2();
            let scale = (max_w / size.x.max(1.0)).min(260.0 / size.y.max(1.0)).min(1.0);
            ui.image((tex.id(), size * scale));
        }
        // "Seed: Some(5670…)" printed Rust's debug form of the seed.
        let (w, h) = (prev.item.width, prev.item.height);
        ui.small(match prev.item.seed {
            Some(seed) => format!("{w}×{h}，種子 {seed}"),
            None => format!("{w}×{h}"),
        });
    }

    if chosen_path.is_empty() {
        return;
    }
    let apply = ui.button("套用為新圖層");
    if std::mem::take(&mut app.ai.reveal_preview) {
        apply.scroll_to_me(Some(egui::Align::Max));
    }
    if apply.clicked() {
        apply_generated_layer(app, &chosen_path);
    }
}

fn apply_generated_layer(app: &mut PhotocraftApp, path: &str) -> bool {
    let mut params = app.ai.pending_apply.clone().unwrap_or_else(|| json!({}));
    params["path"] = json!(path);
    if !params["name"].is_string() {
        params["name"] = json!(if params["mode"] == "masked_edit" { "AI 遮罩生圖" } else { "AI 生成結果" });
    }
    match app.run("ai.applyLayer", params) {
        Ok(_) => {
            app.ai.lifecycle = "applied".into();
            app.ai.status_banner = Some("已新增結果圖層（支援 Undo/Redo）".into());
            app.ai.error_banner = None;
            true
        }
        Err(e) => {
            app.ai.error_banner = Some(format!("新增圖層失敗：{e}；結果已保留，可切回原始文件後手動套用"));
            false
        }
    }
}

fn tick_generation(app: &mut PhotocraftApp, ctx: &egui::Context) {
    app.ai.pump_events(ctx);
    if app.ai.masked_start_pending && app.ai.rx.is_none() {
        app.ai.masked_start_pending = false;
        if app.ai.health.is_some() {
            start_generation(app);
        } else {
            app.ai.auto_apply_requested = false;
            app.ai.error_banner = Some("AI Worker 尚未就緒，請檢查連線".into());
        }
    }
    if app.ai.quick_pending.is_some() && app.ai.rx.is_none()
        && let Some(job) = app.ai.quick_pending.take()
    {
        if app.ai.health.is_some() {
            run_quick_job(app, job);
        } else {
            app.ai.error_banner = Some("AI Worker 尚未就緒，請檢查連線".into());
        }
    }
    let auto_apply = app.ai.lifecycle == "preview"
        && app.ai.pending_apply.as_ref().is_some_and(|p| p["auto_apply"] == true);
    if auto_apply {
        if let Some(p) = app.ai.pending_apply.as_mut() { p["auto_apply"] = json!(false); }
        let paths: Vec<String> = app.ai.previews.iter().map(|p| p.item.path.clone()).collect();
        for path in paths {
            if !apply_generated_layer(app, &path) { break; }
        }
    }
}

/// Pumps the background Huihui Qwen3.6 reverse-prompt channel and handles
/// auto-triggering when `reverse_auto_mode` is enabled and a new canvas selection completes.
pub fn tick_reverse_prompt(app: &mut PhotocraftApp, ctx: &egui::Context) {
    tick_generation(app, ctx);
    super::ai_text_extract::tick(app, ctx);
    let mut received = None;
    if let Some(rx) = &app.ai.reverse_rx {
        match rx.try_recv() {
            Ok(ev) => received = Some(ev),
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(120));
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                app.ai.reverse_rx = None;
                app.ai.reverse_running = false;
            }
        }
    }
    if let Some(ReverseBgEvent::Done { layer_id, result }) = received {
        app.ai.reverse_rx = None;
        app.ai.reverse_rev = app.ai.reverse_rev.wrapping_add(1);
        app.ai.reverse_running = false;
        let (stage, final_prompt, error) = match result {
            Ok(r) => (format!("反推完成（{}）", r.model_id), Some(r.final_prompt), None),
            Err(e) => ("失敗".to_string(), None, Some(format!("圖片反推失敗：{e}"))),
        };
        if let Some(p) = &final_prompt {
            app.ai.reverse_final_prompt = p.clone();
        }
        app.ai.reverse_stage = stage.clone();
        app.ai.reverse_error = error.clone();
        if let Some(rec) = app.ai.layer_reverse_records.get_mut(&layer_id) {
            rec.running = false;
            if let Some(p) = final_prompt {
                rec.final_prompt = p;
            }
            rec.stage = stage;
            rec.error = error;
        }
    }
}

fn spawn_reverse_bg(app: &mut PhotocraftApp, task: impl FnOnce() -> ReverseBgEvent + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    app.ai.reverse_rx = Some(rx);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::thread::Builder::new().name("photocraft-ai-reverse".into()).spawn(move || {
            let ev = task();
            let _ = tx.send(ev);
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = tx.send(task());
    }
}

/// Copies the current selection into a new layer, exports the cropped image, stores a
/// per-layer reverse record keyed by the new `LayerId`, and runs the Huihui Qwen3.6 VLM reverse-prompt.
pub fn trigger_reverse_selection(app: &mut PhotocraftApp) {
    let root = ai_client::ai_root_dir();
    let next_seq = app.ai.reverse_seq.saturating_add(1);
    let layer_name = format!("反推框選圖層 {next_seq}");
    let crop_path = format!(r"{root}\cache\reverse_sel_{next_seq}_{}.png", app.frame);
    match app.run("ai.extractSelection", json!({"path": crop_path, "name": layer_name})) {
        Ok(val) => {
            app.ai.reverse_seq = next_seq;
            let layer_id = val.get("layer").and_then(serde_json::Value::as_u64).unwrap_or(0);
            if let Some(st) = app.session.active() {
                app.ai.last_selection_key = Some((st.doc.id.0, st.revision));
            }
            let init_stage = "Qwen3.6 視覺模型反推框選圖像中…".to_string();
            app.ai.reverse_running = true;
            app.ai.reverse_error = None;
            app.ai.reverse_final_prompt.clear();
            app.ai.reverse_stage = init_stage.clone();
            app.ai.layer_reverse_records.insert(
                layer_id,
                LayerReverseRecord {
                    layer_id,
                    layer_name,
                    running: true,
                    stage: init_stage,
                    final_prompt: String::new(),
                    error: None,
                },
            );
            app.ai.reverse_rev = app.ai.reverse_rev.wrapping_add(1);
            let url = app.ai.prompt_api_url.clone();
            spawn_reverse_bg(app, move || {
                let result = ai_client::reverse_prompt(&url, &crop_path);
                ReverseBgEvent::Done { layer_id, result }
            });
        }
        Err(e) => {
            app.ai.reverse_error = Some(format!("框選反推失敗：{e}"));
            app.ai.reverse_rev = app.ai.reverse_rev.wrapping_add(1);
        }
    }
}

/// Dedicated "圖片反推" panel docked right next to the "圖層 (Layers)" tab.
pub fn reverse_panel(app: &mut PhotocraftApp, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    ensure_worker_checked(app);
    if !ui.is_sizing_pass() {
        tick_reverse_prompt(app, &ctx);
    }

    egui::ScrollArea::vertical()
        .id_salt("ai_reverse_panel_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.push_id("ai_reverse_panel_tab", |ui| {
        ui.strong("圖片反推工具");
        ui.separator();

        let has_sel = app.session.active().is_some_and(|st| st.doc.selection.is_some());

        ui.add_enabled_ui(has_sel && !app.ai.reverse_running, |ui| {
            if ui
                .button("反推選取範圍（新增圖層）")
                .on_hover_text("把選取範圍複製成新圖層，再以視覺模型反推提示詞")
                .clicked()
            {
                trigger_reverse_selection(app);
            }
        });
        // On its own line: beside the button it wrapped one character at a time in a narrow dock.
        if !has_sel {
            ui.small("請先用選取工具框選範圍");
        }

        if app.ai.reverse_running {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.small(&app.ai.reverse_stage);
            });
        }

        if let Some(err) = &app.ai.reverse_error {
            ui.colored_label(Color32::from_rgb(235, 100, 90), err);
        }

        ui.separator();
        ui.label("反推提示詞結果：");
        ui.add(
            egui::TextEdit::multiline(&mut app.ai.reverse_final_prompt)
                .id_salt("ai_reverse_tab_final_text")
                .hint_text("框選圖像後，Qwen3.6 反推結果將顯示於此…")
                .desired_width(f32::INFINITY)
                .desired_rows(6),
        );

        ui.horizontal_wrapped(|ui| {
            if !app.ai.reverse_final_prompt.is_empty() {
                if ui.small_button("複製提示詞").clicked() {
                    ctx.copy_text(app.ai.reverse_final_prompt.clone());
                }
                if ui.small_button("送至 AI 繪圖").clicked() {
                    send_to_ai_panel(app, app.ai.reverse_final_prompt.clone());
                }
            }
        });
        ui.separator();
        super::ai_text_extract::draw(app, ui);
            });
        });
}

/// Shown inside the "內容 (Properties)" panel ONLY when the selected layer is an extracted
/// reverse-prompt layer (`反推框選圖層`), displaying that layer's stored reverse-prompt result.
pub fn draw_layer_reverse_record_in_properties(
    app: &mut PhotocraftApp,
    ui: &mut Ui,
    layer_id: photocraft_doc::LayerId,
    layer_name: &str,
) {
    let ctx = ui.ctx().clone();
    if !ui.is_sizing_pass() {
        tick_reverse_prompt(app, &ctx);
    }

    let is_reverse_layer = app.ai.layer_reverse_records.contains_key(&layer_id.0) || layer_name.starts_with("反推框選圖層");
    if !is_reverse_layer {
        return;
    }

    let rec = app
        .ai
        .layer_reverse_records
        .entry(layer_id.0)
        .or_insert_with(|| LayerReverseRecord {
            layer_id: layer_id.0,
            layer_name: layer_name.to_string(),
            running: false,
            stage: "待命".to_string(),
            final_prompt: String::new(),
            error: None,
        })
        .clone();

    ui.push_id(("ai_layer_reverse_props", layer_id.0, ui.is_sizing_pass()), |ui| {
        ui.add_space(6.0);
        ui.separator();
        ui.strong(format!("此圖層反推提示詞（{}）", layer_name));

        if rec.running {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.small(&rec.stage);
            });
        }

        if let Some(err) = &rec.error {
            ui.colored_label(Color32::from_rgb(235, 100, 90), err);
        }

        let mut edited_prompt = rec.final_prompt.clone();
        let resp = ui.add(
            egui::TextEdit::multiline(&mut edited_prompt)
                .id_salt(("layer_reverse_prompt_text", layer_id.0))
                .hint_text("此反推框選圖層的繁體中文反推提示詞將儲存並顯示於此…")
                .desired_width(f32::INFINITY)
                .desired_rows(6),
        );
        if resp.changed()
            && let Some(stored) = app.ai.layer_reverse_records.get_mut(&layer_id.0)
        {
            stored.final_prompt = edited_prompt.clone();
            app.ai.reverse_final_prompt = edited_prompt.clone();
        }

        ui.horizontal_wrapped(|ui| {
            if !edited_prompt.is_empty() {
                if ui.small_button("複製提示詞").clicked() {
                    ctx.copy_text(edited_prompt.clone());
                }
                if ui.small_button("送至 AI 繪圖").clicked() {
                    send_to_ai_panel(app, edited_prompt);
                }
            }
        });

    });
}

#[cfg(test)]
mod quick_tests {
    use super::{AiMode, QuickJob, quick_size};

    #[test]
    fn quick_size_keeps_aspect_within_model_limits_in_steps_of_16() {
        // A canvas the model takes as it is.
        assert_eq!(quick_size(1024, 1024, 2752, 4.3), (1024, 1024));
        // 1920×1080: under the limits, 1080 snaps down to a multiple of 16.
        assert_eq!(quick_size(1920, 1080, 2752, 4.3), (1920, 1072));
        // A 6000×4000 photo shrinks to fit 4.3 MP.
        let (w, h) = quick_size(6000, 4000, 2752, 4.3);
        assert!(w <= 2752 && w * h <= 4_300_000 && w % 16 == 0 && h % 16 == 0, "{w}x{h}");
        assert!((f64::from(w) / f64::from(h) - 1.5).abs() < 0.02, "{w}x{h}");
        // A tiny canvas renders at a usable size.
        assert_eq!(quick_size(100, 50, 2752, 4.3), (512, 256));
        // Unknown capabilities (no model list yet) fall back to safe limits.
        let (w, h) = quick_size(8000, 8000, 0, 0.0);
        assert!(w <= 2048 && w * h <= 4_000_000, "{w}x{h}");
        let job = QuickJob { mode: AiMode::TextToImage, width: w, height: h };
        assert_eq!(job.mode, AiMode::TextToImage);
    }
}

#[cfg(test)]
#[path = "ai_panel_tests.rs"]
mod ui_tests;
