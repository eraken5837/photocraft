//! UI checks of the AI 繪圖 and 圖片反推 panels in a narrow dock (the Properties and Layers groups are about 290
//! points wide by default) with no worker running.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

use super::{AiMode, panel, reverse_panel};
use crate::PhotocraftApp;
use crate::ai_client::{AiModelCapabilities, AiModelEntry};

const WIDTH: f32 = 300.0;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = false;
    PhotocraftApp::setup_context(app.ctx(), Default::default());
    // No worker in tests: nothing listens on the discard port, so a check fails at once.
    app.ai.worker_url = "http://127.0.0.1:9".into();
    app
}

/// A model that offers every control, so every row of the panel shows.
fn every_control(app: &mut PhotocraftApp) {
    let caps = AiModelCapabilities {
        supports_negative_prompt: true,
        supports_guidance: true,
        supports_steps: true,
        supports_strength: true,
        supports_seed: true,
        supports_batch: true,
        max_batch_count: 4,
        max_reference_images: 4,
        ..Default::default()
    };
    app.ai.models = vec![AiModelEntry { model_id: "m".into(), display_name: "Model".into(), capabilities: caps, ..Default::default() }];
    app.ai.active_model_id = "m".into();
    app.ai.initialized = true;
    app.ai.show_params_section = true;
}

fn harness(app: Box<PhotocraftApp>, height: f32, draw: fn(&mut PhotocraftApp, &mut egui::Ui)) -> Harness<'static, Box<PhotocraftApp>> {
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().allow_missing_glyphs().with_accessibility_check(false).with_context(ctx).with_size(vec2(WIDTH, height)).build_ui_state(move |ui, app: &mut Box<PhotocraftApp>| draw(app, ui), app);
    h.run_steps(3);
    h
}

/// The controls whose right edge passes the panel's.
fn overflowing(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<String> {
    let mut out = Vec::new();
    for role in [Role::Button, Role::Slider, Role::SpinButton, Role::TextInput, Role::CheckBox, Role::RadioButton, Role::ComboBox] {
        for node in h.query_all_by_role(role) {
            let rect = node.rect();
            if rect.right() > WIDTH + 0.5 {
                out.push(format!("{role:?} {node:?} ends at {}", rect.right()));
            }
        }
    }
    out
}

/// Every mode's rows fit the dock: the 遮罩來源 choices, the 多圖編輯 path field's + 加入 button and the slider value
/// fields used to run past the right edge, clipped and out of reach.
#[test]
fn ai_panel_rows_fit_a_narrow_dock() {
    for mode in [AiMode::TextToImage, AiMode::ImageToImage, AiMode::MaskedEdit, AiMode::MultiImageEdit] {
        let mut app = app();
        every_control(&mut app);
        app.ai.mode = mode;
        // 模型設定 open too: its path fields and 測試連線 ran past the edge.
        app.ai.show_settings = true;
        app.ai.prompt_api_url = "http://192.168.0.7:8888/v1".into();
        app.ai.draft_model.model_id = "qwen-image-2.1-uncensored".into();
        app.ai.draft_model.display_name = "Qwen-Image 2.1 Uncensored (INT8 ConvRot)".into();
        app.ai.draft_model.diffusion_model_path = "D:/photocraft ai/ai/models/qwen-image/diffusion.safetensors".into();
        app.ai.draft_model.lora_dir = "D:/photocraft ai/ai/loras".into();
        let h = harness(app, 1600.0, panel);
        let over = overflowing(&h);
        assert!(over.is_empty(), "{mode:?}: {over:#?}");
        if mode == AiMode::MultiImageEdit {
            // The path row is one row high: laid right to left, it once took the whole height left in the panel.
            let add = h.get_by_label("+ 加入").rect();
            let params = h.get_by_label_contains("尺寸與推論參數").rect();
            assert!(params.top() - add.bottom() < 40.0, "gap {} under the path row", params.top() - add.bottom());
        }
    }
}

/// The 開始生成 button stays on screen in a short group: it used to sit under every setting, out of view until the
/// panel was scrolled to its end.
#[test]
fn ai_panel_start_button_shows_without_scrolling() {
    let mut app = app();
    every_control(&mut app);
    let h = harness(app, 220.0, panel);
    let start = h.get_by_label("開始生成").rect();
    assert!(start.bottom() <= 220.0 && start.top() >= 0.0, "{start:?}");
}

/// 套用擴寫 and 還原原文 close the expansion and its "完成，可套用或還原" line with it.
#[test]
fn expansion_status_clears_with_the_preview() {
    for button in ["套用擴寫", "還原原文"] {
        let mut app = app();
        every_control(&mut app);
        app.ai.prompt = "原文".into();
        app.ai.original_prompt_backup = Some("原文".into());
        app.ai.expanded_prompt_preview = Some("擴寫".into());
        app.ai.prompt_status = Some("提示詞擴寫完成，可套用或還原".into());
        let mut h = harness(app, 1400.0, panel);
        h.get_by_label(button).click();
        h.run_steps(2);
        assert!(h.state().ai.expanded_prompt_preview.is_none(), "{button}");
        assert!(h.state().ai.prompt_status.is_none(), "{button}");
    }
}

/// Opening 圖片反推 checks the worker: 擷取文字 refused with "AI Worker 尚未就緒" until AI 繪圖 had been opened.
#[test]
fn reverse_panel_checks_the_worker() {
    let app = app();
    assert!(!app.ai.initialized);
    let h = harness(app, 700.0, reverse_panel);
    assert!(h.state().ai.initialized, "showing 圖片反推 starts the worker check");
}

/// 送至 AI 繪圖 in 圖片反推 brings AI 繪圖 forward with the prompt, as the same button in 內容 does.
#[test]
fn reverse_send_to_ai_opens_the_ai_panel() {
    let mut app = app();
    app.ai.initialized = true;
    app.ai.reverse_final_prompt = "藍色海報".into();
    assert!(!crate::panel_docking::is_front(&app, "ai"));
    let mut h = harness(app, 700.0, reverse_panel);
    h.get_by_label("送至 AI 繪圖").click();
    h.run_steps(2);
    assert_eq!(h.state().ai.prompt, "藍色海報");
    assert!(crate::panel_docking::is_front(h.state(), "ai"), "AI 繪圖 is the front tab");
}

/// A finished result scrolls into view with its 套用為新圖層 button: the status line under the start button asked to
/// preview and apply it, but both sat under every setting, out of view.
#[test]
fn a_finished_result_scrolls_into_view() {
    let mut app = app();
    every_control(&mut app);
    app.ai.previews = vec![super::PreviewTexture {
        item: crate::ai_client::AiOutputItem { path: "result.png".into(), width: 512, height: 512, seed: Some(1) },
        texture: None,
    }];
    app.ai.lifecycle = "preview".into();
    app.ai.reveal_preview = true;
    let mut h = harness(app, 260.0, panel);
    h.run_steps(4);
    let apply = h.get_by_label("套用為新圖層").rect();
    assert!(apply.top() >= 0.0 && apply.bottom() <= 260.0, "{apply:?}");
    assert!(!h.state().ai.reveal_preview, "it scrolls once");
}

/// The result's size line shows the seed as a number: it printed Rust's debug form, "Seed: Some(567060877)".
#[test]
fn the_seed_reads_as_a_number() {
    let mut app = app();
    every_control(&mut app);
    app.ai.previews = vec![super::PreviewTexture {
        item: crate::ai_client::AiOutputItem { path: "result.png".into(), width: 512, height: 512, seed: Some(567_060_877) },
        texture: None,
    }];
    app.ai.lifecycle = "preview".into();
    let h = harness(app, 1400.0, panel);
    assert!(h.query_by_label_contains("Some(").is_none(), "no debug text");
    assert!(h.query_by_label_contains("種子 567060877").is_some());
}

/// A task without step counts shows a spinner and its stage, not an empty progress bar.
#[test]
fn unknown_progress_shows_a_spinner() {
    let mut app = app();
    every_control(&mut app);
    app.ai.lifecycle = "loading".into();
    app.ai.last_task = Some(crate::ai_client::AiTaskResponse { status: "loading".into(), ..Default::default() });
    let h = harness(app, 400.0, panel);
    // A bar reports a value; the spinner (also a progress indicator) does not.
    let bars = h.query_all(egui_kittest::kittest::by().role(Role::ProgressIndicator).predicate(|n| n.numeric_value().is_some())).count();
    assert_eq!(bars, 0, "no empty bar for unknown progress");
    assert!(h.query_by_label_contains("處理中").is_some() || h.query_by_label_contains("…").is_some());
}

/// 擷取文字 with no worker answer yet checks the worker again, so the next click works once it is up, and says so.
#[test]
fn text_extract_without_a_worker_checks_again() {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", serde_json::json!({"width": 64, "height": 48})).unwrap();
    let mut app = PhotocraftApp::new(session, crate::Services::default());
    app.ai.worker_url = "http://127.0.0.1:9".into();
    app.ai.initialized = true;
    assert!(app.ai.health.is_none() && app.ai.rx.is_none());
    super::super::ai_text_extract::trigger(&mut app);
    assert!(app.ai.rx.is_some(), "a worker check is under way");
    let error = app.ai.text_extract.error.clone().unwrap_or_default();
    assert!(error.contains("已重新檢查"), "{error}");
    assert!(!app.ai.text_extract.running);
}

/// Every button's symbols draw in the interface font: the 多圖編輯 remove button was "✕", which it lacks, and showed an
/// empty box. (The test build has no CJK face, so only the characters before the CJK blocks are checked.)
#[test]
fn button_symbols_draw_in_the_interface_font() {
    let mut app = app();
    every_control(&mut app);
    app.ai.mode = AiMode::MultiImageEdit;
    for n in 0..2 {
        app.ai.multi_refs.push(super::MultiImageRef { path: format!("ref{n}.png"), label: "合成畫布".into(), role: String::new() });
    }
    let h = harness(app, 1400.0, panel);
    let ctx = h.ctx.clone();
    for node in h.query_all_by_role(Role::Button) {
        let label = format!("{node:?}");
        let Some(text) = label.split("label: \"").nth(1).and_then(|rest| rest.split('"').next()) else { continue };
        let symbols: String = text.chars().filter(|c| (*c as u32) < 0x2E80 && !c.is_whitespace()).collect();
        let drawn = ctx.fonts_mut(|fonts| fonts.has_glyphs(&egui::FontId::proportional(12.0), &symbols));
        assert!(drawn, "the button {text:?} has a symbol the interface font lacks");
    }
}
