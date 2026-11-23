//! Localhost HTTP client and config persistence for PhotoCraft AI Worker and the oMLX Prompt API
//! (Huihui Qwen3.6 VLM: prompt expansion + image reverse-prompting).
//!
//! Uses only `std::net::TcpStream` on native targets (no extra crate dependencies, no `unsafe`,
//! no panics) and provides clean `Unsupported` stubs on `wasm32`.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const DEFAULT_WORKER_URL: &str = "http://127.0.0.1:18188";
pub const DEFAULT_PROMPT_API_URL: &str = "http://192.168.0.7:8888/v1";
pub const DEFAULT_AI_ROOT: &str = r"D:\photocraft ai";
/// The single oMLX model used for both prompt expansion and image reverse-prompting.
pub const PROMPT_LLM_MODEL_ID: &str = "Huihui-Qwen3.6-35B-A3B-abliterated-mlx-4bit";

const PROMPT_SYSTEM_INSTRUCTION: &str = concat!(
    "你是一位專業的 AI 繪圖提示詞擴寫與優化助手。",
    "請將使用者的提示詞擴寫並優化為細節豐富、結構清晰的繁體中文（台灣慣用詞彙）繪圖提示詞（包含光影、構圖、材質紋理、鏡頭視角與氛圍）。",
    "嚴格規則：必須完全保留原本的主體、人物數量、構圖意圖、材質與任何禁止條件；禁止自行新增無關的主體或額外人物。",
    "請只輸出最終的繁體中文提示詞純文字，不要加任何解釋、標題或 Markdown 符號。"
);

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AiModelDefaults {
    #[serde(default = "default_dim")]
    pub width: u32,
    #[serde(default = "default_dim")]
    pub height: u32,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_guidance")]
    pub guidance: f32,
    #[serde(default = "default_sampler")]
    pub sampling_method: String,
    #[serde(default = "default_batch")]
    pub batch_count: u32,
}

fn default_dim() -> u32 {
    1024
}
fn default_steps() -> u32 {
    8
}
fn default_guidance() -> f32 {
    1.0
}
fn default_sampler() -> String {
    "euler".to_string()
}
fn default_batch() -> u32 {
    1
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AiModelCapabilities {
    #[serde(default)]
    pub modes: Vec<String>,
    #[serde(default)]
    pub supports_negative_prompt: bool,
    #[serde(default)]
    pub supports_guidance: bool,
    #[serde(default)]
    pub supports_steps: bool,
    #[serde(default)]
    pub supports_strength: bool,
    #[serde(default)]
    pub supports_seed: bool,
    #[serde(default)]
    pub supports_batch: bool,
    #[serde(default = "default_batch")]
    pub max_batch_count: u32,
    #[serde(default)]
    pub supports_loras: bool,
    #[serde(default)]
    pub supports_multi_lora: bool,
    #[serde(default = "default_w_min")]
    pub lora_weight_min: f32,
    #[serde(default = "default_w_max")]
    pub lora_weight_max: f32,
    #[serde(default)]
    pub supports_native_mask: bool,
    #[serde(default)]
    pub supports_composite_mask: bool,
    #[serde(default = "default_max_refs")]
    pub max_reference_images: usize,
    #[serde(default = "default_max_mp")]
    pub max_megapixels: f32,
    #[serde(default = "default_max_dim")]
    pub max_dimension: u32,
}

fn default_w_min() -> f32 {
    -2.0
}
fn default_w_max() -> f32 {
    2.0
}
fn default_max_refs() -> usize {
    4
}
fn default_max_mp() -> f32 {
    4.3
}
fn default_max_dim() -> u32 {
    2752
}

impl AiModelCapabilities {
    pub fn supports_mode(&self, mode: &str) -> bool {
        self.modes.iter().any(|m| m == mode)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AiModelEntry {
    pub model_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub model_family: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub quantization_format: String,
    #[serde(default)]
    pub model_root: String,
    #[serde(default)]
    pub sd_cli_path: String,
    #[serde(default)]
    pub diffusion_model_path: String,
    #[serde(default)]
    pub text_encoder_path: String,
    #[serde(default)]
    pub vae_path: String,
    #[serde(default)]
    pub lora_dir: String,
    #[serde(default)]
    pub llm_vision_in_text_encoder: bool,
    #[serde(default)]
    pub vram_strategy: String,
    #[serde(default)]
    pub defaults: AiModelDefaults,
    #[serde(default)]
    pub capabilities: AiModelCapabilities,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub ready: bool,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AiLoraEntry {
    pub lora_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub size_mb: f32,
    #[serde(default)]
    pub compatible: bool,
    #[serde(default)]
    pub compatibility_status: String,
    #[serde(default)]
    pub compatibility_reason: String,
    #[serde(default = "default_w_min")]
    pub weight_min: f32,
    #[serde(default = "default_w_max")]
    pub weight_max: f32,
    #[serde(default)]
    pub trigger_word: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct AiGpuInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub memory_total_mb: Option<u32>,
    #[serde(default)]
    pub memory_used_mb: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct AiHealthResponse {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub active_model_id: String,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub gpu: AiGpuInfo,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct AiProgress {
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub current: Option<u32>,
    #[serde(default)]
    pub total: Option<u32>,
    #[serde(default)]
    pub scheduled_steps: Option<u32>,
    #[serde(default)]
    pub effective_steps: Option<u32>,
    #[serde(default)]
    pub percent: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct AiOutputItem {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub seed: Option<i64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct AiWorkerError {
    #[serde(default)]
    pub code: String,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub recovery_hint: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct AiTaskResponse {
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub progress: AiProgress,
    #[serde(default)]
    pub outputs: Vec<AiOutputItem>,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default)]
    pub error: Option<AiWorkerError>,
}

#[derive(Clone, Debug)]
pub struct PromptExpandResult {
    pub model_id: String,
    pub expanded_prompt: String,
}

#[derive(Clone, Debug)]
pub struct ReversePromptResult {
    pub model_id: String,
    pub final_prompt: String,
}

pub fn ai_root_dir() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(v) = std::env::var("PHOTOCRAFT_AI_ROOT")
            && !v.trim().is_empty()
        {
            return v;
        }
    }
    DEFAULT_AI_ROOT.to_string()
}

pub fn default_worker_url() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(v) = std::env::var("PHOTOCRAFT_AI_WORKER_URL")
            && !v.trim().is_empty()
        {
            return v;
        }
    }
    DEFAULT_WORKER_URL.to_string()
}

pub fn worker_health(worker_url: &str) -> Result<AiHealthResponse, String> {
    let (_, val) = http_json("GET", &format!("{}/health", worker_url.trim_end_matches('/')), None, 15)?;
    serde_json::from_value(val).map_err(|e| format!("invalid /health payload: {e}"))
}

pub fn list_models(worker_url: &str) -> Result<(String, Vec<AiModelEntry>), String> {
    let (_, val) = http_json("GET", &format!("{}/models", worker_url.trim_end_matches('/')), None, 15)?;
    let active = val.get("active_model_id").and_then(Value::as_str).unwrap_or("").to_string();
    let models_val = val.get("models").cloned().unwrap_or_else(|| json!([]));
    let models: Vec<AiModelEntry> = serde_json::from_value(models_val).map_err(|e| format!("invalid /models payload: {e}"))?;
    Ok((active, models))
}

pub fn switch_model(worker_url: &str, model_id: &str) -> Result<(), String> {
    let (status, val) = http_json(
        "POST",
        &format!("{}/models/switch", worker_url.trim_end_matches('/')),
        Some(&json!({"model_id": model_id})),
        10,
    )?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    Ok(())
}

pub fn reload_models(worker_url: &str) -> Result<(), String> {
    let (status, val) = http_json("POST", &format!("{}/models/reload", worker_url.trim_end_matches('/')), Some(&json!({})), 5)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    Ok(())
}

pub fn list_loras(worker_url: &str, model_id: &str) -> Result<Vec<AiLoraEntry>, String> {
    let url = format!("{}/loras?model_id={}", worker_url.trim_end_matches('/'), url_encode(model_id));
    let (status, val) = http_json("GET", &url, None, 10)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    let loras_val = val.get("loras").cloned().unwrap_or_else(|| json!([]));
    serde_json::from_value(loras_val).map_err(|e| format!("invalid /loras payload: {e}"))
}

/// An AI super-resolution model the worker offers (`/upscalers`), grouped by what it suits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AiUpscalerEntry {
    pub upscaler_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub category: String,
    /// 首選 or 備選 within its category.
    #[serde(default)]
    pub tier: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub ready: bool,
}

pub fn list_upscalers(worker_url: &str) -> Result<Vec<AiUpscalerEntry>, String> {
    let (status, val) = http_json("GET", &format!("{}/upscalers", worker_url.trim_end_matches('/')), None, 15)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    let list = val.get("upscalers").cloned().unwrap_or_else(|| json!([]));
    serde_json::from_value(list).map_err(|e| format!("invalid /upscalers payload: {e}"))
}

/// Loads registered AI upscalers directly from `ai/config/models.json` so Image Size can show
/// all installed models immediately even before the local worker responds.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_upscalers_from_config() -> Vec<AiUpscalerEntry> {
    let cfg_path = std::path::PathBuf::from(ai_root_dir()).join("ai").join("config").join("models.json");
    let Ok(raw) = std::fs::read_to_string(cfg_path) else {
        return Vec::new();
    };
    let Ok(doc) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    let Some(arr) = doc.get("upscalers").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let mut entry: AiUpscalerEntry = serde_json::from_value(item.clone()).ok()?;
            let model_ok = item.get("model_path").and_then(Value::as_str).is_some_and(|p| std::path::Path::new(p).is_file());
            let vae_ok = match item.get("vae_path").and_then(Value::as_str) {
                Some(p) if !p.is_empty() => std::path::Path::new(p).is_file(),
                _ => true,
            };
            entry.ready = model_ok && vae_ok;
            Some(entry)
        })
        .collect()
}

#[cfg(target_arch = "wasm32")]
pub fn load_upscalers_from_config() -> Vec<AiUpscalerEntry> {
    Vec::new()
}

/// Queues an AI super-resolution of `input_path` to exactly `width` x `height`; poll it with [`poll_task`].
pub fn submit_upscale(worker_url: &str, upscaler_id: &str, input_path: &str, width: u32, height: u32, output_dir: &str) -> Result<AiTaskResponse, String> {
    let body = json!({"upscaler_id": upscaler_id, "input_path": input_path, "width": width, "height": height, "output_dir": output_dir});
    let (status, val) = http_json("POST", &format!("{}/upscale", worker_url.trim_end_matches('/')), Some(&body), 15)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    serde_json::from_value(val).map_err(|e| format!("invalid /upscale payload: {e}"))
}

/// Text extraction: the worker reads the text lines of `image_path` (inside `region`, doc px, when
/// given) and measures each line's font, colour, size and tracking. `families` limits the font
/// match to faces PhotoCraft can set. Synchronous on the worker; the first call also loads the OCR
/// models and indexes the installed fonts, so the timeout is long.
pub fn extract_text(worker_url: &str, image_path: &str, region: Option<[i32; 4]>, families: &[String]) -> Result<Value, String> {
    let mut body = json!({"image_path": image_path, "allowed_families": families});
    if let Some(r) = region {
        body["region"] = json!(r);
    }
    let (status, val) = http_json("POST", &format!("{}/extract_text", worker_url.trim_end_matches('/')), Some(&body), 600)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    Ok(val)
}

pub fn submit_generate(worker_url: &str, payload: &Value) -> Result<AiTaskResponse, String> {
    let (status, val) = http_json("POST", &format!("{}/generate", worker_url.trim_end_matches('/')), Some(payload), 15)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    serde_json::from_value(val).map_err(|e| format!("invalid /generate payload: {e}"))
}

pub fn poll_task(worker_url: &str, task_id: &str) -> Result<AiTaskResponse, String> {
    let url = format!("{}/tasks/{}", worker_url.trim_end_matches('/'), url_encode(task_id));
    let (status, val) = http_json("GET", &url, None, 15)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    serde_json::from_value(val).map_err(|e| format!("invalid /tasks payload: {e}"))
}

pub fn cancel_task(worker_url: &str, task_id: &str) -> Result<AiTaskResponse, String> {
    let url = format!("{}/tasks/{}/cancel", worker_url.trim_end_matches('/'), url_encode(task_id));
    let (status, val) = http_json("POST", &url, Some(&json!({})), 15)?;
    if status >= 400 {
        return Err(extract_error(&val, status));
    }
    serde_json::from_value(val).map_err(|e| format!("invalid /cancel payload: {e}"))
}

pub fn test_prompt_api(base_url: &str) -> Result<Vec<String>, String> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let (status, val) = http_json("GET", &url, None, 5)?;
    if status >= 400 {
        return Err(format!("Prompt API HTTP {status}: {val}"));
    }
    let ids: Vec<String> = val
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.get("id").and_then(Value::as_str).map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();
    if ids.is_empty() {
        return Err(format!("No models returned by {url}"));
    }
    Ok(ids)
}

pub fn expand_prompt(base_url: &str, prompt: &str, preferred_model: Option<&str>) -> Result<PromptExpandResult, String> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return Err("Prompt is empty".to_string());
    }
    let models = test_prompt_api(base_url)?;
    let chosen = preferred_model
        .and_then(|pref| models.iter().find(|m| m.as_str() == pref).cloned())
        .or_else(|| models.iter().find(|m| m.as_str() == PROMPT_LLM_MODEL_ID).cloned())
        .ok_or_else(|| format!("伺服器未找到 {PROMPT_LLM_MODEL_ID} 模型"))?;

    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": chosen,
        "messages": [
            {"role": "system", "content": PROMPT_SYSTEM_INSTRUCTION},
            {"role": "user", "content": trimmed}
        ],
        "temperature": 0.4,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, val) = http_json("POST", &url, Some(&body), 45)?;
    if status >= 400 {
        return Err(format!("Prompt API HTTP {status}: {val}"));
    }
    let content = extract_chat_text(&val)
        .ok_or_else(|| "Prompt API returned empty content".to_string())?;
    Ok(PromptExpandResult { model_id: chosen, expanded_prompt: content })
}

fn extract_chat_text(val: &Value) -> Option<String> {
    let msg = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))?;
    msg.get("content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            msg.get("reasoning_content")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_image_data_url(image_path: &str) -> Result<String, String> {
    use base64::Engine as _;
    let bytes = std::fs::read(image_path).map_err(|e| format!("讀取反推圖片失敗 `{image_path}`: {e}"))?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(format!("data:image/png;base64,{b64}"))
}

#[cfg(target_arch = "wasm32")]
fn read_image_data_url(_image_path: &str) -> Result<String, String> {
    Err("local image reverse-prompting requires the desktop app".to_string())
}

fn validate_vision_status(status: &Value, model_id: &str) -> Result<(), String> {
    let model = status.get("models").and_then(Value::as_array)
        .and_then(|models| models.iter().find(|model| model.get("id").and_then(Value::as_str) == Some(model_id)))
        .ok_or_else(|| format!("無法確認模型 `{model_id}` 的視覺能力，已停止反推"))?;
    let engine = model.get("engine_type").and_then(Value::as_str).unwrap_or("unknown");
    let kind = model.get("model_type").and_then(Value::as_str).unwrap_or("unknown");
    if engine != "vlm" || kind != "vlm" {
        return Err(format!("模型 `{model_id}` 目前使用 `{kind}/{engine}`，未啟用視覺引擎；已停止反推，請在 oMLX 設為 VLM 並重新載入"));
    }
    Ok(())
}

fn ensure_vision_model(base_url: &str, model_id: &str) -> Result<(), String> {
    let url = format!("{}/models/status", base_url.trim_end_matches('/'));
    let (code, status) = http_json("GET", &url, None, 5)?;
    if code >= 400 {
        return Err(format!("無法驗證模型視覺引擎（HTTP {code}），已停止反推"));
    }
    validate_vision_status(&status, model_id)
}

fn call_vision_chat(base_url: &str, model_id: &str, data_url: &str, text_prompt: &str, max_tokens: u32) -> Result<String, String> {
    ensure_vision_model(base_url, model_id)?;
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_prompt},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, val) = http_json("POST", &url, Some(&body), 120)?;
    if status >= 400 {
        return Err(format!("Vision API HTTP {status}: {val}"));
    }
    ensure_vision_model(base_url, model_id)?;
    extract_chat_text(&val)
        .ok_or_else(|| format!("模型 `{model_id}` 回傳空白內容"))
}

fn call_text_chat(base_url: &str, model_id: &str, system_prompt: &str, user_prompt: &str, max_tokens: u32) -> Result<String, String> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.25,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, val) = http_json("POST", &url, Some(&body), 120)?;
    if status >= 400 {
        return Err(format!("Text API HTTP {status}: {val}"));
    }
    extract_chat_text(&val)
        .ok_or_else(|| format!("模型 `{model_id}` 回傳空白內容"))
}

fn find_model<'a>(models: &'a [String], exact: &str, substring_lower: &str) -> Option<&'a String> {
    models
        .iter()
        .find(|m| m.as_str() == exact)
        .or_else(|| models.iter().find(|m| m.to_ascii_lowercase().contains(substring_lower)))
}

/// Reverse-prompting: the Huihui Qwen3.6 VLM inspects the cropped selection image directly and
/// writes the final prompt in one pass. `call_vision_chat` refuses unless oMLX reports the model
/// as a VLM engine.
pub fn reverse_prompt(base_url: &str, image_path: &str) -> Result<ReversePromptResult, String> {
    let models = test_prompt_api(base_url)?;
    let chosen = models
        .iter()
        .find(|model| model.as_str() == PROMPT_LLM_MODEL_ID)
        .cloned()
        .ok_or_else(|| format!("伺服器未找到 {PROMPT_LLM_MODEL_ID} 模型"))?;
    let data_url = read_image_data_url(image_path)?;
    let prompt = "請仔細觀察這張圖片，完全依據畫面中真實可見的像素內容，撰寫一段完整、精確的繁體中文（台灣慣用詞彙）AI 繪圖反推提示詞，涵蓋：\
                  1. 畫面主體與所有具體物體（包含器物、形狀、數量與擺放方式）\
                  2. 人物或肢體部位、手勢、姿態與動作\
                  3. 材質與表面肌理（如金屬光澤、浮雕、珍珠、織物、肌膚等）\
                  4. 配飾、寶石、顏色分佈與光影反射\
                  5. 構圖視角與背景細節。\
                  嚴禁編造畫面中不存在的人物、臉孔、服裝、物件或背景。只輸出提示詞純文字，不要前言、標題、編號或 Markdown。";
    let final_prompt = call_vision_chat(base_url, &chosen, &data_url, prompt, 1024)?;
    Ok(ReversePromptResult { model_id: chosen, final_prompt })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_local_worker() -> Result<(), String> {
    let root = std::path::PathBuf::from(ai_root_dir());
    let python = root.join("runtime").join("venv").join("Scripts").join("python.exe");
    let server = root.join("ai").join("worker").join("server.py");
    let config = root.join("ai").join("config").join("models.json");
    if !python.is_file() {
        return Err(format!("Python venv not found: {}", python.display()));
    }
    if !server.is_file() {
        return Err(format!("Worker server script not found: {}", server.display()));
    }
    std::process::Command::new(&python)
        .arg(&server)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg("18188")
        .arg("--config")
        .arg(&config)
        .env("PHOTOCRAFT_AI_ROOT", &root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("failed to launch worker: {e}"))
}

#[cfg(target_arch = "wasm32")]
pub fn spawn_local_worker() -> Result<(), String> {
    Err("local AI worker requires the desktop app".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn save_model_config_entry(entry: &AiModelEntry, prompt_api_url: &str) -> Result<(), String> {
    let root = std::path::PathBuf::from(ai_root_dir());
    let cfg_path = root.join("ai").join("config").join("models.json");
    let raw = std::fs::read_to_string(&cfg_path).map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let mut doc: Value = serde_json::from_str(&raw).map_err(|e| format!("parse models.json: {e}"))?;

    if let Some(pa) = doc.get_mut("prompt_api").and_then(Value::as_object_mut) {
        pa.insert("base_url".to_string(), Value::String(prompt_api_url.to_string()));
    }
    let entry_val = serde_json::to_value(entry).map_err(|e| format!("serialize model: {e}"))?;
    if let Some(arr) = doc.get_mut("models").and_then(Value::as_array_mut) {
        if let Some(slot) = arr.iter_mut().find(|m| m.get("model_id").and_then(Value::as_str) == Some(entry.model_id.as_str())) {
            *slot = entry_val;
        } else {
            arr.push(entry_val);
        }
    }
    let serialized = serde_json::to_string_pretty(&doc).map_err(|e| format!("format json: {e}"))?;
    let tmp = cfg_path.with_extension("json.tmp");
    std::fs::write(&tmp, serialized.as_bytes()).map_err(|e| format!("write tmp config: {e}"))?;
    std::fs::rename(&tmp, &cfg_path).map_err(|e| format!("atomic replace config: {e}"))?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub fn save_model_config_entry(_entry: &AiModelEntry, _prompt_api_url: &str) -> Result<(), String> {
    Err("saving local AI config requires the desktop app".to_string())
}

fn extract_error(val: &Value, status: u16) -> String {
    if let Some(err) = val.get("error") {
        let code = err.get("code").and_then(Value::as_str).unwrap_or("ERROR");
        let msg = err.get("message").and_then(Value::as_str).unwrap_or("request failed");
        let hint = err.get("recovery_hint").and_then(Value::as_str).unwrap_or("");
        if hint.is_empty() {
            return format!("[{code}] {msg}");
        }
        return format!("[{code}] {msg} ({hint})");
    }
    format!("HTTP {status}")
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn http_json(method: &str, url: &str, body: Option<&Value>, timeout_secs: u64) -> Result<(u16, Value), String> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let stripped = url.strip_prefix("http://").ok_or_else(|| format!("only http:// loopback URLs are supported: {url}"))?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|_| format!("invalid port in {url}"))?),
        None => (host_port, 80),
    };
    let ip: std::net::Ipv4Addr = if host == "localhost" {
        std::net::Ipv4Addr::LOCALHOST
    } else {
        host.parse::<std::net::Ipv4Addr>()
            .map_err(|_| format!("only loopback or private LAN IPv4 addresses are allowed: `{host}`"))?
    };
    if !(ip.is_loopback() || ip.is_private()) {
        return Err(format!("refusing non-local host `{host}`"));
    }

    let addr = std::net::SocketAddr::from((ip, port));
    let timeout = Duration::from_secs(timeout_secs.max(1));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(|e| format!("cannot connect to {host}:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let body_bytes = match body {
        Some(v) => serde_json::to_vec(v).map_err(|e| format!("encode json: {e}"))?,
        None => Vec::new(),
    };
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\n"
    );
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");

    stream.write_all(req.as_bytes()).map_err(|e| format!("write headers: {e}"))?;
    if !body_bytes.is_empty() {
        stream.write_all(&body_bytes).map_err(|e| format!("write body: {e}"))?;
    }

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| format!("read response: {e}"))?;
    parse_http_response(&raw)
}

#[cfg(target_arch = "wasm32")]
fn http_json(_method: &str, _url: &str, _body: Option<&Value>, _timeout_secs: u64) -> Result<(u16, Value), String> {
    Err("local AI HTTP client requires the desktop app".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_response(raw: &[u8]) -> Result<(u16, Value), String> {
    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| "malformed HTTP response".to_string())?;
    let header_str = std::str::from_utf8(&raw[..sep]).map_err(|e| format!("invalid UTF-8 headers: {e}"))?;
    let status_line = header_str.lines().next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid HTTP status line: {status_line}"))?;
    let is_chunked = header_str
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body_slice = raw.get(sep + 4..).unwrap_or(&[]);
    let decoded = if is_chunked { decode_chunked(body_slice)? } else { body_slice.to_vec() };
    let val: Value = serde_json::from_slice(&decoded).unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&decoded)}));
    Ok((status, val))
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else { break };
        let size_str = std::str::from_utf8(&data[..crlf]).unwrap_or("").split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_str, 16).map_err(|_| format!("invalid chunk size: `{size_str}`"))?;
        data = data.get(crlf + 2..).unwrap_or(&[]);
        if size == 0 {
            break;
        }
        let chunk = data.get(..size).ok_or_else(|| "truncated chunked body".to_string())?;
        out.extend_from_slice(chunk);
        data = data.get(size + 2..).unwrap_or(&[]);
    }
    Ok(out)
}

#[cfg(test)]
mod vision_status_tests {
    use super::*;

    #[test]
    fn rejects_text_engine_even_when_model_name_is_visual() {
        let status = json!({"models":[{"id":"joycaption", "model_type":"llm", "engine_type":"batched"}]});
        assert!(validate_vision_status(&status, "joycaption").unwrap_err().contains("llm/batched"));
    }

    #[test]
    fn accepts_visual_engine() {
        let status = json!({"models":[{"id":"joycaption", "model_type":"vlm", "engine_type":"vlm"}]});
        assert!(validate_vision_status(&status, "joycaption").is_ok());
    }

    #[test]
    fn rejects_missing_or_incomplete_capabilities() {
        assert!(validate_vision_status(&json!({"models":[]}), "joycaption").is_err());
        assert!(validate_vision_status(&json!({"models":[{"id":"joycaption","model_type":"vlm"}]}), "joycaption").is_err());
    }
}
