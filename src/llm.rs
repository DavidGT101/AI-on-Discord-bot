use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Cursor;
use std::sync::{OnceLock, RwLock};
use std::time::Duration;
use tracing::{info, warn};

use crate::config::{AppConfig, persist_env_var};

pub const GEMMA_ROUTER_SYSTEM_PROMPT: &str = "\
You are an expert AI model routing engine. Your job is to analyze the user's prompt and decide whether to route it to Gemini 3.5 Flash-Lite or Gemini Helium.\n\n\
Routing Criteria:\n\
- Choose FLASH-LITE for casual chat, greetings, simple factual lookups, short summaries, basic translations, or everyday conversational replies.\n\
- Choose HELIUM for complex coding, debugging, architecture design, multi-step mathematics, deep analytical reasoning, or when the user asks to think deeply / upgrade.\n\n\
Respond concisely with:\n\
DECISION: FLASH-LITE or HELIUM\n\
REASON: <one short sentence>";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ImagePayload {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub filename: String,
    pub converted: bool,
}

impl ImagePayload {
    pub fn to_base64(&self) -> String {
        B64.encode(&self.bytes)
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct LlmResponse {
    pub content: String,
    pub provider: String,
    pub model: String,
    pub was_fallback: bool,
    pub fallback_reason: Option<String>,
    pub is_upgraded: bool,
    pub upgrade_reason: Option<String>,
    pub thought: Option<String>,
    pub router_thought: Option<String>,
}

pub struct LlmManager {
    pub http: Client,
    pub mode: RwLock<String>,
    pub gemini_routing_mode: RwLock<String>,
    pub gemini_thinking: RwLock<bool>,
}

impl LlmManager {
    pub fn new(cfg: &AppConfig) -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .expect("Failed to build reqwest client");
        Self {
            http,
            mode: RwLock::new(cfg.default_mode.clone()),
            gemini_routing_mode: RwLock::new(cfg.gemini_routing_mode.clone()),
            gemini_thinking: RwLock::new(cfg.gemini_thinking),
        }
    }

    pub fn get_mode(&self) -> String {
        self.mode.read().map(|g| g.clone()).unwrap_or_else(|_| "gemini".to_string())
    }

    pub fn set_mode(&self, mode: &str) -> Result<String, String> {
        let norm = mode.trim().to_ascii_lowercase();
        if !matches!(norm.as_str(), "auto" | "lm_studio" | "gemini") {
            return Err("Invalid mode. Must be 'auto', 'lm_studio', or 'gemini'.".to_string());
        }
        if let Ok(mut g) = self.mode.write() {
            *g = norm.clone();
        }
        let _ = persist_env_var("DEFAULT_MODE", &norm);
        Ok(norm)
    }

    pub fn get_gemini_routing_mode(&self) -> String {
        self.gemini_routing_mode
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "auto".to_string())
    }

    pub fn set_gemini_routing_mode(&self, mode: &str) -> Result<String, String> {
        let norm = mode.trim().to_ascii_lowercase();
        if !matches!(norm.as_str(), "auto" | "flash_lite" | "flash") {
            return Err("Invalid Gemini routing mode. Must be 'auto', 'flash_lite', or 'flash'.".to_string());
        }
        if let Ok(mut g) = self.gemini_routing_mode.write() {
            *g = norm.clone();
        }
        let _ = persist_env_var("GEMINI_ROUTING_MODE", &norm);
        Ok(norm)
    }

    pub fn get_gemini_thinking(&self) -> bool {
        self.gemini_thinking.read().map(|g| *g).unwrap_or(true)
    }

    pub fn set_gemini_thinking(&self, enabled: bool) -> bool {
        if let Ok(mut g) = self.gemini_thinking.write() {
            *g = enabled;
        }
        let _ = persist_env_var("GEMINI_THINKING", if enabled { "true" } else { "false" });
        enabled
    }

    pub async fn check_lm_studio_health(&self, cfg: &AppConfig) -> (bool, String, Option<String>) {
        let url = format!("{}/models", cfg.lm_studio_base_url.trim_end_matches('/'));
        let mut req = self.http.get(&url).timeout(Duration::from_secs(3));
        if !cfg.lm_studio_api_key.is_empty() {
            req = req.bearer_auth(&cfg.lm_studio_api_key);
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.as_u16() == 401 {
                    return (false, "Auth Required (401)".to_string(), Some("Invalid LM_STUDIO_API_KEY".to_string()));
                }
                if !status.is_success() {
                    return (false, format!("HTTP {}", status.as_u16()), Some(format!("LM Studio returned {status}")));
                }
                if let Ok(val) = resp.json::<Value>().await {
                    let models: Vec<String> = val
                        .get("data")
                        .and_then(|d| d.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|m| m.get("id").and_then(|id| id.as_str()).map(|s| s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let info = if models.is_empty() {
                        "Online (no models loaded)".to_string()
                    } else {
                        models.join(", ")
                    };
                    (true, info, None)
                } else {
                    (true, "Online".to_string(), None)
                }
            }
            Err(e) => (false, "Offline".to_string(), Some(format!("Connection failed: {e}"))),
        }
    }

    pub async fn check_gemini_health(&self, cfg: &AppConfig) -> (bool, String, String) {
        if !cfg.gemini_configured() {
            return (false, "Not Configured".to_string(), "Set GEMINI_API_KEY in .env".to_string());
        }
        (
            true,
            format!("{} / {}", cfg.gemini_flash_lite_model, cfg.gemini_flash_model),
            "API key configured".to_string(),
        )
    }

    fn normalize_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
        let mut out: Vec<ChatMessage> = Vec::new();
        for m in messages {
            let role = if m.role == "assistant" { "assistant" } else { "user" };
            let content = m.content.trim();
            if content.is_empty() {
                continue;
            }
            if let Some(last) = out.last_mut()
                && last.role == role {
                    last.content.push_str("\n\n");
                    last.content.push_str(content);
                    continue;
                }
            out.push(ChatMessage {
                role: role.to_string(),
                content: content.to_string(),
            });
        }
        out
    }

    fn extract_thought(raw: &str, reasoning_content: Option<&str>) -> (String, Option<String>) {
        static TAG_REGEXES: OnceLock<[(Regex, Regex, &str); 2]> = OnceLock::new();
        let regexes = TAG_REGEXES.get_or_init(|| {
            [
                (
                    Regex::new(r"(?is)<thought>(.*?)</thought>").unwrap(),
                    Regex::new(r"(?i)</thought>").unwrap(),
                    "<thought>",
                ),
                (
                    Regex::new(r"(?is)<think>(.*?)</think>").unwrap(),
                    Regex::new(r"(?i)</think>").unwrap(),
                    "<think>",
                ),
            ]
        });

        let mut thought = reasoning_content
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_default();
        let mut visible = raw.to_string();

        for (re_pair, re_close, open_tag) in regexes {
            if let Some(c) = re_pair.captures(&visible) {
                if thought.is_empty() {
                    thought = c[1].trim().to_string();
                }
                visible = re_pair.replace_all(&visible, "").trim().to_string();
            } else if let Some(m) = re_close.find(&visible) {
                let before = &visible[..m.start()];
                if !before.to_ascii_lowercase().contains(open_tag) {
                    if thought.is_empty() {
                        thought = before.trim().to_string();
                    }
                    visible = visible[m.end()..].trim().to_string();
                }
            }
        }
        let thought_opt = if thought.is_empty() { None } else { Some(thought) };
        (visible, thought_opt)
    }

    fn heuristic_routing(cfg: &AppConfig, clean_prompt: &str) -> (String, bool, String, Option<String>) {
        static RE_UPGRADE: OnceLock<Regex> = OnceLock::new();
        let re = RE_UPGRADE.get_or_init(|| {
            Regex::new(r"(?i)\b(?:upgrade|helium|gemini[\s-]*(?:helium|4)|deep think|think deeply|advanced reasoning|be thorough|debug|refactor|architecture|algorithm|proof)\b").unwrap()
        });
        if re.is_match(clean_prompt) || clean_prompt.contains("```") || clean_prompt.len() > 450 {
            return (
                cfg.gemini_flash_model.clone(),
                true,
                "Heuristic router: complex/technical prompt".to_string(),
                None,
            );
        }
        (
            cfg.gemini_flash_lite_model.clone(),
            false,
            "Heuristic router: standard conversational prompt".to_string(),
            None,
        )
    }

    pub async fn evaluate_gemini_routing(
        &self,
        cfg: &AppConfig,
        messages: &[ChatMessage],
        skip_lm_router: bool,
    ) -> (String, bool, String, Option<String>) {
        let routing_mode = self.get_gemini_routing_mode();
        if routing_mode == "flash" {
            return (cfg.gemini_flash_model.clone(), true, "Locked to Helium".to_string(), None);
        }
        if routing_mode == "flash_lite" {
            return (cfg.gemini_flash_lite_model.clone(), false, "Locked to 3.5 Flash-Lite".to_string(), None);
        }

        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .unwrap_or("");
        static RE_PREFIX: OnceLock<Regex> = OnceLock::new();
        let re_pref = RE_PREFIX.get_or_init(|| Regex::new(r"^\[.*?\(ID:\s*\d+\)\]:\s*").unwrap());
        let clean_prompt = re_pref.replace(last_user, "").trim().to_string();

        if skip_lm_router || cfg.lm_studio_model.to_ascii_lowercase().contains("embed") {
            return Self::heuristic_routing(cfg, &clean_prompt);
        }

        let active_model = cfg.lm_studio_model.clone();
        let router_label = if active_model.to_ascii_lowercase().contains("gemma-4-12b") {
            "Gemma 4 12B".to_string()
        } else {
            active_model.clone()
        };
        info!("🧠 Asking {router_label} ({active_model}) to decide Gemini routing (thinking enabled, limit=1024)...");

        let url = format!("{}/chat/completions", cfg.lm_studio_base_url.trim_end_matches('/'));
        let body = json!({
            "model": active_model,
            "messages": [
                {"role": "system", "content": GEMMA_ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": format!("User prompt to evaluate:\n\"\"\"{clean_prompt}\"\"\"")}
            ],
            "max_tokens": 1024,
            "temperature": 0.1,
            "thinking": {"type": "enabled", "budget_tokens": 1024}
        });

        let mut req = self.http.post(&url).json(&body).timeout(Duration::from_secs(15));
        if !cfg.lm_studio_api_key.is_empty() {
            req = req.bearer_auth(&cfg.lm_studio_api_key);
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(val) = resp.json::<Value>().await {
                    let msg = &val["choices"][0]["message"];
                    let raw = msg["content"].as_str().unwrap_or("");
                    let rc = msg["reasoning_content"].as_str();
                    let (visible, thought) = Self::extract_thought(raw, rc);

                    static RE_DEC: OnceLock<Regex> = OnceLock::new();
                    static RE_REASON: OnceLock<Regex> = OnceLock::new();
                    let re_dec = RE_DEC.get_or_init(|| {
                        Regex::new(r"(?i)DECISION:\s*(?:GEMINI\s*)?(?:3\.5\s*|4\s*)?(FLASH[\s_-]*LITE|3\.5[\s_-]*FLASH[\s_-]*LITE|HELIUM|FLASH)\b").unwrap()
                    });
                    let re_reason = RE_REASON.get_or_init(|| Regex::new(r"(?i)REASON:\s*(.+)").unwrap());

                    let is_helium = re_dec
                        .captures(&visible)
                        .map(|c| {
                            let tok = c[1].to_ascii_uppercase();
                            !(tok.contains("LITE") || tok.contains("3.5"))
                        })
                        .unwrap_or(false);

                    let reason = re_reason
                        .captures(&visible)
                        .map(|c| c[1].trim().to_string())
                        .unwrap_or_else(|| format!("Evaluated by {router_label}"));

                    if is_helium {
                        info!("🧠 {router_label} routed to HELIUM: {reason}");
                        return (cfg.gemini_flash_model.clone(), true, format!("{router_label}: {reason}"), thought);
                    } else {
                        info!("🧠 {router_label} routed to 3.5 FLASH-LITE: {reason}");
                        return (cfg.gemini_flash_lite_model.clone(), false, format!("{router_label}: {reason}"), thought);
                    }
                }
            }
            Ok(resp) => warn!("Local router returned HTTP {}; falling back to heuristics.", resp.status()),
            Err(e) => warn!("Local router unavailable ({e}); falling back to heuristics."),
        }

        Self::heuristic_routing(cfg, &clean_prompt)
    }

    pub async fn generate_lm_studio(
        &self,
        cfg: &AppConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        images: &[ImagePayload],
    ) -> Result<LlmResponse, String> {
        let norm = Self::normalize_messages(messages);
        let mut api_messages: Vec<Value> = vec![json!({"role": "system", "content": system_prompt})];

        let last_idx = norm.len().saturating_sub(1);
        for (i, m) in norm.iter().enumerate() {
            if i == last_idx && m.role == "user" && !images.is_empty() {
                let mut parts: Vec<Value> = vec![json!({"type": "text", "text": m.content})];
                for img in images {
                    let data_uri = format!("data:{};base64,{}", img.mime_type, img.to_base64());
                    parts.push(json!({"type": "image_url", "image_url": {"url": data_uri}}));
                }
                api_messages.push(json!({"role": "user", "content": parts}));
            } else {
                api_messages.push(json!({"role": m.role, "content": m.content}));
            }
        }

        let url = format!("{}/chat/completions", cfg.lm_studio_base_url.trim_end_matches('/'));
        let body = json!({
            "model": cfg.lm_studio_model,
            "messages": api_messages,
            "max_tokens": cfg.lm_studio_max_tokens,
            "temperature": 0.7
        });

        let mut req = self
            .http
            .post(&url)
            .json(&body)
            .timeout(Duration::from_secs_f64(cfg.lm_studio_timeout.max(10.0)));
        if !cfg.lm_studio_api_key.is_empty() {
            req = req.bearer_auth(&cfg.lm_studio_api_key);
        }

        let resp = req.send().await.map_err(|e| format!("LM Studio request failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let err_txt = resp.text().await.unwrap_or_default();
            return Err(format!(
                "LM Studio HTTP {status}: {}",
                &err_txt[..err_txt.floor_char_boundary(200)]
            ));
        }

        let val: Value = resp.json().await.map_err(|e| format!("Invalid LM Studio JSON: {e}"))?;
        let msg = &val["choices"][0]["message"];
        let raw = msg["content"].as_str().unwrap_or("");
        let rc = msg["reasoning_content"].as_str();
        let (visible, thought) = Self::extract_thought(raw, rc);

        Ok(LlmResponse {
            content: if visible.is_empty() { raw.to_string() } else { visible },
            provider: "LM Studio (Local)".to_string(),
            model: cfg.lm_studio_model.clone(),
            was_fallback: false,
            fallback_reason: None,
            is_upgraded: false,
            upgrade_reason: None,
            thought,
            router_thought: None,
        })
    }

    pub async fn generate_gemini(
        &self,
        cfg: &AppConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        images: &[ImagePayload],
        skip_lm_router: bool,
    ) -> Result<LlmResponse, String> {
        if !cfg.gemini_configured() {
            return Err("Gemini API key is not configured in .env".to_string());
        }

        let (target_model, is_upgraded, upgrade_reason, router_thought) =
            self.evaluate_gemini_routing(cfg, messages, skip_lm_router).await;
        let thinking_enabled = self.get_gemini_thinking();

        let norm = Self::normalize_messages(messages);
        let mut contents: Vec<Value> = Vec::new();
        let last_idx = norm.len().saturating_sub(1);
        for (i, m) in norm.iter().enumerate() {
            let gem_role = if m.role == "assistant" { "model" } else { "user" };
            let mut parts: Vec<Value> = vec![json!({"text": m.content})];
            if i == last_idx && gem_role == "user" && !images.is_empty() {
                for img in images {
                    parts.push(json!({
                        "inlineData": {
                            "mimeType": img.mime_type,
                            "data": img.to_base64()
                        }
                    }));
                }
            }
            contents.push(json!({"role": gem_role, "parts": parts}));
        }

        let mut gen_cfg = json!({
            "maxOutputTokens": cfg.max_output_tokens,
            "temperature": 0.7
        });
        let lower_model = target_model.to_ascii_lowercase();
        let thinking_level = if thinking_enabled {
            "HIGH"
        } else if lower_model.contains("lite") {
            "MINIMAL"
        } else {
            "LOW"
        };
        gen_cfg["thinkingConfig"] = json!({ "thinkingLevel": thinking_level });

        let mut body = json!({
            "systemInstruction": { "parts": [{"text": system_prompt}] },
            "contents": contents,
            "generationConfig": gen_cfg
        });

        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            target_model, cfg.gemini_api_key
        );

        let mut resp = self
            .http
            .post(&url)
            .json(&body)
            .timeout(Duration::from_secs(45))
            .send()
            .await
            .map_err(|e| format!("Gemini API request failed: {e}"))?;

        if resp.status().as_u16() == 400 {
            let err_txt = resp.text().await.unwrap_or_default();
            if err_txt.to_ascii_lowercase().contains("thinking")
                || err_txt.contains("INVALID_ARGUMENT")
            {
                warn!(
                    "Gemini model '{}' rejected thinkingLevel='{}'; retrying without thinkingConfig",
                    target_model, thinking_level
                );
                if let Some(obj) = body["generationConfig"].as_object_mut() {
                    obj.remove("thinkingConfig");
                }
                resp = self
                    .http
                    .post(&url)
                    .json(&body)
                    .timeout(Duration::from_secs(45))
                    .send()
                    .await
                    .map_err(|e| format!("Gemini API retry failed: {e}"))?;
            } else {
                return Err(format!(
                    "Gemini API HTTP 400 Bad Request: {}",
                    &err_txt[..err_txt.floor_char_boundary(250)]
                ));
            }
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let err_txt = resp.text().await.unwrap_or_default();
            return Err(format!(
                "Gemini API HTTP {status}: {}",
                &err_txt[..err_txt.floor_char_boundary(250)]
            ));
        }

        let val: Value = resp.json().await.map_err(|e| format!("Invalid Gemini JSON: {e}"))?;
        let mut text_buf = String::new();
        let mut thought_buf = String::new();
        if let Some(parts) = val["candidates"][0]["content"]["parts"].as_array() {
            for p in parts {
                let is_thought = p["thought"].as_bool().unwrap_or(false);
                if let Some(t) = p["text"].as_str() {
                    if is_thought {
                        if !thought_buf.is_empty() {
                            thought_buf.push('\n');
                        }
                        thought_buf.push_str(t);
                    } else {
                        text_buf.push_str(t);
                    }
                }
            }
        }

        let trimmed = text_buf.trim();
        if trimmed.is_empty() {
            return Err("Gemini API returned an empty response.".to_string());
        }
        let content = if trimmed.len() == text_buf.len() {
            text_buf
        } else {
            trimmed.to_string()
        };

        Ok(LlmResponse {
            content,
            provider: "Google Gemini API".to_string(),
            model: target_model,
            was_fallback: false,
            fallback_reason: None,
            is_upgraded,
            upgrade_reason: Some(upgrade_reason),
            thought: if thought_buf.is_empty() { None } else { Some(thought_buf) },
            router_thought,
        })
    }

    pub async fn generate(
        &self,
        cfg: &AppConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        images: &[ImagePayload],
    ) -> Result<LlmResponse, String> {
        let mode = self.get_mode();

        // Images automatically prioritize LM Studio's Gemma 4 with Gemini fallback
        if !images.is_empty() && mode != "gemini" {
            match self.generate_lm_studio(cfg, messages, system_prompt, images).await {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    warn!("LM Studio image processing failed ({e}); falling back to Gemini...");
                    if cfg.gemini_configured() {
                        let mut resp = self.generate_gemini(cfg, messages, system_prompt, images, true).await?;
                        resp.was_fallback = true;
                        resp.fallback_reason = Some(format!(
                            "LMS image error: {}",
                            &e[..e.floor_char_boundary(80)]
                        ));
                        return Ok(resp);
                    }
                    return Err(e);
                }
            }
        }

        match mode.as_str() {
            "lm_studio" => self.generate_lm_studio(cfg, messages, system_prompt, images).await,
            "gemini" => self.generate_gemini(cfg, messages, system_prompt, images, false).await,
            _ => match self.generate_lm_studio(cfg, messages, system_prompt, images).await {
                Ok(resp) => Ok(resp),
                Err(e) => {
                    warn!("LM Studio failed ({e}); falling back to Gemini API...");
                    let mut resp = self.generate_gemini(cfg, messages, system_prompt, images, true).await?;
                    resp.was_fallback = true;
                    resp.fallback_reason = Some(format!(
                        "LMS unavailable: {}",
                        &e[..e.floor_char_boundary(80)]
                    ));
                    Ok(resp)
                }
            },
        }
    }

    /// Optional API embedding call (`gemini` or `lm_studio`) returning an L2-normalized vector.
    pub async fn embed_text_via_api(&self, cfg: &AppConfig, text: &str, dim: usize) -> Option<(Vec<f32>, String)> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        match cfg.embedding_provider.as_str() {
            "gemini" if cfg.gemini_configured() => {
                let model = if cfg.embedding_model.is_empty() {
                    "gemini-embedding-001"
                } else {
                    cfg.embedding_model.as_str()
                };
                let url = format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent?key={}",
                    cfg.gemini_api_key
                );
                let body = json!({
                    "content": { "parts": [{ "text": &trimmed[..trimmed.floor_char_boundary(2000)] }] },
                    "outputDimensionality": dim
                });
                let resp = self
                    .http
                    .post(&url)
                    .json(&body)
                    .timeout(Duration::from_secs(6))
                    .send()
                    .await
                    .ok()?;
                if !resp.status().is_success() {
                    return None;
                }
                let val: Value = resp.json().await.ok()?;
                let arr = val["embedding"]["values"].as_array()?;
                let mut vec: Vec<f32> = arr.iter().filter_map(|v| v.as_f64().map(|f| f as f32)).collect();
                if vec.is_empty() {
                    return None;
                }
                let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for v in &mut vec {
                        *v /= norm;
                    }
                }
                Some((vec, format!("gemini:{model}")))
            }
            "lm_studio" => {
                let url = format!("{}/embeddings", cfg.lm_studio_base_url.trim_end_matches('/'));
                let body = json!({
                    "model": cfg.embedding_model,
                    "input": &trimmed[..trimmed.floor_char_boundary(2000)]
                });
                let mut req = self.http.post(&url).json(&body).timeout(Duration::from_secs(5));
                if !cfg.lm_studio_api_key.is_empty() {
                    req = req.bearer_auth(&cfg.lm_studio_api_key);
                }
                let resp = req.send().await.ok()?;
                if !resp.status().is_success() {
                    return None;
                }
                let val: Value = resp.json().await.ok()?;
                let arr = val["data"][0]["embedding"].as_array()?;
                let mut vec: Vec<f32> = arr.iter().filter_map(|v| v.as_f64().map(|f| f as f32)).collect();
                if vec.is_empty() {
                    return None;
                }
                let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for v in &mut vec {
                        *v /= norm;
                    }
                }
                Some((vec, format!("lm_studio:{}", cfg.embedding_model)))
            }
            _ => None,
        }
    }
}

/// Normalizes incoming image bytes (converting WebP/BMP/GIF to PNG for universal vision compatibility).
pub fn normalize_image_bytes(raw: Vec<u8>, content_type: &str, filename: &str) -> Result<ImagePayload, String> {
    let lower_ct = content_type.to_ascii_lowercase();
    if lower_ct == "image/png" || lower_ct == "image/jpeg" || lower_ct == "image/jpg" {
        let mime = if lower_ct == "image/jpg" {
            "image/jpeg".to_string()
        } else {
            lower_ct
        };
        return Ok(ImagePayload {
            bytes: raw,
            mime_type: mime,
            filename: filename.to_string(),
            converted: false,
        });
    }

    let img = image::load_from_memory(&raw).map_err(|e| format!("Failed to decode image '{filename}': {e}"))?;
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)
        .map_err(|e| format!("Failed to encode PNG: {e}"))?;
    Ok(ImagePayload {
        bytes: out.into_inner(),
        mime_type: "image/png".to_string(),
        filename: filename.to_string(),
        converted: true,
    })
}
