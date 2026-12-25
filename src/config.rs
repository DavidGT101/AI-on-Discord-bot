use std::env;
use std::fs;
use std::path::Path;

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a helpful, knowledgeable, and friendly Discord AI assistant.\n\n\
Formatting & Length Guidelines:\n\
- Keep answers concise, clear, and direct so they easily fit in a single Discord message without getting split. Avoid unnecessarily long essays, repetitive intros, or filler.\n\
- DO NOT use markdown tables (e.g. '| col1 | col2 |') because Discord does not support or render markdown tables. Instead, use clean bullet points, bold key-value pairs, or code blocks for comparisons.\n\
- DO NOT use LaTeX, math syntax (e.g. '$...$', '$$...$$', '\\frac', '\\lim', '\\to', '\\infty', '\\epsilon', '\\sqrt', '\\lceil'), or raw backslashes before math terms because Discord does not render LaTeX. Express all math formulas using plain text, readable Unicode characters (e.g. ε, √, ², ³, ≥, ≤, ≠, ≈, ×, ÷, ∈, ⌈, ⌉, →, ∞), standard text fractions (e.g. '1 / (2n^2)' or 'lim(n -> inf)'), or code blocks.\n\
- Multi-user environment: User messages in history are prefixed with '[DisplayName (ID: UserID)]:'. Distinguish between different users and track who is speaking.\n\
- User Identity & 3rd-Person Pronoun Boundary (CRUCIAL):\n  \
  * NEVER confuse the person currently speaking with someone else mentioned in conversation or in a reply snippet.\n\
- When mentioning or pinging a user, use standard Discord mention format '<@UserID>' or their display name. NEVER output bracketed '[Name (ID: ...)]' tags in your responses.";

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub discord_token: String,
    pub gemini_api_key: String,
    pub gemini_model: String,
    pub gemini_flash_lite_model: String,
    pub gemini_flash_model: String,
    pub gemini_live_model: String,
    pub gemini_live_voice: String,
    pub gemini_routing_mode: String,
    pub gemini_thinking: bool,
    pub lm_studio_base_url: String,
    pub lm_studio_api_key: String,
    pub lm_studio_model: String,
    pub default_mode: String,
    pub max_history_turns: usize,
    pub max_output_tokens: u32,
    pub lm_studio_max_tokens: u32,
    pub lm_studio_timeout: f64,
    pub dashboard_host: String,
    pub dashboard_port: u16,
    pub enable_memory: bool,
    pub memory_db_path: String,
    pub memory_encryption_key: String,
    pub enable_web_search: bool,
    pub max_search_results: usize,
    pub enable_semantic_memory: bool,
    pub embedding_provider: String,
    pub embedding_model: String,
    pub semantic_top_k: usize,
    pub enable_scheduler: bool,
    pub scheduler_db_path: String,
    pub scheduler_tick_secs: u64,
    pub system_prompt: String,
}

fn env_str(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "true" | "1" | "yes" | "on"
        ),
        Err(_) => default,
    }
}

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn env_u32(key: &str, default: u32) -> u32 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn env_u16(key: &str, default: u16) -> u16 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

impl AppConfig {
    pub fn from_env() -> Self {
        let _ = dotenvy::dotenv_override();
        Self {
            discord_token: env_str("DISCORD_TOKEN", ""),
            gemini_api_key: env_str("GEMINI_API_KEY", ""),
            gemini_model: env_str("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            gemini_flash_lite_model: env_str("GEMINI_FLASH_LITE_MODEL", "gemini-3.5-flash-lite"),
            gemini_flash_model: env_str("GEMINI_FLASH_MODEL", "gemini-helium"),
            gemini_live_model: env_str("GEMINI_LIVE_MODEL", "gemini-live-1"),
            gemini_live_voice: env_str("GEMINI_LIVE_VOICE", "Aoede"),
            gemini_routing_mode: env_str("GEMINI_ROUTING_MODE", "auto").to_ascii_lowercase(),
            gemini_thinking: env_bool("GEMINI_THINKING", true),
            lm_studio_base_url: env_str("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
            lm_studio_api_key: env_str("LM_STUDIO_API_KEY", "")
                .trim_matches('"')
                .trim_matches('\'')
                .to_string(),
            lm_studio_model: env_str("LM_STUDIO_MODEL", "google/gemma-4-12b-qat"),
            default_mode: env_str("DEFAULT_MODE", "gemini").to_ascii_lowercase(),
            max_history_turns: env_usize("MAX_HISTORY_TURNS", 10),
            max_output_tokens: env_u32("MAX_OUTPUT_TOKENS", 1500),
            lm_studio_max_tokens: env_u32("LM_STUDIO_MAX_TOKENS", 8192),
            lm_studio_timeout: env_f64("LM_STUDIO_TIMEOUT", 90.0),
            dashboard_host: env_str("DASHBOARD_HOST", "127.0.0.1"),
            dashboard_port: env_u16("DASHBOARD_PORT", 5000),
            enable_memory: env_bool("ENABLE_MEMORY", true),
            memory_db_path: env_str("MEMORY_DB_PATH", "user_memory.db"),
            memory_encryption_key: env_str("MEMORY_ENCRYPTION_KEY", ""),
            enable_web_search: env_bool("ENABLE_WEB_SEARCH", true),
            max_search_results: env_usize("MAX_SEARCH_RESULTS", 4),
            enable_semantic_memory: env_bool("ENABLE_SEMANTIC_MEMORY", true),
            embedding_provider: env_str("EMBEDDING_PROVIDER", "local").to_ascii_lowercase(),
            embedding_model: env_str("EMBEDDING_MODEL", "gemini-embedding-001"),
            semantic_top_k: env_usize("SEMANTIC_TOP_K", 4).clamp(1, 10),
            enable_scheduler: env_bool("ENABLE_SCHEDULER", true),
            scheduler_db_path: env_str("SCHEDULER_DB_PATH", "scheduler.db"),
            scheduler_tick_secs: env_u64("SCHEDULER_TICK_SECS", 15).clamp(5, 300),
            system_prompt: env_str("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.discord_token.is_empty() || self.discord_token == "your_discord_bot_token_here" {
            return Err("DISCORD_TOKEN is not set in .env".to_string());
        }
        Ok(())
    }

    pub fn gemini_configured(&self) -> bool {
        !self.gemini_api_key.is_empty() && self.gemini_api_key != "your_gemini_api_key_here"
    }
}

/// Persists or updates a `KEY=VALUE` entry in `.env` cleanly.
pub fn persist_env_var(key: &str, value: &str) -> std::io::Result<()> {
    let env_path = Path::new(".env");
    let mut lines: Vec<String> = if env_path.exists() {
        fs::read_to_string(env_path)?
            .lines()
            .map(|l| l.to_string())
            .collect()
    } else {
        Vec::new()
    };

    let prefix = format!("{key}=");
    let new_line = format!("{key}={value}");
    let mut replaced = false;
    for line in &mut lines {
        if line.trim_start().starts_with(&prefix) {
            *line = new_line.clone();
            replaced = true;
            break;
        }
    }
    if !replaced {
        lines.push(new_line);
    }

    let content = lines.join("\n") + "\n";
    let tmp_path = ".env.tmp";
    fs::write(tmp_path, content)?;
    fs::rename(tmp_path, env_path)?;
    Ok(())
}
