use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Instant;
use tokio::sync::broadcast;
use uuid::Uuid;

use crate::config::AppConfig;
use crate::llm::{ChatMessage, LlmManager};
use crate::memory::MemoryManager;
use crate::scheduler::TaskScheduler;
use crate::user_filter::UserFilterManager;
use crate::voice::VoiceManager;

pub const MAX_LOG_EVENTS: usize = 200;
pub const MAX_HISTORY_CHANNELS: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DashboardEvent {
    pub id: String,
    pub timestamp: String,
    #[serde(rename = "type")]
    pub event_type: String,
    pub title: String,
    pub details: Value,
    pub level: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub total_requests: u64,
    pub lm_studio_requests: u64,
    pub gemini_requests: u64,
    pub gemini_flash_lite_calls: u64,
    pub gemini_flash_calls: u64,
    pub gemini_upgrades: u64,
    pub tool_calls: u64,
    pub db_reads: u64,
    pub db_writes: u64,
    pub fallbacks: u64,
    pub errors: u64,
    pub durations: VecDeque<f64>,
}

impl Metrics {
    pub fn record_duration(&mut self, secs: f64) {
        self.durations.push_back(secs);
        while self.durations.len() > 50 {
            self.durations.pop_front();
        }
    }

    pub fn snapshot(&self) -> Value {
        let avg = if self.durations.is_empty() {
            0.0
        } else {
            let sum: f64 = self.durations.iter().sum();
            (sum / self.durations.len() as f64 * 100.0).round() / 100.0
        };
        json!({
            "total_requests": self.total_requests,
            "lm_studio_requests": self.lm_studio_requests,
            "lm_studio_success": self.lm_studio_requests,
            "gemini_requests": self.gemini_requests,
            "gemini_flash_lite_calls": self.gemini_flash_lite_calls,
            "gemini_flash_calls": self.gemini_flash_calls,
            "gemini_upgrades": self.gemini_upgrades,
            "tool_calls": self.tool_calls,
            "db_reads": self.db_reads,
            "db_writes": self.db_writes,
            "fallbacks": self.fallbacks,
            "gemini_fallback": self.fallbacks,
            "errors": self.errors,
            "avg_duration": avg,
            "recent_durations": self.durations,
        })
    }
}

pub struct AppState {
    pub config: RwLock<AppConfig>,
    pub llm: LlmManager,
    pub memory: MemoryManager,
    pub scheduler: TaskScheduler,
    pub user_filters: UserFilterManager,
    pub voice: Arc<VoiceManager>,
    pub events: RwLock<VecDeque<DashboardEvent>>,
    pub metrics: RwLock<Metrics>,
    pub channel_histories: RwLock<HashMap<u64, VecDeque<ChatMessage>>>,
    pub channel_lru: RwLock<VecDeque<u64>>,
    pub ws_tx: broadcast::Sender<String>,
    pub start_time: Instant,
    pub boot_id: String,
}

impl AppState {
    pub fn new(cfg: AppConfig) -> Arc<Self> {
        let llm = LlmManager::new(&cfg);
        let memory = MemoryManager::new(&cfg);
        let scheduler = TaskScheduler::new(&cfg.scheduler_db_path);
        let user_filters = UserFilterManager::new("user_filters.json");
        let (ws_tx, _) = broadcast::channel(256);
        let voice = Arc::new(VoiceManager::new());

        Arc::new(Self {
            config: RwLock::new(cfg),
            llm,
            memory,
            scheduler,
            user_filters,
            voice,
            events: RwLock::new(VecDeque::with_capacity(MAX_LOG_EVENTS)),
            metrics: RwLock::new(Metrics::default()),
            channel_histories: RwLock::new(HashMap::new()),
            channel_lru: RwLock::new(VecDeque::new()),
            ws_tx,
            start_time: Instant::now(),
            boot_id: Uuid::new_v4().simple().to_string()[..8].to_string(),
        })
    }

    pub fn config_snapshot(&self) -> AppConfig {
        self.config.read().expect("config lock poisoned").clone()
    }

    pub fn uptime_str(&self) -> String {
        let total = self.start_time.elapsed().as_secs();
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let s = total % 60;
        if h > 0 {
            format!("{h}h {m}m {s}s")
        } else if m > 0 {
            format!("{m}m {s}s")
        } else {
            format!("{s}s")
        }
    }

    pub fn broadcast_json(&self, payload: &Value) {
        if self.ws_tx.receiver_count() == 0 {
            return;
        }
        if let Ok(s) = serde_json::to_string(payload) {
            let _ = self.ws_tx.send(s);
        }
    }

    pub fn record_event(
        &self,
        event_type: &str,
        title: impl Into<String>,
        details: Value,
        level: &str,
        request_id: Option<String>,
    ) {
        let evt = DashboardEvent {
            id: Uuid::new_v4().simple().to_string()[..8].to_string(),
            timestamp: Local::now().format("%H:%M:%S").to_string(),
            event_type: event_type.to_string(),
            title: title.into(),
            details,
            level: level.to_string(),
            request_id,
        };
        let has_listeners = self.ws_tx.receiver_count() > 0;
        let broadcast_evt = if has_listeners { Some(evt.clone()) } else { None };
        if let Ok(mut guard) = self.events.write() {
            if guard.len() >= MAX_LOG_EVENTS {
                guard.pop_front();
            }
            guard.push_back(evt);
        }
        if let Some(evt) = broadcast_evt {
            let metrics_snap = self.metrics.read().map(|m| m.snapshot()).unwrap_or_else(|_| json!({}));
            self.broadcast_json(&json!({
                "type": "event",
                "event": evt,
                "metrics": metrics_snap,
            }));
        }
    }

    fn max_history_messages(&self) -> usize {
        self.config
            .read()
            .map(|c| c.max_history_turns.saturating_mul(2))
            .unwrap_or(20)
    }

    pub fn get_channel_history(&self, channel_id: u64) -> Vec<ChatMessage> {
        let max_msgs = self.max_history_messages();
        if let Ok(mut histories) = self.channel_histories.write()
            && let Some(q) = histories.get_mut(&channel_id) {
                while q.len() > max_msgs {
                    q.pop_front();
                }
                return q.iter().cloned().collect();
            }
        Vec::new()
    }

    pub fn add_channel_message(&self, channel_id: u64, role: &str, content: String) {
        let max_msgs = self.max_history_messages();
        if let (Ok(mut histories), Ok(mut lru)) = (self.channel_histories.write(), self.channel_lru.write()) {
            if !histories.contains_key(&channel_id) {
                while histories.len() >= MAX_HISTORY_CHANNELS {
                    if let Some(oldest) = lru.pop_front() {
                        histories.remove(&oldest);
                    } else {
                        break;
                    }
                }
                lru.push_back(channel_id);
            }
            let entry = histories.entry(channel_id).or_default();
            entry.push_back(ChatMessage {
                role: role.to_string(),
                content,
            });
            while entry.len() > max_msgs {
                entry.pop_front();
            }
        }
    }

    pub fn clear_channel_history(&self, channel_id: u64) {
        if let Ok(mut histories) = self.channel_histories.write() {
            histories.remove(&channel_id);
        }
        if let Ok(mut lru) = self.channel_lru.write() {
            lru.retain(|&id| id != channel_id);
        }
    }

    pub fn voice_snapshot(&self) -> Value {
        let (live_model, live_voice) = self
            .config
            .read()
            .map(|c| (c.gemini_live_model.clone(), c.gemini_live_voice.clone()))
            .unwrap_or_else(|_| ("gemini-live-1".to_string(), "Aoede".to_string()));
        let sessions = self.voice.sessions_snapshot(&live_model);
        json!({
            "model": live_model,
            "default_voice": live_voice,
            "active_count": sessions.len(),
            "sessions": sessions,
        })
    }

    pub async fn build_status_payload(&self, include_filter_users: bool) -> Value {
        let cfg = self.config_snapshot();
        let ((lm_ok, lm_info, lm_err), (gem_ok, gem_info, gem_detail)) = tokio::join!(
            self.llm.check_lm_studio_health(&cfg),
            self.llm.check_gemini_health(&cfg),
        );
        let mut user_filters = json!({ "count": self.user_filters.get_count() });
        if include_filter_users {
            user_filters["users"] = json!(self.user_filters.get_all());
        }
        let rss = get_process_rss_bytes();
        let rss_mb = ((rss as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0;
        let mem_val = if cfg.enable_memory {
            json!(self.memory.get_stats(true))
        } else {
            json!({ "enabled": false })
        };
        let metrics_snap = self.metrics.read().map(|m| m.snapshot()).unwrap_or_else(|_| json!({}));

        json!({
            "boot_id": self.boot_id,
            "can_rebuild": std::path::Path::new("Cargo.toml").exists() && !std::path::Path::new("/.dockerenv").exists(),
            "mode": self.llm.get_mode(),
            "uptime": self.uptime_str(),
            "metrics": metrics_snap,
            "lm_studio": {
                "online": lm_ok,
                "info": lm_info,
                "error": lm_err,
                "target_model": cfg.lm_studio_model,
                "url": cfg.lm_studio_base_url,
            },
            "gemini": {
                "configured": gem_ok,
                "target_model": cfg.gemini_model,
                "routing_mode": self.llm.get_gemini_routing_mode(),
                "thinking": self.llm.get_gemini_thinking(),
                "flash_lite_model": cfg.gemini_flash_lite_model,
                "flash_model": cfg.gemini_flash_model,
                "model_info": gem_info,
                "detail": gem_detail,
            },
            "voice": self.voice_snapshot(),
            "memory": mem_val,
            "semantic_memory": {
                "enabled": cfg.enable_semantic_memory,
                "provider": cfg.embedding_provider,
                "top_k": cfg.semantic_top_k,
            },
            "scheduler": {
                "enabled": cfg.enable_scheduler,
                "task_count": self.scheduler.task_count(),
                "tick_secs": cfg.scheduler_tick_secs,
            },
            "native_memory": {
                "backend": "rust_native",
                "rss_bytes": rss,
                "rss_mb": rss_mb,
            },
            "user_filters": user_filters,
        })
    }

    pub async fn broadcast_health_check(&self) {
        if self.ws_tx.receiver_count() == 0 {
            return;
        }
        let mut payload = self.build_status_payload(false).await;
        payload["type"] = json!("health_check");
        self.broadcast_json(&payload);
    }

    pub fn notify_voice_update(&self) {
        if self.ws_tx.receiver_count() == 0 {
            return;
        }
        self.broadcast_json(&json!({
            "type": "voice_update",
            "voice": self.voice_snapshot(),
        }));
    }
}

#[cfg(target_os = "linux")]
pub fn get_process_rss_bytes() -> u64 {
    if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
        && let Some(pages_str) = statm.split_whitespace().nth(1)
        && let Ok(pages) = pages_str.parse::<u64>()
    {
        return pages * 4096;
    }
    0
}

#[cfg(not(target_os = "linux"))]
pub fn get_process_rss_bytes() -> u64 {
    0
}
