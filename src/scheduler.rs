use chrono::{DateTime, Utc};
use regex::Regex;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::json;
use serenity::all::{ChannelId, CreateEmbed, CreateEmbedFooter, CreateMessage, GuildId, OnlineStatus};
use serenity::cache::Cache;
use serenity::http::Http;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::state::AppState;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledTask {
    pub id: String,
    pub kind: String, // "reminder" | "rss" | "server_stats"
    pub guild_id: Option<u64>,
    pub channel_id: u64,
    pub user_id: u64,
    pub payload: String, // reminder message, RSS URL, or stats label
    pub interval_secs: Option<u64>,
    pub next_run_epoch: i64,
    pub last_item_id: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedEntry {
    pub id: String,
    pub title: String,
    pub link: String,
}

pub struct NewTaskRequest {
    pub kind: String,
    pub guild_id: Option<u64>,
    pub channel_id: u64,
    pub user_id: u64,
    pub payload: String,
    pub delay_secs: u64,
    pub interval_secs: Option<u64>,
}

struct SchedulerDb {
    path: String,
    conn: Option<Connection>,
}

pub struct TaskScheduler {
    db: Mutex<SchedulerDb>,
    started: AtomicBool,
}

impl TaskScheduler {
    pub fn new(db_path: &str) -> Self {
        let sched = Self {
            db: Mutex::new(SchedulerDb {
                path: db_path.to_string(),
                conn: None,
            }),
            started: AtomicBool::new(false),
        };
        sched.init_db();
        sched
    }

    fn open_new_conn(path: &str) -> Result<Connection, String> {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        let conn = Connection::open(path).map_err(|e| format!("Scheduler SQLite open failed: {e}"))?;
        let _ = conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA busy_timeout = 5000;",
        );
        Ok(conn)
    }

    fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> Result<T, String>) -> Result<T, String> {
        let mut guard = self.db.lock().map_err(|_| "Scheduler DB lock poisoned".to_string())?;
        if guard.conn.is_none() {
            guard.conn = Some(Self::open_new_conn(&guard.path)?);
        }
        let conn = guard.conn.as_ref().expect("scheduler connection initialized");
        f(conn)
    }

    fn init_db(&self) {
        let res = self.with_conn(|conn| {
            conn.execute_batch(
                "CREATE TABLE IF NOT EXISTS scheduled_tasks (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    guild_id INTEGER,
                    channel_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    interval_secs INTEGER,
                    next_run_epoch INTEGER NOT NULL,
                    last_item_id TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sched_next_run ON scheduled_tasks(next_run_epoch);",
            )
            .map_err(|e| format!("Failed to initialize scheduler schema: {e}"))
        });
        match res {
            Ok(()) => info!("⏰ Background Task Scheduler initialized"),
            Err(e) => error!("{e}"),
        }
    }

    pub fn add_task(&self, req: NewTaskRequest) -> Result<ScheduledTask, String> {
        let now = Utc::now();
        let next_run_epoch = now.timestamp() + req.delay_secs.max(1) as i64;
        let task = ScheduledTask {
            id: Uuid::new_v4().simple().to_string()[..8].to_string(),
            kind: req.kind,
            guild_id: req.guild_id,
            channel_id: req.channel_id,
            user_id: req.user_id,
            payload: req.payload,
            interval_secs: req.interval_secs,
            next_run_epoch,
            last_item_id: None,
            created_at: now.format("%Y-%m-%d %H:%M:%S UTC").to_string(),
        };

        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare_cached(
                    "INSERT INTO scheduled_tasks (id, kind, guild_id, channel_id, user_id, payload, interval_secs, next_run_epoch, last_item_id, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                )
                .map_err(|e| format!("Failed to prepare task insert: {e}"))?;
            stmt.execute(params![
                task.id,
                task.kind,
                task.guild_id.map(|g| g as i64),
                task.channel_id as i64,
                task.user_id as i64,
                task.payload,
                task.interval_secs.map(|s| s as i64),
                task.next_run_epoch,
                task.last_item_id,
                task.created_at,
            ])
            .map_err(|e| format!("Failed to save scheduled task: {e}"))?;
            Ok(())
        })?;
        Ok(task)
    }

    pub fn remove_task(&self, id: &str) -> bool {
        let clean = id.trim();
        if clean.is_empty() {
            return false;
        }
        self.with_conn(|conn| {
            Ok(conn
                .execute("DELETE FROM scheduled_tasks WHERE id = ?1", params![clean])
                .unwrap_or(0))
        })
        .unwrap_or(0)
            > 0
    }

    pub fn list_tasks(&self, guild_id: Option<u64>) -> Vec<ScheduledTask> {
        self.with_conn(|conn| {
            let mapper = |r: &rusqlite::Row<'_>| {
                Ok(ScheduledTask {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    guild_id: r.get::<_, Option<i64>>(2)?.map(|v| v as u64),
                    channel_id: r.get::<_, i64>(3)? as u64,
                    user_id: r.get::<_, i64>(4)? as u64,
                    payload: r.get(5)?,
                    interval_secs: r.get::<_, Option<i64>>(6)?.map(|v| v as u64),
                    next_run_epoch: r.get(7)?,
                    last_item_id: r.get(8)?,
                    created_at: r.get(9)?,
                })
            };

            let mut out = Vec::new();
            if let Some(gid) = guild_id {
                let mut stmt = conn
                    .prepare_cached(
                        "SELECT id, kind, guild_id, channel_id, user_id, payload, interval_secs, next_run_epoch, last_item_id, created_at
                         FROM scheduled_tasks WHERE guild_id = ?1 ORDER BY next_run_epoch ASC",
                    )
                    .map_err(|e| e.to_string())?;
                let rows = stmt.query_map(params![gid as i64], mapper).map_err(|e| e.to_string())?;
                for t in rows.flatten() {
                    out.push(t);
                }
            } else {
                let mut stmt = conn
                    .prepare_cached(
                        "SELECT id, kind, guild_id, channel_id, user_id, payload, interval_secs, next_run_epoch, last_item_id, created_at
                         FROM scheduled_tasks ORDER BY next_run_epoch ASC",
                    )
                    .map_err(|e| e.to_string())?;
                let rows = stmt.query_map([], mapper).map_err(|e| e.to_string())?;
                for t in rows.flatten() {
                    out.push(t);
                }
            }
            Ok(out)
        })
        .unwrap_or_default()
    }

    pub fn task_count(&self) -> usize {
        self.with_conn(|conn| {
            Ok(conn
                .query_row("SELECT COUNT(*) FROM scheduled_tasks", [], |r| r.get::<_, i64>(0))
                .unwrap_or(0) as usize)
        })
        .unwrap_or(0)
    }

    fn take_due_tasks(&self, now_epoch: i64) -> Vec<ScheduledTask> {
        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT id, kind, guild_id, channel_id, user_id, payload, interval_secs, next_run_epoch, last_item_id, created_at
                     FROM scheduled_tasks WHERE next_run_epoch <= ?1 ORDER BY next_run_epoch ASC LIMIT 25",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map(params![now_epoch], |r| {
                    Ok(ScheduledTask {
                        id: r.get(0)?,
                        kind: r.get(1)?,
                        guild_id: r.get::<_, Option<i64>>(2)?.map(|v| v as u64),
                        channel_id: r.get::<_, i64>(3)? as u64,
                        user_id: r.get::<_, i64>(4)? as u64,
                        payload: r.get(5)?,
                        interval_secs: r.get::<_, Option<i64>>(6)?.map(|v| v as u64),
                        next_run_epoch: r.get(7)?,
                        last_item_id: r.get(8)?,
                        created_at: r.get(9)?,
                    })
                })
                .map_err(|e| e.to_string())?;

            let due: Vec<ScheduledTask> = rows.flatten().collect();
            for task in &due {
                if let Some(iv) = task.interval_secs {
                    let step = iv.max(30) as i64;
                    let mut next = task.next_run_epoch + step;
                    while next <= now_epoch {
                        next += step;
                    }
                    let _ = conn.execute(
                        "UPDATE scheduled_tasks SET next_run_epoch = ?1 WHERE id = ?2",
                        params![next, task.id],
                    );
                } else {
                    let _ = conn.execute("DELETE FROM scheduled_tasks WHERE id = ?1", params![task.id]);
                }
            }
            Ok(due)
        })
        .unwrap_or_default()
    }

    fn update_last_item_id(&self, id: &str, item_id: &str) {
        let _ = self.with_conn(|conn| {
            let _ = conn.execute(
                "UPDATE scheduled_tasks SET last_item_id = ?1 WHERE id = ?2",
                params![item_id, id],
            );
            Ok(())
        });
    }

    /// Starts the background `tokio::time::interval` loop once (idempotent across Discord reconnects).
    pub fn ensure_started(&self, state: Arc<AppState>, http: Arc<Http>, cache: Arc<Cache>) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        let tick_secs = state
            .config
            .read()
            .map(|c| c.scheduler_tick_secs)
            .unwrap_or(15)
            .max(5);
        info!("⏰ Starting background task scheduler loop (tick={}s)", tick_secs);

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(tick_secs));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let enabled = state.config.read().map(|c| c.enable_scheduler).unwrap_or(true);
                if !enabled {
                    continue;
                }
                let now = Utc::now().timestamp();
                let due = state.scheduler.take_due_tasks(now);
                for task in due {
                    let st = state.clone();
                    let h = http.clone();
                    let c = cache.clone();
                    tokio::spawn(async move {
                        execute_scheduled_task(&st, &h, &c, task).await;
                    });
                }
            }
        });
    }
}

async fn execute_scheduled_task(state: &AppState, http: &Http, cache: &Cache, task: ScheduledTask) {
    let ch = ChannelId::new(task.channel_id);
    match task.kind.as_str() {
        "reminder" => {
            let embed = CreateEmbed::new()
                .title("⏰ Reminder")
                .description(&task.payload)
                .footer(CreateEmbedFooter::new(match task.interval_secs {
                    Some(iv) => format!("Task {} • Repeats every {}", task.id, format_duration_human(iv)),
                    None => format!("Task {} • One-time reminder", task.id),
                }));
            let msg = CreateMessage::new()
                .content(format!("<@{}>", task.user_id))
                .embed(embed);
            if let Err(e) = ch.send_message(http, msg).await {
                warn!("Failed to deliver reminder {}: {e}", task.id);
            } else {
                state.record_event(
                    "tool",
                    format!("⏰ Reminder delivered ({})", task.id),
                    json!({
                        "tool_name": "scheduler_reminder",
                        "task_id": task.id,
                        "channel_id": task.channel_id.to_string(),
                        "user_id": task.user_id.to_string(),
                    }),
                    "info",
                    None,
                );
            }
        }
        "rss" => {
            match fetch_feed_entries(&state.llm.http, &task.payload).await {
                Ok(entries) if !entries.is_empty() => {
                    let latest_id = entries[0].id.clone();
                    let new_items: Vec<&FeedEntry> = match task.last_item_id.as_deref() {
                        Some(last) => entries.iter().take_while(|e| e.id != last).take(3).collect(),
                        None => entries.iter().take(1).collect(),
                    };
                    if !new_items.is_empty() {
                        state.scheduler.update_last_item_id(&task.id, &latest_id);
                        let mut desc = String::new();
                        for item in &new_items {
                            if !desc.is_empty() {
                                desc.push('\n');
                            }
                            if item.link.is_empty() {
                                desc.push_str(&format!("• **{}**", item.title));
                            } else {
                                desc.push_str(&format!("• [{}]({})", item.title, item.link));
                            }
                        }
                        let embed = CreateEmbed::new()
                            .title("📰 Feed Update")
                            .description(&desc[..desc.floor_char_boundary(3800)])
                            .footer(CreateEmbedFooter::new(format!(
                                "RSS {} • {}",
                                task.id,
                                &task.payload[..task.payload.floor_char_boundary(120)]
                            )));
                        if let Err(e) = ch.send_message(http, CreateMessage::new().embed(embed)).await {
                            warn!("Failed to post RSS update {}: {e}", task.id);
                        } else {
                            state.record_event(
                                "tool",
                                format!("📰 RSS posted {} new item(s) ({})", new_items.len(), task.id),
                                json!({"tool_name": "scheduler_rss", "task_id": task.id, "url": task.payload, "count": new_items.len()}),
                                "info",
                                None,
                            );
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    warn!("RSS check failed for {} ({}): {e}", task.id, task.payload);
                }
            }
        }
        "server_stats" => {
            let (guild_name, total_members, online_members, channel_count) = task
                .guild_id
                .and_then(|gid| cache.guild(GuildId::new(gid)))
                .map(|g| {
                    let online = g
                        .presences
                        .values()
                        .filter(|p| p.status != OnlineStatus::Offline && p.status != OnlineStatus::Invisible)
                        .count();
                    (g.name.clone(), g.member_count, online, g.channels.len())
                })
                .unwrap_or_else(|| ("Server".to_string(), 0, 0, 0));

            let (total_req, avg_lat, errors) = state
                .metrics
                .read()
                .map(|m| {
                    let avg = if m.durations.is_empty() {
                        0.0
                    } else {
                        (m.durations.iter().sum::<f64>() / m.durations.len() as f64 * 100.0).round() / 100.0
                    };
                    (m.total_requests, avg, m.errors)
                })
                .unwrap_or((0, 0.0, 0));

            let active_voice = state.voice_snapshot()["active_count"].as_u64().unwrap_or(0);
            let embed = CreateEmbed::new()
                .title(format!("📊 Periodic Server Stats — {guild_name}"))
                .field("Members", format!("{total_members} ({online_members} online)"), true)
                .field("Channels", channel_count.to_string(), true)
                .field("Active Voice Calls", active_voice.to_string(), true)
                .field("AI Requests", format!("{total_req} ({errors} errors)"), true)
                .field("Avg Latency", format!("{avg_lat}s"), true)
                .field("Bot Uptime", state.uptime_str(), true)
                .footer(CreateEmbedFooter::new(format!(
                    "Task {} • Mode: {} • Scheduled Update",
                    task.id,
                    state.llm.get_mode()
                )));
            if let Err(e) = ch.send_message(http, CreateMessage::new().embed(embed)).await {
                warn!("Failed to post server stats {}: {e}", task.id);
            } else {
                state.record_event(
                    "tool",
                    format!("📊 Server stats posted ({})", task.id),
                    json!({"tool_name": "scheduler_server_stats", "task_id": task.id, "guild": guild_name}),
                    "info",
                    None,
                );
            }
        }
        other => warn!("Unknown scheduled task kind: {other}"),
    }
}

/// Parses compact human duration expressions such as `30s`, `15m`, `2h30m`, `1d`, `hourly`, `daily`, `weekly`.
pub fn parse_duration_secs(input: &str) -> Option<u64> {
    let norm = input.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return None;
    }
    match norm.as_str() {
        "hourly" | "every hour" => return Some(3600),
        "daily" | "every day" => return Some(86_400),
        "weekly" | "every week" => return Some(604_800),
        _ => {}
    }

    // Try ISO-8601 UTC timestamp (e.g. 2026-12-25T09:00:00Z)
    if let Ok(dt) = DateTime::parse_from_rfc3339(&norm) {
        let diff = dt.timestamp() - Utc::now().timestamp();
        return if diff > 0 { Some(diff as u64) } else { None };
    }

    static RE_PART: OnceLock<Regex> = OnceLock::new();
    let re = RE_PART.get_or_init(|| Regex::new(r"(\d+)\s*([smhdw])").unwrap());
    let mut total: u64 = 0;
    let mut matched = false;
    for cap in re.captures_iter(&norm) {
        let n: u64 = cap[1].parse().ok()?;
        let mult: u64 = match &cap[2] {
            "s" => 1,
            "m" => 60,
            "h" => 3600,
            "d" => 86_400,
            "w" => 604_800,
            _ => return None,
        };
        total = total.saturating_add(n.saturating_mul(mult));
        matched = true;
    }
    if matched && total > 0 {
        Some(total)
    } else if let Ok(mins) = norm.parse::<u64>()
        && mins > 0
    {
        Some(mins.saturating_mul(60))
    } else {
        None
    }
}

pub fn format_duration_human(secs: u64) -> String {
    if secs >= 86_400 && secs.is_multiple_of(86_400) {
        format!("{}d", secs / 86_400)
    } else if secs >= 3600 && secs.is_multiple_of(3600) {
        format!("{}h", secs / 3600)
    } else if secs >= 60 && secs.is_multiple_of(60) {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

fn decode_xml_text(raw: &str) -> String {
    let trimmed = raw.trim();
    let unwrapped = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(trimmed);
    let mut out = String::with_capacity(unwrapped.len());
    let mut rest = unwrapped;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let matched = if let Some(after) = rest.strip_prefix("&amp;") {
            out.push('&');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&lt;") {
            out.push('<');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&gt;") {
            out.push('>');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&quot;") {
            out.push('"');
            Some(after)
        } else if let Some(after) = rest
            .strip_prefix("&#39;")
            .or_else(|| rest.strip_prefix("&#x27;"))
            .or_else(|| rest.strip_prefix("&apos;"))
        {
            out.push('\'');
            Some(after)
        } else {
            None
        };
        if let Some(after) = matched {
            rest = after;
        } else {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Pure-Rust RSS 2.0 and Atom XML feed extractor (zero external XML crate needed).
pub fn parse_feed_entries(xml: &str) -> Vec<FeedEntry> {
    static RE_ITEM: OnceLock<Regex> = OnceLock::new();
    static RE_TITLE: OnceLock<Regex> = OnceLock::new();
    static RE_LINK_TAG: OnceLock<Regex> = OnceLock::new();
    static RE_LINK_HREF: OnceLock<Regex> = OnceLock::new();
    static RE_GUID: OnceLock<Regex> = OnceLock::new();

    let re_item = RE_ITEM.get_or_init(|| Regex::new(r"(?is)<(?:item|entry)\b[^>]*>(.*?)</(?:item|entry)>").unwrap());
    let re_title = RE_TITLE.get_or_init(|| Regex::new(r"(?is)<title\b[^>]*>(.*?)</title>").unwrap());
    let re_link_tag = RE_LINK_TAG.get_or_init(|| Regex::new(r"(?is)<link\b[^>]*>([^<]+)</link>").unwrap());
    let re_link_href = RE_LINK_HREF.get_or_init(|| Regex::new(r#"(?is)<link\b[^>]*href=["']([^"']+)["'][^>]*/?>"#).unwrap());
    let re_guid = RE_GUID.get_or_init(|| Regex::new(r"(?is)<(?:guid|id)\b[^>]*>(.*?)</(?:guid|id)>").unwrap());

    re_item
        .captures_iter(xml)
        .take(15)
        .filter_map(|cap| {
            let block = &cap[1];
            let title = re_title
                .captures(block)
                .map(|c| decode_xml_text(&c[1]))
                .filter(|s| !s.is_empty())?;
            let link = re_link_tag
                .captures(block)
                .or_else(|| re_link_href.captures(block))
                .map(|c| decode_xml_text(&c[1]))
                .unwrap_or_default();
            let id = re_guid
                .captures(block)
                .map(|c| decode_xml_text(&c[1]))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| if !link.is_empty() { link.clone() } else { title.clone() });
            Some(FeedEntry { id, title, link })
        })
        .collect()
}

async fn fetch_feed_entries(client: &reqwest::Client, url: &str) -> Result<Vec<FeedEntry>, String> {
    let resp = client
        .get(url)
        .header("User-Agent", "GeminiOnDiscord/1.0 (RSS Watcher)")
        .timeout(Duration::from_secs(12))
        .send()
        .await
        .map_err(|e| format!("HTTP fetch failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let xml = resp.text().await.map_err(|e| format!("Body read failed: {e}"))?;
    Ok(parse_feed_entries(&xml))
}
