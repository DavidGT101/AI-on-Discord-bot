use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{error, info, warn};

use crate::config::persist_env_var;
use crate::state::AppState;

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(handle_index))
        .route("/ws", get(handle_ws))
        .route("/api/status", get(handle_status))
        .route("/api/logs", get(handle_logs))
        .route("/api/mode", post(handle_set_mode))
        .route("/api/gemini_mode", post(handle_set_gemini_mode))
        .route("/api/gemini_thinking", post(handle_set_gemini_thinking))
        .route("/api/lm_model", post(handle_set_lm_model))
        .route("/api/clear-logs", post(handle_clear_logs))
        .route("/api/restart", post(handle_restart))
        .route("/api/voice", get(handle_voice_status))
        .route("/api/voice/model", post(handle_set_voice_model))
        .route("/api/voice/disconnect", post(handle_voice_disconnect))
        .route("/api/voice/say", post(handle_voice_say))
        .route("/api/memory/info", get(handle_memory_info))
        .route("/api/memory/set-db-path", post(handle_set_db_path))
        .route("/api/memory/users", get(handle_masked_users))
        .route("/api/memory/update", post(handle_memory_update))
        .route("/api/filters/users", get(handle_get_filters))
        .route("/api/filters/users/add", post(handle_add_filter))
        .route("/api/filters/users/remove", post(handle_remove_filter))
        .route("/api/scheduler/tasks", get(handle_list_tasks))
        .route("/api/scheduler/remove", post(handle_remove_task))
        .with_state(state)
}

pub async fn start_dashboard_server(state: Arc<AppState>, host: &str, port: u16) -> anyhow::Result<()> {
    let app = build_router(state.clone());
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("🌐 Dashboard Server running at http://{addr}");

    let bg_state = state.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(15));
        loop {
            interval.tick().await;
            bg_state.broadcast_health_check().await;
        }
    });

    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            error!("Dashboard server error: {e}");
        }
    });

    Ok(())
}

async fn handle_index() -> impl IntoResponse {
    match tokio::fs::read_to_string("web/dashboard.html").await {
        Ok(html) => (
            StatusCode::OK,
            [(header::CACHE_CONTROL, "no-store, no-cache, must-revalidate")],
            Html(html),
        )
            .into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Dashboard HTML not found at web/dashboard.html").into_response(),
    }
}

async fn handle_ws(ws: WebSocketUpgrade, State(state): State<Arc<AppState>>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| ws_session(socket, state))
}

async fn ws_session(mut socket: WebSocket, state: Arc<AppState>) {
    let mut rx = state.ws_tx.subscribe();

    let mut init_payload = state.build_status_payload(true).await;
    init_payload["type"] = json!("init");
    init_payload["events"] = json!(state.events.read().map(|e| e.iter().cloned().collect::<Vec<_>>()).unwrap_or_default());
    init_payload["metrics"] = state.metrics.read().map(|m| m.snapshot()).unwrap_or_else(|_| json!({}));

    if let Ok(txt) = serde_json::to_string(&init_payload)
        && socket.send(Message::Text(txt.into())).await.is_err() {
            return;
        }

    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(text) => {
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = socket.send(Message::Pong(p)).await;
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn handle_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.build_status_payload(false).await)
}

async fn handle_logs(State(state): State<Arc<AppState>>) -> Json<Value> {
    let events = state
        .events
        .read()
        .map(|e| e.iter().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    Json(json!({ "events": events }))
}

async fn handle_set_mode(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let mode = body["mode"].as_str().unwrap_or("");
    match state.llm.set_mode(mode) {
        Ok(active) => {
            state.record_event("status", format!("Operating Mode Changed to {}", active.to_uppercase()), json!({"new_mode": active}), "info", None);
            state.broadcast_health_check().await;
            (StatusCode::OK, Json(json!({"success": true, "mode": active})))
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": e}))),
    }
}

async fn handle_set_gemini_mode(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let mode = body["mode"].as_str().unwrap_or("");
    let activate_gemini = body["activate_gemini"].as_bool().unwrap_or(true);
    match state.llm.set_gemini_routing_mode(mode) {
        Ok(active) => {
            if activate_gemini {
                let _ = state.llm.set_mode("gemini");
            }
            state.record_event("status", format!("Gemini Routing Changed to {}", active.to_uppercase()), json!({"new_gemini_mode": active, "operating_mode": state.llm.get_mode()}), "info", None);
            state.broadcast_health_check().await;
            (StatusCode::OK, Json(json!({"success": true, "gemini_mode": active, "operating_mode": state.llm.get_mode()})))
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": e}))),
    }
}

async fn handle_set_gemini_thinking(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let Some(val) = body.get("thinking").and_then(|v| v.as_bool()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "'thinking' boolean is required."})));
    };
    let active = state.llm.set_gemini_thinking(val);
    state.record_event("status", format!("Gemini Thinking {}", if active { "Enabled" } else { "Disabled" }), json!({"thinking": active}), "info", None);
    state.broadcast_health_check().await;
    (StatusCode::OK, Json(json!({"success": true, "thinking": active, "gemini_mode": state.llm.get_gemini_routing_mode(), "operating_mode": state.llm.get_mode()})))
}

async fn handle_set_lm_model(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let new_model = body["model"].as_str().unwrap_or("").trim().to_string();
    if new_model.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "Model identifier cannot be empty."})));
    }
    if let Ok(mut cfg) = state.config.write() {
        cfg.lm_studio_model = new_model.clone();
    }
    let _ = persist_env_var("LM_STUDIO_MODEL", &new_model);
    state.record_event("status", format!("Local LLM Model Changed to {new_model}"), json!({"new_model": new_model, "engine": "LM Studio (Local)"}), "info", None);
    state.broadcast_health_check().await;
    (StatusCode::OK, Json(json!({"success": true, "model": new_model})))
}

async fn handle_clear_logs(State(state): State<Arc<AppState>>) -> Json<Value> {
    if let Ok(mut guard) = state.events.write() {
        guard.clear();
    }
    state.broadcast_json(&json!({"type": "logs_cleared"}));
    Json(json!({"success": true}))
}

fn sources_newer_than_exe(exe_path: &Path) -> bool {
    let Ok(exe_mtime) = std::fs::metadata(exe_path).and_then(|m| m.modified()) else {
        return false;
    };

    for root_file in ["Cargo.toml", "Cargo.lock"] {
        if let Ok(mtime) = std::fs::metadata(root_file).and_then(|m| m.modified())
            && mtime > exe_mtime
        {
            return true;
        }
    }

    let mut dirs = vec![PathBuf::from("src")];
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
            } else if let Ok(mtime) = entry.metadata().and_then(|m| m.modified())
                && mtime > exe_mtime
            {
                return true;
            }
        }
    }
    false
}

fn spawn_relaunch_helper(needs_rebuild: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let cwd = std::env::current_dir().map_err(|e| format!("current_dir failed: {e}"))?;
    let pid = std::process::id();
    let is_release = exe
        .components()
        .any(|c| c.as_os_str().eq_ignore_ascii_case("release"));

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let ps_escape = |p: &Path| p.to_string_lossy().replace('\'', "''");
        let cwd_s = ps_escape(&cwd);
        let exe_s = ps_escape(&exe);
        let build_cmd = if needs_rebuild {
            let profile_arg = if is_release { " --release" } else { "" };
            format!(
                "$cargo = if (Get-Command cargo -ErrorAction SilentlyContinue) {{ 'cargo' }} else {{ Join-Path $env:USERPROFILE '.cargo\\bin\\cargo.exe' }}; & $cargo build{profile_arg}; "
            )
        } else {
            String::new()
        };
        let script = format!(
            "Wait-Process -Id {pid} -ErrorAction SilentlyContinue; Set-Location -LiteralPath '{cwd_s}'; {build_cmd}Start-Process -FilePath '{exe_s}' -WorkingDirectory '{cwd_s}'"
        );
        std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &script])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Failed to spawn restart helper: {e}"))?;
        Ok(())
    }

    #[cfg(not(windows))]
    {
        let script = r#"
while kill -0 "$1" 2>/dev/null; do sleep 0.2; done
cd "$2" || exit 1
if [ "$4" = "1" ]; then
  if [ "$5" = "1" ]; then cargo build --release; else cargo build; fi
fi
exec "$3"
"#;
        std::process::Command::new("sh")
            .arg("-c")
            .arg(script)
            .arg("gemini-restart")
            .arg(pid.to_string())
            .arg(&cwd)
            .arg(&exe)
            .arg(if needs_rebuild { "1" } else { "0" })
            .arg(if is_release { "1" } else { "0" })
            .spawn()
            .map_err(|e| format!("Failed to spawn restart helper: {e}"))?;
        Ok(())
    }
}

async fn handle_restart(
    State(state): State<Arc<AppState>>,
    body: Option<Json<Value>>,
) -> Json<Value> {
    let refresh_files = body
        .as_ref()
        .and_then(|b| b.get("refresh").or_else(|| b.get("rebuild")).and_then(|v| v.as_bool()))
        .unwrap_or(false);
    let in_docker = Path::new("/.dockerenv").exists();
    let has_cargo = Path::new("Cargo.toml").exists() && !in_docker;
    let needs_rebuild = if refresh_files && has_cargo {
        std::env::current_exe()
            .map(|exe| sources_newer_than_exe(&exe))
            .unwrap_or(false)
    } else {
        false
    };

    let msg = if needs_rebuild {
        "Detected modified Rust source files — rebuilding and restarting bot..."
    } else if refresh_files {
        "Refreshing configuration/files and restarting bot process..."
    } else {
        "Restarting bot process..."
    };

    state.record_event(
        "status",
        if needs_rebuild {
            "Bot Rebuild & Restart Requested from Dashboard"
        } else {
            "Bot Restart Requested from Dashboard"
        },
        json!({"action": "RESTART", "refresh": refresh_files, "rebuilding": needs_rebuild}),
        "warning",
        None,
    );
    state.broadcast_json(&json!({
        "type": "restarting",
        "rebuilding": needs_rebuild,
        "message": msg,
    }));

    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(600)).await;
        if !in_docker
            && let Err(e) = spawn_relaunch_helper(needs_rebuild)
        {
            warn!("Could not spawn native relaunch helper ({e}); exiting for supervisor restart.");
        }
        std::process::exit(0);
    });

    Json(json!({
        "success": true,
        "rebuilding": needs_rebuild,
        "in_docker": in_docker,
        "message": msg,
    }))
}

async fn handle_voice_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"success": true, "voice": state.voice_snapshot()}))
}

async fn handle_set_voice_model(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let new_model = body["model"].as_str().unwrap_or("").trim().to_string();
    if new_model.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "Live model identifier cannot be empty."})));
    }
    if let Ok(mut cfg) = state.config.write() {
        cfg.gemini_live_model = new_model.clone();
    }
    let _ = persist_env_var("GEMINI_LIVE_MODEL", &new_model);
    state.record_event("status", format!("Gemini Live Model Changed to {new_model}"), json!({"new_model": new_model, "engine": "Gemini Live (Voice)"}), "info", None);
    state.notify_voice_update();
    state.broadcast_health_check().await;
    (StatusCode::OK, Json(json!({"success": true, "model": new_model, "voice": state.voice_snapshot()})))
}

async fn handle_voice_disconnect(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let gid_str = body["guild_id"].as_str().unwrap_or("").trim();
    let Ok(gid) = gid_str.parse::<u64>() else {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "Valid guild_id is required."})));
    };
    let closed = state.voice.leave_guild(gid, "Disconnected from Dashboard").await;
    state.notify_voice_update();
    if closed {
        (StatusCode::OK, Json(json!({"success": true, "voice": state.voice_snapshot()})))
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"success": false, "error": "No active voice session for that guild."})))
    }
}

async fn handle_voice_say(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let gid_str = body["guild_id"].as_str().unwrap_or("").trim();
    let message = body["message"].as_str().unwrap_or("").trim();
    let Ok(gid) = gid_str.parse::<u64>() else {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "Valid guild_id is required."})));
    };
    if message.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "Message cannot be empty."})));
    }
    if state.voice.send_text_to_guild(gid, message).await {
        (StatusCode::OK, Json(json!({"success": true})))
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"success": false, "error": "No active voice session for that guild."})))
    }
}

async fn handle_memory_info(State(state): State<Arc<AppState>>) -> Json<Value> {
    let enable_memory = state.config.read().map(|c| c.enable_memory).unwrap_or(true);
    Json(json!({
        "success": true,
        "memory": state.memory.get_stats(enable_memory),
        "db_path": state.memory.get_db_path(),
    }))
}

async fn handle_set_db_path(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let path = body["db_path"].as_str().unwrap_or("");
    match state.memory.set_db_path(path) {
        Ok(new_path) => {
            if let Ok(mut cfg) = state.config.write() {
                cfg.memory_db_path = new_path.clone();
            }
            state.broadcast_health_check().await;
            (StatusCode::OK, Json(json!({"success": true, "db_path": new_path, "memory": state.memory.get_stats(true)})))
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": e}))),
    }
}

async fn handle_masked_users(State(state): State<Arc<AppState>>) -> Json<Value> {
    let users = state.memory.get_all_masked_users();
    Json(json!({"success": true, "users": users, "count": users.len()}))
}

async fn handle_memory_update(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let user_id = body["user_id"].as_str().unwrap_or("").trim();
    if user_id.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": "user_id is required."})));
    }
    let nickname = body["nickname"].as_str();
    let facts: Vec<String> = body["facts"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let attrs: HashMap<String, String> = body["attributes"]
        .as_object()
        .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()))).collect())
        .unwrap_or_default();

    match state.memory.save_user_profile(user_id, nickname, &facts, &attrs, true) {
        Ok(profile) => {
            if let Ok(mut m) = state.metrics.write() {
                m.db_writes += 1;
            }
            state.broadcast_health_check().await;
            (StatusCode::OK, Json(json!({"success": true, "profile": profile})))
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"success": false, "error": e}))),
    }
}

async fn handle_get_filters(State(state): State<Arc<AppState>>) -> Json<Value> {
    let users = state.user_filters.get_all();
    Json(json!({
        "success": true,
        "count": users.len(),
        "users": users,
    }))
}

async fn handle_add_filter(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let uid = body["user_id"].as_str().unwrap_or("");
    let label = body["label"].as_str().unwrap_or("");
    let reason = body["reason"].as_str().unwrap_or("");
    match state.user_filters.add_user(uid, label, reason) {
        Ok(rec) => {
            state.record_event("status", format!("🚫 User Filtered: {}", rec.user_id), json!({"action": "ADD_USER_FILTER", "user": rec}), "warning", None);
            let users = state.user_filters.get_all();
            let count = users.len();
            state.broadcast_json(&json!({"type": "filter_update", "count": count, "users": users}));
            (StatusCode::OK, Json(json!({"success": true, "user": rec, "count": count})))
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"success": false, "error": e}))),
    }
}

async fn handle_remove_filter(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let uid = body["user_id"].as_str().unwrap_or("");
    if state.user_filters.remove_user(uid) {
        state.record_event("status", format!("✅ Filter Removed: Discord User {uid}"), json!({"action": "REMOVE_USER_FILTER", "user_id": uid}), "info", None);
        let users = state.user_filters.get_all();
        let count = users.len();
        state.broadcast_json(&json!({"type": "filter_update", "count": count, "users": users}));
        (StatusCode::OK, Json(json!({"success": true, "user_id": uid, "count": count})))
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"success": false, "error": format!("User ID {uid} not found in filter.")})))
    }
}

async fn handle_list_tasks(State(state): State<Arc<AppState>>) -> Json<Value> {
    let tasks = state.scheduler.list_tasks(None);
    Json(json!({
        "success": true,
        "count": tasks.len(),
        "tasks": tasks,
    }))
}

async fn handle_remove_task(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> impl IntoResponse {
    let id = body["id"].as_str().unwrap_or("").trim();
    if state.scheduler.remove_task(id) {
        state.record_event("status", format!("🗑️ Scheduled task cancelled: {id}"), json!({"action": "REMOVE_TASK", "task_id": id}), "info", None);
        (StatusCode::OK, Json(json!({"success": true, "id": id})))
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"success": false, "error": format!("Scheduled task '{id}' not found.")})))
    }
}
