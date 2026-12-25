use regex::Regex;
use serde_json::json;
use serenity::all::{
    ChannelId, Command, CommandInteraction, CommandOptionType, CreateCommand, CreateCommandOption,
    CreateEmbed, CreateEmbedFooter, CreateInteractionResponse, CreateInteractionResponseFollowup,
    CreateInteractionResponseMessage, EventHandler, Interaction, Message, Ready,
    VoiceServerUpdateEvent, VoiceState,
};
use serenity::async_trait;
use serenity::client::Context;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::llm::{ImagePayload, LlmResponse, normalize_image_bytes};
use crate::memory::{
    MemoryManager, SemanticMemoryInsert, SemanticSearchQuery, extract_heuristic_facts,
    looks_like_personal_info,
};
use crate::presence_utils::build_presence_context_block;
use crate::scheduler::{NewTaskRequest, format_duration_human, parse_duration_secs};
use crate::search_tool::{format_search_context, is_search_query, search_web};
use crate::semantic_memory::compute_embedding;
use crate::state::AppState;
use crate::time_utils::build_time_context_block;
use crate::voice::{SUPPORTED_LIVE_VOICES, VoiceJoinRequest};

pub struct BotHandler {
    pub state: Arc<AppState>,
}

pub fn sanitize_assistant_reply(text: &str) -> String {
    static RE_PREFIX: OnceLock<Regex> = OnceLock::new();
    let re = RE_PREFIX.get_or_init(|| {
        Regex::new(r"^(?:\[[^\]]*\(ID:\s*\d+\)\]:\s*|\[\s*Assistant\s*\]:\s*)").unwrap()
    });
    re.replace(text.trim(), "").trim().to_string()
}

/// Splits long Discord replies into <= max_len chunks while keeping markdown code fences balanced.
pub fn split_discord_message(text: &str, max_len: usize) -> Vec<String> {
    if text.len() <= max_len {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut open_fence: Option<String> = None;

    for line in text.lines() {
        let trimmed = line.trim_start();
        let toggles_fence = trimmed.starts_with("```");

        let reserve = if open_fence.is_some() { 8 } else { 0 };
        if !current.is_empty() && current.len() + line.len() + 1 + reserve > max_len {
            if open_fence.is_some() {
                current.push_str("\n```");
            }
            chunks.push(current);
            current = match &open_fence {
                Some(lang) => format!("```{lang}\n"),
                None => String::new(),
            };
        }

        if !current.is_empty() && !current.ends_with('\n') {
            current.push('\n');
        }
        current.push_str(line);

        if toggles_fence {
            if open_fence.is_some() {
                open_fence = None;
            } else {
                let lang = trimmed.trim_start_matches('`').trim().to_string();
                open_fence = Some(lang);
            }
        }
    }

    if !current.is_empty() {
        if open_fence.is_some() {
            current.push_str("\n```");
        }
        chunks.push(current);
    }
    if chunks.is_empty() {
        chunks.push(String::new());
    }
    chunks
}

fn format_response_footer(resp: &LlmResponse) -> String {
    let mut tags = vec![format!("{} • {}", resp.provider, resp.model)];
    if resp.was_fallback {
        tags.push("Fallback".to_string());
    }
    if resp.is_upgraded {
        tags.push("Upgraded".to_string());
    }
    format!("\n-# {}", tags.join(" | "))
}

async fn download_image_attachments(state: &AppState, msg: &Message) -> Vec<ImagePayload> {
    let mut images = Vec::new();
    for att in &msg.attachments {
        let ct = att.content_type.as_deref().unwrap_or("");
        let has_img_ext = Path::new(&att.filename)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("png")
                    || ext.eq_ignore_ascii_case("jpg")
                    || ext.eq_ignore_ascii_case("jpeg")
                    || ext.eq_ignore_ascii_case("webp")
                    || ext.eq_ignore_ascii_case("gif")
            });
        let is_img = ct.starts_with("image/") || has_img_ext;
        if !is_img || att.size > 15 * 1024 * 1024 {
            continue;
        }
        if let Ok(resp) = state.llm.http.get(&att.url).send().await
            && let Ok(bytes) = resp.bytes().await {
                match normalize_image_bytes(bytes.to_vec(), ct, &att.filename) {
                    Ok(img) => images.push(img),
                    Err(e) => warn!("Image normalization skipped for {}: {e}", att.filename),
                }
            }
    }
    images
}

struct LlmRequest<'a> {
    channel_id: u64,
    guild_id: Option<serenity::model::id::GuildId>,
    user_id: u64,
    user_name: &'a str,
    prompt: &'a str,
    images: Vec<ImagePayload>,
    force_search: bool,
}

async fn execute_llm_request(
    state: &Arc<AppState>,
    ctx: &Context,
    req: LlmRequest<'_>,
) -> Result<(LlmResponse, String), String> {
    let LlmRequest {
        channel_id,
        guild_id,
        user_id,
        user_name,
        prompt,
        images,
        force_search,
    } = req;
    let start = Instant::now();
    let req_id = Uuid::new_v4().simple().to_string()[..8].to_string();
    let cfg = state.config_snapshot();
    let uid_str = user_id.to_string();

    if let Ok(mut m) = state.metrics.write() {
        m.total_requests += 1;
    }

    state.record_event(
        "prompt",
        format!("Prompt from @{user_name}"),
        json!({
            "user": format!("{user_name} (ID: {user_id})"),
            "prompt": &prompt[..prompt.floor_char_boundary(400)],
            "image_count": images.len(),
        }),
        "info",
        Some(req_id.clone()),
    );

    // Build augmented system prompt (Memory + Time + Presence + Web Search)
    let mut sys_blocks = vec![cfg.system_prompt.clone()];
    let profile = if cfg.enable_memory {
        let p = state.memory.get_user_profile(&uid_str);
        if p.is_some() && let Ok(mut m) = state.metrics.write() {
            m.db_reads += 1;
        }
        p
    } else {
        None
    };

    if let Some(ref prof) = profile
        && let Some(mem_block) = MemoryManager::format_memory_context_block(prof, &uid_str, user_name) {
            sys_blocks.push(mem_block);
        }
    if cfg.enable_memory && cfg.enable_semantic_memory && prompt.trim().len() >= 8 {
        let (query_vec, emb_kind) = compute_embedding(&state.llm, &cfg, prompt).await;
        let hits = state.memory.search_semantic_memories(SemanticSearchQuery {
            guild_id: guild_id.map(|g| g.get()),
            user_id: &uid_str,
            query_embedding: &query_vec,
            embedding_kind: &emb_kind,
            top_k: cfg.semantic_top_k,
            min_score: MemoryManager::min_score_for_kind(&emb_kind),
        });
        if let Some(sem_block) = MemoryManager::format_semantic_context_block(&hits) {
            if let Ok(mut m) = state.metrics.write() {
                m.db_reads += 1;
            }
            state.record_event(
                "database",
                format!("🔍 Semantic Recall ({} cross-channel hit(s))", hits.len()),
                json!({
                    "operation": "READ",
                    "embedding_kind": emb_kind,
                    "hits": hits.len(),
                }),
                "info",
                Some(req_id.clone()),
            );
            sys_blocks.push(sem_block);
        }
    }
    if let Some(time_block) = build_time_context_block(prompt, profile.as_ref()) {
        if let Ok(mut m) = state.metrics.write() {
            m.tool_calls += 1;
        }
        sys_blocks.push(time_block);
    }
    if let Some(pres_block) = build_presence_context_block(ctx, guild_id, prompt, user_id) {
        if let Ok(mut m) = state.metrics.write() {
            m.tool_calls += 1;
        }
        sys_blocks.push(pres_block);
    }

    if cfg.enable_web_search && (force_search || is_search_query(prompt)) {
        let (results, err) = search_web(&state.llm.http, prompt, cfg.max_search_results, 8.0).await;
        if !results.is_empty() {
            if let Ok(mut m) = state.metrics.write() {
                m.tool_calls += 1;
            }
            state.record_event(
                "tool",
                format!("🌐 Web Search ({} results)", results.len()),
                json!({"tool_name": "web_search", "query": prompt, "count": results.len()}),
                "info",
                Some(req_id.clone()),
            );
            sys_blocks.push(format_search_context(&results, prompt));
        } else if let Some(e) = err {
            warn!("Web search returned no results: {e}");
        }
    }

    let full_system = sys_blocks.join("\n\n");

    let formatted_user = format!("[{user_name} (ID: {user_id})]: {prompt}");
    state.add_channel_message(channel_id, "user", formatted_user);
    let history = state.get_channel_history(channel_id);

    let resp = match state.llm.generate(&cfg, &history, &full_system, &images).await {
        Ok(r) => r,
        Err(e) => {
            if let Ok(mut m) = state.metrics.write() {
                m.errors += 1;
            }
            state.record_event(
                "error",
                format!("Generation failed for @{user_name}"),
                json!({"error": e}),
                "error",
                Some(req_id),
            );
            return Err(e);
        }
    };

    let duration = (start.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    if let Ok(mut m) = state.metrics.write() {
        m.record_duration(duration);
        if resp.provider.contains("LM Studio") {
            m.lm_studio_requests += 1;
        } else {
            m.gemini_requests += 1;
            if resp.is_upgraded || resp.model == cfg.gemini_flash_model {
                m.gemini_flash_calls += 1;
            } else {
                m.gemini_flash_lite_calls += 1;
            }
            if resp.is_upgraded && state.llm.get_gemini_routing_mode() == "auto" {
                m.gemini_upgrades += 1;
            }
        }
        if resp.was_fallback {
            m.fallbacks += 1;
        }
    }

    let clean = sanitize_assistant_reply(&resp.content);
    state.add_channel_message(channel_id, "assistant", clean.clone());

    if let Some(ref rt) = resp.router_thought {
        if let Ok(mut m) = state.metrics.write() {
            m.tool_calls += 1;
        }
        let router_label = if cfg.lm_studio_model.to_ascii_lowercase().contains("gemma-4-12b") {
            "Gemma 4 12B"
        } else {
            cfg.lm_studio_model.as_str()
        };
        state.record_event(
            "tool",
            format!("🧠 Model Router: {router_label} chose {}", resp.model),
            json!({
                "tool_name": "model_router",
                "router_model": cfg.lm_studio_model,
                "decision": resp.model,
                "reason": resp.upgrade_reason,
                "thought_summary": &rt[..rt.floor_char_boundary(300)],
            }),
            "info",
            Some(req_id.clone()),
        );
    }

    state.record_event(
        "completed",
        format!("Replied to @{user_name} via {} ({duration}s)", resp.model),
        json!({
            "provider": resp.provider,
            "model": resp.model,
            "duration": duration,
            "was_fallback": resp.was_fallback,
        }),
        "success",
        Some(req_id),
    );

    // Background heuristic memory capture when personal facts are detected
    if cfg.enable_memory && looks_like_personal_info(prompt) {
        let (nick, attrs, facts) = extract_heuristic_facts(prompt);
        if state
            .memory
            .save_user_profile(
                &uid_str,
                nick.as_deref().or(Some(user_name)),
                &facts,
                &attrs,
                false,
            )
            .is_ok()
            && let Ok(mut m) = state.metrics.write()
        {
            m.db_writes += 1;
        }
    }

    // Background semantic vector indexing for cross-channel recall (non-blocking)
    if cfg.enable_memory && cfg.enable_semantic_memory && prompt.trim().len() >= 6 {
        let st_clone = state.clone();
        let cfg_clone = cfg.clone();
        let gid_raw = guild_id.map(|g| g.get());
        let uid_clone = uid_str.clone();
        let summary = format!(
            "{}: {} => Assistant: {}",
            user_name,
            &prompt[..prompt.floor_char_boundary(220)],
            &clean[..clean.floor_char_boundary(280)]
        );
        tokio::spawn(async move {
            let (vec, kind) = compute_embedding(&st_clone.llm, &cfg_clone, &summary).await;
            if st_clone
                .memory
                .store_semantic_memory(SemanticMemoryInsert {
                    guild_id: gid_raw,
                    channel_id,
                    user_id: &uid_clone,
                    text: &summary,
                    embedding: &vec,
                    embedding_kind: &kind,
                })
                .is_ok()
                && let Ok(mut m) = st_clone.metrics.write()
            {
                m.db_writes += 1;
            }
        });
    }

    let full_reply = format!("{clean}{}", format_response_footer(&resp));
    Ok((resp, full_reply))
}

fn build_slash_commands() -> Vec<CreateCommand> {
    let mut voice_opt = CreateCommandOption::new(
        CommandOptionType::String,
        "voice",
        "Gemini Live voice persona",
    )
    .required(false);
    for v in SUPPORTED_LIVE_VOICES {
        voice_opt = voice_opt.add_string_choice(*v, *v);
    }

    vec![
        CreateCommand::new("ask")
            .description("Ask a question to the AI model (supports image attachments and web search)")
            .add_option(CreateCommandOption::new(CommandOptionType::String, "prompt", "Your question or message").required(true))
            .add_option(CreateCommandOption::new(CommandOptionType::Attachment, "image", "Optional image attachment").required(false)),
        CreateCommand::new("search")
            .description("Search the web online and answer with live verified results")
            .add_option(CreateCommandOption::new(CommandOptionType::String, "query", "Search query").required(true)),
        CreateCommand::new("status").description("View real-time connectivity status of LM Studio and Gemini"),
        CreateCommand::new("mode")
            .description("Switch active LLM mode")
            .add_option(
                CreateCommandOption::new(CommandOptionType::String, "mode", "Execution mode")
                    .required(true)
                    .add_string_choice("Auto (LM Studio -> Gemini fallback)", "auto")
                    .add_string_choice("LM Studio (Local only)", "lm_studio")
                    .add_string_choice("Google Gemini API", "gemini"),
            ),
        CreateCommand::new("geminimode")
            .description("Configure Gemini API routing (Smart Auto, Helium, or 3.5 Flash Lite)")
            .add_option(
                CreateCommandOption::new(CommandOptionType::String, "mode", "Gemini routing strategy")
                    .required(true)
                    .add_string_choice("Auto Upgrade (3.5 Lite <-> Helium)", "auto")
                    .add_string_choice("Gemini Helium (Locked)", "flash")
                    .add_string_choice("Gemini 3.5 Flash Lite (Locked)", "flash_lite"),
            ),
        CreateCommand::new("clear").description("Clear conversational context memory for this channel"),
        CreateCommand::new("dashboard").description("Get the link to the live Web Monitoring Dashboard"),
        CreateCommand::new("delmydata").description("Permanently delete your profile and all remembered facts"),
        CreateCommand::new("mydata").description("View what the bot currently remembers about you"),
        CreateCommand::new("remember")
            .description("Tell the bot a preference or fact to remember about you")
            .add_option(CreateCommandOption::new(CommandOptionType::String, "fact", "Fact to remember").required(true)),
        CreateCommand::new("recall")
            .description("Semantically search past cross-channel memories and facts")
            .add_option(CreateCommandOption::new(CommandOptionType::String, "query", "Topic or phrase to recall").required(true)),
        CreateCommand::new("remind")
            .description("Schedule a one-time or recurring reminder in this channel")
            .add_option(CreateCommandOption::new(CommandOptionType::String, "when", "Delay (e.g. 10m, 2h30m, 1d) or ISO timestamp").required(true))
            .add_option(CreateCommandOption::new(CommandOptionType::String, "message", "Reminder message").required(true))
            .add_option(CreateCommandOption::new(CommandOptionType::String, "repeat", "Optional repeat interval (e.g. hourly, daily, 30m)").required(false)),
        CreateCommand::new("rss")
            .description("Monitor an RSS or Atom news feed periodically in this channel")
            .add_option(
                CreateCommandOption::new(CommandOptionType::String, "action", "Feed action")
                    .required(true)
                    .add_string_choice("Add feed monitor", "add")
                    .add_string_choice("List active feeds", "list")
                    .add_string_choice("Remove feed by task ID", "remove"),
            )
            .add_option(CreateCommandOption::new(CommandOptionType::String, "url", "RSS/Atom feed URL (for add)").required(false))
            .add_option(CreateCommandOption::new(CommandOptionType::Integer, "interval_mins", "Check interval in minutes (default 30, min 5)").required(false))
            .add_option(CreateCommandOption::new(CommandOptionType::String, "task_id", "Task ID to remove (for remove)").required(false)),
        CreateCommand::new("schedule")
            .description("Schedule periodic server stats updates or manage scheduled tasks")
            .add_option(
                CreateCommandOption::new(CommandOptionType::String, "action", "Scheduler action")
                    .required(true)
                    .add_string_choice("Enable periodic server stats in this channel", "stats")
                    .add_string_choice("List all scheduled tasks", "list")
                    .add_string_choice("Remove a task by ID", "remove"),
            )
            .add_option(CreateCommandOption::new(CommandOptionType::Integer, "interval_mins", "Interval in minutes (default 60, min 5)").required(false))
            .add_option(CreateCommandOption::new(CommandOptionType::String, "task_id", "Task ID to remove").required(false)),
        CreateCommand::new("join")
            .description("Join a voice call using Gemini Live 1 (real-time two-way voice)")
            .add_option(CreateCommandOption::new(CommandOptionType::Channel, "channel", "Voice channel to join").required(false))
            .add_option(voice_opt)
            .add_option(CreateCommandOption::new(CommandOptionType::String, "instructions", "Optional custom voice instructions").required(false))
            .add_option(CreateCommandOption::new(CommandOptionType::Boolean, "deafen", "Join deafened (listen-only via /say)").required(false)),
        CreateCommand::new("leave").description("Leave the current voice call and stop the Gemini Live session"),
        CreateCommand::new("say")
            .description("Send a text prompt into the active Gemini Live 1 voice call")
            .add_option(CreateCommandOption::new(CommandOptionType::String, "message", "Prompt for the AI to speak").required(true)),
        CreateCommand::new("help").description("Show available slash commands and usage guide"),
    ]
}

async fn reply_interaction(ctx: &Context, cmd: &CommandInteraction, content: &str, ephemeral: bool) {
    let msg = CreateInteractionResponseMessage::new()
        .content(content)
        .ephemeral(ephemeral);
    let _ = cmd.create_response(&ctx.http, CreateInteractionResponse::Message(msg)).await;
}

#[async_trait]
impl EventHandler for BotHandler {
    async fn ready(&self, ctx: Context, ready: Ready) {
        info!("🤖 Logged in as {} (ID: {}) [Rust Native]", ready.user.name, ready.user.id);
        match Command::set_global_commands(&ctx.http, build_slash_commands()).await {
            Ok(cmds) => info!("✅ Registered {} global slash commands", cmds.len()),
            Err(e) => error!("Failed to register slash commands: {e}"),
        }
        self.state
            .scheduler
            .ensure_started(self.state.clone(), ctx.http.clone(), ctx.cache.clone());
        self.state.record_event(
            "status",
            format!("Bot Ready as {} (Rust Native)", ready.user.name),
            json!({"bot_id": ready.user.id.to_string(), "runtime": "rust"}),
            "success",
            None,
        );
    }

    async fn voice_state_update(&self, ctx: Context, _old: Option<VoiceState>, new: VoiceState) {
        let Some(gid) = new.guild_id else { return };
        let bot_id = ctx.cache.current_user().id.get();
        self.state.voice.on_voice_state_update(
            gid.get(),
            new.user_id.get(),
            bot_id,
            new.session_id,
            new.channel_id.map(|c| c.get()),
        );
        self.state.notify_voice_update();
    }

    async fn voice_server_update(&self, _ctx: Context, event: VoiceServerUpdateEvent) {
        if let Some(gid) = event.guild_id {
            self.state
                .voice
                .on_voice_server_update(gid.get(), event.token, event.endpoint);
        }
    }

    async fn message(&self, ctx: Context, msg: Message) {
        if msg.author.bot {
            return;
        }
        let uid_str = msg.author.id.to_string();
        if self.state.user_filters.is_blocked(&uid_str) {
            return;
        }

        let bot_id = ctx.cache.current_user().id;
        let is_dm = msg.guild_id.is_none();
        let mentions_bot = msg.mentions.iter().any(|u| u.id == bot_id);
        let replies_to_bot = msg
            .referenced_message
            .as_ref()
            .map(|r| r.author.id == bot_id)
            .unwrap_or(false);

        if !(is_dm || mentions_bot || replies_to_bot) {
            return;
        }

        let clean_prompt = msg
            .content
            .replace(&format!("<@{}>", bot_id.get()), "")
            .replace(&format!("<@!{}>", bot_id.get()), "")
            .trim()
            .to_string();

        let images = download_image_attachments(&self.state, &msg).await;
        if clean_prompt.is_empty() && images.is_empty() {
            return;
        }
        let effective_prompt = if clean_prompt.is_empty() {
            "Describe this image.".to_string()
        } else {
            clean_prompt
        };

        let _ = msg.channel_id.broadcast_typing(&ctx.http).await;
        let display_name = msg.author.global_name.as_deref().unwrap_or(&msg.author.name);

        match execute_llm_request(
            &self.state,
            &ctx,
            LlmRequest {
                channel_id: msg.channel_id.get(),
                guild_id: msg.guild_id,
                user_id: msg.author.id.get(),
                user_name: display_name,
                prompt: &effective_prompt,
                images,
                force_search: false,
            },
        )
        .await
        {
            Ok((_, reply)) => {
                for (i, chunk) in split_discord_message(&reply, 1950).into_iter().enumerate() {
                    if i == 0 {
                        let _ = msg.reply(&ctx.http, chunk).await;
                    } else {
                        let _ = msg.channel_id.say(&ctx.http, chunk).await;
                    }
                }
            }
            Err(e) => {
                let _ = msg.reply(&ctx.http, format!("❌ Error: {e}")).await;
            }
        }
    }

    async fn interaction_create(&self, ctx: Context, interaction: Interaction) {
        let Interaction::Command(cmd) = interaction else {
            return;
        };
        let uid_str = cmd.user.id.to_string();
        if self.state.user_filters.is_blocked(&uid_str) {
            return;
        }
        let user_name = cmd.user.global_name.as_deref().unwrap_or(&cmd.user.name).to_string();

        match cmd.data.name.as_str() {
            "ask" | "search" => {
                let _ = cmd.defer(&ctx.http).await;
                let force_search = cmd.data.name == "search";
                let prompt = cmd
                    .data
                    .options
                    .iter()
                    .find(|o| o.name == "prompt" || o.name == "query")
                    .and_then(|o| o.value.as_str())
                    .unwrap_or("")
                    .to_string();

                let mut images = Vec::new();
                if let Some(att_opt) = cmd.data.options.iter().find(|o| o.name == "image")
                    && let Some(att_id) = att_opt.value.as_attachment_id()
                        && let Some(att) = cmd.data.resolved.attachments.get(&att_id)
                            && let Ok(resp) = self.state.llm.http.get(&att.url).send().await
                                && let Ok(bytes) = resp.bytes().await
                                    && let Ok(img) = normalize_image_bytes(
                                        bytes.to_vec(),
                                        att.content_type.as_deref().unwrap_or(""),
                                        &att.filename,
                                    ) {
                                        images.push(img);
                                    }

                match execute_llm_request(
                    &self.state,
                    &ctx,
                    LlmRequest {
                        channel_id: cmd.channel_id.get(),
                        guild_id: cmd.guild_id,
                        user_id: cmd.user.id.get(),
                        user_name: &user_name,
                        prompt: &prompt,
                        images,
                        force_search,
                    },
                )
                .await
                {
                    Ok((_, reply)) => {
                        for chunk in split_discord_message(&reply, 1950) {
                            let _ = cmd.create_followup(&ctx.http, CreateInteractionResponseFollowup::new().content(chunk)).await;
                        }
                    }
                    Err(e) => {
                        let _ = cmd.create_followup(&ctx.http, CreateInteractionResponseFollowup::new().content(format!("❌ Error: {e}"))).await;
                    }
                }
            }
            "status" => {
                let _ = cmd.defer(&ctx.http).await;
                let cfg = self.state.config_snapshot();
                let ((lm_ok, lm_info, _), (gem_ok, gem_info, _)) = tokio::join!(
                    self.state.llm.check_lm_studio_health(&cfg),
                    self.state.llm.check_gemini_health(&cfg),
                );
                let embed = CreateEmbed::new()
                    .title("🤖 System Status (Rust Native)")
                    .field("Operating Mode", format!("`{}`", self.state.llm.get_mode()), true)
                    .field("Gemini Routing", format!("`{}`", self.state.llm.get_gemini_routing_mode()), true)
                    .field("Live Voice Model", format!("`{}`", cfg.gemini_live_model), true)
                    .field("LM Studio", if lm_ok { format!("🟢 Online (`{lm_info}`)") } else { format!("🔴 {lm_info}") }, false)
                    .field("Google Gemini", if gem_ok { format!("🟢 Ready (`{gem_info}`)") } else { "🔴 Not configured".to_string() }, false)
                    .footer(CreateEmbedFooter::new(format!("Uptime: {}", self.state.uptime_str())));
                let _ = cmd.create_followup(&ctx.http, CreateInteractionResponseFollowup::new().embed(embed)).await;
            }
            "mode" => {
                let val = cmd.data.options.first().and_then(|o| o.value.as_str()).unwrap_or("gemini");
                match self.state.llm.set_mode(val) {
                    Ok(m) => {
                        self.state.broadcast_health_check().await;
                        reply_interaction(&ctx, &cmd, &format!("⚙️ Operating mode switched to **`{m}`**."), false).await;
                    }
                    Err(e) => reply_interaction(&ctx, &cmd, &format!("❌ {e}"), true).await,
                }
            }
            "geminimode" => {
                let val = cmd.data.options.first().and_then(|o| o.value.as_str()).unwrap_or("auto");
                match self.state.llm.set_gemini_routing_mode(val) {
                    Ok(m) => {
                        let _ = self.state.llm.set_mode("gemini");
                        self.state.broadcast_health_check().await;
                        reply_interaction(&ctx, &cmd, &format!("⚡ Gemini routing switched to **`{m}`**."), false).await;
                    }
                    Err(e) => reply_interaction(&ctx, &cmd, &format!("❌ {e}"), true).await,
                }
            }
            "clear" => {
                self.state.clear_channel_history(cmd.channel_id.get());
                reply_interaction(&ctx, &cmd, "🧹 Conversation memory cleared for this channel.", false).await;
            }
            "dashboard" => {
                let (host, port) = self
                    .state
                    .config
                    .read()
                    .map(|c| (c.dashboard_host.clone(), c.dashboard_port))
                    .unwrap_or_else(|_| ("127.0.0.1".to_string(), 5000));
                let url = format!("http://{host}:{port}");
                reply_interaction(&ctx, &cmd, &format!("🌐 **Bot Monitoring Dashboard**: {url}"), false).await;
            }
            "delmydata" => {
                let deleted = self.state.memory.delete_user_data(&uid_str);
                if deleted {
                    reply_interaction(&ctx, &cmd, "🗑️ **Your encrypted memory profile has been permanently erased.**", true).await;
                } else {
                    reply_interaction(&ctx, &cmd, "ℹ️ No stored personal memory found for your account.", true).await;
                }
            }
            "mydata" => {
                if let Some(p) = self.state.memory.get_user_profile(&uid_str) {
                    let facts = if p.facts.is_empty() {
                        "*No specific facts recorded yet.*".to_string()
                    } else {
                        p.facts.iter().map(|f| format!("• {f}")).collect::<Vec<_>>().join("\n")
                    };
                    let embed = CreateEmbed::new()
                        .title("🧠 Your Encrypted Memory Profile")
                        .field("Stored Nickname", format!("`{}`", p.nickname), true)
                        .field("User ID", format!("`{uid_str}`"), true)
                        .field("Remembered Facts", &facts[..facts.floor_char_boundary(1024)], false);
                    let msg = CreateInteractionResponseMessage::new().embed(embed).ephemeral(true);
                    let _ = cmd.create_response(&ctx.http, CreateInteractionResponse::Message(msg)).await;
                } else {
                    reply_interaction(&ctx, &cmd, "ℹ️ No personal memory stored yet. Use `/remember` or chat naturally!", true).await;
                }
            }
            "remember" => {
                let fact = cmd.data.options.first().and_then(|o| o.value.as_str()).unwrap_or("").trim();
                let (nick, attrs, facts) = extract_heuristic_facts(fact);
                match self.state.memory.save_user_profile(&uid_str, nick.as_deref().or(Some(&user_name)), &facts, &attrs, false) {
                    Ok(_) => {
                        let cfg = self.state.config_snapshot();
                        if cfg.enable_semantic_memory && !fact.is_empty() {
                            let (vec, kind) = compute_embedding(&self.state.llm, &cfg, fact).await;
                            let _ = self.state.memory.store_semantic_memory(SemanticMemoryInsert {
                                guild_id: cmd.guild_id.map(|g| g.get()),
                                channel_id: cmd.channel_id.get(),
                                user_id: &uid_str,
                                text: &format!("{user_name} remembered: {fact}"),
                                embedding: &vec,
                                embedding_kind: &kind,
                            });
                        }
                        if let Ok(mut m) = self.state.metrics.write() {
                            m.db_writes += 1;
                        }
                        reply_interaction(&ctx, &cmd, &format!("💾 Saved to your encrypted & semantic memory: *{fact}*"), true).await;
                    }
                    Err(e) => reply_interaction(&ctx, &cmd, &format!("❌ Failed to save memory: {e}"), true).await,
                }
            }
            "recall" => {
                let query = cmd.data.options.first().and_then(|o| o.value.as_str()).unwrap_or("").trim();
                if query.is_empty() {
                    reply_interaction(&ctx, &cmd, "❌ Provide a topic or phrase to search.", true).await;
                    return;
                }
                let cfg = self.state.config_snapshot();
                let (qvec, kind) = compute_embedding(&self.state.llm, &cfg, query).await;
                let hits = self.state.memory.search_semantic_memories(SemanticSearchQuery {
                    guild_id: cmd.guild_id.map(|g| g.get()),
                    user_id: &uid_str,
                    query_embedding: &qvec,
                    embedding_kind: &kind,
                    top_k: 5,
                    min_score: MemoryManager::min_score_for_kind(&kind) * 0.75,
                });
                if hits.is_empty() {
                    reply_interaction(&ctx, &cmd, &format!("🔍 No semantic memories matched *{query}* yet."), true).await;
                } else {
                    let body = hits
                        .iter()
                        .enumerate()
                        .map(|(i, h)| {
                            let snip = &h.text[..h.text.floor_char_boundary(220)];
                            format!("**{}.** (<#{}> • `{:.0}%` • {})\n{}", i + 1, h.channel_id, h.score * 100.0, h.created_at, snip)
                        })
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    let embed = CreateEmbed::new()
                        .title(format!("🧠 Semantic Recall: \"{query}\""))
                        .description(&body[..body.floor_char_boundary(3800)])
                        .footer(CreateEmbedFooter::new(format!("Vector engine: {kind}")));
                    let msg = CreateInteractionResponseMessage::new().embed(embed).ephemeral(true);
                    let _ = cmd.create_response(&ctx.http, CreateInteractionResponse::Message(msg)).await;
                }
            }
            "remind" => {
                let when_raw = cmd.data.options.iter().find(|o| o.name == "when").and_then(|o| o.value.as_str()).unwrap_or("");
                let message = cmd.data.options.iter().find(|o| o.name == "message").and_then(|o| o.value.as_str()).unwrap_or("").trim();
                let repeat_raw = cmd.data.options.iter().find(|o| o.name == "repeat").and_then(|o| o.value.as_str());

                let Some(delay_secs) = parse_duration_secs(when_raw) else {
                    reply_interaction(&ctx, &cmd, "❌ Invalid `when` duration. Try `10m`, `2h30m`, `1d`, or an ISO timestamp.", true).await;
                    return;
                };
                if message.is_empty() {
                    reply_interaction(&ctx, &cmd, "❌ Reminder message cannot be empty.", true).await;
                    return;
                }
                let repeat_secs = match repeat_raw {
                    Some(r) if !r.trim().is_empty() => match parse_duration_secs(r) {
                        Some(s) if s >= 60 => Some(s),
                        _ => {
                            reply_interaction(&ctx, &cmd, "❌ `repeat` must be at least `1m` (e.g. `30m`, `hourly`, `daily`).", true).await;
                            return;
                        }
                    },
                    _ => None,
                };

                match self.state.scheduler.add_task(NewTaskRequest {
                    kind: "reminder".to_string(),
                    guild_id: cmd.guild_id.map(|g| g.get()),
                    channel_id: cmd.channel_id.get(),
                    user_id: cmd.user.id.get(),
                    payload: message.to_string(),
                    delay_secs,
                    interval_secs: repeat_secs,
                }) {
                    Ok(task) => {
                        let repeat_note = match task.interval_secs {
                            Some(iv) => format!(" (repeats every `{}`)", format_duration_human(iv)),
                            None => String::new(),
                        };
                        reply_interaction(
                            &ctx,
                            &cmd,
                            &format!(
                                "⏰ Scheduled reminder `{}` for <t:{}:R>{repeat_note}: *{}*",
                                task.id, task.next_run_epoch, task.payload
                            ),
                            false,
                        )
                        .await;
                    }
                    Err(e) => reply_interaction(&ctx, &cmd, &format!("❌ Failed to schedule reminder: {e}"), true).await,
                }
            }
            "rss" => {
                let action = cmd.data.options.iter().find(|o| o.name == "action").and_then(|o| o.value.as_str()).unwrap_or("list");
                match action {
                    "add" => {
                        let url = cmd.data.options.iter().find(|o| o.name == "url").and_then(|o| o.value.as_str()).unwrap_or("").trim();
                        if !(url.starts_with("http://") || url.starts_with("https://")) {
                            reply_interaction(&ctx, &cmd, "❌ Provide a valid `http://` or `https://` RSS/Atom feed URL.", true).await;
                            return;
                        }
                        let mins = cmd.data.options.iter().find(|o| o.name == "interval_mins").and_then(|o| o.value.as_i64()).unwrap_or(30).clamp(5, 1440) as u64;
                        match self.state.scheduler.add_task(NewTaskRequest {
                            kind: "rss".to_string(),
                            guild_id: cmd.guild_id.map(|g| g.get()),
                            channel_id: cmd.channel_id.get(),
                            user_id: cmd.user.id.get(),
                            payload: url.to_string(),
                            delay_secs: 5,
                            interval_secs: Some(mins * 60),
                        }) {
                            Ok(task) => reply_interaction(
                                &ctx,
                                &cmd,
                                &format!("📰 Monitoring RSS feed `{}` every **{}m** in <#{}>:\n{}", task.id, mins, task.channel_id, task.payload),
                                false,
                            ).await,
                            Err(e) => reply_interaction(&ctx, &cmd, &format!("❌ Failed to add RSS monitor: {e}"), true).await,
                        }
                    }
                    "remove" => {
                        let tid = cmd.data.options.iter().find(|o| o.name == "task_id").and_then(|o| o.value.as_str()).unwrap_or("").trim();
                        if self.state.scheduler.remove_task(tid) {
                            reply_interaction(&ctx, &cmd, &format!("🗑️ Removed RSS monitor `{tid}`."), false).await;
                        } else {
                            reply_interaction(&ctx, &cmd, &format!("ℹ️ No scheduled task found with ID `{tid}`."), true).await;
                        }
                    }
                    _ => {
                        let tasks: Vec<_> = self
                            .state
                            .scheduler
                            .list_tasks(cmd.guild_id.map(|g| g.get()))
                            .into_iter()
                            .filter(|t| t.kind == "rss")
                            .collect();
                        if tasks.is_empty() {
                            reply_interaction(&ctx, &cmd, "ℹ️ No RSS feeds are currently monitored here. Use `/rss add <url>`.", true).await;
                        } else {
                            let list = tasks
                                .iter()
                                .map(|t| format!("• `{}` in <#{}> (every {}) — {}", t.id, t.channel_id, format_duration_human(t.interval_secs.unwrap_or(1800)), t.payload))
                                .collect::<Vec<_>>()
                                .join("\n");
                            reply_interaction(&ctx, &cmd, &format!("**📰 Monitored RSS Feeds**\n{list}"), true).await;
                        }
                    }
                }
            }
            "schedule" => {
                let action = cmd.data.options.iter().find(|o| o.name == "action").and_then(|o| o.value.as_str()).unwrap_or("list");
                match action {
                    "stats" => {
                        let Some(gid) = cmd.guild_id else {
                            reply_interaction(&ctx, &cmd, "❌ Server stats schedules can only be created inside a server.", true).await;
                            return;
                        };
                        let mins = cmd.data.options.iter().find(|o| o.name == "interval_mins").and_then(|o| o.value.as_i64()).unwrap_or(60).clamp(5, 1440) as u64;
                        match self.state.scheduler.add_task(NewTaskRequest {
                            kind: "server_stats".to_string(),
                            guild_id: Some(gid.get()),
                            channel_id: cmd.channel_id.get(),
                            user_id: cmd.user.id.get(),
                            payload: "Periodic server stats".to_string(),
                            delay_secs: 5,
                            interval_secs: Some(mins * 60),
                        }) {
                            Ok(task) => reply_interaction(
                                &ctx,
                                &cmd,
                                &format!("📊 Scheduled periodic server stats (`{}`) every **{}m** in <#{}>.", task.id, mins, task.channel_id),
                                false,
                            ).await,
                            Err(e) => reply_interaction(&ctx, &cmd, &format!("❌ Failed to schedule stats: {e}"), true).await,
                        }
                    }
                    "remove" => {
                        let tid = cmd.data.options.iter().find(|o| o.name == "task_id").and_then(|o| o.value.as_str()).unwrap_or("").trim();
                        if self.state.scheduler.remove_task(tid) {
                            reply_interaction(&ctx, &cmd, &format!("🗑️ Cancelled scheduled task `{tid}`."), false).await;
                        } else {
                            reply_interaction(&ctx, &cmd, &format!("ℹ️ No scheduled task found with ID `{tid}`."), true).await;
                        }
                    }
                    _ => {
                        let tasks = self.state.scheduler.list_tasks(cmd.guild_id.map(|g| g.get()));
                        if tasks.is_empty() {
                            reply_interaction(&ctx, &cmd, "ℹ️ No background tasks scheduled yet. Use `/remind`, `/rss`, or `/schedule stats`.", true).await;
                        } else {
                            let list = tasks
                                .iter()
                                .map(|t| {
                                    let freq = t.interval_secs.map(|s| format!("every {}", format_duration_human(s))).unwrap_or_else(|| "one-shot".to_string());
                                    let snip = &t.payload[..t.payload.floor_char_boundary(80)];
                                    format!("• `{}` **[{}]** in <#{}> ({freq}, next <t:{}:R>) — {snip}", t.id, t.kind, t.channel_id, t.next_run_epoch)
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            reply_interaction(&ctx, &cmd, &format!("**⏰ Active Scheduled Tasks**\n{list}"), true).await;
                        }
                    }
                }
            }
            "join" => {
                let Some(gid) = cmd.guild_id else {
                    reply_interaction(&ctx, &cmd, "❌ `/join` can only be used inside a Discord server.", true).await;
                    return;
                };
                let _ = cmd.defer(&ctx.http).await;

                let explicit_channel = cmd
                    .data
                    .options
                    .iter()
                    .find(|o| o.name == "channel")
                    .and_then(|o| o.value.as_channel_id());

                let (target_ch, guild_name, ch_name) = {
                    let guild = ctx.cache.guild(gid);
                    let gname = guild.as_ref().map(|g| g.name.clone()).unwrap_or_else(|| gid.to_string());
                    let ch_id = explicit_channel.or_else(|| {
                        guild.as_ref().and_then(|g| g.voice_states.get(&cmd.user.id).and_then(|vs| vs.channel_id))
                    });
                    let cname = ch_id
                        .and_then(|cid| guild.as_ref().and_then(|g| g.channels.get(&cid).map(|c| c.name.clone())))
                        .unwrap_or_else(|| "Voice".to_string());
                    (ch_id, gname, cname)
                };

                let Some(cid): Option<ChannelId> = target_ch else {
                    let _ = cmd.create_followup(&ctx.http, CreateInteractionResponseFollowup::new().content("❌ Join a voice channel first or specify `channel`.")).await;
                    return;
                };

                let cfg = self.state.config_snapshot();
                let voice_name = cmd
                    .data
                    .options
                    .iter()
                    .find(|o| o.name == "voice")
                    .and_then(|o| o.value.as_str())
                    .unwrap_or(&cfg.gemini_live_voice)
                    .to_string();
                let instructions = cmd
                    .data
                    .options
                    .iter()
                    .find(|o| o.name == "instructions")
                    .and_then(|o| o.value.as_str())
                    .map(|s| s.to_string());
                let deafen = cmd
                    .data
                    .options
                    .iter()
                    .find(|o| o.name == "deafen")
                    .and_then(|o| o.value.as_bool())
                    .unwrap_or(false);

                let bot_id = ctx.cache.current_user().id.get();
                match self
                    .state
                    .voice
                    .join_channel(
                        &cfg,
                        VoiceJoinRequest {
                            shard: ctx.shard.clone(),
                            bot_user_id: bot_id,
                            guild_id: gid,
                            guild_name,
                            channel_id: cid,
                            channel_name: ch_name.clone(),
                            voice_name: voice_name.clone(),
                            instructions,
                            self_deaf: deafen,
                        },
                    )
                    .await
                {
                    Ok(_) => {
                        self.state.notify_voice_update();
                        let embed = CreateEmbed::new()
                            .title("🎙️ Gemini Live Voice Connected")
                            .description(format!("Connected to <#{}> with **`{}`**!", cid.get(), cfg.gemini_live_model))
                            .field("Voice Model", format!("`{}`", cfg.gemini_live_model), true)
                            .field("Voice Persona", format!("`{voice_name}`"), true);
                        let _ = cmd.create_followup(&ctx.http, CreateInteractionResponseFollowup::new().embed(embed)).await;
                    }
                    Err(e) => {
                        let _ = cmd.create_followup(&ctx.http, CreateInteractionResponseFollowup::new().content(format!("❌ Failed to join voice: {e}"))).await;
                    }
                }
            }
            "leave" => {
                let Some(gid) = cmd.guild_id else {
                    reply_interaction(&ctx, &cmd, "❌ Use `/leave` inside a server.", true).await;
                    return;
                };
                if self.state.voice.leave_guild(gid.get(), "User invoked /leave").await {
                    self.state.notify_voice_update();
                    reply_interaction(&ctx, &cmd, "👋 Disconnected from the voice channel.", false).await;
                } else {
                    reply_interaction(&ctx, &cmd, "ℹ️ Not connected to a voice channel in this server.", true).await;
                }
            }
            "say" => {
                let Some(gid) = cmd.guild_id else {
                    reply_interaction(&ctx, &cmd, "❌ Use `/say` inside a server.", true).await;
                    return;
                };
                let message = cmd.data.options.first().and_then(|o| o.value.as_str()).unwrap_or("").trim();
                if self.state.voice.send_text_to_guild(gid.get(), message).await {
                    reply_interaction(&ctx, &cmd, &format!("🗣️ Sent into active voice call: *{message}*"), false).await;
                } else {
                    reply_interaction(&ctx, &cmd, "ℹ️ No active voice call in this server. Use `/join` first.", true).await;
                }
            }
            "help" => {
                let live_model = self
                    .state
                    .config
                    .read()
                    .map(|c| c.gemini_live_model.clone())
                    .unwrap_or_else(|_| "gemini-live-1".to_string());
                let help_text = format!(
                    "**🤖 GeminiOnDiscord (Rust Native) Commands**\n\
                    • `/ask <prompt> [image]` — Ask the AI (supports vision & web search)\n\
                    • `/search <query>` — Live online web search with citations\n\
                    • `/join [channel] [voice] [instructions] [deafen]` — Join voice using `{}`\n\
                    • `/say <message>` — Speak a text prompt into the live voice call\n\
                    • `/leave` — Disconnect from the voice call\n\
                    • `/mode` / `/geminimode` — Switch local LM Studio / Gemini routing\n\
                    • `/remember` / `/recall` / `/mydata` / `/delmydata` — Encrypted & semantic memory\n\
                    • `/remind` / `/rss` / `/schedule` — Background reminders, RSS feeds & server stats\n\
                    • `/clear` / `/status` / `/dashboard` — Context & monitoring",
                    live_model
                );
                reply_interaction(&ctx, &cmd, &help_text, false).await;
            }
            _ => {}
        }
    }
}
