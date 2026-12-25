mod bot;
mod config;
mod dashboard;
mod llm;
mod memory;
mod opus_codec;
mod presence_utils;
mod scheduler;
mod search_tool;
mod semantic_memory;
mod state;
mod time_utils;
mod user_filter;
mod voice;

use serenity::all::GatewayIntents;
use tracing::{error, info};

use crate::bot::BotHandler;
use crate::config::AppConfig;
use crate::state::AppState;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,serenity=warn")),
        )
        .init();

    let cfg = AppConfig::from_env();
    if let Err(e) = cfg.validate() {
        error!("Configuration error: {e}");
        std::process::exit(1);
    }

    let token = cfg.discord_token.clone();
    let dash_host = cfg.dashboard_host.clone();
    let dash_port = cfg.dashboard_port;
    let state = AppState::new(cfg);

    dashboard::start_dashboard_server(state.clone(), &dash_host, dash_port).await?;

    let intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MEMBERS
        | GatewayIntents::GUILD_PRESENCES
        | GatewayIntents::GUILD_VOICE_STATES
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::DIRECT_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT;

    info!("🚀 Starting GeminiOnDiscord (Rust Native)...");
    let mut client = serenity::Client::builder(&token, intents)
        .event_handler(BotHandler { state })
        .await?;

    client.start().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_message_splitting_and_sanitization() {
        assert_eq!(bot::sanitize_assistant_reply("[Bot (ID: 123)]: Hello"), "Hello");
        assert_eq!(bot::split_discord_message("short", 1950), vec!["short"]);

        let mut lines = vec!["Intro".to_string(), "```rust".to_string()];
        for i in 0..80 {
            lines.push(format!("let var_{i} = {i} * 2; // padding comment to exceed discord message limit"));
        }
        lines.push("```".to_string());
        let chunks = bot::split_discord_message(&lines.join("\n"), 1950);
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(c.len() <= 2000, "chunk exceeded 2000 chars: {}", c.len());
            assert_eq!(c.matches("```").count() % 2, 0, "unbalanced code fence");
        }
    }

    #[test]
    fn test_time_and_search_helpers() {
        assert!(time_utils::is_time_query("What time is it in Tokyo?"));
        assert!(!time_utils::is_time_query("Explain ownership in Rust"));
        let (tz, label) = time_utils::resolve_timezone_from_text("Tokyo").unwrap();
        assert_eq!(tz, chrono_tz::Asia::Tokyo);
        assert_eq!(label, "Tokyo");
        assert!(time_utils::build_time_context_block("What time is it in Sydney?", None).is_some());

        assert!(search_tool::is_search_query("search online for Rust 1.100 release"));
        assert_eq!(search_tool::clean_search_query("please search online for Rust programming?"), "Rust programming");
    }

    #[test]
    fn test_memory_and_user_filters_roundtrip() {
        use base64::Engine;
        use rand::{Rng, RngCore};

        let tmp_dir = std::env::temp_dir().join(format!("gemini_rust_test_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let db_path = tmp_dir.join("test_mem.db");
        let filter_path = tmp_dir.join("test_filters.json");

        let mut rng = rand::thread_rng();
        let mut raw_key = [0u8; 32];
        rng.fill_bytes(&mut raw_key);

        let mut cfg = config::AppConfig::from_env();
        cfg.memory_db_path = db_path.to_string_lossy().into_owned();
        cfg.memory_encryption_key = base64::engine::general_purpose::URL_SAFE.encode(raw_key);

        let mem_uid = rng.gen_range(100_000_000_000_000_000u64..=999_999_999_999_999_999u64).to_string();
        let mem = memory::MemoryManager::new(&cfg);
        let mut attrs = HashMap::new();
        attrs.insert("location".to_string(), "Tokyo".to_string());
        let saved = mem
            .save_user_profile(&mem_uid, Some("Alice"), &["Likes Rust".to_string()], &attrs, false)
            .unwrap();
        assert_eq!(saved.nickname, "Alice");
        let loaded = mem.get_user_profile(&mem_uid).unwrap();
        assert_eq!(loaded.facts, vec!["Likes Rust".to_string()]);
        assert_eq!(loaded.attributes.get("location").map(String::as_str), Some("Tokyo"));
        assert!(mem.delete_user_data(&mem_uid));
        assert!(mem.get_user_profile(&mem_uid).is_none());

        let filter_uid = rng.gen_range(100_000_000_000_000_000u64..=999_999_999_999_999_999u64).to_string();
        let uf = user_filter::UserFilterManager::new(&filter_path);
        uf.add_user(&format!("<@!{filter_uid}>"), "TestUser", "spam").unwrap();
        assert!(uf.is_blocked(&filter_uid));
        assert!(uf.remove_user(&filter_uid));
        assert!(!uf.is_blocked(&filter_uid));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_voice_pcm_resampling_and_opus() {
        let mono_24k: Vec<u8> = (0..480i16).flat_map(|i| (i * 20).to_le_bytes()).collect();
        let mut prev = None;
        let stereo_48k = voice::upsample_24k_mono_to_48k_stereo(&mono_24k, &mut prev);
        assert_eq!(stereo_48k.len(), 480 * 4);

        let (mono_16k, rms) = voice::downsample_48k_stereo_to_16k_mono(&stereo_48k);
        assert_eq!(mono_16k.len(), 640);
        assert!(rms > 0);

        // Stereo encode/decode
        let mut enc = opus_codec::OpusEncoder::new(
            48000,
            2,
            opus_codec::Application::Voip,
            opus_codec::DEFAULT_VOIP_BITRATE_BPS,
        )
        .unwrap();
        let mut dec = opus_codec::OpusDecoder::new(48000, 2).unwrap();
        let mut encoded = [0u8; 1275];
        let n = enc.encode(&stereo_48k[..1920], 960, &mut encoded).unwrap();
        assert!(n > 0);
        let mut decoded = vec![0i16; 1920];
        let samples = dec.decode(&encoded[..n], &mut decoded, 960).unwrap();
        assert_eq!(samples, 960);

        // Strict slice-length enforcement (no hot-path resizing)
        assert!(enc.encode(&stereo_48k[..100], 960, &mut encoded).is_err());
        assert!(dec.decode(&encoded[..n], &mut decoded[..100], 960).is_err());

        // Mono encode/decode (verifies samples * channels indexing with channels = 1)
        let mut mono_enc = opus_codec::OpusEncoder::new(48000, 1, opus_codec::Application::Audio, 96_000).unwrap();
        let mut mono_dec = opus_codec::OpusDecoder::new(48000, 1).unwrap();
        let mono_in: Vec<i16> = (0..960i16).map(|i| i.wrapping_mul(17)).collect();
        let mn = mono_enc.encode(&mono_in, 960, &mut encoded).unwrap();
        assert!(mn > 0);
        let mut mono_out = vec![0i16; 960];
        let ms = mono_dec.decode(&encoded[..mn], &mut mono_out, 960).unwrap();
        assert_eq!(ms, 960);
    }

    #[test]
    fn test_semantic_vector_memory_roundtrip() {
        use base64::Engine;
        use rand::RngCore;

        let v_rust = semantic_memory::compute_local_embedding("Deploying Rust async Discord bot with Docker");
        let v_query = semantic_memory::compute_local_embedding("How do we deploy the Rust Discord bot in Docker?");
        let v_unrelated = semantic_memory::compute_local_embedding("Chocolate chip cookie baking recipe with butter");
        let sim_rel = semantic_memory::cosine_similarity_blob(&v_query, &semantic_memory::encode_embedding_bytes(&v_rust));
        let sim_unrel = semantic_memory::cosine_similarity_blob(&v_query, &semantic_memory::encode_embedding_bytes(&v_unrelated));
        assert!(sim_rel > sim_unrel + 0.25, "expected related similarity ({sim_rel}) >> unrelated ({sim_unrel})");

        let tmp_dir = std::env::temp_dir().join(format!("gemini_sem_test_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let db_path = tmp_dir.join("sem_mem.db");

        let mut raw_key = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut raw_key);
        let mut cfg = config::AppConfig::from_env();
        cfg.memory_db_path = db_path.to_string_lossy().into_owned();
        cfg.memory_encryption_key = base64::engine::general_purpose::URL_SAFE.encode(raw_key);

        let mem = memory::MemoryManager::new(&cfg);
        mem.store_semantic_memory(memory::SemanticMemoryInsert {
            guild_id: Some(42),
            channel_id: 100,
            user_id: "u1",
            text: "We switched the Discord bot deployment to Docker Compose with Rust 1.100",
            embedding: &v_rust,
            embedding_kind: semantic_memory::LOCAL_EMBEDDING_KIND,
        })
        .unwrap();
        mem.store_semantic_memory(memory::SemanticMemoryInsert {
            guild_id: Some(42),
            channel_id: 200,
            user_id: "u2",
            text: "Best chocolate chip cookie baking recipe uses browned butter",
            embedding: &v_unrelated,
            embedding_kind: semantic_memory::LOCAL_EMBEDDING_KIND,
        })
        .unwrap();

        let hits = mem.search_semantic_memories(memory::SemanticSearchQuery {
            guild_id: Some(42),
            user_id: "u1",
            query_embedding: &v_query,
            embedding_kind: semantic_memory::LOCAL_EMBEDDING_KIND,
            top_k: 2,
            min_score: 0.2,
        });
        assert!(!hits.is_empty());
        assert_eq!(hits[0].channel_id, "100");
        assert!(hits[0].text.contains("Docker Compose"));

        // Different guild should never see guild 42 memories
        let other_guild_hits = mem.search_semantic_memories(memory::SemanticSearchQuery {
            guild_id: Some(99),
            user_id: "u1",
            query_embedding: &v_query,
            embedding_kind: semantic_memory::LOCAL_EMBEDDING_KIND,
            top_k: 2,
            min_score: 0.2,
        });
        assert!(other_guild_hits.is_empty());

        assert!(mem.delete_user_data("u1"));
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_scheduler_parsing_feeds_and_storage() {
        assert_eq!(scheduler::parse_duration_secs("10m"), Some(600));
        assert_eq!(scheduler::parse_duration_secs("2h30m"), Some(9000));
        assert_eq!(scheduler::parse_duration_secs("daily"), Some(86_400));
        assert_eq!(scheduler::format_duration_human(3600), "1h");

        let rss_xml = r#"<rss><channel>
            <item><title><![CDATA[Rust 1.100 & Cargo Updates]]></title><link>https://example.com/rust</link><guid>g-1</guid></item>
        </channel></rss>"#;
        let rss_entries = scheduler::parse_feed_entries(rss_xml);
        assert_eq!(rss_entries.len(), 1);
        assert_eq!(rss_entries[0].title, "Rust 1.100 & Cargo Updates");
        assert_eq!(rss_entries[0].link, "https://example.com/rust");

        let atom_xml = r#"<feed>
            <entry><id>atom-1</id><title>Gemini Helium Released</title><link rel="alternate" href="https://example.com/helium"/></entry>
        </feed>"#;
        let atom_entries = scheduler::parse_feed_entries(atom_xml);
        assert_eq!(atom_entries.len(), 1);
        assert_eq!(atom_entries[0].id, "atom-1");
        assert_eq!(atom_entries[0].link, "https://example.com/helium");

        let tmp_dir = std::env::temp_dir().join(format!("gemini_sched_test_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let db_path = tmp_dir.join("sched.db");
        let sched = scheduler::TaskScheduler::new(&db_path.to_string_lossy());
        let task = sched
            .add_task(scheduler::NewTaskRequest {
                kind: "reminder".to_string(),
                guild_id: Some(77),
                channel_id: 88,
                user_id: 99,
                payload: "Check CI build".to_string(),
                delay_secs: 300,
                interval_secs: None,
            })
            .unwrap();
        assert_eq!(sched.list_tasks(Some(77)).len(), 1);
        assert!(sched.remove_task(&task.id));
        assert!(sched.list_tasks(Some(77)).is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
