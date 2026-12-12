use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use davey::{DaveSession, MediaType};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use serenity::gateway::ShardMessenger;
use serenity::model::id::{ChannelId, GuildId};
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU16;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMsg;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::config::AppConfig;
use crate::opus_codec::{Application, DEFAULT_VOIP_BITRATE_BPS, OpusDecoder, OpusEncoder};

pub const SUPPORTED_LIVE_VOICES: &[&str] = &["Aoede", "Charon", "Fenrir", "Kore", "Puck", "Zephyr"];
pub const DISCORD_SAMPLE_RATE: i32 = 48000;
pub const DISCORD_CHANNELS: usize = 2;
pub const DISCORD_FRAME_SAMPLES: usize = 960; // 20ms @ 48kHz
pub const UPSTREAM_BATCH_BYTES: usize = 2560; // 80ms @ 16kHz mono
pub const MIN_SPEECH_RMS: i32 = 45;

pub const DEFAULT_VOICE_INSTRUCTIONS: &str = "\
You are a friendly, helpful AI assistant in a live Discord voice call. \
Speak naturally and concisely in conversational sentences. \
Do not read markdown symbols, bullet formatting, code syntax, or long URLs verbatim unless explicitly asked. \
Never prefix responses with speaker tags or brackets.";

#[derive(Debug, Clone)]
pub struct VoiceServerInfo {
    pub token: String,
    pub endpoint: String,
}

#[derive(Debug)]
pub struct PendingHandshake {
    pub session_id: Option<String>,
    pub server: Option<VoiceServerInfo>,
    pub notify: Option<oneshot::Sender<(String, VoiceServerInfo)>>,
}

pub struct VoiceSessionHandle {
    pub session_id: String,
    pub guild_id: u64,
    pub guild_name: String,
    pub channel_id: u64,
    pub channel_name: String,
    pub voice_name: String,
    pub started_at: Instant,
    pub dave_ready: Arc<RwLock<bool>>,
    pub text_tx: mpsc::UnboundedSender<String>,
    pub stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    pub shard: ShardMessenger,
}

pub struct VoiceManager {
    sessions: RwLock<HashMap<u64, Arc<VoiceSessionHandle>>>,
    pending: Mutex<HashMap<u64, PendingHandshake>>,
}

impl VoiceManager {
    pub fn new() -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
        }
    }

    pub fn on_voice_state_update(&self, guild_id: u64, user_id: u64, bot_user_id: u64, session_id: String, channel_id: Option<u64>) {
        if user_id != bot_user_id {
            return;
        }
        if channel_id.is_none() {
            // Bot was disconnected externally
            let handle = self.sessions.write().ok().and_then(|mut m| m.remove(&guild_id));
            if let Some(h) = handle {
                if let Ok(mut tx) = h.stop_tx.lock() {
                    if let Some(stop) = tx.take() {
                        let _ = stop.send(());
                    }
                }
                info!("Voice session cleaned up after external disconnect in guild {guild_id}");
            }
            return;
        }
        if let Ok(mut map) = self.pending.lock() {
            let entry = map.entry(guild_id).or_insert(PendingHandshake {
                session_id: None,
                server: None,
                notify: None,
            });
            entry.session_id = Some(session_id);
            if let (Some(sid), Some(srv)) = (entry.session_id.clone(), entry.server.clone()) {
                if let Some(tx) = entry.notify.take() {
                    let _ = tx.send((sid, srv));
                }
            }
        }
    }

    pub fn on_voice_server_update(&self, guild_id: u64, token: String, endpoint: Option<String>) {
        let Some(ep) = endpoint else { return };
        if let Ok(mut map) = self.pending.lock() {
            let entry = map.entry(guild_id).or_insert(PendingHandshake {
                session_id: None,
                server: None,
                notify: None,
            });
            entry.server = Some(VoiceServerInfo { token, endpoint: ep });
            if let (Some(sid), Some(srv)) = (entry.session_id.clone(), entry.server.clone()) {
                if let Some(tx) = entry.notify.take() {
                    let _ = tx.send((sid, srv));
                }
            }
        }
    }

    pub async fn join_channel(
        self: &Arc<Self>,
        cfg: &AppConfig,
        shard: ShardMessenger,
        bot_user_id: u64,
        guild_id: GuildId,
        guild_name: String,
        channel_id: ChannelId,
        channel_name: String,
        voice_name: String,
        instructions: Option<String>,
        self_deaf: bool,
    ) -> Result<Arc<VoiceSessionHandle>, String> {
        if !cfg.gemini_configured() {
            return Err("GEMINI_API_KEY is not configured in .env".to_string());
        }

        let gid = guild_id.get();
        // Close any existing session in this guild first
        self.leave_guild(gid, "Switching voice channel").await;

        let (hs_tx, hs_rx) = oneshot::channel();
        if let Ok(mut map) = self.pending.lock() {
            map.insert(
                gid,
                PendingHandshake {
                    session_id: None,
                    server: None,
                    notify: Some(hs_tx),
                },
            );
        }

        // Request Discord Gateway voice state join
        shard.websocket_message(WsMsg::Text(
            json!({
                "op": 4,
                "d": {
                    "guild_id": gid.to_string(),
                    "channel_id": channel_id.get().to_string(),
                    "self_mute": false,
                    "self_deaf": self_deaf
                }
            })
            .to_string(),
        ));

        let (discord_session_id, server_info) =
            tokio::time::timeout(Duration::from_secs(12), hs_rx)
                .await
                .map_err(|_| "Timed out waiting for Discord voice handshake".to_string())?
                .map_err(|_| "Voice handshake channel cancelled".to_string())?;

        if let Ok(mut map) = self.pending.lock() {
            map.remove(&gid);
        }

        let (text_tx, text_rx) = mpsc::unbounded_channel();
        let (stop_tx, stop_rx) = oneshot::channel();
        let dave_ready = Arc::new(RwLock::new(false));
        let handle = Arc::new(VoiceSessionHandle {
            session_id: Uuid::new_v4().simple().to_string()[..8].to_string(),
            guild_id: gid,
            guild_name: guild_name.clone(),
            channel_id: channel_id.get(),
            channel_name: channel_name.clone(),
            voice_name: voice_name.clone(),
            started_at: Instant::now(),
            dave_ready: dave_ready.clone(),
            text_tx,
            stop_tx: Mutex::new(Some(stop_tx)),
            shard: shard.clone(),
        });

        if let Ok(mut map) = self.sessions.write() {
            map.insert(gid, handle.clone());
        }

        let cfg_clone = cfg.clone();
        let mgr_clone = self.clone();
        let handle_clone = handle.clone();
        tokio::spawn(async move {
            if let Err(e) = run_voice_bridge(
                cfg_clone,
                bot_user_id,
                gid,
                channel_id.get(),
                discord_session_id,
                server_info,
                voice_name,
                instructions.unwrap_or_default(),
                self_deaf,
                dave_ready,
                text_rx,
                stop_rx,
            )
            .await
            {
                warn!("Voice bridge ended in guild {gid}: {e}");
            }
            mgr_clone.cleanup_after_exit(gid, &handle_clone.session_id);
        });

        Ok(handle)
    }

    fn cleanup_after_exit(&self, guild_id: u64, session_id: &str) {
        if let Ok(mut map) = self.sessions.write() {
            if map.get(&guild_id).map(|h| h.session_id.as_str()) == Some(session_id) {
                map.remove(&guild_id);
            }
        }
    }

    pub async fn leave_guild(&self, guild_id: u64, reason: &str) -> bool {
        let handle = self.sessions.write().ok().and_then(|mut m| m.remove(&guild_id));
        if let Some(h) = handle {
            if let Ok(mut tx) = h.stop_tx.lock() {
                if let Some(stop) = tx.take() {
                    let _ = stop.send(());
                }
            }
            h.shard.websocket_message(WsMsg::Text(
                json!({
                    "op": 4,
                    "d": {
                        "guild_id": guild_id.to_string(),
                        "channel_id": Value::Null,
                        "self_mute": false,
                        "self_deaf": false
                    }
                })
                .to_string(),
            ));
            info!("Left voice channel in guild {guild_id} ({reason})");
            true
        } else {
            false
        }
    }

    pub async fn send_text_to_guild(&self, guild_id: u64, text: &str) -> bool {
        let handle = self.sessions.read().ok().and_then(|m| m.get(&guild_id).cloned());
        if let Some(h) = handle {
            h.text_tx.send(text.to_string()).is_ok()
        } else {
            false
        }
    }

    pub fn sessions_snapshot(&self, live_model: &str) -> Vec<Value> {
        let Ok(map) = self.sessions.read() else {
            return Vec::new();
        };
        map.values()
            .map(|h| {
                let dave = h.dave_ready.read().map(|v| *v).unwrap_or(false);
                json!({
                    "session_id": h.session_id,
                    "guild_id": h.guild_id.to_string(),
                    "guild_name": h.guild_name,
                    "channel_id": h.channel_id.to_string(),
                    "channel_name": h.channel_name,
                    "model": live_model,
                    "voice_name": h.voice_name,
                    "dave_ready": dave,
                    "uptime_secs": h.started_at.elapsed().as_secs(),
                    "participants": [],
                    "recent_turns": [],
                })
            })
            .collect()
    }
}

/// 24kHz mono i16 -> 48kHz stereo i16 with linear interpolation.
pub fn upsample_24k_mono_to_48k_stereo(pcm_24k: &[u8], prev_sample: &mut Option<i16>) -> Vec<i16> {
    let n_samples = pcm_24k.len() / 2;
    let mut out = Vec::with_capacity(n_samples * 4);
    for i in 0..n_samples {
        let cur = i16::from_le_bytes([pcm_24k[i * 2], pcm_24k[i * 2 + 1]]);
        let mid = match *prev_sample {
            Some(p) => ((p as i32 + cur as i32) / 2) as i16,
            None => cur,
        };
        out.push(mid);
        out.push(mid);
        out.push(cur);
        out.push(cur);
        *prev_sample = Some(cur);
    }
    out
}

/// 48kHz stereo i16 -> 16kHz mono i16 bytes + RMS level.
pub fn downsample_48k_stereo_to_16k_mono(pcm_48k_stereo: &[i16]) -> (Vec<u8>, i32) {
    let stereo_frames = pcm_48k_stereo.len() / 2;
    if stereo_frames < 3 {
        return (Vec::new(), 0);
    }
    let mut sum_sq: f64 = 0.0;
    let mut out = Vec::with_capacity((stereo_frames / 3) * 2);
    let mut acc: i32 = 0;
    let mut phase: usize = 0;

    for i in 0..stereo_frames {
        let l = pcm_48k_stereo[i * 2] as i32;
        let r = pcm_48k_stereo[i * 2 + 1] as i32;
        let mono = (l + r) / 2;
        sum_sq += (mono as f64) * (mono as f64);
        acc += mono;
        phase += 1;
        if phase == 3 {
            let s = (acc / 3).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            out.extend_from_slice(&s.to_le_bytes());
            acc = 0;
            phase = 0;
        }
    }
    let rms = (sum_sq / stereo_frames as f64).sqrt() as i32;
    (out, rms)
}

#[allow(clippy::too_many_arguments)]
async fn run_voice_bridge(
    cfg: AppConfig,
    bot_user_id: u64,
    guild_id: u64,
    channel_id: u64,
    discord_session_id: String,
    server: VoiceServerInfo,
    voice_name: String,
    custom_instructions: String,
    self_deaf: bool,
    dave_ready_flag: Arc<RwLock<bool>>,
    mut text_rx: mpsc::UnboundedReceiver<String>,
    mut stop_rx: oneshot::Receiver<()>,
) -> Result<(), String> {
    // 1. Connect to Discord Voice Gateway v8
    let ws_url = format!("wss://{}/?v=8", server.endpoint.trim_end_matches('/'));
    let (vws, _) = connect_async(&ws_url)
        .await
        .map_err(|e| format!("Discord voice WS connect failed: {e}"))?;
    let (mut vws_tx, mut vws_rx) = vws.split();

    // Send IDENTIFY (op 0) with max_dave_protocol_version = 1
    let identify = json!({
        "op": 0,
        "d": {
            "server_id": guild_id.to_string(),
            "user_id": bot_user_id.to_string(),
            "session_id": discord_session_id,
            "token": server.token,
            "max_dave_protocol_version": 1
        }
    });
    vws_tx
        .send(WsMsg::Text(identify.to_string().into()))
        .await
        .map_err(|e| format!("Voice identify send failed: {e}"))?;

    // Wait for HELLO (op 8) and READY (op 2)
    let mut heartbeat_ms: u64 = 15000;
    let mut my_ssrc: u32 = 0;
    let mut udp_ip = String::new();
    let mut udp_port: u16 = 0;

    while my_ssrc == 0 {
        let msg = tokio::time::timeout(Duration::from_secs(10), vws_rx.next())
            .await
            .map_err(|_| "Voice READY timeout".to_string())?
            .ok_or_else(|| "Voice WS closed before READY".to_string())?
            .map_err(|e| format!("Voice WS read error: {e}"))?;
        if let WsMsg::Text(txt) = msg {
            if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                let op = val["op"].as_u64().unwrap_or(0);
                if op == 8 {
                    heartbeat_ms = val["d"]["heartbeat_interval"].as_u64().unwrap_or(15000);
                } else if op == 2 {
                    my_ssrc = val["d"]["ssrc"].as_u64().unwrap_or(0) as u32;
                    udp_ip = val["d"]["ip"].as_str().unwrap_or("").to_string();
                    udp_port = val["d"]["port"].as_u64().unwrap_or(0) as u16;
                }
            }
        }
    }

    // 2. UDP IP Discovery
    let udp = Arc::new(UdpSocket::bind("0.0.0.0:0").await.map_err(|e| format!("UDP bind failed: {e}"))?);
    udp.connect(format!("{udp_ip}:{udp_port}"))
        .await
        .map_err(|e| format!("UDP connect failed: {e}"))?;

    let mut disc_pkt = [0u8; 74];
    disc_pkt[0..2].copy_from_slice(&1u16.to_be_bytes());
    disc_pkt[2..4].copy_from_slice(&70u16.to_be_bytes());
    disc_pkt[4..8].copy_from_slice(&my_ssrc.to_be_bytes());
    udp.send(&disc_pkt).await.map_err(|e| format!("UDP discovery send failed: {e}"))?;

    let mut disc_resp = [0u8; 74];
    let n = tokio::time::timeout(Duration::from_secs(5), udp.recv(&mut disc_resp))
        .await
        .map_err(|_| "UDP IP discovery timeout".to_string())?
        .map_err(|e| format!("UDP discovery recv failed: {e}"))?;
    if n < 74 {
        return Err("Invalid UDP discovery response".to_string());
    }
    let ip_end = disc_resp[8..72].iter().position(|&b| b == 0).unwrap_or(64);
    let my_ip = String::from_utf8_lossy(&disc_resp[8..8 + ip_end]).to_string();
    let my_port = u16::from_be_bytes([disc_resp[72], disc_resp[73]]);

    // 3. SELECT PROTOCOL (op 1)
    let select_proto = json!({
        "op": 1,
        "d": {
            "protocol": "udp",
            "data": {
                "address": my_ip,
                "port": my_port,
                "mode": "aead_xchacha20_poly1305_rtpsize"
            }
        }
    });
    vws_tx
        .send(WsMsg::Text(select_proto.to_string().into()))
        .await
        .map_err(|e| format!("Select protocol failed: {e}"))?;

    // Wait for SESSION DESCRIPTION (op 4)
    let mut secret_key = [0u8; 32];
    let mut got_key = false;
    let mut dave_proto: u16 = 0;

    while !got_key {
        let msg = tokio::time::timeout(Duration::from_secs(10), vws_rx.next())
            .await
            .map_err(|_| "SESSION DESCRIPTION timeout".to_string())?
            .ok_or_else(|| "Voice WS closed before SESSION DESCRIPTION".to_string())?
            .map_err(|e| format!("Voice WS error: {e}"))?;
        if let WsMsg::Text(txt) = msg {
            if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                if val["op"].as_u64() == Some(4) {
                    if let Some(arr) = val["d"]["secret_key"].as_array() {
                        for (i, b) in arr.iter().take(32).enumerate() {
                            secret_key[i] = b.as_u64().unwrap_or(0) as u8;
                        }
                        got_key = true;
                    }
                    dave_proto = val["d"]["dave_protocol_version"].as_u64().unwrap_or(0) as u16;
                }
            }
        }
    }

    info!("🎙️ Discord voice UDP connected (guild={guild_id}, ssrc={my_ssrc}, dave_proto={dave_proto})");

    // 4. Optional DAVE E2EE session (native Rust `davey`)
    let dave_session: Arc<Mutex<Option<DaveSession>>> = Arc::new(Mutex::new(
        NonZeroU16::new(dave_proto).and_then(|pv| DaveSession::new(pv, bot_user_id, channel_id, None).ok()),
    ));
    let key_pkg_bin: Option<Vec<u8>> = dave_session
        .lock()
        .ok()
        .and_then(|mut guard| {
            guard.as_mut().and_then(|ds| ds.create_key_package().ok()).map(|kp| {
                let mut bin = Vec::with_capacity(1 + kp.len());
                bin.push(26u8); // DAVE_MLS_KEY_PACKAGE
                bin.extend_from_slice(&kp);
                bin
            })
        });
    if let Some(bin) = key_pkg_bin {
        let _ = vws_tx.send(WsMsg::Binary(bin)).await;
    }

    // 5. Connect to Gemini Live WebSocket (`gemini-4-live`)
    let gemini_url = format!(
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={}",
        cfg.gemini_api_key
    );
    let (gws, _) = connect_async(&gemini_url)
        .await
        .map_err(|e| format!("Gemini Live WS connect failed: {e}"))?;
    let (mut gws_tx, mut gws_rx) = gws.split();

    let full_inst = if custom_instructions.trim().is_empty() {
        DEFAULT_VOICE_INSTRUCTIONS.to_string()
    } else {
        format!("{DEFAULT_VOICE_INSTRUCTIONS}\n\nAdditional instructions: {}", custom_instructions.trim())
    };
    let model_path = if cfg.gemini_live_model.starts_with("models/") {
        cfg.gemini_live_model.clone()
    } else {
        format!("models/{}", cfg.gemini_live_model)
    };
    let setup_msg = json!({
        "setup": {
            "model": model_path,
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": { "voiceName": voice_name }
                    }
                }
            },
            "systemInstruction": {
                "parts": [{"text": full_inst}]
            }
        }
    });
    gws_tx
        .send(WsMsg::Text(setup_msg.to_string().into()))
        .await
        .map_err(|e| format!("Gemini Live setup send failed: {e}"))?;
    info!("🤖 Gemini Live WebSocket connected ({model_path}, voice={voice_name})");

    // 6. Audio Playback Queue (20ms 48kHz stereo PCM frames) + Opus Encoder/Decoder
    let playback_queue: Arc<Mutex<VecDeque<Vec<i16>>>> = Arc::new(Mutex::new(VecDeque::new()));
    let ssrc_to_user: Arc<RwLock<HashMap<u32, u64>>> = Arc::new(RwLock::new(HashMap::new()));
    let (upstream_pcm_tx, mut upstream_pcm_rx) = mpsc::channel::<Vec<u8>>(128);

    // Spawn 20ms outbound RTP audio sender task
    let udp_send = udp.clone();
    let pb_q_send = playback_queue.clone();
    let dave_send = dave_session.clone();
    let cipher_send = XChaCha20Poly1305::new((&secret_key).into());
    let send_task = tokio::spawn(async move {
        let Ok(mut encoder) = OpusEncoder::new(
            DISCORD_SAMPLE_RATE,
            DISCORD_CHANNELS,
            Application::Voip,
            DEFAULT_VOIP_BITRATE_BPS,
        ) else {
            return;
        };
        let mut ticker = tokio::time::interval(Duration::from_millis(20));
        let mut seq: u16 = 0;
        let mut ts: u32 = 0;
        let mut nonce_counter: u32 = 1;
        let mut opus_buf = [0u8; 1275];

        loop {
            ticker.tick().await;
            let frame_opt = pb_q_send.lock().ok().and_then(|mut q| q.pop_front());
            let Some(pcm) = frame_opt else { continue };
            let Ok(encoded_len) = encoder.encode(&pcm, DISCORD_FRAME_SAMPLES, &mut opus_buf) else {
                continue;
            };
            let mut payload = opus_buf[..encoded_len].to_vec();

            if let Ok(mut ds_guard) = dave_send.lock() {
                if let Some(ds) = ds_guard.as_mut() {
                    if ds.is_ready() {
                        if let Ok(enc) = ds.encrypt_opus(&payload) {
                            payload = enc.into_owned();
                        }
                    }
                }
            }

            let mut header = [0u8; 12];
            header[0] = 0x80;
            header[1] = 0x78;
            header[2..4].copy_from_slice(&seq.to_be_bytes());
            header[4..8].copy_from_slice(&ts.to_be_bytes());
            header[8..12].copy_from_slice(&my_ssrc.to_be_bytes());

            let mut nonce_bytes = [0u8; 24];
            nonce_bytes[0..4].copy_from_slice(&nonce_counter.to_be_bytes());
            let nonce = XNonce::from_slice(&nonce_bytes);

            if let Ok(ct) = cipher_send.encrypt(nonce, Payload { msg: &payload, aad: &header }) {
                let mut pkt = Vec::with_capacity(12 + ct.len() + 4);
                pkt.extend_from_slice(&header);
                pkt.extend_from_slice(&ct);
                pkt.extend_from_slice(&nonce_counter.to_be_bytes());
                let _ = udp_send.send(&pkt).await;
            }

            seq = seq.wrapping_add(1);
            ts = ts.wrapping_add(DISCORD_FRAME_SAMPLES as u32);
            nonce_counter = nonce_counter.wrapping_add(1);
        }
    });

    // Spawn inbound UDP receiver & Opus+DAVE decoder task (unless self_deaf)
    let udp_recv = udp.clone();
    let dave_recv = dave_session.clone();
    let ssrc_map_recv = ssrc_to_user.clone();
    let cipher_recv = XChaCha20Poly1305::new((&secret_key).into());
    let recv_task = tokio::spawn(async move {
        if self_deaf {
            return;
        }
        let mut buf = [0u8; 2048];
        let mut decoders: HashMap<u32, OpusDecoder> = HashMap::new();
        let mut pcm_out = vec![0i16; DISCORD_FRAME_SAMPLES * DISCORD_CHANNELS];
        let mut batch: Vec<u8> = Vec::with_capacity(UPSTREAM_BATCH_BYTES * 2);

        while let Ok(n) = udp_recv.recv(&mut buf).await {
            if n < 20 || (buf[0] & 0xC0) != 0x80 || (200..=207).contains(&buf[1]) {
                continue;
            }
            let cc = (buf[0] & 0x0F) as usize;
            let has_ext = (buf[0] & 0x10) != 0;
            let ssrc = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
            let mut aad_end = 12 + 4 * cc;
            if has_ext && n >= aad_end + 4 {
                aad_end += 4;
            }
            if n <= aad_end + 20 {
                continue;
            }
            let mut nonce_bytes = [0u8; 24];
            nonce_bytes[0..4].copy_from_slice(&buf[n - 4..n]);
            let nonce = XNonce::from_slice(&nonce_bytes);

            let Ok(mut plain) = cipher_recv.decrypt(nonce, Payload { msg: &buf[aad_end..n - 4], aad: &buf[..aad_end] }) else {
                continue;
            };
            if has_ext && aad_end >= 4 {
                let ext_words = u16::from_be_bytes([buf[aad_end - 2], buf[aad_end - 1]]) as usize;
                let skip = ext_words * 4;
                if plain.len() > skip {
                    plain.drain(..skip);
                }
            }

            if let Ok(mut ds_guard) = dave_recv.lock() {
                if let Some(ds) = ds_guard.as_mut() {
                    if ds.is_ready() {
                        if let Some(uid) = ssrc_map_recv.read().ok().and_then(|m| m.get(&ssrc).copied()) {
                            if let Ok(dec) = ds.decrypt(uid, MediaType::AUDIO, &plain) {
                                plain = dec;
                            }
                        }
                    }
                }
            }

            let dec = decoders
                .entry(ssrc)
                .or_insert_with(|| OpusDecoder::new(DISCORD_SAMPLE_RATE, DISCORD_CHANNELS).expect("OpusDecoder"));
            if let Ok(samples) = dec.decode(&plain, &mut pcm_out, DISCORD_FRAME_SAMPLES) {
                let (pcm_16k, rms) = downsample_48k_stereo_to_16k_mono(&pcm_out[..samples * DISCORD_CHANNELS]);
                if rms >= MIN_SPEECH_RMS && !pcm_16k.is_empty() {
                    batch.extend_from_slice(&pcm_16k);
                    if batch.len() >= UPSTREAM_BATCH_BYTES {
                        let chunk = std::mem::take(&mut batch);
                        let _ = upstream_pcm_tx.try_send(chunk);
                    }
                }
            }
        }
    });

    // Main multiplexed loop: Voice WS heartbeats/DAVE + Gemini Live WS + /say text + stop signal
    let mut hb_interval = tokio::time::interval(Duration::from_millis(heartbeat_ms.max(5000)));
    let mut prev_sample: Option<i16> = None;
    let mut pcm_remainder: Vec<i16> = Vec::new();

    // Announce speaking state
    let _ = vws_tx
        .send(WsMsg::Text(json!({"op": 5, "d": {"speaking": 1, "delay": 0, "ssrc": my_ssrc}}).to_string().into()))
        .await;

    loop {
        tokio::select! {
            _ = &mut stop_rx => {
                info!("Stopping voice bridge for guild {guild_id}");
                break;
            }
            _ = hb_interval.tick() => {
                let nonce = chrono::Utc::now().timestamp_millis();
                let _ = vws_tx.send(WsMsg::Text(json!({"op": 3, "d": nonce}).to_string().into())).await;
            }
            Some(text_prompt) = text_rx.recv() => {
                let msg = json!({
                    "clientContent": {
                        "turns": [{"role": "user", "parts": [{"text": text_prompt}]}],
                        "turnComplete": true
                    }
                });
                let _ = gws_tx.send(WsMsg::Text(msg.to_string().into())).await;
            }
            Some(pcm_chunk) = upstream_pcm_rx.recv() => {
                let msg = json!({
                    "realtimeInput": {
                        "mediaChunks": [{
                            "mimeType": "audio/pcm;rate=16000",
                            "data": B64.encode(&pcm_chunk)
                        }]
                    }
                });
                let _ = gws_tx.send(WsMsg::Text(msg.to_string().into())).await;
            }
            Some(Ok(vmsg)) = vws_rx.next() => {
                match vmsg {
                    WsMsg::Text(txt) => {
                        if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                            let op = val["op"].as_u64().unwrap_or(0);
                            if op == 5 {
                                if let (Some(ssrc), Some(uid_s)) = (val["d"]["ssrc"].as_u64(), val["d"]["user_id"].as_str()) {
                                    if let Ok(uid) = uid_s.parse::<u64>() {
                                        if let Ok(mut map) = ssrc_to_user.write() {
                                            map.insert(ssrc as u32, uid);
                                        }
                                    }
                                }
                            } else if op == 21 || op == 22 {
                                let tid = val["d"]["transition_id"].as_u64().unwrap_or(0) as u16;
                                if op == 22 {
                                    if let Ok(g) = dave_session.lock() {
                                        if let Some(ds) = g.as_ref() {
                                            if let Ok(mut f) = dave_ready_flag.write() {
                                                *f = ds.is_ready();
                                            }
                                        }
                                    }
                                } else {
                                    let _ = vws_tx.send(WsMsg::Text(json!({"op": 23, "d": {"transition_id": tid}}).to_string())).await;
                                }
                            }
                        }
                    }
                    WsMsg::Binary(bin) => {
                        if bin.len() >= 3 {
                            let op = bin[2];
                            let payload = &bin[3..];
                            let mut out_bin: Option<Vec<u8>> = None;
                            let mut ready_tid: Option<u16> = None;
                            if let Ok(mut g) = dave_session.lock() {
                                if let Some(ds) = g.as_mut() {
                                    match op {
                                        25 => { let _ = ds.set_external_sender(payload); }
                                        27 => {
                                            if let Ok(Some(resp)) = ds.process_proposals(davey::ProposalsOperationType::APPEND, payload, None) {
                                                let mut pkt = vec![28u8];
                                                pkt.extend_from_slice(&resp.commit);
                                                if let Some(w) = resp.welcome { pkt.extend_from_slice(&w); }
                                                out_bin = Some(pkt);
                                            }
                                        }
                                        29 if payload.len() >= 2 => {
                                            let tid = u16::from_be_bytes([payload[0], payload[1]]);
                                            let _ = ds.process_commit(&payload[2..]);
                                            if let Ok(mut f) = dave_ready_flag.write() { *f = ds.is_ready(); }
                                            if tid > 0 { ready_tid = Some(tid); }
                                        }
                                        30 if payload.len() >= 2 => {
                                            let tid = u16::from_be_bytes([payload[0], payload[1]]);
                                            let _ = ds.process_welcome(&payload[2..]);
                                            if let Ok(mut f) = dave_ready_flag.write() { *f = ds.is_ready(); }
                                            if tid > 0 { ready_tid = Some(tid); }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if let Some(pkt) = out_bin {
                                let _ = vws_tx.send(WsMsg::Binary(pkt)).await;
                            }
                            if let Some(tid) = ready_tid {
                                let _ = vws_tx.send(WsMsg::Text(json!({"op": 23, "d": {"transition_id": tid}}).to_string())).await;
                            }
                        }
                    }
                    WsMsg::Close(_) => break,
                    _ => {}
                }
            }
            Some(Ok(gmsg)) = gws_rx.next() => {
                let raw_text = match gmsg {
                    WsMsg::Text(t) => Some(t.to_string()),
                    WsMsg::Binary(b) => String::from_utf8(b.to_vec()).ok(),
                    WsMsg::Close(_) => break,
                    _ => None,
                };
                if let Some(txt) = raw_text {
                    if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                        if let Some(sc) = val.get("serverContent") {
                            if sc["interrupted"].as_bool().unwrap_or(false) {
                                if let Ok(mut q) = playback_queue.lock() { q.clear(); }
                                pcm_remainder.clear();
                                prev_sample = None;
                            }
                            if let Some(parts) = sc["modelTurn"]["parts"].as_array() {
                                for p in parts {
                                    if let Some(b64) = p["inlineData"]["data"].as_str() {
                                        if let Ok(pcm_24k) = B64.decode(b64) {
                                            let stereo = upsample_24k_mono_to_48k_stereo(&pcm_24k, &mut prev_sample);
                                            pcm_remainder.extend_from_slice(&stereo);
                                            let frame_samples = DISCORD_FRAME_SAMPLES * DISCORD_CHANNELS;
                                            while pcm_remainder.len() >= frame_samples {
                                                let frame: Vec<i16> = pcm_remainder.drain(..frame_samples).collect();
                                                if let Ok(mut q) = playback_queue.lock() {
                                                    q.push_back(frame);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if sc["turnComplete"].as_bool().unwrap_or(false) {
                                let frame_samples = DISCORD_FRAME_SAMPLES * DISCORD_CHANNELS;
                                if !pcm_remainder.is_empty() {
                                    pcm_remainder.resize(frame_samples, 0);
                                    if let Ok(mut q) = playback_queue.lock() {
                                        q.push_back(std::mem::take(&mut pcm_remainder));
                                    }
                                }
                                prev_sample = None;
                                debug!("Gemini Live turn completed in guild {guild_id}");
                            }
                        }
                    }
                }
            }
        }
    }

    send_task.abort();
    recv_task.abort();
    Ok(())
}
