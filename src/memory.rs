use aes::Aes128;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE as B64_URL;
use cbc::cipher::{BlockDecryptMut, BlockEncryptMut, KeyIvInit, block_padding::Pkcs7};
use chrono::Local;
use hmac::{Hmac, Mac};
use rand::RngCore;
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use tracing::{error, info, warn};

use crate::config::{AppConfig, persist_env_var};
use crate::semantic_memory::{LOCAL_EMBEDDING_KIND, cosine_similarity_blob, encode_embedding_bytes};

const MAX_SEMANTIC_ROWS: i64 = 2500;

type HmacSha256 = Hmac<Sha256>;
type Aes128CbcEnc = cbc::Encryptor<Aes128>;
type Aes128CbcDec = cbc::Decryptor<Aes128>;

/// Pure-Rust Fernet (AES-128-CBC + HMAC-SHA256) wire-compatible with Python `cryptography.fernet.Fernet`.
struct Fernet {
    signing_key: [u8; 16],
    encryption_key: [u8; 16],
}

impl Fernet {
    fn new(key_b64: &str) -> Option<Self> {
        let raw = B64_URL.decode(key_b64.trim()).ok()?;
        if raw.len() != 32 {
            return None;
        }
        let mut signing_key = [0u8; 16];
        let mut encryption_key = [0u8; 16];
        signing_key.copy_from_slice(&raw[..16]);
        encryption_key.copy_from_slice(&raw[16..32]);
        Some(Self {
            signing_key,
            encryption_key,
        })
    }

    fn generate_key() -> String {
        let mut raw = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut raw);
        B64_URL.encode(raw)
    }

    fn encrypt(&self, plaintext: &[u8]) -> String {
        let mut iv = [0u8; 16];
        rand::thread_rng().fill_bytes(&mut iv);
        let ts = chrono::Utc::now().timestamp().max(0) as u64;
        let ct = Aes128CbcEnc::new(&self.encryption_key.into(), &iv.into())
            .encrypt_padded_vec_mut::<Pkcs7>(plaintext);

        let mut body = Vec::with_capacity(1 + 8 + 16 + ct.len() + 32);
        body.push(0x80u8);
        body.extend_from_slice(&ts.to_be_bytes());
        body.extend_from_slice(&iv);
        body.extend_from_slice(&ct);

        let mut mac = HmacSha256::new_from_slice(&self.signing_key).expect("HMAC key");
        mac.update(&body);
        body.extend_from_slice(&mac.finalize().into_bytes());
        B64_URL.encode(body)
    }

    fn decrypt(&self, token_b64: &str) -> Result<Vec<u8>, ()> {
        let raw = B64_URL.decode(token_b64.trim()).map_err(|_| ())?;
        if raw.len() < 1 + 8 + 16 + 16 + 32 || raw[0] != 0x80 {
            return Err(());
        }
        let mac_start = raw.len() - 32;
        let mut mac = HmacSha256::new_from_slice(&self.signing_key).map_err(|_| ())?;
        mac.update(&raw[..mac_start]);
        mac.verify_slice(&raw[mac_start..]).map_err(|_| ())?;

        let iv: [u8; 16] = raw[9..25].try_into().map_err(|_| ())?;
        let ct = &raw[25..mac_start];
        Aes128CbcDec::new(&self.encryption_key.into(), &iv.into())
            .decrypt_padded_vec_mut::<Pkcs7>(ct)
            .map_err(|_| ())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserProfile {
    pub user_id: String,
    pub nickname: String,
    pub facts: Vec<String>,
    pub attributes: HashMap<String, String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskedUserRecord {
    pub user_id: String,
    pub masked_id: String,
    pub nickname: String,
    pub attributes: HashMap<String, String>,
    pub facts: Vec<String>,
    pub fact_count: usize,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryStats {
    pub enabled: bool,
    pub db_path: String,
    pub db_size_kb: f64,
    pub profiles_count: usize,
    pub memories_count: usize,
    pub total_facts: usize,
    pub semantic_vectors_count: usize,
    pub encryption: &'static str,
}

#[derive(Debug, Clone)]
pub struct SemanticMemoryInsert<'a> {
    pub guild_id: Option<u64>,
    pub channel_id: u64,
    pub user_id: &'a str,
    pub text: &'a str,
    pub embedding: &'a [f32],
    pub embedding_kind: &'a str,
}

#[derive(Debug, Clone)]
pub struct SemanticSearchQuery<'a> {
    pub guild_id: Option<u64>,
    pub user_id: &'a str,
    pub query_embedding: &'a [f32],
    pub embedding_kind: &'a str,
    pub top_k: usize,
    pub min_score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SemanticHit {
    pub channel_id: String,
    pub user_id: String,
    pub text: String,
    pub score: f32,
    pub created_at: String,
}

struct MemoryDb {
    path: String,
    conn: Option<Connection>,
}

pub struct MemoryManager {
    db: Mutex<MemoryDb>,
    fernet: Fernet,
}

impl MemoryManager {
    pub fn new(cfg: &AppConfig) -> Self {
        let key = Self::load_or_create_key(&cfg.memory_encryption_key);
        let fernet = Fernet::new(&key).expect("Invalid Fernet encryption key");
        let mgr = Self {
            db: Mutex::new(MemoryDb {
                path: cfg.memory_db_path.clone(),
                conn: None,
            }),
            fernet,
        };
        mgr.init_db();
        mgr
    }

    fn load_or_create_key(env_key: &str) -> String {
        if !env_key.trim().is_empty() && Fernet::new(env_key.trim()).is_some() {
            return env_key.trim().to_string();
        }
        let key_path = Path::new(".memory_key");
        if key_path.exists()
            && let Ok(raw) = fs::read_to_string(key_path) {
                let trimmed = raw.trim();
                if Fernet::new(trimmed).is_some() {
                    return trimmed.to_string();
                }
            }
        let generated = Fernet::generate_key();
        let _ = fs::write(key_path, &generated);
        generated
    }

    fn open_new_conn(path: &str) -> Result<Connection, String> {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        let conn = Connection::open(path).map_err(|e| format!("SQLite open failed: {e}"))?;
        let _ = conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;",
        );
        Ok(conn)
    }

    fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> Result<T, String>) -> Result<T, String> {
        let mut guard = self.db.lock().map_err(|_| "DB lock poisoned".to_string())?;
        if guard.conn.is_none() {
            guard.conn = Some(Self::open_new_conn(&guard.path)?);
        }
        let conn = guard.conn.as_ref().expect("connection initialized");
        f(conn)
    }

    fn init_db(&self) {
        let res = self.with_conn(|conn| {
            let schema = "
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    plain_nickname TEXT,
                    encrypted_nickname BLOB NOT NULL,
                    encrypted_facts BLOB NOT NULL,
                    encrypted_metadata BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_user_profiles_plain_nick ON user_profiles(plain_nickname);
                CREATE TABLE IF NOT EXISTS user_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    encrypted_content BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES user_profiles(user_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_user_memories_uid ON user_memories(user_id);
                CREATE TABLE IF NOT EXISTS semantic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    encrypted_text BLOB NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_kind TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_semantic_scope ON semantic_memories(guild_id, embedding_kind, id DESC);
                CREATE INDEX IF NOT EXISTS idx_semantic_uid ON semantic_memories(user_id);
            ";
            conn.execute_batch(schema)
                .map_err(|e| format!("Failed to initialize user_memory schema: {e}"))
        });
        match res {
            Ok(()) => {
                let path = self.get_db_path();
                info!("🧠 Encrypted User Memory initialized at {path}");
            }
            Err(e) => error!("{e}"),
        }
    }

    fn encrypt_str(&self, text: &str) -> Vec<u8> {
        self.fernet.encrypt(text.as_bytes()).into_bytes()
    }

    fn decrypt_str(&self, blob: &[u8]) -> String {
        if blob.is_empty() {
            return String::new();
        }
        let Ok(token) = std::str::from_utf8(blob) else {
            return String::new();
        };
        match self.fernet.decrypt(token) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(_) => {
                warn!("Failed to decrypt memory field (InvalidToken)");
                String::new()
            }
        }
    }

    fn encrypt_json<T: Serialize>(&self, val: &T) -> Vec<u8> {
        let s = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
        self.encrypt_str(&s)
    }

    fn decrypt_facts(&self, blob: &[u8]) -> Vec<String> {
        let s = self.decrypt_str(blob);
        serde_json::from_str::<Vec<String>>(&s).unwrap_or_default()
    }

    fn decrypt_metadata(&self, blob: &[u8]) -> HashMap<String, String> {
        let s = self.decrypt_str(blob);
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&s) {
            if let Some(attrs) = val.get("attributes").and_then(|v| v.as_object()) {
                return attrs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string())))
                    .collect();
            }
            if let Some(obj) = val.as_object() {
                return obj
                    .iter()
                    .filter(|(k, _)| k.as_str() != "attributes")
                    .map(|(k, v)| (k.clone(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string())))
                    .collect();
            }
        }
        HashMap::new()
    }

    pub fn get_db_path(&self) -> String {
        self.db
            .lock()
            .map(|g| g.path.clone())
            .unwrap_or_else(|_| "user_memory.db".to_string())
    }

    pub fn set_db_path(&self, new_path: &str) -> Result<String, String> {
        let trimmed = new_path.trim();
        if trimmed.is_empty() {
            return Err("Database path cannot be empty.".to_string());
        }
        {
            let mut guard = self.db.lock().map_err(|_| "Lock poisoned")?;
            guard.path = trimmed.to_string();
            guard.conn = None;
        }
        self.init_db();
        let _ = persist_env_var("MEMORY_DB_PATH", trimmed);
        Ok(trimmed.to_string())
    }

    fn get_user_profile_with_conn(&self, conn: &Connection, user_id: &str) -> Option<UserProfile> {
        let mut stmt = conn
            .prepare_cached(
                "SELECT plain_nickname, encrypted_nickname, encrypted_facts, encrypted_metadata, created_at, updated_at FROM user_profiles WHERE user_id = ?1",
            )
            .ok()?;
        let row = stmt
            .query_row(params![user_id], |r| {
                let plain: Option<String> = r.get(0)?;
                let enc_nick: Vec<u8> = r.get(1)?;
                let enc_facts: Vec<u8> = r.get(2)?;
                let enc_meta: Vec<u8> = r.get(3)?;
                let created_at: String = r.get(4)?;
                let updated_at: String = r.get(5)?;
                Ok((plain, enc_nick, enc_facts, enc_meta, created_at, updated_at))
            })
            .optional()
            .ok()??;

        let decrypted_nick = self.decrypt_str(&row.1);
        let nickname = if !decrypted_nick.is_empty() {
            decrypted_nick
        } else {
            row.0.unwrap_or_default()
        };

        Some(UserProfile {
            user_id: user_id.to_string(),
            nickname,
            facts: self.decrypt_facts(&row.2),
            attributes: self.decrypt_metadata(&row.3),
            created_at: row.4,
            updated_at: row.5,
        })
    }

    pub fn get_user_profile(&self, user_id: &str) -> Option<UserProfile> {
        self.with_conn(|conn| Ok(self.get_user_profile_with_conn(conn, user_id)))
            .ok()
            .flatten()
    }

    pub fn save_user_profile(
        &self,
        user_id: &str,
        nickname: Option<&str>,
        new_facts: &[String],
        new_attrs: &HashMap<String, String>,
        replace_all: bool,
    ) -> Result<UserProfile, String> {
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        self.with_conn(|conn| {
            let existing = self.get_user_profile_with_conn(conn, user_id);

            let mut final_nick = existing
                .as_ref()
                .map(|p| p.nickname.clone())
                .unwrap_or_default();
            if let Some(n) = nickname
                && !n.trim().is_empty() {
                    final_nick = n.trim().to_string();
                }
            if final_nick.is_empty() {
                final_nick = format!("User_{user_id}");
            }

            let mut final_facts = if replace_all {
                Vec::new()
            } else {
                existing.as_ref().map(|p| p.facts.clone()).unwrap_or_default()
            };
            for f in new_facts {
                let clean = f.trim();
                if !clean.is_empty() && !final_facts.iter().any(|x| x.eq_ignore_ascii_case(clean)) {
                    final_facts.push(clean.to_string());
                }
            }

            let mut final_attrs = if replace_all {
                HashMap::new()
            } else {
                existing.as_ref().map(|p| p.attributes.clone()).unwrap_or_default()
            };
            for (k, v) in new_attrs {
                let ck = k.trim();
                let cv = v.trim();
                if !ck.is_empty() && !cv.is_empty() {
                    final_attrs.insert(ck.to_string(), cv.to_string());
                }
            }

            let created_at = existing
                .as_ref()
                .map(|p| p.created_at.clone())
                .unwrap_or_else(|| now.clone());

            let enc_nick = self.encrypt_str(&final_nick);
            let enc_facts = self.encrypt_json(&final_facts);
            let meta_obj = serde_json::json!({ "attributes": &final_attrs });
            let enc_meta = self.encrypt_json(&meta_obj);

            let tx = conn
                .unchecked_transaction()
                .map_err(|e| format!("Failed to start transaction: {e}"))?;
            {
                let mut upsert = tx
                    .prepare_cached(
                        "INSERT INTO user_profiles (user_id, plain_nickname, encrypted_nickname, encrypted_facts, encrypted_metadata, created_at, updated_at)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                         ON CONFLICT(user_id) DO UPDATE SET
                           plain_nickname = excluded.plain_nickname,
                           encrypted_nickname = excluded.encrypted_nickname,
                           encrypted_facts = excluded.encrypted_facts,
                           encrypted_metadata = excluded.encrypted_metadata,
                           updated_at = excluded.updated_at",
                    )
                    .map_err(|e| format!("Failed to prepare profile upsert: {e}"))?;
                upsert
                    .execute(params![user_id, final_nick, enc_nick, enc_facts, enc_meta, created_at, now])
                    .map_err(|e| format!("Failed to save profile: {e}"))?;

                if !new_facts.is_empty() {
                    let mut ins_mem = tx
                        .prepare_cached(
                            "INSERT INTO user_memories (user_id, category, encrypted_content, created_at) VALUES (?1, ?2, ?3, ?4)",
                        )
                        .map_err(|e| format!("Failed to prepare memory insert: {e}"))?;
                    for f in new_facts {
                        let clean = f.trim();
                        if !clean.is_empty() {
                            let enc = self.encrypt_str(clean);
                            let _ = ins_mem.execute(params![user_id, "fact", enc, now]);
                        }
                    }
                }
            }
            tx.commit().map_err(|e| format!("Failed to commit profile transaction: {e}"))?;

            info!(
                "💾 Updated memory in encrypted .db for user {} (nick='{}', {} attrs, {} facts)",
                user_id,
                final_nick,
                final_attrs.len(),
                final_facts.len()
            );

            Ok(UserProfile {
                user_id: user_id.to_string(),
                nickname: final_nick,
                facts: final_facts,
                attributes: final_attrs,
                created_at,
                updated_at: now,
            })
        })
    }

    pub fn delete_user_data(&self, user_id: &str) -> bool {
        let changed = self
            .with_conn(|conn| {
                let _ = conn.execute("DELETE FROM user_memories WHERE user_id = ?1", params![user_id]);
                let sem_del = conn
                    .execute("DELETE FROM semantic_memories WHERE user_id = ?1", params![user_id])
                    .unwrap_or(0);
                let prof_del = conn
                    .execute("DELETE FROM user_profiles WHERE user_id = ?1", params![user_id])
                    .unwrap_or(0);
                Ok(prof_del + sem_del)
            })
            .unwrap_or(0);
        if changed > 0 {
            info!("🗑️ User data permanently erased for user_id={user_id} from .db");
        }
        changed > 0
    }

    pub fn store_semantic_memory(&self, entry: SemanticMemoryInsert<'_>) -> Result<(), String> {
        let clean = entry.text.trim();
        if clean.is_empty() || entry.embedding.is_empty() {
            return Ok(());
        }
        let guild_scope = entry
            .guild_id
            .map(|g| g.to_string())
            .unwrap_or_else(|| "dm".to_string());
        let channel_s = entry.channel_id.to_string();
        let enc_text = self.encrypt_str(clean);
        let blob = encode_embedding_bytes(entry.embedding);
        let dim = entry.embedding.len() as i64;
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();

        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare_cached(
                    "INSERT INTO semantic_memories (guild_id, channel_id, user_id, encrypted_text, embedding, embedding_dim, embedding_kind, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                )
                .map_err(|e| format!("Failed to prepare semantic insert: {e}"))?;
            stmt.execute(params![
                guild_scope,
                channel_s,
                entry.user_id,
                enc_text,
                blob,
                dim,
                entry.embedding_kind,
                now
            ])
            .map_err(|e| format!("Failed to insert semantic memory: {e}"))?;

            // Keep semantic table bounded so disk & scan latency remain tiny
            let _ = conn.execute(
                "DELETE FROM semantic_memories WHERE id NOT IN (SELECT id FROM semantic_memories ORDER BY id DESC LIMIT ?1)",
                params![MAX_SEMANTIC_ROWS],
            );
            Ok(())
        })
    }

    pub fn search_semantic_memories(&self, q: SemanticSearchQuery<'_>) -> Vec<SemanticHit> {
        if q.query_embedding.is_empty() || q.top_k == 0 {
            return Vec::new();
        }
        let guild_scope = q
            .guild_id
            .map(|g| g.to_string())
            .unwrap_or_else(|| "dm".to_string());
        let is_dm = q.guild_id.is_none();
        let dim = q.query_embedding.len() as i64;

        self.with_conn(|conn| {
            // Only decrypt the top-K winning rows; scan compact float32 BLOBs directly
            let mut scored: Vec<(f32, String, String, Vec<u8>, String)> = Vec::new();
            let mut rank_idx: usize = 0;

            let sql = if is_dm {
                "SELECT channel_id, user_id, encrypted_text, embedding, created_at
                 FROM semantic_memories
                 WHERE guild_id = ?1 AND user_id = ?2 AND embedding_kind = ?3 AND embedding_dim = ?4
                 ORDER BY id DESC LIMIT 1500"
            } else {
                "SELECT channel_id, user_id, encrypted_text, embedding, created_at
                 FROM semantic_memories
                 WHERE guild_id = ?1 AND embedding_kind = ?2 AND embedding_dim = ?3
                 ORDER BY id DESC LIMIT 1500"
            };

            let mut stmt = conn.prepare_cached(sql).map_err(|e| e.to_string())?;
            let mapper = |r: &rusqlite::Row<'_>| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                    r.get::<_, Vec<u8>>(3)?,
                    r.get::<_, String>(4)?,
                ))
            };

            let mut process_row = |ch: String, uid: String, enc: Vec<u8>, emb: Vec<u8>, ts: String| {
                let raw_sim = cosine_similarity_blob(q.query_embedding, &emb);
                rank_idx += 1;
                if raw_sim >= q.min_score {
                    // Subtle recency tie-breaker (up to +0.025 for newest memories)
                    let recency_bonus = 0.025 / (1.0 + (rank_idx as f32) * 0.05);
                    scored.push((raw_sim + recency_bonus, ch, uid, enc, ts));
                }
            };

            if is_dm {
                let rows = stmt
                    .query_map(params![guild_scope, q.user_id, q.embedding_kind, dim], mapper)
                    .map_err(|e| e.to_string())?;
                for row in rows.flatten() {
                    process_row(row.0, row.1, row.2, row.3, row.4);
                }
            } else {
                let rows = stmt
                    .query_map(params![guild_scope, q.embedding_kind, dim], mapper)
                    .map_err(|e| e.to_string())?;
                for row in rows.flatten() {
                    process_row(row.0, row.1, row.2, row.3, row.4);
                }
            }

            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut hits = Vec::with_capacity(q.top_k);
            for (score, channel_id, user_id, enc_text, created_at) in scored.into_iter().take(q.top_k) {
                let text = self.decrypt_str(&enc_text);
                if !text.is_empty() {
                    hits.push(SemanticHit {
                        channel_id,
                        user_id,
                        text,
                        score: score.min(1.0),
                        created_at,
                    });
                }
            }
            Ok(hits)
        })
        .unwrap_or_default()
    }

    pub fn min_score_for_kind(embedding_kind: &str) -> f32 {
        if embedding_kind == LOCAL_EMBEDDING_KIND {
            0.22
        } else {
            0.42
        }
    }

    pub fn format_semantic_context_block(hits: &[SemanticHit]) -> Option<String> {
        if hits.is_empty() {
            return None;
        }
        let mut lines = vec![
            "--- SEMANTICALLY RECALLED CROSS-CHANNEL MEMORIES ---".to_string(),
            "Relevant excerpts recalled from past conversations (use naturally if helpful):".to_string(),
        ];
        for h in hits {
            lines.push(format!(
                "- [Channel <#{}> | {} | sim={:.2}] {}",
                h.channel_id, h.created_at, h.score, h.text
            ));
        }
        lines.push("--- END RECALLED MEMORIES ---".to_string());
        Some(lines.join("\n"))
    }

    pub fn mask_user_id(uid: &str) -> String {
        let chars: Vec<char> = uid.chars().collect();
        if chars.len() <= 6 {
            return "***".to_string();
        }
        let prefix: String = chars[..3].iter().collect();
        let suffix: String = chars[chars.len() - 3..].iter().collect();
        format!("{prefix}***{suffix}")
    }

    pub fn get_all_masked_users(&self) -> Vec<MaskedUserRecord> {
        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT user_id, plain_nickname, encrypted_nickname, encrypted_facts, encrypted_metadata, created_at, updated_at
                     FROM user_profiles ORDER BY updated_at DESC",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, Vec<u8>>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                        r.get::<_, Vec<u8>>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                    ))
                })
                .map_err(|e| e.to_string())?;

            let mut out = Vec::new();
            for item in rows.flatten() {
                let dec_nick = self.decrypt_str(&item.2);
                let nick = if !dec_nick.is_empty() {
                    dec_nick
                } else {
                    item.1.unwrap_or_else(|| format!("User_{}", item.0))
                };
                let facts = self.decrypt_facts(&item.3);
                let attrs = self.decrypt_metadata(&item.4);
                out.push(MaskedUserRecord {
                    masked_id: Self::mask_user_id(&item.0),
                    user_id: item.0,
                    nickname: nick,
                    fact_count: facts.len(),
                    attributes: attrs,
                    facts,
                    created_at: item.5,
                    updated_at: item.6,
                });
            }
            Ok(out)
        })
        .unwrap_or_default()
    }

    pub fn get_stats(&self, enabled: bool) -> MemoryStats {
        let db_path = self.get_db_path();
        let db_size_kb = fs::metadata(&db_path)
            .map(|m| ((m.len() as f64) / 1024.0 * 100.0).round() / 100.0)
            .unwrap_or(0.0);

        let (profiles_count, memories_count, total_facts, semantic_vectors_count) = self
            .with_conn(|conn| {
                let profiles_count = conn
                    .query_row("SELECT COUNT(*) FROM user_profiles", [], |r| r.get::<_, i64>(0))
                    .unwrap_or(0) as usize;
                let memories_count = conn
                    .query_row("SELECT COUNT(*) FROM user_memories", [], |r| r.get::<_, i64>(0))
                    .unwrap_or(0) as usize;
                let semantic_vectors_count = conn
                    .query_row("SELECT COUNT(*) FROM semantic_memories", [], |r| r.get::<_, i64>(0))
                    .unwrap_or(0) as usize;
                let mut total_facts = 0usize;
                if let Ok(mut stmt) = conn.prepare_cached("SELECT encrypted_facts FROM user_profiles")
                    && let Ok(rows) = stmt.query_map([], |r| r.get::<_, Vec<u8>>(0)) {
                        for blob in rows.flatten() {
                            total_facts += self.decrypt_facts(&blob).len();
                        }
                    }
                Ok((profiles_count, memories_count, total_facts, semantic_vectors_count))
            })
            .unwrap_or((0, 0, 0, 0));

        MemoryStats {
            enabled,
            db_path,
            db_size_kb,
            profiles_count,
            memories_count,
            total_facts,
            semantic_vectors_count,
            encryption: "AES-128-CBC + HMAC-SHA256 (Fernet)",
        }
    }

    pub fn format_memory_context_block(profile: &UserProfile, user_id: &str, display_name: &str) -> Option<String> {
        if profile.facts.is_empty() && profile.attributes.is_empty() && profile.nickname.is_empty() {
            return None;
        }
        let mut lines = vec![
            format!("--- ENCRYPTED USER MEMORY PROFILE FOR {display_name} (ID: {user_id}) ---"),
            format!("Stored Nickname: {}", profile.nickname),
        ];
        if !profile.attributes.is_empty() {
            lines.push("Known Attributes:".to_string());
            for (k, v) in &profile.attributes {
                lines.push(format!("  - {k}: {v}"));
            }
        }
        if !profile.facts.is_empty() {
            lines.push("Remembered Facts:".to_string());
            for f in &profile.facts {
                lines.push(format!("  - {f}"));
            }
        }
        lines.push("--- END USER MEMORY PROFILE ---".to_string());
        Some(lines.join("\n"))
    }

    #[allow(dead_code)]
    pub fn build_memory_context_block(&self, user_id: &str, display_name: &str) -> Option<String> {
        let profile = self.get_user_profile(user_id)?;
        Self::format_memory_context_block(&profile, user_id, display_name)
    }
}

pub fn looks_like_personal_info(text: &str) -> bool {
    static RE_PERSONAL: OnceLock<Regex> = OnceLock::new();
    let re = RE_PERSONAL.get_or_init(|| {
        Regex::new(r"(?i)\b(?:i am|i'm|my name is|i live in|i work (?:as|at|in)|i prefer|i like|i love|i dislike|i hate|my favorite|call me|remember (?:that|this)?|don't forget|my job is|my hobby is|my timezone is|i speak|my pet)\b").unwrap()
    });
    re.is_match(text)
}

pub fn extract_heuristic_facts(text: &str) -> (Option<String>, HashMap<String, String>, Vec<String>) {
    static RE_NAME: OnceLock<Regex> = OnceLock::new();
    static RE_LIVE: OnceLock<Regex> = OnceLock::new();
    let re_name = RE_NAME.get_or_init(|| Regex::new(r"(?i)(?:my name is|call me)\s+([A-Za-z][A-Za-z0-9 _-]{1,24})").unwrap());
    let re_live = RE_LIVE.get_or_init(|| Regex::new(r"(?i)i live in\s+([A-Za-z][A-Za-z0-9 ,_-]{1,40})").unwrap());

    let mut nick = None;
    let mut attrs = HashMap::new();
    let mut facts = Vec::new();

    if let Some(c) = re_name.captures(text) {
        let n = c[1].trim().trim_end_matches(['.', ',', '!']).to_string();
        if !n.is_empty() {
            nick = Some(n);
        }
    }
    if let Some(c) = re_live.captures(text) {
        let loc = c[1].trim().trim_end_matches(['.', ',', '!']).to_string();
        if !loc.is_empty() {
            attrs.insert("location".to_string(), loc);
        }
    }
    let clean = text.trim();
    if !clean.is_empty() && clean.len() <= 240 {
        facts.push(clean.to_string());
    }
    (nick, attrs, facts)
}
