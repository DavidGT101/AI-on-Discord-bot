use chrono::Local;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::RwLock;
use tracing::{error, info};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilteredUserRecord {
    pub user_id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub added_at: String,
}

pub struct UserFilterManager {
    filter_file: PathBuf,
    blocked: RwLock<HashMap<String, FilteredUserRecord>>,
}

impl UserFilterManager {
    pub fn new(filter_file: impl Into<PathBuf>) -> Self {
        let mgr = Self {
            filter_file: filter_file.into(),
            blocked: RwLock::new(HashMap::new()),
        };
        mgr.load();
        mgr
    }

    pub fn normalize_user_id_str(raw: &str) -> &str {
        let s = raw.trim();
        if s.starts_with("<@") && s.ends_with('>') {
            s.trim_matches(|c| c == '<' || c == '>' || c == '@' || c == '!').trim()
        } else {
            s
        }
    }

    pub fn normalize_user_id(raw: &str) -> String {
        Self::normalize_user_id_str(raw).to_string()
    }

    fn load(&self) {
        if !self.filter_file.exists() {
            self.save_map(&HashMap::new());
            return;
        }
        let Ok(raw) = fs::read_to_string(&self.filter_file) else {
            return;
        };
        let mut map = HashMap::new();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(obj) = val.as_object() {
                for (k, v) in obj {
                    let clean = Self::normalize_user_id(k);
                    if clean.is_empty() {
                        continue;
                    }
                    if let Ok(mut rec) = serde_json::from_value::<FilteredUserRecord>(v.clone()) {
                        if rec.user_id.is_empty() {
                            rec.user_id = clean.clone();
                        }
                        map.insert(clean, rec);
                    }
                }
            } else if let Some(arr) = val.as_array() {
                for item in arr {
                    if let Some(uid) = item.as_str() {
                        let clean = Self::normalize_user_id(uid);
                        if !clean.is_empty() {
                            map.insert(
                                clean.clone(),
                                FilteredUserRecord {
                                    user_id: clean,
                                    label: String::new(),
                                    reason: String::new(),
                                    added_at: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
                                },
                            );
                        }
                    }
                }
            }
        }
        info!(
            "Loaded {} filtered Discord user(s) from {}",
            map.len(),
            self.filter_file.display()
        );
        if let Ok(mut guard) = self.blocked.write() {
            *guard = map;
        }
    }

    fn save_map(&self, map: &HashMap<String, FilteredUserRecord>) {
        let tmp = self.filter_file.with_extension("json.tmp");
        match serde_json::to_string_pretty(map) {
            Ok(json) => {
                if let Err(e) = fs::write(&tmp, json).and_then(|_| fs::rename(&tmp, &self.filter_file)) {
                    error!("Error saving user filters: {e}");
                }
            }
            Err(e) => error!("Error serializing user filters: {e}"),
        }
    }

    pub fn is_blocked(&self, user_id: &str) -> bool {
        let clean = Self::normalize_user_id_str(user_id);
        if clean.is_empty() {
            return false;
        }
        self.blocked
            .read()
            .map(|m| m.contains_key(clean))
            .unwrap_or(false)
    }

    pub fn add_user(&self, user_id: &str, label: &str, reason: &str) -> Result<FilteredUserRecord, String> {
        let clean = Self::normalize_user_id(user_id);
        if clean.is_empty() {
            return Err("User ID cannot be empty.".to_string());
        }
        let rec = FilteredUserRecord {
            user_id: clean.clone(),
            label: label.trim().to_string(),
            reason: reason.trim().to_string(),
            added_at: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        };
        let mut guard = self.blocked.write().map_err(|_| "Lock poisoned".to_string())?;
        guard.insert(clean.clone(), rec.clone());
        self.save_map(&guard);
        info!("🚫 Added Discord user {} ('{}') to request filter.", clean, rec.label);
        Ok(rec)
    }

    pub fn remove_user(&self, user_id: &str) -> bool {
        let clean = Self::normalize_user_id_str(user_id);
        if clean.is_empty() {
            return false;
        }
        if let Ok(mut guard) = self.blocked.write()
            && let Some(removed) = guard.remove(clean) {
                self.save_map(&guard);
                info!("✅ Removed Discord user {} ('{}') from request filter.", clean, removed.label);
                return true;
            }
        false
    }

    pub fn get_all(&self) -> Vec<FilteredUserRecord> {
        let mut records: Vec<FilteredUserRecord> = self
            .blocked
            .read()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default();
        records.sort_by(|a, b| b.added_at.cmp(&a.added_at));
        records
    }

    pub fn get_count(&self) -> usize {
        self.blocked.read().map(|m| m.len()).unwrap_or(0)
    }
}
