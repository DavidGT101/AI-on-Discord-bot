use regex::Regex;
use serenity::all::{ActivityType, GuildId, OnlineStatus, Presence};
use serenity::client::Context;
use std::sync::OnceLock;

pub fn is_presence_query(prompt: &str) -> bool {
    static RE_PRESENCE: OnceLock<Regex> = OnceLock::new();
    let re = RE_PRESENCE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:what(?:'s| is)\s+\w+\s+(?:playing|listening|watching|doing|streaming)|is\s+\w+\s+(?:online|offline|idle|away|dnd|busy|playing)|who(?:'s| is)\s+(?:online|playing)|status\s+of|currently\s+(?:playing|listening|watching))\b").unwrap()
    });
    re.is_match(prompt)
}

pub fn format_status_name(status: OnlineStatus) -> (&'static str, &'static str) {
    match status {
        OnlineStatus::Online => ("🟢", "Online"),
        OnlineStatus::Idle => ("🌙", "Idle / Away"),
        OnlineStatus::DoNotDisturb => ("⛔", "Do Not Disturb"),
        OnlineStatus::Invisible | OnlineStatus::Offline => ("⚫", "Offline"),
        _ => ("⚪", "Unknown"),
    }
}

pub fn format_presence_summary(name: &str, uid: u64, presence: Option<&Presence>) -> String {
    let Some(p) = presence else {
        return format!("- {name} (ID: {uid}): ⚫ Offline (no active status)");
    };
    let (icon, label) = format_status_name(p.status);
    let mut parts = vec![format!("{icon} {label}")];
    for act in &p.activities {
        let verb = match act.kind {
            ActivityType::Playing => "Playing",
            ActivityType::Streaming => "Streaming",
            ActivityType::Listening => "Listening to",
            ActivityType::Watching => "Watching",
            ActivityType::Custom => "Custom status:",
            ActivityType::Competing => "Competing in",
            _ => "Activity:",
        };
        if let Some(state) = &act.state {
            if act.kind == ActivityType::Custom {
                parts.push(format!("{verb} \"{state}\""));
            } else {
                parts.push(format!("{verb} {} ({state})", act.name));
            }
        } else {
            parts.push(format!("{verb} {}", act.name));
        }
    }
    format!("- {name} (ID: {uid}): {}", parts.join(" | "))
}

fn contains_ascii_ignore_case(haystack_lower: &str, needle: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() {
        return true;
    }
    if nb.len() > hb.len() {
        return false;
    }
    hb.windows(nb.len())
        .any(|w| w.iter().zip(nb.iter()).all(|(&a, &b)| a == b.to_ascii_lowercase()))
}

fn contains_u64_decimal(haystack: &str, mut val: u64) -> bool {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    let needle = std::str::from_utf8(&buf[pos..]).unwrap_or("");
    haystack.contains(needle)
}

pub fn build_presence_context_block(
    ctx: &Context,
    guild_id: Option<GuildId>,
    prompt: &str,
    author_id: u64,
) -> Option<String> {
    if !is_presence_query(prompt) {
        return None;
    }
    let gid = guild_id?;
    let guild = ctx.cache.guild(gid)?;
    let lower_prompt = prompt.to_ascii_lowercase();
    let prompt_has_digits = prompt.bytes().any(|b| b.is_ascii_digit());
    let asks_self = lower_prompt.contains(" i ");

    let mut lines = vec!["--- REAL-TIME DISCORD PRESENCE & ACTIVITY CONTEXT ---".to_string()];
    let mut matched = 0usize;

    for (uid, member) in &guild.members {
        let display = member.display_name();
        let username = member.user.name.as_str();
        let is_author = uid.get() == author_id;
        let mentioned = contains_ascii_ignore_case(&lower_prompt, display)
            || (username != display && contains_ascii_ignore_case(&lower_prompt, username))
            || (prompt_has_digits && contains_u64_decimal(prompt, uid.get()));

        if mentioned || (is_author && asks_self) {
            let presence = guild.presences.get(uid);
            lines.push(format_presence_summary(display, uid.get(), presence));
            matched += 1;
            if matched >= 10 {
                break;
            }
        }
    }

    if matched == 0 {
        for (uid, presence) in guild.presences.iter().take(12) {
            if presence.status == OnlineStatus::Offline {
                continue;
            }
            let fallback;
            let name = match guild.members.get(uid) {
                Some(m) => m.display_name(),
                None => {
                    fallback = format!("User {}", uid.get());
                    &fallback
                }
            };
            lines.push(format_presence_summary(name, uid.get(), Some(presence)));
            matched += 1;
        }
    }

    if matched == 0 {
        return None;
    }
    lines.push("--- END PRESENCE CONTEXT ---".to_string());
    Some(lines.join("\n"))
}
