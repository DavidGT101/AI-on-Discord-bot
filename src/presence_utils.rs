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

    let mut lines = vec!["--- REAL-TIME DISCORD PRESENCE & ACTIVITY CONTEXT ---".to_string()];
    let mut matched = 0usize;

    for (uid, member) in &guild.members {
        let display = member.display_name().to_string();
        let username = member.user.name.clone();
        let is_author = uid.get() == author_id;
        let mentioned = lower_prompt.contains(&display.to_ascii_lowercase())
            || lower_prompt.contains(&username.to_ascii_lowercase())
            || prompt.contains(&uid.get().to_string());

        if mentioned || (is_author && lower_prompt.contains(" i ")) {
            let presence = guild.presences.get(uid);
            lines.push(format_presence_summary(&display, uid.get(), presence));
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
            let name = guild
                .members
                .get(uid)
                .map(|m| m.display_name().to_string())
                .unwrap_or_else(|| format!("User {}", uid.get()));
            lines.push(format_presence_summary(&name, uid.get(), Some(presence)));
            matched += 1;
        }
    }

    if matched == 0 {
        return None;
    }
    lines.push("--- END PRESENCE CONTEXT ---".to_string());
    Some(lines.join("\n"))
}
