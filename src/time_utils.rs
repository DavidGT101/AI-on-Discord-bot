use chrono::{DateTime, Utc};
use chrono_tz::Tz;
use regex::{Regex, RegexSet};
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::memory::UserProfile;

struct LocationIndex {
    exact: HashMap<&'static str, (Tz, &'static str)>,
    searchable: Vec<(&'static str, Tz, &'static str)>,
    regex_set: RegexSet,
}

fn location_index() -> &'static LocationIndex {
    static INDEX: OnceLock<LocationIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        const RAW: &[(&str, &str, &str)] = &[
            ("utc", "UTC", "UTC"),
            ("gmt", "UTC", "GMT"),
            ("new york", "America/New_York", "New York"),
            ("nyc", "America/New_York", "New York"),
            ("est", "America/New_York", "US Eastern"),
            ("edt", "America/New_York", "US Eastern"),
            ("chicago", "America/Chicago", "Chicago"),
            ("cst", "America/Chicago", "US Central"),
            ("denver", "America/Denver", "Denver"),
            ("los angeles", "America/Los_Angeles", "Los Angeles"),
            ("la", "America/Los_Angeles", "Los Angeles"),
            ("san francisco", "America/Los_Angeles", "San Francisco"),
            ("seattle", "America/Los_Angeles", "Seattle"),
            ("pst", "America/Los_Angeles", "US Pacific"),
            ("pdt", "America/Los_Angeles", "US Pacific"),
            ("toronto", "America/Toronto", "Toronto"),
            ("vancouver", "America/Vancouver", "Vancouver"),
            ("london", "Europe/London", "London"),
            ("uk", "Europe/London", "United Kingdom"),
            ("paris", "Europe/Paris", "Paris"),
            ("berlin", "Europe/Berlin", "Berlin"),
            ("germany", "Europe/Berlin", "Germany"),
            ("amsterdam", "Europe/Amsterdam", "Amsterdam"),
            ("madrid", "Europe/Madrid", "Madrid"),
            ("rome", "Europe/Rome", "Rome"),
            ("moscow", "Europe/Moscow", "Moscow"),
            ("dubai", "Asia/Dubai", "Dubai"),
            ("india", "Asia/Kolkata", "India"),
            ("mumbai", "Asia/Kolkata", "Mumbai"),
            ("delhi", "Asia/Kolkata", "Delhi"),
            ("bangkok", "Asia/Bangkok", "Bangkok"),
            ("thailand", "Asia/Bangkok", "Thailand"),
            ("hanoi", "Asia/Ho_Chi_Minh", "Hanoi"),
            ("vietnam", "Asia/Ho_Chi_Minh", "Vietnam"),
            ("ho chi minh", "Asia/Ho_Chi_Minh", "Ho Chi Minh City"),
            ("saigon", "Asia/Ho_Chi_Minh", "Ho Chi Minh City"),
            ("jakarta", "Asia/Jakarta", "Jakarta"),
            ("indonesia", "Asia/Jakarta", "Indonesia"),
            ("singapore", "Asia/Singapore", "Singapore"),
            ("kuala lumpur", "Asia/Kuala_Lumpur", "Kuala Lumpur"),
            ("malaysia", "Asia/Kuala_Lumpur", "Malaysia"),
            ("manila", "Asia/Manila", "Manila"),
            ("philippines", "Asia/Manila", "Philippines"),
            ("hong kong", "Asia/Hong_Kong", "Hong Kong"),
            ("taipei", "Asia/Taipei", "Taipei"),
            ("taiwan", "Asia/Taipei", "Taiwan"),
            ("beijing", "Asia/Shanghai", "Beijing"),
            ("shanghai", "Asia/Shanghai", "Shanghai"),
            ("china", "Asia/Shanghai", "China"),
            ("seoul", "Asia/Seoul", "Seoul"),
            ("korea", "Asia/Seoul", "South Korea"),
            ("tokyo", "Asia/Tokyo", "Tokyo"),
            ("osaka", "Asia/Tokyo", "Osaka"),
            ("japan", "Asia/Tokyo", "Japan"),
            ("jst", "Asia/Tokyo", "Japan"),
            ("sydney", "Australia/Sydney", "Sydney"),
            ("melbourne", "Australia/Melbourne", "Melbourne"),
            ("brisbane", "Australia/Brisbane", "Brisbane"),
            ("perth", "Australia/Perth", "Perth"),
            ("australia", "Australia/Sydney", "Australia"),
            ("auckland", "Pacific/Auckland", "Auckland"),
            ("new zealand", "Pacific/Auckland", "New Zealand"),
            ("sao paulo", "America/Sao_Paulo", "São Paulo"),
            ("brazil", "America/Sao_Paulo", "Brazil"),
            ("mexico city", "America/Mexico_City", "Mexico City"),
        ];

        let mut exact = HashMap::with_capacity(RAW.len());
        let mut searchable = Vec::with_capacity(RAW.len());
        let mut patterns = Vec::with_capacity(RAW.len());

        for &(key, iana, label) in RAW {
            if let Ok(tz) = iana.parse::<Tz>() {
                exact.insert(key, (tz, label));
                if key.len() >= 3 {
                    searchable.push((key, tz, label));
                    patterns.push(format!(r"(?i)\b{}\b", regex::escape(key)));
                }
            }
        }

        let regex_set = RegexSet::new(&patterns).expect("valid location RegexSet");
        LocationIndex {
            exact,
            searchable,
            regex_set,
        }
    })
}

pub fn is_time_query(prompt: &str) -> bool {
    static RE_TIME: OnceLock<Regex> = OnceLock::new();
    let re = RE_TIME.get_or_init(|| {
        Regex::new(r"(?i)\b(?:what\s+time|current\s+time|local\s+time|time\s+in|time\s+is\s+it|what\s+day|what\s+date|today'?s?\s+date|timezone|time\s+zone)\b").unwrap()
    });
    re.is_match(prompt)
}

pub fn resolve_timezone_from_text(location_text: &str) -> Option<(Tz, String)> {
    let clean = location_text.trim();
    if clean.is_empty() {
        return None;
    }
    if let Ok(tz) = clean.parse::<Tz>() {
        return Some((tz, clean.to_string()));
    }
    let lower = clean.to_ascii_lowercase();
    let idx = location_index();
    if let Some(&(tz, label)) = idx.exact.get(lower.as_str()) {
        return Some((tz, label.to_string()));
    }
    for &(key, tz, label) in &idx.searchable {
        if lower.contains(key) {
            return Some((tz, label.to_string()));
        }
    }
    None
}

pub fn find_prompt_locations(prompt: &str) -> Vec<(Tz, String)> {
    let idx = location_index();
    let mut found = Vec::new();
    let mut seen: Vec<Tz> = Vec::new();
    for m in idx.regex_set.matches(prompt) {
        let &(_, tz, label) = &idx.searchable[m];
        if !seen.contains(&tz) {
            seen.push(tz);
            found.push((tz, label.to_string()));
        }
    }
    found
}

pub fn extract_user_location_from_profile(profile: Option<&UserProfile>) -> Option<String> {
    let p = profile?;
    for key in ["location", "city", "country", "timezone", "time_zone", "lives_in"] {
        if let Some(val) = p.attributes.get(key)
            && !val.trim().is_empty() {
                return Some(val.trim().to_string());
            }
    }
    for fact in &p.facts {
        if resolve_timezone_from_text(fact).is_some() {
            return Some(fact.clone());
        }
    }
    None
}

pub fn format_tz_line(now_utc: DateTime<Utc>, tz: Tz, label: &str) -> String {
    let local = now_utc.with_timezone(&tz);
    format!(
        "- {} ({}): {} ({})",
        label,
        tz.name(),
        local.format("%A, %B %d, %Y at %I:%M:%S %p"),
        local.format("%H:%M %Z")
    )
}

pub fn build_time_context_block(prompt: &str, profile: Option<&UserProfile>) -> Option<String> {
    if !is_time_query(prompt) {
        return None;
    }
    let now_utc = Utc::now();
    let mut lines = vec![
        "--- REAL-TIME VERIFIED CLOCK & TIMEZONE CONTEXT ---".to_string(),
        format_tz_line(now_utc, chrono_tz::UTC, "UTC"),
    ];

    let mut added_any = false;
    for (tz, label) in find_prompt_locations(prompt) {
        lines.push(format_tz_line(now_utc, tz, &label));
        added_any = true;
    }
    if let Some(loc) = extract_user_location_from_profile(profile)
        && let Some((tz, label)) = resolve_timezone_from_text(&loc) {
            lines.push(format_tz_line(now_utc, tz, &format!("User's location: {label}")));
            added_any = true;
        }
    if !added_any {
        let local = chrono::Local::now();
        lines.push(format!(
            "- Bot Host Local Time: {}",
            local.format("%A, %B %d, %Y at %I:%M:%S %p %:z")
        ));
    }
    lines.push("--- END TIME CONTEXT ---".to_string());
    Some(lines.join("\n"))
}
