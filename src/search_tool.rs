use regex::{Regex, RegexSet};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Duration;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub href: String,
    pub body: String,
}

fn search_query_patterns() -> &'static RegexSet {
    static SET: OnceLock<RegexSet> = OnceLock::new();
    SET.get_or_init(|| {
        RegexSet::new([
            // Explicit search intents
            r"(?i)\b(?:search|look\s*up|google|bing|find|check)\s+(?:online|the\s+web|the\s+internet|for|about)\b",
            r"(?i)\b(?:web\s*search|online\s*search|internet\s*search)\b",
            r#"(?i)\b(?:search|google|look\s*up)\s+["']?(?:what|who|where|when|why|how|the|latest|current)\b"#,
            // Real-time / fresh-data intents
            r"(?i)\b(?:latest|breaking|recent|current|today'?s?|this\s+week'?s?|this\s+month'?s?)\s+(?:news|update|updates|events?|scores?|results?|version|release)\b",
            r"(?i)\b(?:who\s+won|score\s+of|match\s+result|standings\s+for|winner\s+of)\b",
            r"(?i)\b(?:current\s+price\s+of|stock\s+price\s+of|crypto\s+price\s+of|weather\s+in|weather\s+for)\b",
            r"(?i)\b(?:who\s+is\s+the\s+current|what\s+is\s+the\s+current|what\s+is\s+the\s+latest)\b",
            r"(?i)\b(?:is\s+.*\s+(?:out\s+yet|released\s+yet|alive|canceled|delayed))\b",
        ])
        .expect("valid search RegexSet")
    })
}

pub fn is_search_query(prompt: &str) -> bool {
    search_query_patterns().is_match(prompt.trim())
}

pub fn clean_search_query(prompt: &str) -> String {
    static RE_USER_PREFIX: OnceLock<Regex> = OnceLock::new();
    static RE_MENTION: OnceLock<Regex> = OnceLock::new();
    static RE_TRAILING: OnceLock<Regex> = OnceLock::new();
    static CLEAN_PREFIXES: OnceLock<Vec<Regex>> = OnceLock::new();

    let re_user = RE_USER_PREFIX.get_or_init(|| Regex::new(r"^\[.*?\(ID:\s*\d+\)\]:\s*").unwrap());
    let re_mention = RE_MENTION.get_or_init(|| Regex::new(r"^<@!?\d+>\s*").unwrap());
    let re_trailing = RE_TRAILING.get_or_init(|| Regex::new(r"[?!.]+$").unwrap());
    let prefixes = CLEAN_PREFIXES.get_or_init(|| {
        [
            r"(?i)^(?:please\s+)?(?:can\s+you\s+)?(?:please\s+)?(?:could\s+you\s+)?(?:please\s+)?(?:search|look\s*up|google|find)\s+(?:for\s+|online\s+for\s+|online\s+|the\s+web\s+for\s+|the\s+web\s+|about\s+|online\s+about\s+)?",
            r"(?i)^(?:search|google|look\s*up)\s+(?:for\s+|online\s+for\s+|online\s+|the\s+web\s+for\s+|the\s+web\s+|about\s+|online\s+about\s+)?",
            r"(?i)^(?:what\s+is|what\s+are|tell\s+me\s+about|do\s+you\s+know)\s+",
            r"(?i)^(?:can\s+you\s+tell\s+me|who\s+is|where\s+is)\s+",
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect()
    });

    let mut q = prompt.trim().to_string();
    q = re_user.replace(&q, "").to_string();
    q = re_mention.replace(&q, "").to_string();
    for re in prefixes {
        q = re.replace(&q, "").trim().to_string();
    }
    q = re_trailing.replace(&q, "").trim().to_string();

    if q.len() < 3 {
        q = re_user.replace(prompt.trim(), "").trim().to_string();
        q = re_trailing.replace(&q, "").trim().to_string();
    }
    q.chars().take(150).collect()
}

fn strip_html_tags(s: &str) -> String {
    static RE_TAG: OnceLock<Regex> = OnceLock::new();
    let re = RE_TAG.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
    let stripped = re.replace_all(s, "");
    let mut decoded = String::with_capacity(stripped.len());
    let mut rest = stripped.as_ref();
    while let Some(amp) = rest.find('&') {
        decoded.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let matched = if let Some(after) = rest.strip_prefix("&amp;") {
            decoded.push('&');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&quot;") {
            decoded.push('"');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&#x27;").or_else(|| rest.strip_prefix("&#39;")) {
            decoded.push('\'');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&lt;") {
            decoded.push('<');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&gt;") {
            decoded.push('>');
            Some(after)
        } else if let Some(after) = rest.strip_prefix("&nbsp;") {
            decoded.push(' ');
            Some(after)
        } else {
            None
        };
        if let Some(after) = matched {
            rest = after;
        } else {
            decoded.push('&');
            rest = &rest[1..];
        }
    }
    decoded.push_str(rest);

    let mut out = String::with_capacity(decoded.len());
    for (i, word) in decoded.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

async fn ddg_html_search(client: &Client, query: &str, max_results: usize) -> Vec<SearchResult> {
    static RE_LINK: OnceLock<Regex> = OnceLock::new();
    static RE_SNIPPET: OnceLock<Regex> = OnceLock::new();
    let re_link = RE_LINK.get_or_init(|| {
        Regex::new(r#"(?is)<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#).unwrap()
    });
    let re_snip = RE_SNIPPET.get_or_init(|| {
        Regex::new(r#"(?is)<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>"#).unwrap()
    });

    let url = format!("https://html.duckduckgo.com/html/?q={}", urlencoding::encode(query));
    let Ok(resp) = client
        .get(&url)
        .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        .send()
        .await
    else {
        return Vec::new();
    };
    let Ok(html) = resp.text().await else {
        return Vec::new();
    };

    let links: Vec<(String, String)> = re_link
        .captures_iter(&html)
        .take(max_results)
        .map(|c| {
            let mut href = c[1].to_string();
            if let Some(pos) = href.find("uddg=") {
                let encoded = &href[pos + 5..];
                let end = encoded.find('&').unwrap_or(encoded.len());
                if let Ok(decoded) = urlencoding::decode(&encoded[..end]) {
                    href = decoded.into_owned();
                }
            }
            (href, strip_html_tags(&c[2]))
        })
        .collect();

    let mut snippets = re_snip.captures_iter(&html).take(links.len()).map(|c| {
        let raw = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str()).unwrap_or("");
        strip_html_tags(raw)
    });

    links
        .into_iter()
        .map(|(href, title)| SearchResult {
            title: if title.is_empty() { "Untitled".to_string() } else { title },
            href,
            body: snippets.next().unwrap_or_default(),
        })
        .collect()
}

async fn wikipedia_fallback(client: &Client, query: &str, max_results: usize) -> Vec<SearchResult> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=opensearch&limit={}&search={}",
        max_results,
        urlencoding::encode(query)
    );
    let Ok(resp) = client
        .get(&url)
        .header("User-Agent", "GeminiOnDiscord/1.0")
        .send()
        .await
    else {
        return Vec::new();
    };
    let Ok(val) = resp.json::<serde_json::Value>().await else {
        return Vec::new();
    };
    let titles = val.get(1).and_then(|v| v.as_array());
    let descs = val.get(2).and_then(|v| v.as_array());
    let urls = val.get(3).and_then(|v| v.as_array());
    let (Some(titles), Some(urls)) = (titles, urls) else {
        return Vec::new();
    };

    titles
        .iter()
        .enumerate()
        .take(max_results)
        .filter_map(|(i, t)| {
            let title = t.as_str()?.to_string();
            let href = urls.get(i).and_then(|u| u.as_str()).unwrap_or("").to_string();
            let body = descs
                .and_then(|d| d.get(i))
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string();
            Some(SearchResult { title, href, body })
        })
        .collect()
}

pub async fn search_web(
    client: &Client,
    query: &str,
    max_results: usize,
    timeout_secs: f64,
) -> (Vec<SearchResult>, Option<String>) {
    let clean_q = clean_search_query(query);
    if clean_q.is_empty() {
        return (Vec::new(), Some("Empty search query.".to_string()));
    }
    info!("🌐 Executing online web search: '{}' (max_results: {})...", clean_q, max_results);

    let fut = async {
        let mut results = ddg_html_search(client, &clean_q, max_results).await;
        if results.is_empty() {
            results = wikipedia_fallback(client, &clean_q, max_results).await;
        }
        results
    };

    match tokio::time::timeout(Duration::from_secs_f64(timeout_secs), fut).await {
        Ok(results) if !results.is_empty() => {
            info!("🌐 Web search succeeded with {} result(s).", results.len());
            (results, None)
        }
        Ok(_) => (Vec::new(), Some("No web search results found for this query.".to_string())),
        Err(_) => {
            warn!("🌐 Web search timed out after {}s for '{}'", timeout_secs, clean_q);
            (Vec::new(), Some(format!("Web search timed out after {timeout_secs}s")))
        }
    }
}

pub fn format_search_context(results: &[SearchResult], query: &str) -> String {
    if results.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        format!("--- REAL-TIME ONLINE WEB SEARCH RESULTS (Query: \"{query}\") ---"),
        "The following live web search results were retrieved just now to ensure your response includes up-to-date facts:".to_string(),
        String::new(),
    ];
    for (idx, r) in results.iter().enumerate() {
        lines.push(format!("[{}] {}", idx + 1, r.title));
        if !r.href.is_empty() {
            lines.push(format!("    URL: {}", r.href));
        }
        if !r.body.is_empty() {
            lines.push(format!("    Summary: {}", r.body));
        }
        lines.push(String::new());
    }
    lines.push("Instructions for Web Search Grounding:".to_string());
    lines.push("- Answer the user's question directly and concisely using the verified facts above.".to_string());
    lines.push("- Cite relevant sources naturally with clean markdown links: `[Source Name](URL)`.".to_string());
    lines.push("- Speak authoritatively as a knowledgeable AI.".to_string());
    lines.push("--- END WEB SEARCH RESULTS ---".to_string());
    lines.join("\n")
}
