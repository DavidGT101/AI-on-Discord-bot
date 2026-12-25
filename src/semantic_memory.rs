use std::collections::HashMap;

use crate::config::AppConfig;
use crate::llm::LlmManager;

/// Compact 256-dim vector = 1 KB per stored memory entry, zero ML weights in RAM.
pub const LOCAL_EMBEDDING_DIM: usize = 256;
pub const LOCAL_EMBEDDING_KIND: &str = "local-hash-256";

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not", "of", "on", "or",
    "our", "out", "please", "she", "so", "some", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "too", "up", "us", "very", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
];

fn is_stopword(token: &str) -> bool {
    STOPWORDS.binary_search(&token).is_ok()
}

fn light_stem(word: &str) -> &str {
    if word.len() <= 4 {
        return word;
    }
    for suffix in ["ation", "ingly", "edly", "ment", "ness", "able", "ible", "tion", "sion"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            return stem;
        }
    }
    for suffix in ["ing", "ied", "ies", "ers", "est", "ful", "ous", "ive"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            return stem;
        }
    }
    for suffix in ["ed", "es", "ly", "er"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            return stem;
        }
    }
    if word.ends_with('s') && !word.ends_with("ss") && word.len() > 4 {
        return &word[..word.len() - 1];
    }
    word
}

#[inline]
fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[inline]
fn add_hashed_feature(vec: &mut [f32; LOCAL_EMBEDDING_DIM], key: &[u8], seed: u64, weight: f32) {
    // Two independent hash projections (sparse random indexing) reduce collisions
    let h1 = fnv1a_64(key, seed);
    let idx1 = (h1 as usize) & (LOCAL_EMBEDDING_DIM - 1);
    let sign1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx1] += sign1 * weight;

    let h2 = fnv1a_64(key, seed ^ 0x9e37_79b9_7f4a_7c15);
    let idx2 = (h2 as usize) & (LOCAL_EMBEDDING_DIM - 1);
    let sign2 = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx2] += sign2 * weight * 0.7;
}

/// Computes a lightweight, deterministic, L2-normalized 256-dim local semantic embedding.
/// Uses stemmed unigrams, bigrams, and character 3-grams with signed random feature hashing.
pub fn compute_local_embedding(text: &str) -> Vec<f32> {
    let mut vec = [0.0f32; LOCAL_EMBEDDING_DIM];
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            let tok = std::mem::take(&mut current);
            let clean = tok.trim_matches(['-', '_']);
            if clean.len() >= 2 && !is_stopword(clean) {
                tokens.push(light_stem(clean).to_string());
            }
        }
    }
    if !current.is_empty() {
        let clean = current.trim_matches(['-', '_']);
        if clean.len() >= 2 && !is_stopword(clean) {
            tokens.push(light_stem(clean).to_string());
        }
    }

    if tokens.is_empty() {
        return vec.to_vec();
    }

    // Sublinear TF weighting for stemmed unigrams
    let mut tf: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());
    for tok in &tokens {
        *tf.entry(tok.as_str()).or_insert(0) += 1;
    }

    for (tok, count) in tf {
        let w = 2.0 * (1.0 + (count as f32).ln());
        add_hashed_feature(&mut vec, tok.as_bytes(), 0x1111_2222_3333_4444, w);

        // Character 3-grams on longer tokens capture morphological/typo similarity
        let bytes = tok.as_bytes();
        if bytes.len() >= 4 {
            for tri in bytes.windows(3) {
                add_hashed_feature(&mut vec, tri, 0x5555_6666_7777_8888, 0.45);
            }
        }
    }

    // Word bigrams capture phrase-level semantics
    let mut bigram_buf = Vec::with_capacity(48);
    for pair in tokens.windows(2) {
        bigram_buf.clear();
        bigram_buf.extend_from_slice(pair[0].as_bytes());
        bigram_buf.push(b' ');
        bigram_buf.extend_from_slice(pair[1].as_bytes());
        add_hashed_feature(&mut vec, &bigram_buf, 0xaaaa_bbbb_cccc_dddd, 1.6);
    }

    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec.to_vec()
}

/// Computes an embedding using the configured provider (`gemini`, `lm_studio`, or `local`),
/// falling back cleanly to the zero-RAM local embedder if an API provider is unavailable.
pub async fn compute_embedding(llm: &LlmManager, cfg: &AppConfig, text: &str) -> (Vec<f32>, String) {
    if cfg.embedding_provider != "local"
        && let Some(res) = llm.embed_text_via_api(cfg, text, LOCAL_EMBEDDING_DIM).await
    {
        return res;
    }
    (compute_local_embedding(text), LOCAL_EMBEDDING_KIND.to_string())
}

/// Packs normalized `f32` embedding values into compact little-endian bytes for SQLite `BLOB`.
pub fn encode_embedding_bytes(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Allocation-free cosine similarity (dot product of two L2-normalized vectors) directly over SQLite BLOB bytes.
#[inline]
pub fn cosine_similarity_blob(query_norm: &[f32], blob: &[u8]) -> f32 {
    let chunks = blob.as_chunks::<4>().0;
    if chunks.len() != query_norm.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    for (&q, &b) in query_norm.iter().zip(chunks.iter()) {
        dot += q * f32::from_le_bytes(b);
    }
    dot
}
