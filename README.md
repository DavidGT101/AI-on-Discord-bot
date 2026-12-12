# Discord LLM Bot (Rust Native — LM Studio + Google Gemini)

A pure-Rust Discord bot built with **Serenity**, **Tokio**, and **Axum** that routes messages between your local **LM Studio** server and the **Google Gemini API** (`gemini-3.5-flash-lite` & `gemini-4-hydrogen`), complete with real-time **Gemini Live** (`gemini-4-live`) voice calls, an encrypted local SQLite user memory store, live web search, and a WebSocket monitoring dashboard.

---

## 🌟 Key Features

- **Pure-Rust Native Runtime**:
  - Single LTO-optimized binary (`~14 MB`) with no Python runtime, no garbage collector, no OpenSSL, and no external `libopus` or FFmpeg binaries required.
  - Low idle RAM footprint and zero hot-path audio heap allocations.
- **Dual-Engine Routing & Multimodal Vision**:
  - **Local Engine (LM Studio)**: OpenAI-compatible HTTP client targeting your local server (default `http://localhost:1234/v1`, e.g., `google/gemma-4-12b-qat`).
  - **🖼️ Multimodal Image Vision**: Image attachments (PNG, JPEG, WebP, GIF, BMP) are automatically normalized in Rust (`image` crate) and routed to LM Studio's Gemma 4 with automatic Gemini fallback.
  - **🌐 Real-Time Online Web Search**: Async DuckDuckGo HTML search with Wikipedia fallback grounded directly into responses (auto-triggered for live/current queries or explicitly via **`/search <query>`**).
  - **Cloud Engine (Google Gemini API)**:
    - **Smart Routing (`auto`)**: Uses your local Gemma 4 12B model (with heuristic fallback) to route casual chat to **Gemini 3.5 Flash Lite** (`gemini-3.5-flash-lite`) and complex coding/reasoning prompts to **Gemini 4 Hydrogen** (`gemini-4-hydrogen`).
    - **Thinking Control**: Toggle extended thinking on/off live from the dashboard (`thinkingLevel`: `HIGH` vs. `MINIMAL`/`LOW`).
    - **Auto Fallback**: In `auto` mode, tries LM Studio first and seamlessly falls back to Gemini if LM Studio is offline or returns an error.
- **🎙️ Real-Time Voice Calls (`gemini-4-live`)**:
  - Custom native Rust Discord Voice Gateway v8 + UDP RTP bridge (no Songbird, CMake, FFmpeg, or C `libopus` required):
    - Transport encryption via `chacha20poly1305` (`aead_xchacha20_poly1305_rtpsize`).
    - Discord DAVE end-to-end encryption (MLS) via `davey`.
    - Pure-Rust RFC 6716 Opus encoder/decoder via `rusty-opus`.
    - Built-in `24 kHz mono ↔ 48 kHz stereo` and `48 kHz stereo → 16 kHz mono` PCM resampling + RMS speech detection.
    - Bidirectional WebSocket streaming to Google's Gemini Live API (`BidiGenerateContent`).
  - Use **`/join`**, **`/say`**, and **`/leave`** in Discord or manage active voice calls from the dashboard.
- **🔒 Encrypted Local User Memory (`user_memory.db`)**:
  - Bundled SQLite (`rusqlite`) with pure-Rust **Fernet** (`AES-128-CBC + HMAC-SHA256`) field-level encryption using `.memory_key`.
  - Remembers user nicknames, attributes, and facts across conversations; inspect with **`/mydata`**, add with **`/remember`**, or permanently wipe with **`/delmydata`**.
- **⚡ Real-Time Web Dashboard (`http://localhost:5000`)**:
  - Served directly by **Axum** (`src/dashboard.rs` + `web/dashboard.html`) with live WebSocket streaming (`/ws`).
  - Monitor prompt/tool/voice/error events, switch operating mode (`auto`, `lm_studio`, `gemini`), toggle Gemini thinking, change LM Studio and Gemini Live models (persisted to `.env`), manage blocked user filters (`user_filters.json`), and inspect/edit encrypted memory profiles.
- **Smart Discord Integration**:
  - 14 global slash commands, `@Bot` mentions, natural replies, typing indicators, timezone grounding (`chrono-tz`), member presence grounding, LRU per-channel conversation history, and code-fence-aware 2,000-character message splitting.

---

## 📁 Project Structure

```
GeminiOnDiscord/
│
├── Cargo.toml             # Rust crate manifest & release LTO profile
├── Cargo.lock             # Locked Rust dependency graph
├── src/
│   ├── main.rs            # Entry point, tracing setup, Serenity client & unit tests
│   ├── bot.rs             # Discord EventHandler, slash commands, message splitting
│   ├── config.rs          # .env configuration loader & atomic .env updater
│   ├── state.rs           # Shared AppState, metrics, event ring & LRU channel history
│   ├── llm.rs             # LM Studio, Gemini REST API, smart router & image normalization
│   ├── voice.rs           # Discord Voice Gateway v8, UDP/RTP, DAVE E2EE & Gemini Live WS
│   ├── opus_codec.rs      # Pure-Rust Opus wrapper (rusty-opus, zero hot-path allocs)
│   ├── dashboard.rs       # Axum HTTP API & WebSocket server
│   ├── memory.rs          # Bundled SQLite + pure-Rust Fernet encrypted user memory
│   ├── user_filter.rs     # Persistent Discord user request filter (user_filters.json)
│   ├── search_tool.rs     # Async DuckDuckGo HTML + Wikipedia web search grounding
│   ├── time_utils.rs      # Real-time clock & IANA timezone resolution (chrono-tz)
│   └── presence_utils.rs  # Discord member status & activity grounding
├── web/
│   └── dashboard.html     # Live monitoring web UI
├── Dockerfile             # Multi-stage rust:1-slim-bookworm -> debian:bookworm-slim build
├── docker-compose.yml     # Docker Compose service definition
├── .env                   # Your private keys and configuration (not committed)
├── .env.example           # Template configuration
├── run.bat / run.ps1      # Windows launchers (auto-builds release binary if missing)
├── stop.bat / stop.ps1    # Windows stop scripts
└── README.md              # Documentation
```

---

## 🚀 Setup Guide

### Prerequisites
- **Native build**: [Rust toolchain](https://rustup.rs/) (`rustup` / `cargo`, Rust 1.85+ for Edition 2024).
- **Or Docker**: Docker Desktop / Docker Engine with Docker Compose (no local Rust installation required).

---

### 1. Configure `.env`

Copy `.env.example` to `.env` and fill in your keys:

```env
# Discord Bot Token
DISCORD_TOKEN=your_discord_bot_token_here

# Google Gemini API Configuration (Get a key at https://aistudio.google.com/)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_ROUTING_MODE=auto
GEMINI_THINKING=true
GEMINI_FLASH_LITE_MODEL=gemini-3.5-flash-lite
GEMINI_FLASH_MODEL=gemini-4-hydrogen
GEMINI_LIVE_MODEL=gemini-4-live
GEMINI_LIVE_VOICE=Aoede
GEMINI_MODEL=gemini-3.5-flash-lite

# LM Studio Configuration (Local LLM)
LM_STUDIO_BASE_URL=http://localhost:1234/v1
# If LM Studio has "Require API Token" enabled, put the token here:
LM_STUDIO_API_KEY=
LM_STUDIO_MODEL=google/gemma-4-12b-qat

# Execution mode: 'auto', 'lm_studio', or 'gemini'
DEFAULT_MODE=gemini

# Bot & Dashboard Settings
MAX_HISTORY_TURNS=10
MAX_OUTPUT_TOKENS=1500
LM_STUDIO_MAX_TOKENS=8192
LM_STUDIO_TIMEOUT=90.0
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=5000

# Encrypted Memory & Web Search
ENABLE_MEMORY=true
MEMORY_DB_PATH=user_memory.db
ENABLE_WEB_SEARCH=true
MAX_SEARCH_RESULTS=4
```

---

### 2. Set Up Discord Bot Application

1. Go to the [Discord Developer Portal](https://discord.com/developers/applications).
2. Click **New Application**, give it a name, and open the **Bot** tab.
3. Copy your bot token into `.env` as `DISCORD_TOKEN`.
4. Under **Privileged Gateway Intents**, enable:
   - ✅ **Message Content Intent**
   - ✅ **Server Members Intent** (required for member presence tracking)
   - ✅ **Presence Intent** (required for online/idle/DND/activity queries)
5. Under **OAuth2 → URL Generator**:
   - Check `bot` and `applications.commands`.
   - Under **Bot Permissions**, check:
     - `Send Messages`
     - `Read Messages/View Channels`
     - `Read Message History`
     - `Embed Links`
     - `Connect` (required for `/join` voice calls)
     - `Speak` (required for `/join` voice calls)
   - Open the generated invite URL to add the bot to your server.

---

### 3. Set Up LM Studio (Optional Local Model & Router)

1. Open **LM Studio** and download a local model (e.g., `google/gemma-4-12b-qat`).
2. Open the **Developer** (`<->`) tab, load the model, and click **Start Server** (default port `1234`).
3. If **"Require API Token"** is enabled in LM Studio, paste your token into `.env` as `LM_STUDIO_API_KEY`.

---

### 4. Build, Test & Run

#### Option A: Native Windows (Cargo)
```powershell
# Run unit tests (message splitting, Fernet/SQLite memory, user filters, time/search, pure-Rust Opus)
cargo test

# Build optimized release binary (outputs target\release\gemini-on-discord.exe)
cargo build --release
```
*(If `cargo` is not yet on your PowerShell `PATH`, invoke `& "$env:USERPROFILE\.cargo\bin\cargo.exe" ...`.)*

Start the bot by double-clicking **`run.bat`** or running:
```powershell
.\run.ps1
```

Stop the bot by double-clicking **`stop.bat`** or running:
```powershell
.\stop.ps1
```

#### Option B: Docker Compose (Linux Container)
```powershell
# Build and start in the background
docker compose up -d --build

# View logs
docker compose logs -f

# Stop
docker compose down
```
> **Note**: `docker-compose.yml` configures `LM_STUDIO_BASE_URL=http://host.docker.internal:1234/v1` so the container can reach LM Studio running on your host machine, and uses `network: host` during the build step for reliable `crates.io` resolution.

---

## 💬 Bot Commands & Interactions

| Interaction | Description |
| :--- | :--- |
| **`/ask <prompt> [image]`** | Ask the AI a question with optional image attachment and automatic web search grounding |
| **`/search <query>`** | Search the web online and answer with live verified sources |
| **`/join [channel] [voice] [instructions] [deafen]`** | Join a voice call using `gemini-4-live` for two-way live voice chat |
| **`/say <message>`** | Inject a text prompt for the AI to speak into the active voice call |
| **`/leave`** | Disconnect from the current voice call and stop the Gemini Live session |
| **Reply to Bot / `@Bot <prompt>`** | Reply to any bot message or mention `@Bot` in a channel (or DM the bot directly) |
| **`/status`** | Rich embed showing LM Studio & Gemini health, active mode, live model, and uptime |
| **`/mode <mode>`** | Switch live between `auto`, `lm_studio`, and `gemini` (persisted to `.env`) |
| **`/geminimode <mode>`** | Switch Gemini routing: `Auto Upgrade` (3.5 Lite ↔ 4 Hydrogen), `4 Hydrogen`, or `3.5 Flash Lite` |
| **`/mydata`** | View your encrypted memory profile and remembered facts (ephemeral) |
| **`/remember <fact>`** | Manually save a personal preference or fact into your encrypted profile |
| **`/delmydata`** | Permanently erase your profile and all memories from `user_memory.db` |
| **`/dashboard`** | Display the link to the live Web Monitoring Dashboard (`http://localhost:5000`) |
| **`/clear`** | Clear conversational context memory for the current channel |
| **`/help`** | Show available slash commands and usage summary |

---

## ⚡ Web Dashboard (`http://localhost:5000`)

- **Live Stream**: Real-time WebSocket feed of prompts, routing decisions, web searches, voice sessions, completions, and errors.
- **Engine Controls**: Switch inference mode (`auto` / `lm_studio` / `gemini`), change Gemini routing strategy, toggle Gemini thinking, and update the LM Studio or Gemini Live model directly from the UI (persisted to `.env`).
- **Voice Monitor**: View active `gemini-4-live` calls, inject prompts (`/api/voice/say`), change the live model (`/api/voice/model`), or disconnect sessions.
- **Encrypted Memory & User Filters**: Inspect/edit stored memory profiles (`user_memory.db`), change the DB path, and block/unblock Discord user IDs (`user_filters.json`).
- **Restart**: Clicking **Restart Bot** exits the process cleanly so Docker (`restart: unless-stopped`) or your process supervisor automatically relaunches it.
