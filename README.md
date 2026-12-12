# Discord LLM Bot (LM Studio Local + Gemini Fallback)

A Python Discord bot that routes messages to your local **LM Studio** model and automatically falls back to **Google Gemini API** (`gemini-3.5-flash-lite` or `gemini-4-hydrogen`) with smart dynamic auto-upgrading whenever your local server is offline or busy.

---

## 🌟 Key Features

- **Dual-Engine Routing & Multimodal Vision**:
  - **Option 1 (Primary)**: Local model via LM Studio (OpenAI-compatible server on `localhost:1234`).
  - **🖼️ Multimodal Image Vision (LMS Gemma 4)**: Whenever an image is attached to a message or `/ask` command, the bot automatically routes the request to **LM Studio's Gemma 4** (`google/gemma-4-12b-qat`), allowing the bot to analyze screenshots, photos, diagrams, and UI elements.
  - **🌐 Real-Time Online Web Search**: Integrated live web search (via DuckDuckGo) grounded directly into responses. Automatically triggers for current news, today's events, and live queries, or explicitly via **`/search <query>`**.
  - **Option 2 (Cloud / Fallback)**: Google Gemini API with **Smart Auto-Upgrade**:
    - **Everyday Queries**: Routes to ultra-fast, cost-efficient **Gemini 3.5 Flash Lite** for casual conversation, greetings, simple Q&A, and quick facts.
    - **Advanced Queries**: Automatically upgrades to **Gemini 4 Hydrogen** for coding, algorithms, debugging, advanced mathematics, formal proofs, in-depth technical analysis, and multi-part complex prompts.
    - **Resilient Failover**: If Gemini 4 Hydrogen encounters temporary high demand (503), it smoothly falls back to 3.5 Flash Lite so responses never fail.
  - **Auto Fallback**: In `auto` mode, tries your local LM Studio first; if LM Studio is offline or unreachable, seamlessly answers with Gemini and marks it as a fallback.
- **Real-Time Web Dashboard (`http://localhost:5000`)**:
  - Live timeline of bot lifecycle events: **Prompts Received**, **Generating Progress**, **Failovers to Gemini**, **Completed Responses**, and **Errors**.
  - Visual status cards for LM Studio (`google/gemma-4-12b-qat`) and Google Gemini (`gemini-3.5-flash-lite`).
  - Real-time WebSocket streaming with log filtering, inspection modal, and mode toggling.
- **Smart Discord Integration**:
  - **🎙️ Real-Time Voice Calls (`gemini-4-live`)**: Join any voice channel via **`/join`** for live two-way voice conversations with DAVE E2EE + Opus audio streaming (no FFmpeg required), send prompts mid-call via **`/say`**, and disconnect cleanly with **`/leave`**.
  - **Modern Slash Commands**: Full native support for `/ask`, `/search`, `/join`, `/say`, `/leave`, `/status`, `/mode`, `/geminimode`, `/dashboard`, `/clear`, `/help`.
  - **Natural Chat**: Mention `@Bot <prompt>` or reply to any bot message.
  - **Typing Indicator**: Shows "Bot is thinking/typing..." while generating responses.
  - **Smart Message Splitting**: Intelligently breaks answers longer than Discord's 2000-character limit without breaking markdown code blocks (` ``` `).
  - **Channel History**: Remembers conversational context up to configurable turns.
- **Diagnostic Tool**: Includes `test_connection.py` to instantly verify Discord tokens, LM Studio status, and Gemini API keys.

---

## 📁 Project Structure

```
AI-on-Discord-bot/
│
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions build, unit tests, and Clippy CI
├── src/
│   ├── main.rs               # Entry point, Serenity client startup, and unit tests
│   ├── bot.rs                # Discord event handler and slash commands
│   ├── config.rs             # Environment configuration loader and .env persistence
│   ├── state.rs              # Shared application state, metrics, and channel history
│   ├── llm.rs                # LM Studio & Gemini routing, vision, and failover
│   ├── dashboard.rs          # Axum web dashboard backend and WebSocket API
│   ├── memory.rs             # Encrypted SQLite user memory (Fernet AES-128-CBC)
│   ├── user_filter.rs        # Blocked user ID filter manager
│   ├── voice.rs              # Real-time Discord voice + Gemini Live + DAVE E2EE
│   ├── opus_codec.rs         # Pure-Rust Opus audio encoder/decoder
│   ├── search_tool.rs        # Real-time online web search grounding
│   ├── time_utils.rs         # Timezone detection and live time context injection
│   └── presence_utils.rs     # Discord member presence and activity formatting
├── web/
│   └── dashboard.html        # Live monitoring web UI
├── Cargo.toml                # Rust crate manifest and dependencies
├── Cargo.lock                # Locked dependency versions
├── Dockerfile                # Multi-stage Docker image build
├── docker-compose.yml        # Docker Compose service configuration
├── .dockerignore             # Docker build context exclusions
├── .gitignore                # Git exclusions for secrets, runtime data, and build artifacts
├── .env.example              # Template environment configuration
├── .env                      # Your private keys and configuration (gitignored)
├── run.bat                   # Windows 1-click launcher
├── run.ps1                   # PowerShell launcher
├── stop.bat                  # Windows stop script
├── stop.ps1                  # PowerShell stop script
└── README.md                 # Documentation
```

---

## 🚀 Setup Guide

### 1. Configure `.env`

Open the `.env` file in this folder and fill in your keys:

```env
# Discord Bot Token
DISCORD_TOKEN=your_discord_bot_token_here

# Google Gemini API Key (Get at https://aistudio.google.com/)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# LM Studio Configuration
LM_STUDIO_BASE_URL=http://localhost:1234/v1
# If LM Studio has "Require API Token" enabled, put the token here:
LM_STUDIO_API_KEY=
LM_STUDIO_MODEL=google/gemma-4-12b-qat

# Execution mode: 'auto', 'lm_studio', or 'gemini'
DEFAULT_MODE=auto

# Bot Settings
MAX_HISTORY_TURNS=10
MAX_OUTPUT_TOKENS=800
```

---

### 2. Set Up Discord Bot Application

1. Go to the [Discord Developer Portal](https://discord.com/developers/applications).
2. Click **New Application**, give it a name, and go to the **Bot** tab on the left menu.
3. Click **Reset Token** (or **Copy Token**) and paste it into `.env` as `DISCORD_TOKEN`.
4. **Crucial**: Scroll down to **Privileged Gateway Intents** on the Bot page and enable:
   - ✅ **Message Content Intent**
   - ✅ **Server Members Intent** (required for member presence tracking)
   - ✅ **Presence Intent** (required to see if users are online, idle, do not disturb, or offline)
5. Go to **OAuth2** -> **URL Generator**:
   - Check `bot` and `applications.commands` (for slash commands).
   - Under **Bot Permissions**, check:
     - `Send Messages`
     - `Read Messages/View Channels`
     - `Read Message History`
     - `Embed Links`
     - `Connect` (required for `/join` voice calls)
     - `Speak` (required for `/join` voice calls)
   - Copy the generated URL and open it in your browser to invite the bot to your Discord server.

---

### 3. Set Up LM Studio (Local Model)

1. Open **LM Studio**.
2. Download any model (e.g. *Llama 3*, *Mistral*, *Qwen*, *Gemma*).
3. Click the **Developer** tab (`<->` or "Local Server") on the left sidebar.
4. Load your model and click **Start Server** (default port: `1234`).
5. *Note on Authentication*: If LM Studio has **"Require API Token"** enabled:
   - Generate an API token under the Local Server tab in LM Studio and paste it into `.env` as `LM_STUDIO_API_KEY=...`
   - Or toggle off "Require API Token" in LM Studio settings.

---

### 4. Test Connectivity

Run the diagnostics script inside the virtual environment:

```powershell
.\venv\Scripts\python.exe test_connection.py
```

This will check:
- If `DISCORD_TOKEN` is configured.
- If LM Studio local server is online and which model is loaded.
- If Google Gemini API is working and test a live completion.

---

### 5. Run the Bot

Double click `run.bat` or run in PowerShell:

```powershell
.\run.ps1
```

Or manually:
```powershell
.\venv\Scripts\python.exe bot.py
```

### 6. Stop the Bot

Run in PowerShell:
```powershell
.\stop.ps1
```
Or double-click `stop.bat`.

---

## 💬 Bot Commands & Interactions

| Interaction | Description |
| :--- | :--- |
| **`/ask <prompt>`** | Primary slash command to query the AI with thinking status |
| **`/join [channel] [voice]`** | Join a voice call using `gemini-4-live` for two-way live voice chat |
| **`/say <message>`** | Send a text prompt into the active voice call |
| **`/leave`** | Leave the current voice call and stop the Gemini Live session |
| **Reply to Bot** | Simply click **Reply** on any message sent by the bot — no `/ask` needed! The bot links its response directly back to your reply. |
| **`@Bot <question>`** | Mention the bot in any channel to start a conversation |
| **`/status`** | Rich embed showing LM Studio & Gemini connection health and active model routing |
| **`/mode <mode>`** | Switch between `auto`, `lm_studio`, or `gemini` live |
| **`/geminimode <mode>`** | Configure Gemini routing: `Auto Upgrade` (3.5 Lite ↔ 4 Hydrogen), `Flash Lite only`, or `4 Hydrogen only` |
| **`/mydata`** | View your encrypted memory profile and facts remembered by the bot |
| **`/remember <fact>`** | Manually tell the bot a personal preference or fact to remember |
| **`/delmydata`** | Permanently erase your profile, identity, and all memories from the database |
| **`/dashboard`** | Direct link to the real-time Web Monitoring Dashboard (`http://localhost:5000`) |
| **`/clear`** | Clear conversational context memory for this channel |
| **`/help`** | Display slash command guide and help info |

> 👥 **Multi-User Awareness & MCP-Style Memory**: Every user message in context is tagged with `[DisplayName (ID: UserID)]`. When personal info is detected or when you use **`/remember <fact>`**, **ONLY the local LLM (LM Studio, never Gemini)** is called in an isolated sandbox to classify "what is what" (preferred nickname, categorized attributes like occupation, study, location, and facts). Data is stored directly into the encrypted SQLite database (`user_memory.db`) with **AES-128-CBC (Fernet)**. You can inspect your profile anytime with **`/mydata`** or permanently wipe your record using **`/delmydata`**.

---

## ⚡ Web Dashboard (`http://localhost:5000`)
- **Live Stream**: Real-time prompt reception, inference timing, completed answers, and failover diagnostics (newest events at top).
- **Mode Switching**: Switch inference mode (`auto`, `lm_studio`, `gemini`) live directly from the UI.
- **Memory Monitor**: Live counter of encrypted user profiles and memories stored locally.
- **Bot Restart**: Click **🔄 Restart Bot** to re-launch the Python process and reload all modified code or `.env` files without touching the terminal.


