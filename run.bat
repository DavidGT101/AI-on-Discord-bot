@echo off
title Discord LLM Bot (Rust Native)
cd /d "%~dp0"

echo ========================================================
echo          Starting Discord LLM Bot (Rust)...
echo ========================================================

if not exist "target\release\gemini-on-discord.exe" (
    echo [INFO] Building Rust release binary...
    "%USERPROFILE%\.cargo\bin\cargo.exe" build --release
    if errorlevel 1 (
        echo [ERROR] Cargo build failed!
        pause
        exit /b 1
    )
)

target\release\gemini-on-discord.exe
if errorlevel 1 (
    echo.
    echo Bot stopped with an error. Check the messages above.
    pause
)
