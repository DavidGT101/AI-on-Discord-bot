# PowerShell Launcher for Discord LLM Bot (Pure Rust)
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "        Starting Discord LLM Bot (Rust Native)...       " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$ExePath = Join-Path $ScriptDir "target\release\gemini-on-discord.exe"

if (-not (Test-Path $ExePath)) {
    Write-Host "[INFO] Release binary not found, building with cargo..." -ForegroundColor Yellow
    & "$env:USERPROFILE\.cargo\bin\cargo.exe" build --release
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Cargo build failed!" -ForegroundColor Red
        exit 1
    }
}

& $ExePath
