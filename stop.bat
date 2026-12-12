@echo off
title Stop Discord LLM Bot
echo Stopping any running Discord bot processes...

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop.ps1"
pause
