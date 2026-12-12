# PowerShell script to stop any running Discord LLM Bot (Rust) processes
$procs = Get-Process -Name "gemini-on-discord" -ErrorAction SilentlyContinue

if ($procs) {
    foreach ($p in $procs) {
        Write-Host "Stopping bot process PID $($p.Id)..." -ForegroundColor Yellow
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[OK] Discord LLM Bot stopped successfully." -ForegroundColor Green
} else {
    Write-Host "[INFO] No running bot processes were found." -ForegroundColor Cyan
}
