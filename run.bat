@echo off
setlocal
cd /d "%~dp0"

if not exist ".logs" mkdir ".logs"

REM Launch Web Studio hidden in the background, wait for port 8585, open browser, then close terminal
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; $url='http://127.0.0.1:8585/favicon.ico'; $ready=$false; try { $null=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 1; $ready=$true } catch {}; if (-not $ready) { Start-Process -FilePath 'python' -ArgumentList '-m','uvicorn','server.main:app','--host','127.0.0.1','--port','8585' -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput '.logs\server.log' -RedirectStandardError '.logs\server_error.log'; for ($i=0; $i -lt 30; $i++) { Start-Sleep -Milliseconds 500; try { $null=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 1; $ready=$true; break } catch {} } }; if ($ready) { Start-Process 'http://127.0.0.1:8585/sync'; exit 0 } else { exit 1 }"

if %errorlevel% neq 0 (
    echo [ERROR] Web Studio server failed to start on http://127.0.0.1:8585.
    if exist ".logs\server_error.log" (
        echo --- .logs\server_error.log ---
        type ".logs\server_error.log"
    )
    pause
    exit /b 1
)

exit /b 0
