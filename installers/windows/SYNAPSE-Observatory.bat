@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\..\.."

set "NODE_ENV=production"
if "%PORT%"=="" set "PORT=3000"
set "HOST=127.0.0.1"

if not exist "dist\index.html" (
  echo [SYNAPSE-CLS] Erstelle Produktions-Build...
  call npm run build
  if errorlevel 1 exit /b 1
)

echo [SYNAPSE-CLS] Starte Observatory Desktop-Server auf http://127.0.0.1:%PORT% ...
start "SYNAPSE-CLS Server" /min cmd /c "node server.ts"

set /a tries=0
:waitloop
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:%PORT%/api/os/health' -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %errorlevel%==0 goto openapp
set /a tries+=1
if %tries% GEQ 30 (
  echo [SYNAPSE-CLS] Server hat nicht rechtzeitig geantwortet.
  exit /b 1
)
timeout /t 1 /nobreak >nul
goto waitloop

:openapp
where msedge >nul 2>nul
if %errorlevel%==0 (
  start "" msedge --app=http://127.0.0.1:%PORT%
  exit /b 0
)
where chrome >nul 2>nul
if %errorlevel%==0 (
  start "" chrome --app=http://127.0.0.1:%PORT%
  exit /b 0
)
start "" "http://127.0.0.1:%PORT%"
exit /b 0
