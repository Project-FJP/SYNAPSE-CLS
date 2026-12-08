#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== SYNAPSE-CLS Observatory Windows 10/11 Installer ===" -ForegroundColor Cyan

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RootDir

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js (>= 20 LTS) wurde nicht gefunden. Bitte unter https://nodejs.org installieren."
    exit 1
}

$NodeVersion = (& node -v).Trim()
Write-Host "Gefundene Node.js-Version: $NodeVersion"

Write-Host "Installiere Abhaengigkeiten..."
& npm install
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Erstelle Produktions-Build..."
& npm run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BatchLauncher = Join-Path $RootDir "installers\windows\SYNAPSE-Observatory.bat"
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"

$WshShell = New-Object -ComObject WScript.Shell
foreach ($Dir in @($DesktopDir, $StartMenuDir)) {
    if (Test-Path $Dir) {
        $ShortcutPath = Join-Path $Dir "SYNAPSE-CLS Observatory.lnk"
        $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
        $Shortcut.TargetPath = $BatchLauncher
        $Shortcut.WorkingDirectory = $RootDir
        $Shortcut.Description = "SYNAPSE-CLS Observatory Desktop App"
        $Shortcut.Save()
        Write-Host "Verknuepfung erstellt: $ShortcutPath"
    }
}

Write-Host "`nInstallation abgeschlossen! Starte die App ueber die Desktop-Verknuepfung oder:" -ForegroundColor Green
Write-Host "  $BatchLauncher"
