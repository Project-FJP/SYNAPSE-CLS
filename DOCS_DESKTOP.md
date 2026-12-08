# SYNAPSE-CLS Observatory – Desktop-, Hermes- & Claude-Anleitung (`v5.0.0`)

## 1. Übersicht & Architektur
Die Anwendung trennt strikt zwischen:
- **UI & Fenstermanager (`src/components/`, `src/core/windowManager.ts`)**: Frei bewegliche, skalierbare, minimier- und maximierbare Fenster mit Zustandspersistenz.
- **Adapter-Schicht (`src/adapters/platformAdapter.ts`)**: Plattformneutrale Steuerung für *Standalone Desktop*, *Hermes Desktop* (Mehrfenster & Sitzungsauslagerung über `Cmd/Ctrl+Shift+N` / BroadcastChannel) und *Claude Desktop / Claude Code* (MCP-Konfiguration).
- **OS-Bridge & Server (`server.ts`, `src/server/osBridge.ts`, `scripts/synapse-worker.mjs`)**: Echte Kindprozess-Verwaltung (inkl. `python -m synapse_cls --mode selftest`), abgesicherte Datei-Lese-/Schreibzugriffe in `.synapse-data/`, strukturierte Zeitstempel-Logs, Systemdiagnose und sicheres Diagnose-Terminal.

---

## 2. Alle 6 Fenster & Funktionen

1. **Hauptfenster (`MainObservatoryWindow.tsx`)**:
   - Zentrale Navigation zwischen *Übersicht & Topologie*, *Retrieval & Audit*, *Schlaf & Pruning*, *Trace-Simulator* und *Kognition v5.0*.
   - Schnellstart-Leiste für alle 5 weiteren Fenster, Neuromodulator-Steuerung (ACh Encoding/Retrieval), Sleep Replay, Safe Pruning und Live-Anbindung an `python -m synapse_cls --mode api` (`synapse_cls/api/app.py`).
2. **Dashboard (`DashboardWindow.tsx`)**:
   - Live-KPIs, interaktive SVG-Zeitreihen (Recall-Latenz & Prädiktionsfehler), Subsystem- & Trust-Filter, Volltextsuche, Auto-Refresh-Schalter, manuelle Aktualisierung sowie **CSV- & JSON-Export** (Download + Speicherung im Datenordner).
3. **Sitzungen & Agenten (`SessionsAgentsWindow.tsx`)**:
   - Echte OS-Prozesse (`synapse-memory-worker`, `synapse-sleep-daemon`, `synapse-mcp-bridge`, `python-core-selftest` via `python -m synapse_cls --mode selftest`) mit **Start**, **Stopp**, **Neustart**, **Status (Ping)**, PID, Uptime und Live-Ausgabe.
   - Verwaltung von Hermes/Claude/ChatGPT-Sitzungen (Trust-Tier, Quarantäne inkl. `PUT /agents/{agent_id}/policy`-Abgleich, neue Sitzung anlegen, **Herauslösen in eigenes Fenster**).
4. **Log & Terminal (`LogTerminalWindow.tsx`)**:
   - Strukturierte Zeitstempel-Logs (`INFO`, `WARN`, `ERROR`, `DEBUG`), Volltextsuche, Level-Filter, Löschen, Export als `.log` oder `.json` sowie sicheres Diagnose-Terminal (`help`, `health`, `sysinfo`, `ps`, `ls`, `cat`, `python-check`).
5. **Einstellungen (`SettingsWindow.tsx`)**:
   - Validierte Konfiguration (Adapter-Modus, Python-API-URL, Aktualisierungsintervall, Pruning-Schwelle, Circuit-Breaker-Limit, WM-Kapazität, Export-Ordner, Benachrichtigungen, Fensterlayout-Speicherung) mit atomarer Persistenz in `.synapse-data/settings.json` und `localStorage`.
6. **Hilfe & Diagnose (`HelpDiagnosticsWindow.tsx`)**:
   - Echtzeit-Systemdaten (OS, Architektur, CPU, RAM, Node.js, Python, Dateirechte), ausführbare Selbsttests (Dateisystem Schreib-/Lesetest, Pfadschutz-Test, OS-Prozess-Start/Stopp), Fehler-Simulation, eingebauter Dateimanager-Editor, Tastaturkürzel und Claude/GitHub Setup-Generator (`v5.0.0`).

---

## 3. Installation & Start (Windows 10/11, macOS & Linux)

### Voraussetzungen
- **Node.js 20 LTS oder 22+** (zwingend für Server, OS-Bridge & UI)
- Optional **Python 3.12+** + `pip install -e "./synapse_cls[api,mcp,dev]"` für den nativen Python-Backend-Daemon (`python -m synapse_cls --mode api` bzw. `--mode mcp`)

### Windows 10 / 11 (ohne manuelle Nacharbeit)
1. PowerShell im Projektordner öffnen und Installer ausführen:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\installers\windows\install-windows.ps1
   ```
2. Danach über die erzeugte Desktop-/Startmenü-Verknüpfung **„SYNAPSE-CLS Observatory“** (oder direkt `installers\windows\SYNAPSE-Observatory.bat`) starten. Die App öffnet sich direkt als eigenständiges Fenster in Edge/Chrome.

### macOS & Linux
1. Installer einmalig ausführen:
   ```bash
   chmod +x installers/unix/install.sh
   ./installers/unix/install.sh
   ```
2. Starten mit:
   ```bash
   ./installers/unix/start.sh
   ```

### Optionaler nativer Electron-Desktop-Start
Falls `electron` global oder lokal installiert ist:
```bash
npx electron electron/main.cjs
```
Unterstützt natives `Cmd/Ctrl + Shift + N` zum Herauslösen eigener Fenster (ideal für Hermes Desktop).

### Integration in Hermes & Claude Desktop
- **Hermes Desktop**: Im Kopfmenü Adapter `Hermes Desktop` wählen. Mit `Cmd/Ctrl + Shift + N` oder „Herauslösen“ öffnen sich parallele Sitzungsfenster mit `BroadcastChannel`-Synchronisation.
- **Claude Desktop (macOS / Windows / Linux Beta)**: Im Fenster **Hilfe & Diagnose** den Button **„Claude-Config schreiben“** oder den integrierten Setup-Generator nutzen und den erzeugten `claude_desktop_config.json`-Eintrag (`-m synapse_cls --mode mcp --db-path ...`) übernehmen.
