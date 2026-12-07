---
name: "SYNAPSE-CLS Observatory"
description: "Clinical, high-precision dark-mode design system for real-time AI cognitive memory observability and neural telemetry."
---

## Overview

SYNAPSE-CLS is a clinical, technically authoritative observability interface built for ML engineers and system architects monitoring an autonomous AI agent's brain-inspired long-term memory in real time. Inspired by Linear, Datadog, and Vercel, the aesthetic is calm, high-precision, and information-dense without clutter.

Depth is conveyed through subtle tonal elevation steps over a deep dark slate canvas (`#0B0F17`), crisp 1px hairline borders (`#1E293B`), and disciplined semantic color coding where electric cyan, emerald, amber, and rose strictly communicate memory state, encoding activity, and neuromodulatory telemetry.

## Colors

The palette anchors on a deep dark slate ground (`#0B0F17`) paired with 1px hairline borders (`#1E293B`) to maintain a calm, clinical observatory environment. High-contrast semantic status colors are reserved exclusively for cognitive state and telemetry:

- **Primary (Electric Cyan `#06B6D4`):** Active encoding, primary actions, and live data flow.
- **Verified (Emerald `#10B981`):** Verified, consolidated memories and healthy system status.
- **Probable (Amber `#F59E0B`):** Probable or reconstructed memory traces and elevated salience warnings.
- **Quarantined (Rose `#F43F5E`):** Quarantined traces, memory conflicts, and critical alerts.

```yaml
colors:
  primary: "#06B6D4"
  on-primary: "#001F26"
  primary-container: "#003640"
  on-primary-container: "#ACEDFF"
  verified: "#10B981"
  on-verified: "#002113"
  verified-container: "#003824"
  on-verified-container: "#6FFBBE"
  probable: "#F59E0B"
  on-probable: "#2A1700"
  probable-container: "#472A00"
  on-probable-container: "#FFDDB8"
  quarantined: "#F43F5E"
  on-quarantined: "#40000D"
  quarantined-container: "#67001B"
  on-quarantined-container: "#FFDADB"
  surface: "#0B0F17"
  surface-container-low: "#101622"
  surface-container: "#141B29"
  surface-container-high: "#1E293B"
  on-surface: "#F1F5F9"
  on-surface-variant: "#94A3B8"
  outline: "#334155"
  outline-variant: "#1E293B"
```

## Typography

A dual-typeface system pairs **Inter** for clean geometric UI labels, navigation, and headings with **JetBrains Mono** for all live metrics, timestamps, memory slot indices, and telemetry readouts. All numeric readouts use tabular figures (`tabular-nums`) for vertical alignment.

```yaml
typography:
  headline-lg:
    fontFamily: "Inter"
    fontSize: 24px
    fontWeight: 600
    lineHeight: 32px
    letterSpacing: -0.02em
  headline-md:
    fontFamily: "Inter"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: -0.015em
  title-md:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: -0.01em
  body-md:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0em
  body-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 16px
    letterSpacing: 0em
  label-lg:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0em
  label-sm:
    fontFamily: "Inter"
    fontSize: 11px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.02em
  mono-lg:
    fontFamily: "JetBrains Mono"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.02em
  mono-md:
    fontFamily: "JetBrains Mono"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0em
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 11px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.01em
```

## Layout & Spacing

The application uses a fixed 240px persistent left navigation sidebar paired with a fluid main observatory workspace optimized for `1440x900` desktop viewports. A strict 4px base grid governs all padding, card gutters, and component spacing, keeping dense telemetry scannable without visual crowding.

```yaml
spacing:
  xs: 4px
  sm: 8px
  md: 12px
  lg: 16px
  xl: 20px
  2xl: 24px
  3xl: 32px
```

## Elevation & Depth

Elevation relies strictly on **low-contrast hairline outlines** (`1px solid #1E293B`) and subtle tonal surface stepping (`surface` `#0B0F17` → `surface-container-low` `#101622` → `surface-container` `#141B29`). Drop shadows are avoided to preserve crisp clinical legibility; active states and selected graph nodes use subtle 1px semantic borders rather than heavy glows or blurs.

## Shapes

Corners are crisp and engineered—tight `6px` and `8px` radii for panels, cards, and interactive controls, and `9999px` pills reserved exclusively for compact status indicators and confidence badges.

```yaml
rounded:
  sm: 4px
  DEFAULT: 6px
  md: 8px
  lg: 10px
  full: 9999px
```

## Motion & Micro-interaction

Motion is immediate, damped, and mechanical. Interactive controls respond in 120ms with no overshoot. Live data-flow indicators in the Dual-Memory Architecture graph animate opacity and dash offset smoothly to convey directional encoding without distracting from numeric telemetry. Respect `prefers-reduced-motion`.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  panel-enter:
    duration: 200ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
```

## Voice & Content Strategy

- **Tone:** Clinical, precise, and unembellished. Use exact system terminology ("Hippocampal Index", "CA3 Load", "Reward RPE", "Sleep Replay Cycle", "Safe Pruning") rather than marketing language.
- **Capitalization:** Title Case for navigation items, KPI card titles, and primary action buttons; uppercase monospace for compact status badges (`VERIFIED`, `UNVERIFIED`, `ONLINE`).
- **Numbers & Units:** Always use `tabular-nums` in `JetBrains Mono` for counts, percentages, latencies, and timestamps (`14ms`, `0.88`, `+0.42`, `9 / 16`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Typography** → `@components/typography.html` — `typography-display`, `typography-body`, `typography-label`
