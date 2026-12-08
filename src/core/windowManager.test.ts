import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cascadeWindows,
  closeWindow,
  createDefaultWindows,
  focusWindow,
  mergePersistedWindows,
  moveWindow,
  openDetachedSessionWindow,
  openOrFocusWindow,
  resizeWindow,
  tileOpenWindows,
  toggleMaximizeWindow,
  toggleMinimizeWindow,
} from './windowManager';

const VIEWPORT = { width: 1380, height: 780 };

test('createDefaultWindows initializes all 6 required windows', () => {
  const wins = createDefaultWindows(VIEWPORT);
  const ids = wins.map((w) => w.id);
  assert.deepEqual(ids, ['main', 'dashboard', 'sessions', 'logs', 'settings', 'diagnostics']);
  assert.equal(wins.filter((w) => w.isOpen).length, 3);
});

test('openOrFocusWindow opens closed window and brings it to front', () => {
  let wins = createDefaultWindows(VIEWPORT);
  wins = openOrFocusWindow(wins, 'settings', VIEWPORT);
  const settings = wins.find((w) => w.id === 'settings')!;
  assert.equal(settings.isOpen, true);
  assert.equal(settings.isMinimized, false);
  const maxZ = Math.max(...wins.map((w) => w.zIndex));
  assert.equal(settings.zIndex, maxZ);

  wins = focusWindow(wins, 'main');
  const main = wins.find((w) => w.id === 'main')!;
  assert.ok(main.zIndex > settings.zIndex);
});

test('moveWindow and resizeWindow clamp coordinates and enforce minimum dimensions', () => {
  let wins = createDefaultWindows(VIEWPORT);
  wins = moveWindow(wins, 'main', -200, 9999, VIEWPORT);
  const moved = wins.find((w) => w.id === 'main')!;
  assert.ok(moved.x >= 0);
  assert.ok(moved.y <= VIEWPORT.height - 48);

  wins = resizeWindow(wins, 'main', 120, 80, VIEWPORT);
  const resized = wins.find((w) => w.id === 'main')!;
  assert.equal(resized.width, resized.minWidth);
  assert.equal(resized.height, resized.minHeight);
});

test('minimize, maximize, close, tile, and cascade transitions work cleanly', () => {
  let wins = createDefaultWindows(VIEWPORT);
  wins = toggleMinimizeWindow(wins, 'dashboard');
  assert.equal(wins.find((w) => w.id === 'dashboard')!.isMinimized, true);

  wins = toggleMaximizeWindow(wins, 'main');
  assert.equal(wins.find((w) => w.id === 'main')!.isMaximized, true);

  wins = closeWindow(wins, 'sessions');
  assert.equal(wins.find((w) => w.id === 'sessions')!.isOpen, false);

  wins = openOrFocusWindow(wins, 'logs', VIEWPORT);
  wins = tileOpenWindows(wins, VIEWPORT);
  const openWins = wins.filter((w) => w.isOpen && !w.isMinimized);
  assert.ok(openWins.every((w) => w.isMaximized === false && w.width >= 320));

  // All 6 core + 1 detached window must tile without pairwise overlap
  let allSeven = createDefaultWindows({ width: 1440, height: 812 }).map((w) => ({ ...w, isOpen: true }));
  allSeven = openDetachedSessionWindow(
    allSeven,
    { sessionId: 'h_tile', title: 'Hermes Tile', subtitle: 'Detached' },
    { width: 1440, height: 812 }
  ).windows;
  allSeven = tileOpenWindows(allSeven, { width: 1440, height: 812 });
  const tiled = allSeven.filter((w) => w.isOpen && !w.isMinimized);
  assert.equal(tiled.length, 7);
  for (let i = 0; i < tiled.length; i += 1) {
    for (let j = i + 1; j < tiled.length; j += 1) {
      const a = tiled[i];
      const b = tiled[j];
      const overlaps =
        a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
      assert.equal(overlaps, false, `Windows ${a.id} and ${b.id} must not overlap when tiled`);
    }
  }

  wins = cascadeWindows(wins, VIEWPORT);
  assert.ok(wins.find((w) => w.id === 'logs')!.x >= 18);
});

test('Hermes detached session windows open, focus without duplicating, and close cleanly', () => {
  let wins = createDefaultWindows(VIEWPORT);
  const first = openDetachedSessionWindow(
    wins,
    { sessionId: 'hermes_1', title: 'Hermes Session 1', subtitle: 'Detached' },
    VIEWPORT
  );
  wins = first.windows;
  assert.equal(wins.filter((w) => w.kind === 'detached_session').length, 1);

  const second = openDetachedSessionWindow(
    wins,
    { sessionId: 'hermes_1', title: 'Hermes Session 1', subtitle: 'Detached' },
    VIEWPORT
  );
  wins = second.windows;
  assert.equal(wins.filter((w) => w.kind === 'detached_session').length, 1);

  wins = closeWindow(wins, first.createdId);
  assert.equal(wins.filter((w) => w.kind === 'detached_session').length, 0);
});

test('mergePersistedWindows restores saved bounds clamped to current viewport', () => {
  const defaults = createDefaultWindows(VIEWPORT);
  const modified = defaults.map((w) =>
    w.id === 'settings' ? { ...w, isOpen: true, x: 300, y: 120, width: 650, height: 480 } : w
  );
  const restored = mergePersistedWindows(modified, { width: 1000, height: 600 });
  const settings = restored.find((w) => w.id === 'settings')!;
  assert.equal(settings.isOpen, true);
  assert.equal(settings.x, 300);
  assert.equal(settings.y, 120);
});
