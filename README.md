# banana-live2d-player

[![npm version](https://img.shields.io/npm/v/banana-live2d-player)](https://www.npmjs.com/package/banana-live2d-player)
[![license](https://img.shields.io/npm/l/banana-live2d-player)](./LICENSE.md)
[![CI](https://github.com/banana-live2d/banana-live2d-player/actions/workflows/ci.yml/badge.svg)](https://github.com/banana-live2d/banana-live2d-player/actions/workflows/ci.yml)

WebGL2 2.5D character player with spring-pendulum physics, lip sync, and face tracking.

## Features

- **Lightweight core entry**: `banana-live2d-player` has zero third-party imports (`@mediapipe/tasks-vision` and `pinyin-pro` are included as dependencies and lazily loaded only when webcam tracking or Chinese viseme alignment is used).
- **WebGL2 2.5D renderer** (`Live2DWebGLRenderer`) with 9-axis head turns, eye/mouth deformation, part visibility/opacity controls, and transparent canvas compositing.
- **Spring-pendulum physics** (`Live2DPhysicsEngine`) for hair, ears, cloth, eye jelly, automatic breathing, and auto-blink.
- **Framework-free player** (`CuteRigPlayer` / `createPlayer`) with smooth expression blending, cursor follow, and deterministic `step(dt)` execution for custom loops or headless testing.
- **Tree-shakeable subpath exports** for core rendering, lip sync (`/lipsync`, `/lipsync/pinyin`), and face/gyro tracking (`/tracking`, `/tracking/webcam`).
- **Full TypeScript support** with ESM output and bundled `.d.ts` declarations.

## Installation

```bash
pnpm add banana-live2d-player
# or
npm install banana-live2d-player
```

## Quick Start

```ts
import { createPlayer } from 'banana-live2d-player'

const canvas = document.querySelector<HTMLCanvasElement>('#stage')!

const player = await createPlayer(canvas, {
  rigUrl: 'https://cdn.example.com/models/character/rig.json',
  autoBlink: true,
  autoBreath: true,
  cursorFollow: true,
  view: { zoom: 1.0, panY: -0.04 },
})

// Switch expressions smoothly
player.setExpression('happy')

// Adjust camera framing
player.setView({ zoom: 1.15, panX: 0, panY: -0.06 })

// Override individual Live2D parameters
player.setParam('ParamMouthOpenY', 0.6)

// Clean up WebGL resources and event listeners when unmounting
// player.destroy()
```

## Subpath Entry Points

### 1. Core — `banana-live2d-player`

Exports `createPlayer`, `CuteRigPlayer`, `Live2DWebGLRenderer`, `Live2DPhysicsEngine`, `loadRigFromUrl`, `parseRigManifest`, `deriveRigCapabilities`, role/anchor helpers, and all core TypeScript types.

For custom animation loops or deterministic frame stepping, disable `autoPlay` and call `step(dtSec)` manually:

```ts
import { createPlayer } from 'banana-live2d-player'

const player = await createPlayer(canvas, {
  rigUrl: '/models/character/rig.json',
  autoPlay: false,
})

player.step(1 / 60)
```

### 2. Lip Sync — `banana-live2d-player/lipsync`

**Live microphone lip sync (`AudioLipSyncAnalyzer`):**

```ts
import { AudioLipSyncAnalyzer } from 'banana-live2d-player/lipsync'

const mic = new AudioLipSyncAnalyzer()
await mic.start()

function tick() {
  if (!mic.isRunning()) return
  player.setParam('ParamMouthOpenY', mic.getMouthOpen())
  requestAnimationFrame(tick)
}
tick()

// Later:
// mic.stop()
```

**Offline audio & text viseme alignment (`buildVisemeTimeline`, `buildVisemeTimelineSync`, `analyzeAudioBuffer`, `alignTimelineToAudio`):**

```ts
import {
  alignTimelineToAudio,
  analyzeAudioBuffer,
  buildVisemeTimeline,
  buildVisemeTimelineSync,
  findSegmentAt,
} from 'banana-live2d-player/lipsync'

const analysis = analyzeAudioBuffer(audioBuffer)

// Pure synchronous builder (zero `pinyin-pro` reference; ideal for English/Japanese or custom pinyin)
const latinTimeline = buildVisemeTimelineSync('Hello world!')

// Async builder: accepts `rate` or `{ rate?, pinyin? }` (lazily loads `pinyin-pro` for Chinese if omitted)
const rawTimeline = await buildVisemeTimeline('你好世界', { rate: 1 })
const aligned = alignTimelineToAudio(rawTimeline, analysis)

// Look up active viseme at playback time (ms)
const seg = findSegmentAt(aligned, currentTimeMs)
```

For explicit opt-in Chinese pinyin loading, you can also import from `banana-live2d-player/lipsync/pinyin`:

```ts
import { buildChineseVisemeTimeline, loadPinyin } from 'banana-live2d-player/lipsync/pinyin'

const tl = await buildChineseVisemeTimeline('你好世界')
// Or inject `pinyin` into `buildVisemeTimelineSync`:
const pinyin = await loadPinyin()
const syncTl = buildVisemeTimelineSync('你好世界', { pinyin })
```

### 3. Face & Motion Tracking — `banana-live2d-player/tracking`

**Webcam ARKit 52 tracking (`WebcamFaceTracker`):**

You can import `WebcamFaceTracker` from either `banana-live2d-player/tracking` or the dedicated opt-in subpath `banana-live2d-player/tracking/webcam`:

```ts
import { WebcamFaceTracker } from 'banana-live2d-player/tracking/webcam'

const tracker = new WebcamFaceTracker({
  // Optional: override default MediaPipe CDN paths for self-hosting
  // wasmPath: '/mediapipe/wasm',
  // modelAssetPath: '/mediapipe/face_landmarker.task',
  // Optional: called on every start(), for example to open the camera the user picked
  // getUserMedia: ({ video, ...rest }) =>
  //   navigator.mediaDevices.getUserMedia({ ...rest, video: { ...video, deviceId: { exact: cameraId } } }),
})

// Camera rate: 30 captures at 30 FPS; 60 and 0 (unlimited, the default) at 60 FPS where supported.
// Can also be called while tracking runs.
await tracker.setCaptureFpsLimit(trackingConfig.webcamFpsLimit)

await tracker.start(videoEl)
tracker.calibrateNeutral()

// Inside your render loop, once per drawn frame (motion between camera frames is filled in):
// telemetry.cameraFps: camera frames per second reaching the page. telemetry.fps: detections per second.
const { params, telemetry } = tracker.step(trackingConfig)
if (params) {
  player.setParams(params)
}

// Later:
// tracker.stop()
```

**Mobile gyroscope tracking (`DeviceGyroTracker`):**

```ts
import { DeviceGyroTracker } from 'banana-live2d-player/tracking'

const gyro = new DeviceGyroTracker()
const res = await gyro.start()

if (res.ok) {
  const { params } = gyro.step(1 / 60)
  player.setParams(params)
}

// Later:
// gyro.stop()
```

Also exports `IPhoneVtsTracker` for iPhone VTube Studio bridge telemetry and pure ARKit/eye/mouth/head mapping helpers.

## API Reference

### `CuteRigPlayerOptions`

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `rigUrl` | `string` | — | URL to `rig.json` loaded automatically by `createPlayer` |
| `manifest` | `RigManifest` | — | Pre-parsed `RigManifest` loaded automatically by `createPlayer` |
| `renderConfig` | `CharacterRenderConfig` | — | Character render tuning (hair hang, bangs shadow, etc.) |
| `physicsConfig` | `Partial<PhysicsConfig>` | — | Physics overrides (stiffness, damping, blink interval, etc.) |
| `renderOptions` | `Partial<RenderOptions>` | — | Visual options (`backgroundStyle`, wireframe/pivot debug, etc.) |
| `view` | `PlayerViewOptions` | `{ zoom: 1, panX: 0, panY: -0.04 }` | Initial camera framing (`zoom`, `panX`, `panY`) |
| `autoBlink` | `boolean` | `true` | Enable automatic blinking |
| `autoBreath` | `boolean` | `true` | Enable automatic breathing |
| `cursorFollow` | `boolean` | `true` | Automatically follow pointer movement on `window` |
| `autoPlay` | `boolean` | `true` | Start `requestAnimationFrame` loop automatically in `createPlayer` |
| `resolveAssetUrl` | `(src, part) => string` | — | Custom resolver for part image URLs |
| `loadImage` | `(url) => Promise<HTMLImageElement>` | — | Custom image loader (e.g. Blob / cached textures) |
| `fetch` | `typeof fetch` | `globalThis.fetch` | Custom `fetch` implementation for `loadRigUrl` |
| `onError` | `(error: unknown) => void` | — | Hook for errors thrown during the animation loop |
| `renderer` | `PlayerRendererLike` | `Live2DWebGLRenderer` | Custom or headless renderer backend |

### `CuteRigPlayer` Methods

| Method | Description |
| --- | --- |
| `loadRigUrl(rigUrl, options?)` | Fetch, validate, and load a `rig.json` manifest from URL |
| `loadManifest(manifest, renderConfig?, signal?)` | Load a pre-parsed `RigManifest` directly |
| `setExpression(id)` / `getExpressions()` / `getActiveExpression()` | Blend to an expression preset (`null` or `'neutral'` resets) |
| `setParam(id, value)` / `setParams(patch)` / `clearParamOverrides()` | Apply or clear manual Live2D parameter overrides |
| `setExternalForce(force)` | Inject external gravity/shake force (e.g. from `DeviceGyroTracker`) into physics |
| `setCursor(x, y)` / `setCursorFollow(enabled)` | Manually set normalized gaze target `[-1, 1]` or toggle pointer tracking |
| `setView({ zoom?, panX?, panY? })` | Update camera zoom (`0.25..4.0`) and pan (`-2..2`) |
| `setPhysicsConfig(patch)` / `setRenderOptions(patch)` | Update physics or renderer options at runtime |
| `setPartState(partId, { visible?, opacity? })` | Toggle visibility or opacity (`0..1`) of an individual part |
| `getParams()` | Return a snapshot of the latest solved `ParamValues` |
| `step(dtSec, nowSec?)` | Advance cursor, expressions, physics, and render a single frame |
| `play()` / `pause()` / `isPlaying()` | Control the internal `requestAnimationFrame` loop |
| `destroy()` | Stop animation, detach listeners, abort pending loads, and dispose WebGL resources |

## Browser Requirements

- **Core renderer**: Any modern browser with **WebGL2** support (Chrome, Safari, Firefox, Edge).
- **Lip sync**: Requires **Web Audio API** (`AudioContext`, `navigator.mediaDevices.getUserMedia` for live microphone).
- **Tracking**: Requires HTTPS for webcam (`getUserMedia`) and mobile motion sensors (`DeviceOrientationEvent`).

## Development

```bash
pnpm run lint          # Lint with oxlint
pnpm run lint:fix      # Auto-fix lint issues with oxlint
pnpm run format        # Format code with oxfmt
pnpm run format:check  # Check formatting with oxfmt
pnpm run knip          # Check for unused files, exports, and dependencies
pnpm run typecheck     # TypeScript typecheck
pnpm run build         # Build ESM + .d.ts + publint check via tsdown
pnpm run test --run    # Run Vitest unit & API snapshot tests
pnpm run dev:demo      # Launch standalone vanilla HTML demo (port 5174)
```

## License

[AGPL-3.0-only](./LICENSE.md)
