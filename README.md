# h3 studio

**A local web control surface for [h3.c](https://github.com/janishar/h3.c)** — native
MiniMax-H3 video/audio inference on Apple Silicon.

h3 studio is a Go stdlib-only web server (no JS build step, no third-party Go
dependencies) that drives the `h3` binary: it builds the CLI
arguments, runs one-shot or interactive sessions, manages references and
anchors, queues renders, chains shots together, and surfaces live profiling
output — all from a browser tab, with nothing sent off your machine.

[![Go](https://img.shields.io/badge/Go-1.27%2B-00ADD8?logo=go&logoColor=white)](go.mod)
[![Platform](https://img.shields.io/badge/platform-macOS%20%28Apple%20Silicon%29-lightgrey?logo=apple)](#requirements)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

<p align="center">
  <img src="docs/assets/screenshot-1.png" alt="h3 studio web UI: a render in progress with live preview, terminal output, take history, and timeline panels" width="100%">
</p>

## Motivation

Video diffusion on Apple Silicon is underserved. ComfyUI has no first-class
MLX support, so it's stuck running these models through PyTorch's `mps`
backend — which is slow for this workload and holds onto a lot more unified
memory than the model actually needs, on hardware where that memory is
shared with everything else running. h3.c takes a different approach: it's a
native Metal implementation with no PyTorch/MLX in the loop, built
specifically for MiniMax-H3 on Apple GPUs. h3 studio exists to make that
engine usable as a real tool — a browser UI over the CLI — without pulling in
a Python stack or a node-graph app to get there.

## Table of contents

- [Motivation](#motivation)
- [Requirements](#requirements)
- [Installation](#installation)
- [Downloading the weights (deduplicated)](#downloading-the-weights-deduplicated)
- [Usage](#usage)
- [Features](#features)
- [Sessions and state](#sessions-and-state)
- [Notes for an external drive](#notes-for-an-external-drive)
- [Security](#security)
- [Limits](#limits)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Requirements

### Hardware and OS

- **Apple Silicon Mac.** h3.c uses native Metal, MetalPerformanceShaders,
  MetalPerformanceShadersGraph, and Accelerate — it does not run on Intel or
  on non-Apple GPUs. M3-class and M5-class chips are the tested targets; M5
  additionally gets native Metal 4/TensorOps fast paths (int8 MLP, quantized
  attention) that M3 falls back from automatically.
- **macOS** recent enough for the Metal 4/TensorOps frameworks (macOS 26.x was
  used for development). Command Line Tools (`clang`) are sufficient to build
  h3.c — a full Xcode install is not required.
- **Unified memory:** validated on a 64 GB MacBook Pro (M5). Lower-memory
  Macs can still run smaller canvases and `--ssd-streaming`, but should
  expect to tune the model flags described in [`h3c/README.md`](h3c/README.md).
- **Disk:** the full MiniMax-H3 checkpoint (both pipelines) is about **196 GB**
  — `FL2VA` (~62 GB) for prompt/first-last-frame generation and `Ref2VA`
  (~134 GB) for reference-conditioned generation. Both pipelines duplicate
  most of their weights, so this can be brought down to **~66 GB**; see
  [Downloading the weights (deduplicated)](#downloading-the-weights-deduplicated).
  Fast local storage (internal NVMe) is recommended; see
  [Notes for an external drive](#notes-for-an-external-drive) if the
  checkpoint lives on external storage.

### Toolchain

- **Go 1.27+** to build h3 studio itself (`go.mod` pins `go 1.27`).
- **Command Line Tools / clang** to build the `h3` binary (h3.c's `Makefile`
  links `Foundation`, `Metal`, `MetalPerformanceShaders`,
  `MetalPerformanceShadersGraph`, and `Accelerate`).
- **FFmpeg and FFprobe on `PATH`** — required by h3.c for decoding reference
  media and encoding MP4 output (`H3_FFMPEG` / `H3_FFPROBE` env vars can point
  at explicit executables instead). Install with `brew install ffmpeg`.
- **git** with submodule support — this repo vendors h3.c as the `h3c`
  submodule.

### Model

h3 studio does not download or convert the model itself; point it at a local
MiniMax-H3 checkpoint directory prepared for h3.c. The published weights are
[`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) on
Hugging Face, laid out as an `FL2VA/` and a `Ref2VA/` pipeline directory (each
with `text_encoder/`, `tokenizer/`, `processor/`, `transformer/`,
`video_vae/`, `audio_vae/`, and a `model_index.json`). Review that model's own
license and usage terms on Hugging Face before downloading — it is not
covered by this repository's license (see [License](#license)).

## Installation

### 1. Clone with the h3.c submodule

```bash
git clone --recurse-submodules https://github.com/janishar/h3c-studio.git
cd h3c-studio
# if already cloned without --recurse-submodules:
git submodule update --init --recursive
```

### 2. Build the h3 binary (h3.c)

```bash
cd h3c
make -j8
cd ..
```

This produces `h3c/build/h3` (all build outputs live under `h3c/build/`;
test binaries in `h3c/build/tests/`). See [h3c/README.md](h3c/README.md) for
the full CLI reference, sampler/preset tuning, and the environment variables
used for performance diagnosis.

### 3. Download the model

```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir /path/to/MiniMax-H3
```

Budget ~196 GB of free disk space. You can substitute any Hugging Face
download method (`hf` CLI, `git lfs clone`, etc.) as long as the resulting
directory keeps the `FL2VA/` and `Ref2VA/` layout above. To download only
~66 GB instead, see [Downloading the weights (deduplicated)](#downloading-the-weights-deduplicated)
below before running this step.

### 4. Build h3 studio

```bash
GOCACHE=$(pwd)/.gocache go build -o ./dist/h3studio .
```

The web UI is embedded in the binary, so `dist/h3studio` runs on its own.

## Downloading the weights (deduplicated)

`MiniMaxAI/MiniMax-H3` ships two variants, `Ref2VA` and `FL2VA`, which share
everything except the transformer. Downloading both in full costs ~144 GB.
Verified by SHA256: `video_vae`, `audio_vae`, `tokenizer`, `processor` and
`text_encoder` are byte-identical across the two; only the transformer shards
differ (same sizes, different hashes — a consistent sharding config, not
shared weights).

Fetching the shared components once and symlinking them brings the download
down to **~66 GB**.

### 1. Download Ref2VA in full

```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir ./MiniMax-H3 \
  --include "Ref2VA/*"
```

### 2. Symlink the shared components into FL2VA

```bash
cd MiniMax-H3
mkdir -p FL2VA
ln -s ../Ref2VA/text_encoder FL2VA/text_encoder
ln -s ../Ref2VA/video_vae    FL2VA/video_vae
ln -s ../Ref2VA/audio_vae    FL2VA/audio_vae
ln -s ../Ref2VA/tokenizer    FL2VA/tokenizer
ln -s ../Ref2VA/processor    FL2VA/processor
cd ..
```

### 3. Download only the FL2VA transformer

```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir ./MiniMax-H3 \
  --include "FL2VA/transformer/*" \
  --include "FL2VA/model_index.json"
```

### 4. Verify

```bash
ls -la MiniMax-H3/FL2VA/          # expect five symlinks → ../Ref2VA/...
du -sh MiniMax-H3                 # expect ~66 GB
./h3 --info -d ./MiniMax-H3       # confirms h3.c accepts the tree
```

> **Note:** `hf download` can overwrite symlinks when writing into a directory
> that already contains them. If step 3 replaces them, download the transformer
> to a scratch directory and move it into place, then recreate the symlinks.

> **Note:** symlinks require the weights to live on a filesystem that supports
> them. APFS and ext4 are fine; exFAT is not.

## Usage

### Running

```bash
./dist/h3studio --h3 ./h3c/build/h3 --model /path/to/MiniMax-H3
```

Open http://127.0.0.1:8710. The paths are remembered in `sessions/h3.json` and
`sessions/model.json`, so later runs can omit them; a flag or environment
variable always wins over the remembered value.

For front-end work, add `--dev` to serve `static/` from disk without caching —
edit a file and refresh the browser.

**The server is password-protected.** A password is generated on first run and
remembered in `sessions/auth.json`; the startup banner prints a one-time pairing
link (`/auth/connect/<code>`, expires in 5 minutes) that signs your browser in
with a session cookie lasting 400 days. See [Remote access](#remote-access) for
reaching the studio from another device.

| Flag | Default | Description |
| --- | --- | --- |
| `--h3` | `$H3STUDIO_H3`, else last used | Path to the built `h3` binary. |
| `--model` | `$H3STUDIO_MODEL`, else last used | Path to the MiniMax-H3 checkpoint directory. |
| `--host` | `127.0.0.1` | Bind address. When the server has no password set, a warning is printed for anything but loopback. |
| `--port` | `8710` | Bind port. |
| `--dev` | `false` | Serve `static/` from disk with `Cache-Control: no-store`. |
| `--allow-shell` | `false` | Enable the `$` shell terminal and changing the h3 binary from the browser. |
| `--allow-host` | *(none)* | Extra `Host` names to accept (comma-separated). IP addresses and `localhost` are always accepted. |
| `--root` | next to the binary, or the current directory | Directory holding `sessions/`. |
| `-remote` | `false` | Expose the server through an [OpenTunnel](https://opentunnel.xyz) route (asks once for consent; remembers the answer; `-remote=false` turns it off). |
| `-yes` | `false` | Accept the internet-exposure prompt without a terminal (required for `-remote` when non-interactive). |

The password can be fixed for a run with `H3STUDIO_PASSWORD=...`; setting it
signs every existing session out.

Choose **One-shot** or **Interactive** in the render bar at the bottom of the
left pane. Interactive h3.c starts when you click **Load h3.c** or send the
first interactive render, so starting the studio itself never loads the model.
**⌘/Ctrl+Enter** renders from anywhere; **⇧⌘/Ctrl+Enter** queues three seeds.

### Stopping the studio

`h3studio shutdown` ends a running server: it cancels queued renders, kills
the one in flight, unloads interactive h3.c, kills the `$` shell terminal and
exits. The OpenTunnel route (and thus the public URL) deliberately survives —
see Remote access below. `h3studio shutdown --full` goes all the way down: it
also removes the tunnel route (the public URL dies), disables the persisted
remote setting (the next plain start stays local; `-remote` won't re-ask for
consent) and stops the opentunnel service, so nothing runs and nothing starts
at login. It finds the server through `sessions/studio.pid`, verifies the
process identity before signalling — a recycled pid is never touched — and
waits, escalating to SIGKILL only if the server is wedged. Pass `--root` when
the server was started with a non-default root.

Ctrl+C / SIGTERM in the server's own terminal does the same. While a server
is running, starting a second one on the same root is refused (its pid file
would be clobbered and its port taken anyway).

### Run from VS Code

`.vscode/launch.json` ships ready-made configurations for the Go extension's
Run & Debug panel (`Cmd+Shift+D`, pick one, `F5`):

| Configuration | What it does |
| --- | --- |
| **h3 studio (dev - static from disk)** | Runs from source with `--dev` on `127.0.0.1:8710` — the everyday development config. |
| **h3 studio (custom paths)** | Same, but prompts for the `--h3` and `--model` paths. |
| **h3 studio (debug - source)** | Runs from source with the embedded UI, for stepping through the server. |
| **h3 studio (LAN - 0.0.0.0)** | Binds to all interfaces and prompts for the host name other machines use; the server is password-protected — see [Security](#security). |
| **h3 studio (dist build)** | Builds and runs `dist/h3studio` under the debugger. |

All but "custom paths" have `--model` hardcoded to a sample path — edit it in
`.vscode/launch.json`, or use "custom paths". `.vscode/tasks.json` adds
**build: h3studio (dist)**, **test: go (race)** and **test: canvas.js (node)**.

### Remote access

To reach the studio from another device, add `-remote`. The studio stays bound
to its local address; an [OpenTunnel](https://opentunnel.xyz) route forwards a
public `https://<route>.<id>.opentunnel.xyz` URL to it. The first time you do
this you are asked to confirm the internet exposure; the answer is remembered,
so later runs go straight to the tunnel (turn it off again with `-remote=false`;
non-interactive runs need `-yes` alongside `-remote`).

The tunnel is created by shelling out to the `opentunnel` CLI:

```bash
brew install anomalyco/tap/opentunnel   # or: curl -fsSL https://opentunnel.xyz/install | sh
```

If the `opentunnel` CLI is missing and you passed `-remote` explicitly, the
server offers a guided Homebrew install (terminal only — `-yes` is about
exposure consent, never about installing software) and then exits with
instructions instead of running silently local-only if the CLI still isn't
there. A remote setting persisted from an earlier run (no flag this time)
warns and continues with local access instead, retrying at the next start. An
unreachable relay degrades the same way. The CLI keeps its own background
service (a LaunchAgent, so it survives reboots), and a route stays registered
as long as it exists: re-adding the same target reuses it. That makes the
public URL **stable across studio restarts and reboots** — `h3studio
shutdown` stops the server but leaves the route in place, so the same URL
works when the server comes back on the same port (while it is stopped the
URL simply does not connect; nothing is exposed). The explicit ways to close
the public URL are `-remote=false` and `h3studio shutdown --full` (the latter
also stops the CLI service). The CLI's background service itself stays
up — `opentunnel down` stops it entirely.

The startup banner prints the public URL plus a pairing link built from it —
open that on the remote device to sign in. Pairing links are one-time and
expire after 5 minutes; if yours went stale, mint a fresh one any time from
the **⋯** session menu → **Pairing link…** (or `POST /api/pairing` with
session credentials). Traffic is end-to-end encrypted by the route, and
access still requires the server password. Route names are the only secret in
the URL, so keep them random (the CLI's default). A custom relay is honored
for free: the CLI reads `OPENTUNNEL_API` from the environment.

## Features

**Reference ordering is explicit.** References are numbered `Picture 1`,
`Picture 2` in list order, and you drag to reorder. Since filenames mean
nothing to the model and position is what it reads, getting this wrong
silently produces the wrong shot.

**Three conditioning modes.** **Prompt** (text only), **Anchors** (first/last
frame, FL2VA) and **References** (ordered Ref2VA images, clips and audio). Each
mode keeps its own inputs, and only the active one is sent to h3. References
are disabled with an explanation when the model has no `Ref2VA/` pipeline.

**Illegal settings are caught before launch.** The server validates every
render — canvas on the 32-pixel grid and under 768×1344, the 5+17n frame grid,
reference counts and durations, inputs that actually exist in the session —
and the same errors show in the render bar as you edit. **Command** shows the
exact argv (or REPL commands) the server will run, built by the same code that
runs it.

**Block-sparse attention is selectable.** The Sparse attention picker offers
off, **Veda** (learned tile routing; needs the 275 MB predictor under the
model's `veda/`, and the option is disabled until it's installed) and
**Sol-Attn** (training-free, threshold-routed 64-token blocks), each with its
own knobs — sparsity and reference budget for Veda, tau / min-tokens /
dense-start fraction for Sol.

**LoRAs, used in place.** The **LoRAs** subsection (inside Quality) takes up
to 8 LoRAs. **Add +**
opens a browser over this machine's filesystem: click folders to navigate,
click a `.safetensors` file to choose it, click **Use this folder** for a
directory of safetensors shards, or paste a path (absolute or starting with
`~`) and press Enter. Nothing is ever copied — the location is forwarded to
h3 as-is and validated before launch. Each row shows just the name (the file
without its extension, or the folder name — hover for the full path) with a
strength slider (0–2, synced with a number field; 0 skips the LoRA). The
**Latent upscaler LoRAs** subsection (inside Latent Upscaler) is a second
set applied after the latent upscale transition (used when the latent
upscaler is enabled); when it matches the main set, the engine reuses the
resident merged weights. Strengths flow
through to both render routes — the one-shot JSON config (`loras` /
`lup-loras`) and the interactive REPL (`!lora-add`, `!lup-lora-add`).

**Engine: hardware-aware int8.** The **Engine** section holds the
hardware/precision flags, split by chip generation: **float16 (M1/M2)**
(Use float16 DiT) and **int8 (M5)** (Use int8 row FC2 + the ten int8
kernel routes). h3 runs its int8 routes only on apple10-family (M5+)
GPUs and silently ignores them everywhere else — and row FC2, whose only
effect lives inside the tensor-op int8 MLP, is rejected outright on GPUs
without the Metal 4 API family. Studio probes the GPU once at startup
(h3's `info` banner: device name, Apple GPU family, Metal 4; printed in
the startup log). The int8 options keep their engine-default checked
state on every GPU — the UI never forces them, because h3 already
ignores what the hardware cannot run, and a forced checkbox state would
be synced back into the session. What the probe does: a one-line note
under the int8 heading names the GPU when the int8 surface is inert here
("Needs an M5-class GPU — ignored on Apple M1 Max."), and the server
refuses to send `use-int8-row-fc2` on a known pre-M5 host regardless of
the form (both the one-shot config and the REPL commands), so a stale
session can't hard-error the render; an unknown device (failed probe)
leaves enforcement off — h3's runtime gate is the backstop. Note the M1
Max reports `Metal 4: yes` (API availability) but is *not* apple10 —
enforcement keys off the GPU family.

**Canvas by aspect ratio.** Pick 16:9, 9:16, 1:1, 4:3, 3:4, 3:2, 2:3, 21:9,
**Match input** (follows the first anchor or image reference) or Custom, then
drag **Megapixels**; the studio solves the closest legal size and shows the
latent size. A warning appears when an anchor's aspect would be stretched.

**One-shot and interactive rendering.** One-shot spawns a fresh `h3` process
per render. Interactive mode keeps `h3` resident, so repeated **Send to h3.c**
renders skip the model load and only pay for re-encoding the changed
prompt/conditioning. You can also type commands and prompts at the `h3>`
console; a queued studio render waits for a manual prompt to finish first, and
each render's output is tracked in its own directory so the two never get
mixed up.

**Continue generation from any take.** Every take carries ways to feed
itself back into the next render, so a shot can grow out of whatever you
already generated instead of starting cold:

- **Chain →** extracts the take's last frame, switches the form to anchor
  mode, and sets that frame as the *first* frame of the next shot (clearing
  any existing last-frame anchor) — the fastest way to keep a sequence moving
  forward, e.g. a stationary shot to a walking shot.
- **Use Frame** extracts the take's last frame and adds it as a reference
  instead of forcing a mode switch: in anchor mode it fills whichever of
  first/last is still empty, in Reference mode it's appended as the next
  `Picture N`. Use this when you want the frame as an Ref2VA reference
  alongside others, not as a hard first/last anchor.
- **Use ref** copies the take's whole output video into the session and adds
  it as a `Video N` reference (max 3), for continuing motion/subject
  continuity from the clip itself rather than a single frame.
- The **⋮** menu adds **First frame → input**, **Use audio** (extracts the
  soundtrack as an audio reference), **Previews (N)**, **Add to compare**,
  **Download** and **Delete**.

All of these copy the source file into the session's `inputs/` directory first,
since renders only ever read references from there — takes themselves live in
`outputs/` and are never read back directly.

**Timeline.** Combine multiple takes from a session into a single output
video from the Timeline panel — pick clips, order them, and export. Below,
two FL2VA takes from the same session are combined with the Timeline feature
into one continuous shot:

<table>
<tr>
<td width="260" valign="top">

<video src="docs/assets/timeline-1.mp4" controls width="240">
  Your browser does not support embedded video —
  <a href="docs/assets/timeline-1.mp4">download the clip</a> instead.
</video>

https://github.com/user-attachments/assets/d7991a0b-a7eb-44d0-a7d4-5fdf9392eebe

</td>
<td valign="top">

**Part 1** — first frame: uploaded `image.png` (right)
<img src="docs/assets/Image.png" alt="Uploaded first-frame reference" width="60" align="right">
*"She walks away down a rainy boulevard, then turns to face camera."*
480×864 · 124f · steps 8 · seed `989663098`

**Part 2** — first frame: Part 1's last frame, pulled in with **Use Frame**
*"She smiles, waves, and says 'Hi!' continuing the same shot."*
480×864 · 124f · steps 8 · seed `989663098` (same seed kept for continuity)

Both takes: FL2VA, one-shot mode, combined with the Timeline feature.

</td>
</tr>
</table>

**Reproducibility.** Every render writes a `.json` sidecar next to the MP4
with the full parameter set, the exact argv, an ffprobe summary, the profile
and the saved previews. **Reuse** restores a past take into the form and
**History** in the prompt block brings back earlier prompts. Nothing depends
on you remembering what you did.

**Queue and seed comparison.** One render at a time — one GPU. **Queue 3
seeds** submits the same setup with three random seeds; when they finish, the
viewer opens a synced grid of the three with a **Keep** (star) button on each.
Any two takes can also be compared with an **A/B wipe**, and **★ starred
only** filters the take list.

**Progress you can read.** The running card shows a Load → Encode → Denoise
→ Decode → MP4 stepper, elapsed time and an ETA (measured per denoise step, or
estimated from this session's earlier takes with the same settings — the same
estimate shows in the render bar before you start). The tab title shows
progress, and 🔔 turns on a browser notification when a render finishes.
Failures pop up with the error and, for known problems (out of memory, the
macOS GPU watchdog, missing ffmpeg or model files), a hint about what to do.

**Live preview on disk.** With Live preview on, each decoded preview frame is
written as a PNG under `previews/<job>/` and streamed to the viewer by URL.
After the take finishes the previews are pruned (every frame of the last step,
one frame of each earlier step) and **Previews (N)** scrubs through them.

**Live profile.** The Timing tab charts `--profile` wall time per component
across recent takes (model load separated from compute) and lists the latest
render's rows.

**Model check.** The **Model** button shows whether `FL2VA/` and `Ref2VA/` are
present, whether symlinks resolve, the checkpoint size, and whether `h3`,
`ffmpeg` and `ffprobe` run. The dot next to it turns amber or red when
something needs attention.

**Keyboard.** ⌘/Ctrl+Enter render · ⇧⌘/Ctrl+Enter queue 3 seeds · Esc close
dialogs · Space play/pause · ←/→ step one frame · J/K next/previous take.

## Sessions and state

A session is just a directory: `sessions/<name>/`, holding everything for one
line of work — its inputs, its rendered outputs, and the exact UI state that
produced them. Nothing is copied or duplicated between sessions, so switching
sessions is instant and each one's disk footprint is only what you put in it.

```
sessions/<name>/
├── setting.json     # full UI state: prompt, canvas, quality, refs, anchors, ...
├── terminal.log     # the session's terminal output
├── inputs/          # uploads, extracted frames/audio, takes reused as refs
│                    #   (each with a <name>.json sidecar: original name, probe)
├── outputs/         # rendered .mp4 takes, each with a .json sidecar
├── previews/        # live-preview PNGs, one folder per render
└── timeline/        # combined videos, each with a .json sidecar
```

`.thumbs/` folders next to videos hold cached poster images.

**State** — `setting.json` is written atomically on a debounced auto-save
while you edit the form, so a session reopens exactly where you left
it: prompt text, canvas size, quality settings, every reference and anchor,
and which mode you were in.

**Input** — `inputs/` is the *only* place renders read references from.
Anything the model can see during a render — an uploaded image/video/audio
file, a frame extracted with **Chain →** or **Use Frame**, or a take pulled
back in with **Use ref** — lands here first, even though the original take it
came from lives in `outputs/`.

**Output** — `outputs/` holds only what `h3` produced: the rendered `.mp4`
plus a matching `.json` sidecar with the full parameter set and the exact
argv used for that take (what **Reuse** reads from). The sidecar is the only
record of a take — deleting the video deletes its sidecar, thumbnail and
previews too. Takes are read
from here for playback and for the Timeline, but never read back into a
render directly — continuing from one always goes through `inputs/` first
(see [Continue generation from any take](#features) above).

Session bookkeeping lives one level up: the last active session is tracked in
`sessions/last_session.json` and restored when the web UI starts (creating
`session-1` if nothing exists yet). Every API call names its session, so two
browser tabs can work in different sessions at once. New, duplicate and delete
live in the **⋯** menu next to the session switcher. The server's own state
lives there too: `sessions/h3.json` and `sessions/model.json` remember the
binary and checkpoint paths, `sessions/auth.json` (mode 0600) holds the server
password, `sessions/remote.json` remembers the remote-access consent (and the
current tunnel route), and `sessions/studio.pid` records the running server
for `h3studio shutdown`.

## Notes for an external drive

"Copy weights into memory" is on by default and sets `H3_ZERO_COPY_WEIGHTS=0`.
Turn it off if you move the checkpoint to internal storage — zero-copy
mapping is the faster path on NVMe.

The Qwen prefetch fields set `H3_QWEN_PREFETCH_DEPTH` and `H3_QWEN_PREFETCH`.
Defaults assume a 128 GiB machine; raising depth can help hide slow reads.

## Security

h3 studio protects itself on two fronts: authentication (a server password,
one-time pairing links, session cookies) and the request guard that keeps
other websites and other machines out.

- The server is password-protected by default: the password is generated on
  first run and persisted to `sessions/auth.json` (mode 0600). Fix it for one
  run with `H3STUDIO_PASSWORD`. Changing the password signs every session out.
- Pairing links are one-time and expire in 5 minutes; session cookies are
  HttpOnly, SameSite=Lax, and last 400 days.
- It binds to `127.0.0.1` by default and prints a warning for any other
  address. `-remote` additionally asks once before exposing the server to the
  internet through an OpenTunnel route.
- Requests whose `Host` header isn't an IP address, `localhost`, the `--host`
  name or an `--allow-host` name are refused, which blocks DNS rebinding.
- State-changing requests must come from the studio's own origin and use a
  JSON content type, so a page you visit can't forge them.
- The `$` shell terminal and changing the h3 binary from the browser are off
  unless you pass `--allow-shell`.
- Only `H3_*` environment variables reach h3, **Extra arguments** only accepts
  `--use-*` switches and `--ref-image-size`, and render inputs must be plain
  file names inside the session's `inputs/`.

## Limits

- One render at a time, deliberately.
- Stop sends `SIGTERM` to h3's process group, then `SIGKILL` after 3 seconds.
  Stopping an interactive render unloads h3.c.
- Interactive h3.c supports image, video, and audio references (matching
  One-shot); the reference count limits (9 image / 3 video / 3 audio, 12
  total, 15 s total audio) apply in both modes.
- Extra arguments in Interactive mode apply when h3.c is loaded, not per
  render.

## Contributing

Contributions are welcome — bug reports, feature requests, and pull requests
alike. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR; it
covers what you need running locally, coding conventions (stdlib-only Go, no
frontend build step), the test commands, and how issues involving the `h3.c` engine itself
should be routed to [its own repository](https://github.com/janishar/h3.c).

## License

h3 studio's own source (the Go server and the static web UI) is licensed
under the [MIT License](LICENSE), © Janishar Ali.

This repository vendors [h3.c](https://github.com/janishar/h3.c) as the `h3c`
git submodule rather than embedding a copy of its source. `h3c` is separately
MIT-licensed (© Salvatore Sanfilippo — see [`h3c/LICENSE`](h3c/LICENSE)) and
carries an additional BSD-3-Clause notice for shader code adapted from a
third-party project (see [`h3c/THIRD_PARTY_NOTICES.md`](h3c/THIRD_PARTY_NOTICES.md)).
Both notices must be preserved if you redistribute `h3c` itself.

The MiniMax-H3 model weights are **not** part of this repository and are
distributed separately by MiniMaxAI under their own license — review
[the model card on Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3)
before use.

## Acknowledgments

- [Salvatore Sanfilippo](https://github.com/janishar/h3.c) for h3.c, the
  native Metal inference engine this project is a control surface for.
- [MiniMaxAI](https://huggingface.co/MiniMaxAI/MiniMax-H3) for the MiniMax-H3
  model.
