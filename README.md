<div align="center">

# SuperstarsRecomp

**A native PC (Windows & Linux / Steam Deck) static recompilation of *Mario Party Superstars* (Nintendo Switch)**

[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20%7C%20Steam%20Deck-0078D6?style=flat-square&logo=steam)](https://github.com/Buguinha0202/SuperstarsRecomp/releases)
[![Graphics](https://img.shields.io/badge/graphics-Vulkan%201.3%2B-AC162C?style=flat-square&logo=vulkan)](https://github.com/Buguinha0202/SuperstarsRecomp/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

<p>
  <a href="https://recomplauncher.com"><picture><source media="(prefers-color-scheme: dark)" srcset="https://recomplauncher.com/assets/press/launcher/badge-light.svg"><img alt="Get it on RecompLauncher" src="https://recomplauncher.com/assets/press/launcher/badge-dark.svg" height="48"></picture></a>
</p>

</div>

---

> [!IMPORTANT]
> **No copyrighted game files are included.** This repository contains only source code, static recompilation tooling, and the native runtime. It does **not** include game dumps (`.nsp`/`.xci`), ExeFS/RomFS, firmware, encryption keys (`prod.keys`), translated shaders, artwork, or compiled game libraries. You must supply your own legally obtained copy of **Mario Party Superstars** (**v1.0.0, v1.1.0, or v1.1.1** — Title ID `01006FE013472000`).

---

> [!NOTE]
> **About this fork (`v0.5.3` GPU Hang Fixes):** This fork of [Buguinha0202/SuperstarsRecomp](https://github.com/Buguinha0202/SuperstarsRecomp) packages ready-to-download builds fixing the `VK_ERROR_DEVICE_LOST` / GPU hang crashes in minigames and boards (issues #7, #9–#14, #18–#21):
> - **Fixes uninitialized bindless descriptor array reads (`nvn_spirv_patch.cpp`, `nvn_pipeline.cpp`):** Lit MPS shaders declare five 4,096-element bindless arrays (`fp_*_cb0_40000000[4096]`), but only element `[0]` was written, causing GPU MMU page faults (`nvlddmkm Event ID 153` / `VK_ERROR_DEVICE_LOST`) whenever a light indexed `>= 1` and exhausting the descriptor pool (#20). Collapses unpopulated descriptor arrays to length `1` / index `0`.
> - Includes upstream commit `85c5db2` fixing the `120×68` tiled light-list storage image (aliasing, integer storage-image patching, barriers, pixel interlock, persistent fragment SSBOs, and unscaled tile grid).
> - Fixes the temporal upscaler `g_depth_hint` use-after-free (`nvn_temporal.cpp`, `nvn_pipeline.cpp`), cleans up cached `g_unorm_views` on image destruction/release (`nvn_fsr.cpp`, `nvn_fxaa.cpp`, `nvn_framegen.cpp`, `nvn_temporal.cpp`, #13), and increases per-type descriptor pool limits (`nvn_vk.cpp`).
>
> *Upgrading from an earlier version? Delete `data/pipelines_*.bin` and `data/pipeline_keys_*.bin` so shaders recompile cleanly.*

---

## Overview

**SuperstarsRecomp** statically recompiles *Mario Party Superstars*' AArch64 Switch binaries (`main`, `subsdk0`, `subsdk1`, `sdk`, and every dynamic `.nro` board, menu, and minigame module) into native x86-64 C++ libraries, paired with a custom Vulkan NVN graphics backend, HLE Switch OS layer, built-in Online Lobby & LAN multiplayer, and an integrated HD launcher.

No emulator, no JIT overhead — just native PC execution with crisp high-resolution visuals, rock-solid 60 FPS pacing, and one-click setup on **Windows**, **Linux**, and **Steam Deck**.

> [!NOTE]
> **SuperstarsRecomp is a solo project** developed and maintained by a single developer in their spare time — feedback, bug reports, and patience with updates are always welcome!

## Features

- **Native x86-64 Execution (v1.0.0 / v1.1.0 / v1.1.1)** — Full static recompilation of core modules and 100+ dynamic NRO modules (menus, boards, Mt. Minigames, and all minigames).
- **Accurate Bezel Engine Rendering (Vulkan)**
  - Native `NVN_DEPTH_MODE_NEAR_IS_ZERO` (`[0, 1]`) clip-space depth for crisp Depth of Field, shadows, and post-processing across all minigames.
  - Full support for Switch SDK 11/12 raw Maxwell compute shaders (`bezel_shape_anim` vertex morphing, `clustered_culling`, and GPU VFXB particles).
  - Dynamic Resolution Scaling (DRS) locked at 100% so boards, close-ups, and minigames never drop resolution.
  - Coalesced Vulkan submits, asynchronous pipeline compilation, and persistent on-disk pipeline caching for stutter-free **60 FPS**.
- **Modern PC Graphics & Upscaling (`F1 → Video`)**
  - **Live Internal Resolution Scaling (no restart):** **Original (900p)**, **1080p**, **1440p**, **4K**, or **Native Window**, with automatic **4-tap supersampling** when downsampling to lower-resolution monitors.
  - **Optional 2× Frame Generation (120 FPS):** Asynchronous 2-pass optical-flow GPU frame generation (`8×8` RGB block flow + `3×3` median-filtered warp) to smooth 60 Hz gameplay up to 120 FPS without stalling the simulation thread.
  - **Upscaling & Sharpening (live):** **Bilinear** and **FSR 1 (EASU + RCAS)** sharpening (also works at 1:1 native 1080p).
  - **Anti-Aliasing & Filtering:** Working **FXAA** and **SMAA 1x** on `RGBA8_SRGB` targets, up to **16× anisotropic filtering**, and texture MIP sharpness.
  - **1-Click Graphics Presets:** `Low`, **`Steam Deck (800p)`**, `Medium`, `High (Crisp)`, `Ultra`, and `Custom`.
- **Online Lobby & LAN Multiplayer (`F1 → Online`)**
  - **Built-In Public Online Lobby (`77.113.253.141:49153`):** Pre-configured out of the box! Create **Public** (room browser) or **Private** (6-character room code) rooms with built-in virtual `10.114.0.x` UDP tunneling — play with friends behind NAT/CGNAT with **no VPN or port forwarding required**.
  - **LAN, Direct IP & Custom Relay:** Zero-config automatic LAN broadcast, an editable **Direct Host IP** field in `F1 → Online` for Radmin VPN / ZeroTier / Tailscale, or point `Lobby server` to your own `tools/lobby_server.py` instance.
- **Linux & Steam Deck Native Support**
  - Official **AppImage** and portable **`.tar.gz`** releases with bundled SDL3.
  - Automatic **Steam Deck / Gamescope** `1280×800` fullscreen detection and dedicated **Steam Deck (800p)** preset.
- **Dynamic Controls & Quality-of-Life**
  - **Real-Time Dynamic Button Prompts (in-game, launcher, and F1 overlay):** Crisp vector/Nunito ExtraBold **Nintendo**, **Xbox**, **PlayStation** (with DualSense HD Rumble, `+`/`-`, `L3`/`R3`), and **Keyboard** glyphs that switch automatically on the fly as soon as you press a key or controller button.
  - **4-Player Local Multiplayer:** Interactive visual controller mapper in `F1 → Controls`, plug-and-play SDL3 gamepads, and **Keyboard as Player 1** + controllers starting at Player 2.
  - **Optional Built-In Launcher Updates:** Checks GitHub Releases in the background and shows a non-blocking update banner on the Play screen (never prevents playing offline or without updating).
  - **Extras:** Editable Player Name (`F1 → Audio`), **Discord Rich Presence**, **4× Fast-Forward (`Tab`)**, 13+ menu languages, and live performance overlay.
- **Zero-Friction Setup (No `prod.keys` needed for extracted folders)**
  - Point directly to an already-extracted `exefs/` + `romfs/` folder (**no `prod.keys` required**), **or** select a `.nsp` / `.xci` package (unpacked locally via bundled `nstool` with automatic `prod.keys` detection).
  - Automatic extraction of official HD launcher artwork directly from your own RomFS.

## Requirements

| Component | Requirement |
| :--- | :--- |
| **OS** | Windows 10 / 11 (64-bit) or Linux x86-64 / SteamOS (Steam Deck) |
| **GPU** | Vulkan 1.3+ compatible GPU (NVIDIA, AMD, Intel, or Steam Deck RDNA 2) |
| **Game Copy** | *Mario Party Superstars* **v1.0.0, v1.1.0, or v1.1.1** (Title ID `01006FE013472000`) — `.nsp`, `.xci`, or extracted `exefs/` + `romfs/` |
| **Keys** | `prod.keys` is **only** required if unpacking encrypted `.nsp` / `.xci` files (not needed for extracted `exefs/` + `romfs/` folders) |

## Installation

### Windows
1. Download the latest `SuperstarsRecomp-v*-Windows-x64.zip` from [**GitHub Releases**](https://github.com/Buguinha0202/SuperstarsRecomp/releases) (or install directly through **RecompLauncher**).
2. Extract and run `mps-launcher.exe`.
3. Select your **Mario Party Superstars** `.nsp` / `.xci` file (with `prod.keys`, auto-detected from Switch emulators or RecompLauncher) **or** an extracted folder containing `exefs/` and `romfs/` (no keys needed).
4. Wait for the one-time local setup, then click **Play**. Press **`F1`** anytime in-game to open the settings overlay.

### Linux / Steam Deck
1. Download `SuperstarsRecomp-v*-Linux-x64.AppImage` (or `.tar.gz`) from [**GitHub Releases**](https://github.com/Buguinha0202/SuperstarsRecomp/releases).
2. Make it executable (`chmod +x SuperstarsRecomp-v*-Linux-x64.AppImage`) and run it (or add it to Steam as a Non-Steam Game on Steam Deck).
3. Complete the one-time setup with your game files, then play! Press **`F1`** (or **`Minus + Plus` / `Select + Start`** on a controller) to open the in-game menu.

## Online Lobby & Hosting a Relay Server

The game comes pre-configured to use the official public **Online Lobby & UDP Relay** server (`77.113.253.141:49153`), so you can create or join rooms with a 6-character code right away under **`F1 → Online`** and then use **Local Play** inside the game (no VPN or port forwarding needed).

If you prefer to host your own zero-dependency UDP Lobby & Relay server (for friends or a community) on any Linux VPS or local machine:

```bash
python3 tools/lobby_server.py --host 0.0.0.0 --port 49153
```

Open **UDP port `49153`** on your server firewall, enter `YOUR_SERVER_IP:49153` under **`F1 → Online → Online Lobby & LAN Multiplayer → Lobby server`**, and create or join rooms with a 6-character code — then use **Local Wireless / Local Play** inside the game!

## Controls & Shortcuts

- **Controllers:** Plug-and-play Xbox, PlayStation (DualSense with HD Rumble / DualShock), Nintendo Switch Pro Controller, Joy-Con, Steam Deck, and generic SDL3 gamepads (up to 4 players).
- **Keyboard:** Full keyboard remapping in `F1 → Controls`, plus separate Keyboard P1 / Controllers P2–P4 mode.
- **`F1`** (or **`Select + Start`** on gamepad): Open / close the in-game Graphics, Audio, Input, Multiplayer, and Language menu.
- **`Alt + Enter`:** Toggle fullscreen.

## Project Structure

```text
SuperstarsRecomp/
├── recomp/         # AArch64 binary analysis & static C++ code generator
├── runtime/        # Switch HLE OS, audio, input, ImGui overlay, launcher, lobby client & Vulkan NVN backend
├── games/mps/      # Mario Party Superstars game-specific hooks & integration
└── tools/          # Asset/shader extraction, SPIR-V harness, Linux AppImage scripts, lobby_server.py & release packager
```

## FAQ

- **Why does the first-time setup take a few minutes?**
  Because no game code or shaders are distributed in the release. Your PC statically translates the Switch shaders to SPIR-V and compiles your own game binaries into native x86-64 libraries **once**. Every launch after that is instant.
- **Can it run above 60 FPS?**
  *Mario Party Superstars* hardcodes `1/60` delta-time constants and 60 Hz frame-counted logic across 100+ minigames, so native gameplay is locked to **60 FPS** to keep physics and timers 100% accurate.
- **Where are my saves stored?**
  Saves are stored locally in `data/user/save/` inside your installation folder (or `$XDG_DATA_HOME/mps/user/save/` on Linux).

## Credits & Legal

- Built on top of the Switch static recompilation runtime and Vulkan NVN backend originally created by **[vfjoo888/SuperWonders](https://github.com/vfjoo888/SuperWonders)** and its contributors.
- Uses **Ryujinx.Graphics.Shader** (MIT) for offline Maxwell-to-SPIR-V translation, **nstool** (MIT) for user-side package unpacking, **AMD FidelityFX FSR 1** (MIT), **Dear ImGui**, **SDL3**, and **Vulkan**.
- Source code is licensed under the **MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- *Mario Party Superstars* and *Nintendo Switch* are registered trademarks of Nintendo. This is an unofficial fan-made preservation project and is not affiliated with or endorsed by Nintendo.
