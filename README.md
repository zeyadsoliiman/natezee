<div align="center">
  <img src="launcher/nate-zee-logo.svg" alt="Nate Zee" width="88" height="88" />
  <h1>Nate Zee</h1>
  <p>A Direct3D 12 compatibility layer and native Windows launcher, built for 6 GB graphics cards.</p>
  <p>
    <a href="https://github.com/zeyadsoliiman/natezee/releases/latest"><img src="https://img.shields.io/github/v/release/zeyadsoliiman/natezee?label=release&color=2563eb" alt="Latest release" /></a>
    <img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20x64-2563eb" alt="Windows 10 and 11, 64-bit" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-2563eb" alt="GPL-3.0" /></a>
  </p>
  <p>
    <a href="https://github.com/zeyadsoliiman/natezee/releases/latest"><b>Download</b></a> &nbsp;|&nbsp;
    <a href="#setup-guide">Setup guide</a> &nbsp;|&nbsp;
    <a href="#performance">Performance</a> &nbsp;|&nbsp;
    <a href="#troubleshooting">Troubleshooting</a> &nbsp;|&nbsp;
    <a href="#building-from-source">Build</a> &nbsp;|&nbsp;
    <a href="CHANGELOG.md">Changelog</a> &nbsp;|&nbsp;
    <a href="CREDITS.md">Credits</a>
  </p>
</div>

<p align="center">
  <img src="assets/launcher.png" alt="The Nate Zee launcher, Play page" width="840" />
</p>

<details>
<summary>More screenshots</summary>
<br/>
<p align="center">
  <img src="assets/launcher-setup.png" alt="Setup page with system checks" width="840" />
  <br/><br/>
  <img src="assets/launcher-settings.png" alt="Display and upscaling settings" width="840" />
</p>
</details>

Nate Zee is a fork of [AMER](https://github.com/MorizBrasco/amer), which is based on [larp](https://github.com/larpcity/larp), with features integrated from [VODKA](https://github.com/skuza-oss/vodka). It targets steady real frame rates on cards with 6 GB of video memory, without depending on frame generation.

> [!IMPORTANT]
> This repository and its releases contain **no game files**. You need your own legally obtained copy of the game.

> [!NOTE]
> v0.1 is an early release. It has been tested on one system: RTX 3060 Laptop 6 GB, Ryzen 9 5900HS, 16 GB RAM. Reports from other hardware are welcome in [Issues](https://github.com/zeyadsoliiman/natezee/issues).

## Features

### Developed for Nate Zee

| Feature | What it does |
| :-- | :-- |
| **Even Frame Pacing** | Tracks recent frame times and holds early frames back by up to 12 ms, so a late frame is not followed by one that arrives too soon. Works with and without frame generation. |
| **Frame Gen Boost** | Lifts the limit of one real frame in flight while frame generation is on, so the GPU waits less. Adds slight input latency. |
| **1080p Monitor Mode** | Switches the main display to 1920x1080 for the session and restores it on exit. |
| **40 FPS Preset** | Applies a complete profile for 6 GB cards in one click. |
| **Pre-launch checks** | Checks the game files, free disk space, free memory and compiled shaders before starting, and names what is missing. |

### Integrated from other projects

| Feature | Origin |
| :-- | :-- |
| Voice decoding and reverb on their own threads, off the game's mixer thread | JonasGMorsch, larp #3858 |
| Crowd and traffic density from 0% to 150%, adjustable in game | VODKA, larp #2563 |
| Ray tracing off, with ray queries answered by an empty acceleration structure | VODKA |
| Depth of field and heat haze switches | Darner, through VODKA |
| libdeflate asset decompression and reuse of freed streaming memory | VODKA |
| DLSS, FSR, frame generation, 6 GB memory tuning and the launcher base | AMER and larp |

Full attribution is in [CREDITS.md](CREDITS.md).

## Requirements

| | Minimum | Recommended |
| :-- | :-- | :-- |
| **OS** | Windows 10 or 11, 64-bit | Windows 11, 64-bit |
| **CPU** | x86-64-v3 with AVX2 | 6 cores or more |
| **GPU** | RTX 20 series or RX 6000 series, 6 GB | RTX 30 series or newer, 8 GB or more |
| **RAM** | 16 GB with a page file on an SSD | 32 GB |
| **Storage** | SSD with about 20 GB free for the shader cache | NVMe SSD |

The GPU must support Direct3D 12 with Shader Model 6.6, mesh shaders and DXR 1.1. AMD cards are expected to work with FSR but have not been tested with Nate Zee.

## Setup guide

### 1. Download

Get `NateZee-v0.1-Win64.zip` and `SHA256SUMS.txt` from the [latest release](https://github.com/zeyadsoliiman/natezee/releases/latest). Compare the checksum:

```powershell
Get-FileHash -Algorithm SHA256 .\NateZee-v0.1-Win64.zip
```

Extract the archive to its own folder on an SSD, for example `D:\NateZee`. Keep it outside the game folder.

### 2. Prepare the system

1. Run `NateZee.exe`. It is not code-signed, so Windows SmartScreen may ask first. Choose **More info**, then **Run anyway**, or [build it yourself](#building-from-source).
2. Open **Setup** and select the folder that contains `game_scarlett_master.exe`.
3. Click **Fix Recommended**. It covers the upscaler files, the GPU preference, the NVIDIA shader heap and the page file.
4. Restart Windows if the page file was changed.

NVIDIA DLSS and AMD FSR are not bundled. The launcher downloads them separately and verifies each file by SHA-256.

### 3. Choose your settings

For a 6 GB card, open **Settings** and apply the **40 FPS Preset**. Otherwise, start from this table:

| Setting | 6 GB (40 FPS Preset) | 8 GB or more (untested starting point) |
| :-- | :-- | :-- |
| Resolution | 1920x1080 | Native |
| Frame rate cap | 40 | 60 |
| Upscaler and scale | DLSS or FSR, 0.50 | DLSS or FSR, 0.667 |
| Frame generation | Off | Off or 2x |
| Ray tracing | Off | On |
| 6 GB VRAM Optimization | On | Off |
| Even Frame Pacing | On | On |

If the CPU is the limit, lower **Crowd Density** and **Traffic Density** first.

### 4. Compile shaders and play

Click **Compile Shaders** once and let it finish, then click **PLAY**. The compiled cache is reused on later starts.

### Saves, controls and updates

- **Existing saves:** use **Setup > Import Saves**. Your current saves are backed up first.
- **In-game menu:** press `F10` for graphics, density and controller options.
- **Controls:** see [Controls and input](docs/controls-and-input.md) for key bindings, DualSense and other controllers.
- **Updates:** **Check Update** downloads a new release, verifies its SHA-256 and keeps your saves and settings.

## Performance

Measured from the engine's own log (`logs\play.log`) on an RTX 3060 Laptop 6 GB, Ryzen 9 5900HS and 16 GB RAM. Only rendered frames are counted.

| Session | Length | Average | Median | Highest reading | Peak video memory |
| :-- | --: | --: | --: | --: | --: |
| Release candidate | 56 s | 28.8 fps | 29.2 fps | 38.0 fps | 4,179 MB |
| v0.1 release | 87 s | 23.8 fps | 26.0 fps | 38.0 fps | 4,230 MB |

**Settings:** 1920x1080, DLSS 0.50, 40 fps cap, frame generation off, ray tracing off, crowd and traffic density 25%, textures one level down, object detail distance 0.25.

These are two short sessions with different routes, not a controlled benchmark. The test laptop also has a failing fan, and the second session slowed to about 19 fps near the end. Longer measurements will follow.

## Known limitations

- With ray tracing off, some interiors are very dark or black.
- A short object detail distance causes visible pop-in.
- **Extra Render Thread** is experimental.
- GPU overclocks can cause device-removed errors.

## Troubleshooting

| Problem | What to try |
| :-- | :-- |
| **Very low frame rate on a 6 GB card** | Video memory is probably full. Keep **6 GB VRAM Optimization** on and lower **Texture Detail**. |
| **`0x887A0005` (device removed)** | Use **Setup > Set Shader Heap**. |
| **`0x887A0006` (device hung)** | Remove any GPU overclock, including laptop performance-mode offsets, then try another driver. |
| **Stalls or crashes with 16 GB of RAM** | Use **Setup > Fix Pagefile**, restart Windows and close other programs. |
| **The game runs on the integrated GPU** | Use **Setup > Set High-Perf GPU**. |
| **Dark interiors** | Turn **Ray Tracing** back on. |
| **Crashes that keep coming back** | Turn on **Crash Recorder**, reproduce the crash, then attach `logs\play.log` to an issue. |

## Building from source

Requirements: [Rust](https://rustup.rs) (the version is pinned in `rust-toolchain.toml`), the Visual Studio C++ build tools and the Windows 11 SDK.

```powershell
git clone https://github.com/zeyadsoliiman/natezee.git
cd natezee

# Engine
$env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
cargo build --release --locked --bin natezee

# Launcher (uses the C# compiler included with Windows)
powershell -NoProfile -ExecutionPolicy Bypass -File .\launcher\build-gui.ps1
```

Run the tests with `cargo test --release --locked`.

| Path | Contents |
| :-- | :-- |
| `apps/natezee` | Engine executable |
| `crates/` | Loader, graphics, shader translation, audio, input and file formats |
| `launcher/` | Windows launcher (C#, .NET Framework 4.8) |
| `shaders/replace` | HLSL source of the replacement shaders |
| `tools/` | Packaging and measurement tools |
| `docs/` | [Controls and input](docs/controls-and-input.md), [command line and environment variables](docs/environment-variables.md) |

## Contributing

Bug reports, performance results and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License and disclaimer

Nate Zee is released under the [GNU General Public License v3.0](LICENSE). It is a modified version of other GPL-3.0 projects, changed and renamed in December 2026. Their authors are listed in [CREDITS.md](CREDITS.md). Please report Nate Zee issues here and not to them.

This is an unofficial fan project. It is not affiliated with, endorsed by or supported by Rockstar Games, Take-Two Interactive or Microsoft. All trademarks belong to their respective owners.
