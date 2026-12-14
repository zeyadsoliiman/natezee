<div align="center">
  <img src="launcher/nate-zee-logo.svg" alt="Nate Zee" width="96" />
  <h1>Nate Zee</h1>
  <p>A Windows launcher and Direct3D 12 compatibility layer, tuned for laptops with 6 GB graphics cards.</p>
  <p><a href="#requirements">Requirements</a> · <a href="#install">Install</a> · <a href="#settings">Settings</a> · <a href="#troubleshooting">Troubleshooting</a> · <a href="#build-from-source">Build</a> · <a href="CREDITS.md">Credits</a></p>
</div>

![The Nate Zee launcher](assets/launcher.png)

> **Early release.** Tuned on one laptop (RTX 3060 Laptop 6 GB, Ryzen 9 5900HS, 16 GB RAM). Other PCs have not been tested.

**No game files are included, and no links to any.** You need your own legally obtained copy of the game.

## What is in it

- **Even Frame Pacing:** spaces the real frames evenly, with or without frame generation.
- **Frame Gen Boost:** lets the graphics card start the next frame sooner, for slightly more input delay.
- **1080p Monitor Mode:** switches the monitor to 1920x1080 while you play and back when you quit.
- **40 FPS Preset:** one button for 6 GB cards. It sets 1080p, DLSS or FSR at 0.50 and a 40 cap, and turns frame generation and ray tracing off.
- **Lighter Ray Tracing:** fewer light rays, with ray tracing still on. Light can trail or shimmer.
- **Extra Render Thread** (experimental): sends work to the card from its own thread.
- **Settings picked from your card and screen** on the first start.
- **Crowd and traffic density**, down to 0%, to take load off the processor.
- **Depth of field and heat haze switches.**
- **Ray tracing switch.** Off is faster, but indoor scenes go black.
- **6 GB VRAM Optimization:** smaller interface targets, shadow atlas and volumetrics.
- **Crash Recorder:** logs what the graphics card was doing when it stopped responding.
- **Performance Recorder:** logs which parts of a frame cost the card most.
- **Update button:** installs a newer release after checking its SHA-256.

## Requirements

| | Minimum | Better |
| :-- | :-- | :-- |
| Windows | 10 or 11, 64-bit | 11, 64-bit |
| Processor | AVX2 (x86-64-v3) | 6 cores or more |
| Graphics card | RTX 20 series or RX 6000, 6 GB | 8 GB or more |
| Memory | 16 GB and a page file on an SSD | 32 GB |
| Disk | SSD with about 20 GB free for compiled shaders | NVMe SSD |

## Install

1. Download `NateZee-v0.1-Win64.zip` from [Releases](https://github.com/zeyadsoliiman/natezee/releases) and extract it to a folder on an SSD.
2. Run `NateZee.exe`. It is not signed, so Windows SmartScreen may warn you. You can build it yourself instead, see below.
3. Open **Setup** and choose the folder that holds `game_scarlett_master.exe`.
4. Still in **Setup**, download the DLSS or FSR files. They belong to NVIDIA and AMD and are not in the zip.
5. Click **Compile Shaders** once and let it finish, then click **PLAY**.

With 16 GB of memory, let **Setup** set the Windows page file first.

## Settings

A starting point for a 6 GB card:

| Setting | Value |
| :-- | :-- |
| Resolution | 1920x1080 |
| Frame Rate Cap | 30 |
| Upscaler and scale | dlss, 0.50 |
| Frame Generation | 2x, generator `mvfg` |
| 6 GB VRAM Optimization | on |
| Even Frame Pacing | on |
| Frame Gen Boost | try it on |

Stronger cards start at a 60 cap, with 0.667 scale up to 1440p and 0.50 above it. RTX 40 and 50 cards with 12 GB or more also start with 2x frame generation. These starting values have not been measured on such cards yet.

The cap counts real frames: 30 with 2x frame generation shows 60. Press **F10** in the game for more settings.

## Troubleshooting

- **The graphics card stops responding (`0x887A0006`):** remove any overclock first, including the one in Armoury Crate's Manual mode. Then try another driver: 616.92 has been reported as more stable than 621.x.
- **Very low frame rate on 6 GB:** video memory is full. Keep the 6 GB option on and lower texture detail.
- **Dark interiors:** turn ray tracing back on.
- **Still crashing:** turn on **Crash Recorder**, play until it happens, and look in `logs\play.log`.

## Build from source

Needs Rust, the Visual Studio C++ tools and the Windows 11 SDK.

```powershell
$env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
cargo build --release --locked --bin natezee
powershell -NoProfile -ExecutionPolicy Bypass -File .\launcher\build-gui.ps1
```

## License

[GNU GPL v3.0](LICENSE). Nate Zee is a modified version of earlier GPL-3.0 projects, changed and renamed in December 2026. Their authors are named in [CREDITS.md](CREDITS.md). Please do not report Nate Zee problems to them.

This is an unofficial fan project. It is not made, approved or supported by Rockstar Games, Take-Two Interactive or Microsoft. Names and marks belong to their owners.
