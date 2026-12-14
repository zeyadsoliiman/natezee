# Changelog

All notable changes to Nate Zee are listed here. v0.1 lists the changes since AMER v5.2.4, the version it was forked from.

## v0.1 (14 December 2026)

First public release.

### Added

- Even Frame Pacing: holds early frames back by up to 12 ms, based on a running mean of recent frame times.
- Frame Gen Boost: option to lift the limit of one real frame in flight while frame generation is on.
- 1080p Monitor Mode: switches the main display for the session and restores it on exit.
- 40 FPS Preset for 6 GB cards.
- Launcher switches for Lighter Ray Tracing, Extra Render Thread (experimental), Crash Recorder and Performance Recorder.
- Launch checks for missing game files, low disk space, low memory and uncompiled shaders.
- Game folder shown on the Play page, with a button to change it.

### Integrated

- Voice decoding and convolution reverb on their own threads (JonasGMorsch, larp #3858).
- Crowd and traffic density, 0% to 150% (VODKA, larp #2563).
- Ray tracing off, with an empty acceleration structure (VODKA).
- Depth of field and heat haze switches (Darner, through VODKA).
- libdeflate 1.27 for asset decompression, and reuse of up to 256 MB of freed streaming memory (VODKA).

### Changed

- New name, icon and launcher theme.
