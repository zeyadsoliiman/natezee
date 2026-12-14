# Credits

Nate Zee is a modified version of the projects below, all GNU GPL v3.0. The GPL asks that their authors stay named. Nate Zee's own changes were made in December 2026: even frame pacing, the 1080p monitor mode, the frame generation boost switch, the crash recorder switch, density and screen effect options, a faster unpacker, the new launcher look, and the rename.

## Based on

- **[MorizBrasco/amer](https://github.com/MorizBrasco/amer)** (GNU GPL v3.0), v5.2.4 by Moriz Brasco: the version Nate Zee starts from, and its launcher.
- **[larpcity/larp](https://github.com/larpcity/larp)** (GNU GPL v3.0)
  Core runtime, D3D12 backend, and DXIL shader translator. Commit authorship is in that repository's history.

## Upstream PRs & Contributors

Ported or adapted from `larpcity/larp`:

- **Memory, aliasing, and UI scaling:** `#443` (shoreline blue-fringe fix), `#5400` (unlocked heap creation & shared L0 shadow slab), `#5404` (reused copy heap), `#5690`, `#5693` (tile-by-tile `AliasPool`), `#5694` (`LARP_UI_HALF`), `#5963` (pager refusal backoff & texheap compaction).
- **Streaming, residency, and queue pacing:** `iPixzl` (async texture residency via `EnqueueMakeResident`, `#3261` bounded scalar table reads), `#1945` (mmap pipeline catalogs), `#3518` (`GetCachedBlob` guard), `#3635` (4-thread parallel texture detiling), `#3732` (epoch-safe `texevents` release), `#4764` (AVX2/BMI2 BCPack decoder), `#4910` (O(1) descriptor staging log), `#5071` (stale taken slot skip), `#5409` (batched fillclose checks), `#5484` (RT pre-copy UAV barriers), `#5706` (`LARP_SUBMIT_AHEAD`), `#5708` (quiet DXCache trim), `#6127` (DLSS 256-tile clamp).
- **Sound:** `JonasGMorsch` (`#3858`, voice decoding and reverb on their own threads, off the game's sound thread).
- **Shader translator & fixes:**
  - `aptenstudio` (`#4426` sun-shadow min/max mip texel edge fix)
  - `BeegSchmooze` (`#3531` idle LDS read guards, carrying `#2404`, `#2410`)
  - `geektechniquestudios` (`#2998` atmospheric fog tile worklist bounds)
  - Other ported PRs: `#1998`, `#2004`, `#2805`, `#3260`, `#3656` (Native FP16), `#4293`, `#4326`, `#4409`, `#4871` (RT `TMin` clamp), `#4974`, `#5136`, `#5449`, `#5457`, `#5475`, `#5501`, `#5502`, `#5514`-`#5519`, `#5576`, `#5603`.

## Community Forks

- **[skuza-oss/vodka](https://github.com/skuza-oss/vodka)** (GNU GPL v3.0): Zero-GS `TOPO(19)` host expansion and vertex shaders, deferred thin command-list recording & COM pinning, waterfall eliminator ideas, DLSS-G `eWarnOutOfVRAM` handling, shader replacements, and launcher UX inspiration. Nate Zee also takes from it the crowd and traffic density options, depth of field and heat haze switches, the ray tracing switch, and audio fixes.
- **[flirsys/larp-fox](https://github.com/flirsys/larp-fox)** (GNU GPL v3.0): Hand-written shader replacements (`0184869d`, `3084ebdc`, `41a3abc0`).

## Third-Party Libraries

- **libdeflate 1.27** by Eric Biggers - MIT License (`third-party/libdeflate-1.27/COPYING`)
- **SDL3** (`SDL3.dll`) - zlib License (https://libsdl.org/)
- **DirectX 12 Agility SDK** (`D3D12Core.dll`) - Microsoft Corporation
- **NVIDIA DLSS / AMD FSR** - Proprietary libraries owned by NVIDIA / AMD; not included in Nate Zee releases.

If any attribution was missed, please open an issue and it will be added.
