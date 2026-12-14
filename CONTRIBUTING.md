# Contributing

Thank you for helping to improve Nate Zee.

## Reporting a bug

1. Check that you are on the [latest release](https://github.com/zeyadsoliiman/natezee/releases/latest) and look for an existing [issue](https://github.com/zeyadsoliiman/natezee/issues).
2. If the game crashes, turn on **Crash Recorder** and reproduce the problem.
3. Open a [bug report](https://github.com/zeyadsoliiman/natezee/issues/new/choose) and attach `logs\play.log`. Read the log before sharing it, because it can contain folder paths from your PC.

Never attach game files, saves from other people or links to copies of the game. Such reports will be removed.

## Sharing performance results

Use the performance report form. Give the average of **rendered** frames, without generated ones, together with your GPU, CPU, memory, resolution, upscaler and scale.

## Pull requests

- Keep each pull request to one change, and explain what it fixes and how you tested it.
- Run `cargo fmt`, `cargo clippy` and `cargo test --release --locked` before you submit.
- For performance changes, include the measured difference and the system you used.
- If you port code from another project, name the project, author and commit in the source file and in `CREDITS.md`. It must be compatible with GPL-3.0.
- Replacement shaders must include their HLSL source.

Contributions are accepted under the GNU General Public License v3.0.
