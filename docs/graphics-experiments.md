# Graphics experiments from static analysis

Two independent environment flags apply the recovered code edits in memory before the title's TLS callbacks and threads start. They work in ordinary release builds; a diagnostics build is not required. Both default to off. Set a flag to exactly `1` to enable it, or `0` to disable it. Other values are ignored with a message.

| Flag | Edit | Experimental limit |
| --- | --- | --- |
| `MANGROVE_SHADER_ARENA_420MIB=1` | Forces the shader-context arena capacity request to 420 MiB. The original code selects 900 or 420 MiB. | This changes requested capacity, not a measured physical-RAM total. The smaller arena may exhaust during shader/material loading. |
| `MANGROVE_SUPPRESS_LIGHT_SHADOW_BITS=1` | Suppresses a branch in a light-property reader, so it does not set descriptor mask `0x140` when the numeric shadow property is above `0.5`. | The downstream meaning of both bits and coverage of all light types remain unverified. This is not a global shadows-off or flat-lighting mode. |

The implementation is in `crates/mangrove-loader/src/graphics_experiments.rs`, called by `apps/mangrove/src/run.rs` only with `--execute`. It checks the original executable's BLAKE3 identity, mapped-image bounds, instruction signatures, and original edit-site bytes. A mismatch leaves that experiment unapplied and prints why. Each flag is handled independently. No game file or prepared image cache file is modified, and no shader cache clearing is needed for these code edits.

## Test each flag

Use the original executable, with the same existing settings you normally use to reach the world. The standalone patched EXEs from the analysis directory have different hashes and are deliberately refused by these guards.

```sh
MANGROVE_SHADER_ARENA_420MIB=1 tools/macos/mangrove.sh run --execute 'Z:\path\to\game_scarlett_master.exe'
```

```sh
MANGROVE_SUPPRESS_LIGHT_SHADOW_BITS=1 tools/macos/mangrove.sh run --execute 'Z:\path\to\game_scarlett_master.exe'
```

Add `MANGROVE_SET=16gb` or your usual environment flags to either command if you normally use them. Leave the other experiment unset or set it to `0` when measuring one change. Both can also be enabled together.

The startup log should contain one line per requested flag beginning with `graphics experiment MANGROVE_...: applied;`. A `not applied;` line means the edit was refused. There is no silent fallback to another build's offsets.

The supported original build has BLAKE3 identity:

```text
b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93
```

The arena edit is at RVA `0x374f3a6`; the shadow-property branch is at RVA `0x578f1a8`. RVAs are offsets from the runtime module base, not file offsets. These experiments have synthetic guard/edit tests and cross-build checks; no game run or performance/visual validation was performed while adding them.

## What was already in this project

The two exact edits and their environment flags were absent before this change. Related controls already exist:

| Existing control | What it covers |
| --- | --- |
| `MANGROVE_OUTPUT`, `MANGROVE_RENDER_SCALE`, `MANGROVE_UPSCALER` | Output size and upscaler settings, including the stored settings' resolution handling. See `crates/mangrove-loader/src/resolution.rs`. |
| `MANGROVE_NO_DRAWS`, `MANGROVE_SKIP_PIPELINES` | Omitting host GPU work for diagnostics. These do not reduce the title's world/map simulation. |
| `MANGROVE_RAY_SKIP`, `MANGROVE_AMBIENT=1`, and `MANGROVE_AMBIENT=estimate` | Existing ray-pass skipping and replacement indirect lighting. The default ray-skip setting already omits activation and shadow rays in frames where the BVH builder is held back. This differs from the new descriptor-reader edit. See [macOS notes](macos.md). |
| `MANGROVE_GPU_BUDGET_MB`, `MANGROVE_SET=16gb` | Host texture budgeting and existing low-memory settings. These do not apply the new shader arena edit. |
| `MANGROVE_SKIP_BINK` | Skipping movies; it does not select a smaller map or bypass story state. |

Keep these existing settings the same on both sides of a comparison. Existing ray-pass skipping may hide a visual or performance difference from the new light-descriptor edit.

The recovered title argument names `+disableSharedPools`, `+enableSharedPools`, `-skipToIIS`, and `+randomDebugMemoryFilling` have no dedicated Mangrove aliases. Their parser recognition was established, but their usefulness for reducing graphics or memory was not. The CLI accepts a tail after `--`, but currently discards the parsed `title_args` vector; an in-process title can still see the host command line. In particular, `-skipToIIS` was observed to inspect `argv[1]`, which is not an explicitly constructed title argument list here. It is not presented as a reliable startup shortcut.

Internal visual-settings paths and development/content names remain investigation leads. No verified smallest-LOD override, lowest-texture preset, global flat-lighting mode, or bootable test-map route was recovered, so no flag claims to provide those behaviors.
