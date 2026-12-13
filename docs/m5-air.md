# Grand Theft Auto VI on a fanless M5 MacBook Air, 29 November 2026

What one tester measured in a day of runs on the base M5 chip with 16 GB, in a MacBook Air with no fan: how fast the prologue cell runs, which switches help, why lowering the graphics does not, and where a frame's time goes. Every run is in [`tools/perf/results/m5air-world-20261129.json`](../tools/perf/results/m5air-world-20261129.json), with its switches, its settled medians and its bench report.

The Mac: a MacBook Air (Mac17,3) with an Apple M5 (10 CPU cores) and 16 GB, on macOS 27.0 (26A428), with the CrossOver Wine and D3DMetal that `setup.sh` builds, on main `e5867d3` (round E below on `7da0ce0`, rounds F and G on `44d4fff`, rounds H to L on 2 and 3 December). The game ran with the Series X profile at `MANGROVE_OUTPUT=1280x720` unless a run says otherwise.

Where it ended up: standing still in the prologue cell, a median of **332 ms a frame (3.0 fps)** from a cool Mac, 95th percentile 365 ms, at about 4,850 draws a frame. A warm Mac took 345 to 410 ms with the same switches. On main `44d4fff` (30 November) `MANGROVE_SET=m5air-16gb` took **295 ms (3.4 fps)**, the best on this Mac so far (below). On 2 and 3 December Mangrove's own D3D12 on Metal took **240 ms (4.2 fps)** on Series X, and D3DMetal with `MANGROVE_SET=m1max` took **227 ms (4.4 fps)** on Series S: start with one of those (below). The switches, with that output size, are collected in `tools/macos/sets/m5air-16gb.txt` (`MANGROVE_SET=m5air-16gb`). An M5 Pro takes 265 to 282 ms in the same cell ([m5-pro.md](m5-pro.md)).

## How the runs were measured

As in [m5-pro.md](m5-pro.md), with two changes for this Mac:

- `MANGROVE_KEYS='2-150/1:Enter'` passes the title screen and menus, and `MANGROVE_INPUT_REPLAY=tools/macos/bench/stand-still.json` keeps the character still.
- **`MANGROVE_BENCH_WARMUP=900`.** On this Mac the opening cutscene (about 700 draws a frame, 7 fps) lasts several hundred world frames. Shorter warm-ups measured the cutscene, not the cell. With 900, every run measured the cell at 4,700 to 5,100 draws a frame.
- The bench must write its report outside the repository (`MANGROVE_BENCH_OUT`); it refuses a path inside it.

Each run measured 120 or 180 frames and took about 9 minutes, most of it loading. The shader caches were warm and the wide-store lists made (#721 now makes them).

### A fanless Mac slows down by up to 20 % within an hour, with no warning

The Air has no fan, so it lowers its clocks as it heats, and `pmset -g therm` recorded no thermal or performance warning all day. Two runs with the same switches, 40 minutes apart in one round (`pedshadows-A1` and `-A2`), took 342 and 412 ms settled, the GPU's part 180 and 237 ms. Over the day the same switches took 332 ms from a cool start and 345 ms after five hours of runs with two-minute gaps.

So on an Air:

- Cool the Mac for 20 to 30 minutes before a round.
- Compare only runs from the same round, alternated (A B B A) or, for two runs, with the side expected to be faster second, so heat works against it.
- A single run against one from earlier in the day says little. One run without the memory switches measured 312 ms against 332 ms; the pair right after measured 344.6 against 344.6 ms.

## Switches

Bench medians (`frame_ms.median`), on top of `MANGROVE_SET=16gb`, the store patch, `WINEMSYNC=1 MANGROVE_ASYNC_SUBMIT=1 MANGROVE_AMBIENT=1 MANGROVE_STEP_OVER=pool` and the three heap-sync switches. Rounds are ordered by time; compare only within a round.

| Round | Run | Switches | Frame (ms) | GPU (ms) | Draws |
| --- | --- | --- | --- | --- | --- |
| A | base | none (cool Mac) | **331.8** | 174 | 4,865 |
| A | scale05 | `MANGROVE_RENDER_SCALE=0.5` | 387.3 | 181 | 4,868 |
| A | seriess | `--console series-s MANGROVE_UPSCALER=6` | 365.1 | 191 | 4,463 |
| B | A1, A2 | none | 351.6, 404.4 | 180, 237 | 4,822 |
| B | B1, B2 | `MANGROVE_LEAVE_OUT=CascadeShadows_Ped` (64 programs) | 377.1, 397.7 | 209, 215 | 4,395 |
| C | normal | none (after 20 minutes' cooling) | 334.4 | 182 | 4,815 |
| C | lowdetail | Series S, `MANGROVE_UPSCALER=6`, `MANGROVE_RENDER_SCALE=0.5`, `MANGROVE_LEAVE_OUT=CascadeShadows,HairStrand,VisHair` | 328.6 | 182 | **2,652** |
| C | asynccompute | `MANGROVE_ASYNC_COMPUTE=1` | 362.3 | 173 | 4,881 |
| C | noheapsync | without the three heap-sync switches | 369.8 | 198 | 4,868 |
| D | memsave-A | none | 344.6 | 191 | 4,902 |
| D | memsave-B | `MANGROVE_SET=m5pro` instead of `16gb` (no `RAM_LOW`, `RAM_FREE`, `EVICT_HEAP_UAV`, `SPILL_SHADERS`) | 344.6 | 192 | 4,727 |

GPU is the settled median of the frame report's "on the GPU". Every run had no black or zero-draw frame and no lost device.

- **Lowering the graphics does not make a frame faster on this Mac.** The low-detail run left out about half the draws (4,815 to 2,652 a frame) and rendered a quarter of the pixels, yet the GPU's part stayed at 182 ms and the frame went from 334 to 329 ms, nine minutes apart in one round. Half the render scale alone and the Series S profile measured slower, though both ran later than their base and so warmer. The GPU's time here follows neither pixels nor draws.
- **Character shadows**: the timing sweep below ranks the character cascade shadow programs among the costliest, but leaving all 64 out (about 430 fewer draws) gave no gain in an A B B A round (+2.5 %, 95 % interval -27 to +46 ms). Times measured with timing cuts overstate a program's share of a normal frame.
- **The heap-sync switches** (`MANGROVE_QUICK_SYNC`, `MANGROVE_DISJOINT_SPANS`, `MANGROVE_CENSUS_FAST`) shortened heap sync from 44 to 37 ms and list steps from 36 to 27 ms a frame, as on the M5 Pro. Their run without them came last in round C, so its 10 % is partly heat.
- **`MANGROVE_ASYNC_COMPUTE=1`** (#759) added three submissions a frame (35 to 38) and preparing grew from 106 to 123 ms; no gain.
- **The 16gb set's memory switches** cost nothing measurable. Without them a run used 7.2 GB of GPU memory against 6.7 and 4.9 GB of RAM against 4.4, so they stay in the set.
- On older main (`51b1d12`), `WINEMSYNC=1 MANGROVE_ASYNC_SUBMIT=1 MANGROVE_AMBIENT=1 MANGROVE_STEP_OVER=pool` were 3.9 % faster in the cell than without them (387.8 to 372.7 ms, two runs a side).
- `MANGROVE_SKIP_PIPELINES` only works in a diagnostics build. In a release build it is ignored without a warning; `MANGROVE_LEAVE_OUT=<name substrings>` is the switch to leave programs out there, and it logs `program left out (MANGROVE_LEAVE_OUT)`.

## Zero-copy on 16 GB, on main `7da0ce0`

Round E, after pulling main `7da0ce0` and running `setup.sh`, with a guard that would stop the game below 5 % free system memory (it never fired). The base switches as above, two minutes' cooling between the first two runs:

| Run | Switches beyond the base | Result |
| --- | --- | --- |
| zc-A | none | **311.3 ms** (3.2 fps), 95th percentile 334 ms, 4,760 draws; preparing 92 ms (heap sync 33, list steps 24), GPU 170 ms, copy-back 33 ms |
| zc-B1 | `MANGROVE_ALIAS_LOOSE=1 MANGROVE_PHYSICAL_TILES=1` | about 70 s in, in the menus: three Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` errors, then `the host queue stopped running work, and a new queue does not run it either` |
| zc-B2 | the same | about 36 s in, while loading: `unhandled exception 0xc0000005 at ucrtbase.dll+0x171eb (read 0x0)`, called from the title's code |
| zc-C | `MANGROVE_PHYSICAL_TILES=1` | about 70 s in, at about 2,500 draws a frame: thirteen `kIOGPUCommandBufferCallbackErrorOutOfMemory` errors, then the run ended |
| zc-D | `MANGROVE_ALIAS_LOOSE=1` | 354.2 ms, 4,930 draws: copies fell from 107 to 79 MB a frame, but heap sync rose from 33 to 48 ms and the GPU idled 32 ms with nothing to run, against 7 |

- **On main `7da0ce0` the base switches were 6 % faster than on `e5867d3`** (311 against 332 ms, each from a cool Mac), mostly from preparing (92 against 104 ms).
- **`MANGROVE_PHYSICAL_TILES=1` does not run on a 16 GB Mac.** System memory stayed over 80 % free, so this is Metal's limit on memory wired for the GPU, the failure `alias.rs` gives for keeping buffer aliasing off below 20 GiB. Each run failed after `first title buffer read on its physical pages in place` (a 174 MB buffer). Reported on #771.
- **`MANGROVE_ALIAS_LOOSE=1` alone runs but is slower here**, 14 % in a run 18 minutes after its base.
- Before it failed, zc-B1 ran the menus at 30 fps with 1.5 ms of preparing a frame, so zero-copy that fits a 16 GB Mac's GPU memory remains the change most likely to help this Mac.

## On main `44d4fff`, 30 November

Main from `8a3901d` on stops this Mac about 20 s after start: `XMemVirtualAlloc refused size=1329856512 kind=0x42000 flags=0x23` and then the title's own breakpoint. It began with d8f614a, which keeps title memory below 128 GiB, and is #894. Rounds F and G ran on `44d4fff` with only that commit reverted. Every run is in [`tools/perf/results/m5air-world-20261130.json`](../tools/perf/results/m5air-world-20261130.json).

| Round | Run | Switches beyond `MANGROVE_SET=m5air-16gb` | Frame (ms) | Of it |
| --- | --- | --- | --- | --- |
| F | base | none | **294.9** (3.4 fps), p95 328 | GPU 165, preparing 84 (heap sync 25, list steps 22), copy-back 32 |
| F | prep-ahead | `MANGROVE_PREP_AHEAD=1 MANGROVE_MAX_FLIGHTS=3` | 310.8, p95 348 | GPU 171, preparing 85; two minutes later, so warmer |
| G | tiles-budget4g | `MANGROVE_PHYSICAL_TILES=1 MANGROVE_GPU_BUDGET_MB=4096` | failed about 60 s in, in the menus | 8 `kIOGPUCommandBufferCallbackErrorOutOfMemory`, then the host queue stopped |
| G | tiles-seriess-budget2g | the same with `--console series-s MANGROVE_UPSCALER=6` and `MANGROVE_GPU_BUDGET_MB=2048` | 0.4 to 1.8 fps in the cell, stopped by hand | about 1,000 `OutOfMemory` errors, missing textures, evicting 102 ms a frame |

- **Main is 5 % faster than on `7da0ce0`** (295 against 311 ms), from preparing (84 against 92 ms): heap sync 33 to 25 ms and list steps 24 to 22 ms.
- **Preparing ahead rarely gets to go here.** With prep-ahead on, its probe counts 31 submissions a frame: 1.4 were prepared while the one before was on the GPU and 0.3 launched behind it. 25.9 waited for the one in flight to land because it was not quiet at landing, for write marks (26.8), bottom-of-pipe writes (21.8) or table textures (15.7). The probe estimates that 4 more could go ahead by declared ranges, and 12 if write marks were known ahead. The GPU and preparing still run one after the other (PR #789).
- **A GPU budget does not let `MANGROVE_PHYSICAL_TILES=1` run on 16 GB.** The budget bounds host textures, not the title memory that physical tiles wires for the GPU. On Series S the game reached the cell, but Metal refused about a thousand command buffers (#771).

## 2 and 3 December: the Metal route and Series S

Rounds H to L, every run in [`tools/perf/results/m5air-world-20261203.json`](../tools/perf/results/m5air-world-20261203.json). Medians of the bench report; rounds are apart in time and in main, so compare only within one.

| Round | Run | Console | Switches beyond `MANGROVE_SET=m5air-16gb` | Frame (ms) | GPU, preparing, copy-back (ms, settled) |
| --- | --- | --- | --- | --- | --- |
| H | A1, A2 | X | none (`e36709c`) | 320.0, 330.4 | 185, 89, 34 and 177, 105, 38 |
| H | B1, B2 | X | #1083 (upload sets hashed with `PtrHasher`) | **299.5, 313.7** | 163, 86, 32 and 168, 93, 35 |
| I | A | X | none | **304.7** | 169, 96, 33 |
| I | B | X | `MANGROVE_SYNC_EARLY=1 MANGROVE_PREP_AHEAD=ranges` | 334.8 | 217, 98, 31 |
| J | metal | X | `MANGROVE_HOST=metal` (`3130dc0`) | **240.5** | 151, 53, 29; launching 22 |
| K | A | X | `MANGROVE_HOST=metal` | **252.6** | 154, 58, 33 |
| K | B | X | the same with `MANGROVE_D3D12_ENCODER_ORDER=d3d12 MANGROVE_D3D12_COPY_ENCODERS=merge` | 263.6 | 159, 61, 36 |
| L | m1max | S | `MANGROVE_SET=m1max` instead, `MANGROVE_UPSCALER=6` (`3f4f3b02`) | **227.2** | 161, 41, 24 |
| L | fps30 | S | `MANGROVE_SET=fps30` instead, `MANGROVE_UPSCALER=6` | 271.5 | 189, 49, 26 |
| L | fps30-force | S | the same with `MANGROVE_DIRECT_MEMORY=force` | out of GPU memory in the menus | |

No run had a black or zero-draw frame or lost its device.

- **Mangrove's own D3D12 on Metal is the fastest route here on Series X:** 240 to 253 ms against 305 to 330 ms through D3DMetal. It copies 110 MB of title memory a frame instead of about 250 MB, its GPU time is 150 ms against 165 to 185, and preparing is 52 to 58 ms against 86 to 105. Its new cost is launching, 22 to 24 ms a frame, which D3DMetal hides. Its timeline (`MANGROVE_D3D12_TIMELINE=1`) had the GPU busy 118 of 252 ms: 123 ms of the rest it waited for the next submission. Its encode profile (`MANGROVE_D3D12_ENCODE_PROFILE=1`) spent 40 ms a frame in `ExecuteCommandLists`, over about 700 encoders (219 render, 204 compute, 274 blit), 30,000 root arguments and about 8,400 draws and dispatches (direct and indirect). It needs `MANGROVE_WINEMETAL=1 ./setup.sh`, and built without Xcode's Metal compiler it showed no picture until #1029 (#1016).
- **Series S with the title's upscaler is faster than Series X on D3DMetal:** `MANGROVE_SET=m1max` took 227 ms there, about 4,400 draws a frame, against 305 to 330 ms for `m5air-16gb` on Series X. Series S was not run with `m5air-16gb` or on the Metal route.
- **#1083** made the uploads phase about 13 ms against 14 to 19 ms, and the frame lower in both orders of round H.
- **Overlap switches do not pay here.** `MANGROVE_SYNC_EARLY=1` with `MANGROVE_PREP_AHEAD=ranges` prepared 8.7 of 31 submissions a frame ahead but launched only 0.7 ahead (18.8 landed first for not quiet at landing, 7.0 for title copies), and GPU time rose by 48 ms. On Metal, `MANGROVE_D3D12_ENCODER_ORDER=d3d12` with `MANGROVE_D3D12_COPY_ENCODERS=merge` was 4 % slower.
- **The 30 fps set (#1121) is slower on 16 GB.** Its direct title memory turns itself off below 32 GiB; without it `fps30` took 271 ms against 227 for `m1max`, with free system memory at 14 to 17 % and about 7 GB of swap. Forced on, free memory fell from 85 to 7 % in about 50 s and Metal refused command buffers for want of GPU memory.

## Where a frame goes

The frame report of the base run (331.5 ms settled) has the host GPU working 174 ms and idle 160 ms, of which 146 ms wait for the next submission to be prepared and only 8 ms have nothing to run. Preparing takes 104 ms: heap sync 38, list steps 27, refreshes 21, uploads 12, evicting 3. Copying back takes 38 ms. About 35 submissions are in flight a frame.

So **the GPU's work, preparation and copy-back run one after another**: 174 + 104 + 38 = 316 ms of the 332. Against the M5 Pro's frame (GPU 96, preparing 97 ms), the Air's GPU takes 1.8 times as long while preparing takes about the same, so on the Air neither side dominates. That is why lowering the graphics alone cannot help much, and what would gain most here:

- **Preparing while the GPU runs.** If the next submission were prepared during the last one's GPU work, a frame would tend to the longer of the two, about 175 ms (5.7 fps) on this Mac, from 332.
- **Not copying title memory at all** (the zero-copy route of #771 and the Metal host of [backend.md](backend.md)): that removes most of preparing and all of copy-back. On 16 GB its physical-tiles half runs out of GPU memory, though (below).

### The CPU is not the limit

With `MANGROVE_NO_DRAWS=1` (draws, dispatches and copies left out, the title still running) a world frame took 56 ms, about 18 fps. That run never starts the bench, which counts only world frames with at least 500 draws, so it was read from the frame-rate lines and stopped by hand.

A 15-second profile of the settled cell (`sample <pid> 15`, then `tools/perf/sample-report.sh`) agrees. The busiest title thread was 56 % busy, against 80 % on the M5 Pro. The `mangrove-submit` worker was 34 % busy and waiting 66 % of the time; its largest own function was `run_steps`. The title's threads spend most of each frame waiting on the host, so a faster CPU side would not help much on this Mac until the GPU side and preparation overlap.

### Which programs take the GPU's time

A diagnostics build with `MANGROVE_DIAGNOSTICS=1 MANGROVE_GPU_TIMING_CUTS=sweep` times each program. Ranked by GPU time above the timing floor, its top programs in the cell were depth-only mesh draws (no pixel shader): `b20a06b7ec93f938` (36 ms a frame), `6016f52cd61f30f6` (29 ms), `724849bc5c233d84` (25 ms) and `b354dadf022cb415` (15 ms), then a compute program, `f8425d3c03df62a0` (13 ms). The character cascade shadow programs (`MS_VS_CascadeShadows_Ped...`) are among the top ones. A program's name can be read with `strings` on its container in the cache's `shader-containers/<first two hex digits>/` folder. Timing cuts split every submission, so a swept frame took 585 ms and these times are upper bounds; the shadow A/B above shows how much they can overstate.
