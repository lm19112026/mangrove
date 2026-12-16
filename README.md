<p align="center"><img src="docs/images/banner.svg" alt="Tarpon for macOS: a neon tropical sunset with palm trees, a coastal skyline and a MacBook on the shore"></p>

<h1 align="center">Tarpon for macOS</h1>

<p align="center">
Grand Theft Auto VI is only out on consoles. This project runs the Xbox Series build on Apple Silicon Macs, from a copy of the game that you own.<br>
Tarpon is a fork of VIctory for macOS, itself built on the Windows project VIctory (see Credits at the end). Since the fork it has been changed and adapted a great deal: its own D3D12 on Metal, a rewritten shader path and many measured speed and correctness fixes.<br>
<sub>Formerly called Mangrove. Renamed on 13 December 2026 to avoid confusion with an unrelated project of that name. The old <code>MANGROVE_*</code> switches, <code>mangrove.toml</code> and the old save and cache directories still work for now.</sub>
</p>

<p align="center">
<img alt="Apple Silicon M1 or newer" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-blue">
<img alt="1,860 tests passed under Wine" src="https://img.shields.io/badge/tests-1860%20passed-2ea44f">
<img alt="GPL-3.0 licence" src="https://img.shields.io/badge/licence-GPL--3.0-lightgrey">
</p>

<p align="center">
If you want to see GTA VI on a Mac, please star the repo and read <a href="CONTRIBUTING.md">CONTRIBUTING.md</a>. Help is welcome at every level.
</p>

<table>
<tr>
<td width="50%"><a href="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/house.jpg"><img src="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/house.jpg" alt="A turquoise stilt house with a wooden deck by a canal, palm trees, a jetty and blue water in afternoon sun, with a game tip on screen"></a><br><sub>The stilt house by the canal in the open world</sub></td>
<td width="50%"><a href="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/balcony.jpg"><img src="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/balcony.jpg" alt="A man in a cap and a white tank top leans on the wooden railing of a balcony and looks out over blue water and green islands"></a><br><sub>On the balcony of the stilt house</sub></td>
</tr>
<tr>
<td width="50%"><a href="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/family.jpg"><img src="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/family.jpg" alt="A woman in a pink shirt holds a crying toddler next to an older woman in a patterned dress, in a warm indoor light"></a><br><sub>An indoor cutscene with a family</sub></td>
<td width="50%"><a href="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/lucia.jpg"><img src="https://github.com/lm19112026/tarpon/releases/download/screenshots-2026-12-14/lucia.jpg" alt="Close-up of a young woman with dark hair in a red top, her face lit by warm sunlight from a window"></a><br><sub>A close-up in the prison cutscene</sub></td>
</tr>
</table>

<p align="center"><sub>Captured from the game window on 13 and 14 December 2026 on a 128 GB MacBook Pro M5 Max, on Tarpon's own D3D12 on Metal with the switch set of 14 December, rendered at 2560x1440 and upscaled with MetalFX, <b>without frame generation</b>. The frame rates of that set are in the status below. Click a picture to download it at full size, and see <a href="docs/gallery.md">docs/gallery.md</a> for older pictures.</sub></p>

> [!IMPORTANT]
> **The game is not playable yet.** Status of 16 December 2026, on a 128 GB MacBook Pro M5 Max with macOS 27.3 and High Power Mode on, rendered at native 3840x2160 (no upscaling), with the game's quality settings raised to their maximum and full ray tracing on Tarpon's own Metal path (`TARPON_SET=m5max`, or [docs/best-switches-2026-12-16.sh](docs/best-switches-2026-12-16.sh)). In the heavy scene a rendered frame takes about **169 ms (5.9 fps)**: the GPU is busy for about 132 ms of it and idle for about 40 ms, waiting for the CPU. Frame generation is on in that run; it adds shown frames, not rendered ones, and is not counted here. The goal is 33 ms. This is a much heavier workload than the status of 14 December (2560x1440 upscaled, no ray tracing, 101 to 114 ms in the heavy scene), so the two numbers do not compare. Where an effect below has a number, it is the change in a rendered frame of the heavy scene when the switch is turned off inside one run (an in-run A/B), with its 95 % interval; "undecided" means the interval includes zero.
>
> > [!WARNING]
> > **Known problem: the game process can hang when it is quit, and on macOS 27.2.1 and 27.3 that can end your desktop session.** Of 183 quits on 15 and 16 December, 35 did not end by themselves, and two of those made macOS's WindowServer stall until its watchdog killed it: the screen went away, every open app was closed, and the Mac restarted its session (once it rebooted). Two faults meet. Ours: the quit ends about 115 threads one by one, and one of them can die while it holds a Wine lock, so the game never exits. Apple's: while macOS drops the idle game's GPU mappings, a kernel thread runs at 100 % for over 80 seconds, and that blocks the creation of IOSurfaces for every program, WindowServer included. We found no sign of a fix in macOS 27.3. A fix on our side (a guard that ends a stuck game shortly after the GPU is drained, and a quit that cannot get stuck on that lock) is in progress and **is not part of this tree**. Until it is, do not run the game with unsaved work open in other apps.
>
> What changed since 14 December:
> - **Ray tracing on our own Metal path.** The game's ray passes (shadows, global illumination, reflections) run on Metal ray queries, and its acceleration-structure builds are encoded by our own code (`TARPON_RT_METAL=1`, `TARPON_RT_QUERY=1`, in the sets above). The picture was looked at in a few scenes for visible errors only; it is not proven equal to the console's. Much of the work since then went into the CPU cost of those builds: the kept bottom-level structures are resident through one set (`TARPON_RT_RESIDENCY_SET`, +37 to +41 ms with three A/B runs), the top-level tables are kept between calls (`TARPON_RT_TOP_KEPT_MAP`, `TARPON_RT_LEAF_KEPT_MAP`, +3 to +6 ms), and builds can be encoded ahead on a pool thread (`TARPON_RT_PREENCODE=2`, undecided alone).
> - **Wine memory-protection lock fix.** `tools/macos/patches/ntdll-vprot-range-summary.patch` keeps a per-chunk summary of the page protections, so a `VirtualQuery` over a run of tens of GiB no longer scans every page while it holds Wine's `virtual_mutex`. Before, guard `VirtualProtect` calls waited 10 to 150 ms on that lock; the guard pass per frame went from 63 to 2.7 ms. The results are identical to the unpatched function (20,000 random operations, byte for byte). `tools/macos/build-crossover-wine.sh` applies it.
> - **Frame generation pacing.** The interpolated present used to fall back to the GPU pacer's 225 ms period; `TARPON_FG_PACE_EXACT` (on by default) shows it at once: +26 ms against off (n=21).
> - **Barriers.** We put a memory barrier of our own before every indirect dispatch (about 665 a present) that the game never asked for. `TARPON_D3D12_INDIRECT_SCOPE` leaves out those without a resource barrier before them: GPU busy time -6 ms (95 % interval +-1), the frame -2 +-4 (undecided: the GPU then waits 4 +-3 ms longer for the CPU). The sibling `TARPON_D3D12_BARRIER_SCOPE` left out 700 to 850 more barriers a present and gained nothing, so it stays off.
> - **Tooling.** `TARPON_AB` toggles listed switches between phases of one run, so an A/B needs no second run. A startup check warns about `TARPON_*` names that nothing reads. The native HUD shows ray-tracing rows. Probes for guard `VirtualProtect` time and for hangs (`TARPON_PROTECT_PROBE`, `TARPON_HANG_STACKS`) and many counters, all off by default.
> - **Left off, measured slower or no better:** `TARPON_PARK_HELD` (-22 +-4 when turned off, so it costs), `TARPON_RT_TLAS_REUSE` (-6 +-3 when off), `TARPON_RT_PREENCODE_REQUEUE`, `TARPON_DRAIN_PREP_BEHIND` (not run in the game).
>
> Where the time goes: in a trace of 15 frames earlier that day (macOS 27.2.1, 143 ms of GPU work in sum) about 48 ms is the game's other compute work, 36 ms ray-traced lighting, 32 ms raster, 17 ms ray-tracing structures and traversal, and about 10 ms frame generation, upscaling and copies. The conditions matter: the frame time above was measured on 16 December with High Power Mode on; before 10:36 that day it was off and a frame cost about 30 ms more, so earlier runs do not compare with later ones.
>
> Still wrong: decals and the shadows of local lights are missing. Other Macs reached 1 to 12 fps in the [earlier tester reports](#earlier-tester-reports). Macs with 32 GB or less should start with `TARPON_SET=16gb` or `24gb`; `TARPON_SET=m5max` needs 128 GB. No game files are included here or ever will be. You need your own copy of the game.

## Measured on an M5 Max

<p align="center"><img src="docs/images/frame-times.svg" width="760" alt="Bar chart of frame time on an M5 Max in 4K. Standing-still benchmark of 2 December 2026: main 111 to 114 ms, with zero copy 91 to 94 ms, with the title CPU switches 85 to 88 ms, with descriptor stores 84 to 87 ms. Open world on 3 December with frame generation: 95 ms in an indoor cutscene up to 241 ms under the bridge, session median 194 ms."></p>

Every number here comes from one 128 GB MacBook Pro M5 Max (18 cores) on macOS 27.2, running Tarpon's own D3D12 on Metal (`TARPON_HOST=metal`) with `TARPON_SET=m5pro`. The game renders at 2560x1440 (`TARPON_FFX_SCALE=2/3`), and the picture is upscaled to 3840x2160. A frame is the time between two of the game's presents, as Tarpon's frame report gives it every 5 seconds (`X fps, Y ms/frame`). With frame generation, the rendered frame is the one quoted.

- **The standing-still benchmark** (29 November to 2 December) starts from the prologue save in the prison and replays the same input every run. It measures 75 to 150 seconds of the settled world and takes the median of the 5-second windows. After each run the screenshots were compared with a reference: a faster run with a wrong picture did not count, and a gain counted only once it repeated.
- **The play sessions** (3 December) were played with a controller through the open world, boat rides and cutscenes, at 1,500 to 5,700 draws a frame. They show the real game, but they are not a controlled comparison, and the frame time rises with the draws.

Where an open-world frame goes, as medians over the session of 3 December (193.7 ms a rendered frame, scenes with at least 3,000 draws):

- **The GPU is busy for about 90 ms**, by Metal's own command-buffer times. For about 77 ms it waits for the next submission.
- **One thread, the submit worker, is busy for 182.6 ms.** It prepares, launches and lands every submission, so it sets the frame. Its time goes to page mappings and the landings they force (about 64 ms, over 90 in busy windows), to waiting while the present drains the queues (about 50 ms), and to the submissions themselves (about 63 ms, with the descriptor heap sync and Metal encoding the largest parts).
- Even with a free CPU path, the GPU's own work would allow about 90 to 110 ms. Getting under 50 ms needs GPU work as well, such as the roughly 210 render passes that are opened again every frame.

### What is on main, and what is not yet

Each speed change is behind a switch, off by default until it has been measured on its own; the play sessions turned them on together, and they are now being measured one by one.

- **On main since 5 December: the play line** used in the play sessions, 22 branches and the fixes of 3 December (65 commits). It adds heap sync on several threads (`TARPON_SYNC_PARALLEL`), a second Metal queue for async compute (`TARPON_ASYNC_QUEUE`), launching a submission while the one before is still on the GPU (`TARPON_FLY_BEHIND`, `TARPON_LAUNCH_HELD`), records mode (`TARPON_RECORDS`), native half-precision multiply-adds (`TARPON_SHADER_F16_FMA`), presents paced by the GPU (`TARPON_PRESENT_PACING`), fewer render passes and barriers (`TARPON_D3D12_NAMED_BARRIERS`, `TARPON_D3D12_DISCARDS`), the MetalFX jitter fix (`TARPON_METALFX_UNJITTER`), a hang watchdog that names the locks of a freeze (`TARPON_HANG_DUMP`), the XOR texture modes, and the ocean maps copied back into the game's memory so that boats float (on by default). With it came CrossOver's wake-on-address race fix for the Wine build, and the setup's signing of the Wine loader (`tools/macos/sign-wine.sh`), which MetalFX's temporal upscaler needs.
- **Not on main yet: the benchmark line** behind 84 to 87 ms, with zero copy, the title CPU switches and descriptor stores. About 490 of its commits are being ported topic by topic.

## What works today

Every part of Tarpon now runs on an Apple Silicon Mac, and its full test suite passes on a MacBook with an M4 chip.

| Part | What it does | On the Mac |
| --- | --- | --- |
| Loader | Maps the game's executable and DLLs into one process and runs its code unchanged | Works |
| Console runtime | Stands in for the Xbox: memory, files, saves, input, audio and network rules | Works |
| GPU layer | Turns the console's Direct3D 12.X into desktop Direct3D 12 | Works on Metal, through Tarpon's own D3D12 on Metal (`TARPON_HOST=metal`) or Apple's D3DMetal |
| Shader recompiler | Recompiles the console GPU's shaders, checked against the hardware's results | All 69 checks pass on Metal |
| Test suite | 1,922 tests across every crate under Wine, 908 natively | 1,860 and 885 passed, 0 failed, on main on 29 November 2026 |

<p align="center"><img src="docs/images/tests.svg" width="640" alt="Terminal output of the test suite under CrossOver Wine with D3DMetal on an Apple M4: 701 passed and 0 failed"></p>

The picture is the first clean run of `./setup.sh` and the test suite on a MacBook with an M4 chip, on 25 November 2026, when the suite had 711 tests. It has grown since, and the table above has the current numbers.

Getting there took a few Mac-specific fixes, and each one is explained in [docs/macos.md](docs/macos.md). Two of them fixed real bugs that would have broken the picture on screen. Texture uploads were being skipped because Wine cannot see the memory that D3DMetal maps, and Metal's `sin` and `cos` return 0 where the console GPU returns NaN.

## Earlier tester reports

Before Tarpon, people who own the game ran it on their own Macs with VIctory for macOS, the project Tarpon was forked from, and reported back in that project's issues from 25 November to 3 December 2026. The game started, played its audio and ran its menus, and later reached the prison and the open world. Their reports stay here. The issue numbers refer to that project's tracker, which is no longer online.

<details>
<summary>All tester reports, 25 November to 3 December 2026</summary>

| Mac | What happened | Issue |
| --- | --- | --- |
| M1 Max, 32 GB, Series S, 3 December | On Tarpon's own D3D12 on Metal (`TARPON_HOST=metal`) with the m1max set, standing in the prison cell, main of 3 December (`3e9ce50`) took a median of 244 ms a frame against 289 to 292 ms on `09adc77`, about 16 % less with no switch changed. Preparing went from 69 to 46 ms, the GPU from 180 to 170 ms and copying back from 28 to 22 ms. | #1122 |
| M4 Pro, 24 GB, Series S, 30 November | On macOS 26.6.2 all nine runs hung the GPU queue for good 30 seconds to five minutes into the world, and no switch helped. After updating only macOS to 27.2.1, the same build played through the prologue into the prison with no hang at 2.6 to 4.1 fps (243 to 378 ms a frame), with hazy lighting and slow streaming. | #928 |
| M3 Pro, 18 GB, Series S, 30 November | With `TARPON_SET=16gb`, `TARPON_UPSCALER=6`, `TARPON_STEP_OVER=pool` and `TARPON_SKIP_BINK=1`, the world ran at 2 to 3 fps and a run lasted 32 minutes, up to the first aiming mission, with no crash. Without `TARPON_STEP_OVER=pool` the first run stopped 11 minutes in at the title's pool trap. Looser memory marks made no measurable difference. | #881 |
| M4 Max, Series S, 30 November | Without fault tracking the world crawled at 0.1 to 0.2 fps. With `TARPON_SET=m5pro` and `TARPON_UPSCALER=6` the menus ran at 30 fps and the settled world at 3.8 to 5.1 fps (197 to 265 ms a frame, 2,700 to 4,450 draws). | #855 |
| M1 Pro, 16 GB, Series X, 29 November | The world ran at 0.2 to 1.5 fps. Memory ran out unless `TARPON_GPU_BUDGET_MB` was set. | #781 |
| M1 Max, 32 GB, Series X, 28 November | With the m1max set, about 510 ms a frame at about 5,000 draws. A 60-frame benchmark warm-up still measured streaming, which led to the longer `TARPON_BENCH_WARMUP=400`. | #730 |
| M1 Max, 64 GB, Series X, 28 November | Loading screens at 30 fps and stable for over 20 minutes, but the world was very dark and some geometry was missing. | #672 |
| M5 Pro, 24 GB, Series X, 27 November | On halfwave50's fork with several pull requests from this repository, 242 ms a frame (4.1 fps) in the prison cell. | #505 |
| M5, Series S, 27 November | On a fork of this repository, the world drew with a stand-in indirect light, with measured frame times and findings on wave64 compute, mesh packing and pool exhaustion. | #496 |
| M1 Max, 32 GB, Series X, 27 November | Reached the prologue's first prompt ("Approach your cellmate") at frame 3,571, at 0.5 to 1.5 fps, with the 3D world behind it still black at the time. | #515 |
| M2 Air, 16 GB, Series S, 25 November | On main of 25 November the game reached a menu and then stopped on a black screen at 1 fps, using over 13 GB of memory. | #140 |
| M5 Max, 128 GB, Series S, 29 November | With `TARPON_SET=m5pro`, `TARPON_UPSCALER=6` and `TARPON_GPU_BUDGET_MB=49152` at 1280x720, the game boots after 10 to 15 seconds of black screen and the player moves around the prison at 3 to 5 fps, dropping to 1 fps now and then. | #857 |
| M1 Max, 32 GB, Series S, 30 November | Main drove through the open world and reached a dockside house at about 1 fps with over 10,000 draws a frame. `TARPON_SET=zerocopy` gave no gain on this Mac (510 to 540 ms against 512 to 585 ms), with more time copying. The Metal host drafts (#832 to #835) reached their first frame and then crashed. | #662 |
| M5 Max, Series S, 30 November | In Jason’s house on the Ahmet-based branch, seven CPU and descriptor changes together improved rendered FPS from 5.85 to 6.70 (+14.54%) across 23 matched pairs. At fixed settings the same preset averaged 10.92 FPS over two minutes and 8.93 on repeat. The game rendered at 853×480 with 720p output. A later 14-frame trace linked 74.8 of 76.1 ms per frame of post-Close graphics queue idle to the game's recording threads holding command lists open or waiting for another recorder. A follow-up traced the last recorder to buffer-view creation. A cache avoided about 5,000 D3D12 calls per treated frame and moved pooled FPS from 5.55 to 5.61 across both test orders. With the cache enabled continuously, the same view averaged 5.10 FPS over two minutes. | [Source, settings and measurements](https://github.com/gdemontalivet/VIctory-macOS/tree/d56c63b88319eb03b6e2c16d1c634ebf066659df/docs/benchmarks/m5-max) · [Final recorder trace and gameplay A/B](https://github.com/gdemontalivet/VIctory-macOS/blob/33ceefe87852df3030adc98992c1a373de692700/docs/benchmarks/m5-max/README.md#the-recording-worker-that-released-submission) · [Descriptor and submission follow-up](docs/m5-max-house-descriptors.md) |
| M4 Max, 128 GB, Series S, 29 November | With `TARPON_SET=m5pro`, `TARPON_UPSCALER=6` and `TARPON_GPU_BUDGET_MB=49152` at 1280x720 the menus ran at 31 to 33 fps and the prologue's world at 11 to 12 fps (82 to 94 ms a frame) with the game's pools full. Without `TARPON_UPSCALER=6` the world load stopped on the FSR4 size check. The budget held 15.8 GB of heaps and textures with no eviction. The tester warmed the pipelines first (2,440 compiled in 213 s). | #829 |
| M4 Max, 128 GB, Series S, 29 November | With no switches the game reached the main menu at a steady 30 fps and aliased about 4.7 GB of title buffers with no copy. Two mesh shaders were over Metal's 32 KiB output limit and took the fallback path. The prison cell was not reached in the 10 minutes of the run. | #798 |
| M5 MacBook Air | Got past the early Rosetta hang. The intro animation and the menu appeared with a local workaround that showed the game's 3840x2160 image directly, and the first scene's audio played. Without the workaround the window stays black. | #1, #15 |
| M5 Pro | With the Series S profile the game presented 64 frames of real drawing, all of them black, and then stopped on one of the game's own checks during start-up. Packages kept one per subfolder made it stop even earlier, and Tarpon now says so at start-up. | #24 |
| M5 | At the Player prompt the game's 3840x2160 image held the picture while the 1920x1080 image sent to the window was black. | #15 |
| M2 Max, 32 GB, Series X | On 25 and 26 November, with CrossOver 26.3 and D3DMetal 4.0 beta 3, #167, #178 and local unmerged patches (mesh output counting and linking, and an opt-out of the wave32 path), the game reached the in-world prologue cinematics and the opening credits, with `TARPON_KEYS` passing the prompts. In one earlier run the gameplay HUD appeared on screen; that player control responds has not been verified. Compiler disconnects fell to 0 and one mesh-size rejection remained. Heavy frames took about 2 to 10 s. Some runs ended in the game's heartbeat check, at different times in the world, and others reached a 30-minute cap. In the two runs that held A for 30 s during the opening cinematic, the picture went almost empty, which the runs without that hold did not do. | #28 |
| M2 Pro, 32 GB, Series X | On 25 and 26 November the game reached the world, the opening credits and the prologue's first gameplay prompt ("Move around / Move the camera"), and the camera followed input from the keyboard stand-in pad, at about 2 s per world frame. One run lasted almost 35 minutes before the game's watchdog stopped it. On main `b6dd0b1` with fault tracking the prologue yard drew recognisably (fence, guard tower, sky, figures), where a day earlier it was red and neon smears. Lighting is still broken and some layers are stale. | #50, #131 |
| M1 Max, 32 GB, Series S, 28 and 29 November | On main from `64ade10` to `2738044` with `TARPON_SET=m1max`, the game went past the prison prologue into the pawn shop robbery and an airboat chase on the river, at 2 to 5 fps depending on the scene. A settled benchmark in the prison gave 381 to 403 ms a frame (2.5 fps), down from 570 to 600 ms on `64ade10`. `TARPON_RAY_SKIP=activate,shadow` removed the white ray flashes, and that is now the default (#763). | #662 |
| M5 Pro, 64 GB, Series X, 28 November | Forty measured runs on main `2738044`. A world frame takes about 277 to 282 ms (3.6 fps) with `TARPON_QUICK_SYNC`, `TARPON_DISJOINT_SPANS` and `TARPON_CENSUS_FAST`, which made it 5.4% faster and are now `TARPON_SET=m5pro`. | #753 |
| M1 Max, 32 GB, Series S, 29 November | The same Mac and save on main and on Ahmet Dedeler's separate branch: about 441 ms a frame on main against about 420 ms on that branch, with its preparing step at 32 ms against our 140 ms because it aliases more of the game's memory. | #771 |
| M1 Max, 32 GB, Series X, 27 November | With `TARPON_BARRIER_AFTER_CAP=1` (#514) the world draws and the player has control in the prologue cell, at about 1 s per frame and 4,900 draws per frame. Without it the TAA resolve shader was refused and the screen stayed black. White flashes, ghosting and grey skin remain, and 35 shaders still do not translate. | #50, #513 |
| M1 Max, 32 GB, Series X, 28 November | On main `4396e31` without a switch set the game used about 30 GB and deadlocked before the world. With `TARPON_SET=16gb` and `TARPON_GPU_BUDGET_MB=8192` it stayed under 10 GB and ran the world at about 6 fps. `TARPON_RAY_SKIP=activate` took a frame from 731 to 607 ms. | #662 |
| M1 Pro, 16 GB, Series S, 27 and 28 November | On main `d1609d9` with a warm pipeline cache the game reached a lit night street, buildings, daylight outdoors and the gameplay HUD, about 28 minutes in, before Rosetta stopped with "EmulateForward". A second 16 GB Mac (M2 Pro) is trying to repeat it. | #632 |
| M5 Pro, 24 GB, Series X, 28 November | On halfwave50's fork with picks from this repository, the prison cell went from 195 to 163 ms per frame (5.1 to 6.1 fps) overnight. The issue lists which merged PRs helped and which did not. | #577, #664 |
| M5 Max, 64 GB, Series S, 27 November | On a separate avatarmanz-based branch with a Mac layer, about 6 to 8 fps in the world with clothes, hair, cars and tires drawn, from the prologue to free roam. Its fixes are listed for porting. | #448, #50 |
| M2 Pro, 32 GB, Series S, 27 November | The world load crashed on a divide by zero unless `TARPON_UPSCALER=6`. #615 should fix it, and a run on current main is asked for. | #619 |
| M1 Max, 32 GB, Series X | On 27 November, on macOS 15.7.3 (an older Rosetta than most testers have) with D3DMetal 4.0 beta 3, the game reached the world and the opening credits and stayed alive there. Loading ran at 30 fps and world frames took 0.4 to 3.4 s with a warm shader cache; the first run, with about 500 pipelines still compiling, took about 10 s per frame. Getting there took `TARPON_SKIP_CPU_CHECK` (this Rosetta runs AVX2 but leaves it out of CPUID), store lists for the title's DLLs as well as the executable, a fix for a BC5 texture viewed as BC7 that aborted Metal (#499) and ending a hung earlier run whose GPU memory froze the whole Mac (#500). The scene behind the credits stayed mostly black, with 170 to 1,050 draws per frame dropped, mostly from 115 wave64 compute shaders that do not translate for 32-lane waves. | #50 |
| M4, 16 GB | The game reached the world with its HUD (the minimap and the street panel) and the opening credits at 1280x720, at about 2.4 to 3.6 s per frame and 1,000 to 2,000 draws per frame. Turning on the atomic lock rounds (#257) took a world frame from 2.9 s to 0.88 s. | #240 |
| M4 Pro | The same build with only `TARPON_ATOMIC_LOCK_ROUNDS` changed took a world frame from 5.29 s to 0.71 s and stopped the GPU resets (32 or more queue recoveries before, none after). That is why the rounds are now on by default under Wine (#307). | #240 |
| M5 Pro, 24 GB, Series X | On 25 November, with the store patch and fault tracking on, the account picker, the setup screens and the legal notices ran at 25 to 30 fps. About three minutes in, the game reached the "Vice City, two years ago" title card at 2 to 5 seconds per frame and stayed alive there. | #65 |
| M5 Pro, Series X | On 25 November, with no variables set, the game ran its intro and loading at 25 to 30 fps, then its draw count jumped to 3,000 to 3,900 per frame, which suggests it was drawing the world, though the screen stayed grey at 0.1 fps. A later run with `TARPON_PATCH_MASKED=all` only went on into the world and drew a dark city skyline, still at 0.1 fps. After the freeze fixes, plain main with `TARPON_PATCH_MASKED=all TARPON_FAULT_TRACKING=1` loaded into the world with up to 5,400 draws per frame and no freeze, at 0.2 fps. With #111 (fewer memory mappings under Wine's one memory lock) world frames fell from 4.5 s to about 2.4 to 2.9 s while it copied 57 to 83 GB of memory per frame. With the store patch and fault tracking on, copies stayed under a few MB per frame through loading, and it froze about three minutes in. That freeze led to #63. | #50 |
| M3 Max, Series X | On 25 November the picture showed with no workaround. The intro played and the game reached the "Vice City, two years ago" title card, where it froze while Apple's shader compiler kept crashing. A second run with a warm shader cache had no compiler crashes, but the window went black after the loading artwork. In a later run the game world appeared on screen before the game's own watchdog stopped it, with frames taking up to 28 seconds, most of it copying memory. With the store patch from #59 and #60 and fault tracking on, loading ran at 26 fps instead of 8 and copies fell from 158.7 MB to under 1 MB per frame, until a freeze about three minutes in. After the freeze fixes, plain main stayed in the world for over 20 minutes without freezing, at 0.1 to 0.2 fps, with far fewer shader compiler crashes (37 against about 150). With today's speed changes frames there were 14% faster, and a later run stayed in the world for 11 minutes before the game's own timing checks gave up at about 12 seconds per frame. | #50 |


The black screen from #15 is solved: on Series S Tarpon now shows the game's scene plane and draws its UI plane on top. Loading used to crawl because Tarpon copied all of the game's memory on every submission, since tracking which pages changed hangs Rosetta on the game's AVX stores. #59 and #60 rewrite those 1,234 stores at load time so tracking can run. The loading freeze is fixed: Wine's file metadata calls from our shader cache (#72, #75) and write guards that reached the process heap (#78) caused two deadlocks. The open problems now are the game's speed in the world (about 2 to 3 seconds per frame on most Macs, and under 1 second with the atomic lock rounds from #257, which are now the default under Wine; the time is split between preparing copies, the GPU, copying back and memory protection changes), lighting that is still broken in the world (#15) and crashes in Apple's shader compiler while the game builds its world shaders.

</details>

<p align="center">More screenshots and videos from testers are in <a href="docs/gallery.md">docs/gallery.md</a>.</p>

## How it works

<p align="center"><img src="docs/images/stack.svg" width="720" alt="The layers between the game and the Mac: the game's code, Tarpon, CrossOver Wine and Direct3D 12 on Metal (Tarpon's own or D3DMetal), Rosetta 2 and Metal, and the Apple Silicon Mac at the bottom"></p>

The Xbox Series version of the game is x86-64 code, like a Windows program. Tarpon loads that code and supplies everything the console would have supplied. On a Mac, Tarpon itself runs as a Windows program:

- **Rosetta 2** runs the x86-64 code, including the AVX2 instructions that the game uses.
- **CrossOver Wine** provides Windows. The setup builds it from the source that CodeWeavers publishes, because Apple's D3DMetal only works with that branch of Wine.
- **Direct3D 12 on Metal** comes from Tarpon itself (`TARPON_HOST=metal`, see [docs/backend.md](docs/backend.md)) or from **D3DMetal** in Apple's Game Porting Toolkit. Tarpon's own route can put Metal buffers over the game's memory with no copy, which D3DMetal cannot, and all the M5 Max numbers above use it.

## Set it up in three steps

You need an Apple Silicon Mac (M1 or newer) on macOS 15 Sequoia or newer, [Homebrew](https://brew.sh), and about 15 GB of free space.

**1. Get the code.**

```bash
git clone https://github.com/lm19112026/tarpon.git
cd tarpon
```

**2. Download Apple's Game Porting Toolkit.** Apple only gives D3DMetal to signed-in developers, so this is the one step nobody can do for you. Open the [Apple developer downloads](https://developer.apple.com/download/all/?q=game%20porting%20toolkit), sign in with any Apple account (a free one works), and download the newest **Game Porting Toolkit** `.dmg`. Leave it in your Downloads folder and do not open it. Use version 4.0 beta 3 or newer: every tester who has reached the game world used it, and the D3DMetal 3.0 that CrossOver bundles cannot keep compiled pipelines (#30). One tester with 4.0 beta 3 still stops at an early start-up check of the game, so the version is not the whole story there (#24).

**3. Run the setup.**

```bash
./setup.sh
```

The setup installs what it needs with Homebrew. It then builds the x86_64 libraries and CrossOver Wine, adds D3DMetal from the toolkit, and builds Tarpon. The first run takes about an hour, almost all of it spent building Wine. If anything stops it, fix what it says and run it again, because finished steps are skipped.

The builds use every core, which makes the fans run high. To keep the Mac cooler, cap them with `TARPON_JOBS`: `TARPON_JOBS=4 ./setup.sh` uses four, and takes longer.

When it says **Setup finished**, you can check that Tarpon starts:

```bash
tools/macos/tarpon.sh --version
```

Once `game_dir` in `tarpon.toml` points at your copy of the game (below), `tools/macos/tarpon.sh config` checks your paths too.

## Running the game

Put your own copy of the Xbox Series build in a folder, set `game_dir` in `tarpon.toml` to that folder, and start it. Every package's files must sit directly in that folder, so `appdata0.rpf` is at `<game_dir>/appdata0.rpf` and not in an `appdata0` subfolder. With one subfolder per package the title asserts early at `+0x2237178`, and `tarpon` now stops before that and says which file is misplaced (#24).

```bash
tools/macos/tarpon.sh run --execute <the game's executable>
```

For now this gets as far as the Windows original does, as the note at the top explains.

The M5 Max numbers at the top all use Tarpon's own D3D12 on Metal instead of D3DMetal. Its Wine needs DXMT's winemetal and tarponmsc, so run the setup as `TARPON_WINEMETAL=1 ./setup.sh`, then start the game with `TARPON_HOST=metal` in front of the command above. [docs/backend.md](docs/backend.md) explains how that route works.

To warm the pipelines a previous run requested, or recover a large D3DMetal cache, see [Prewarm a recorded working set](docs/macos.md#prewarm-a-recorded-working-set).

### Experimental far-layer skips

These optional switches omit selected shader pipelines; they do not set a numeric render distance or force the lowest model LOD. All are off by default, including with `TARPON_SET=16gb`.

| Switch | Layer |
| --- | --- |
| `TARPON_SKIP_PROP_SLOD=1` | Prop SLOD |
| `TARPON_SKIP_TERRAIN_SLOD=1` | Terrain SLOD |
| `TARPON_SKIP_GRASS_IMPOSTERS=1` | Grass imposters/SLOD |
| `TARPON_SKIP_DISTANT_LIGHTS=1` | Distant lights and emissive effects |
| `TARPON_SKIP_PED_SLOD=1` | Pedestrian SLOD (may include nearby characters) |
| `TARPON_SKIP_WEAPON_SLOD=1` | Weapon SLOD (may include nearby objects) |
| `TARPON_SKIP_RIVER_SLOD=1` | River SLOD |
| `TARPON_SKIP_FAR_LAYERS=1` | Defaults all seven groups on; per-group switches can override |

See [Experimental far-layer skips](docs/far-layer-experiments.md) for usage, scope, and limitations.

Set `TARPON_WINDOW_SECONDARY=1` to open the game window on the only non-primary
display. This requires two extended displays. If Tarpon cannot select a single
secondary display, it leaves the game window hidden. With more than one extra display,
`TARPON_WINDOW_SECONDARY=x,y` picks the one that holds that desktop point instead.
`TARPON_WINDOW_MAX=WIDTHxHEIGHT`
can further limit the window size without changing the render target.

For fullscreen on an external display, see [how to update or select the patched Wine build](docs/macos.md#fullscreen-on-external-displays).

## Running the tests

These commands are useful for anyone who works on the code. The first runs the tests natively on the Mac, and the second runs them as Windows programs on Wine with D3DMetal, which includes the GPU tests.

```bash
cargo test --workspace
```

```bash
WINEDLLOVERRIDES="d3d12,d3d12core,dxgi=b" tools/macos/test-wine.sh --workspace --no-fail-fast
```

## Help test on your Mac

The project needs test results from as many Macs as possible. The [Mac test fleet](docs/fleet.md) runs both test suites on your Mac and reports the counts to this repository. It uses only the project's own tests, never a game. Paste this into an AI coding agent on your Mac, such as Claude Code, Codex or Cursor:

```text
Read docs/fleet-join.md and follow it to help test Tarpon on my Mac. Ask me once before installing or posting anything, then keep going until I say stop.
```

Please read [docs/fleet-legal.md](docs/fleet-legal.md) first. You can also run the fleet by hand with `tools/fleet/fleet.sh`.

## Debugging switches

These need a diagnostics build (`TARPON_DIAGNOSTICS=1 tools/macos/tarpon.sh ...`) and are for chasing problems, not for playing.

A diagnostics build also logs one bounded line per submission that refreshes title memory: the total range count and bytes, then the eight largest ranges' title start/length and host GPU address. It logs no memory contents. A batch combines requests from several lists, view heaps and page tables, so a range is not attributed to an individual descriptor or view.

| Variable | What it does |
| --- | --- |
| `TARPON_STACKS=<seconds>,...` | Prints every thread's stack at those times after start. |
| `TARPON_STACKS_FILE=<path>` | Writes those dumps to a file without taking locks, for freezes. |
| `TARPON_SKIP_BINK=1` or `=all` | Skips the game's Bink movies. `1` skips the ones that do not loop (logos and intros), and `all` skips the looping menu backgrounds too, which then stay dark. Useful on a slow Mac where the intro takes minutes. |
| `TARPON_SKIP_TITLE_INT3=<rva>,...` | Steps over the game's own `int3` asserts at those hex RVAs and logs each one. Every other assert still stops the run. |
| `TARPON_GPU_TIMING=1` | Submits and times each GPU list on its own. |
| `TARPON_GPU_TIMING_CUTS=sweep` | GPU time per pipeline on a Mac, where GPU timestamps read 0: a few pipelines at a time get host lists of their own, timed by the clock, round all of them in a few minutes. `=<hash>,...` times the pipelines of those shaders only. Diagnostics builds. |

### Every variable

The on/off switches below (`...=1`) are off when unset or set to `0`.
The two [graphics experiments](docs/graphics-experiments.md) also work in
ordinary release builds and require an explicit `1`; no diagnostics build is needed for them.

| Variable | Effect |
|----------|--------|
| `TARPON_LOG=<target>=debug,...` | debug and trace output |
| `TARPON_STACKS=20,60` | every thread's stack at those seconds |
| `TARPON_WATCH=<rva>,...` | logs a title u32 when it changes |
| `TARPON_POKE=<rva>:<byte>,...` | writes a title byte twice a second (a hang watchdog's tick, say) |
| `TARPON_KEYS=30:Enter,35:X,2-120/1:Down` | presses keys at those seconds, focus or not: `<from>-<to>:<key>` holds the key that whole time, `/<every>[+<hold>]:<key>` presses it again every `<every>` seconds (each press `<hold>` long, 0.2 s by default, bounds in front, e.g. `2-200/3+2.5:Enter`); times are seconds, scientific notation included (`1e-3:Enter`) |
| `TARPON_KEYS_FILE=<path>` | one key name per line, each pressed 0.2 s once its line is newline-terminated, in order (`Add-Content <path> Enter`) |
| `TARPON_FRAME_HZ=60` | tests a 60 Hz frame interval for the runtime's flip events |
| `TARPON_CRASH_BREAKPOINTS=1` | appends first-chance breakpoints to `crashes.log`, including ones a handler may recover from |
| `TARPON_CRASH_SAVE=<rva>:<len>,...` | saves title memory to the cache folder on a crash |
| `TARPON_CAPTURE=<dir>` | saves presented frames (powers of two, or `TARPON_CAPTURE_FRAMES=<list>`) |
| `TARPON_DUMP_TARGETS=1` | with the two above, saves every render target of those frames |
| `TARPON_PRESENT_TEST=1` | presents a solid magenta frame instead of the title image, checking the swap chain and window without game rendering |
| `TARPON_CAPTURE_WORLD=<list>` | with `TARPON_CAPTURE`, also saves (and with `TARPON_DUMP_TARGETS` dumps) the frames at these offsets from the first frame that ran 500 draws (the world's first; its number depends on how fast the title loaded) |
| `TARPON_DUMP_WRITERS=<hash>,...` | with the two above, also the textures a pipeline containing a listed shader hash writes, the first frame it runs, and for its buffers a log line (dwords changed, dwords not zero) |
| `TARPON_PEEK=<hex address>[:<bytes>],...` | in listed frames, those bytes of title memory logged after each submission. Listed frames also log targets of 16 texels or fewer as values, each table view's view words and whether its host slot is null, the host copy of every buffer of 64 bytes or fewer a draw reads (at submission and after its list), and each 1D or 3D texture a dispatch writes, read back right after it |
| `TARPON_D3D12_DEBUG=1` | host debug layer |
| `TARPON_D3D12_GBV=1` | with the above, GPU-based validation (bad descriptor use reported, not faulted; slow) |
| `TARPON_D3D12_DRED=1` | on a GPU failure, the allocation hit and the commands in flight |
| `TARPON_HIDRAW=1` | Keeps Wine's raw HID path for game pads. By default `tarpon.sh` sets `DisableHidraw=1` in the prefix once, so pads go through SDL, which a DualSense over Bluetooth needs to reach the game (#829). |
| `TARPON_NO_DRAWS=1` | Makes no host pipeline and translates no shader, so every draw and dispatch is dropped and the window stays black. The game's own code, streaming and memory run as usual, so the frame time shows the ceiling that no GPU work can raise, which is what Rosetta, Wine and our services cost on their own. |
| `TARPON_GUARD_LOOKUP=1` | Gives the game's hash-table lookup at RVA 0x50eb750 a way out after 4 million passes. On a Mac that lookup sometimes spins forever a few minutes into the opening, and the game's watchdog then ends the run. Applied only on the build whose bytes match. |
| `TARPON_GUARD_LOOKUP=empty` | Makes the same lookup end the way the game's own insert decides a key is absent: at the first group with an empty slot, so an absent key costs one more group read instead of a freeze or 4 million passes. The key goes missing when an object's pool slot is reused between the frame's fill and a view's lookup (the binoculars do it reliably). If the table grew while the lookup probed, it starts again on the new table. Logs each kind of early exit once a second. Applied only on the build whose bytes match. |
| `TARPON_TIME_STEP_MAX=<seconds>` | Lets the game's clamped timers step up to that many seconds a frame (over 1/15, up to 2). At 1 to 6 fps the game's own 1/15 s cap makes its timers run several times slower than the clock, so for example the exposure after a cut stays white for tens of frames. halfwave50 uses 0.25. |
| `TARPON_MAPDATA_BUDGET=<k>` | Multiplies the time the game's streaming engine may spend placing map pieces each frame. Under Rosetta its own budget can fall to 250 microseconds a frame, so map pieces finish loading long after their place was left. halfwave50 uses 40. |
| `TARPON_SHADER_ARENA_420MIB=1` | Experimental: forces the shader-context arena capacity request from its 900/420 MiB selection to 420 MiB. Actual RAM savings and capacity sufficiency are unverified. Known original build and instruction signatures checked; changes only mapped code. Works in release builds. |
| `TARPON_SUPPRESS_LIGHT_SHADOW_BITS=1` | Experimental: skips setting mask `0x140` in one light-property reader. Global shadow coverage is unverified; this is not flat lighting. Known original build and instruction signatures checked; changes only mapped code. Works in release builds. |
| `TARPON_SKIP_PIPELINES=<hash>,...` | skip host pipeline creation and omit draws and dispatches, including indirect ones, when the pipeline contains a listed 16-digit shader hash |
| `TARPON_GPU_TIMING=1` | with the above, each list of a submission run and timed on its own; slow lists logged with their slowest commands; a device removal names the list it happened in and lists all its commands |
| `TARPON_GPU_TIMING_CUTS=sweep` | GPU time per pipeline without GPU timestamps (D3DMetal reads them all as 0): turns `TARPON_GPU_TIMING` on, and a title list goes on in a fresh host list around the draws and dispatches of a few pipelines at a time, so each such list runs one pipeline and its wall time is that pipeline's; everything else stays together and the frame keeps its shape. `sweep` (or `sweep:<n>`, 16 by default) takes `n` at a time of the pipelines the title is drawing with, in the order it first drew with them, and moves on after every frame-rate line, so standing still for a few minutes times every pipeline of the scene; `<hash>,...` (16-digit shader hashes) takes the pipelines with a listed shader, for as long as the run lasts. Every frame-rate line is followed by `GPU wall time by pipeline`: lists and ms a frame, the lists' floor (tenth percentile, what an empty list costs), how far the sweep is, then the pipelines, each per frame it had lists in: ms, ms above the floor, lists, commands, and those frames |
| `TARPON_TRACE_SHADERS=<hash>,...` | with `TARPON_D3D12_DRED`, every draw and dispatch of a listed shader logged with what it binds (user data, heap slots, root views and their first dwords; the first 500, and all of them in listed capture frames); the records of its indirect executions are read back and logged in every frame (records with work, the first four, the frame) |
| `TARPON_D3D12_WARP=1` | host device on the software adapter (slow; cannot reset the driver) |
| `TARPON_RELEASE_COPIES=0` | disables releasing idle host copies of title memory under unified-memory pressure (enabled by default) |
| `TARPON_PIPELINE_LOG=<file>` | a line per title pipeline created (key, shaders, state), first used, and made or loaded (library name); `translate --cache --pipelines` writes the last kind too |
| `TARPON_PREBUILD_KEYS=<file>` | `translate --cache --pipelines` makes nothing and lists each pack record's key, shaders and state (or why it is skipped) |
| `TARPON_SHADER_LOOP_LIMIT=<n>` | translated shader loops stop after `n` iterations per lane instead of 2^20 (own shader cache entries); if a lower `n` makes world frames much faster, loops hitting the limit are what makes them slow |
| `TARPON_LITERAL_HALVES=0` | disable the literal translation retry for wave64 compute shaders whose thread group is one console wave (33 to 64 threads) on 32-lane hosts (separate shader cache entries) |
| `TARPON_HUD=<native\|off>` | the HUD (frame rates, 1 % low, frame-time graph, frame generation, GPU share), a native macOS panel over the game window that is never drawn into the game's frame; `native` by default, `off` hides it. `full`, `compact`, `1` and `on` of the removed in-frame HUD mean `native`. The menu (LB+RB+L3+R3 on a pad, or F10; F9 toggles the HUD) changes frame generation and the HUD live and saves what needs a restart in `tarpon.toml`; the menu and the F8 log console are still drawn into the frame while open; see `docs/macos.md` |
| `TARPON_AUDIO_CAPTURE=<file.wav>` | records what the title plays (our process only) |
| `TARPON_XMA_DUMP=<dir>` | saves the first 32 XMA voices' context and input |

`TARPON_KEYS` and `TARPON_KEYS_FILE` work in ordinary Windows builds, no diagnostics needed: they press keys on the keyboard device and, through it, on the keyboard's stand-in pad. Injecting them into a connected XInput pad instead requires a diagnostics build.

## Where things are

| Path | What it holds |
| --- | --- |
| `setup.sh` | The one-step setup |
| `tools/macos/` | The Wine build, the library build, the launcher and the test runner |
| `tools/fleet/` | The Mac test fleet: the worker, the issue queue and its tests ([docs/fleet.md](docs/fleet.md)) |
| `docs/macos.md` | The full story of the port, the problems found and how each was fixed |
| `crates/` | Tarpon's runtime: loader, console runtime, GPU layer, shader recompiler and formats |
| `docs/architecture.md` | How Tarpon itself is put together |

The code is almost all Rust: about 286,000 lines, 98% of the repository. GitHub also shows about 2% shell and 0.1% HLSL, and both are there on purpose.

The shell scripts, about 4,500 lines, drive other programs rather than doing work of their own. `setup.sh` and the scripts in `tools/macos/` install Homebrew packages, open the Game Porting Toolkit image, build CrossOver Wine and its libraries with their own configure and make, and start Wine. Rust would only call the same commands. The largest share is the test fleet in `tools/fleet/` (about 2,400 lines), which runs on volunteers' Macs with nothing but the system shell, git and the GitHub CLI, so it works before Rust is installed. It could move into `cargo xtask` one day, and it has its own test suite (`tools/fleet/test.sh`) until then.

The HLSL is code that runs on the GPU, which Rust cannot be compiled for here. Tarpon turns the game's console shaders into DXIL from Rust, but a few small shaders of its own (the indirect argument clamp in `crates/tarpon-gpu/src/indirect-clamp.hlsl`, the plane compositing, the ambient light stand-in, and some test shaders) are written in HLSL and compiled at run time by the Direct3D shader compiler. Most of them are short strings inside the Rust files, and only three are files of their own.

## Legal

This project is not affiliated with or endorsed by Rockstar Games, Take-Two Interactive, Microsoft or Apple. Grand Theft Auto is a trademark of Take-Two Interactive. This repository contains no game files, keys or code from the game, and it never will. It only runs a copy that you own. D3DMetal is not included, and each user downloads it from Apple under Apple's terms.

The code is licensed under the [GNU General Public License v3.0](LICENSE).

## Credits

Tarpon started as a fork of VIctory for macOS (pragyaangaur/VIctory-macOS) by Pragyaan Gaur and its contributors, which is built on VIctory (https://github.com/Marvisak/VIctory) by Marvisak. The loader, the console runtime, the GPU layer and the shader recompiler come from VIctory; the Mac build, the Wine and Metal setup and the Mac fixes come from VIctory for macOS. The full history of both, with every author, is kept in this repository. Both are licensed under GPL-3.0, and so is Tarpon.

Code comments name the forks that work was ported from by a short name:

| Short name in the code | Repository |
| --- | --- |
| the Windows original | Marvisak/VIctory |
| lobomfz's xmem fork | lobomfz/VIctory-xmem |
| trustno1-coder's NVIDIA fork | trustno1-coder/VIctory-NVIDIA |
| avatarmanz's 7900XTX fork | avatarmanz/VIctory-7900XTX |
| halfwave50's fork | halfwave50/VIctory-macOS-halfwave50 |
| the 64bitmango fork | VIctory-macOS-64bitmango |
| gdemontalivet's fork | gdemontalivet/VIctory-macOS |
| DexNom's fork | DexNom/VIctory |
| fxceless's fork | fxceless/victory-fork |
| CuteBooty's 8gb fork | CuteBooty/victory-8gb |
| chippy01's fork | chippy01/VIctory |
| Ahmet-Dedeler's fork | Ahmet-Dedeler/VIctory |
| LakshanSivakumar's native fork | LakshanSivakumar/Native-Victory-macOS |
| the AMD fork | VIctory AMD |
| the ReVI fork | ReVIctory |

Issue and pull request numbers such as #221 refer to the tracker of VIctory for macOS, which is no longer online.

Thanks also go to CodeWeavers for publishing CrossOver's source, to the Wine project, and to Apple for the Game Porting Toolkit.
