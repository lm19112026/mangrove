# Grand Theft Auto VI on an M5 Pro, 28 November 2026

What one tester measured in an evening of runs on an M5 Pro: what stopped the first runs, which switches make a world frame faster, how the benchmark had to change to tell, and where a frame's time goes. Every run is in [`tools/perf/results/m5pro-world-20261128.json`](../tools/perf/results/m5pro-world-20261128.json), with its switches, its settled-scene medians and its report.

The Mac: a MacBook Pro (Mac17,12) with an M5 Pro (18 cores) and 64 GB, on macOS 27.3, with the CrossOver 26.3 Wine that `setup.sh` builds and D3DMetal 4.0 beta 3, on main `2738044`. The game ran with the Series X profile.

Where it ended up: standing still in the prologue cell, a median of 265 to 282 ms a frame (3.5 to 3.8 fps) in five runs, 95th percentile within 8 % of that, at about 4,950 draws a frame, against 292 to 298 ms without the three heap-sync switches below. The switches are collected in `tools/macos/sets/m5pro.txt` (`MANGROVE_SET=m5pro`).

## The first runs ended with no crash report

With `MANGROVE_FAULT_TRACKING=1` the first runs reached the menus, went black and ended a few minutes later, with no macOS crash report. The log named the cause near its start, among hundreds of other lines:

```
WARN mangrove_loader::wide: no list of this image's 256-bit stores: with fault tracking on, Rosetta stops if one of them writes across into a guarded page.
```

The executable and three title DLLs had no wide-store list in the cache. After `cargo xtask wide-stores --cache <cache>` (117,413 + 122 + 326 + 58 sites, under two minutes), the same switches stayed in the world for over 15 minutes. #721 makes `tools/macos/mangrove.sh` make missing lists before a fault-tracked run.

## How the runs were measured

As in [m1-max.md](m1-max.md): `MANGROVE_KEYS='10-300/5:Enter'` passes the title screen and menus, `MANGROVE_INPUT_REPLAY=tools/macos/bench/stand-still.json` keeps the character still, and `MANGROVE_BENCH_WARMUP` / `MANGROVE_BENCH_EXIT_FRAMES` / `MANGROVE_BENCH_OUT` measure and exit. The shader caches were warm. Runs to compare alternated within a round.

### A warm-up counted in frames measures a cheaper scene on the faster side

The first comparisons used `bench-ab.sh` with its 120-frame warm-up. The same switches then gave medians of 340 to 478 ms, and the 95th percentile was about 1.4 times the median. One faster run measured 3,164 draws a frame against the other side's 4,362: its 120 frames ended sooner, while the cell was still streaming in. Frame time follows the draws, so the faster side looked faster still. An A/B that reported `WINEMSYNC=1 MANGROVE_ASYNC_SUBMIT=1` as 20 % faster had compared 3,891 against 4,284 draws a frame.

With a warm-up of 450 frames every run measured the settled cell (4,920 to 4,970 draws a frame on average), medians of the same switches were 292 to 298 ms, and the 95th percentile was within 7 % of the median, so a 5 % change shows in two runs a side. #729 makes 450 the default and has `bench-compare` print each run's draws and warn when the sides' differ by more than 5 %. `world_reports_settled` in the results file are medians of the frame-rate lines with at least 4,700 draws a frame.

### Other apps on the CPU slow a frame by up to 40 %

Rounds C2 and D ran while the Spotify app's renderer process took 110 to 125 % of a core. The same switches then took 301 and 383 ms against 266 ms in the round before. Close such apps before measuring (`ps -Ao pcpu,comm -r | head`), and compare only runs from the same round.

## Switches

Medians of single runs (the bench report's `frame_ms.median`), on top of `MANGROVE_FAULT_TRACKING=1 MANGROVE_PATCH_MASKED=all MANGROVE_NO_HANG_WATCHDOG=1 WINEMSYNC=1 MANGROVE_ASYNC_SUBMIT=1`:

| Round | Switches | Runs | Frame (ms) | Of it: heap sync, list steps (ms) |
| --- | --- | --- | --- | --- |
| A | none | 297.6, 292.5 | | 38.5, 35.5 |
| A | `MANGROVE_QUICK_SYNC=1 MANGROVE_DISJOINT_SPANS=1 MANGROVE_CENSUS_FAST=1` (Q) | 281.9, 276.5 | **-5.4 %** | 33.2, 28.5 |
| B | Q | 272.6, 265.1 | | 31.5, 27.4 |
| B | Q + `MANGROVE_SLOT_ONCE=1` | 276.0, 267.6 | +1.1 % | 32.2, **32.0** |
| B | Q + `MANGROVE_SYNC_EARLY=1 MANGROVE_PREP_AHEAD=1` | 266.6, 270.4 | -0.1 % | 27.6, 28.7 |
| C1 | Q | 266.4 | | 31.1, 27.4 |
| C1 | Q + `MANGROVE_HEAP_WALK_CACHE=1 MANGROVE_STALE_LEFT=1` | 291.7 | **+9.5 %** | 22.6, 32.7 |
| C1 | Q + `MANGROVE_SYNC_EARLY=1 MANGROVE_PREP_AHEAD=ranges` | 278.2 | +4.4 % | 28.2, 30.1 |
| C1 | Q with `WINEMSYNC=0 MANGROVE_ASYNC_SUBMIT=0` | 273.7 (p95 318) | +2.7 % | 32.8, 25.1 |
| C2 | Q, the same four, with another app on the CPU | 300.8, 380.4, 343.3, 363.7 | | |
| D | Q against Q + `MANGROVE_MAPDATA_BUDGET=40` | 383.1, 383.0 | +0.0 % | |

- **The three heap-sync switches together are the one clear gain**: 5.4 % in both pairs of round A, from shorter heap syncs (the slots' "noting it" step goes from 18.8 to 14.7 ms, their loop from 8.7 to 7.0 ms) and shorter list steps. Draws a frame, dropped draws and warnings were the same as without them (one "slow host submission" in one of six runs, early in the world), and no run had a black or zero-draw frame or lost its device. They had been measured only on synthetic workloads (#689).
- `MANGROVE_SLOT_ONCE=1` makes list steps longer here (27.4 to 32.0 ms): the slots it remembers cost more than the asks they save once the maps are fast. This is the in-game run #695 asked for.
- `MANGROVE_SYNC_EARLY=1` with `MANGROVE_PREP_AHEAD=1` moves 4 ms of heap sync but not the frame; `PREP_AHEAD=ranges` and the heap-walk cache with stale-left views are slower.
- `WINEMSYNC=1` and `MANGROVE_ASYNC_SUBMIT=1` help most when the CPU is shared: 2.7 % on a quiet Mac, 21 % with another app busy (round C2).

## Where a frame goes

The frame report of a run with Q (`quick2`, 280 ms a frame): the host GPU works about 96 ms and idles 173 ms, 104 of them while the next submission is prepared and 70 with nothing to run. Preparing takes 97 ms, of it heap sync 33, list steps 28, refreshes 12 and uploads 10. The title's thread waits 84 ms in each `PresentX` for the submit worker to drain (`presents 83.6 + 24.5`).

A 15-second profile of the settled cell (`sample <pid> 15`, 1,300 samples a thread) says the same from the threads' side:

- The `mangrove-submit` worker is idle most of the time: 68 % of its samples wait on a lock or condition variable and 7 % on a GPU fence. 6 % are in other Wine system calls, half of them reading title memory through the kernel (`NtReadVirtualMemory`), 11 % run Mangrove's code and 8 % other code (Wine's and D3DMetal's Windows side).
- The busiest title thread is 80 % busy: 68 % of its samples are in the title's executable and 4 % in Mangrove's code, most of that decoding audio (`silk_decode_frame`, `quant_band`). It is the worker that runs the title's audio engine, not its main thread ([29 November](#the-search-is-the-audio-engines)). Five title threads that record command lists are about 35 % busy each, a third of that in Mangrove's code, spread over many functions.
- Of that busiest thread's time in the title's code, 54 % is in `+0x4d9e000` to `+0x4da1000`. The largest part is `+0x4da0750`: for each of a list of points it reads a precomputed triangle index and weights and adds weighted values to three vertices, and where either precomputed array is null it calls `+0x4da09d0`, which tests the point against every triangle of the mesh. With `MANGROVE_MAPDATA_BUDGET=40` the share stays 49 %, so a starved streaming budget is not what leaves those arrays null.

So with these switches a world frame seemed to be the title's busiest thread (about 190 ms of its own work) plus the wait in `PresentX` for our preparation (up to about 85 ms). Measured the next day, neither holds it: the frame follows the submit worker's chain, and the busiest thread runs the audio engine, on real time rather than frames (see [below](#29-november-presentx-queued-behind-the-frames-work)). What would gain most from here:

- **Not draining at `PresentX`**: letting the title start its next frame while the worker still prepares the last one. The title paces itself by the flip event (`frame.rs`) and its own fences; Mangrove's frame clock ticks once an interval, so when frames take longer than one its flip wait holds the title back less than an interval. The present's own work (transitions, the copy to the window, the black-frame check) would have to run on the worker in queue order.
- **Why `+0x4da0750` takes the search**: whether a console run has those arrays and something here leaves them null (a refused program, a read-back, a stream not loaded). Answered [below](#the-search-is-the-audio-engines): nothing leaves them null, and the search is not on the frame's path.

### Profiling a Rosetta process

`sample <pid of mangrove.exe> 15 -file profile.txt` works on the running game, and `tools/perf/sample-report.sh profile.txt [thread ...]` sums it per thread: waiting, in a Wine system call, in Mangrove's code (by function) and in other code. Frames in `mangrove.exe` (loaded at its preferred base, 0x140000000) are named with `llvm-symbolizer` from the release build's line tables. Translated code has no x86 frame of its own, so its samples count for the nearest x86 frame above it. The walk repeats `__wine_syscall_dispatcher` instead of crossing into the Windows side of a system call, and stops above Rust frames, which keep no frame pointers, so only self time is known, not callers. Title code shows as `???` at its mapped address; `image mapped base=` in the log gives the executable's base.

The `com.apple.rosetta.exceptionserver` thread looks fully busy in a profile: nearly all its samples sit at one address in Rosetta's runtime, where it waits in the kernel for exceptions under a frame `sample` cannot name, so `sample-report.sh` leaves it out unless it is asked for by name.

## 29 November: PresentX queued behind the frame's work

`MANGROVE_PRESENT_QUEUED=1` (with `MANGROVE_ASYNC_SUBMIT=1`) is the first lever above. PresentX reads the planes the title passes, holds their resources and queues the present in its queue's order, as on the console, and `mangrove-submit` shows the frame once the work before it has run and landed. The title's thread goes on with its next frame, waiting only for the present before it to be shown. Its wait in `PresentX` goes from 88 ms a frame to none, and the frame gets no faster. On main `cd7c210` with the `m5pro` set, alternating runs in the settled cell gave medians of 262.8 and 266.4 ms draining and 264.6 and 266.9 ms queued (round 1 of [`m5pro-world-20261129.json`](../tools/perf/results/m5pro-world-20261129.json)).

What holds a frame is the submit worker's chain, not the title's wait. A host submission is prepared only once the one before it has landed (one is in flight at a time), so in each frame the worker prepares for about 94 ms while the host GPU idles, waits about 117 ms for the GPU to run what it launched (104 ms of work), and has nothing to run for about 34 ms while the title records what comes next: about 264 ms, the frame. With presents queued the worker is busy 230 ms of the 265 and the title's thread no longer waits for it, but the title's next submissions reach the worker no sooner. The heap-sync switches took about 12 ms off preparing and about 15 ms off the frame (round A above), as a chain through the worker would.

`MANGROVE_PREP_AHEAD=1` with `MANGROVE_SYNC_EARLY=1`, which prepares the next submission while the GPU still runs the one before, gains nothing on top (264.2 and 267.4 ms, against 262.8 and 264.6 ms queued alone, round 2). It does that only behind a submission that is quiet at landing, and the frame report's prep-ahead probe counts 35.5 of the 37 submissions a frame that are not: 31 of them for write marks, 28 for work after them, 26 for bottom-of-pipe writes and 20 for table textures, and 2 to 5 could go ahead by their ranges. So what is left on our side is preparing behind a submission that is not quiet; queued presents then let the title use the time that frees.

### The search is the audio engine's

`+0x4da0750` gets its two precomputed arrays from its caller. The call at `+0x4dda0e3` passes none, for a single point: that is the search by design. The other, through `+0x4d9fc10`, passes an object's arrays at `+0x38` and `+0x48`, or none where their counts at `+0x34` and `+0x44` are zero. The title fills those arrays at `+0x1b08270` when it loads the objects that have fixed meshes. The object that each sound's update splats onto at `+0x4f89200` never gets them, so every one of those calls searches. Watched with `MANGROVE_WATCH`, these objects hold 49 points and meshes of 6 to 12 vertices and 8 to 20 triangles. A test loop written with the same kinds of instructions searches 49 points against 16 triangles in about 2.3 µs under Rosetta, so the time is in how often the search runs, not in a large mesh.

`MANGROVE_STACKS` shows where it runs. In a `MANGROVE_DIAGNOSTICS=1` build it unwinds every thread with the executables' unwind tables, through translated code, where `sample` shows only the nearest frame. With `MANGROVE_STACKS_FILE` it writes raw addresses, which `image mapped base=` in the log places in the executable. In 240 dumps half a second apart in the cell, the busiest thread is one of the 15 workers of the title's job system, which loop in `+0x221c1f0` and wait in `WaitForSingleObject` for work. It runs the audio engine's jobs. One is the engine's own job from `+0x537f810`, under which the title calls Mangrove's Opus decoder. The others are the sound updates of its buckets, from `+0x5207c00`, under which the splat and its search run. No other worker ran either. The thread that calls `PresentX` is a different one: it waited there for the submit worker, or at the top of its loop for its next frame's work.

So the search costs the audio worker's time, not the frame's. It took 16 % of that thread with 265 ms frames and 13.5 % with frames of about 600 ms (a diagnostics build), while the thread kept 26 % and 10 % of its time idle. Its work follows real time rather than frames. A faster search would not make frames faster: the frame is the submit worker's chain above.

The dumps are biased toward the kernel. In the same run, `sample` found the audio worker in title code 73 % of the time and the dumps 33 %, since a thread is suspended mostly where it enters the kernel. They show which code a thread runs and where it waits, not how long it runs.
