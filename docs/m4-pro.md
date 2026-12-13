# Grand Theft Auto VI on a 24 GB M4 Pro, 3 December 2026

A night of benchmark rounds on an M4 Pro with 24 GB: D3DMetal against Mangrove's own D3D12 on Metal, and which switches beyond `MANGROVE_SET=24gb` make a frame faster. Every run is in [`tools/perf/results/m4pro-world-20261203.json`](../tools/perf/results/m4pro-world-20261203.json), with its switches, its bench report and the medians of its settled frame-rate lines.

The Mac: a MacBook Pro (Mac16,8) with an M4 Pro (14 CPU cores) and 24 GB, on macOS 27.2.1 (26B131), with the CrossOver Wine that `setup.sh` builds and D3DMetal 4.0 beta 3. Rounds 1 to 7 ran on main `3e9ce50`, round 8 on `6e5ea76`, release builds.

Where it ended up: standing still in the prologue cell, a median of **155 ms a frame (6.4 fps)** on the Metal route (`MANGROVE_HOST=metal`) with the five lines below added to the 24gb set, against **225 ms (4.4 fps)** with the 24gb set on D3DMetal. With the same lines, D3DMetal took **162 ms (6.2 fps)**.

## How the runs were measured

Every run was a full start through `tools/macos/bench-ab.sh`, unattended:

- **The base switches:** `MANGROVE_SET=24gb MANGROVE_UPSCALER=6 MANGROVE_STEP_OVER=pool MANGROVE_SKIP_BINK=1 MANGROVE_TIME_STEP_MAX=0.25 MANGROVE_MAPDATA_BUDGET=40` and `--console series-s`. These are the switches this Mac plays with.
- **Input:** `MANGROVE_KEYS='2-150/1:Enter'` passes the title screen and menus, and `tools/macos/bench/stand-still.json` keeps the character still where the save loads (the prison cell).
- **Measuring:** `MANGROVE_BENCH_WARMUP=900` and 180 measured frames. With 900, every run measured the settled cell at 4,400 to 4,500 draws a frame, after the opening cutscene; a 100-frame warm-up measured the cutscene (2,800 draws on average).
- **Rounds:** each round is a warm-up run, then three runs a side, alternated (A B A B A B). The three medians of a side were within 1 to 3 % of each other in every round, so a change of 3 % shows.
- **Time:** a run took about 4.5 minutes; a round about 30. The shader caches were warm. `pmset -g therm`, checked midway through the night, had recorded no thermal or performance warning.

## Results

Bench medians (`frame_ms.median`) of the three runs a side; "Of it" are the medians of the settled frame-rate lines, the same for each run of a side within a few ms.

| Round | A | B | A (ms) | B (ms) | Change | Of it, A → B |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | D3DMetal | `MANGROVE_HOST=metal` | 220.6, 227.9, 226.0 | 178.3, 175.4, 176.4 | **−22 %** | preparing 62 → 54 ms, GPU 88 → 80 ms, copy-back 23 → 25 ms |
| 2 | Metal route | `MANGROVE_ASYNC_PRESENT=1 MANGROVE_DEFER_RECORD=1` | 176.4, 177.6, 178.2 | 181.5, 180.6, 179.2 | +2 % | preparing 54 → 68 ms |
| 3 | Metal route | `MANGROVE_GPU_WRITES_GUARDED=1` | 176.8, 179.9, 180.4 | 178.7, 180.3, 178.9 | none | |
| 4 | Metal route | the m5pro set's six lines (below) | 177.0, 179.7, 179.1 | 156.3, 157.1, 155.4 | **−13 %** | preparing 56 → 43 ms; GPU and draws the same |
| 5 | Metal route | the same, again | 177.0, 178.1, 176.9 | 154.8, 155.2, 156.4 | **−12 %** | preparing 55 → 43 ms |
| 6 | D3DMetal | the m5pro set's six lines | 223.5, 226.0, 224.5 | 162.1, 161.7, 163.8 | **−28 %** | preparing 61 → 48 ms, GPU 89 → 83 ms |
| 7 | Metal route with the six lines | without `MANGROVE_HEAP_WALK_CACHE` | 155.5, 154.2, 151.1 | 159.3, 161.9, 162.6 | +5 % | preparing 42 → 48 ms |

The m5pro set's six lines are `MANGROVE_PLACED_AT_ONCE=keep MANGROVE_HEAP_WALK_CACHE=1 MANGROVE_SLOT_STRIPES=1 MANGROVE_SLOT_GROUP=1 MANGROVE_LIST_FAST=1 MANGROVE_TABLE_MEMO=1`. `keep` is already the default, so five of them are new to the 24gb set.

No run had a black or zero-draw frame or lost its device.

- **The Metal route is 22 % faster here.** It cuts both sides of the frame, CPU preparation by 8 ms and GPU work by 8 ms, and the time between them: on D3DMetal the frame took 225 ms against 173 ms of preparing, GPU and copy-back summed, on the Metal route 176 against 159. It also used less GPU memory (5.6 to 6.0 GB at peak against 6.3 to 6.7 GB).
- **The m5pro set's lines help every 24 GB Mac's route.** They cut preparing by about 13 ms a frame on both routes, and on D3DMetal the GPU's part too. With them, D3DMetal (162 ms) is within 5 % of the Metal route (155 ms). They took about 300 to 500 MB more RAM at peak (working set 4.6 to 5.1 GB without, 5.3 to 5.5 GB with), and the same GPU memory, which a 24 GB Mac has to spare.
- **`MANGROVE_HEAP_WALK_CACHE` is part of the gain here.** Without it, preparing rose from 42 to 48 ms and the frame from 154 to 162 ms. On a 64 GB M5 Pro, #753 measured it with `MANGROVE_STALE_LEFT=1` as slower; this round left `STALE_LEFT` off, as the sets do.
- **`MANGROVE_ASYNC_PRESENT=1 MANGROVE_DEFER_RECORD=1`** made the frame 2 % slower here, the same way in all three pairs: preparing grew from 54 to 68 ms a frame. The M5 Max gain they were measured with (#923, #924) does not carry over to this Mac with this set.
- **`MANGROVE_GPU_WRITES_GUARDED=1`** changed nothing measurable here, against the 381 → 219 ms #921 measured on an M5 Max.

## On main `6e5ea76`

Main moved on by two merge batches during the night, so round 8 repeated round 4 on `6e5ea76`, with only the five lines new to the 24gb set (`MANGROVE_PLACED_AT_ONCE=keep` is the default there):

| Round | A | B | A (ms) | B (ms) | Change | Of it, A → B |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | Metal route | `MANGROVE_HEAP_WALK_CACHE=1 MANGROVE_SLOT_STRIPES=1 MANGROVE_SLOT_GROUP=1 MANGROVE_LIST_FAST=1 MANGROVE_TABLE_MEMO=1` | 182.8, 179.1, 178.7 | 153.6, 154.4, 155.6 | **−14 %** | preparing 55 → 42 ms; GPU 80 → 78 ms; 95th percentile 197 → 170 ms |

So `tools/macos/sets/24gb.txt` now has these five lines.

## Where a frame goes

On the Metal route with the five lines (round 8, B), a settled frame of 154 ms has about 42 ms of preparing (of it, refreshing host copies of title memory 31 ms and uploading textures 8 to 14 ms, partly in parallel), 78 ms on the GPU and 26 ms of copy-back. Summed, that is 146 ms, so preparing, the GPU's work and copy-back still run one after another, as on the M5 Air ([m5-air.md](m5-air.md)). The GPU's part is now half the frame, so overlapping preparation with it, or not copying title memory at all, would gain most from here.
