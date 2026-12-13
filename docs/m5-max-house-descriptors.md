# M5 Max descriptor and submission measurements in Jason’s house

The 128 GB M5 Max ran the Ahmet-based CrossOver player at 853×480 internally and 1280×720 output on November 30 and December 1, 2026. Deya012’s descriptor batching cut the estimated number of registry lock acquisitions by about 83% on the ported draw path. Rendered FPS changed from 7.069 to 7.056. None of the four experiments sustained 10 FPS on repeat. [Ahmet-based control](gdemontalivet's fork/commit/624b000b) · Deya012’s native renderer (Deya012/gta6-native-macos-metal-rust, commit 21da6d537)

Each launch began muted from a private copy of the same house save and warm shader cache. Two matching screenshots opened a 120-second window. With the controller neutral, the player switched settings in 32-present blocks, repeating off/on/on/off in one launch and on/off/off/on in the other. The scorer discarded six transition frames per block and retained adjacent blocks with matching draw counts. The camera stayed steady within each run. Pooled FPS is total retained rendered intervals divided by their elapsed time.

| Experiment | Stock first, off → on FPS | Candidate first, off → on FPS | Retained frames per arm, first / second | Pooled off → on FPS |
|---|---:|---:|---:|---:|
| Batch descriptor lookups under one read lock | 7.173 → 7.181 | 6.967 → 6.936 | 338 / 338 | 7.069 → 7.056 |
| Reuse decoded descriptors across draws on each recording thread | 8.073 → 8.106 | 6.740 → 6.808 | 390 / 312 | 7.421 → 7.473 |
| Skip the depth-twin lookup on ineligible shader textures | 6.921 → 6.990 | 7.434 → 7.485 | 338 / 338 | 7.168 → 7.229 |
| Move submission preparation to the renderer’s worker thread | 10.239 → 10.199 | 6.613 → 6.643 | 468 / 312 | 8.397 → 8.400 |

**Descriptor batching.** Sampling one in 32 eligible table walks gave 74,348 → 12,498 and 73,696 → 12,474 registry lock acquisitions per frame. The CrossOver fixture returned the same results with a slot overwritten and a resource recycled during a draw. The follow-up per-thread cache also passed its recycling tests. In separate two-minute launches against the packaged player, that cache changed FPS by −6.79% in one order and +12.08% in the other. Both fixed-mode pairs passed the camera and draw-count checks.

**Depth textures.** The opt-in Ahmet patch skips a secondary lookup once the full texture is available, no alias replaces it and the resource’s original flags rule out a depth twin. It avoided 36,531,191 of 48,635,091 treatment lookups. Four regressions passed with the shortcut off and on. Matched 1% lows changed from 4.94 to 5.62 FPS in one order and 5.68 to 5.38 in the other. Separate fixed-mode launches reached different house angles and could not establish a packaged-player gain. The upstream renderer already checks whether the twin exists in its transition path. [Tested fork commit and regressions](gdemontalivet's fork/commit/60be3ef1c696d82bde650a795f03570b4ff17ff9) · Upstream transition (`crates/mangrove-gpu/src/host.rs` at 2ccca966d)

**Submission worker.** The fixed packaged player averaged 7.384 FPS with the worker continuously enabled. It handled a median 42 submissions per present and spent 32.15 ms per frame on that thread. The alternating build counted completed submissions and presents by executing thread. Its faster two-minute launch averaged 10.07 FPS, with successive 30-second averages of 11.30, 10.50, 9.77 and 8.70. These measurements cover the stationary house interior. Driving performance remains unmeasured.

## Combined depth lookup and descriptor retirement

The Ahmet player gained **1.54% rendered FPS, from 9.26 to 9.40**, across four launches from the house save. The change skips redundant depth lookups when the original resource flags exclude a depth twin, and puts up to 16 retired descriptor owners on the fence queue under one lock. Each owner keeps the fence value captured when it was replaced. One-in-64 sampling estimated 49,600–57,400 depth lookups and 42,400–53,200 queue locks avoided per treated frame. Thirty Windows/CrossOver regression test executions passed across six switch configurations. [Fork implementation and tests](gdemontalivet's fork/compare/624b000b...9e2e7b6e20dbba93a06d7bbee1646c01787d8879)

| First setting | Matched pairs | Median draws per frame | Stock FPS | Patched FPS | Change |
|---|---:|---:|---:|---:|---:|
| Stock | 20 | 5,767 | 10.75 | 11.05 | +2.83% |
| Patched | 12 | 8,046 | 6.88 | 6.89 | +0.15% |
| Patched, repeat | 22 | 5,805 | 11.59 | 11.99 | +3.46% |
| Stock, repeat | 14 | 5,886 | 7.63 | 7.60 | −0.32% |

These figures exclude each screenshot and its two neighboring intervals on either side from the same positions in both arms. That left 1,606 rendered intervals per setting. The ordinary draw-matched scorer retained 1,768 per setting and measured +1.76%. Resampling 34 complete four-block cycles within their respective launches gave +1.65%, with a conditional 95% interval of +0.10% to +2.96%. Only the third launch held at least 10 FPS in all four mixed-setting half-minute windows. [Per-run timings and capture sensitivity](m5-house-depth-retire.json)

With the same packaged executable and both changes continuously enabled, the 8,042-draw house view averaged **8.68 FPS** with a **6.73 FPS 1% low**. Successive 30-second averages were 8.83, 8.77, 8.67 and 8.47. In the fourth alternating run, the screenshot-excluded treatment 1% low fell to 2.56 FPS versus 5.96 for stock. Two consecutive frames took 584 and 407 ms while the renderer translated shaders and created a pipeline. The logs do not isolate the cause of the stall.

The previous packaged player then averaged 8.13 FPS with a 6.29 FPS 1% low. Its minimum cross-camera correlation with the patched run was 0.741, below the 0.80 threshold, so the two fixed runs cannot give a reliable percentage gain.

A separate fixed-width descriptor scan reduced elapsed time by 22% (clustered changes) and 45% (sparse changes) in a 32 MiB CPU fixture. Across two house launches and 30 matched pairs, its screenshot-excluded results were 8.46 → 8.39 FPS and 8.45 → 8.59 FPS. The pooled result was 8.46 → 8.49 FPS (+0.39%). Its complete-cycle resampling interval included zero (−0.63% to +1.31%). The packaged player keeps the previous scan.
