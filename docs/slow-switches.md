# Why `CLEARS_AHEAD` and `COPY_ENCODERS=merge` measure slower (P-B1/P-B2)

Interpretation draft of the 8 Dec A/B (branch `night/slowswitch`), written before the
fix is measured. The measurement method and the numbers are in the
measurement script and its log (kept outside the repo); this file keeps the
reading and the fix plan in the repo.

## 1. What was compared

One switch at a time on the n7 base env (60 s of world, windowed, stand-still
replay, hang-fix build): base (twice, for drift), `GROUPS_AHEAD`, `CLEARS_AHEAD`,
`COPY_ENCODERS=merge`, `NAMED_BARRIERS+INDIRECT_SCOPE`, `DISCARDS`, `ICB`,
`DISPATCHES_AHEAD=3`, shader opt, memoryless, title priority. Logs
`m5max-20261130-n7-*/run.log`.

Two readings of the same logs:

- **Whole-file ms-world**: 1000·Σt/Σp over the per-second "N presents in T s"
  lines. Noise ~3 ms.
- **Regime split**: the same, over per-second lines split at the draws median
  (heavy ~3000 draws/s, light ~1450 draws/s). This is the valid comparison: the
  whole-file medians are polluted by the frame-range mismatch (base reached frames
  1065–1766, clears 866–1707) and the tail frames have selection bias.

| run | whole-file ms | heavy scene | light scene |
|---|---|---|---|
| base / base2 | 109.5 / 106.6 | 135.9 | 92.3 |
| **clears** | **115.2** | 137.8 | **100.6 (+8.3)** |
| **copies (merge)** | **114.4** | 138.7 | **98.8 (+6.5)** |
| groups | 105.9 | 126.7 | 91.1 |
| discards | 104.3 | 124.8 | 90.1 |
| dahead | 104.0 | 128.6 | 87.7 |
| icb | 104.4 | 127.2 | 88.5 |

The fast four win mainly in the heavy scene (−7 to −11 ms) and are neutral or
better in the light one. The slow two lose in the light scene (+6.5 to +8.3 ms)
and are at or past noise in the heavy one. The "6–7 ms slower" whole-file number
is the light-scene loss diluted by the heavy frames.

## 2. What differs between the runs

Light scene (the per-frame counter line, base vs the slow switch):

- Only the two present-path waits regress: asking for a drawable
  0.75 → 4.10 (clears) / 4.90 (copies) ms, and waiting for the encoder lock
  1.15 → 4.60 / 5.50 ms. Those two carry the whole regression (for copies even
  more than it: the other fields are slightly better there).
- Equal or better: ECL time, GPU busy, command-buffer end to end, zeroing, the
  second queue's stats, the Metal 4 runs.
- Heavy scene: copies' drawable wait is 12.1 vs 1.4 ms, but the frame is equal —
  hidden behind the GPU wall.

Counter deltas (per frame):

- clears: the folding works (clear-only passes 36.8 → 29.0, 10 clears folded),
  but barriers 1649 → 1757, geometry-group kernel runs 61.8 → 68.0, passes
  reopened 70.7 → 76.3.
- copies: blit encoders 250 → 120, blits kept open 270, compute after blit 46.8,
  fence waits 643 → 444.
- groups (the win): render encoders 192 → 129.

Timeline and shape:

- Flights: 5 per frame, ~205 segments, land wait ~24 ms in every run. Tail p50
  (the last flight's send): base 78.6, clears 78.5, copies 76.3, fast switches
  73.5–74.3 — the fast switches send the last flight ~4.5 ms earlier, and that is
  their win. Clears and copies do not touch the tail.
- Period series (the interval between consecutive presents' GPU ends, the light
  phase): every run oscillates (base: 76–360 ms); copies has more slow frames
  (291 of 708 above 120 ms, base 205 of 701).
- Ruled out as the cause: pump time (p50 ~12 ms in every run), the last command
  buffer's completion (end − committed p50 3.2 ms in every run), the fastest
  frames (present min-gap p10 77–83 ms in every run). Clears and copies slow the
  typical frames and spread the distribution; they move neither the floor nor the
  tail.

## 3. Reading

1. **Heavy scene = GPU bound.** Only the switches that remove GPU-side
   encoders and passes win (groups: render encoders 192 → 129). Host-side
   differences hide behind the wall.
2. **Light scene = host and cadence bound.** The GPU idles waiting for the next
   submission (33–55 ms), there are no fence waits, and the present-path waits
   and the pacer show up directly in the frame time.
3. **The pacer is an amplifier (confirmed in code).** `MANGROVE_PRESENT_PACING=gpu`
   leaves a present whose drawable waited more than 2 ms out of the cadence and
   resets the period to `None` until two more consecutive presents complete
   (`pacing.rs`, `GpuCadence::record`). Clears and copies push the drawable wait
   past that threshold (4.1/4.9 ms against 0.75), so the cadence keeps dropping
   out and rebuilding from single samples: the period never settles, and the
   frame-time distribution widens (the slow-frame counts above). The fast
   switches lower the GPU pressure instead (discards: drawable wait 0.10 ms), so
   they exclude less and stay tight. The drawable wait is both a symptom and the
   amplifier's fuel.
4. **Why clears and copies push the present path** (both host-side, both in the
   light scene's critical path; which half dominates is not yet confirmed):
   - clears: a kept clear makes every dispatch and copy after it leave the
     Metal 4 fast path (`compute_for_dispatch` and `copy` require
     `pending_clears.is_empty()`) and settle first (`settle_clears` →
     `flush_clears` makes the kept clear a pass of its own, with the barriers
     around it): the +108 barriers, +6.2 kernel runs, +5.6 reopens above. The
     extra encoder boundaries delay the frame's last submission; the present's
     command buffer waits for that fence, so the drawable is released later and
     `nextDrawable` waits.
   - copies: a merged blit encoder stays open across barriers (270 kept per
     frame; on a conflict a full barrier with the encoder open), so the frame's
     work ends later on the GPU — the same chain to the drawable — and the
     longer encoding spans make the present wait longer for the encoder lock.

## 4. Fix plan (everything off by default, with a check mode)

- **F1 — hold the period across a dropped present** (`MANGROVE_PACING_HOLD`,
  shipped with this branch): a present that waited for its drawable keeps its
  GPU end as the cadence's last present without feeding the EMA, so the period
  survives the exclusion instead of resetting. `check` counts the presents whose
  hold would fire. This removes the amplifier for both slow switches at once;
  the fast switches are untouched (they exclude little anyway).
- **F2 — Metal 4 runs with kept clears** (next, if F1 is not enough): let the
  Metal 4 run serve a dispatch or copy while clears are kept, when the work's
  reads exclude the cleared textures (today any pending clear leaves the fast
  path). Needs the read set at the dispatch/copy site; counted in `check` mode
  first.
- **F3 — close a kept blit before the frame's end** (next): a kept blit encoder
  should not span the frame's last work (or a barrier it would have to
  full-barrier across), so the present's fence does not wait on it. A/B against
  `COPY_ENCODERS=merge` as it is, and against `regions`.
- **Hardening**: per-switch GPU bit-exact image tests (clear-only pass + draw
  pass; draw pass + geometry-group kernel + draw pass on the same targets; the
  game's copy pattern). `rects.rs`' pass-count test already hashes the pixels
  for `GROUPS_AHEAD`/`CLEARS_AHEAD`, `exact.rs` covers `CLEARS_AHEAD=2`,
  `DISCARDS` and `DISPATCHES_AHEAD`, `order.rs` covers `COPY_ENCODERS=regions`;
  the merge variant's bit-exact compare and the counters line are added here.
- **Counters**: the "render passes per frame" line gains the copies' join count
  (copies that joined an open blit encoder) with the `COPY_ENCODERS` value, so a
  run shows how many passes and encoders each switch removed.

### Switches shipped for F2 and F3 (off by default)

- `MANGROVE_D3D12_CLEARS_RUNS=check|1` (F2, copies): a copy whose read and write
  spans name Metal objects and none of the textures with a kept clear leaves the
  clears kept and may fly on a Metal 4 run (`MANGROVE_METAL4=1`). `check` counts
  (`ClearsKeptByCopy`) and settles as before. Dispatches (`ClearsKeptByDispatch`)
  keep the clears when no root view names a texture we hold and no bound heap
  slot is a cleared texture (every slot of every bound heap counts as reached,
  whether a table names it or not; a root view that is no buffer of ours may
  reach anything, so it settles). Only clears kept by `CLEARS_AHEAD` exist to
  be kept: with it off the switch has nothing to act on.
- `MANGROVE_D3D12_BLIT_CLOSE=check|1` with `MANGROVE_D3D12_BLIT_KEEP_MAX=N`
  (F3, default 32): a merged blit encoder kept across more than N barriers ends
  at the next one, and a merged blit encoder still open at the end of a
  command list ends there (`Batch::list_end`, `BlitsClosedAtList`), so the
  frame's last lists do not wait on an encoder spanning the frame. `check`
  counts and keeps.
- Tests: `exact.rs` `a_buffer_copy_between_a_clear_and_its_readback_leaves_both_exact`
  and the two dispatch tests (`a_dispatch_beside_a_kept_clear_leaves_both_exact`,
  `a_dispatch_that_reads_a_kept_clear_sees_it`), plus the existing clear tests in
  `exact.rs`, `rects.rs`, `copies.rs` and `order.rs`, run with the switches on
  (with `CLEARS_AHEAD=1|2`, `METAL4=1`, `COPY_ENCODERS=merge`).

## 5. Acceptance for the next measurement

A/B on the n7 base env with `MANGROVE_PACING_HOLD=check` (count) and `=1`
(effect), each on top of base, clears and copies. Accept: clears' and copies'
light-scene ms within ~3 ms of base, the drawable and encoder-lock waits down,
the slow-frame count down; the heavy scene unchanged; the fast switches
unchanged.
## 6. Pacing: why `MANGROVE_PACING_HOLD` latches, and `MANGROVE_PACING_FREE`

`MANGROVE_PRESENT_PACING=gpu` asks Metal to show each drawable no sooner than
the period after the one before, the period being the spacing of the GPU ends
of consecutive presents. Under that pacer the GPU ends are no sample of the
title's frame time: a frame's present blit starts after its drawable, and the
drawable comes when the display released an older one, `period` apart. A
period above the real frame time therefore feeds on itself (frames take the
period, the samples say so), and with frame times that vary the EMA of
`max(frame, period)` also drifts up. The plain pacer escapes because a
present whose drawable came late drops the period (no pacing, the queue
drains, the next samples are natural again). `MANGROVE_PACING_HOLD=1` removes
that escape: in the 8 Dec run (`n14-c-pacing`) 87% of the gameplay presents
were late, the period sat at 147..179 ms (mean 151) against 103..112 ms
without it, the title thread waited 59 ms/frame for drawables and the GPU
idled: 134 ms/frame against 101..107. `pacing.rs`'s
`the_hold_latches_and_the_free_period_does_not` simulates it (a period seeded
by a loading hitch, frames of 70..150 ms: hold settles at 151 ms mean frame
time, plain and free at the title's own 112 ms).

`MANGROVE_PACING_FREE=1` (off by default; `check` keeps and counts it) takes
the period from the title thread's own presents (entry to entry less the time
it sat asking for a drawable), asks for at most 90% of it, halves that share
at every late drawable and lets it creep back 0.02 a clean present; below 20%
it asks for nothing. The per-frame line counts the pacer's cost either way:
"pacer cost (modelled)": ready frames held and for how long (from the GPU ends
and the asks; display sync is not modelled), the drawable wait right after a
paced present, periods dropped, and the pacer's own CPU.

`MANGROVE_FRAME_STATS` (on; `0` turns it off): the per-frame line ends with the
second's least, median, 95th percentile and longest frame, the frames over 2x
the median and a cause for each (shader translation and pipelines, synchronous
work, drawable and encoder-lock waits of the present, CPU drains, DirectStorage
waits and flight landings noted through `MangroveFrameNote`, the present's wait
for the frame's GPU work, pacer rebuilds, else "other").
