# G3: render passes on the tile GPU

Switches (all off by default; every picture bit-exact):

- `MANGROVE_G3_COUNT=1`: the per-frame attachments line gains, per frame: render passes by
  the cause of their end (`barrier`, `compute`, `copy`, `next pass`, `next clear`,
  `clear done`, `our kernel`, `submit`, `external`, `other`), passes opened again by the
  cause that ended the pass before, kept clears made passes by the cause that settled them,
  kept clears found dead, next passes on a subset of the targets of the one before, and the
  passes loading or storing 8 MB or more (with the MB). The line also has the existing
  loaded/stored/unneeded-store/memoryless figures (attachments x load/store action, in MB if
  whole). It changes no pass.
- `MANGROVE_PASS_MERGE=check|1`: `1` = `GROUPS_AHEAD=1` and `DISPATCHES_AHEAD=3`.
  An open render pass already stays open across D3D12 barriers (a barrier is a memory
  barrier inside it; `Batch::order_barrier`), so what ends passes is another encoder kind,
  other targets, clears and our kernels; the two switches move the compute out of the pass.
- `MANGROVE_PASS_ACTIONS=check|1`: `1` = `DISCARD_STORES`, `DISCARDS`, `MEMORYLESS`,
  `MEMPROOF=1` (stores still need `LEAN=2` and `GPU_DEBUG=0`), plus: a clear of one target
  that the submission's lists replace before anything could read it (a clear of all of it,
  a discard) is dropped: no pass, no load action (`actions::clear_is_dead`).

Not built: a dont-care load for a pass whose first draw covers the whole target. It needs a
proof that the vertex shader's triangle covers the viewport and scissor, and blend off, full
write mask, no discard/alpha test, no depth/stencil test: either a small DXBC evaluator for
SV_VertexID-only vertex shaders or a one-time coverage render. Read the load MB of
passes that load 8 MB or more in the game run first.

## Known fault found while testing (not from G3)

`MANGROVE_D3D12_MEMORYLESS=1` together with `MANGROVE_D3D12_CLEARS_AHEAD=1` and
`MANGROVE_D3D12_LEAN=2` leaves wrong pixels in `tests/rects.rs`
`rectangles_of_indirect_draws_read_records_copied_in_between_them` (first pixels (0,0), (16,0)
... read 0 for 1 or 2). `DISCARD_STORES`, `DISCARDS`, `CLEARS_AHEAD` each pass with it; `MEMORYLESS`
(with or without `MEMPROOF=1`) fails; `MEMORYLESS` without `CLEARS_AHEAD` passes.
Logs: `mangrove-notes/scratch/g3/iso-ml*.log`. `PASS_ACTIONS=1` therefore leaves memoryless
off while `CLEARS_AHEAD` is on.
