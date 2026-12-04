# Recording a frame and running it again

Mangrove can write down one frame of the D3D12 work its host layer sends
(with the memory that work reads) in a run of a title, and run that frame
again without the title, in seconds, as often as asked: to see what the
frame costs the GPU, and to try changes on it (a shader left out, shaders
translated again, the submissions sent another way). Code:
`crates/mangrove-gpu/src/replay`, after the Windows fork's tool of the same
name (avatarmanz's 7900XTX fork).

## Recording

Off unless `MANGROVE_RECORD` is set: then nothing is hooked, nothing is
read but that variable, once, when the host device is made.

| variable | meaning |
|---|---|
| `MANGROVE_RECORD=<folder>` | on; the capture goes to `<folder>\capture-<n>` (outside any source tree: a capture holds the title's data). The title's shader containers go to `<folder>\containers`, for `--retranslate` |
| `MANGROVE_RECORD_AT=w<n>` | the frame `n` presents after the world's first frame (the first that ran 500 draws on the host), as `MANGROVE_CAPTURE_WORLD` counts them |
| `MANGROVE_RECORD_AT=f<n>` or `<seconds>` | the frame of present `n`, or the first one that many seconds after the host device was made |
| file `<folder>\go` | when it appears, the next frame but three is captured (looked for every 16 presents, whatever else is set) |
| `MANGROVE_RECORD_FRAMES=<n>` | frames to capture (1) |
| `MANGROVE_RECORD_ALWAYS=0` | record lists only from eight frames before the frame asked for, not from the start of the run: for a long session with the recorder waiting for its file, where the work of writing every call down all the time is not wanted. Then a list the title recorded before that and submits in the captured frame is missing (the notes say so) |

With a launcher that takes `VAR=value` arguments, on a Mac (the paths as
the title's process sees them):

    'MANGROVE_RECORD=Z:\Users\me\captures\cell' MANGROVE_RECORD_AT=w70

Pick a frame that is not one of `MANGROVE_CAPTURE_WORLD`'s, nor one of the
two before such a frame: those frames run diagnostics of their own, which
a capture of them would hold.

The calls of every list are written down as the host layer makes them,
from the start of the run (a list is only in a capture if it was recorded
since it was last reset, and a title records lists ahead of the frame that
submits them). The frame asked for is captured, or the first one after it
whose predecessor's lists were all recorded (four frames later at the
most, whatever was recorded): everything sent to the queue between two
presents, the present's own copy to the window included. At the frame's first submission the GPU is
drained and what its memory holds is written out; before every submission
of the frame, what the CPU changed in the memory both sides see is. The
title stands still meanwhile. `frame recorder: the frame is captured` in
the log, and a `frame.bin` whose notes do not say "not whole", mean it is
done; `failed.txt` that it failed. One capture per process.

**Read `notes.txt`** (also in every replay's report): everything that could
not be recorded is listed there, with the capture's numbers: how long the
title stood still, how much was written, what memory it took.

### What it costs

Measured under Wine with D3DMetal 4.0 beta 3 on an M5 Pro, a release
build, a made-up frame (`tests/replay_big.rs`: 1,000 textures of 1.4 MB
and 300 buffers of 1 MB in the GPU's memory, 1 GB of buffers the CPU maps
that views name, a view heap of 2.36 million slots, 20 submissions of
40,000 calls). A title's own numbers are in its capture's notes.

- With the recorder on, a frame took 23.5 ms instead of 18.6 ms: every
  call the host layer makes into a list is written down (some tens of
  bytes, kept until the list is reset). For the whole run it also keeps a
  description of 64 bytes of every view slot of every heap (144 MB for a
  heap of 2.36 million slots), hashes the DXIL of every pipeline made and
  writes it to `shaders.bin`, and writes every shader container of the
  title's to `containers`.
- The captured frame took 0.98 s: the title stood still for 0.5 s in its
  first submission (1.6 GB of the GPU's memory read back and written to
  the disk in 0.3 s, and the 1 GB of memory both sides see) and 0.2 s more
  over the 19 others (20.5 GB of memory both sides see looked at for
  changes, 0.1 s for `frame.bin` 20 times).
- The capture holds nothing of the frame's memory twice. Contents of the
  GPU's memory go through at most three read-back buffers of at most
  256 MB each (765 MB here); of memory both sides see, 8 bytes are kept of
  each 4 KiB page (2 MB for each GB).
- The capture was 2.7 GB: as large as the GPU's memory in use and the
  memory both sides see that is not zero. Loading it and running it three
  times took 1.1 s.

By these rates a title with 8 GB of textures and 6 GB of copies of title
memory that views name would stand still for 4 to 5 s, more than half of
it in the first submission, and leave a capture of 14 GB.

### A title that ends in the middle

`frame.bin` is written anew after the frame's first submission and then
every other second while its submissions go by (its notes say "the frame is
not whole" until the frame's present), and a title that
ends the process itself (`exit`, `abort`, `TerminateProcess`) waits for
the submission being written. So a title whose watchdog ends it after the
long stand-still of the first submission leaves a capture of the
submissions it still made, which replays (without the picture to compare
with); one that is ended from outside during the first submission leaves
none.

## Running it

    mangrove replay <folder> [--loops 5] [--timing detailed] [experiments]

On a Mac: `tools/macos/replay.sh <folder> ...`, which runs it under Wine in
a prefix of its own. `<folder>` is the one given as `MANGROVE_RECORD` (its
last capture) or a capture. Do not run it while a title runs: they share the
GPU, and the numbers are of both.

Each loop puts back what the one before changed, then runs the frame as the
runtime does: one submission after the other, each waited for, and between
them the CPU writes the buffers and views the title's CPU had written by
then. The picture goes to `replay.png` in the capture and is compared with
the one presented.

### What the numbers mean

D3DMetal has no timestamp queries (it takes them and answers zero), so all
times are the wall clock's:

- **A submission's time** is from its `ExecuteCommandLists` to the moment
  its fence is reached and the waiting thread runs again: what the
  runtime's submitting thread waits. It holds D3DMetal's own work on the
  lists, the GPU's work, and the way back of the completion through Wine
  (the report's notes say what a submission that does nothing takes: that
  much of each is not the GPU's).
- **The frame's time** is the sum of its submissions (not the time between
  them, which is the title's CPU in a run and next to nothing here). With
  `--no-waits` or `--one-submit` it is from the first
  `ExecuteCommandLists` to the moment everything has run.
- **`--timing detailed`** runs each loop a second time *in pieces*: every
  run of commands of one kind with one pipeline bound becomes a submission
  of its own (with what was bound before it bound again), sent alone and
  waited for. Two numbers come of it for each kind of command and each
  pipeline. *Sent alone* is the pieces' own time, less a submission's that
  does nothing: more than the work costs inside the frame, since on a GPU
  that renders in tiles a pass cut in pieces loads and stores its targets
  for each piece, and nothing overlaps. *Of the frame's own time* shares
  out what each submission took whole among its pieces by those times: the
  shares add up to the frame. Use them to rank; measure what a pipeline
  costs with `--skip-shader ... --compare`.
- Use the median of several loops; the first is slower (pipelines are
  compiled on first use). The report lists every loop.

Pipelines are named as the runtime logs them (`[mesh 0123456789abcdef,
pixel ...]`: the stages and the first 8 bytes of the BLAKE3 of the title's
containers; our own passes `mangrove: <name>`), with the first 8 bytes of
the BLAKE3 of their DXIL.

### Experiments

| switch | does |
|---|---|
| `--compare` | runs the frame unchanged and with the experiments turn by turn, and prints both and the difference |
| `--skip-shader <text>` | leaves out what runs pipelines with the text in their name or DXIL hash (repeatable) |
| `--skip-copies <text>` | leaves out the copies from or to resources with the text in their name (repeatable): the host layer names its own, `depth twin copies` (the buffers its depth twins' copies go through) and `texture staging chunk` (texture contents the title wrote, on their way to the host's textures) |
| `--texture-flags <rule>` | makes the frame's textures otherwise where the frame allows (repeatable; read when the capture is loaded, so compare against another run): `no-uav` (no unordered access where no view of the frame's writes the texture so), `typed` (a typeless texture made the one format all its views have), `no-castable` (no castable formats where every view has the texture's own format), `list` (the textures of a million texels or more, with their flags, castable formats and the formats their views name) |
| `--pace <ms>` | the GPU stands idle that long after each submission, as it does while a title prepares the next |
| `--no-waits` | all submissions sent at once, one wait at the end; copies on the GPU stand for what the CPU wrote between them |
| `--one-submit` | one `ExecuteCommandLists` for the whole frame |
| `--shaders <folder>` | takes shaders from the folder where it has them: `<hash>.dxil` by the hash the runtime names the title's shader by, or `<hash>@<the pipeline's other hashes>.dxil` for a translation made for one pipeline alone; with `--compare --shaders-b <folder>` a second set, turn by turn with the first |
| `--retranslate <folder>` | only writes that folder: the capture's shaders translated again by this build with the `MANGROVE_*` switches of this run, as the runtime would give them to each pipeline (`--threads <n>` at a time; no GPU is used) |
| `--timing detailed` | times commands (above); `--top <n>` pipelines and pieces are listed |
| `--wait-lists` | each list sent alone and waited for (as `MANGROVE_GPU_TIMING` does in a run): the heaviest lists, with what they do |
| `--leave-out <n>` | after the detailed report, for its `n` costliest pipelines: the frame with and without what runs each, turn by turn. What leaving one out saves is what it costs in the frame. A pass whose results later work reads (arguments for later calls, masks, depth) cannot be measured this way: without it the later work does something else, often much more, and the saving comes out negative. |
| `--skip-clamps` | leaves out the host layer's argument clamps (the passes, what binds them, their barriers); the calls they served read the same arguments, kept from a first run in which every clamp wrote to a place of its own in a buffer of the replayer's. The picture stays the same, so with `--compare` the difference is what the clamps cost. Batches of hoisted clamps (`MANGROVE_BATCH_CLAMPS`) stay: record with `MANGROVE_BATCH_CLAMPS=0` to leave out every clamp |
| `--batch-clamps` | replaces each run of hoisted clamps recorded one by one with batches, as `MANGROVE_BATCH_CLAMPS` records them: one dispatch walking the run's clamps in order, the same results |
| `--hoist-clamps` | moves the host layer's clamps that it recorded in place, just before the indirect draws they serve, to the start of their lists (where nothing before them in the list may write), each writing to a place of its own in a buffer of the replayer's: what the frame would cost had the host layer hoisted them. The picture stays the same |
| `--peek <id>[:<offset>[:<words>]]` | after the run, prints the words of a buffer the CPU maps (by its id in `--listing`) as the last loop left it: indirect arguments, counters (repeatable). What the recorder set before a later submission is what the recorded run had there |
| `--no-buffer-barriers`, `--no-barriers` | leaves out the barriers of buffers, or all. No valid D3D12, and no measure of what barriers cost: D3DMetal runs it, but needs them, and the picture is another |
| `--no-pixels` | every scissor rectangle one texel: draws without their pixels |
| `--binds-only` | nothing that works is sent: what the lists bind, and their barriers |
| `--one-group` | every dispatch is of one thread group: what dispatches cost whatever they compute |
| `--also "<switches>"` | after this run, another of the same capture, loaded once, with these switches (repeatable): `--also "--pace 5" --also "--compare --skip-clamps"` |
| `--names <file>` | names for the title's shaders in the reports: lines `<hash> <name>` |
| `--summary` | only a summary of the capture, read without a GPU, on any host (`cargo run -p mangrove -- replay <folder> --summary`): resources, what each submission does, which pipelines run how often and into what, the host layer's own passes |
| `--no-restore` | leaves what a loop changed, and makes no copies to restore from |
| `--listing 3..7` | only writes the frame's resources and those lists' commands (no GPU needed, any host) |
| `--image <file>` | where the picture goes |
| `--until <list>[:<command>]` | cuts the frame after that list (by its place, as `--listing` numbers them) or that command of it; what follows is left out, and the textures are then taken to the states the whole frame leaves them in, so restoring and reading back work as after a whole frame |
| `--dump <folder>` | after the run, writes the textures the frame wrote (by its targets, clears, copies and the barriers around writes), from `--dump-from <list>[:<command>]` (default: the start) to the cut, each subresource as the host lays it out for a copy (`<id>-<sub>.bin`), with `index.tsv` (id, subresource, format, width, height, depth, row pitch, rows, bytes, name); `--dump-id <id>` adds a resource. With `--also`, one process dumps one cut after the other: two hosts that run the same cuts tell the first pass whose output differs |
| `--poison <id>` | before the submission that holds `--dump-from`'s list (after what the CPU wrote by then), fills buffer `<id>` the CPU maps with the byte `0xA5` (repeatable): what it holds after the cut is then what the work from there wrote, not what the recorded frame had there already (a pass whose results are those of the frame before, or that writes nothing, looks alike otherwise). Dump it with `--dump-id`; with `--also`, each run poisons again |
| `--views-of <id>` | only writes the descriptor slots that name a resource, at the frame's start and as its submissions write them: format, dimension, component mapping and the rest of the description, in words (no GPU needed) |
| `--writes-at <id>:<offset>` | only writes which of the frame's CPU writes (by submission) cover that byte of a resource, and whether the starting contents hold it: whether a value the GPU reads was written by the title's CPU in the frame (no GPU needed) |
| `--contents` | only writes, a line each (tab-separated), where each resource's starting contents lie in `contents.bin` with its description: id, dimension, width, height, depth or slices, levels, format, flags, first subresource, subresources, bytes, offset (`zero` if all zero), name. A texture's subresources are laid out as the recording host's `GetCopyableFootprints` lays them out, so two captures' textures can be hashed and compared level by level (no GPU needed) |

To measure a change of the translator: record once with the build in use
(its containers are kept), then, with the changed build and its switches,

    tools/macos/replay.sh <folder> --retranslate <shaders>
    tools/macos/replay.sh <folder> --compare --shaders <shaders>

To check what one pass writes (two translations of it, or two hosts):
find its list and command with `--listing`, then cut the frame right after
it, fill the buffers it writes with `0xA5` before its submission, and dump
them:

    tools/macos/replay.sh <folder> --listing 30..40
    tools/macos/replay.sh <folder> --until 34:11 --dump-from 34 --poison 812 --dump-id 812 --dump <out>

`<out>/812-0.bin` then holds what list 34 wrote up to command 11, and
`0xA5` where it wrote nothing. Without `--poison` a pass that writes what
the frame before wrote (the capture's start holds that) cannot be told from
one that writes nothing. Run the same cut with `--shaders <other>` into
another folder and compare the files.

### What a replay takes

A capture of a title's frame (20,000 resources, 5.3 GB of textures, 11.5 GB
of buffers the CPU maps, 1,263 pipelines, 4.2 million view slots) loads in
5 to 7 s once D3DMetal has compiled its pipelines (72 s the first time),
and a loop takes about 0.3 s more than the frame itself. Everything the
frame's views name is made again at its full size, as in the title's run:
D3DMetal counted 24 GB of video memory for it, of which the process itself
has 6 GB resident. Between loops the textures and GPU buffers the frame
changes are put back from copies (2 GB here); the buffers the CPU maps are
looked through page by page, and the pages that are not as at the frame's
start are read from the capture again (0.1 s, 141 MB here), so that a loop
starts the same whatever the one before did, experiments included.

All of it is memory the machine cannot page out: 27 GB wired while this
capture replays (26 to 28 GB as the process's footprint). Do not start one
next to a title or a large build on a 48 GB machine.

## Limits

- Not recorded, but named in the notes when the host layer uses them:
  reserved (tiled) resources, bundles, ray tracing, render passes, enhanced
  barriers, predication, stream output, `ClearUnorderedAccessView`, shading
  rate, creation methods other than `CreateCommittedResource`,
  `CreateCommittedResource3`, `CreatePlacedResource` and
  `CreatePlacedResource2`.
- Not kept: contents of multisampled textures, of textures in memory the
  CPU sees, and of texture levels over 256 MB.
- Texture states come from the barriers seen. A resource that overlaps the
  one last used (aliasing) is taken as without contents.
- Addresses in memory are not rewritten: indirect arguments with addresses
  (vertex buffers, root views) are reported, and would be wrong.
  Descriptors and root arguments are rewritten.
- What the CPU changed in memory both sides see is found by looking at it
  before each submission, page by page, of what that submission reads (all
  of a buffer that a view names). Pages the GPU wrote there since are part
  of it: a replay sets them to the recorded run's results before the next
  submission. Where a frame's shaders give out places in a different order
  from run to run, a replay's picture can differ from the recorded one by
  that.
- Buffers the CPU saw (upload memory, the host layer's copies of title
  memory) are all made the way the host layer makes its copies of title
  memory (`Host::shared_buffer`) in a replay.
- D3DMetal keeps the values, not the bits, of textures of the two packed
  float formats (`R11G11B10_FLOAT`: what is not a number is stored in its
  plain form; `R9G9B9E5_SHAREDEXP`: the exponent becomes the smallest that
  holds the values). A capture has what the title's textures hold by
  then, and a replay's hold the same. Every other format tried comes back
  bit for bit (colour, compressed, depth with stencil, levels, layers,
  volumes: `tests/replay.rs`).
- A replay shares D3DMetal's cache of compiled shaders with the title's
  runs (it is kept by the name of the executable): pipelines the title
  compiled load at once, and a replay's new ones are added to it.

Tests: `tools/macos/test-wine.sh -p mangrove-gpu --test replay` (a made-up
frame through the host layer, recorded and replayed in every way: the same
picture, buffers and textures of every format; two of its draws read
arguments the host layer clamps, one in the list before; the frame cut after
its compute pass with the pass's buffer poisoned and dumped, and looked into
with `--contents` and `--writes-at`), `--test replay_big --
--ignored --nocapture` (what a frame of a title's size costs), and the
format's own in the native suite.
