# Tools for studying and adjusting a title in memory

Everything here is generic: it reads or changes the title the user runs, from
files the user names at run time. No title bytes, addresses, dumps or patch
files belong in this repository. Every switch is off by default.

## Where the title blocks: `MANGROVE_WAIT_SITES`

The title's waits go straight to the host (`kernel32` and the `synch` API
sets are passed through), so by default nothing sees them.

- `MANGROVE_WAIT_SITES=1` binds the blocking calls (`WaitForSingleObject(Ex)`,
  `WaitForMultipleObjects(Ex)`, `SignalObjectAndWait`, `Sleep(Ex)`,
  `WaitOnAddress`, `SleepConditionVariableCS/SRW`, `EnterCriticalSection`,
  `AcquireSRWLockExclusive/Shared`). Each calls the host's function and times
  it; a wait of at least 1 ms (`MANGROVE_WAIT_SITES_MIN_US`) is noted with the
  title code that called it, the kind of object, the thread's name and the
  time. Off, nothing is bound and there is no cost.
- `MANGROVE_WAIT_SITES=spin` adds a sampler: ten times a second every title
  thread is stopped just long enough to read its instruction pointer, and a
  thread that stayed in one 256-byte stretch of title code for most of a second
  is noted as `spin` (a short hot loop that does real work looks the same; the
  function tells which). It stops threads, so use it for a dedicated run.
- Set `MANGROVE_THREAD_NAMES=1` as well: the title's threads get names that are
  the same in every run (`title-<start address>`).
- A wait for an event our D3D12 sets when a fence completes is `fence-event`;
  any other event is `title-event`. Calls the title makes to `ntdll`'s `Nt*`
  functions directly are not seen.

Once a second the log has one `wait-sites` summary and the top 16
`wait-site` rows, as `key=value` words (see `crates/mangrove-hle/src/wait_sites.rs`
for the exact format).

### Naming the functions: `tools/title/wait-sites`

```
cargo run -p mangrove-wait-sites --release -- --log <run log> --exe <the title's exe> [--top 20]
```

For each of the longest sites it prints the thread(s), the function holding the
address (from the image's `.pdata`, cold parts joined to their function), the
functions that call that function with a direct `call`/`jmp` (calls through a
pointer cannot be found), and the functions the run's own stack walk saw above
it. The exe is only read.

## Changing the title in memory: `MANGROVE_TITLE_PATCHES`

`MANGROVE_TITLE_PATCHES=<file>` reads a TOML file the user keeps outside this
repository (it describes one build of one title) and applies its changes to the
title's code after the image is mapped and before its entry point runs.
`MANGROVE_TITLE_PATCHES=<file>;check` verifies every entry and logs what it
would write, and writes nothing. Off unless set. Each entry is logged as
`title patch    applied|check ok|refused <name> at +0x<rva>: ...`.

```toml
[[patch]]
name = "free text for the log"
function = 0x1234          # RVA of the function; it must start an entry of .pdata
offset = 0x56              # bytes into the function (default 0)
expect = "ff 15 aa bb cc dd"   # the bytes there; anything else is refused
action = "skip-wait"
```

Actions:

| action | what it does |
|---|---|
| `skip-wait` | The `expect` bytes (a call to a wait, with what the title needs gone along with it) become `xor eax, eax` (or `mov eax, <result>` with `result = n`, 5+ bytes) and NOPs: for a wait whose condition is already met. |
| `sleep-to-event` | A `call Sleep` (`ff 15 rel32` through the import table, or `e8 rel32`) becomes a call to a function of ours that returns when one of our fences reached a new value, or when the `Sleep`'s time is up. The title's loop tests its condition again as before. Needs our D3D12 (`MangroveFenceEpoch`) or the `mangrove-gpu` fences. |
| `immediate` | A constant in the `expect` bytes changes: `imm_offset`, `imm_width` (1, 2, 4, 8) and `value`; for example a count of frames in flight. |
| `bytes` | `replace` (hex, as long as `expect`) is written. |

Before anything is written each entry is checked: the bytes must be the
expected ones, the function must start an entry of the image's exception table,
the window must lie inside the function, and no two windows overlap. A refused
entry is logged with the bytes found and left alone; the rest apply. A file
that does not read is told and nothing is applied.

Find the function and the window with the wait-sites tool above (it prints a
site's function start); read the bytes from your own copy of the title.

## Placement of the title's threads: `MANGROVE_THREAD_QOS`

`MANGROVE_THREAD_QOS=<role=class,...>` (off by default) sets the class of the
title's render and submit threads by role, the first time a thread enters our
code. Wine owns each thread's Mach policies, so the class names stand for the
Windows priority Wine maps (`user-interactive` = TIME_CRITICAL, `user-initiated`
= HIGHEST, `default` = NORMAL, `utility` = BELOW_NORMAL, `background` =
LOWEST). Roles are those of `MANGROVE_TITLE_PRIORITY_ROLES`: `main`, `present`,
`other`; a single thread is `@<start>` or `title-<start>` as the thread census
(`MANGROVE_THREAD_CENSUS=1`, `MANGROVE_THREAD_NAMES=1`) shows it, and beats its
role; `keep` leaves it alone. Not limited by the budget of raised threads and
wins over `MANGROVE_TITLE_PRIORITY` for a thread it names, so change one role at
a time and measure. Each thread set is logged once
(`MANGROVE_THREAD_QOS: title thread ... set to ...`).

```
MANGROVE_THREAD_QOS=present=user-interactive,other=user-initiated,@7ff61234=keep
```
