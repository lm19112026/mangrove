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
