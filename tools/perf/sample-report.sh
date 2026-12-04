#!/bin/sh
# Where the threads of a running game spend their time, from macOS's sampler:
#   sample <pid of mangrove.exe> 15 -file profile.txt
#   tools/perf/sample-report.sh profile.txt [thread name or id ...]
# EXE= names mangrove.exe (default: this checkout's release build).
cd "$(dirname "$0")/../.." || exit 1
EXE="${EXE:-$PWD/target/x86_64-pc-windows-gnullvm/release/mangrove.exe}" \
SYMBOLIZER="${SYMBOLIZER:-$(command -v llvm-symbolizer || echo /opt/homebrew/opt/llvm/bin/llvm-symbolizer)}" \
exec python3 - "$@" <<'MANGROVE_PERF_PY'
"""Per thread of a `sample` call graph: how much of it waits, runs Mangrove's
code, runs other code (the title's, Wine's), or is inside a Wine system call;
then the functions of Mangrove's code it runs most (self time).

What `sample` can and cannot see of a Rosetta process (docs/m5-pro.md):
- frames in mangrove.exe (loaded at its preferred base, 0x140000000) are
  named here with llvm-symbolizer from its line tables;
- translated code has no x86 frame of its own ("Rosetta JIT"): its samples
  belong to the nearest x86 frame above it, the function running;
- the walk stops at Wine's system-call dispatcher (it repeats that frame)
  and above Rust frames, which keep no frame pointers, so callers are not
  known: only self time is.
Reads only the file it is given.
"""
import collections
import os
import re
import subprocess
import sys

path, wanted = sys.argv[1], sys.argv[2:]
EXE, SYMBOLIZER = os.environ["EXE"], os.environ["SYMBOLIZER"]


def ours(addr):
    """Whether `addr` is in mangrove.exe (a range would test None by iterating it)."""
    return addr is not None and 0x140000000 <= addr < 0x150000000

THREAD = re.compile(r"^ {4}(\d+) (Thread_\d+.*)$")


def node(line):
    """A call-graph line as (depth, count, label, address or None), in one
    pass: a regex with lazy groups backtracks for minutes on the lines that
    are thousands of characters deep."""
    body = line.lstrip(" +!:|")
    count, _, rest = body.partition(" ")
    if not count.isdigit():
        return None
    addr = None
    at = rest.rfind("  [0x")
    if at >= 0 and rest.endswith("]"):
        addr = int(rest[at + 5:-1], 16)
        rest = rest[:at]
    return len(line) - len(body), int(count), rest.strip(), addr

WAIT = re.compile(
    r"NtWaitFor|NtDelayExecution|NtRemoveIoCompletion|NtSignalAndWait|NtYieldExecution|__psynch_cvwait|"
    r"__semwait|mach_msg|kevent|__workq_kernreturn|__ulock_wait|os_sync_wait_on_address|semaphore_wait"
)

threads, cur, graph = [], None, False
for line in open(path, errors="replace"):
    line = line.rstrip("\n")
    if line.startswith("Call graph:"):
        graph = True
    elif not graph:
        continue
    elif line.startswith("Total number in stack"):
        break
    elif m := THREAD.match(line):
        cur = (m[2].strip(), int(m[1]), [])
        threads.append(cur)
    elif cur and (n := node(line)):
        cur[2].append(n)

addrs = sorted({a for _, _, nodes in threads for *_, a in nodes if ours(a)})
names = {}
if addrs and os.path.exists(EXE):
    out = subprocess.run(
        [SYMBOLIZER, f"--obj={EXE}", "--functions=short", "--no-inlines"],
        input="\n".join(map(hex, addrs)), capture_output=True, text=True, check=False,
    ).stdout.split("\n\n")
    for a, block in zip(addrs, out):
        fn, _, loc = block.strip().partition("\n")
        loc = re.sub(r":\d+(:\d+)?$", "", re.sub(r"^.*[/\\](crates|apps)[/\\]", r"\1/", loc))
        names[a] = f"{fn}  ({loc})" if "crates/" in loc or "apps/" in loc else fn

for name, total, nodes in threads:
    if wanted and not any(w in name for w in wanted):
        continue
    # Rosetta's exception server waits in the kernel under a frame `sample`
    # cannot name, so it would look fully busy (docs/m5-pro.md).
    if not wanted and "com.apple.rosetta.exceptionserver" in name:
        continue
    child = [0] * len(nodes)
    stack = []
    for i, (depth, count, *_) in enumerate(nodes):
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if stack:
            child[stack[-1][1]] += count
        stack.append((depth, i))
    kinds = collections.Counter()
    by_fn = collections.Counter()
    # Each frame carries what it and the frames above it are: waiting, in a
    # system call, and the nearest frame that is not Rosetta's own.
    stack = []  # (depth, waiting, in a system call, nearest x86 address)
    for i, (depth, count, label, addr) in enumerate(nodes):
        while stack and stack[-1][0] >= depth:
            stack.pop()
        up = stack[-1] if stack else (0, False, False, None)
        near = up[3] if "Rosetta" in label else addr
        stack.append((depth, up[1] or bool(WAIT.search(label)), up[2] or "__wine_syscall_dispatcher" in label, near))
        own = count - child[i]
        if own <= 0:
            continue
        if stack[-1][1]:
            kinds["waiting"] += own
        elif stack[-1][2]:
            kinds["in a Wine system call"] += own
        else:
            at = near
            if ours(at):
                kinds["Mangrove's code"] += own
                by_fn[names.get(at, hex(at))] += own
            else:
                kinds["other code (title, Wine, system)"] += own
    busy = total - kinds["waiting"]
    if not wanted and busy < 0.05 * total:
        continue
    print(f"\n{name}: {total} samples, {100 * busy / total:.0f} % busy")
    for kind, n in kinds.most_common():
        print(f"  {100 * n / total:5.1f} %  {kind}")
    for fn, n in by_fn.most_common(12):
        print(f"      {100 * n / total:5.1f} %  {fn[:140]}")
MANGROVE_PERF_PY
