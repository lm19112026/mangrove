//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands. With
//! `MANGROVE_APU_THREAD=1` a thread of each connection decodes instead, as the
//! console's decoder is hardware beside the CPU: the title polls or waits on
//! the connection's event for the results, in the same order.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    per_stream: u32,
    shared: Arc<Shared>,
    /// `MANGROVE_APU_THREAD=1`: the connection's thread, which runs the
    /// commands; `None`: each runs in the call that queues it.
    worker: Option<JoinHandle<()>>,
}

/// What the title's calls and the connection's thread share.
struct Shared {
    state: Mutex<State>,
    /// The streams' decoders and the decode buffer, used by whoever runs
    /// the commands (the calls, or the connection's thread).
    decoders: Mutex<Decoders>,
    /// Told when a command is queued or the connection goes.
    queued: Condvar,
    /// Told when the thread has run all it was given (tests wait on it).
    idle: Condvar,
    /// The connection's event, as an address (a handle is not `Send`).
    event: usize,
    options: u32,
    /// The priority of the title thread that queued the first command
    /// (`i32::MIN` until then): the connection's thread takes it, so that
    /// the decoding is not behind threads the title's audio is ahead of.
    priority: std::sync::atomic::AtomicI32,
}

struct Decoders {
    streams: Vec<Option<OpusDecoder>>,
    /// Process commands share one decode buffer.
    pcm: Vec<f32>,
}

struct State {
    /// Results not yet dequeued (run or not), per stream.
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
    /// With the connection's thread: commands queued and not yet run,
    /// oldest first, whether it runs one, and whether it is to stop.
    commands_left: VecDeque<Command>,
    running: bool,
    closing: bool,
}

/// A command as the title queued it, copied out of its memory at the call.
#[derive(Clone, Copy)]
enum Command {
    Activate(CommandId, u32),
    Deactivate(CommandId),
    Reset(CommandId),
    Notify(CommandId),
    Process(Process),
}

// SAFETY: the raw pointers are title addresses that stay the title's until
// the command's result is dequeued, as on the console.
unsafe impl Send for Command {}

fn lock(s: &Shared) -> std::sync::MutexGuard<'_, State> {
    s.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// `MANGROVE_APU_THREAD=1` (off by default): each connection decodes on a
/// thread of its own, as the console's decoder is hardware beside the CPU,
/// instead of in the title's `XApuEnqueueCommand`. Results keep the order
/// of commands; the title polls (`PENDING_RESULTS`) or waits on the
/// connection's event for them, as it does on the console.
fn apu_thread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_APU_THREAD").is_ok_and(|v| v.trim() == "1"))
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    connect(input, output, handle, apu_thread())
}

fn connect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    threaded: bool,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        threaded,
        "audio decoder connected"
    );
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
            commands_left: VecDeque::new(),
            running: false,
            closing: false,
        }),
        decoders: Mutex::new(Decoders {
            streams: (0..streams).map(|_| None).collect(),
            pcm: Vec::new(),
        }),
        queued: Condvar::new(),
        idle: Condvar::new(),
        event: event as usize,
        options: input.options,
        priority: std::sync::atomic::AtomicI32::new(i32::MIN),
    });
    let worker = if threaded {
        let for_thread = Arc::clone(&shared);
        let spawned = std::thread::Builder::new()
            .name("mangrove-apu".into())
            .spawn(move || serve(&for_thread));
        let Ok(worker) = spawned else {
            if !event.is_null() {
                // SAFETY: made above.
                unsafe { CloseHandle(event) };
            }
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        };
        Some(worker)
    } else {
        None
    };
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        per_stream: input.commands_per_stream,
        shared,
        worker,
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let mut connection = unsafe { Box::from_raw(handle) };
    // The thread stops after the command it runs, if any, before the memory
    // and the event go.
    if let Some(worker) = connection.worker.take() {
        lock(&connection.shared).closing = true;
        connection.shared.queued.notify_all();
        let _ = worker.join();
    }
    if !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let shared = &connection.shared;
    let mut state = lock(shared);
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let queued = match id.kind {
        // SAFETY: an activate command is this struct.
        ACTIVATE => Command::Activate(
            id,
            unsafe { command.cast::<Activate>().read_unaligned() }.channels,
        ),
        DEACTIVATE => Command::Deactivate(id),
        RESET => Command::Reset(id),
        NOTIFY => Command::Notify(id),
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return INVALID_COMMAND,
    };
    if connection.worker.is_none() {
        let result = run(shared, queued);
        state.results.push_back(result);
    } else {
        state.commands_left.push_back(queued);
    }
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.commands) };
    }
    if connection.worker.is_some() {
        drop(state);
        if shared.priority.load(std::sync::atomic::Ordering::Relaxed) == i32::MIN {
            // SAFETY: the calling thread's own priority.
            let priority = unsafe {
                windows_sys::Win32::System::Threading::GetThreadPriority(
                    windows_sys::Win32::System::Threading::GetCurrentThread(),
                )
            };
            shared
                .priority
                .store(priority, std::sync::atomic::Ordering::Relaxed);
        }
        shared.queued.notify_one();
    } else if id.options & SIGNAL != 0 && !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { SetEvent(connection.event) };
    }
    S_OK
}

/// The connection's thread: runs the commands queued, in order, until the
/// connection goes.
fn serve(shared: &Shared) {
    let mut taken = i32::MIN;
    let mut state = lock(shared);
    loop {
        let priority = shared.priority.load(std::sync::atomic::Ordering::Relaxed);
        if priority != taken && priority != i32::MIN && priority != 0x7fff_ffff {
            taken = priority;
            // SAFETY: this thread's own priority, one the title's thread has.
            unsafe {
                windows_sys::Win32::System::Threading::SetThreadPriority(
                    windows_sys::Win32::System::Threading::GetCurrentThread(),
                    priority,
                )
            };
        }
        if state.closing {
            return;
        }
        let Some(command) = state.commands_left.pop_front() else {
            shared.idle.notify_all();
            state = shared.queued.wait(state).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        state.running = true;
        drop(state);
        let result = run(shared, command);
        state = lock(shared);
        state.running = false;
        state.results.push_back(result);
        if result.id.options & SIGNAL != 0 && shared.event != 0 {
            // SAFETY: the connection's event, open until the connection
            // goes, which waits for this thread first.
            unsafe { SetEvent(shared.event as HANDLE) };
        }
    }
}

/// Runs one command on the connection's decoders; its result.
fn run(shared: &Shared, command: Command) -> ApuResult {
    let id = match command {
        Command::Activate(id, _)
        | Command::Deactivate(id)
        | Command::Reset(id)
        | Command::Notify(id) => id,
        Command::Process(p) => p.id,
    };
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let stream = id.stream as usize;
    let mut decoders = shared.decoders.lock().unwrap_or_else(|e| e.into_inner());
    let Decoders { streams, pcm } = &mut *decoders;
    let decoder = &mut streams[stream];
    match command {
        Command::Activate(_, channels) => {
            tracing::debug!(stream, channels, "Opus stream activated");
            result.error = if decoder.is_some() {
                ALREADY_ACTIVE
            } else if !(1..=2).contains(&channels) {
                E_INVALIDARG
            } else {
                match OpusDecoder::new(48_000, channels as usize) {
                    Ok(d) => {
                        *decoder = Some(d);
                        S_OK
                    }
                    Err(_) => E_INVALIDARG,
                }
            };
        }
        Command::Deactivate(_) => *decoder = None,
        Command::Reset(_) => {
            if let Some(d) = decoder {
                let _ = d.reset_state();
            }
        }
        Command::Notify(_) => {}
        Command::Process(command) => match decoder {
            Some(d) => process(d, pcm, shared.options, &command, &mut result),
            None => result.error = INVALID_STREAM,
        },
    }
    result
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    pcm: &mut Vec<f32>,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let samples = MAX_FRAMES * channels;
    if pcm.len() < samples {
        pcm.resize(samples, 0.0);
    }
    let decoded = match decoder.decode(packet, MAX_FRAMES, &mut pcm[..samples]) {
        Ok(n) => n,
        Err(_) => {
            result.error = BAD_PACKET;
            return;
        }
    };
    // Only the prefix that this packet decoded belongs to this result.
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &(*handle).shared });
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &(*handle).shared });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    #[ignore = "times production XApu commands with a synthetic Opus packet"]
    fn benchmark_opus_commands() {
        const ROUNDS: usize = 512;
        const WARMUP: usize = 64;
        const FRAMES: usize = 960;
        let tone: Vec<f32> = (0..FRAMES * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0; 1500];
        let n = encoder.encode(&tone, FRAMES, &mut packet).unwrap();
        let mut reference = OpusDecoder::new(48_000, 2).unwrap();
        let mut expected = vec![0.; MAX_FRAMES * 2];
        for _ in 0..WARMUP + ROUNDS {
            assert_eq!(
                reference
                    .decode(&packet[..n], MAX_FRAMES, &mut expected)
                    .unwrap(),
                FRAMES
            );
        }
        let expected: Vec<_> = expected[..FRAMES * 2]
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();

        for sample in 0..=7 {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 1,
                commands_per_stream: 1,
                memory: 64 << 10,
                frames_per_output: 0,
                options: 0,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();
            // SAFETY: packet fits before the output range in connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let call = |command| {
                let mut result = std::mem::MaybeUninit::<ApuResult>::uninit();
                assert_eq!(
                    XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
                    S_OK
                );
                assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
                // SAFETY: S_OK from dequeue initialized the result.
                unsafe { result.assume_init() }
            };
            let activate = Activate {
                id: id(ACTIVATE, 0),
                channels: 2,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            assert_eq!({ call((&raw const activate).cast()).error }, S_OK);
            let address = base.wrapping_add(2048);
            let request = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: FRAMES as u32,
                input_length: n as u32,
                input: base,
                output_length: (FRAMES * 8) as u32,
                output: address,
            };
            let run = |rounds| {
                for _ in 0..rounds {
                    let done = call((&raw const request).cast());
                    assert_eq!((done.error, done.frames), (S_OK, FRAMES as u32));
                }
            };
            run(WARMUP);
            let start = std::time::Instant::now();
            run(ROUNDS);
            let elapsed = start.elapsed();
            // SAFETY: the last command wrote this range in connection memory.
            let pcm = unsafe { std::slice::from_raw_parts(address, FRAMES * 8) };
            assert_eq!(pcm, expected);
            assert_eq!(XApuDisconnect(handle), S_OK);
            if sample != 0 {
                eprintln!(
                    "opus-command sample={sample} decodes={ROUNDS} wall_ns={}",
                    elapsed.as_nanos()
                );
            }
        }
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let decoded = unsafe { res.assume_init() };
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            // Switch from the warmed stereo scratch to a mono decoder and crop
            // to an unaligned output. Compare against a fresh decoder and check
            // that neither stale stereo samples nor a partial f32 escape.
            let mono = Activate {
                id: id(ACTIVATE, 2),
                channels: 1,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            let submit = |command| {
                assert_eq!(
                    XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
                    S_OK
                );
                let mut result = std::mem::MaybeUninit::<ApuResult>::uninit();
                assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
                // SAFETY: successful dequeue initialized the result.
                unsafe { result.assume_init() }
            };
            assert_eq!({ submit((&raw const mono).cast()).error }, S_OK);

            let mut expected = vec![0.0; MAX_FRAMES];
            let mut reference = OpusDecoder::new(48_000, 1).unwrap();
            let frames = reference
                .decode(&packet[..n], MAX_FRAMES, &mut expected)
                .unwrap();
            assert_eq!(frames, 960);
            let crop = base.wrapping_add(0x30003);
            // SAFETY: the crop output and its guard fit in the connection.
            unsafe { crop.write_bytes(0xa5, 18) };
            let command = Process {
                id: id(PROCESS, 2),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 917,
                frame_count: 8,
                input_length: n as u32,
                input: base,
                output_length: 17,
                output: crop,
            };
            let invalid = base.wrapping_add(0x1000);
            // SAFETY: this byte is in unused connection memory. Its packet
            // mode requires a frame count byte that the packet omits.
            unsafe { invalid.write(0xff) };
            let bad = Process {
                input: invalid,
                input_length: 1,
                ..command
            };
            let failed = submit((&raw const bad).cast());
            assert_eq!(
                (failed.error, failed.frames, failed.output_length),
                (BAD_PACKET, 0, 0)
            );
            // SAFETY: the guarded output is still inside the connection.
            assert_eq!(unsafe { std::slice::from_raw_parts(crop, 18) }, [0xa5; 18]);

            let got = submit((&raw const command).cast());
            assert_eq!((got.error, got.frames, got.output_length), (S_OK, 4, 16));
            // SAFETY: all 18 bytes remain inside connection memory.
            let crop = unsafe { std::slice::from_raw_parts(crop, 18) };
            let wanted: Vec<_> = expected[917..921]
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            assert_eq!(&crop[..16], wanted);
            assert_eq!(&crop[16..], [0xa5, 0xa5]);
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }
}

/// `MANGROVE_APU_THREAD=1` against decoding in the call.
#[cfg(test)]
mod threaded {
    use super::*;
    use opus_pure::{Application, OpusEncoder};
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::WaitForSingleObject;

    /// Waits until the connection's thread has run every command queued
    /// (at once without one).
    fn settle(handle: *mut Connection) {
        // SAFETY: a live connection of the test's.
        let connection = unsafe { &*handle };
        if connection.worker.is_none() {
            return;
        }
        let shared = &connection.shared;
        let mut state = lock(shared);
        while state.running || !state.commands_left.is_empty() {
            state = shared.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// What a result says, its pointers as offsets into the connection's
    /// memory, so two connections' results compare.
    fn seen(r: &ApuResult, base: *mut u8) -> [i64; 12] {
        let (id, error, frames, length) = (r.id, r.error, r.frames, r.output_length);
        let (output, input, input_length, pitch) = (r.output, r.input, r.input_length, r.pitch);
        let off = |p: usize| if p == 0 { -1 } else { p as i64 - base as i64 };
        [
            i64::from(id.kind),
            i64::from(id.stream),
            i64::from(id.sequence),
            i64::from(id.options),
            id.context as i64,
            i64::from(error),
            i64::from(frames),
            i64::from(length),
            off(output as usize),
            off(input as usize),
            i64::from(input_length),
            i64::from(pitch.to_bits()),
        ]
    }

    fn command_id(kind: u32, stream: u32, sequence: u32, options: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence,
            options,
            context: 0x5000 + u64::from(sequence),
        }
    }

    /// Runs one fixed session on a connection: two streams (stereo and
    /// mono) activated, packets of four tones decoded on each in turn,
    /// a reset, a deactivate and a process on the stream that went, a
    /// stream never activated, a second activate of a live stream, an
    /// unknown command; every result dequeued as the title would (polling
    /// while pending). Returns the results in order and the connection's
    /// memory after.
    fn session(threaded: bool) -> (Vec<[i64; 12]>, Vec<u8>) {
        const MEMORY: usize = 0x40000;
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 8,
            commands_per_stream: 4,
            memory: MEMORY as u32,
            frames_per_output: 0,
            options: RESULT_EVENT | DEINTERLEAVED_OUTPUT,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(connect(&input, &mut output, &mut handle, threaded), S_OK);
        let base = output.memory.cast::<u8>();
        let mut results = Vec::new();
        let mut sequence = 0;
        let dequeue_all = |handle: *mut Connection, results: &mut Vec<[i64; 12]>| loop {
            let mut r = std::mem::MaybeUninit::<ApuResult>::zeroed();
            match XApuDequeueResult(handle, r.as_mut_ptr()) {
                // SAFETY: written by the call.
                S_OK => results.push(seen(&unsafe { r.assume_init() }, base)),
                PENDING_RESULTS => {
                    let left = {
                        // SAFETY: a live connection of the test's.
                        let s = lock(unsafe { &(*handle).shared });
                        !s.commands_left.is_empty() || s.running
                    };
                    if !left {
                        return;
                    }
                    settle(handle);
                }
                e => panic!("dequeue {e:#x}"),
            }
        };
        let enqueue = |handle: *mut Connection, command: *const CommandId| {
            let mut total = 0;
            let r = XApuEnqueueCommand(handle, command, &mut total);
            (r, total)
        };
        for (stream, channels) in [(0u32, 2u32), (1, 1)] {
            sequence += 1;
            let activate = Activate {
                id: command_id(ACTIVATE, stream, sequence, SIGNAL),
                channels,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            assert_eq!(enqueue(handle, (&raw const activate).cast()).0, S_OK);
        }
        if threaded {
            settle(handle);
        }
        // SAFETY: the connection's event (RESULT_EVENT), set by a SIGNAL result.
        let signalled = unsafe { WaitForSingleObject(output.result_event, 5000) };
        assert_eq!(signalled, WAIT_OBJECT_0);
        dequeue_all(handle, &mut results);
        // Packets: four tones, each 20 ms, for both channel counts.
        let mut at = 0usize;
        let mut out_at = 0x20000usize;
        for (round, hz) in [220.0f32, 440.0, 880.0, 1760.0].into_iter().enumerate() {
            for (stream, channels) in [(0u32, 2usize), (1, 1)] {
                let tone: Vec<f32> = (0..960 * channels)
                    .map(|i| {
                        ((i / channels) as f32 * hz * std::f32::consts::TAU / 48_000.0).sin() * 0.4
                    })
                    .collect();
                let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
                let mut packet = [0u8; 1500];
                let n = encoder.encode(&tone, 960, &mut packet).unwrap();
                // SAFETY: inside the connection memory.
                unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base.add(at), n) };
                sequence += 1;
                let process = Process {
                    id: command_id(
                        PROCESS,
                        stream,
                        sequence,
                        if round == 3 { SIGNAL } else { 0 },
                    ),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: (round * 120) as u32,
                    frame_count: 960,
                    input_length: n as u32,
                    input: base.wrapping_add(at),
                    output_length: (960 * channels * 4) as u32,
                    output: base.wrapping_add(out_at),
                };
                assert_eq!(enqueue(handle, (&raw const process).cast()).0, S_OK);
                at += n.next_multiple_of(16);
                out_at += 960 * channels * 4;
            }
            if round % 2 == 1 {
                dequeue_all(handle, &mut results);
            }
        }
        // Reset stream 0, deactivate stream 1 and process on it, a stream
        // never activated, stream 0 activated again, an unknown kind.
        sequence += 1;
        let reset = command_id(RESET, 0, sequence, 0);
        assert_eq!(enqueue(handle, &raw const reset).0, S_OK);
        sequence += 1;
        let deactivate = command_id(DEACTIVATE, 1, sequence, 0);
        assert_eq!(enqueue(handle, &raw const deactivate).0, S_OK);
        sequence += 1;
        let gone = Process {
            id: command_id(PROCESS, 1, sequence, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: 16,
            input: base,
            output_length: 960 * 4,
            output: base.wrapping_add(0x3f000),
        };
        assert_eq!(enqueue(handle, (&raw const gone).cast()).0, S_OK);
        let mut stray = gone;
        stray.id.stream = 5;
        assert_eq!(enqueue(handle, (&raw const stray).cast()).0, S_OK);
        sequence += 1;
        let again = Activate {
            id: command_id(ACTIVATE, 0, sequence, 0),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(enqueue(handle, (&raw const again).cast()).0, S_OK);
        let unknown = command_id(77, 0, 99, 0);
        assert_eq!(enqueue(handle, &raw const unknown).0, INVALID_COMMAND);
        let (_, total) = enqueue(handle, &raw const unknown);
        assert_eq!(
            total, 0,
            "a refused command leaves the total out parameter unwritten"
        );
        dequeue_all(handle, &mut results);
        // SAFETY: the connection's memory, all of it.
        let memory = unsafe { std::slice::from_raw_parts(base, MEMORY) }.to_vec();
        let mut count = 0;
        assert_eq!(XApuGetResultCount(handle, &mut count), 0);
        assert_eq!(count as usize, results.len());
        assert_eq!(XApuDisconnect(handle), S_OK);
        (results, memory)
    }

    #[test]
    fn the_connection_thread_gives_the_same_results_in_the_same_order() {
        let (inline_results, inline_memory) = session(false);
        let (threaded_results, threaded_memory) = session(true);
        assert_eq!(inline_results.len(), 2 + 8 + 5);
        // Every decode made sound, and every result is as in the call.
        let decoded: Vec<_> = inline_results
            .iter()
            .filter(|r| r[0] == i64::from(PROCESS) && r[5] == 0)
            .collect();
        assert_eq!(decoded.len(), 8);
        assert_eq!(inline_results, threaded_results);
        assert!(
            inline_memory == threaded_memory,
            "the decoded PCM is byte for byte the same"
        );
        assert!(
            inline_memory[0x20000..0x20000 + 960 * 8]
                .iter()
                .any(|&b| b != 0)
        );
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(ConnectInput, 24, {
            process: 0, streams: 4, commands_per_stream: 8, memory: 12, frames_per_output: 16, options: 20,
        });
        assert_layout!(ConnectOutput, 16, { memory: 0, result_event: 8 });
        assert_layout!(CommandId, 24, { kind: 0, stream: 4, sequence: 8, options: 12, context: 16 });
        assert_layout!(Activate, 56, {
            id: 0, channels: 24, init_length: 28, init: 32, start_pitch: 40, processing_length: 44,
            processing: 48,
        });
        assert_layout!(Process, 64, {
            id: 0, pitch_ramp: 24, target_pitch: 28, first_frame: 32, frame_count: 36,
            input_length: 40, input: 44, output_length: 52, output: 56,
        });
        assert_layout!(ApuResult, 80, {
            id: 0, state: 24, state_data: 28, usec: 36, error: 44, frames: 48, output_length: 52,
            output: 56, pitch: 64, input_length: 68, input: 72,
        });
    }
}
