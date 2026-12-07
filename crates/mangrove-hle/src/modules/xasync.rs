//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

use super::lock;
use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_GAMERUNTIME_INVALID_HANDLE: HRESULT = 0x8924_010C_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const E_NO_TASK_QUEUE: HRESULT = 0x8007_01AB_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// A title callback and its context (addresses, so tasks can cross threads).
#[derive(Clone, Copy)]
struct Task {
    context: usize,
    callback: usize,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: callback as usize,
        }
    }

    fn run(self, canceled: bool) {
        // SAFETY: built from a `Callback` in `new`.
        let callback: Callback = unsafe { std::mem::transmute(self.callback) };
        callback(self.context as *mut c_void, canceled);
    }
}

#[derive(Default)]
struct InFlight {
    /// Active `(thread_id, depth)` callback counts owned by this queue.
    threads: Vec<(std::thread::ThreadId, usize)>,
    /// Termination callbacks registered with `wait = false` while work runs.
    callbacks: Vec<(usize, TerminatedCallback)>,
}

/// Shared termination and in-flight execution tracker for a [`Queue`].
struct Termination {
    ended: AtomicBool,
    in_flight: Mutex<InFlight>,
    idle: Condvar,
}

impl Termination {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            ended: AtomicBool::new(false),
            in_flight: Mutex::default(),
            idle: Condvar::new(),
        })
    }

    fn is_ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    fn enter(&self) -> InFlightGuard<'_> {
        let tid = std::thread::current().id();
        let mut state = lock(&self.in_flight);
        if let Some((_, count)) = state.threads.iter_mut().find(|(id, _)| *id == tid) {
            *count += 1;
        } else {
            state.threads.push((tid, 1));
        }
        InFlightGuard(self)
    }
}

struct InFlightGuard<'a>(&'a Termination);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let tid = std::thread::current().id();
        let pending = {
            let mut state = lock(&self.0.in_flight);
            if let Some(pos) = state.threads.iter().position(|(id, _)| *id == tid) {
                state.threads[pos].1 -= 1;
                if state.threads[pos].1 == 0 {
                    state.threads.swap_remove(pos);
                }
            }
            if state.threads.is_empty() {
                self.0.idle.notify_all();
                std::mem::take(&mut state.callbacks)
            } else {
                Vec::new()
            }
        };
        for (context, callback) in pending {
            callback(context as *mut c_void);
        }
    }
}

/// A callback queued on a port. Composite queues share ports, so the
/// callback retains the submitting queue's cancellation flag and identity.
struct QueuedTask {
    task: Task,
    owner: Arc<Termination>,
    #[cfg(windows)]
    waiter: Option<Arc<Waiter>>,
}

impl QueuedTask {
    fn canceled(&self) -> bool {
        self.owner.is_ended()
    }

    fn run(self) {
        let _guard = self.owner.enter();
        let canceled = self.canceled();
        self.task.run(canceled);
        #[cfg(windows)]
        if !canceled && let Some(waiter) = self.waiter {
            arm_waiter(&waiter);
        }
    }
}

fn remove_owned(tasks: &mut VecDeque<QueuedTask>, owner: &Arc<Termination>) -> Vec<Task> {
    let mut canceled = Vec::new();
    tasks.retain(|task| {
        let owned = Arc::ptr_eq(&task.owner, owner);
        if owned {
            canceled.push(task.task);
        }
        !owned
    });
    canceled
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<QueuedTask>>,
    ready: Condvar,
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            std::thread::spawn(move || {
                loop {
                    match worker.take(1000, || false) {
                        Some(task) => task.run(),
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    /// Accept without invoking callbacks, so a delayed task can move out of
    /// the queue's timer list and onto the port under the timer-list lock.
    fn accept(&self, task: QueuedTask) -> Result<Option<QueuedTask>, HRESULT> {
        match self.mode {
            Mode::Immediate => {
                if task.canceled() {
                    return Err(E_ABORT);
                }
                Ok(Some(task))
            }
            Mode::ThreadPool => POOL.submit(task).map(|()| None),
            Mode::Manual | Mode::Serialized => {
                let mut tasks = lock(&self.tasks);
                // The termination drain uses this lock. A task refused here
                // could not be added after its queue had been drained.
                if task.canceled() {
                    return Err(E_ABORT);
                }
                tasks.push_back(task);
                self.ready.notify_one();
                Ok(None)
            }
        }
    }

    fn cancel(&self, owner: &Arc<Termination>) -> Vec<Task> {
        let pending = match self.mode {
            Mode::ThreadPool => remove_owned(&mut lock(&POOL.state).0, owner),
            _ => remove_owned(&mut lock(&self.tasks), owner),
        };
        // Dispatchers of the canceled queue stop waiting. Others on the
        // shared port can continue to dispatch their own work.
        self.ready.notify_all();
        pending
    }

    /// The next queued task, waiting up to `timeout_ms`, or until `ended`
    /// (checked whenever the port is woken) says no task will come.
    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<QueuedTask> {
        let waiting = |t: &mut VecDeque<QueuedTask>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        if ended() { None } else { tasks.pop_front() }
    }
}

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle, so a callback
/// that blocks on another never starves it. Workers stay for reuse.
struct Pool {
    /// Queued tasks and the number of idle workers.
    state: Mutex<(VecDeque<QueuedTask>, usize)>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new((VecDeque::new(), 0)),
    ready: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, task: QueuedTask) -> Result<(), HRESULT> {
        let mut state = lock(&self.state);
        if task.canceled() {
            return Err(E_ABORT);
        }
        state.0.push_back(task);
        if state.0.len() > state.1 {
            std::thread::spawn(move || self.work());
        } else {
            self.ready.notify_one();
        }
        Ok(())
    }

    fn work(&self) {
        let mut state = lock(&self.state);
        loop {
            while state.0.is_empty() {
                state.1 += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.1 -= 1;
            }
            let task = state.0.pop_front();
            drop(state);
            if let Some(task) = task {
                task.run();
            }
            state = lock(&self.state);
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, usize)>>,
    terminated: Arc<Termination>,
    /// Delayed callbacks still waiting out their delay, in submission
    /// order: terminating the queue cancels them with the queued ones.
    delayed: Mutex<BTreeMap<u64, Task>>,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            terminated: Termination::new(),
            delayed: Mutex::default(),
        })
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        self.submit_with_waiter(
            port,
            delay_ms,
            task,
            #[cfg(windows)]
            None,
        )
    }

    fn submit_with_waiter(
        self: &Arc<Self>,
        port: u32,
        delay_ms: u32,
        task: Task,
        #[cfg(windows)] waiter: Option<Arc<Waiter>>,
    ) -> HRESULT {
        static NEXT_DELAYED: AtomicU64 = AtomicU64::new(0);
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.is_ended() {
            return E_ABORT;
        }
        if delay_ms == 0 {
            return match self.accept(
                port,
                task,
                #[cfg(windows)]
                waiter,
            ) {
                Ok(immediate) => {
                    self.delivered(port, immediate);
                    S_OK
                }
                Err(hr) => hr,
            };
        }
        let id = NEXT_DELAYED.fetch_add(1, Ordering::Relaxed);
        {
            // Checked again under the lock termination drains: the callback
            // is either canceled with the others or refused.
            let mut delayed = lock(&self.delayed);
            if self.terminated.is_ended() {
                return E_ABORT;
            }
            delayed.insert(id, task);
        }
        let queue = self.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(delay_ms.into()));
            queue.deliver_delayed(port, id);
        });
        S_OK
    }

    fn accept(
        &self,
        port: u32,
        task: Task,
        #[cfg(windows)] waiter: Option<Arc<Waiter>>,
    ) -> Result<Option<QueuedTask>, HRESULT> {
        self.ports[port as usize].accept(QueuedTask {
            task,
            owner: self.terminated.clone(),
            #[cfg(windows)]
            waiter,
        })
    }

    fn deliver_delayed(self: &Arc<Self>, port: u32, id: u64) {
        let mut delayed = lock(&self.delayed);
        let Some(&task) = delayed.get(&id) else {
            return;
        };
        let Ok(immediate) = self.accept(
            port,
            task,
            #[cfg(windows)]
            None,
        ) else {
            // Still owned by the timer list. Termination will cancel it.
            return;
        };
        delayed.remove(&id);
        drop(delayed);
        self.delivered(port, immediate);
    }

    fn delivered(self: &Arc<Self>, port: u32, immediate: Option<QueuedTask>) {
        if let Some(task) = immediate {
            task.run();
        }
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        for (_, context, callback) in monitors {
            // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
            callback(context as *mut c_void, Arc::as_ptr(self), port);
        }
    }
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

/// A port handle points at the port, which its queue keeps alive.
pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::as_ptr(&queue.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let port = |p: *const c_void| {
        // SAFETY: a port handle from `XTaskQueueGetPort`, whose queue is open.
        unsafe {
            Arc::increment_strong_count(p.cast::<Port>());
            Arc::from_raw(p.cast::<Port>())
        }
    };
    let queue = Queue::new([port(work), port(completion)]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null. A failed duplicate leaves a null handle.
    unsafe { out.write(std::ptr::null()) };
    if handle.is_null() {
        return E_GAMERUNTIME_INVALID_HANDLE;
    }
    let Some(queue) = queue(handle) else {
        return E_GAMERUNTIME_INVALID_HANDLE;
    };
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops its reference.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

/// Runs one queued callback of a manual port; false if none came in time,
/// or none can come: the queue was terminated (which ends a wait under way,
/// as a dispatcher thread's loop expects).
pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(queue) = queue(handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual {
        return false;
    }
    match port.take(timeout_ms, || queue.terminated.is_ended()) {
        Some(task) => {
            task.run();
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

/// Cancels queued and delayed work, refuses new submissions, and waits for or
/// defers `callback` until all currently executing callbacks finish.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    queue.terminated.ended.store(true, Ordering::Release);
    #[cfg(windows)]
    terminate_waiters(&queue);
    for port in &queue.ports {
        for task in port.cancel(&queue.terminated) {
            task.run(true);
        }
    }
    let delayed = std::mem::take(&mut *lock(&queue.delayed));
    for task in delayed.into_values() {
        task.run(true);
    }
    let caller = std::thread::current().id();
    let mut state = lock(&queue.terminated.in_flight);
    if wait {
        state = queue
            .terminated
            .idle
            .wait_while(state, |s| s.threads.iter().any(|&(tid, _)| tid != caller))
            .unwrap_or_else(|e| e.into_inner());
        drop(state);
        if let Some(callback) = callback {
            callback(context);
        }
    } else if !state.threads.is_empty() {
        if let Some(callback) = callback {
            state.callbacks.push((context as usize, callback));
        }
    } else {
        drop(state);
        if let Some(callback) = callback {
            callback(context);
        }
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Coordinated state for an active [`XTaskQueueRegisterWaiter`] registration.
#[cfg(windows)]
struct WaiterInner {
    wait_handle: usize,
    active: bool,
}

/// A callback waiting on a handle: what to submit, to which queue, and the
/// handle re-armed once each invocation finishes.
#[cfg(windows)]
struct Waiter {
    token: u64,
    queue: Arc<Queue>,
    port: u32,
    wait_on: usize,
    context: usize,
    callback: Callback,
    inner: Mutex<WaiterInner>,
}

/// Waiters by token: kept alive until unregistered or queue termination.
#[cfg(windows)]
static WAITERS: LazyLock<Mutex<HashMap<u64, Arc<Waiter>>>> = LazyLock::new(Default::default);

/// Arms (or re-arms) a single-shot OS wait on `waiter.wait_on` while `active`
/// and the owning queue remain live. Holding `waiter.inner` across
/// `RegisterWaitForSingleObject` guarantees `wait_handle` is published before
/// `waiter_signaled` can run.
#[cfg(windows)]
fn arm_waiter(waiter: &Arc<Waiter>) -> bool {
    use windows_sys::Win32::System::Threading::{
        INFINITE, RegisterWaitForSingleObject, WT_EXECUTEONLYONCE,
    };
    let mut inner = lock(&waiter.inner);
    if !inner.active || waiter.queue.terminated.is_ended() {
        return false;
    }
    if inner.wait_handle != 0 {
        return true;
    }
    let mut wait = std::ptr::null_mut();
    // SAFETY: `wait_on` is a caller-owned kernel handle valid while registered;
    // `waiter.token` is an opaque integer looked up under `WAITERS`.
    let ok = unsafe {
        RegisterWaitForSingleObject(
            &mut wait,
            waiter.wait_on as *mut c_void,
            Some(waiter_signaled),
            std::ptr::without_provenance_mut(waiter.token as usize),
            INFINITE,
            WT_EXECUTEONLYONCE,
        )
    };
    if ok == 0 {
        return false;
    }
    inner.wait_handle = wait as usize;
    true
}

#[cfg(windows)]
fn deactivate_waiter(waiter: &Waiter) {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Threading::UnregisterWaitEx;
    let old_wait = {
        let mut inner = lock(&waiter.inner);
        inner.active = false;
        std::mem::take(&mut inner.wait_handle)
    };
    if old_wait != 0 {
        // SAFETY: `old_wait` was taken once from `inner.wait_handle` outside locks;
        // `INVALID_HANDLE_VALUE` blocks until any in-flight wait callback exits.
        unsafe { UnregisterWaitEx(old_wait as *mut c_void, INVALID_HANDLE_VALUE) };
    }
}

#[cfg(windows)]
fn terminate_waiters(queue: &Arc<Queue>) {
    let owned: Vec<Arc<Waiter>> = {
        let mut map = lock(&WAITERS);
        let keys: Vec<u64> = map
            .iter()
            .filter_map(|(&token, w)| Arc::ptr_eq(&w.queue, queue).then_some(token))
            .collect();
        keys.into_iter().filter_map(|k| map.remove(&k)).collect()
    };
    for waiter in owned {
        deactivate_waiter(&waiter);
    }
}

/// Submits a waiter's callback to its port once its handle is signaled, then
/// releases the single-shot OS wait handle; re-arming happens after the
/// queued callback completes so manual-reset events cannot re-enter concurrently.
#[cfg(windows)]
unsafe extern "system" fn waiter_signaled(token_ptr: *mut c_void, _timed_out: bool) {
    use windows_sys::Win32::System::Threading::UnregisterWaitEx;
    let token = token_ptr as usize as u64;
    let Some(waiter) = lock(&WAITERS).get(&token).cloned() else {
        return;
    };
    let (active, old_wait) = {
        let mut inner = lock(&waiter.inner);
        let active = inner.active && !waiter.queue.terminated.is_ended();
        let old_wait = std::mem::take(&mut inner.wait_handle);
        (active, old_wait)
    };
    if active {
        let hr = waiter.queue.submit_with_waiter(
            waiter.port,
            0,
            Task::new(waiter.context as *mut c_void, waiter.callback),
            Some(Arc::clone(&waiter)),
        );
        if hr < 0 {
            tracing::warn!(
                hr = format_args!("{:#010x}", hr as u32),
                "a signaled waiter's callback was refused"
            );
            lock(&WAITERS).remove(&token);
            lock(&waiter.inner).active = false;
        }
    }
    if old_wait != 0 {
        // SAFETY: `old_wait` was taken once; passing null avoids self-deadlock
        // inside the OS wait threadpool callback.
        unsafe { UnregisterWaitEx(old_wait as *mut c_void, std::ptr::null_mut()) };
    }
}

/// `XTaskQueueRegisterWaiter(queue, port, handle, context, callback,
/// token)`: submits `callback` to `port` whenever `handle` becomes signaled,
/// and re-arms once the callback finishes until unregistered or terminated.
pub fn XTaskQueueRegisterWaiter(
    handle: *const Queue,
    port: u32,
    wait_on: *mut c_void,
    context: *mut c_void,
    callback: Option<Callback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() || wait_on.is_null() || port > COMPLETION {
        return E_INVALIDARG;
    }
    if queue.terminated.is_ended() {
        return E_ABORT;
    }
    #[cfg(windows)]
    {
        let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
        let waiter = Arc::new(Waiter {
            token: id,
            queue,
            port,
            wait_on: wait_on as usize,
            context: context as usize,
            callback,
            inner: Mutex::new(WaiterInner {
                wait_handle: 0,
                active: true,
            }),
        });
        lock(&WAITERS).insert(id, Arc::clone(&waiter));
        if !arm_waiter(&waiter) {
            lock(&WAITERS).remove(&id);
            lock(&waiter.inner).active = false;
            return E_INVALIDARG;
        }
        // SAFETY: checked non-null.
        unsafe { token.write(id) };
        S_OK
    }
    #[cfg(not(windows))]
    {
        let _ = (queue, context, callback);
        E_NOTIMPL
    }
}

/// Ends a waiter, waiting for any in-flight signal submission to exit.
pub fn XTaskQueueUnregisterWaiter(_handle: *const Queue, token: u64) {
    #[cfg(windows)]
    {
        let Some(waiter) = lock(&WAITERS).remove(&token) else {
            return;
        };
        deactivate_waiter(&waiter);
    }
    #[cfg(not(windows))]
    let _ = token;
}

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue.monitors).push((id, context as usize, callback as usize));
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        lock(&queue.monitors).retain(|m| m.0 != token);
    }
}

/// A new handle to the process queue, if there is one.
pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(found.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    found.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

/// An async block: what the title fills in, then the system area.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Ours: [unused, status, result size, unused].
    pub internal: [usize; 4],
}

#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

/// One call in flight, until its result is taken or it fails.
struct Call {
    queue: Arc<Queue>,
    provider: Provider,
    context: usize,
    identity: usize,
    /// Set by the first completion, which then runs without a lock: the
    /// provider's cleanup may wait for a thread completing the same call.
    claimed: AtomicBool,
    /// The status is published.
    done: Mutex<bool>,
    finished: Condvar,
}

impl Call {
    fn provider(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }
}

/// Calls by block address.
static CALLS: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).get(&(block as usize)).cloned()
}

/// Whether `call` is still the call in flight on `block`: once it is over,
/// the title may begin another call on the same block.
fn is_current(call: &Arc<Call>, block: *mut AsyncBlock) -> bool {
    lock(&CALLS)
        .get(&(block as usize))
        .is_some_and(|current| Arc::ptr_eq(current, call))
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

/// Whether the block's system area is all zero, as in a block not yet used.
fn zeroed(block: *mut AsyncBlock) -> bool {
    // SAFETY: the title's block, whose system area is ours to read.
    unsafe { std::ptr::addr_of!((*block).internal).read_volatile() == [0; 4] }
}

fn release(block: *mut AsyncBlock) {
    // Unlocked before the provider runs: it may call back into us.
    let removed = lock(&CALLS).remove(&(block as usize));
    if let Some(call) = removed {
        call.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
    }
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    if let Some(left) = call(block) {
        // Calls are filed by block address, and one that succeeded stays
        // filed until its result is taken. A title that never takes it and
        // frees the block may get the same address for its next one, which
        // it zeroes as every new block must be; the block of a result left
        // behind never reads zero (it holds the result's size). So this is
        // a new block, and the call left behind ends here. A call in flight
        // keeps its address, and a block still holding a result is in use.
        let over = *lock(&left.done);
        if !(over && zeroed(block)) {
            return E_INVALIDARG;
        }
        release(block);
    }
    // SAFETY: checked non-null; the title supplies a valid async block.
    let handle = unsafe { (*block).queue };
    let Some(queue) = queue(handle) else {
        return E_NO_TASK_QUEUE;
    };
    let (status, size) = words(block);
    status.store(E_PENDING as u32 as usize, Ordering::Release);
    size.store(0, Ordering::Release);
    let call = Arc::new(Call {
        queue,
        provider,
        context: context as usize,
        identity: identity as usize,
        claimed: AtomicBool::new(false),
        done: Mutex::new(false),
        finished: Condvar::new(),
    });
    lock(&CALLS).insert(block as usize, call.clone());
    // A failed begin fails the call, so the completion routine still runs.
    let hr = call.provider(OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        complete_call(&call, block, hr, 0);
    }
    S_OK
}

/// Queues the provider's `DoWork` on the block's work port. The work
/// belongs to the call that scheduled it: when it runs, that call may be
/// over and the block may hold another.
pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    struct Work {
        call: Arc<Call>,
        block: *mut AsyncBlock,
    }
    extern "system" fn work(context: *mut c_void, canceled: bool) {
        // SAFETY: boxed in `XAsyncSchedule`; a task runs once.
        let Work { call, block } = *unsafe { Box::from_raw(context.cast::<Work>()) };
        if !is_current(&call, block) {
            return;
        }
        let hr = if canceled {
            E_ABORT
        } else {
            call.provider(OP_DO_WORK, block, 0, std::ptr::null_mut())
        };
        complete_call(&call, block, hr, 0);
    }
    if block.is_null() {
        return E_INVALIDARG;
    }
    let Some(call) = call(block) else {
        return E_INVALIDARG;
    };
    let queue = call.queue.clone();
    let context = Box::into_raw(Box::new(Work { call, block }));
    let hr = queue.submit(WORK, delay_ms, Task::new(context.cast(), work));
    if hr < 0 {
        // Refused, so the task never runs.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Records the result (the first one wins), wakes waiters and queues the
/// completion routine on the block's completion port.
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if let Some(call) = call(block) {
        complete_call(&call, block, result, required_size);
    }
}

/// [`XAsyncComplete`] for `call`, which is or was in flight on `block`. Our
/// own completions name the call they belong to, not the block: if the
/// provider already completed it, the title may have begun another call on
/// the block, which a second complete by block would end.
fn complete_call(call: &Call, block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    extern "system" fn complete(block: *mut c_void, _canceled: bool) {
        let block = block.cast::<AsyncBlock>();
        // SAFETY: read before the status was published; see below.
        if let Some(routine) = unsafe { (*block).callback } {
            routine(block);
        }
    }
    if result == E_PENDING {
        return;
    }
    if call.claimed.swap(true, Ordering::AcqRel) {
        return;
    }
    // Read before publishing: once the status is set, the title may free
    // the block.
    // SAFETY: a block in flight is valid.
    let routine = unsafe { (*block).callback };
    let (status, size) = words(block);
    if result < 0 || required_size == 0 {
        release(block);
    }
    size.store(required_size, Ordering::Release);
    status.store(result as u32 as usize, Ordering::Release);
    *lock(&call.done) = true;
    call.finished.notify_all();
    // Taken after the store, so a waiter that saw the old status under this
    // lock is already waiting.
    drop(lock(&PUBLISHED.0));
    PUBLISHED.1.notify_all();
    if routine.is_some() {
        let task = Task::new(block.cast(), complete);
        if call.queue.submit(COMPLETION, 0, task) != S_OK {
            task.run(true);
        }
    }
}

pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if wait {
        if let Some(call) = call(block) {
            let done = lock(&call.done);
            drop(call.finished.wait_while(done, |d| !*d));
        } else {
            // A failing call leaves the table before its status is published
            // (its cleanup must run while the block is still the title's), so
            // a pending status here means it is completing right now.
            let published = lock(&PUBLISHED.0);
            drop(
                PUBLISHED
                    .1
                    .wait_while(published, |_| status(block) == E_PENDING),
            );
        }
    }
    status(block)
}

/// Woken whenever a call's status is published, for a waiter that found the
/// call already gone from the table (see [`XAsyncGetStatus`]).
static PUBLISHED: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    // A payload is available only after a successful completion and
    // before GetResult removes the call. Report zero in all other states.
    let size = if hr >= 0 && call(block).is_some() {
        words(block).1.load(Ordering::Acquire)
    } else {
        0
    };
    // SAFETY: checked non-null.
    unsafe { out.write(size) };
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless the
/// provider completed it first. A completed call is left alone.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        // A completion that claimed the call may still be running its
        // cleanup, with the status not yet published: leave it alone too.
        if call.claimed.load(Ordering::Acquire) {
            return;
        }
        call.provider(OP_CANCEL, block, 0, std::ptr::null_mut());
        complete_call(&call, block, E_ABORT, 0);
    }
}

/// Has the provider write the result into `buffer`, then ends the call.
pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    let size = words(block).1.load(Ordering::Acquire);
    if hr < 0 || size == 0 {
        if hr >= 0 && !used.is_null() {
            // SAFETY: checked non-null.
            unsafe { used.write(0) };
        }
        return hr;
    }
    let Some(call) = call(block) else {
        return E_ILLEGAL_METHOD_CALL;
    };
    if call.identity != identity as usize {
        return E_INVALIDARG;
    }
    if buffer_size < size || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let hr = call.provider(OP_GET_RESULT, block, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    release(block);
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr`
/// and no result data, through the block's completion port as usual.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

/// Like [`finished`], with the bytes `XAsyncGetResult` hands out for
/// `identity` (an error has none).
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above. Copied out: completing may clean up.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // Refused before the call existed, so no cleanup will come.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Like [`finished_with`], but the result comes from `work`, run on a
/// thread of ours; the call stays pending until it returns (a dialog, say).
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    type Data = Mutex<(
        Option<Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>>,
        Vec<u8>,
    )>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed state until cleanup frees it.
        let data = unsafe { &*data };
        let state = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `pending_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(state) }),
            OP_BEGIN => {
                // SAFETY: as above; cleanup waits for completion.
                let work = unsafe { &*state }
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .0
                    .take();
                let (block, state) = (data.block as usize, state as usize);
                std::thread::spawn(move || {
                    let result = work.map_or(Err(E_ABORT), |work| work());
                    let (hr, len) = match &result {
                        Ok(bytes) => (S_OK, bytes.len()),
                        Err(hr) => (*hr, 0),
                    };
                    if let Ok(bytes) = result {
                        // SAFETY: the call is pending, so its state lives.
                        let state = unsafe { &*(state as *const Data) };
                        state.lock().unwrap_or_else(|e| e.into_inner()).1 = bytes;
                    }
                    XAsyncComplete(block as *mut AsyncBlock, hr, len);
                });
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let state = (*state).lock().unwrap_or_else(|e| e.into_inner());
                data.buffer
                    .cast::<u8>()
                    .copy_from(state.1.as_ptr(), state.1.len());
            },
            _ => {}
        }
        S_OK
    }
    let state: Box<Data> = Box::new(Mutex::new((Some(Box::new(work)), Vec::new())));
    let context = Box::into_raw(state);
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// The result of a call begun with [`finished_with`] for `identity`, as a
/// `T` written through `out`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

/// The bytes of a value, for [`finished_with`].
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// Runs `work` on the block's work port as an async call of its own; its
/// return value is the call's result.
pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

/// Its interface id is the provider's.
pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_register_waiter(
    _: This,
    q: *const Queue,
    port: u32,
    wait_on: *mut c_void,
    context: *mut c_void,
    callback: Option<Callback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterWaiter(q, port, wait_on, context, callback, token)
}
extern "system" fn m_unregister_waiter(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterWaiter(q, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread,
/// which every runtime call in a title makes first.
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    m_register_waiter as *const (),    // 0xa0 register a wait handle
    m_unregister_waiter as *const (),  // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn slot<F: Copy>(offset: usize) -> F {
        crate::modules::xgameruntime::method(&OBJECT, offset)
    }

    static RAN: AtomicU32 = AtomicU32::new(0);
    extern "system" fn count(context: *mut c_void, canceled: bool) {
        RAN.fetch_add(
            if canceled { 100 } else { context as u32 },
            Ordering::SeqCst,
        );
    }

    #[test]
    fn manual_ports_run_callbacks_when_dispatched() {
        type Create = extern "system" fn(This, u32, u32, *mut *const Queue) -> HRESULT;
        type Submit = extern "system" fn(This, *const Queue, u32, *mut c_void, Callback) -> HRESULT;
        type Dispatch = extern "system" fn(This, *const Queue, u32, u32) -> bool;
        type Close = extern "system" fn(This, *const Queue);
        let this: This = &OBJECT;
        let mut q = std::ptr::null();
        assert_eq!(slot::<Create>(0x60)(this, 0, 0, &mut q), S_OK);
        assert_eq!(
            slot::<Submit>(0x90)(this, q, COMPLETION, 5 as *mut c_void, count),
            S_OK
        );
        assert_eq!(RAN.load(Ordering::SeqCst), 0, "manual: nothing runs yet");
        assert!(
            !slot::<Dispatch>(0x80)(this, q, WORK, 0),
            "work port is empty"
        );
        assert!(slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        assert_eq!(RAN.load(Ordering::SeqCst), 5);
        assert!(!slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        slot::<Close>(0x88)(this, q);
    }

    #[test]
    fn duplicate_handle_requires_a_queue_and_an_output_slot() {
        let mut original = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut original), S_OK);
        assert_eq!(
            XTaskQueueDuplicateHandle(original, std::ptr::null_mut()),
            E_POINTER
        );

        let mut duplicate = original;
        assert_eq!(
            XTaskQueueDuplicateHandle(std::ptr::null(), &mut duplicate),
            E_GAMERUNTIME_INVALID_HANDLE
        );
        assert!(duplicate.is_null());
        assert_eq!(XTaskQueueDuplicateHandle(original, &mut duplicate), S_OK);
        XTaskQueueCloseHandle(original);

        let mut port = std::ptr::null();
        assert_eq!(XTaskQueueGetPort(duplicate, WORK, &mut port), S_OK);
        assert!(!port.is_null());
        XTaskQueueCloseHandle(duplicate);
    }

    /// A provider that schedules its work and returns a u64 result.
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                XAsyncComplete(data.block, S_OK, 8);
                S_OK
            }
            OP_GET_RESULT => {
                // SAFETY: at least 8 bytes, checked by the runtime.
                unsafe { data.buffer.cast::<u64>().write(data.context as u64) };
                S_OK
            }
            _ => S_OK,
        }
    }

    static COMPLETED: AtomicU32 = AtomicU32::new(0);
    extern "system" fn completed(_: *mut AsyncBlock) {
        COMPLETED.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn async_calls_bind_the_process_queue_at_begin() {
        const CHILD: &str = "MANGROVE_TEST_ASYNC_PROCESS_QUEUE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["async_calls_bind_the_process_queue_at_begin", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                result.status.success()
                    && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                "{}{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }

        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: Some(completed),
            internal: [0; 4],
        };
        let id = std::ptr::null();
        XTaskQueueSetCurrentProcessTaskQueue(std::ptr::null());
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                id,
                id.cast(),
                Some(provider)
            ),
            E_NO_TASK_QUEUE
        );
        assert_eq!(block.internal, [0; 4]);

        let (mut first, mut second) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueCreate(0, 0, &mut first), S_OK);
        assert_eq!(XTaskQueueCreate(0, 0, &mut second), S_OK);
        XTaskQueueSetCurrentProcessTaskQueue(first);
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                id,
                id.cast(),
                Some(provider)
            ),
            S_OK
        );
        XTaskQueueSetCurrentProcessTaskQueue(second);

        assert!(XTaskQueueDispatch(first, WORK, 0));
        assert!(!XTaskQueueDispatch(second, COMPLETION, 0));
        assert!(XTaskQueueDispatch(first, COMPLETION, 0));
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 1);
        let mut data = 0u64;
        assert_eq!(result(&mut block, id, &mut data), S_OK);
        XTaskQueueSetCurrentProcessTaskQueue(std::ptr::null());
        XTaskQueueCloseHandle(first);
        XTaskQueueCloseHandle(second);
    }

    /// A title that never takes a call's result and frees its block: the
    /// next block allocated at that address (zeroed, as a new block must
    /// be) begins a call like any other.
    #[test]
    fn a_new_block_where_a_result_was_left_begins_a_call() {
        static CLEANED: AtomicU32 = AtomicU32::new(0);
        /// Completes at once with one byte to fetch; counts its cleanups.
        extern "system" fn left(op: u32, data: *const ProviderData) -> HRESULT {
            match op {
                // SAFETY: the runtime passes valid provider data.
                OP_BEGIN => XAsyncComplete(unsafe { (*data).block }, S_OK, 1),
                OP_CLEANUP => drop(CLEANED.fetch_add(1, Ordering::SeqCst)),
                _ => {}
            }
            S_OK
        }
        /// Never completes by itself.
        extern "system" fn idle(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        let fresh = || AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let (none, identity) = (std::ptr::null_mut(), 0x1e as *const c_void);
        let begin = |block: &mut AsyncBlock, provider: Provider| {
            XAsyncBegin(block, none, identity, std::ptr::null(), Some(provider))
        };

        let mut block = fresh();
        assert_eq!(begin(&mut block, left), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        // The block as the call left it is still that call's.
        assert_eq!(begin(&mut block, left), E_INVALIDARG);
        assert_eq!(CLEANED.load(Ordering::SeqCst), 0);

        // Freed with its result never taken, and a new block in its place.
        block = fresh();
        assert_eq!(finished_with(&mut block, identity, Ok(vec![9])), S_OK);
        assert_eq!(CLEANED.load(Ordering::SeqCst), 1, "the call left behind");
        let mut value = 0u8;
        assert_eq!(result(&mut block, identity, &mut value), S_OK);
        assert_eq!(value, 9);
        assert!(call(&mut block).is_none());

        // A call still in flight keeps its address, whatever the block holds.
        let mut block = fresh();
        assert_eq!(begin(&mut block, idle), S_OK);
        block = fresh();
        assert_eq!(begin(&mut block, left), E_INVALIDARG);
        XAsyncComplete(&mut block, E_ABORT, 0);
        assert!(call(&mut block).is_none());
    }

    #[test]
    fn async_calls_complete_and_return_results() {
        let mut q = std::ptr::null();
        // Work on a thread pool, completion dispatched by hand.
        assert_eq!(XTaskQueueCreate(1, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: Some(completed),
            internal: [0; 4],
        };
        let identity = 0x1d as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                42 as *mut c_void,
                identity,
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_OK);
        assert_eq!(size, 8);
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 0, "completion is manual");
        assert!(XTaskQueueDispatch(q, COMPLETION, INFINITE));
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 1);

        let mut value = 0u64;
        let mut small = 0u32;
        let out = (&mut small as *mut u32).cast();
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 4, out, std::ptr::null_mut()),
            E_NOT_SUFFICIENT_BUFFER
        );
        let out = (&mut value as *mut u64).cast();
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 8, out, &mut used),
            S_OK
        );
        assert_eq!((value, used), (42, 8));
        assert!(call(&mut block).is_none(), "the call ends with its result");
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_OK);
        assert_eq!(size, 0, "the payload was already retrieved");
        XTaskQueueCloseHandle(q);
    }

    /// What a test sees of a block that a title reuses: its completion
    /// routine begins the next call on the same block.
    #[derive(Default)]
    struct Reuse {
        completions: AtomicU32,
        next_begun: AtomicBool,
        next_worked: AtomicBool,
    }

    /// A block whose completion routine is [`begin_next`].
    fn reused_block(queue: *const Queue, reuse: &Reuse) -> AsyncBlock {
        AsyncBlock {
            queue,
            context: std::ptr::from_ref(reuse).cast_mut().cast(),
            callback: Some(begin_next),
            internal: [0; 4],
        }
    }

    /// Begins a call without an identity.
    fn begin(block: *mut AsyncBlock, context: *mut c_void, provider: Provider) -> HRESULT {
        let none = std::ptr::null();
        XAsyncBegin(block, context, none, none.cast(), Some(provider))
    }

    /// Begins the next call on the block the first time a call completes,
    /// as a title that keeps one block for repeated calls does.
    extern "system" fn begin_next(block: *mut AsyncBlock) {
        // SAFETY: the block is from `reused_block`, its `Reuse` still alive.
        let context = unsafe { (*block).context };
        // SAFETY: as above.
        let reuse = unsafe { &*context.cast::<Reuse>() };
        if reuse.completions.fetch_add(1, Ordering::SeqCst) == 0 {
            let hr = begin(block, context, next_call);
            reuse.next_begun.store(hr == S_OK, Ordering::SeqCst);
        }
    }

    /// The next call's provider: it never ends on its own, and notes being
    /// asked to work.
    extern "system" fn next_call(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; its context is
        // the test's `Reuse`.
        let reuse = unsafe { &*(*data).context.cast::<Reuse>() };
        if op == OP_DO_WORK {
            reuse.next_worked.store(true, Ordering::SeqCst);
            return E_PENDING;
        }
        S_OK
    }

    /// A provider that ends its call itself, in `DoWork` and on cancel, then
    /// returns `S_OK`, as providers do.
    extern "system" fn ends_itself(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let block = unsafe { (*data).block };
        match op {
            OP_DO_WORK => XAsyncComplete(block, S_OK, 0),
            OP_CANCEL => XAsyncComplete(block, E_ABORT, 0),
            _ => {}
        }
        S_OK
    }

    #[test]
    fn a_finished_calls_work_result_leaves_the_next_call_alone() {
        let mut q = std::ptr::null();
        // Work dispatched by hand; completion routines run where the call
        // completes, inside the provider's `DoWork`.
        assert_eq!(XTaskQueueCreate(0, 3, &mut q), S_OK);
        let reuse = Reuse::default();
        let mut block = reused_block(q, &reuse);
        assert_eq!(begin(&mut block, std::ptr::null_mut(), ends_itself), S_OK);
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert!(reuse.next_begun.load(Ordering::SeqCst));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert_eq!(reuse.completions.load(Ordering::SeqCst), 1);

        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        XTaskQueueCloseHandle(q);
    }

    /// A waiter's callback is submitted to its port when its handle is
    /// signaled, once; an unregistered waiter submits nothing.
    #[cfg(windows)]
    #[test]
    fn a_signaled_waiter_submits_its_callback() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};
        static RAN: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn ran(context: *mut c_void, canceled: bool) {
            assert!(!canceled);
            RAN.fetch_add(context as usize, Ordering::SeqCst);
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        // SAFETY: plain auto-reset events, closed below.
        let (event, other) = unsafe {
            (
                CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()),
                CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()),
            )
        };
        let (mut token, mut gone) = (0, 0);
        let (one, hundred) = (
            std::ptr::without_provenance_mut(1),
            std::ptr::without_provenance_mut(100),
        );
        assert_eq!(
            XTaskQueueRegisterWaiter(q, WORK, event, one, Some(ran), &mut token),
            S_OK
        );
        assert_eq!(
            XTaskQueueRegisterWaiter(q, WORK, other, hundred, Some(ran), &mut gone),
            S_OK
        );
        assert_ne!(token, gone);
        XTaskQueueUnregisterWaiter(q, gone);
        // SAFETY: our events.
        unsafe {
            SetEvent(event);
            SetEvent(other);
        }
        assert!(XTaskQueueDispatch(q, WORK, 5000));
        assert_eq!(RAN.load(Ordering::SeqCst), 1);
        // Subsequent signals re-notify without re-registering.
        // SAFETY: our event.
        unsafe { SetEvent(event) };
        assert!(XTaskQueueDispatch(q, WORK, 5000));
        assert_eq!(RAN.load(Ordering::SeqCst), 2);
        XTaskQueueUnregisterWaiter(q, token);
        // Unregistered waiters stop firing even when signaled again.
        // SAFETY: our event.
        unsafe { SetEvent(event) };
        assert!(!XTaskQueueDispatch(q, WORK, 50));
        assert_eq!(RAN.load(Ordering::SeqCst), 2);
        let mut none = 0;
        assert_eq!(
            XTaskQueueRegisterWaiter(
                q,
                WORK,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                Some(ran),
                &mut none
            ),
            E_INVALIDARG
        );
        // SAFETY: our events, no longer waited on.
        unsafe {
            CloseHandle(event);
            CloseHandle(other);
        }
        XTaskQueueCloseHandle(q);
    }

    #[test]
    #[cfg(windows)]
    fn manual_reset_waiter_rearms_sequentially_and_stops_on_reset_or_terminate() {
        use std::sync::{Condvar, Mutex as StdMutex};
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent};

        struct Gate {
            state: StdMutex<(usize, bool, bool)>, // (calls, in_first_call, release_first_call)
            cv: Condvar,
        }

        static GATE: LazyLock<Gate> = LazyLock::new(|| Gate {
            state: StdMutex::new((0, false, false)),
            cv: Condvar::new(),
        });

        extern "system" fn tick(context: *mut c_void, canceled: bool) {
            if canceled {
                return;
            }
            let mut g = GATE.state.lock().unwrap();
            g.0 += 1;
            let call_num = g.0;
            drop(g);
            if call_num == 1 {
                let mut g = GATE.state.lock().unwrap();
                g.1 = true;
                GATE.cv.notify_all();
                while !g.2 {
                    g = GATE.cv.wait(g).unwrap();
                }
            } else if call_num == 2 && !context.is_null() {
                // Reset the manual-reset event before returning so post-callback re-arming stays quiet.
                // SAFETY: `context` is our live manual-reset event handle.
                unsafe { ResetEvent(context) };
            }
        }

        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        // SAFETY: manual-reset event created already signaled, closed below.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 1, std::ptr::null()) };
        let mut token = 0;
        assert_eq!(
            XTaskQueueRegisterWaiter(q, WORK, event, event, Some(tick), &mut token),
            S_OK
        );

        // Give the wait threadpool time while no dispatch runs: at most 1 callback is queued.
        std::thread::sleep(Duration::from_millis(40));

        let q_addr = q as usize;
        let dispatcher = std::thread::spawn(move || {
            assert!(XTaskQueueDispatch(q_addr as *const Queue, WORK, 5000));
        });

        {
            let mut g = GATE.state.lock().unwrap();
            while !g.1 {
                g = GATE.cv.wait(g).unwrap();
            }
        }
        // Even while callback #1 is actively running and the manual-reset event stays set,
        // no second callback is queued concurrently.
        std::thread::sleep(Duration::from_millis(40));
        assert!(!XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(GATE.state.lock().unwrap().0, 1);

        {
            let mut g = GATE.state.lock().unwrap();
            g.2 = true;
            GATE.cv.notify_all();
        }
        dispatcher.join().unwrap();

        // Once callback #1 returned, the waiter re-armed on the still-signaled manual-reset
        // event and queued callback #2, which resets `event` before returning.
        assert!(XTaskQueueDispatch(q, WORK, 5000));
        assert_eq!(GATE.state.lock().unwrap().0, 2);

        // Because callback #2 reset the event before returning, re-arming does not fire again.
        assert!(!XTaskQueueDispatch(q, WORK, 50));
        assert_eq!(GATE.state.lock().unwrap().0, 2);

        // Re-signaling notifies once more (and callback #3 runs while left set), then queue
        // termination cleanly stops active waiters without queueing another callback.
        // SAFETY: our event.
        unsafe { SetEvent(event) };
        assert!(XTaskQueueDispatch(q, WORK, 5000));
        assert_eq!(GATE.state.lock().unwrap().0, 3);
        assert_eq!(
            XTaskQueueTerminate(q, false, std::ptr::null_mut(), None),
            S_OK
        );
        assert!(!XTaskQueueDispatch(q, WORK, 50));
        assert_eq!(GATE.state.lock().unwrap().0, 3);
        XTaskQueueUnregisterWaiter(q, token);
        // SAFETY: event has no active waiter and is closed cleanly.
        unsafe { CloseHandle(event) };
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_canceled_call_leaves_the_next_call_alone() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 3, &mut q), S_OK);
        let reuse = Reuse::default();
        let mut block = reused_block(q, &reuse);
        assert_eq!(begin(&mut block, std::ptr::null_mut(), ends_itself), S_OK);
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        // The provider ends the call on cancel, before its work has run.
        XAsyncCancel(&mut block);
        assert!(reuse.next_begun.load(Ordering::SeqCst));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        let mut size = usize::MAX;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), E_PENDING);
        assert_eq!(size, 0, "the pending call has no payload yet");
        // The canceled call's work is still queued; it runs nothing now.
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert!(!reuse.next_worked.load(Ordering::SeqCst));
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert_eq!(reuse.completions.load(Ordering::SeqCst), 1);

        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        size = usize::MAX;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), E_ABORT);
        assert_eq!(size, 0, "the canceled call has no payload");
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_nonnegative_completion_still_returns_its_payload() {
        const S_FALSE: HRESULT = 1;
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    XAsyncComplete(data.block, S_FALSE, 8);
                    S_OK
                }
                OP_GET_RESULT => {
                    // SAFETY: the caller checked eight bytes.
                    unsafe { data.buffer.cast::<u64>().write(0x1234) };
                    S_OK
                }
                _ => S_OK,
            }
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let identity = 0x77 as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                identity,
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut block, false), S_FALSE);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_FALSE);
        assert_eq!(size, 8);
        let mut value = 0u64;
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(
                &mut block,
                identity,
                8,
                (&mut value as *mut u64).cast(),
                &mut used
            ),
            S_OK
        );
        assert_eq!((value, used), (0x1234, 8));
        assert!(
            call(&raw mut block).is_none(),
            "the call ends with its result"
        );
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn canceling_a_completed_call_leaves_it_alone() {
        static CANCELS: AtomicU32 = AtomicU32::new(0);
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => {
                    XAsyncComplete(data.block, S_OK, 1);
                    S_OK
                }
                OP_CANCEL => {
                    CANCELS.fetch_add(1, Ordering::SeqCst);
                    S_OK
                }
                OP_GET_RESULT => {
                    // SAFETY: the runtime checked one byte.
                    unsafe { data.buffer.cast::<u8>().write(0x5a) };
                    S_OK
                }
                _ => S_OK,
            }
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let identity = 0x78 as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                identity,
                std::ptr::null(),
                Some(provider),
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        XAsyncCancel(&mut block);
        assert_eq!(CANCELS.load(Ordering::SeqCst), 0);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        let mut byte = 0u8;
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(
                &mut block,
                identity,
                1,
                (&mut byte as *mut u8).cast(),
                &mut used,
            ),
            S_OK
        );
        assert_eq!((byte, used), (0x5a, 1));
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn run_returns_the_work_result() {
        extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
            E_ABORT
        }
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            slot::<extern "system" fn(This, *mut AsyncBlock, Option<Work>) -> HRESULT>(0x30)(
                &OBJECT,
                &mut block,
                Some(work)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, true), E_ABORT);
    }

    #[test]
    fn pool_callbacks_may_wait_for_each_other() {
        static SECOND: AtomicBool = AtomicBool::new(false);
        static FIRST: AtomicBool = AtomicBool::new(false);
        extern "system" fn waits(_: *mut c_void, _: bool) {
            let start = std::time::Instant::now();
            while !SECOND.load(Ordering::SeqCst) && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            FIRST.store(SECOND.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        extern "system" fn releases(_: *mut c_void, _: bool) {
            SECOND.store(true, Ordering::SeqCst);
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let none = std::ptr::null_mut();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, none, Some(waits)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, none, Some(releases)),
            S_OK
        );
        let start = std::time::Instant::now();
        while !FIRST.load(Ordering::SeqCst) && start.elapsed().as_secs() < 10 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(FIRST.load(Ordering::SeqCst));
        XTaskQueueCloseHandle(q);
    }

    /// A dispatcher thread's loop, `while (XTaskQueueDispatch(queue, port,
    /// INFINITE));`, ends when its queue is terminated: nothing can be
    /// submitted to it any more, so nothing else would ever wake it.
    #[test]
    fn terminate_ends_a_waiting_dispatch() {
        static RAN: AtomicU32 = AtomicU32::new(0);
        extern "system" fn ran(_: *mut c_void, _: bool) {
            RAN.fetch_add(1, Ordering::SeqCst);
        }
        /// Dispatches `queue`'s work until a dispatch returns false, then
        /// says so.
        fn dispatcher(queue: *const Queue) -> std::sync::mpsc::Receiver<()> {
            let (done, ended) = std::sync::mpsc::channel();
            let queue = queue as usize;
            std::thread::spawn(move || {
                while XTaskQueueDispatch(queue as *const Queue, WORK, INFINITE) {}
                let _ = done.send(());
            });
            ended
        }
        let run_one = |queue, total| {
            let none = std::ptr::null_mut();
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(queue, WORK, 0, none, Some(ran)),
                S_OK
            );
            for _ in 0..500 {
                if RAN.load(Ordering::SeqCst) == total {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("callback {total} did not run");
        };
        let (long, short) = (Duration::from_secs(5), Duration::from_millis(200));
        let none = std::ptr::null_mut();

        // Two queues on the same manual ports.
        let (mut a, mut b) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueCreate(0, 0, &mut a), S_OK);
        let (mut work, mut completion) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(a, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(a, COMPLETION, &mut completion), S_OK);
        assert_eq!(XTaskQueueCreateComposite(work, completion, &mut b), S_OK);

        let ended = dispatcher(a);
        run_one(a, 1);
        // The other queue's end is not this one's: the wait goes on and
        // still runs what comes in.
        assert_eq!(XTaskQueueTerminate(b, false, none, None), S_OK);
        assert!(
            ended.recv_timeout(short).is_err(),
            "ended with another queue"
        );
        run_one(a, 2);
        // Its own queue's end is.
        assert_eq!(XTaskQueueTerminate(a, false, none, None), S_OK);
        assert!(
            ended.recv_timeout(long).is_ok(),
            "still waiting on a terminated queue"
        );
        // And a dispatch that starts after the end returns at once.
        assert!(!XTaskQueueDispatch(a, WORK, INFINITE));
        XTaskQueueCloseHandle(a);
        XTaskQueueCloseHandle(b);
    }

    struct Recorded<'a> {
        calls: &'a Mutex<Vec<(u32, bool)>>,
        id: u32,
    }

    extern "system" fn record(context: *mut c_void, canceled: bool) {
        // SAFETY: the fixtures keep each record alive through dispatch and termination.
        let item = unsafe { &*context.cast::<Recorded<'_>>() };
        lock(item.calls).push((item.id, canceled));
    }

    #[test]
    fn terminating_a_composite_preserves_its_siblings_pending_callbacks() {
        let mut parent = std::ptr::null();
        let mut composite = std::ptr::null();
        let mut work = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut parent), S_OK);
        assert_eq!(XTaskQueueGetPort(parent, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueCreateComposite(work, work, &mut composite), S_OK);
        let calls = Mutex::new(Vec::new());
        let mut records = [0, 1, 2, 3, 4, 5].map(|id| Recorded { calls: &calls, id });
        let ports = [
            (parent, WORK),
            (composite, WORK),
            (parent, WORK),
            (composite, COMPLETION),
            (parent, WORK),
            (parent, COMPLETION),
        ];
        for ((queue, port), item) in ports.into_iter().zip(&mut records) {
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(
                    queue,
                    port,
                    0,
                    std::ptr::from_mut(item).cast(),
                    Some(record)
                ),
                S_OK
            );
        }
        assert_eq!(
            XTaskQueueTerminate(composite, true, std::ptr::null_mut(), None),
            S_OK
        );
        let canceled = lock(&calls).clone();
        assert!(!XTaskQueueDispatch(composite, WORK, 0));
        let mut dispatched = 0;
        while XTaskQueueDispatch(parent, WORK, 0) {
            dispatched += 1;
        }
        assert!(XTaskQueueDispatch(parent, COMPLETION, 0));
        assert!(!XTaskQueueDispatch(parent, COMPLETION, 0));
        XTaskQueueCloseHandle(composite);
        XTaskQueueCloseHandle(parent);

        assert_eq!(canceled, [(1, true), (3, true)]);
        assert_eq!(dispatched, 3);
        assert_eq!(
            *lock(&calls),
            [
                (1, true),
                (3, true),
                (0, false),
                (2, false),
                (4, false),
                (5, false)
            ]
        );
    }

    #[test]
    fn a_composite_can_dispatch_work_of_a_closed_queue() {
        let mut parent = std::ptr::null();
        let mut composite = std::ptr::null();
        let mut other = std::ptr::null();
        let mut work = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut parent), S_OK);
        assert_eq!(XTaskQueueGetPort(parent, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueCreateComposite(work, work, &mut composite), S_OK);
        assert_eq!(XTaskQueueCreateComposite(work, work, &mut other), S_OK);
        let calls = Mutex::new(Vec::new());
        let mut item = Recorded {
            calls: &calls,
            id: 0,
        };
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(
                parent,
                WORK,
                0,
                std::ptr::from_mut(&mut item).cast(),
                Some(record)
            ),
            S_OK
        );
        XTaskQueueCloseHandle(parent);
        assert_eq!(
            XTaskQueueTerminate(composite, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert!(XTaskQueueDispatch(other, WORK, 0));
        XTaskQueueCloseHandle(composite);
        XTaskQueueCloseHandle(other);
        assert_eq!(*lock(&calls), [(0, false)]);
    }

    #[test]
    fn termination_cancels_a_delayed_callback_waiting_to_enter_its_port() {
        extern "system" fn ended(context: *mut c_void) {
            record(context, false);
        }

        let mut handle = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut handle), S_OK);
        let queue = queue(handle).unwrap();
        let calls = Mutex::new(Vec::new());
        let mut pending = Recorded {
            calls: &calls,
            id: 1,
        };
        let mut complete = Recorded {
            calls: &calls,
            id: 2,
        };
        let context = std::ptr::from_mut(&mut complete) as usize;
        lock(&queue.delayed).insert(
            1,
            Task::new(std::ptr::from_mut(&mut pending).cast(), record),
        );

        let await_stage = |reached: &dyn Fn() -> bool| {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !reached() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "handoff stage did not arrive"
                );
                std::thread::yield_now();
            }
        };
        let handle = handle as usize;
        std::thread::scope(|scope| {
            // The timer worker holds delayed but waits to enter the port.
            let port = lock(&queue.ports[WORK as usize].tasks);
            let worker = scope.spawn(|| queue.deliver_delayed(WORK, 1));
            await_stage(&|| queue.delayed.try_lock().is_err());
            let terminate = scope.spawn(move || {
                XTaskQueueTerminate(
                    handle as *const Queue,
                    true,
                    context as *mut c_void,
                    Some(ended),
                )
            });
            await_stage(&|| queue.terminated.is_ended());
            drop(port);
            worker.join().unwrap();
            assert_eq!(terminate.join().unwrap(), S_OK);
        });
        assert!(lock(&queue.delayed).is_empty());
        assert!(lock(&queue.ports[WORK as usize].tasks).is_empty());
        XTaskQueueCloseHandle(handle as *const Queue);
        assert_eq!(*lock(&calls), [(1, true), (2, false)]);
    }

    #[test]
    fn terminate_cancels_what_is_queued() {
        static TERMINATED: AtomicBool = AtomicBool::new(false);
        extern "system" fn terminated(_: *mut c_void) {
            TERMINATED.store(true, Ordering::SeqCst);
        }
        extern "system" fn note(context: *mut c_void, canceled: bool) {
            // SAFETY: the test passes a pointer to its flag.
            unsafe { *context.cast::<bool>() = canceled };
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut canceled = false;
        let flag = (&mut canceled as *mut bool).cast();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, flag, Some(note)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(q, true, std::ptr::null_mut(), Some(terminated)),
            S_OK
        );
        assert!(canceled && TERMINATED.load(Ordering::SeqCst));
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, flag, Some(note)),
            E_ABORT
        );
        XTaskQueueCloseHandle(q);
    }

    /// A failing call leaves the call table before its status is published
    /// (cleanup must run while the block is still the title's). A waiter
    /// that looks in between must still wait, not report `E_PENDING`.
    #[test]
    fn waiting_on_a_failing_call_never_reports_pending() {
        use std::sync::mpsc::{Sender, channel};
        // The provider's cleanup holds the call in that gap: it says when it
        // starts, then takes its time.
        static CLEANING: Mutex<Option<Sender<()>>> = Mutex::new(None);
        extern "system" fn provider(op: u32, _: *const ProviderData) -> HRESULT {
            if op == OP_CLEANUP {
                if let Some(tx) = lock(&CLEANING).take() {
                    let _ = tx.send(());
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            S_OK
        }
        let (tx, rx) = channel();
        *lock(&CLEANING) = Some(tx);
        let mut b = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let block: *mut AsyncBlock = &mut b;
        let (context, identity, name) = (std::ptr::null_mut(), std::ptr::null(), std::ptr::null());
        assert_eq!(
            XAsyncBegin(block, context, identity, name, Some(provider)),
            S_OK
        );
        let address = block as usize;
        let worker =
            std::thread::spawn(move || XAsyncComplete(address as *mut AsyncBlock, E_ABORT, 0));
        // The call has left the table and its status is not published yet.
        rx.recv().unwrap();
        assert_eq!(XAsyncGetStatus(block, true), E_ABORT);
        worker.join().unwrap();
    }

    #[test]
    fn terminate_cancels_delayed_callbacks() {
        static EVENTS: Mutex<Vec<&str>> = Mutex::new(Vec::new());
        extern "system" fn delayed(_: *mut c_void, canceled: bool) {
            lock(&EVENTS).push(if canceled { "canceled" } else { "ran" });
        }
        extern "system" fn terminated(_: *mut c_void) {
            lock(&EVENTS).push("terminated");
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let none = std::ptr::null_mut();
        let hr = XTaskQueueSubmitDelayedCallback(q, WORK, 50, none, Some(delayed));
        assert_eq!(hr, S_OK);
        assert_eq!(XTaskQueueTerminate(q, true, none, Some(terminated)), S_OK);
        assert_eq!(*lock(&EVENTS), ["canceled", "terminated"]);
        // Its delay passes without it running.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(*lock(&EVENTS), ["canceled", "terminated"]);
        XTaskQueueCloseHandle(q);
    }

    /// The call a test provider looks at in its cleanup, and what it saw
    /// (1: the completion lock was free, 2: held).
    static CLEANED: Mutex<Option<Arc<Call>>> = Mutex::new(None);
    static SEEN: AtomicU32 = AtomicU32::new(0);

    extern "system" fn cleanup_checks(op: u32, _: *const ProviderData) -> HRESULT {
        if op == OP_CLEANUP {
            let call = CLEANED.lock().unwrap().clone();
            let free = call.is_some_and(|c| c.done.try_lock().is_ok());
            SEEN.store(if free { 1 } else { 2 }, Ordering::SeqCst);
        }
        S_OK
    }

    /// A failed call's cleanup runs without the completion lock: a cleanup
    /// that waits for a thread completing the same call would otherwise
    /// deadlock with it. The status is published after the cleanup.
    #[test]
    fn cleanup_runs_without_the_completion_lock() {
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let (context, none) = (std::ptr::null_mut(), std::ptr::null());
        let provider = Some(cleanup_checks as Provider);
        let begun = XAsyncBegin(&mut block, context, none, none.cast(), provider);
        assert_eq!(begun, S_OK);
        *CLEANED.lock().unwrap() = call(&mut block);
        XAsyncComplete(&mut block, E_ABORT, 0);
        assert_eq!(SEEN.load(Ordering::SeqCst), 1, "cleanup ran under the lock");
        assert_eq!(XAsyncGetStatus(&mut block, true), E_ABORT);
        *CLEANED.lock().unwrap() = None;
    }

    #[test]
    fn terminate_wait_blocks_until_inflight_callback_finishes() {
        use std::sync::mpsc::channel;

        struct State {
            started: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release: (Mutex<bool>, Condvar),
            callback_done: AtomicBool,
            terminated_saw_done: AtomicBool,
        }

        static STATE: LazyLock<State> = LazyLock::new(|| State {
            started: Mutex::new(None),
            release: (Mutex::new(false), Condvar::new()),
            callback_done: AtomicBool::new(false),
            terminated_saw_done: AtomicBool::new(false),
        });

        extern "system" fn slow(_: *mut c_void, canceled: bool) {
            assert!(!canceled);
            if let Some(tx) = lock(&STATE.started).take() {
                let _ = tx.send(());
            }
            let (lock_flag, cv) = &STATE.release;
            let mut released = lock(lock_flag);
            while !*released {
                released = cv.wait(released).unwrap();
            }
            STATE.callback_done.store(true, Ordering::SeqCst);
        }

        extern "system" fn terminated(_: *mut c_void) {
            STATE
                .terminated_saw_done
                .store(STATE.callback_done.load(Ordering::SeqCst), Ordering::SeqCst);
        }

        let (tx, rx) = channel();
        *lock(&STATE.started) = Some(tx);
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, std::ptr::null_mut(), Some(slow)),
            S_OK
        );
        rx.recv().unwrap();

        let q_addr = q as usize;
        let term = std::thread::spawn(move || {
            XTaskQueueTerminate(
                q_addr as *const Queue,
                true,
                std::ptr::null_mut(),
                Some(terminated),
            )
        });

        std::thread::sleep(Duration::from_millis(30));
        assert!(!term.is_finished(), "terminate(wait=true) returned early");

        {
            let (lock_flag, cv) = &STATE.release;
            *lock(lock_flag) = true;
            cv.notify_all();
        }
        assert_eq!(term.join().unwrap(), S_OK);
        assert!(STATE.callback_done.load(Ordering::SeqCst));
        assert!(STATE.terminated_saw_done.load(Ordering::SeqCst));
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn terminate_no_wait_returns_immediately_and_notifies_when_inflight_exits() {
        use std::sync::mpsc::channel;

        struct State {
            started: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release: (Mutex<bool>, Condvar),
            callback_done: AtomicBool,
            terminated: Mutex<Option<std::sync::mpsc::Sender<bool>>>,
        }

        static STATE: LazyLock<State> = LazyLock::new(|| State {
            started: Mutex::new(None),
            release: (Mutex::new(false), Condvar::new()),
            callback_done: AtomicBool::new(false),
            terminated: Mutex::new(None),
        });

        extern "system" fn slow(_: *mut c_void, canceled: bool) {
            assert!(!canceled);
            if let Some(tx) = lock(&STATE.started).take() {
                let _ = tx.send(());
            }
            let (lock_flag, cv) = &STATE.release;
            let mut released = lock(lock_flag);
            while !*released {
                released = cv.wait(released).unwrap();
            }
            STATE.callback_done.store(true, Ordering::SeqCst);
        }

        extern "system" fn terminated(_: *mut c_void) {
            if let Some(tx) = lock(&STATE.terminated).take() {
                let _ = tx.send(STATE.callback_done.load(Ordering::SeqCst));
            }
        }

        let (start_tx, start_rx) = channel();
        let (done_tx, done_rx) = channel();
        *lock(&STATE.started) = Some(start_tx);
        *lock(&STATE.terminated) = Some(done_tx);

        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, std::ptr::null_mut(), Some(slow)),
            S_OK
        );
        start_rx.recv().unwrap();

        // Closing the handle immediately after async terminate must still invoke the
        // termination callback once the running work item exits.
        assert_eq!(
            XTaskQueueTerminate(q, false, std::ptr::null_mut(), Some(terminated)),
            S_OK
        );
        XTaskQueueCloseHandle(q);
        assert!(done_rx.try_recv().is_err());

        {
            let (lock_flag, cv) = &STATE.release;
            *lock(lock_flag) = true;
            cv.notify_all();
        }
        assert!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap());
    }

    #[test]
    fn terminate_wait_inside_callback_does_not_deadlock() {
        use std::sync::mpsc::channel;

        static DONE: Mutex<Option<std::sync::mpsc::Sender<HRESULT>>> = Mutex::new(None);
        extern "system" fn self_terminate(context: *mut c_void, canceled: bool) {
            assert!(!canceled);
            let hr = XTaskQueueTerminate(context.cast(), true, std::ptr::null_mut(), None);
            if let Some(tx) = lock(&DONE).take() {
                let _ = tx.send(hr);
            }
        }

        let (tx, rx) = channel();
        *lock(&DONE) = Some(tx);
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, q.cast_mut().cast(), Some(self_terminate)),
            S_OK
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), S_OK);
        XTaskQueueCloseHandle(q);
    }
}

/// Sizes and offsets as the GDK 2610 headers lay them out (a C++ probe
/// compiled against them).
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_gdk() {
        assert_layout!(AsyncBlock, 56, { queue: 0, context: 8, callback: 16, internal: 24 });
        assert_layout!(ProviderData, 32, { block: 0, buffer_size: 8, buffer: 16, context: 24 });
    }
}
