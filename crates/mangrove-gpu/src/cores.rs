//! Which kinds of core our busy threads run on, from the Mac's kernel
//! (`MANGROVE_CORES=watch`), and the submit worker kept on the fastest ones
//! (`MANGROVE_CORES=auto`).
//!
//! Apple's recent chips have two kinds of fast core: the M5 Max has 6
//! Super cores (perf level 0) and 12 Performance cores (perf level 1), the
//! chips before Performance and Efficiency cores. A Performance core of an
//! M5 Max retires fewer instructions a cycle than a Super core: in a world
//! frame of Grand Theft Auto VI 1.2-1.3 against 1.7-2.1 on `mangrove-submit`
//! (the kernel's per-perf-level counters), so its work there takes about
//! 1.5 times as long.
//!
//! **Where a thread runs is decided by its Mach priority**, not by a QoS
//! class: among runnable threads the higher priority gets the fastest
//! cores, equal ones are spread over all of them, and only
//! `QOS_CLASS_BACKGROUND` (`taskpolicy -b`) is kept off the fastest
//! altogether. A QoS class cannot be given to a Wine thread anyway: the
//! wineserver sets each thread's Mach policies (`server/thread.c`,
//! `apply_thread_priority`), after which `pthread_set_qos_class_self_np`
//! fails with EPERM. What Wine does offer is the Windows priority: each
//! step is 4.5 Mach levels, `THREAD_PRIORITY_HIGHEST` 9 above normal (40 at
//! nice 0). One to four busy threads at HIGHEST stay 99.6-99.9 % on the
//! Super cores of an M5 Max beside 6, 12 or 18 busy normal threads.
//!
//! - `MANGROVE_CORES=watch`: the frame report gets the kernel's account
//!   ([`kernel_lines`], `crate::darwin`): for every busy thread the share of
//!   the time since the last report it spent on a core of each kind, and
//!   waiting, with its Mach priority, the clocks and the instructions a
//!   cycle. Nothing is raised.
//! - `MANGROVE_CORES=auto` (or `1`): the same line, and the threads of the
//!   submit worker's chain ([`CHAIN`]) run at `THREAD_PRIORITY_HIGHEST`,
//!   as many as the Mac has cores of its fastest level ([`Plan`]). Here the
//!   chain is `mangrove-submit`, and with `MANGROVE_SYNC_PARALLEL=<n>` the
//!   `n - 1` heap-sync part threads that help it (`mangrove-sync-par`). The
//!   level is read from the kernel (`hw.perflevel0.physicalcpu`), else from
//!   `MANGROVE_HW_CORES_*`.
//! - `MANGROVE_HOST_QOS=1` (ignored with `MANGROVE_CORES=auto`): every thread
//!   of ours that a frame waits for at `THREAD_PRIORITY_HIGHEST`, the plan
//!   or not: `mangrove-submit`, `mangrove-flight`, the translation pool
//!   (`mangrove-translate-*`, `MANGROVE_DEFER_RECORD`), the heap-sync part
//!   threads (`mangrove-sync-par`, `MANGROVE_SYNC_PARALLEL`) and mangrove-d3d12's
//!   completion thread. The pipeline workers stay below normal, and the
//!   title's threads, its presenting thread too, as the title set them.
//!   `MANGROVE_HOST_QOS=critical`: `mangrove-submit` at
//!   `THREAD_PRIORITY_TIME_CRITICAL` instead (a fixed Mach priority 63, as
//!   the title's own presenting thread runs).
#![allow(dead_code)]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Our threads a frame waits for, by what they do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// `mangrove-submit`: prepares the host submissions.
    Submit,
    /// `mangrove-flight`: lands them once the GPU is done.
    Flight,
    /// `mangrove-prep-next` (`MANGROVE_PREP_OVERLAP`): prepares the next
    /// flight while the GPU runs this one (D3 step 6). Raised with
    /// `MANGROVE_PREP_NEXT_QOS=1` ([`prep_next_qos`]), counted in the plan.
    PrepNext,
    /// `mangrove-translate-*`: translates the title's lists
    /// (`MANGROVE_DEFER_RECORD`).
    Translate,
    /// `mangrove-sync-par *`: make parts of the submit worker's heap syncs
    /// beside it (`MANGROVE_SYNC_PARALLEL`).
    SyncPart,
    /// `mangrove-sync-help *` (`MANGROVE_SYNC_PARTS`): parts of a heap sync
    /// beyond those that fit the fastest cores. They take chunks of a
    /// batch's queue but never its last ones, so the worker does not wait
    /// for them; as started, never raised by the plan.
    SyncHelp,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::Submit => "mangrove-submit",
            Role::Flight => "mangrove-flight",
            Role::PrepNext => "mangrove-prep-next",
            Role::Translate => "mangrove-translate",
            Role::SyncPart => "mangrove-sync-par",
            Role::SyncHelp => "mangrove-sync-help",
        }
    }

    /// The Windows priority `MANGROVE_HOST_QOS` gives the role.
    fn raised_to(self, mode: Qos) -> i32 {
        match (self, mode) {
            (Role::Submit, Qos::Critical) => THREAD_PRIORITY_TIME_CRITICAL,
            _ => THREAD_PRIORITY_HIGHEST,
        }
    }
}

/// The submit worker's chain, in the order a frame waits for it, with each
/// role's threads.
pub const CHAIN: [(Role, u32); 1] = [(Role::Submit, 1)];

/// [`CHAIN`] with the switches of this run: with `MANGROVE_SYNC_PARALLEL=<n>`
/// the `n - 1` threads that make parts of the worker's heap syncs, raised
/// with it or left as started together.
pub fn chain() -> Vec<(Role, u32)> {
    #[cfg(windows)]
    let parts = crate::sync_parallel::threads().saturating_sub(1);
    #[cfg(not(windows))]
    let parts = 0;
    let mut chain = CHAIN.to_vec();
    // D3 step 6: the thread that prepares the next flight is on the fastest
    // cores too, so the overlap does not run on an efficiency core; the plan
    // counts it, so the raised threads stay at most the fastest level's cores.
    if prep_next_qos() {
        chain.push((Role::PrepNext, 1));
    }
    chain.push((Role::SyncPart, parts));
    chain
}

const THREAD_PRIORITY_HIGHEST: i32 = 2;
const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

/// `MANGROVE_PREP_NEXT_QOS=1` (off by default, D3 step 6): `mangrove-prep-next`
/// (the thread of `MANGROVE_PREP_OVERLAP=1`) is raised to
/// `THREAD_PRIORITY_HIGHEST` as the submit worker is: by the plan of
/// `MANGROVE_CORES=auto`, which counts it among the threads kept at most the
/// fastest level's cores, or with `MANGROVE_HOST_QOS`. A QoS class cannot do
/// this under Wine (the wineserver owns each thread's Mach policies and
/// `pthread_set_qos_class_self_np` fails with EPERM), so the Windows priority
/// is the lever.
pub fn prep_next_qos() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_PREP_NEXT_QOS"))
}

/// The calling thread does `role`: raised if `MANGROVE_CORES`' plan says so,
/// else with `MANGROVE_HOST_QOS`. Called once, as the thread starts.
pub fn started(role: Role) {
    if role == Role::PrepNext && !prep_next_qos() {
        return;
    }
    if let Some(plan) = plan() {
        if plan.raises(role) {
            raise_this_thread(THREAD_PRIORITY_HIGHEST);
        }
    } else if let Some(mode) = qos() {
        raise_this_thread(role.raised_to(mode));
    }
}

/// `MANGROVE_HOST_QOS`: how our threads a frame waits for are raised.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Qos {
    /// `1` (anything but the values below): `THREAD_PRIORITY_HIGHEST`.
    Highest,
    /// `critical`: `mangrove-submit` at `THREAD_PRIORITY_TIME_CRITICAL`, the
    /// rest at `THREAD_PRIORITY_HIGHEST`.
    Critical,
}

fn parse_qos(value: Option<&str>) -> Option<Qos> {
    match value?.trim() {
        "" | "0" | "off" => None,
        "critical" | "time-critical" | "15" => Some(Qos::Critical),
        _ => Some(Qos::Highest),
    }
}

/// What `MANGROVE_HOST_QOS` asks for; `None` with `MANGROVE_CORES=auto`,
/// whose plan decides then.
pub fn qos() -> Option<Qos> {
    static Q: OnceLock<Option<Qos>> = OnceLock::new();
    *Q.get_or_init(|| {
        let q = parse_qos(std::env::var("MANGROVE_HOST_QOS").ok().as_deref());
        if q.is_some() && plan().is_some() {
            tracing::info!(
                "MANGROVE_HOST_QOS is ignored: MANGROVE_CORES decides which threads are raised"
            );
            return None;
        }
        if let Some(q) = q {
            tracing::info!(
                ?q,
                "our threads a frame waits for (mangrove-submit, -flight, -translate, mangrove-d3d12 \
                 completion) raised to THREAD_PRIORITY_HIGHEST{} (MANGROVE_HOST_QOS)",
                if q == Qos::Critical {
                    ", mangrove-submit to TIME_CRITICAL"
                } else {
                    ""
                }
            );
        }
        q
    })
}

/// The presenting thread is in PresentX: its kernel id is noted, so that
/// the kernel's account names it.
pub fn presenting() {
    if watching() && !PRESENTER_KNOWN.with(Cell::get) {
        PRESENTER_KNOWN.with(|k| k.set(true));
        if let Some(id) = crate::darwin::thread_id() {
            PRESENTER_ID.store(id, Relaxed);
        }
    }
}

/// The presenting thread's kernel id, once it presented.
static PRESENTER_ID: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PRESENTER_KNOWN: Cell<bool> = const { Cell::new(false) };
}

// ---------------------------------------------------------------------------
// `MANGROVE_CORES`: the chain on the fastest cores, as many threads as fit.

/// `MANGROVE_CORES`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cores {
    /// Unset, empty, `0` or `off`.
    Off,
    /// `watch`: the kernel's account in the frame report, no thread raised
    /// (the other side of a comparison with `auto`).
    Watch,
    /// `auto`, `1`, anything else: the plan, and the account.
    Auto,
}

fn parse_cores(value: Option<&str>) -> Cores {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Cores::Off,
        Some("watch") => Cores::Watch,
        Some(_) => Cores::Auto,
    }
}

/// What `MANGROVE_CORES` asks for.
pub fn cores_switch() -> Cores {
    static ON: OnceLock<Cores> = OnceLock::new();
    *ON.get_or_init(|| parse_cores(std::env::var("MANGROVE_CORES").ok().as_deref()))
}

/// Which of our threads run at `THREAD_PRIORITY_HIGHEST`, from the Mac's
/// cores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The cores, "6 Super + 12 Performance".
    pub cores: String,
    /// Cores of the fastest level: as many threads are raised at most.
    pub top: u32,
    /// The fastest level's name.
    pub top_name: String,
    /// The roles raised, with their threads.
    pub raised: Vec<(Role, u32)>,
    /// Roles of the chain left as started: with them more threads would be
    /// raised than the fastest level has cores.
    pub left: Vec<(Role, u32)>,
    /// `MANGROVE_SYNC_PARTS`: threads of a role raised in part, left as
    /// started because they only help (`mangrove-sync-help`).
    pub helping: Vec<(Role, u32)>,
}

/// How many of a heap sync's part threads fit the fastest level beside the
/// rest of the chain: the submit worker, and with `overlap`
/// (`MANGROVE_PREP_OVERLAP`) mangrove-prep-next, which syncs ahead and helps
/// on its own core though the plan does not raise it. 4 of 6 Super cores
/// with the overlap. With `MANGROVE_SYNC_PARTS` that many are raised and the
/// others only help.
pub fn sync_fit(layout: &crate::darwin::Layout, overlap: bool) -> u32 {
    layout.top().saturating_sub(1 + u32::from(overlap))
}

impl Plan {
    /// The plan for a Mac's cores and a chain (roles in the order a frame
    /// waits for them, with their threads). A role is raised whole or not
    /// at all, as long as the raised threads number no more than the fastest
    /// level's cores: a raised thread too many pushes another raised one
    /// off them (six busy raised threads keep 79-88 % of their time on six
    /// Super cores, four 99.6 %).
    pub fn of(layout: &crate::darwin::Layout, chain: &[(Role, u32)]) -> Self {
        let top = layout.top();
        let (mut raised, mut left, mut used) = (Vec::new(), Vec::new(), 0);
        for &(role, threads) in chain {
            if threads == 0 {
                continue;
            }
            if used + threads <= top {
                used += threads;
                raised.push((role, threads));
            } else {
                left.push((role, threads));
            }
        }
        Self {
            cores: layout.text(),
            top,
            top_name: layout.name(0).to_owned(),
            raised,
            left,
            helping: Vec::new(),
        }
    }

    /// The plan with `MANGROVE_SYNC_PARTS`: a heap sync's parts come from a
    /// queue of chunks (`crate::sync_parallel`), so its `sync_pool` threads
    /// need not be alike. As many of them are raised as fit the fastest
    /// level beside the rest of the chain ([`sync_fit`]), the others are
    /// `mangrove-sync-help`, as started.
    pub fn of_split(layout: &crate::darwin::Layout, sync_pool: u32, overlap: bool) -> Self {
        Self::of_split_with(layout, sync_pool, overlap, overlap && prep_next_qos())
    }

    /// [`Self::of_split`] with `prep_next`: mangrove-prep-next is raised too
    /// (`MANGROVE_PREP_NEXT_QOS`); it is the thread [`sync_fit`] already keeps
    /// a core for, so the raised threads stay within the fastest level.
    pub fn of_split_with(
        layout: &crate::darwin::Layout,
        sync_pool: u32,
        overlap: bool,
        prep_next: bool,
    ) -> Self {
        let fit = sync_fit(layout, overlap).min(sync_pool);
        let mut chain = vec![(Role::Submit, 1)];
        if prep_next {
            chain.push((Role::PrepNext, 1));
        }
        chain.push((Role::SyncPart, fit));
        let mut plan = Self::of(layout, &chain);
        if sync_pool > fit {
            plan.helping = vec![(Role::SyncHelp, sync_pool - fit)];
        }
        plan
    }

    /// Whether `role`'s threads are raised.
    pub fn raises(&self, role: Role) -> bool {
        self.raised.iter().any(|&(r, _)| r == role)
    }

    /// Threads raised.
    pub fn threads(&self) -> u32 {
        self.raised.iter().map(|&(_, n)| n).sum()
    }

    /// "6 Super + 12 Performance cores; at THREAD_PRIORITY_HIGHEST 1
    /// threads for 6 Super cores: mangrove-submit; ...".
    pub fn text(&self) -> String {
        let list = |roles: &[(Role, u32)]| -> String {
            let each: Vec<String> = roles
                .iter()
                .map(|&(r, n)| {
                    if n > 1 {
                        format!("{} x{n}", r.name())
                    } else {
                        r.name().to_owned()
                    }
                })
                .collect();
            each.join(", ")
        };
        let mut s = format!(
            "{} cores; at THREAD_PRIORITY_HIGHEST {} threads for {} {} cores: {}",
            self.cores,
            self.threads(),
            self.top,
            self.top_name,
            list(&self.raised)
        );
        if !self.left.is_empty() {
            s.push_str(&format!(
                "; as started, they would be more than the {} cores: {}",
                self.top_name,
                list(&self.left)
            ));
        }
        if !self.helping.is_empty() {
            s.push_str(&format!(
                "; as started, they take chunks of a heap sync but never the last (MANGROVE_SYNC_PARTS): {}",
                list(&self.helping)
            ));
        }
        s.push_str("; the pools as started");
        s
    }
}

/// `MANGROVE_CORES`' plan, if the switch is on and the Mac's cores are known.
pub fn plan() -> Option<&'static Plan> {
    static P: OnceLock<Option<Plan>> = OnceLock::new();
    P.get_or_init(|| {
        if cores_switch() != Cores::Auto {
            return None;
        }
        let Some(layout) = crate::darwin::layout() else {
            tracing::warn!(
                "MANGROVE_CORES: the Mac's cores are not known (the kernel cannot be asked from here, and \
                 MANGROVE_HW_CORES_* are not set): no thread is raised"
            );
            return None;
        };
        #[cfg(windows)]
        let split = crate::sync_parallel::scheme().map(|s| (s.pool, crate::prep_overlap::on()));
        #[cfg(not(windows))]
        let split: Option<(u32, bool)> = None;
        let plan = match split {
            Some((pool, overlap)) => Plan::of_split(layout, pool, overlap),
            None => Plan::of(layout, &chain()),
        };
        tracing::info!(
            "the chain's threads placed from the Mac's cores (MANGROVE_CORES): {}",
            plan.text()
        );
        Some(plan)
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// The kernel's account: time on each kind of core, by thread.

/// Whether the kernel's account is in the frame report.
pub fn watching() -> bool {
    cores_switch() != Cores::Off
}

/// Threads of one name (a pool), or one thread, over a span.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Group {
    pub name: String,
    pub threads: u32,
    /// The lowest and highest Mach priority among them.
    pub priority: (i32, i32),
    /// Processor time on each perf level, ns; cycles and instructions there.
    pub ns: [f64; crate::darwin::LEVELS],
    pub cycles: [f64; crate::darwin::LEVELS],
    pub instructions: [f64; crate::darwin::LEVELS],
    /// One of ours (its name begins with "mangrove").
    pub ours: bool,
}

impl Group {
    fn all(&self) -> f64 {
        self.ns.iter().sum()
    }
}

/// "mangrove-translate-3", "mangrove-prep 2", "dstorage 1": the pool's name.
fn group_name(name: &str) -> &str {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if stem.len() < name.len() && (stem.ends_with('-') || stem.ends_with(' ')) {
        &stem[..stem.len() - 1]
    } else {
        name
    }
}

/// The threads' time since `before` (a thread's counters then, by id; a
/// thread not in it started since), grouped by name: the presenting thread
/// alone, pools summed, threads without a name by their priority.
pub fn account(
    now: &[crate::darwin::Thread],
    before: &std::collections::HashMap<u64, [crate::darwin::LevelCounts; crate::darwin::LEVELS]>,
    presenter: u64,
) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for t in now {
        let name = if t.id == presenter && presenter != 0 {
            "the presenting thread".to_owned()
        } else if t.name.is_empty() {
            format!("unnamed at priority {}", t.priority)
        } else {
            group_name(&t.name).to_owned()
        };
        let zero = [crate::darwin::LevelCounts::default(); crate::darwin::LEVELS];
        let was = before.get(&t.id).unwrap_or(&zero);
        let at = match groups.iter().position(|g| g.name == name) {
            Some(i) => i,
            None => {
                groups.push(Group {
                    ours: name.starts_with("mangrove"),
                    name,
                    priority: (t.priority, t.priority),
                    ..Group::default()
                });
                groups.len() - 1
            }
        };
        let g = &mut groups[at];
        g.threads += 1;
        g.priority = (g.priority.0.min(t.priority), g.priority.1.max(t.priority));
        for (l, (c, w)) in t.counts.iter().zip(was).enumerate() {
            g.ns[l] += (c.ns() - w.ns()).max(0.0);
            g.cycles[l] += c.cycles.saturating_sub(w.cycles) as f64;
            g.instructions[l] += c.instructions.saturating_sub(w.instructions) as f64;
        }
    }
    groups.sort_by(|a, b| b.all().total_cmp(&a.all()));
    groups
}

/// The account as the frame report's line: `span_ns` is the time the
/// groups' counters cover, `names` the two perf levels' names and `top` the
/// fastest level's cores.
pub fn account_text(groups: &[Group], span_ns: f64, names: [&str; 2], top: u32) -> String {
    let span = span_ns.max(1.0);
    let one = |g: &Group| -> String {
        let n = f64::from(g.threads.max(1));
        let on = [100.0 * g.ns[0] / span / n, 100.0 * g.ns[1] / span / n];
        let priority = if g.priority.0 == g.priority.1 {
            format!("{}", g.priority.0)
        } else {
            format!("{}-{}", g.priority.0, g.priority.1)
        };
        format!(
            "{}{} [{priority}] {} {:.0} %, {} {:.0} %, waiting {:.0} %",
            g.name,
            if g.threads > 1 {
                format!(" x{} each", g.threads)
            } else {
                String::new()
            },
            names[0],
            on[0],
            names[1],
            on[1],
            (100.0 - on[0] - on[1]).max(0.0)
        )
    };
    // A group counts from 2 % of a core.
    let busy = |g: &&Group| g.all() >= 0.02 * span;
    let presenter: Vec<String> = groups
        .iter()
        .filter(|g| g.name == "the presenting thread")
        .map(one)
        .collect();
    let ours: Vec<String> = groups
        .iter()
        .filter(|g| g.ours)
        .filter(busy)
        .map(one)
        .collect();
    let others: Vec<String> = groups
        .iter()
        .filter(|g| !g.ours && g.name != "the presenting thread")
        .filter(busy)
        .take(10)
        .map(one)
        .collect();
    let sum = |f: fn(&Group) -> [f64; 2]| -> [f64; 2] {
        groups
            .iter()
            .map(f)
            .fold([0.0, 0.0], |a, b| [a[0] + b[0], a[1] + b[1]])
    };
    let (ns, cycles, instructions) = (sum(|g| g.ns), sum(|g| g.cycles), sum(|g| g.instructions));
    let all = ns[0] + ns[1];
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let chain = groups.iter().find(|g| g.name == "mangrove-submit");
    format!(
        "core time by the kernel's counters over {:.1} s (share of that time on a {} core, on a {} core, and \
         waiting or asleep; [Mach priority]): {}; ours: {}; the title's and Wine's: {}; all {} threads: {:.1} cores \
         busy, {:.0} % of that on {} cores, which they keep {:.0} % busy ({top} of them); clocks {:.2} GHz on {}, \
         {:.2} GHz on {}; instructions a cycle {:.2} and {:.2}{}",
        span / 1e9,
        names[0],
        names[1],
        if presenter.is_empty() {
            "the presenting thread not seen yet".into()
        } else {
            presenter.join(", ")
        },
        if ours.is_empty() {
            "none busy".into()
        } else {
            ours.join("; ")
        },
        if others.is_empty() {
            "none busy".into()
        } else {
            others.join("; ")
        },
        groups.iter().map(|g| g.threads).sum::<u32>(),
        all / span,
        100.0 * ratio(ns[0], all),
        names[0],
        100.0 * ratio(ns[0], span * f64::from(top.max(1))),
        ratio(cycles[0], ns[0]),
        names[0],
        ratio(cycles[1], ns[1]),
        names[1],
        ratio(instructions[0], cycles[0]),
        ratio(instructions[1], cycles[1]),
        match chain {
            Some(g) => format!(
                " (mangrove-submit {:.2} and {:.2})",
                ratio(g.instructions[0], g.cycles[0]),
                ratio(g.instructions[1], g.cycles[1])
            ),
            None => String::new(),
        }
    )
}

/// The counters at the last report.
struct Seen {
    at: std::time::Instant,
    counts: std::collections::HashMap<u64, [crate::darwin::LevelCounts; crate::darwin::LEVELS]>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// The kernel's account since the last call, for the frame report: one
/// line, none on the first call or where the kernel cannot be asked.
pub fn kernel_lines() -> Vec<String> {
    if !watching() {
        return Vec::new();
    }
    let Some(threads) = crate::darwin::threads() else {
        return Vec::new();
    };
    let now = std::time::Instant::now();
    let counts = threads.iter().map(|t| (t.id, t.counts)).collect();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let line = seen.as_ref().map(|was| {
        let groups = account(&threads, &was.counts, PRESENTER_ID.load(Relaxed));
        let (names, top) = match crate::darwin::layout() {
            Some(l) => ([l.name(0).to_owned(), l.name(1).to_owned()], l.top()),
            None => (["level 0".to_owned(), "level 1".to_owned()], 1),
        };
        format!(
            "{}; {}",
            account_text(
                &groups,
                (now - was.at).as_nanos() as f64,
                [names[0].as_str(), names[1].as_str()],
                top
            ),
            raised()
        )
    });
    *seen = Some(Seen { at: now, counts });
    line.into_iter().collect()
}

/// Logs [`kernel_lines`].
pub fn log() {
    for line in kernel_lines() {
        tracing::info!("{line}");
    }
}

static RAISED: Mutex<Vec<(i32, i32, u64)>> = Mutex::new(Vec::new());

/// The calling thread at `priority` or above (never lowered).
fn raise_this_thread(priority: i32) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority,
        };
        // THREAD_PRIORITY_ERROR_RETURN.
        const ERROR: i32 = 0x7fff_ffff;
        // SAFETY: the calling thread's own priority.
        let (from, to) = unsafe {
            let now = GetThreadPriority(GetCurrentThread());
            if now == ERROR || now >= priority {
                (now, now)
            } else if SetThreadPriority(GetCurrentThread(), priority) != 0 {
                (now, priority)
            } else {
                (now, now)
            }
        };
        let mut r = RAISED.lock().unwrap_or_else(|e| e.into_inner());
        match r.iter_mut().find(|(f, t, _)| *f == from && *t == to) {
            Some((.., n)) => *n += 1,
            None => r.push((from, to, 1)),
        }
    }
    #[cfg(not(windows))]
    let _ = priority;
}

/// What `MANGROVE_CORES` raised, for the frame report.
pub fn raised() -> String {
    let r = RAISED.lock().unwrap_or_else(|e| e.into_inner());
    let each: Vec<String> = r
        .iter()
        .map(|&(f, t, n)| format!("{f}->{t} x{n}"))
        .collect();
    let each = if each.is_empty() {
        "none".into()
    } else {
        each.join(", ")
    };
    if let Some(plan) = plan() {
        format!(
            "MANGROVE_CORES: {}; Windows priorities raised so far (from->to): {each}",
            plan.text()
        )
    } else if let Some(q) = qos() {
        format!("MANGROVE_HOST_QOS={q:?}; Windows priorities raised so far (from->to): {each}")
    } else {
        "our threads as started (MANGROVE_CORES not auto, MANGROVE_HOST_QOS unset)".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MANGROVE_SYNC_PARTS`: of a sync's part threads as many are raised as
    /// fit beside the rest of the chain, the others help as started; no
    /// role is left out because its whole does not fit.
    #[test]
    fn prep_next_is_raised_inside_the_fastest_levels_budget() {
        let m5max = layout(&[("Super", 6), ("Performance", 12)]);
        let p = Plan::of_split_with(&m5max, 7, true, true);
        assert_eq!(
            p.raised,
            [(Role::Submit, 1), (Role::PrepNext, 1), (Role::SyncPart, 4)]
        );
        assert!(p.raises(Role::PrepNext));
        assert_eq!(p.threads(), 6);
        assert!(p.threads() <= p.top);
        let off = Plan::of_split_with(&m5max, 7, true, false);
        assert!(!off.raises(Role::PrepNext));
        // Without enough cores the whole role is left as started.
        let small = layout(&[("Performance", 1)]);
        let p = Plan::of_split_with(&small, 0, true, true);
        assert_eq!(p.raised, [(Role::Submit, 1)]);
        assert_eq!(p.left, [(Role::PrepNext, 1)]);
    }

    #[test]
    fn the_split_plan_raises_the_parts_that_fit_and_leaves_the_rest_helping() {
        let m5max = layout(&[("Super", 6), ("Performance", 12)]);
        assert_eq!(sync_fit(&m5max, true), 4);
        assert_eq!(sync_fit(&m5max, false), 5);
        // Seven part threads (as MANGROVE_SYNC_PARALLEL=8 has): four of
        // them raised, three helping; whole-or-nothing left all seven.
        let p = Plan::of_split(&m5max, 7, true);
        assert_eq!(p.raised, [(Role::Submit, 1), (Role::SyncPart, 4)]);
        assert!(p.left.is_empty());
        assert_eq!(p.helping, [(Role::SyncHelp, 3)]);
        assert_eq!(p.threads(), 5);
        assert!(
            p.raises(Role::SyncPart) && !p.raises(Role::SyncHelp) && !p.raises(Role::Translate)
        );
        assert_eq!(
            p.text(),
            "6 Super + 12 Performance cores; at THREAD_PRIORITY_HIGHEST 5 threads for 6 Super cores: \
             mangrove-submit, mangrove-sync-par x4; as started, they take chunks of a heap sync but never the last \
             (MANGROVE_SYNC_PARTS): mangrove-sync-help x3; the pools as started"
        );
        let whole = Plan::of(&m5max, &[(Role::Submit, 1), (Role::SyncPart, 7)]);
        assert_eq!(
            whole.left,
            [(Role::SyncPart, 7)],
            "without the switch all seven are left"
        );
        // Three part threads fit whole: as the plan without the switch,
        // nothing helping.
        let p = Plan::of_split(&m5max, 3, true);
        assert_eq!(
            p,
            Plan::of(&m5max, &[(Role::Submit, 1), (Role::SyncPart, 3)])
        );
        // Two fast cores: none fits beside the worker and the overlap
        // helper, every part helps.
        let two = layout(&[("Performance", 2), ("Efficiency", 4)]);
        assert_eq!(sync_fit(&two, true), 0);
        let p = Plan::of_split(&two, 1, true);
        assert_eq!(p.raised, [(Role::Submit, 1)]);
        assert_eq!(p.helping, [(Role::SyncHelp, 1)]);
        assert!(!p.raises(Role::SyncPart));
    }

    fn layout(levels: &[(&str, u32)]) -> crate::darwin::Layout {
        crate::darwin::Layout {
            levels: levels
                .iter()
                .map(|&(name, cores)| crate::darwin::Level {
                    name: name.into(),
                    cores,
                })
                .collect(),
        }
    }

    #[test]
    fn host_qos_raises_our_threads_a_frame_waits_for() {
        for off in [None, Some(""), Some("0"), Some(" off ")] {
            assert_eq!(parse_qos(off), None);
        }
        assert_eq!(parse_qos(Some("1")), Some(Qos::Highest));
        assert_eq!(parse_qos(Some("critical")), Some(Qos::Critical));
        assert_eq!(parse_qos(Some("15")), Some(Qos::Critical));
        for role in [
            Role::Submit,
            Role::Flight,
            Role::PrepNext,
            Role::Translate,
            Role::SyncPart,
        ] {
            assert_eq!(role.raised_to(Qos::Highest), THREAD_PRIORITY_HIGHEST);
        }
        assert_eq!(
            Role::Submit.raised_to(Qos::Critical),
            THREAD_PRIORITY_TIME_CRITICAL
        );
        assert_eq!(
            Role::Flight.raised_to(Qos::Critical),
            THREAD_PRIORITY_HIGHEST
        );
        assert_eq!(
            Role::Translate.raised_to(Qos::Critical),
            THREAD_PRIORITY_HIGHEST
        );
    }

    #[test]
    fn the_plan_raises_as_many_threads_as_the_fastest_level_has_cores() {
        for off in [None, Some("0"), Some(" off "), Some("")] {
            assert_eq!(parse_cores(off), Cores::Off);
        }
        assert_eq!(parse_cores(Some("watch")), Cores::Watch);
        assert_eq!(parse_cores(Some("auto")), Cores::Auto);
        assert_eq!(parse_cores(Some("1")), Cores::Auto);
        let m5max = layout(&[("Super", 6), ("Performance", 12)]);
        let p = Plan::of(&m5max, &CHAIN);
        assert_eq!(p.raised, [(Role::Submit, 1)]);
        assert!(p.left.is_empty() && p.raises(Role::Submit));
        assert_eq!(
            p.text(),
            "6 Super + 12 Performance cores; at THREAD_PRIORITY_HIGHEST 1 threads for 6 Super cores: \
             mangrove-submit; the pools as started"
        );
        // A role whose threads would be more than the fastest cores stays
        // as started, whole; the ones after it that fit are raised.
        let small = layout(&[("Performance", 4), ("Efficiency", 6)]);
        let p = Plan::of(&small, &[(Role::Submit, 5), (Role::Submit, 0)]);
        assert_eq!(
            (p.threads(), p.left.as_slice()),
            (0, &[(Role::Submit, 5)][..])
        );
        assert!(
            p.text().contains(
                "as started, they would be more than the Performance cores: mangrove-submit x5"
            ),
            "{}",
            p.text()
        );
        let p = Plan::of(&small, &CHAIN);
        assert_eq!(p.raised, [(Role::Submit, 1)]);
    }

    /// `MANGROVE_SYNC_PARALLEL`'s part threads are raised with the worker
    /// while they fit the fastest cores beside it, else left as started
    /// together (four parts on an M5 Max: raised; eight: three plus the
    /// worker would fit, seven do not).
    #[test]
    fn the_plan_raises_the_heap_sync_parts_that_fit_whole() {
        let m5max = layout(&[("Super", 6), ("Performance", 12)]);
        let four = Plan::of(&m5max, &[(Role::Submit, 1), (Role::SyncPart, 3)]);
        assert_eq!(four.raised, [(Role::Submit, 1), (Role::SyncPart, 3)]);
        assert!(
            four.text()
                .contains("mangrove-submit, mangrove-sync-par x3")
        );
        let eight = Plan::of(&m5max, &[(Role::Submit, 1), (Role::SyncPart, 7)]);
        assert_eq!(eight.raised, [(Role::Submit, 1)]);
        assert_eq!(eight.left, [(Role::SyncPart, 7)]);
        assert!(!eight.raises(Role::SyncPart));
        // Off: no part threads, the chain as before.
        let off = Plan::of(&m5max, &[(Role::Submit, 1), (Role::SyncPart, 0)]);
        assert_eq!(off, Plan::of(&m5max, &CHAIN));
    }

    #[test]
    fn the_kernels_account_groups_threads_and_reads_as_shares() {
        use crate::darwin::{LevelCounts, Thread};
        assert_eq!(group_name("mangrove-prep-next"), "mangrove-prep-next");
        assert_eq!(group_name("mangrove-translate-3"), "mangrove-translate");
        assert_eq!(group_name("mangrove-sync-par 2"), "mangrove-sync-par");
        assert_eq!(group_name("mangrove-submit"), "mangrove-submit");
        assert_eq!(group_name("BinkAsy0"), "BinkAsy0");
        // Ticks of 125/3 ns: 24 ticks a microsecond.
        let counts = |super_ms: u64, performance_ms: u64| -> [LevelCounts; 2] {
            let level = |ms: u64, ghz: f64, ipc: f64| LevelCounts {
                user: ms * 24_000,
                system: 0,
                cycles: (ms as f64 * 1e6 * ghz) as u64,
                instructions: (ms as f64 * 1e6 * ghz * ipc) as u64,
                energy_nj: 0,
            };
            [level(super_ms, 4.0, 2.0), level(performance_ms, 4.3, 1.25)]
        };
        let thread = |id: u64, name: &str, priority: i32, c: [LevelCounts; 2]| Thread {
            id,
            name: name.into(),
            priority,
            counts: c,
        };
        let before: std::collections::HashMap<u64, [LevelCounts; 2]> = [
            (1, counts(100, 100)),
            (2, counts(0, 0)),
            (3, counts(0, 0)),
            (4, counts(50, 0)),
        ]
        .into();
        let now = [
            thread(1, "mangrove-submit", 26, counts(400, 300)),
            thread(2, "mangrove-translate-0", 26, counts(100, 100)),
            thread(3, "mangrove-translate-1", 26, counts(100, 300)),
            thread(4, "", 58, counts(250, 0)),
            // Started since, idle.
            thread(5, "", 35, counts(1, 0)),
        ];
        let groups = account(&now, &before, 4);
        assert_eq!(groups[0].name, "mangrove-translate");
        assert_eq!((groups[0].threads, groups[0].ours), (2, true));
        assert_eq!(groups[1].name, "mangrove-submit");
        assert_eq!(groups[2].name, "the presenting thread");
        assert_eq!(groups[3].name, "unnamed at priority 35");
        let text = account_text(&groups, 1e9, ["Super", "Performance"], 6);
        assert!(
            text.contains("the presenting thread [58] Super 20 %, Performance 0 %, waiting 80 %"),
            "{text}"
        );
        assert!(
            text.contains("mangrove-submit [26] Super 30 %, Performance 20 %, waiting 50 %"),
            "{text}"
        );
        assert!(
            text.contains(
                "mangrove-translate x2 each [26] Super 10 %, Performance 20 %, waiting 70 %"
            ),
            "{text}"
        );
        assert!(!text.contains("unnamed at priority 35"), "{text}");
        assert!(text.contains("all 5 threads: 1.3 cores busy, 54 % of that on Super cores, which they keep 12 % busy (6 of them)"), "{text}");
        assert!(
            text.contains("clocks 4.00 GHz on Super, 4.30 GHz on Performance"),
            "{text}"
        );
        assert!(
            text.contains("instructions a cycle 2.00 and 1.25 (mangrove-submit 2.00 and 1.25)"),
            "{text}"
        );
    }
}
