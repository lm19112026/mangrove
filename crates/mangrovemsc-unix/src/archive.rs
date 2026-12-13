//! Metal pipeline states kept on disk (`MANGROVE_D3D12_PIPELINE_ARCHIVE`, off
//! by default): pipelines are looked up in `MTLBinaryArchive`s that earlier
//! runs wrote, and those Metal compiles are added to one of this run's.
//!
//! Metal's own pipeline cache did not keep GTA's pipelines from one run to
//! the next (every compute pipeline of a converted GTA shader compiled cold
//! again, ~0.3 s each, in a process of its own or under Wine), so each run
//! compiled its ~3,000 pipelines again. An archive hit takes ~0.1 ms.
//!
//! What a lookup finds is exact: Metal finds a pipeline in an archive by its
//! functions' code and the whole descriptor, so a changed shader or state
//! misses (it compiles, as without the archive). Archives live in a folder
//! per GPU and OS build (`<dir>/<GPU>-<build>-v<FORMAT>`), as the compiled
//! code is the GPU's; an OS update starts a new folder. The folder's name
//! also carries the converter target's tag and, when they are on, the
//! threadgroup-hint (`MANGROVE_TG_HINT`) and shader-optimisation
//! (`MANGROVE_SHADER_OPT`) tags: pipelines made under those settings are not
//! the ones made without, as the conversion keys on both (the folder is
//! made in `open`).
//!
//! The folder holds shards, each written once and never changed:
//! `s<secs>-<pid>-<n>-<digest>.mtlar`. The digest (of the whole file) is
//! checked before Metal opens one, since Metal itself takes a shard with
//! bytes changed inside a pipeline's code (only a broken header or a
//! truncated file is refused): a shard that fails either check is removed
//! and the rest are used. A shard is written to a `.part` file and renamed,
//! so a run that ends while writing leaves no half shard.
//!
//! The archives looked up in are opened once and never changed, and those
//! of this run are only added to and written (under a lock): Metal does not
//! say that an archive may be looked up in while another thread adds to it
//! or writes it. A pipeline is added right after Metal compiled it, which
//! takes ~0.1 ms then (adding one Metal has not compiled compiles it again,
//! ~0.9 s). Pipelines found in an archive are not added again.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// What a shard folder holds; a new one starts a new folder.
const FORMAT: u32 = 1;
/// `MTLPipelineOptionFailOnBinaryArchiveMiss`.
pub const FAIL_ON_MISS: u64 = 1 << 2;
/// Shards kept at most (the newest), whatever their size.
const MAX_SHARDS: usize = 512;

/// A request about the archive, as both sides lay it out
/// (`mangrove_metal::ArchiveParams`): unix call 9.
#[repr(C)]
pub struct ArchiveParams {
    /// 0 opens the archive in `dir` (once a process; again, says what was
    /// opened), 1 writes what was added since the last write (when `quiet_ms`
    /// passed since the last pipeline was added, or `max_age_ms` since the
    /// first unwritten one, or at once with both 0), 2 only counts.
    pub op: u32,
    pub reserved: u32,
    /// In (op 0): `id<MTLDevice>`.
    pub device: u64,
    /// In (op 0): the folder, a unix path, NUL-terminated.
    pub dir: *const c_char,
    /// In (op 0): megabytes of shards kept (the newest; 0: 4096).
    pub budget_mb: u64,
    /// In (op 1).
    pub quiet_ms: u64,
    pub max_age_ms: u64,
    /// Out: shards looked up in, and shards removed at the open (failed a
    /// check, or over the budget).
    pub shards: u64,
    pub removed: u64,
    /// Out: pipelines found, compiled (looked up and missed, or with no
    /// archive), added to this run's archive, not added (Metal refused), and
    /// added but not written yet.
    pub hits: u64,
    pub misses: u64,
    pub added: u64,
    pub add_failures: u64,
    pub pending: u64,
    /// Out: microseconds making the pipelines found, and those compiled
    /// (with their lookups and additions).
    pub hit_us: u64,
    pub miss_us: u64,
    /// Out (op 1): pipelines and bytes written by this call, and the
    /// milliseconds it took.
    pub written: u64,
    pub written_bytes: u64,
    pub write_ms: u64,
    /// Out: the shard folder, NUL-terminated.
    pub folder: [u8; 512],
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<ArchiveParams>() == 912);

/// A pipeline to make with the archive, as both sides lay it out
/// (`mangrove_metal::ArchivedParams`): unix call 10.
#[repr(C)]
pub struct ArchivedParams {
    /// In: 0 a compute pipeline of `function`, 2 the same with the
    /// threadgroup size `max_threads` (`threadgroup_hint`), 1 the render pipeline
    /// `render` describes (`pipeline::PipelineParams`, whose `pso` and
    /// `error` are set as call 2 sets them).
    pub kind: u32,
    /// Out: 1 if it came from an archive, 0 if Metal compiled it.
    pub hit: u32,
    pub device: u64,
    pub function: u64,
    pub render: *mut crate::pipeline::PipelineParams,
    /// Out (kind 0): `id<MTLComputePipelineState>`, owned by the caller.
    pub pso: u64,
    /// Out (kind 0, 2): why it failed, NUL-terminated.
    pub error: [u8; 256],
    /// In (kind 2): `maxTotalThreadsPerThreadgroup` of the compute pipeline.
    pub max_threads: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<ArchivedParams>() == 304);

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static ADDED: AtomicU64 = AtomicU64::new(0);
static ADD_FAILURES: AtomicU64 = AtomicU64::new(0);
static HIT_US: AtomicU64 = AtomicU64::new(0);
static MISS_US: AtomicU64 = AtomicU64::new(0);

/// Which kind of descriptor a pipeline was made from, for adding it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Compute,
    Render,
    Mesh,
}

/// The archive of this process.
pub struct Archive {
    folder: PathBuf,
    /// `NSArray<id<MTLBinaryArchive>>` of the shards opened, retained; null
    /// with none.
    lookup: Id,
    shards: u64,
    removed: u64,
    device: u64,
    run: Mutex<Run>,
}

/// This run's additions not written yet.
struct Run {
    /// `id<MTLBinaryArchive>`, made at the first addition (null before).
    archive: Id,
    added: u64,
    first: Option<Instant>,
    last: Option<Instant>,
    /// Shards written by this process.
    written: u64,
}

// SAFETY: Metal objects may be used from any thread; the archive this run
// adds to is behind the mutex, and those looked up in are never changed.
unsafe impl Send for Archive {}
// SAFETY: as above.
unsafe impl Sync for Archive {}

static OPEN: OnceLock<Archive> = OnceLock::new();

/// The archive, if this process opened one.
pub fn get() -> Option<&'static Archive> {
    OPEN.get()
}

/// An `NSString` of `s`, autoreleased.
///
/// # Safety
/// An autorelease pool is in place.
unsafe fn ns_string(s: &CStr) -> Id {
    // SAFETY: a class method with its signature.
    unsafe {
        send!(objc_getClass(c"NSString".as_ptr()), c"stringWithUTF8String:", s.as_ptr() => *const c_char; -> Id)
    }
}

/// A file `NSURL` of `path`, autoreleased.
///
/// # Safety
/// An autorelease pool is in place.
unsafe fn file_url(path: &Path) -> Id {
    let c = CString::new(path.as_os_str().as_encoded_bytes()).unwrap_or_default();
    // SAFETY: a class method with its signature.
    unsafe {
        send!(objc_getClass(c"NSURL".as_ptr()), c"fileURLWithPath:", ns_string(&c) => Id; -> Id)
    }
}

/// An `NSError`'s description (or that there was none).
///
/// # Safety
/// `error` is an `NSError` or null.
unsafe fn describe(error: Id) -> String {
    if error.is_null() {
        return "no reason given".to_string();
    }
    // SAFETY: NSError and NSString methods with their signatures.
    unsafe {
        let text = send!(error, c"localizedDescription"; -> Id);
        let s = send!(text, c"UTF8String"; -> *const c_char);
        if s.is_null() {
            "no reason given".to_string()
        } else {
            CStr::from_ptr(s).to_string_lossy().into_owned()
        }
    }
}

/// Whether `object` answers `selector`.
///
/// # Safety
/// `object` is an Objective-C object.
pub unsafe fn responds(object: Id, selector: &CStr) -> bool {
    // SAFETY: NSObject's method with its signature.
    unsafe {
        send!(object, c"respondsToSelector:", crate::objc::sel(selector) => crate::objc::Sel; -> i8)
            != 0
    }
}

/// The OS build (`kern.osversion`), or "unknown".
fn os_build() -> String {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> i32;
    }
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    // SAFETY: a NUL-terminated name and a buffer of `len` bytes.
    let ok = unsafe {
        sysctlbyname(
            c"kern.osversion".as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    let end = buf[..len.min(buf.len())]
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(len.min(buf.len()));
    if ok && end > 0 {
        String::from_utf8_lossy(&buf[..end]).into_owned()
    } else {
        "unknown".to_string()
    }
}

/// `device`'s name, as a file name.
///
/// # Safety
/// `device` is a live `id<MTLDevice>`.
unsafe fn device_name(device: Id) -> String {
    // SAFETY: MTLDevice and NSString methods with their signatures.
    let name = unsafe {
        let n = send!(device, c"name"; -> Id);
        let s = if n.is_null() {
            std::ptr::null()
        } else {
            send!(n, c"UTF8String"; -> *const c_char)
        };
        if s.is_null() {
            "gpu".to_string()
        } else {
            CStr::from_ptr(s).to_string_lossy().into_owned()
        }
    };
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// A 64-bit digest of `bytes` read in order through `feed`: four lanes of
/// eight bytes (so the CPU runs them side by side), then the length.
#[derive(Clone)]
pub struct Digest {
    lanes: [u64; 4],
    tail: Vec<u8>,
    len: u64,
}

impl Digest {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;

    pub fn new() -> Self {
        Digest {
            lanes: [
                0x243F_6A88_85A3_08D3,
                0x1319_8A2E_0370_7344,
                0xA409_3822_299F_31D0,
                0x082E_FA98_EC4E_6C89,
            ],
            tail: Vec::new(),
            len: 0,
        }
    }

    fn block(&mut self, b: &[u8; 32]) {
        for (lane, w) in self.lanes.iter_mut().zip(b.as_chunks::<8>().0) {
            let w = u64::from_le_bytes(*w);
            *lane = (*lane ^ w).wrapping_mul(Self::K).rotate_left(29);
        }
    }

    pub fn feed(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len() as u64;
        if !self.tail.is_empty() {
            let take = (32 - self.tail.len()).min(bytes.len());
            self.tail.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.tail.len() < 32 {
                return;
            }
            let mut t = [0u8; 32];
            t.copy_from_slice(&self.tail);
            self.tail.clear();
            self.block(&t);
        }
        let (blocks, rest) = bytes.as_chunks::<32>();
        for b in blocks {
            self.block(b);
        }
        self.tail.extend_from_slice(rest);
    }

    pub fn finish(mut self) -> u64 {
        if !self.tail.is_empty() {
            let mut last = [0u8; 32];
            last[..self.tail.len()].copy_from_slice(&self.tail);
            self.block(&last);
        }
        let mut h = self.len.wrapping_mul(Self::K);
        for l in self.lanes {
            h = (h ^ l).wrapping_mul(Self::K).rotate_left(31);
        }
        h ^ (h >> 29)
    }
}

impl Default for Digest {
    fn default() -> Self {
        Self::new()
    }
}

/// The digest of the file at `path`.
pub fn digest_file(path: &Path) -> std::io::Result<u64> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 4 << 20];
    let mut d = Digest::new();
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        d.feed(&buf[..n]);
    }
    Ok(d.finish())
}

/// A shard's file name: `s<secs>-<pid>-<n>-<digest>.mtlar`; its digest.
fn shard_digest(name: &str) -> Option<u64> {
    let stem = name.strip_prefix('s')?.strip_suffix(".mtlar")?;
    let digest = stem.rsplit('-').next()?;
    (digest.len() == 16).then(|| u64::from_str_radix(digest, 16).ok())?
}

fn write_error(error: &mut [u8], why: &str) {
    let n = why.len().min(error.len() - 1);
    error[..n].copy_from_slice(&why.as_bytes()[..n]);
    error[n] = 0;
}

/// Opens the archive in `dir` for `device`: every shard that passes its
/// checks, newest first, within `budget` bytes; the rest are removed.
///
/// # Safety
/// `device` is a live `id<MTLDevice>`.
unsafe fn open(device: u64, dir: &Path, budget: u64) -> Result<Archive, String> {
    // SAFETY: by the caller.
    let name = unsafe { device_name(device as Id) };
    // A converter target (`MANGROVE_MSC_TARGET`) makes other libraries: a folder of its own.
    // So do the threadgroup hint and the shader optimisation, as they change
    // what a pipeline is (the conversion keys on both).
    let folder = dir.join(format!(
        "{name}-{}-v{FORMAT}{}{}{}",
        os_build(),
        mangrove_shader::msc::target_tag(),
        hint_tag(),
        opt_tag()
    ));
    std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut shards: Vec<(String, u64)> = Vec::new();
    let mut removed = 0;
    for entry in std::fs::read_dir(&folder)
        .map_err(|e| format!("{}: {e}", folder.display()))?
        .flatten()
    {
        let name = entry.file_name().to_string_lossy().into_owned();
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if name.ends_with(".mtlar") {
            shards.push((name, len));
        } else if name.contains(".part") {
            // Another run's unfinished write: gone once it is an hour old.
            let old = entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| SystemTime::now().duration_since(t).ok())
                .is_some_and(|age| age > Duration::from_secs(3600));
            if old {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    // Newest first: the names start with the time they were written.
    shards.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut kept: Vec<Id> = Vec::new();
    let mut total = 0u64;
    // SAFETY: Objective-C messages with their methods' signatures; the
    // archives made here are retained into `kept` or released.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        for (name, len) in shards {
            let path = folder.join(&name);
            let gone = |why: &str| {
                eprintln!("mangrovemsc: pipeline archive shard {name} {why}; removed");
                let _ = std::fs::remove_file(&path);
            };
            if kept.len() >= MAX_SHARDS || total + len > budget {
                gone("is over the archive's budget");
                removed += 1;
                continue;
            }
            let Some(want) = shard_digest(&name) else {
                gone("has no digest in its name");
                removed += 1;
                continue;
            };
            match digest_file(&path) {
                Ok(d) if d == want => {}
                Ok(_) => {
                    gone("does not match its digest (changed or damaged)");
                    removed += 1;
                    continue;
                }
                Err(e) => {
                    gone(&format!("was not read ({e})"));
                    removed += 1;
                    continue;
                }
            }
            let class = objc_getClass(c"MTLBinaryArchiveDescriptor".as_ptr());
            let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
            send!(desc, c"setUrl:", file_url(&path) => Id; -> ());
            let mut error: Id = std::ptr::null_mut();
            let archive = send!(
                device as Id,
                c"newBinaryArchiveWithDescriptor:error:",
                desc => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            send!(desc, c"release"; -> ());
            if archive.is_null() {
                gone(&format!("was refused by Metal ({})", describe(error)));
                removed += 1;
                continue;
            }
            total += len;
            kept.push(archive);
        }
        let lookup = if kept.is_empty() {
            std::ptr::null_mut()
        } else {
            let array = send!(
                objc_getClass(c"NSArray".as_ptr()),
                c"arrayWithObjects:count:",
                kept.as_ptr() => *const Id,
                kept.len() as u64 => u64;
                -> Id
            );
            let array = send!(array, c"retain"; -> Id);
            // The array holds them now.
            for &a in &kept {
                send!(a, c"release"; -> ());
            }
            array
        };
        objc_autoreleasePoolPop(pool);
        Ok(Archive {
            folder,
            lookup,
            shards: kept.len() as u64,
            removed,
            device,
            run: Mutex::new(Run {
                archive: std::ptr::null_mut(),
                added: 0,
                first: None,
                last: None,
                written: 0,
            }),
        })
    }
}

impl Archive {
    /// The archives to look up in (`NSArray`), if any.
    pub fn lookup(&self) -> Option<Id> {
        (!self.lookup.is_null()).then_some(self.lookup)
    }

    /// Notes a pipeline found in the archive.
    pub fn hit(&self) {
        HITS.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds the pipeline `desc` describes (a `kind` descriptor), which Metal
    /// has just compiled, to this run's archive.
    ///
    /// # Safety
    /// `desc` is a live descriptor of that kind whose pipeline was made.
    pub unsafe fn add(&self, desc: Id, kind: Kind) {
        MISSES.fetch_add(1, Ordering::Relaxed);
        let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Objective-C messages with their methods' signatures, on
        // this run's archive (only touched under the lock) and the caller's
        // descriptor.
        unsafe {
            if run.archive.is_null() {
                let class = objc_getClass(c"MTLBinaryArchiveDescriptor".as_ptr());
                let d = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
                let mut error: Id = std::ptr::null_mut();
                run.archive = send!(
                    self.device as Id,
                    c"newBinaryArchiveWithDescriptor:error:",
                    d => Id,
                    &raw mut error => *mut Id;
                    -> Id
                );
                send!(d, c"release"; -> ());
                if run.archive.is_null() {
                    ADD_FAILURES.fetch_add(1, Ordering::Relaxed);
                    report_once(&format!(
                        "no archive to add pipelines to ({})",
                        describe(error)
                    ));
                    return;
                }
                send!(run.archive, c"setLabel:", ns_string(c"mangrove-d3d12") => Id; -> ());
            }
            let selector = match kind {
                Kind::Compute => c"addComputePipelineFunctionsWithDescriptor:error:",
                Kind::Render => c"addRenderPipelineFunctionsWithDescriptor:error:",
                Kind::Mesh => c"addMeshRenderPipelineFunctionsWithDescriptor:error:",
            };
            if !responds(run.archive, selector) {
                ADD_FAILURES.fetch_add(1, Ordering::Relaxed);
                report_once("this Metal cannot add mesh pipelines to an archive");
                return;
            }
            let mut error: Id = std::ptr::null_mut();
            let f: unsafe extern "C" fn(Id, crate::objc::Sel, Id, *mut Id) -> i8 =
                std::mem::transmute(crate::objc::objc_msgSend as unsafe extern "C" fn());
            let ok = f(
                run.archive,
                crate::objc::sel(selector),
                desc,
                &raw mut error,
            ) != 0;
            if !ok {
                ADD_FAILURES.fetch_add(1, Ordering::Relaxed);
                report_once(&format!(
                    "a pipeline was not added to the archive ({})",
                    describe(error)
                ));
                return;
            }
        }
        ADDED.fetch_add(1, Ordering::Relaxed);
        run.added += 1;
        let now = Instant::now();
        run.first.get_or_insert(now);
        run.last = Some(now);
    }

    /// Writes this run's additions as a new shard if `quiet` passed since
    /// the last one or `max_age` since the first (both zero: now). The
    /// pipelines and bytes written, and how long it took.
    ///
    /// # Safety
    /// None beyond the archive's own: callable from any thread.
    unsafe fn write(&self, quiet: Duration, max_age: Duration) -> Result<(u64, u64, u64), String> {
        let (archive, added, n) = {
            let mut run = self.run.lock().unwrap_or_else(|e| e.into_inner());
            if run.archive.is_null() || run.added == 0 {
                return Ok((0, 0, 0));
            }
            let policy = !quiet.is_zero() || !max_age.is_zero();
            let ready = !policy
                || run.last.is_some_and(|t| t.elapsed() >= quiet)
                || run.first.is_some_and(|t| t.elapsed() >= max_age);
            if !ready {
                return Ok((0, 0, 0));
            }
            // Taken out: pipelines made meanwhile go into a new archive, and
            // this one is written without the lock.
            let archive = std::mem::replace(&mut run.archive, std::ptr::null_mut());
            let added = std::mem::take(&mut run.added);
            run.first = None;
            run.last = None;
            run.written += 1;
            (archive, added, run.written)
        };
        let started = Instant::now();
        let secs = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let pid = std::process::id();
        let part = self
            .folder
            .join(format!("s{secs:011}-{pid:07}-{n:05}.part"));
        // SAFETY: Objective-C messages with their methods' signatures, on
        // the archive taken out above (no other thread has it).
        let written = unsafe {
            let pool = objc_autoreleasePoolPush();
            let mut error: Id = std::ptr::null_mut();
            let ok = send!(
                archive,
                c"serializeToURL:error:",
                file_url(&part) => Id,
                &raw mut error => *mut Id;
                -> i8
            ) != 0;
            let why = (!ok).then(|| describe(error));
            objc_autoreleasePoolPop(pool);
            send!(archive, c"release"; -> ());
            why
        };
        if let Some(why) = written {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{added} pipelines not written: {why}"));
        }
        let finished = (|| -> std::io::Result<u64> {
            let digest = digest_file(&part)?;
            let len = std::fs::metadata(&part)?.len();
            let shard = self
                .folder
                .join(format!("s{secs:011}-{pid:07}-{n:05}-{digest:016x}.mtlar"));
            std::fs::rename(&part, shard)?;
            Ok(len)
        })();
        match finished {
            Ok(len) => Ok((added, len, started.elapsed().as_millis() as u64)),
            Err(e) => {
                let _ = std::fs::remove_file(&part);
                Err(format!("{added} pipelines not written: {e}"))
            }
        }
    }

    fn pending(&self) -> u64 {
        self.run.lock().unwrap_or_else(|e| e.into_inner()).added
    }
}

/// Says `why` on stderr, the first time only.
fn report_once(why: &str) {
    static SAID: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said
        .get_or_insert_with(Default::default)
        .insert(why.to_string())
    {
        eprintln!("mangrovemsc: pipeline archive: {why}");
    }
}

/// Fills `p`'s counts.
fn counts(p: &mut ArchiveParams, a: &Archive) {
    p.shards = a.shards;
    p.removed = a.removed;
    p.hits = HITS.load(Ordering::Relaxed);
    p.misses = MISSES.load(Ordering::Relaxed);
    p.added = ADDED.load(Ordering::Relaxed);
    p.add_failures = ADD_FAILURES.load(Ordering::Relaxed);
    p.pending = a.pending();
    p.hit_us = HIT_US.load(Ordering::Relaxed);
    p.miss_us = MISS_US.load(Ordering::Relaxed);
    let folder = a.folder.as_os_str().as_encoded_bytes();
    let n = folder.len().min(p.folder.len() - 1);
    p.folder[..n].copy_from_slice(&folder[..n]);
    p.folder[n] = 0;
}

/// Unix call 9's work.
///
/// # Safety
/// `p`'s device and folder are valid for the call.
pub unsafe fn request(p: &mut ArchiveParams) -> Result<(), String> {
    p.written = 0;
    p.written_bytes = 0;
    p.write_ms = 0;
    match p.op {
        0 => {
            if p.device == 0 || p.dir.is_null() {
                return Err("no device or no folder".into());
            }
            // SAFETY: by the caller.
            let dir = PathBuf::from(
                unsafe { CStr::from_ptr(p.dir) }
                    .to_string_lossy()
                    .into_owned(),
            );
            let budget = if p.budget_mb == 0 { 4096 } else { p.budget_mb } << 20;
            let mut failed = None;
            let a = OPEN.get_or_init(|| {
                // SAFETY: by the caller.
                match unsafe { open(p.device, &dir, budget) } {
                    Ok(a) => a,
                    Err(why) => {
                        failed = Some(why);
                        Archive {
                            folder: PathBuf::new(),
                            lookup: std::ptr::null_mut(),
                            shards: 0,
                            removed: 0,
                            device: 0,
                            run: Mutex::new(Run {
                                archive: std::ptr::null_mut(),
                                added: 0,
                                first: None,
                                last: None,
                                written: 0,
                            }),
                        }
                    }
                }
            });
            if let Some(why) = failed {
                return Err(why);
            }
            if a.device == 0 {
                return Err("the archive failed to open earlier".into());
            }
            if a.device != p.device {
                return Err("the archive is open for another device".into());
            }
            counts(p, a);
            Ok(())
        }
        1 | 2 => {
            let a = get().filter(|a| a.device != 0).ok_or("no archive open")?;
            if p.op == 1 {
                // SAFETY: callable from any thread.
                let (n, bytes, ms) = unsafe {
                    a.write(
                        Duration::from_millis(p.quiet_ms),
                        Duration::from_millis(p.max_age_ms),
                    )
                }?;
                p.written = n;
                p.written_bytes = bytes;
                p.write_ms = ms;
            }
            counts(p, a);
            Ok(())
        }
        _ => Err("an unknown archive request".into()),
    }
}

/// Unix call 9: `args` is an `ArchiveParams` the DLL owns for the call.
pub(crate) unsafe extern "C" fn call(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes an `ArchiveParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<ArchiveParams>() };
    // SAFETY: by the DLL.
    match unsafe { request(p) } {
        Ok(()) => {
            p.error[0] = 0;
            crate::OK
        }
        Err(why) => {
            write_error(&mut p.error, &why);
            crate::FAILED
        }
    }
}

/// Whether a threadgroup of `max_threads` threads is a whole number of SIMD
/// groups (`threadGroupSizeIsMultipleOfThreadExecutionWidth`).
pub(crate) fn whole_simd_groups(max_threads: u32) -> bool {
    max_threads != 0 && max_threads.is_multiple_of(32)
}

/// Sets the threadgroup size on the compute pipeline descriptor `desc`:
/// `maxTotalThreadsPerThreadgroup` and, for a whole number of SIMD groups,
/// the multiple-of-width flag. Nothing for 0.
///
/// # Safety
/// `desc` is a live `MTLComputePipelineDescriptor`.
pub(crate) unsafe fn threadgroup_hint(desc: Id, max_threads: u32) {
    if max_threads == 0 {
        return;
    }
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        send!(desc, c"setMaxTotalThreadsPerThreadgroup:", u64::from(max_threads) => u64; -> ());
        send!(
            desc,
            c"setThreadGroupSizeIsMultipleOfThreadExecutionWidth:",
            whole_simd_groups(max_threads) => bool;
            -> ()
        );
    }
}

/// The folder suffix of the threadgroup-size hint (`MANGROVE_TG_HINT=1`):
/// pipelines made with it are not the ones made without. Empty when off.
pub(crate) fn hint_tag() -> &'static str {
    // `MANGROVE_REG_BUDGET=1` is the same hint where the older switch is unset.
    let hint = std::env::var("MANGROVE_TG_HINT").ok();
    let budget = std::env::var("MANGROVE_REG_BUDGET").ok();
    hint_tag_of(hint.as_deref().or(budget.as_deref()))
}

fn hint_tag_of(value: Option<&str>) -> &'static str {
    if value == Some("1") { "-tghint" } else { "" }
}

/// The folder suffix of the shader optimisation mask
/// (`MANGROVE_SHADER_OPT`): the mask changes the translation, so pipelines
/// compiled under one mask are not the ones compiled under another. Empty
/// with the mask 0, the default. The mask is the one the conversion keys on.
fn opt_tag() -> String {
    opt_tag_of(mangrove_shader::emit::shader_opt::shader_opt())
}

/// One env entry the PE side mirrors into this process's C environ (call
/// 14): `name` and `value`, NUL-terminated, the caller's and live for the
/// call.
#[repr(C)]
pub(crate) struct SetEnvParams {
    pub name: *const c_char,
    pub value: *const c_char,
}

/// Unix call 14: mirrors one env entry into this process's C environ. Wine
/// hands a process's env block to its PEB, and an env a parent set
/// programmatically (a launcher, a test) is in the PEB and not in the C
/// environ — which [`hint_tag`], [`opt_tag`] and the conversion read (the
/// C environ is what this library's `std::env` reads). The PE side
/// (`mangrove-d3d12`'s `mirror_env`) copies its PEB env in before the
/// archive opens.
pub(crate) unsafe extern "C" fn set_env(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `SetEnvParams` it owns for the call.
    let p = unsafe { &*args.cast::<SetEnvParams>() };
    // SAFETY: the caller's NUL-terminated strings, live for the call.
    let name = unsafe { CStr::from_ptr(p.name) };
    // SAFETY: by the caller.
    let value = unsafe { CStr::from_ptr(p.value) };
    if name.to_bytes().is_empty() {
        return crate::FAILED;
    }
    // SAFETY: on this platform a C string's bytes are an OsStr's, and
    // `setenv` (what `set_var` is) replaces the entry; the strings are the
    // caller's, live for the call.
    unsafe {
        std::env::set_var(
            std::ffi::OsStr::from_encoded_bytes_unchecked(name.to_bytes()),
            std::ffi::OsStr::from_encoded_bytes_unchecked(value.to_bytes()),
        );
    }
    crate::OK
}

fn opt_tag_of(mask: u32) -> String {
    if mask == 0 {
        String::new()
    } else {
        format!("-opt{mask:x}")
    }
}

/// A compute pipeline of `function` on `device`, looked up in the archive
/// and else compiled (and added); whether it was found.
///
/// With `max_threads` not 0 the descriptor carries the threadgroup size
/// (`threadgroup_hint`).
///
/// # Safety
/// `device` and `function` are live Metal objects.
unsafe fn compute(device: Id, function: Id, max_threads: u32) -> Result<(Id, bool), String> {
    // SAFETY: Objective-C messages with their methods' signatures; the
    // descriptor is made and released here, the rest goes with the pool.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let class = objc_getClass(c"MTLComputePipelineDescriptor".as_ptr());
        let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        // As winemetal's `MTLDevice_newComputePipelineState` describes it.
        send!(desc, c"setComputeFunction:", function => Id; -> ());
        threadgroup_hint(desc, max_threads);
        let archive = get().filter(|a| a.device != 0);
        let make = |options: u64, error: &mut Id| {
            send!(
                device,
                c"newComputePipelineStateWithDescriptor:options:reflection:error:",
                desc => Id,
                options => u64,
                std::ptr::null_mut::<Id>() => *mut Id,
                error as *mut Id => *mut Id;
                -> Id
            )
        };
        let mut error: Id = std::ptr::null_mut();
        let mut found = std::ptr::null_mut();
        if let Some(lookup) = archive.and_then(Archive::lookup) {
            send!(desc, c"setBinaryArchives:", lookup => Id; -> ());
            found = make(FAIL_ON_MISS, &mut error);
            send!(desc, c"setBinaryArchives:", std::ptr::null_mut::<c_void>() => Id; -> ());
            error = std::ptr::null_mut();
        }
        let result = if !found.is_null() {
            if let Some(a) = archive {
                a.hit();
            }
            Ok((found, true))
        } else {
            let pso = make(0, &mut error);
            if pso.is_null() {
                Err(format!(
                    "the compute pipeline was refused ({})",
                    describe(error)
                ))
            } else {
                if let Some(a) = archive {
                    a.add(desc, Kind::Compute);
                }
                Ok((pso, false))
            }
        };
        send!(desc, c"release"; -> ());
        objc_autoreleasePoolPop(pool);
        result
    }
}

/// Unix call 10: a pipeline made with the archive; `args` is an
/// `ArchivedParams` the DLL owns for the call.
pub(crate) unsafe extern "C" fn pipeline(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes an `ArchivedParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<ArchivedParams>() };
    p.hit = 0;
    p.pso = 0;
    let started = Instant::now();
    // SAFETY: as above.
    let status = unsafe { make(p) };
    let us = started.elapsed().as_micros() as u64;
    if status == crate::OK {
        let time = if p.hit != 0 { &HIT_US } else { &MISS_US };
        time.fetch_add(us, Ordering::Relaxed);
    }
    status
}

/// Call 18's work.
///
/// # Safety
/// `p`'s Metal objects are live for the call.
unsafe fn make(p: &mut ArchivedParams) -> u32 {
    match p.kind {
        0 | 2 => {
            if p.device == 0 || p.function == 0 {
                write_error(&mut p.error, "no device or no function");
                return crate::FAILED;
            }
            let max_threads = if p.kind == 2 { p.max_threads } else { 0 };
            // SAFETY: the caller's live device and function.
            match unsafe { compute(p.device as Id, p.function as Id, max_threads) } {
                Ok((pso, hit)) => {
                    p.pso = pso as u64;
                    p.hit = u32::from(hit);
                    p.error[0] = 0;
                    crate::OK
                }
                Err(why) => {
                    write_error(&mut p.error, &why);
                    crate::FAILED
                }
            }
        }
        1 if !p.render.is_null() => {
            // SAFETY: the caller's `PipelineParams`, live for the call.
            let r = unsafe { &mut *p.render };
            // SAFETY: as call 2.
            let status = unsafe { crate::render_pipeline_with(r, get().filter(|a| a.device != 0)) };
            p.hit = u32::from(status == Some(true));
            if status.is_some() {
                crate::OK
            } else {
                crate::FAILED
            }
        }
        _ => {
            write_error(&mut p.error, "an unknown pipeline kind");
            crate::FAILED
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hint_has_its_own_archive_folder_and_a_whole_simd_flag() {
        assert_eq!(hint_tag_of(None), "");
        assert_eq!(hint_tag_of(Some("check")), "");
        assert_eq!(hint_tag_of(Some("0")), "");
        assert_ne!(hint_tag_of(Some("1")), "");
        assert!(whole_simd_groups(64) && whole_simd_groups(1024));
        assert!(!whole_simd_groups(0) && !whole_simd_groups(48) && !whole_simd_groups(1));
    }

    /// The digest is the same however the bytes are fed, and sees one
    /// changed bit or one byte more.
    #[test]
    fn digest_is_fed_in_any_pieces() {
        let bytes: Vec<u8> = (0..100_003u32).map(|i| (i * 7 + i / 13) as u8).collect();
        let whole = {
            let mut d = Digest::new();
            d.feed(&bytes);
            d.finish()
        };
        for piece in [1, 7, 31, 32, 33, 4096, 65_537] {
            let mut d = Digest::new();
            for c in bytes.chunks(piece) {
                d.feed(c);
            }
            assert_eq!(d.finish(), whole, "fed {piece} bytes at a time");
        }
        let mut flipped = bytes.clone();
        flipped[50_000] ^= 4;
        let mut d = Digest::new();
        d.feed(&flipped);
        assert_ne!(d.finish(), whole);
        let mut longer = bytes.clone();
        longer.push(0);
        let mut d = Digest::new();
        d.feed(&longer);
        assert_ne!(d.finish(), whole);
    }

    /// How fast shards are checked when the archive opens (a run's whole
    /// archive is read once): `cargo test --release --target
    /// x86_64-apple-darwin -p mangrovemsc-unix -- --ignored digest_speed`.
    #[test]
    #[ignore]
    fn digest_speed() {
        let bytes: Vec<u8> = (0..256u32 << 20).map(|i| (i ^ (i >> 9)) as u8).collect();
        let started = Instant::now();
        let mut d = Digest::new();
        for c in bytes.chunks(4 << 20) {
            d.feed(c);
        }
        let h = d.finish();
        let secs = started.elapsed().as_secs_f64();
        println!(
            "digest of 256 MiB: {:.0} ms, {:.1} GB/s ({h:016x})",
            secs * 1e3,
            bytes.len() as f64 / secs / 1e9
        );
    }

    #[test]
    fn shard_names_carry_their_digest() {
        assert_eq!(
            shard_digest("s01764590000-0012345-00001-00ff00ff00ff00ff.mtlar"),
            Some(0x00ff_00ff_00ff_00ff)
        );
        assert_eq!(shard_digest("s01764590000-0012345-00001.part"), None);
        assert_eq!(shard_digest("s1-2-3-xyz.mtlar"), None);
    }

    /// The folder's setting suffixes: the threadgroup hint and the shader
    /// optimisation mask each name a folder of their own when on, so
    /// pipelines of different settings never share shards; the default (no
    /// hint, mask 0) adds nothing, as it did before they keyed.
    #[test]
    fn folder_tags_key_the_settings() {
        assert_eq!(hint_tag_of(Some("1")), "-tghint");
        assert_eq!(hint_tag_of(Some("check")), "");
        assert_eq!(hint_tag_of(Some("0")), "");
        assert_eq!(hint_tag_of(Some("")), "");
        assert_eq!(hint_tag_of(None), "");
        assert_eq!(opt_tag_of(0), "");
        assert_eq!(opt_tag_of(1), "-opt1");
        assert_eq!(opt_tag_of(3), "-opt3");
        assert_eq!(opt_tag_of(1 << 16), "-opt10000");
        assert_eq!(opt_tag_of(u32::MAX), "-optffffffff");
    }
}
