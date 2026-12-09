use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey(blake3::Hash);

impl CacheKey {
    fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    fn to_hex(self) -> String {
        self.0.to_hex().to_string()
    }
}

// Only in-flight keys occupy the registry. A hit never takes this lock.
type Gate = Mutex<()>;
type Gates = HashMap<PathBuf, Weak<Gate>>;

fn gates() -> &'static Mutex<Gates> {
    static GATES: OnceLock<Mutex<Gates>> = OnceLock::new();
    GATES.get_or_init(Mutex::default)
}

/// A lease keeps the per-output gate alive while the caller is working or
/// waiting. The registry lock is never held during conversion or file I/O.
struct Flight {
    path: PathBuf,
    gate: Option<Arc<Gate>>,
}

impl Flight {
    fn acquire(path: &Path) -> Self {
        let mut entries = gates().lock().unwrap_or_else(|e| e.into_inner());
        let gate = entries
            .get(path)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                let gate = Arc::new(Mutex::new(()));
                entries.insert(path.to_owned(), Arc::downgrade(&gate));
                gate
            });
        Self {
            path: path.to_owned(),
            gate: Some(gate),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.gate
            .as_ref()
            .expect("live lease")
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        // Drop the strong reference while the registry is locked. Otherwise
        // two simultaneous final drops could both observe another owner and
        // leave a dead entry behind.
        let mut entries = gates().lock().unwrap_or_else(|e| e.into_inner());
        drop(self.gate.take());
        if entries
            .get(&self.path)
            .is_some_and(|gate| gate.strong_count() == 0)
        {
            entries.remove(&self.path);
        }
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        mangrove_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root })
    }

    fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.0.to_hex();
        let mut path = PathBuf::with_capacity(self.root.as_os_str().len() + hex.len() + 2);
        path.push(&self.root);
        path.push(&hex[..2]);
        path.push(&hex[2..]);
        path
    }

    /// The cached output for `input`, if it is there: no conversion, and no
    /// folder's or file's metadata beyond opening the entry itself. `None`
    /// when nothing was kept under it.
    pub fn get(&self, converter: &dyn Converter, input: &[u8]) -> Option<PathBuf> {
        let path = self.path_for(&CacheKey::new(converter, input));
        published(&path).then_some(path)
    }

    /// Returns the cached output for `input`, converting it first if needed.
    ///
    /// Asks for no file's or folder's metadata, which under Wine is a call
    /// to its mount manager: the pipeline workers look up every shader here,
    /// and such calls have hung them (issue #50).
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        if published(&path) {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache hit");
            return Ok(path);
        }
        // Hash-identical misses in the same cache share one conversion.
        // Canonicalize the existing root so independent Cache instances and
        // root aliases converge, without changing the returned path.
        let root = if no_volume_query() {
            std::path::absolute(&self.root)?
        } else {
            std::fs::canonicalize(&self.root)?
        };
        let gate_path = root.join(
            path.strip_prefix(&self.root)
                .expect("cache key is under root"),
        );
        let flight = Flight::acquire(&gate_path);
        let _guard = flight.lock();
        // A preceding converter may have published while we were waiting.
        if published(&path) {
            return Ok(path);
        }
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let dir = path.parent().expect("hashed path has a parent");
        make_dir(dir)?;
        // Write-then-rename so readers never see partial output.
        let (tmp, mut file) = tempfile_in(dir)?;
        let written = file.write_all(&output);
        drop(file);
        if let Err(err) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(err.into());
        }
        if let Err(err) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            if !published(&path) {
                return Err(err.into());
            }
        }
        Ok(path)
    }
}

/// `MANGROVE_NO_VOLUME_QUERY=1` (off by default; `mangrove_gpu::no_volume_query`): no file call that
/// Wine answers through its mount manager (issue #50).
fn no_volume_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_NO_VOLUME_QUERY").is_some_and(|v| v != "0"))
}

/// Whether `path` holds an entry. On Windows the file is opened instead of
/// asked for its metadata (`Path::is_file`), whose volume serial number Wine
/// gets from its mount manager. A folder does not open as a file there.
fn published(path: &Path) -> bool {
    if cfg!(windows) || no_volume_query() {
        File::open(path).is_ok()
    } else {
        path.is_file()
    }
}

/// Makes folder `dir` and its parents unless it is there. Not
/// `create_dir_all` alone, which asks for the metadata of a folder that is
/// there (`Path::is_dir`): a call to Wine's mount manager, like the ones
/// [`Cache::get_or_convert`] avoids. The cache's 256 folders are there after
/// the first few hundred entries, and the GPU pipeline library makes its
/// folder at every save, on the pipeline workers.
pub fn make_dir(dir: &Path) -> io::Result<()> {
    match std::fs::create_dir(dir) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => std::fs::create_dir_all(dir),
        made => made,
    }
}

fn tempfile_in(dir: &Path) -> io::Result<(PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    create_tempfile_in(dir, &COUNTER)
}

fn create_tempfile_in(dir: &Path, counter: &AtomicU64) -> io::Result<(PathBuf, File)> {
    // An interrupted writer can leave a file behind, and process IDs are
    // reused. Keep it intact and try a new name rather than failing a miss.
    for _ in 0..128 {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".tmp-{}-{n}", std::process::id()));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not create a unique cache staging file after 128 attempts",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Upper {
        version: u32,
        runs: AtomicUsize,
    }

    impl Converter for Upper {
        fn id(&self) -> &'static str {
            "test.upper"
        }
        fn version(&self) -> u32 {
            self.version
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            Ok(input.to_ascii_uppercase())
        }
    }

    /// How many staging (`.tmp-*`) files `dir` holds.
    fn staging_files(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".tmp-")
            })
            .count()
    }

    #[test]
    fn converts_once_then_hits() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let a = cache.get_or_convert(&conv, b"abc").unwrap();
        let b = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(a, b);
        assert_eq!(std::fs::read(&a).unwrap(), b"ABC");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
    }

    /// A hit reads what `get_or_convert` wrote, and nothing else is made.
    #[test]
    fn get_reads_a_published_entry_and_nothing_else() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        assert!(cache.get(&conv, b"abc").is_none(), "nothing was kept yet");
        let path = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(cache.get(&conv, b"abc").as_ref(), Some(&path));
        assert!(cache.get(&conv, b"abd").is_none());
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1, "get converts nothing");
        assert_eq!(std::fs::read(path).unwrap(), b"ABC");
    }

    /// A converter may legitimately produce no bytes.
    struct Empty {
        runs: AtomicUsize,
    }

    impl Converter for Empty {
        fn id(&self) -> &'static str {
            "test.empty"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _input: &[u8]) -> Result<Vec<u8>> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            Ok(Vec::new())
        }
    }

    #[test]
    fn empty_converter_output_is_cached_without_reconverting() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Empty {
            runs: AtomicUsize::new(0),
        };
        let a = cache.get_or_convert(&conv, b"abc").unwrap();
        let b = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(a, b);
        assert_eq!(std::fs::read(&a).unwrap(), b"");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
        assert_eq!(staging_files(a.parent().unwrap()), 0);
    }

    #[test]
    fn concurrent_identical_misses_share_one_conversion() {
        struct SlowUpper(AtomicUsize);
        impl Converter for SlowUpper {
            fn id(&self) -> &'static str {
                "test.slow-upper"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(40));
                Ok(input.to_ascii_uppercase())
            }
        }
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let converter = SlowUpper(AtomicUsize::new(0));
        let input = vec![b'a'; 1 << 20];
        const WORKERS: usize = 32;
        let start = std::sync::Barrier::new(WORKERS);
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..WORKERS)
                .map(|_| {
                    let cache = Cache::open(&root).unwrap();
                    let (start, converter, input) = (&start, &converter, &input);
                    scope.spawn(move || {
                        start.wait();
                        cache.get_or_convert(converter, input).unwrap()
                    })
                })
                .collect();
            let expected = cache.path_for(&CacheKey::new(&converter, &input));
            for worker in workers {
                assert_eq!(worker.join().unwrap(), expected);
            }
            assert_eq!(std::fs::read(&expected).unwrap(), vec![b'A'; input.len()]);
            let gate_path = std::fs::canonicalize(&root)
                .unwrap()
                .join(expected.strip_prefix(&root).unwrap());
            assert!(!gates().lock().unwrap().contains_key(&gate_path));
        });
        assert_eq!(converter.0.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn independent_keys_do_not_share_a_gate_and_registry_drains() {
        let tmp = tempfile::tempdir().unwrap();
        let a = tmp.path().join("a");
        let b = tmp.path().join("b");
        let first = Flight::acquire(&a);
        let same = Flight::acquire(&a);
        let other = Flight::acquire(&b);
        assert!(Arc::ptr_eq(
            first.gate.as_ref().unwrap(),
            same.gate.as_ref().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            first.gate.as_ref().unwrap(),
            other.gate.as_ref().unwrap()
        ));
        let held = first.lock();
        assert!(other.gate.as_ref().unwrap().try_lock().is_ok());
        assert!(same.gate.as_ref().unwrap().try_lock().is_err());
        drop(held);
        drop(first);
        drop(same);
        drop(other);
        let entries = gates().lock().unwrap();
        assert!(!entries.contains_key(&a));
        assert!(!entries.contains_key(&b));
    }

    #[test]
    fn failed_conversion_releases_gate_for_retry() {
        struct Retry(AtomicUsize);
        impl Converter for Retry {
            fn id(&self) -> &'static str {
                "test.retry"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
                    anyhow::bail!("first conversion failed");
                }
                Ok(input.to_vec())
            }
        }
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let converter = Retry(AtomicUsize::new(0));
        assert!(cache.get_or_convert(&converter, b"retry").is_err());
        let path = cache.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"retry");
        assert_eq!(converter.0.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn failed_publication_removes_the_staging_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let path = cache.path_for(&CacheKey::new(&conv, b"abc"));
        std::fs::create_dir_all(&path).unwrap();

        assert!(cache.get_or_convert(&conv, b"abc").is_err());
        assert!(path.is_dir());
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
        assert_eq!(staging_files(path.parent().unwrap()), 0);
    }

    #[test]
    fn valid_entry_at_the_destination_is_used_without_converting() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let path = cache.path_for(&CacheKey::new(&conv, b"abc"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"already published").unwrap();

        let got = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(got, path);
        assert_eq!(std::fs::read(&got).unwrap(), b"already published");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 0);
        assert_eq!(staging_files(path.parent().unwrap()), 0);
    }

    #[test]
    fn publication_over_a_raced_entry_leaves_no_staging_file() {
        struct RacingUpper {
            cache: Cache,
        }

        impl Converter for RacingUpper {
            fn id(&self) -> &'static str {
                "test.upper"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                let output = input.to_ascii_uppercase();
                // Another writer publishes the entry while we convert.
                let path = self.cache.path_for(&CacheKey::new(self, input));
                std::fs::create_dir_all(path.parent().unwrap())?;
                std::fs::write(&path, &output)?;
                Ok(output)
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = RacingUpper {
            cache: cache.clone(),
        };
        let path = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"ABC");
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
        assert_eq!(staging_files(path.parent().unwrap()), 0);
    }

    #[cfg(windows)]
    #[test]
    fn accepts_entry_published_concurrently_while_open() {
        use std::os::windows::fs::OpenOptionsExt;

        struct RacingUpper {
            cache: Cache,
            held: std::sync::Mutex<Option<std::fs::File>>,
        }

        impl Converter for RacingUpper {
            fn id(&self) -> &'static str {
                "test.upper"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                let output = input.to_ascii_uppercase();
                let key = CacheKey::new(self, input);
                let path = self.cache.path_for(&key);
                let dir = path.parent().unwrap();
                std::fs::create_dir_all(dir)?;
                std::fs::write(&path, &output)?;
                // FILE_SHARE_READ permits readers but prevents replacement while held.
                *self.held.lock().unwrap() = Some(
                    std::fs::OpenOptions::new()
                        .read(true)
                        .share_mode(1)
                        .open(&path)?,
                );
                let (probe, mut probe_file) = tempfile_in(dir)?;
                probe_file.write_all(&output)?;
                drop(probe_file);
                assert!(
                    std::fs::rename(&probe, &path).is_err(),
                    "the open reader must prevent replacing the published entry"
                );
                std::fs::remove_file(probe)?;
                Ok(output)
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = RacingUpper {
            cache: cache.clone(),
            held: std::sync::Mutex::new(None),
        };
        let path = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"ABC");
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn staging_retries_collisions_without_changing_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let counter = AtomicU64::new(0);
        for n in 0..2 {
            std::fs::write(
                dir.path().join(format!(".tmp-{}-{n}", std::process::id())),
                b"stale",
            )
            .unwrap();
        }

        let (path, mut file) = create_tempfile_in(dir.path(), &counter).unwrap();
        file.write_all(b"fresh").unwrap();
        drop(file);
        assert_eq!(
            path.file_name().unwrap(),
            format!(".tmp-{}-2", std::process::id()).as_str()
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"fresh");
        for n in 0..2 {
            assert_eq!(
                std::fs::read(dir.path().join(format!(".tmp-{}-{n}", std::process::id()))).unwrap(),
                b"stale"
            );
        }
        assert_eq!(counter.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn staging_collision_retries_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let counter = AtomicU64::new(0);
        for n in 0..128 {
            std::fs::write(
                dir.path().join(format!(".tmp-{}-{n}", std::process::id())),
                b"stale",
            )
            .unwrap();
        }

        let error = create_tempfile_in(dir.path(), &counter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(counter.load(Ordering::Relaxed), 128);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 128);
    }

    #[test]
    fn staging_does_not_retry_other_io_errors() {
        let dir = tempfile::tempdir().unwrap();
        let counter = AtomicU64::new(0);
        let missing = dir.path().join("missing");

        let error = create_tempfile_in(&missing, &counter).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        assert!(!missing.exists());
    }

    #[test]
    fn folders_are_made_once_with_their_parents() {
        let dir = tempfile::tempdir().unwrap();
        let deep = dir.path().join("a").join("b");
        make_dir(&deep).unwrap();
        assert!(deep.is_dir());
        make_dir(&deep).unwrap();
        std::fs::write(deep.join("kept"), b"kept").unwrap();
        make_dir(&deep).unwrap();
        assert_eq!(std::fs::read(deep.join("kept")).unwrap(), b"kept");
    }

    #[test]
    fn only_files_count_as_entries() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("file");
        std::fs::write(&file, b"x").unwrap();
        assert!(published(&file));
        assert!(!published(&dir.path().join("missing")));
        assert!(!published(dir.path()));
    }

    #[test]
    fn version_bump_invalidates() {
        let v1 = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let v2 = Upper {
            version: 2,
            runs: AtomicUsize::new(0),
        };
        assert_ne!(CacheKey::new(&v1, b"x"), CacheKey::new(&v2, b"x"));
    }

    #[test]
    fn preallocated_cache_paths_match_component_joins() {
        let roots: Vec<PathBuf> = [
            "",
            "/",
            ".",
            "relative/cache",
            "/tmp/cache/",
            "/tmp/cache//",
            "/tmp/café",
            "C:",
            "C:cache",
            "C:\\cache\\",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect();
        #[cfg(unix)]
        let roots = {
            use std::os::unix::ffi::OsStringExt;
            let mut roots = roots;
            roots.push(std::ffi::OsString::from_vec(vec![b'/', b't', 0xff]).into());
            roots
        };
        for root in roots {
            let cache = Cache { root };
            for byte in 0..=255 {
                let key = CacheKey(blake3::Hash::from_bytes([byte; 32]));
                let hex = key.to_hex();
                let expected = cache.root.join(&hex[..2]).join(&hex[2..]);
                assert_eq!(cache.path_for(&key).as_os_str(), expected.as_os_str());
            }
        }
    }

    #[test]
    fn refuses_cache_inside_repo() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        assert!(Cache::open(inside).is_err());
    }
}
