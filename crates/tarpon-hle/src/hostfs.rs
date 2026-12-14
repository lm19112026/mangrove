//! Host file calls that never ask Wine for the file's volume.
//!
//! Wine answers `GetFileInformationByHandle` with a `FileFsVolumeInformation`
//! query, an ioctl to the mount manager in `winedevice.exe` that completes
//! through a system APC. Rust's `fs::metadata`, `File::metadata`,
//! `Path::is_dir`/`is_file`/`exists`, `fs::read`'s size hint and
//! `create_dir_all` on a folder that exists all make that query. Under
//! Rosetta the APC's SIGUSR1 can arrive while Wine has it blocked, inside
//! the server call of the wait; the thread then waits in `wait_suspend`
//! for good (#50; the freeze of play-20261213-2012, a title thread in
//! XGameSave 25 s after an autosave, every other title thread waiting on
//! it). These do the same work with calls Wine answers from `stat` and
//! plain reads: `GetFileAttributesExW` (`NtQueryFullAttributesFile`),
//! `CreateFileW`, `ReadFile`, `CreateDirectoryW`.
//!
//! Elsewhere (the host tests) they are the standard calls.

use std::io;
use std::path::Path;

/// What [`info`] tells about a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Info {
    pub dir: bool,
    pub len: u64,
    /// Last write, in seconds since 1970 (`None` if before or unknown).
    pub modified: Option<i64>,
}

#[cfg(windows)]
pub(crate) fn info(path: &Path) -> io::Result<Info> {
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, GetFileAttributesExW, GetFileExInfoStandard,
        WIN32_FILE_ATTRIBUTE_DATA,
    };
    let wide = wide(path);
    // SAFETY: zeroed is a valid WIN32_FILE_ATTRIBUTE_DATA.
    let mut data: WIN32_FILE_ATTRIBUTE_DATA = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and an output of the asked level's type.
    let ok = unsafe {
        GetFileAttributesExW(wide.as_ptr(), GetFileExInfoStandard, (&raw mut data).cast())
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let len = (u64::from(data.nFileSizeHigh) << 32) | u64::from(data.nFileSizeLow);
    let write = (u64::from(data.ftLastWriteTime.dwHighDateTime) << 32)
        | u64::from(data.ftLastWriteTime.dwLowDateTime);
    Ok(Info {
        dir: data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0,
        len,
        modified: unix_seconds(write),
    })
}

#[cfg(not(windows))]
pub(crate) fn info(path: &Path) -> io::Result<Info> {
    let m = std::fs::metadata(path)?;
    let modified = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64);
    Ok(Info {
        dir: m.is_dir(),
        len: m.len(),
        modified,
    })
}

/// A FILETIME (100 ns since 1601) in seconds since 1970.
#[cfg_attr(not(windows), allow(dead_code))]
fn unix_seconds(filetime: u64) -> Option<i64> {
    const TICKS: u64 = 10_000_000;
    const FROM_1601: u64 = 11_644_473_600;
    (filetime / TICKS).checked_sub(FROM_1601).map(|s| s as i64)
}

/// The path NUL-terminated; long absolute drive paths get `\\?\`, as
/// the standard library does, so they pass `MAX_PATH`.
#[cfg(windows)]
fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    let raw: Vec<u16> = path.as_os_str().encode_wide().collect();
    let drive = raw.len() > 2
        && raw[1] == u16::from(b':')
        && (raw[2] == u16::from(b'\\') || raw[2] == u16::from(b'/'));
    let mut out = Vec::with_capacity(raw.len() + 5);
    if drive && raw.len() >= 248 {
        out.extend(r"\\?\".encode_utf16());
        out.extend(raw.iter().map(|&c| {
            if c == u16::from(b'/') {
                u16::from(b'\\')
            } else {
                c
            }
        }));
    } else {
        out.extend(raw);
    }
    out.push(0);
    out
}

pub(crate) fn is_dir(path: &Path) -> bool {
    info(path).is_ok_and(|i| i.dir)
}

pub(crate) fn exists(path: &Path) -> bool {
    info(path).is_ok()
}

/// The whole file, with plain reads and no size question.
pub(crate) fn read(path: &Path) -> io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(bytes),
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

pub(crate) fn read_to_string(path: &Path) -> io::Result<String> {
    String::from_utf8(read(path)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// `fs::create_dir_all` without its `is_dir` (a volume query under Wine)
/// on a folder that is already there.
pub(crate) fn create_dir_all(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    match std::fs::create_dir(path) {
        Ok(()) => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(_) if is_dir(path) => return Ok(()),
        Err(e) => return Err(e),
    }
    match path.parent() {
        Some(parent) if parent != path => create_dir_all(parent)?,
        _ => return Err(io::Error::new(io::ErrorKind::NotFound, "no parent folder")),
    }
    match std::fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(_) if is_dir(path) => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_tells_files_from_folders_with_size_and_time() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.bin");
        std::fs::write(&file, [7u8; 1234]).unwrap();
        let f = info(&file).unwrap();
        assert!(!f.dir);
        assert_eq!(f.len, 1234);
        let expected = std::fs::metadata(&file)
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        assert_eq!(f.modified, Some(expected));
        assert!(info(dir.path()).unwrap().dir);
        assert!(is_dir(dir.path()));
        assert!(!is_dir(&file) && exists(&file));
        let missing = dir.path().join("missing");
        assert!(!exists(&missing) && !is_dir(&missing));
        assert_eq!(info(&missing).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(
            info(&missing.join("deeper")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn read_gives_the_whole_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("big");
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
        std::fs::write(&file, &data).unwrap();
        assert_eq!(read(&file).unwrap(), data);
        std::fs::write(&file, b"text").unwrap();
        assert_eq!(read_to_string(&file).unwrap(), "text");
        std::fs::write(&file, [0xff, 0xfe]).unwrap();
        assert_eq!(
            read_to_string(&file).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            read(&dir.path().join("none")).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn create_dir_all_makes_the_chain_and_accepts_what_is_there() {
        let dir = tempfile::tempdir().unwrap();
        let deep = dir.path().join("a").join("b").join("c");
        create_dir_all(&deep).unwrap();
        assert!(deep.is_dir());
        create_dir_all(&deep).unwrap();
        create_dir_all(dir.path()).unwrap();
        let file = dir.path().join("f");
        std::fs::write(&file, b"x").unwrap();
        assert!(create_dir_all(&file).is_err(), "a file is no folder");
        assert!(create_dir_all(&file.join("under")).is_err());
    }

    #[test]
    fn filetimes_become_unix_seconds() {
        assert_eq!(unix_seconds(116_444_736_000_000_000), Some(0));
        assert_eq!(
            unix_seconds(116_444_736_000_000_000 + 15 * 10_000_000),
            Some(15)
        );
        assert_eq!(unix_seconds(0), None);
    }
}
