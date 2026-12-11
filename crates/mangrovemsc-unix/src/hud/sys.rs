//! The process's and the machine's own figures for the HUD: CPU time as a
//! share of all cores, memory footprint, and the machine line. Cheap
//! (`getrusage`, `task_info`); read on the main thread once a refresh.

use std::ffi::{CString, c_char, c_int, c_void};
use std::time::Instant;

use super::model::{Machine, SysSample};

unsafe extern "C" {
    fn getrusage(who: c_int, usage: *mut [u8; 144]) -> c_int;
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        oldlen: *mut usize,
        new: *mut c_void,
        newlen: usize,
    ) -> c_int;
    static mach_task_self_: u32;
    fn task_info(task: u32, flavor: u32, info: *mut u32, count: *mut u32) -> c_int;
}

const TASK_VM_INFO: u32 = 22;
/// `task_vm_info`'s `phys_footprint`, in bytes from its start.
const PHYS_FOOTPRINT_AT: usize = 144;

fn sysctl_u64(name: &str) -> Option<u64> {
    let name = CString::new(name).ok()?;
    let mut value = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: a NUL-terminated name and an 8-byte buffer with its length.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    // A 4-byte answer fills the low half.
    (rc == 0).then_some(if len == 4 { value & 0xFFFF_FFFF } else { value })
}

fn sysctl_string(name: &str) -> Option<String> {
    let name = CString::new(name).ok()?;
    let mut buf = [0u8; 128];
    let mut len = buf.len();
    // SAFETY: a NUL-terminated name and a buffer with its length.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    let end = buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
    Some(String::from_utf8_lossy(&buf[..end]).trim().to_owned())
}

/// Seconds of CPU time the process has used (user plus system, all threads).
fn cpu_seconds() -> f64 {
    let mut raw = [0u8; 144];
    // SAFETY: `RUSAGE_SELF` and a buffer of `struct rusage`'s size.
    if unsafe { getrusage(0, &raw mut raw) } != 0 {
        return 0.0;
    }
    let read = |at: usize| {
        let sec = i64::from_ne_bytes(raw[at..at + 8].try_into().unwrap_or([0; 8]));
        let usec = i32::from_ne_bytes(raw[at + 8..at + 12].try_into().unwrap_or([0; 4]));
        sec as f64 + f64::from(usec) / 1e6
    };
    read(0) + read(16)
}

/// The process's physical footprint in bytes (0 if unavailable).
fn footprint() -> u64 {
    let mut buf = [0u32; 128];
    let mut count = buf.len() as u32;
    // SAFETY: our task, `TASK_VM_INFO` and a buffer of `count` words.
    let rc = unsafe {
        task_info(
            mach_task_self_,
            TASK_VM_INFO,
            buf.as_mut_ptr(),
            &raw mut count,
        )
    };
    if rc != 0 || (count as usize) * 4 < PHYS_FOOTPRINT_AT + 8 {
        return 0;
    }
    let at = PHYS_FOOTPRINT_AT / 4;
    u64::from(buf[at]) | u64::from(buf[at + 1]) << 32
}

/// Samples the process against its last sample.
pub struct Sampler {
    last: Option<(Instant, f64)>,
    /// The CPU share of the last pair of samples far enough apart.
    share: Option<(f32, f32)>,
    cores: f64,
    total_bytes: f64,
}

impl Default for Sampler {
    fn default() -> Self {
        Sampler {
            last: None,
            share: None,
            cores: sysctl_u64("hw.logicalcpu").unwrap_or(1).max(1) as f64,
            total_bytes: sysctl_u64("hw.memsize").unwrap_or(0) as f64,
        }
    }
}

impl Sampler {
    /// One sample; the CPU share needs an earlier sample (at least 50 ms
    /// before) and keeps the last share between closer ones.
    pub fn sample(&mut self) -> SysSample {
        const GB: f64 = 1024.0 * 1024.0 * 1024.0;
        let now = Instant::now();
        let cpu = cpu_seconds();
        match self.last {
            None => self.last = Some((now, cpu)),
            Some((then, was)) => {
                let wall = now.duration_since(then).as_secs_f64();
                if wall >= 0.05 {
                    let cores = ((cpu - was) / wall).max(0.0);
                    let percent = (100.0 * cores / self.cores).min(100.0);
                    self.share = Some((percent as f32, cores as f32));
                    self.last = Some((now, cpu));
                }
            }
        }
        SysSample {
            cpu_percent: self.share.map(|s| s.0),
            cpu_cores: self.share.map_or(0.0, |s| s.1),
            ram_used_gb: (footprint() as f64 / GB) as f32,
            ram_total_gb: (self.total_bytes / GB) as f32,
        }
    }
}

/// The chip, model and macOS version.
pub fn machine() -> Machine {
    let chip = sysctl_string("machdep.cpu.brand_string").unwrap_or_default();
    // Under Rosetta the brand string is the emulated CPU's: no chip name.
    let chip = if chip.starts_with("Apple") {
        chip
    } else {
        String::new()
    };
    Machine {
        chip,
        model: sysctl_string("hw.model").unwrap_or_default(),
        os: sysctl_string("kern.osproductversion")
            .map(|v| format!("macOS {v}"))
            .unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_process_has_a_footprint_and_a_machine() {
        let f = footprint();
        assert!(f > 1 << 20, "footprint {f}");
        let mut s = Sampler::default();
        let first = s.sample();
        assert!(first.ram_total_gb >= 4.0 && first.ram_used_gb > 0.0);
        // Burn a little CPU, then the share is known and positive.
        let t = Instant::now();
        while t.elapsed().as_millis() < 120 {
            std::hint::black_box(0u64.wrapping_add(1));
        }
        let second = s.sample();
        assert!(second.cpu_percent.is_some_and(|p| p > 0.0), "{second:?}");
        assert!(!machine().model.is_empty());
    }
}
