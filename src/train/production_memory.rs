//! Operational unified-memory protection, independent of learned fact counts or canvas size.
//! Callers supply document slot ceilings from their admitted allocation budget; this guard still
//! protects actual available bytes. A slot limit is not a prediction or an allocation guarantee.
//! GPU allocation preflight is enforced separately by cubecl-cuda.
use std::fs::File;
use std::io::Read;
use std::sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::Serialize;

pub const MINIMUM_RESERVE_BYTES: u64 = 27_000_000_000;
pub const CHECKPOINT_MARGIN_BYTES: u64 = 3_000_000_000;
/// Leads every memory guard error, so `production_recovery::is_environment_failure` reads it.
pub const MEMORY_GUARD_PREFIX: &str = "memory guard:";

#[derive(Debug, Clone, Copy, Serialize)]
pub struct MemorySnapshot {
    pub system_total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub process_rss_bytes: Option<u64>,
    pub process_peak_rss_bytes: Option<u64>,
}

fn value(text: &str, name: &str) -> Option<u64> {
    text.lines().find_map(|line| line.strip_prefix(name)?.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024))
}

fn proc_text(path: &str, buffer: &mut [u8]) -> Option<usize> {
    File::open(path).ok()?.read(buffer).ok()
}

pub fn memory_snapshot() -> MemorySnapshot {
    let mut buffer = [0u8; 8192];
    let count = proc_text("/proc/meminfo", &mut buffer);
    let info = count.and_then(|n| std::str::from_utf8(&buffer[..n]).ok());
    let total = info.and_then(|text| value(text, "MemTotal:"));
    let available = info.and_then(|text| value(text, "MemAvailable:"));
    let count = proc_text("/proc/self/status", &mut buffer);
    let info = count.and_then(|n| std::str::from_utf8(&buffer[..n]).ok());
    MemorySnapshot {
        system_total_bytes: total, available_bytes: available,
        process_rss_bytes: info.and_then(|text| value(text, "VmRSS:")),
        process_peak_rss_bytes: info.and_then(|text| value(text, "VmHWM:")),
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CudaMemorySnapshot {
    pub committed_bytes:u64,pub peak_committed_bytes:u64,
    pub reserved_bytes:u64,pub peak_reserved_bytes:u64,
}

/// Allocator atomic counters only; the caller has already synchronized optimizer outputs.
pub fn cuda_memory_snapshot()->Option<CudaMemorySnapshot> {
    #[cfg(feature="cuda")]
    {
        let usage=burn::cubecl::cuda::cuda_memory_usage();
        Some(CudaMemorySnapshot {committed_bytes:usage.committed_bytes,peak_committed_bytes:usage.peak_committed_bytes,
            reserved_bytes:usage.reserved_bytes,peak_reserved_bytes:usage.peak_reserved_bytes})
    }
    #[cfg(not(feature="cuda"))]
    {None}
}

/// Restarts the peak counters at the current use: the training loop calls it at each update's start,
/// so a step line's `peak_*_bytes` are that update's own.
pub fn reset_cuda_memory_peaks() {
    #[cfg(feature="cuda")]
    burn::cubecl::cuda::reset_cuda_memory_peaks();
}

pub fn memory_available() -> Option<u64> {
    let mut buffer = [0u8; 8192];
    let count = proc_text("/proc/meminfo", &mut buffer)?;
    value(std::str::from_utf8(&buffer[..count]).ok()?, "MemAvailable:")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pressure { Normal, Checkpoint, Exit }

fn pressure(available: u64, reserve: u64) -> Pressure {
    if available < reserve { Pressure::Exit }
    else if available < reserve.saturating_add(CHECKPOINT_MARGIN_BYTES) { Pressure::Checkpoint }
    else { Pressure::Normal }
}

unsafe extern "C" {
    fn _exit(status: i32) -> !;
    #[link_name = "write"]
    fn emergency_write(fd: i32, bytes: *const std::ffi::c_void, length: usize) -> isize;
}

/// No locks, allocator, CUDA shutdown callback or core dump on the hard-stop path.
fn emergency_exit() -> ! {
    let message = b"production memory guard: MemAvailable below reserve; exiting75 before system OOM; resume from latest\n";
    unsafe { emergency_write(2, message.as_ptr().cast(), message.len()); _exit(super::production_recovery::ENVIRONMENT_EXIT) }
}

pub struct MemoryGuard {
    minimum: Arc<AtomicU64>,
    checkpoint: Arc<AtomicBool>,
    finish: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MemoryGuard {
    pub fn start(reserve: u64, stop_training: &'static AtomicBool) -> Result<Self, String> {
        if reserve < MINIMUM_RESERVE_BYTES { return Err("production memory reserve must be at least27GB".into()); }
        let initial = memory_available().ok_or("cannot read MemAvailable; refusing unprotected training")?;
        if initial < reserve { return Err(format!("{MEMORY_GUARD_PREFIX} insufficient MemAvailable before training")); }
        let minimum = Arc::new(AtomicU64::new(initial));
        let checkpoint = Arc::new(AtomicBool::new(false));
        let finish = Arc::new(AtomicBool::new(false));
        let sample_minimum = Arc::clone(&minimum);
        let request_checkpoint = Arc::clone(&checkpoint);
        let finished = Arc::clone(&finish);
        let handle = thread::Builder::new().name("dre-memory-guard".into()).spawn(move || {
            while !finished.load(Ordering::Relaxed) {
                if let Some(available) = memory_available() {
                    sample_minimum.fetch_min(available, Ordering::Relaxed);
                    match pressure(available, reserve) {
                        Pressure::Normal => {},
                        Pressure::Checkpoint => {
                            request_checkpoint.store(true, Ordering::Relaxed);
                            stop_training.store(true, Ordering::Relaxed);
                        },
                        Pressure::Exit => emergency_exit(),
                    }
                } else {
                    // Do not continue allocating if protection itself becomes unavailable.
                    emergency_exit();
                }
                thread::park_timeout(Duration::from_millis(100));
            }
        }).map_err(|error| error.to_string())?;
        Ok(Self { minimum, checkpoint, finish, handle: Some(handle) })
    }

    pub fn minimum_available_bytes(&self) -> u64 {
        if let Some(available) = memory_available() { self.minimum.fetch_min(available, Ordering::Relaxed); }
        self.minimum.load(Ordering::Relaxed)
    }

    pub fn checkpoint_requested(&self) -> bool { self.checkpoint.load(Ordering::Relaxed) }
}

impl Drop for MemoryGuard {
    fn drop(&mut self) {
        self.finish.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() { handle.thread().unpark(); let _ = handle.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_pressure_stops_before_the_reserve_is_consumed() {
        let reserve = MINIMUM_RESERVE_BYTES;
        assert_eq!(pressure(30_000_000_000, reserve), Pressure::Normal);
        assert_eq!(pressure(29_999_999_999, reserve), Pressure::Checkpoint);
        assert_eq!(pressure(reserve, reserve), Pressure::Checkpoint);
        assert_eq!(pressure(reserve - 1, reserve), Pressure::Exit);
    }
    #[test]
    fn linux_memory_fields_are_real_and_consistent() {
        let snapshot = memory_snapshot();
        let total = snapshot.system_total_bytes.expect("Linux MemTotal");
        let available = snapshot.available_bytes.expect("Linux MemAvailable");
        assert!(total >= available && available > 0);
        assert!(snapshot.process_peak_rss_bytes.unwrap() >= snapshot.process_rss_bytes.unwrap());
    }
}
