//! Reject unsafe backing-page growth before making any CUDA allocation call.
use cubecl_core::server::IoError;
use cubecl_environment::backtrace::BackTrace;
#[cfg(target_os = "linux")]
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

pub(super) const MAX_ALLOCATION_BYTES: u64 = 80_000_000_000;
pub(super) const MIN_RESERVE_BYTES: u64 = 27_000_000_000;
static PROCESS_ACCOUNTING: MemoryAccounting = MemoryAccounting::new();

/// Process-wide CubeCL CUDA backing-page accounting, not total physical GPU memory.
/// Independent atomic loads mean concurrent updates can appear between fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaMemoryUsage {
    /// Bytes held after successful CUDA backing allocations, including retained pages.
    pub committed_bytes: u64,
    /// High-water mark of successfully committed backing bytes in this process.
    pub peak_committed_bytes: u64,
    /// Committed bytes plus in-flight allocation reservations used by the cap.
    pub reserved_bytes: u64,
    /// Conservative high-water mark; failed requests can contribute reservations.
    pub peak_reserved_bytes: u64,
}

/// Returns atomic accounting counters without CUDA calls or allocations.
pub fn cuda_memory_usage() -> CudaMemoryUsage {
    PROCESS_ACCOUNTING.snapshot()
}

/// Restart both high-water marks at the current counters. Opt-in phase telemetry only: production never
/// calls this, so `peak_*` otherwise remain process-lifetime marks.
pub fn reset_cuda_memory_peaks() {
    let accounting = &PROCESS_ACCOUNTING;
    accounting.peak_committed.store(accounting.committed.load(Ordering::Relaxed), Ordering::Relaxed);
    accounting.peak_reserved.store(accounting.reserved.load(Ordering::Relaxed), Ordering::Relaxed);
}

struct MemoryAccounting {
    reserved: AtomicU64,
    peak_reserved: AtomicU64,
    committed: AtomicU64,
    peak_committed: AtomicU64,
}

impl MemoryAccounting {
    const fn new() -> Self {
        Self {
            reserved: AtomicU64::new(0),
            peak_reserved: AtomicU64::new(0),
            committed: AtomicU64::new(0),
            peak_committed: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> CudaMemoryUsage {
        CudaMemoryUsage {
            committed_bytes: self.committed.load(Ordering::Relaxed),
            peak_committed_bytes: self.peak_committed.load(Ordering::Relaxed),
            reserved_bytes: self.reserved.load(Ordering::Relaxed),
            peak_reserved_bytes: self.peak_reserved.load(Ordering::Relaxed),
        }
    }

    fn release(&self, size: u64) {
        if size != 0 {
            self.committed.fetch_sub(size, Ordering::Relaxed);
            self.reserved.fetch_sub(size, Ordering::Relaxed);
        }
    }
}

pub(super) struct AllocationBudget {
    limit: u64,
    reserve: u64,
    #[cfg(target_os = "linux")]
    meminfo: String,
}

/// Holds a process-wide reservation until allocation succeeds or rolls back.
pub(super) struct AllocationReservation<'a> {
    counter: &'a MemoryAccounting,
    bytes: u64,
}

impl AllocationReservation<'_> {
    pub(super) fn commit(mut self) {
        let total = self.counter.committed.fetch_add(self.bytes, Ordering::Relaxed) + self.bytes;
        self.counter.peak_committed.fetch_max(total, Ordering::Relaxed);
        self.bytes = 0;
    }
}

impl Drop for AllocationReservation<'_> {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.counter.reserved.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

/// Opt-in attribution of refused requests; retain OutOfMemory so reclaim/retry behavior is unchanged.
pub(super) fn allocation_diagnostic(message: std::fmt::Arguments<'_>) {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var_os("DRE_CUDA_BUDGET_DIAGNOSTICS").is_some());
    if *ENABLED { eprintln!("DRE CUDA allocation: {message}"); }
}

/// Opt-in log of successful backing allocations of at least `DRE_CUDA_ALLOCATION_LOG_MIN_BYTES`.
pub(super) fn allocation_log(requested: u64) {
    static MINIMUM: LazyLock<Option<u64>> = LazyLock::new(|| std::env::var("DRE_CUDA_ALLOCATION_LOG_MIN_BYTES").ok()
        .map(|value| value.parse().expect("DRE_CUDA_ALLOCATION_LOG_MIN_BYTES must be an unsigned byte count")));
    if MINIMUM.is_some_and(|minimum| requested >= minimum) {
        let usage = PROCESS_ACCOUNTING.snapshot();
        eprintln!("DRE CUDA allocation: committed requested={requested} committed_total={}", usage.committed_bytes);
    }
}

fn reserve_counter(counter: &MemoryAccounting, limit: u64, requested: u64) -> Result<AllocationReservation<'_>, IoError> {
    let mut current = counter.reserved.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(requested).filter(|total| *total <= limit)
            .ok_or_else(|| {
                allocation_diagnostic(format_args!("process_cap reserved={current} requested={requested} limit={limit}"));
                out_of_memory(requested)
            })?;
        match counter.reserved.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                counter.peak_reserved.fetch_max(next, Ordering::Relaxed);
                return Ok(AllocationReservation { counter, bytes: requested });
            }
            Err(actual) => current = actual,
        }
    }
}

pub(super) fn release_process_bytes(size: u64) {
    PROCESS_ACCOUNTING.release(size);
}

impl AllocationBudget {
    pub(super) fn from_env() -> Self {
        let limit = configured_bytes("DRE_CUDA_MEMORY_LIMIT_BYTES", MAX_ALLOCATION_BYTES);
        let reserve = configured_bytes("DRE_CUDA_MEMORY_RESERVE_BYTES", MIN_RESERVE_BYTES);
        assert!(limit <= MAX_ALLOCATION_BYTES, "DRE_CUDA_MEMORY_LIMIT_BYTES must not exceed {MAX_ALLOCATION_BYTES}");
        assert!(reserve >= MIN_RESERVE_BYTES, "DRE_CUDA_MEMORY_RESERVE_BYTES must be at least {MIN_RESERVE_BYTES}");
        Self {
            limit,
            reserve,
            #[cfg(target_os = "linux")]
            meminfo: String::with_capacity(8192),
        }
    }

    pub(super) fn reserve_process_bytes(&self, requested: u64) -> Result<AllocationReservation<'static>, IoError> {
        reserve_counter(&PROCESS_ACCOUNTING, self.limit, requested)
    }

    pub(super) fn check(&mut self, allocated: u64, requested: u64) -> Result<(), IoError> {
        if allocated.checked_add(requested).is_none_or(|total| total > self.limit) {
            allocation_diagnostic(format_args!("storage_cap allocated={allocated} requested={requested} limit={}", self.limit));
            return Err(out_of_memory(requested));
        }
        if requested == 0 {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            self.meminfo.clear();
            std::fs::File::open("/proc/meminfo")
                .and_then(|mut file| file.read_to_string(&mut self.meminfo))
                .map_err(|error| unavailable(format!("Cannot enforce CUDA host reserve: {error}")))?;
            let available = parse_available(&self.meminfo)
                .ok_or_else(|| unavailable("Cannot enforce CUDA host reserve: invalid or missing MemAvailable".into()))?;
            if !reserve_allows(available, requested, self.reserve) {
                allocation_diagnostic(format_args!("host_reserve available={available} requested={requested} reserve={}", self.reserve));
                return Err(out_of_memory(requested));
            }
        }
        // Non-Linux CUDA still has the backing-page cap. Host-reserve inspection
        // is Linux-specific; the production Spark is Linux with unified memory.
        Ok(())
    }
}

fn configured_bytes(name: &str, default: u64) -> u64 {
    match std::env::var(name) {
        Ok(value) => value.parse().unwrap_or_else(|_| panic!("{name} must be an unsigned byte count")),
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => panic!("Invalid {name}: {error}"),
    }
}

fn out_of_memory(size: u64) -> IoError {
    IoError::OutOfMemory { size, backtrace: BackTrace::capture() }
}

#[cfg(target_os = "linux")]
fn unavailable(description: String) -> IoError {
    IoError::Unknown { description, backtrace: BackTrace::capture() }
}

#[cfg(any(target_os = "linux", test))]
fn reserve_allows(available: u64, requested: u64, reserve: u64) -> bool {
    available.checked_sub(requested).is_some_and(|remaining| remaining >= reserve)
}

#[cfg(any(target_os = "linux", test))]
fn parse_available(meminfo: &str) -> Option<u64> {
    let mut fields = meminfo.lines().find(|line| line.starts_with("MemAvailable:"))?.split_ascii_whitespace();
    fields.next()?;
    let kib = fields.next()?.parse::<u64>().ok()?;
    if fields.next()? != "kB" || fields.next().is_some() {
        return None;
    }
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_training_policy_retains_the_new_cap_and_host_floor() {
        assert_eq!(MAX_ALLOCATION_BYTES, 80_000_000_000);
        assert_eq!(MIN_RESERVE_BYTES, 27_000_000_000);
        let counter = MemoryAccounting::new();
        let working = reserve_counter(&counter, MAX_ALLOCATION_BYTES, 72_000_000_000).unwrap();
        let margin = reserve_counter(&counter, MAX_ALLOCATION_BYTES, 8_000_000_000).unwrap();
        assert!(matches!(reserve_counter(&counter, MAX_ALLOCATION_BYTES, 1), Err(IoError::OutOfMemory { size: 1, .. })));
        drop(margin);
        drop(working);
        assert_eq!(counter.reserved.load(Ordering::Relaxed), 0);
        assert!(reserve_allows(31_000_000_000, 4_000_000_000, MIN_RESERVE_BYTES));
        assert!(!reserve_allows(30_999_999_999, 4_000_000_000, MIN_RESERVE_BYTES));
    }

    #[test]
    fn cap_and_counter_overflow_refuse_before_host_or_driver_access() {
        let mut budget = AllocationBudget {
            limit: MAX_ALLOCATION_BYTES,
            reserve: MIN_RESERVE_BYTES,
            #[cfg(target_os = "linux")]
            meminfo: String::new(),
        };
        for (allocated, requested) in [(0, MAX_ALLOCATION_BYTES + 1), (MAX_ALLOCATION_BYTES, 1), (u64::MAX, 1)] {
            assert!(matches!(budget.check(allocated, requested), Err(IoError::OutOfMemory { size, .. }) if size == requested));
        }
    }

    #[test]
    fn streams_share_one_cap_and_failed_allocations_release_their_reservation() {
        let counter = MemoryAccounting::new();
        let first_stream = reserve_counter(&counter, 10, 6).unwrap();
        assert!(matches!(reserve_counter(&counter, 10, 5), Err(IoError::OutOfMemory { size: 5, .. })));
        let second_stream = reserve_counter(&counter, 10, 4).unwrap();
        assert_eq!(counter.reserved.load(Ordering::Relaxed), 10);
        drop(first_stream);
        assert_eq!(counter.reserved.load(Ordering::Relaxed), 4);
        let retry = reserve_counter(&counter, 10, 6).unwrap();
        drop(retry);
        drop(second_stream);
        assert_eq!(counter.reserved.load(Ordering::Relaxed), 0);
        let overflow = MemoryAccounting { reserved: AtomicU64::new(u64::MAX), ..MemoryAccounting::new() };
        assert!(matches!(reserve_counter(&overflow, u64::MAX, 1), Err(IoError::OutOfMemory { size: 1, .. })));
    }

    #[test]
    fn committed_and_reserved_peaks_distinguish_success_from_rollback() {
        let counter = MemoryAccounting::new();
        let first = reserve_counter(&counter, 20, 8).unwrap();
        assert_eq!(counter.snapshot(), CudaMemoryUsage {
            committed_bytes: 0, peak_committed_bytes: 0,
            reserved_bytes: 8, peak_reserved_bytes: 8,
        });
        first.commit();
        let failed = reserve_counter(&counter, 20, 7).unwrap();
        drop(failed);
        assert_eq!(counter.snapshot(), CudaMemoryUsage {
            committed_bytes: 8, peak_committed_bytes: 8,
            reserved_bytes: 8, peak_reserved_bytes: 15,
        });
        reserve_counter(&counter, 20, 4).unwrap().commit();
        counter.release(8);
        assert_eq!(counter.snapshot(), CudaMemoryUsage {
            committed_bytes: 4, peak_committed_bytes: 12,
            reserved_bytes: 4, peak_reserved_bytes: 15,
        });
        counter.release(4);
        counter.release(0);
        assert_eq!(counter.snapshot(), CudaMemoryUsage {
            committed_bytes: 0, peak_committed_bytes: 12,
            reserved_bytes: 0, peak_reserved_bytes: 15,
        });
    }

    #[test]
    fn reserve_checks_next_page_and_exact_boundary() {
        let page = 4_000_000_000;
        assert!(reserve_allows(MIN_RESERVE_BYTES + page, page, MIN_RESERVE_BYTES));
        assert!(!reserve_allows(MIN_RESERVE_BYTES + page - 1, page, MIN_RESERVE_BYTES));
        assert!(!reserve_allows(page - 1, page, MIN_RESERVE_BYTES));
    }

    #[test]
    fn memavailable_parser_checks_units_missing_values_and_overflow() {
        assert_eq!(parse_available("MemTotal: 999 kB\nMemAvailable:   12345 kB\n"), Some(12_641_280));
        for contents in ["MemFree: 123 kB", "MemAvailable: no kB", "MemAvailable: 10 MB", "MemAvailable: 18446744073709551615 kB"] {
            assert_eq!(parse_available(contents), None);
        }
    }
}
