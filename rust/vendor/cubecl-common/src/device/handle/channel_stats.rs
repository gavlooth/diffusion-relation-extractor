//! Quiescent, opt-in diagnostics for the device-channel drop benchmark.
use core::sync::atomic::{AtomicU64, Ordering};

static ENQUEUES: AtomicU64 = AtomicU64::new(0);
static FULL_ENQUEUES: AtomicU64 = AtomicU64::new(0);
static FULL_RETRIES: AtomicU64 = AtomicU64::new(0);
static CLIENT_YIELDS: AtomicU64 = AtomicU64::new(0);
static CLIENT_SLEEPS: AtomicU64 = AtomicU64::new(0);

/// Device-channel backpressure counters, aggregated across this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelStats {
    /// Total tasks enqueued, including uncontended submissions.
    pub enqueues: u64,
    /// Enqueues that found the task buffer full at least once.
    pub full_enqueues: u64,
    /// Total full-buffer retries (including spins, yields and sleeps).
    pub full_retries: u64,
    /// Producer yields after the spin budget was exhausted.
    pub client_yields: u64,
    /// Producer sleeps after both hot budgets were exhausted.
    pub client_sleeps: u64,
    /// Slots in each of the two preallocated task buffers.
    pub capacity: usize,
    /// Bytes in both task buffers and their large-closure arenas.
    pub buffer_bytes: usize,
}

/// Read counters. Flush the device before comparing independent intervals.
pub fn channel_stats() -> ChannelStats {
    ChannelStats {
        enqueues: ENQUEUES.load(Ordering::Relaxed),
        full_enqueues: FULL_ENQUEUES.load(Ordering::Relaxed),
        full_retries: FULL_RETRIES.load(Ordering::Relaxed),
        client_yields: CLIENT_YIELDS.load(Ordering::Relaxed),
        client_sleeps: CLIENT_SLEEPS.load(Ordering::Relaxed),
        capacity: super::channel::CHANNEL_CAPACITY,
        buffer_bytes: super::channel::CHANNEL_BUFFER_BYTES,
    }
}

/// Reset counters only after all producers and queued device work are quiescent.
pub fn reset_channel_stats() {
    ENQUEUES.store(0, Ordering::Relaxed);
    FULL_ENQUEUES.store(0, Ordering::Relaxed);
    FULL_RETRIES.store(0, Ordering::Relaxed);
    CLIENT_YIELDS.store(0, Ordering::Relaxed);
    CLIENT_SLEEPS.store(0, Ordering::Relaxed);
}

pub(super) fn record_full_retries(retries: u32, spin_budget: u32, yield_budget: u32) {
    ENQUEUES.fetch_add(1, Ordering::Relaxed);
    if retries == 0 {
        return;
    }
    FULL_ENQUEUES.fetch_add(1, Ordering::Relaxed);
    FULL_RETRIES.fetch_add(u64::from(retries), Ordering::Relaxed);
    let yielded = retries.saturating_sub(spin_budget).min(yield_budget);
    let slept = retries.saturating_sub(spin_budget.saturating_add(yield_budget));
    if yielded != 0 { CLIENT_YIELDS.fetch_add(u64::from(yielded), Ordering::Relaxed); }
    if slept != 0 { CLIENT_SLEEPS.fetch_add(u64::from(slept), Ordering::Relaxed); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_full_retries_from_yields_and_sleeps() {
        reset_channel_stats();
        record_full_retries(5, 3, 1);
        record_full_retries(0, 3, 1);
        let stats = channel_stats();
        assert_eq!(stats.enqueues, 2);
        assert_eq!(stats.full_enqueues, 1);
        assert_eq!(stats.full_retries, 5);
        assert_eq!(stats.client_yields, 1);
        assert_eq!(stats.client_sleeps, 1);
        assert_eq!(stats.buffer_bytes, 2 * stats.capacity * (4096 + 64));
    }
}
