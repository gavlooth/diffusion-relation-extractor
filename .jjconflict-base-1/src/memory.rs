//! Driver-resident GPU memory of this process (PLAN §8.2), read from `/proc/self/fdinfo` of every open
//! `/dev/dri/*` file. Each DRM client (`drm-client-id`) is counted once; `drm-resident-*` and `drm-total-*` are
//! summed over memory regions. This is a post-step snapshot, not a sampled peak.

use std::collections::BTreeMap;
use std::fs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub struct DriverMemory {
    pub resident_bytes: u64,
    pub total_bytes: u64,
}

/// `None` when no DRM client of this process reports memory keys (no GPU fd open, or another driver).
pub fn driver_memory() -> Option<DriverMemory> {
    let mut clients: BTreeMap<String, DriverMemory> = BTreeMap::new();
    for entry in fs::read_dir("/proc/self/fd").ok()?.flatten() {
        let Ok(target) = fs::read_link(entry.path()) else { continue };
        if !target.starts_with("/dev/dri") {
            continue;
        }
        let Ok(info) = fs::read_to_string(format!("/proc/self/fdinfo/{}", entry.file_name().to_string_lossy())) else {
            continue;
        };
        let mut client = None;
        let mut memory = DriverMemory::default();
        let mut has_keys = false;
        for line in info.lines() {
            let Some((key, value)) = line.split_once(':') else { continue };
            let value = value.trim();
            if key == "drm-client-id" {
                client = Some(value.to_string());
            } else if let Some(bytes) = parse_size(value) {
                if key.starts_with("drm-resident-") {
                    memory.resident_bytes += bytes;
                    has_keys = true;
                } else if key.starts_with("drm-total-") {
                    memory.total_bytes += bytes;
                    has_keys = true;
                }
            }
        }
        if let (Some(client), true) = (client, has_keys) {
            clients.insert(client, memory);
        }
    }
    if clients.is_empty() {
        return None;
    }
    Some(clients.values().fold(DriverMemory::default(), |sum, client| DriverMemory {
        resident_bytes: sum.resident_bytes + client.resident_bytes,
        total_bytes: sum.total_bytes + client.total_bytes,
    }))
}

/// `"123 KiB"`, `"4 MiB"`, `"17"` (bytes) → bytes.
fn parse_size(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    let number: u64 = parts.next()?.parse().ok()?;
    let scale = match parts.next() {
        None => 1,
        Some("KiB") => 1 << 10,
        Some("MiB") => 1 << 20,
        Some("GiB") => 1 << 30,
        Some(_) => return None,
    };
    Some(number * scale)
}
