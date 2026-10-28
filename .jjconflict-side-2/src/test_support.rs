//! Test-process isolation for Burn optimizer records that load tensors on Device::default().

/// Run this exact test with an ndarray default, without changing other tests' environment.
/// Returns true after the parent has checked the child; the matching child returns false.
pub fn run_with_cpu_default(full_test_name: &str) -> bool {
    const CHILD: &str = "DRE_CPU_DEFAULT_TEST";
    let name = full_test_name.strip_prefix(concat!(env!("CARGO_CRATE_NAME"), "::"))
        .expect("test name includes its crate path");
    let current = std::thread::current();
    assert_eq!(current.name(), Some(name), "CPU subprocess must select the running test");
    if std::env::var(CHILD).as_deref() == Ok(name) {
        assert_eq!(std::env::var("BURN_DEVICE").as_deref(), Ok("ndarray"));
        return false;
    }
    let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env(CHILD, name)
        .env("BURN_DEVICE", "ndarray")
        .status().expect("CPU test process");
    assert!(status.success(), "CPU test failed: {name}");
    true
}
