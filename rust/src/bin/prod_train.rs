//! Real production training, configured by a JSON file, resuming output/latest automatically.
use std::path::Path;
use std::process::{Child, Command, ExitCode, ExitStatus};
use std::os::unix::process::ExitStatusExt;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Duration;
use diffusion_relation_extractor::train::production_loop::{ProductionOptions, prepare_production_data, production_train};
use diffusion_relation_extractor::train::production_recovery::{RecoveryJournal, JOURNAL_FILE, RECOVERABLE_EXIT, UNRECORDED_EXIT,
    ENVIRONMENT_EXIT,STATE_FAILURE_EXIT,STATE_FAILURE_PREFIX,install_cuda_failure_hook,is_environment_failure,is_fatal_cuda_error,record_cuda_failure};
use diffusion_relation_extractor::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT;

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;
static SHUTDOWN_SIGNAL: AtomicI32 = AtomicI32::new(0);

unsafe extern "C" {
    fn signal(number: i32, handler: usize) -> usize;
    fn kill(pid: i32, number: i32) -> i32;
}

extern "C" fn request_shutdown(number: i32) {
    let _ = SHUTDOWN_SIGNAL.compare_exchange(0, number, Ordering::Relaxed, Ordering::Relaxed);
}

fn install_shutdown_handlers() -> std::io::Result<()> {
    for number in [SIGTERM, SIGINT] {
        // The handler only records an atomic flag; process management stays outside signal context.
        if unsafe { signal(number, request_shutdown as *const () as usize) } == usize::MAX {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

fn wait_for_training_child(child: &mut Child) -> std::io::Result<ExitStatus> {
    let mut forwarded = false;
    loop {
        if let Some(status) = child.try_wait()? { return Ok(status); }
        let number = SHUTDOWN_SIGNAL.load(Ordering::Relaxed);
        if number != 0 && !forwarded {
            // Retain and reap the child even after forwarding: it owns the GPU and checkpoint.
            if unsafe { kill(child.id() as i32, number) } != 0 {
                let error = std::io::Error::last_os_error();
                // The child can exit between try_wait and kill.
                if error.raw_os_error() != Some(3) { return Err(error); }
            }
            forwarded = true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn supervise(path: &Path, options: &ProductionOptions, stop_at_step: Option<usize>) -> ExitCode {
    let executable = match std::env::current_exe() {
        Ok(executable) => executable,
        Err(error) => { eprintln!("Cannot supervise training: {error}"); return ExitCode::from(UNRECORDED_EXIT as u8); }
    };
    let mut command = Command::new(executable);
    command.arg("--config").arg(path).env("DRE_PROD_TRAIN_CHILD", "1");
    if let Some(target) = stop_at_step { command.arg("--stop-at-step").arg(target.to_string()); }
    ExitCode::from(supervise_command(&mut command, &options.output.join(JOURNAL_FILE)))
}

fn supervise_command(command: &mut Command, journal_path: &Path) -> u8 {
    if let Err(error) = install_shutdown_handlers() {
        eprintln!("Cannot install supervisor shutdown handlers: {error}");
        return UNRECORDED_EXIT as u8;
    }
    let mut attempt = 0;
    loop {
        let shutdown = SHUTDOWN_SIGNAL.load(Ordering::Relaxed);
        if shutdown != 0 { return (128 + shutdown) as u8; }
        let before = match RecoveryJournal::read(Some(&journal_path)) {
            Ok(journal) => journal,
            Err(error) => { eprintln!("{error}"); return UNRECORDED_EXIT as u8; }
        };
        let shutdown = SHUTDOWN_SIGNAL.load(Ordering::Relaxed);
        if shutdown != 0 { return (128 + shutdown) as u8; }
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(error) => { eprintln!("Cannot launch training child: {error}"); return UNRECORDED_EXIT as u8; }
        };
        let status = match wait_for_training_child(&mut child) {
            Ok(status) => status,
            Err(error) => {
                eprintln!("Cannot supervise training child: {error}");
                let _ = child.kill();
                let _ = child.wait();
                return UNRECORDED_EXIT as u8;
            }
        };
        // A requested shutdown wins even if the child happened to refuse an allocation meanwhile.
        if SHUTDOWN_SIGNAL.load(Ordering::Relaxed) != 0 {
            return status.code().unwrap_or(1) as u8;
        }
        if status.code()==Some(101)||status.code().is_none() {
            let reason=match status.signal() {
                Some(signal)=>format!("training child terminated by signal {signal}; CUDA state cannot be reused"),
                None=>"training child panicked; CUDA state cannot be reused".into(),
            };
            preserve_cuda_failure(journal_path.parent().unwrap_or_else(||Path::new(".")),&reason,child.id());
            return UNRECORDED_EXIT as u8;
        }
        if status.code()!=Some(RECOVERABLE_EXIT) {return status.code().unwrap_or(1) as u8;}
        let after = match RecoveryJournal::read(Some(&journal_path)) {
            Ok(journal) => journal,
            Err(error) => { eprintln!("{error}"); return UNRECORDED_EXIT as u8; }
        };
        if !after.has_progressed_from(&before) {
            eprintln!("Allocation recovery made no physical-split/exclusion progress; refusing an identical replay");
            return UNRECORDED_EXIT as u8;
        }
        attempt += 1;
        eprintln!("{}", serde_json::json!({"kind":"oom_process_replay","attempt":attempt,
            "unix_time":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("wall clock").as_secs_f64(),
            "journal":journal_path,"recovery_batches":after.batches.len(),"excluded_documents":after.skipped_documents.len()}));
        // The old CUDA-owning process is gone; allow driver cleanup before creating another context.
        for _ in 0..50 {
            if SHUTDOWN_SIGNAL.load(Ordering::Relaxed) != 0 { break; }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn preserve_cuda_failure(output:&Path,reason:&str,failed_process:u32) {
    match record_cuda_failure(output,reason,failed_process) {
        Ok(path)=>eprintln!("CUDA failure evidence: {}",path.display()),
        Err(error)=>eprintln!("Cannot preserve CUDA failure evidence: {error}"),
    }
}

fn training_failure_exit(error:&str)->u8 {
    if error.starts_with(STATE_FAILURE_PREFIX) {STATE_FAILURE_EXIT as u8}
    else if is_environment_failure(error) {ENVIRONMENT_EXIT as u8}
    else if error.starts_with(INVALID_PROBABILITY_OUTPUT)||is_fatal_cuda_error(error) {
        UNRECORDED_EXIT as u8
    } else {1}
}

const USAGE: &str = "usage: prod_train --config OPTIONS.json [--stop-at-step STEP] | --prepare-data OPTIONS.json | --profile-microbatch 1|2|4|8|16 --config OPTIONS.json | --settings-report BUNDLE --config OPTIONS.json | --scan-hardest OUT_DIR --config OPTIONS.json";

#[derive(Debug, PartialEq, Eq)]
enum TrainingCommand {
    Train(Option<usize>),
    PrepareData,
    ProfileMicrobatch(usize),
    Settings(std::path::PathBuf),
    ScanHardest(std::path::PathBuf),
}

fn parse_command_line(args: &[std::ffi::OsString]) -> Result<(&Path, TrainingCommand), &'static str> {
    match args {
        [flag, path] if flag == "--config" => Ok((Path::new(path), TrainingCommand::Train(None))),
        [config, path, flag, target] if config == "--config" && flag == "--stop-at-step" => {
            let target = target.to_str().and_then(|value| value.parse::<usize>().ok())
                .ok_or("stop step must be a nonnegative integer")?;
            Ok((Path::new(path), TrainingCommand::Train(Some(target))))
        }
        [flag, path] if flag == "--prepare-data" => Ok((Path::new(path), TrainingCommand::PrepareData)),
        [flag,bundle,config,path] if flag=="--settings-report"&&config=="--config"=>
            Ok((Path::new(path),TrainingCommand::Settings(bundle.into()))),
        [flag,out,config,path] if flag=="--scan-hardest"&&config=="--config"=>
            Ok((Path::new(path),TrainingCommand::ScanHardest(out.into()))),
        [flag, documents, config, path] if flag == "--profile-microbatch" && config == "--config" => {
            match documents.to_str().and_then(|value| value.parse::<usize>().ok()) {
                Some(documents @ (1 | 2 | 4 | 8 | 16)) => Ok((Path::new(path), TrainingCommand::ProfileMicrobatch(documents))),
                _ => Err("profile microbatch documents must be 1, 2, 4, 8, or 16"),
            }
        }
        _ => Err(USAGE),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (path, command) = match parse_command_line(&args) {
        Ok(command) => command,
        Err(error) => { eprintln!("{error}"); return ExitCode::from(2); }
    };
    let options = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| serde_json::from_slice::<ProductionOptions>(&bytes).map_err(|e| e.to_string()));
    let options = match options {
        Ok(options) => options,
        Err(error) => { eprintln!("{}: {error}", path.display()); return ExitCode::from(2); }
    };
    if let TrainingCommand::Settings(bundle)=&command {
        return match diffusion_relation_extractor::settings::report(bundle){
            Ok(report)=>{println!("{report}");ExitCode::SUCCESS},
            Err(error)=>{eprintln!("{error}");ExitCode::FAILURE},
        };
    }
    if let TrainingCommand::ProfileMicrobatch(documents) = command {
        // A bounded single-process measurement must never launch a recovery replay.
        return match diffusion_relation_extractor::train::production_loop::profile_microbatch(&options, documents) {
            Ok(report) => { println!("{report}"); ExitCode::SUCCESS }
            Err(error) => {
                eprintln!("microbatch profile failed: {error}");
                if is_fatal_cuda_error(&error) {preserve_cuda_failure(&options.output,&error,std::process::id());}
                ExitCode::from(training_failure_exit(&error))
            }
        };
    }
    if let TrainingCommand::ScanHardest(out) = &command {
        return match diffusion_relation_extractor::train::production_hardest::scan_hardest(&options, out) {
            Ok(report) => { println!("{report}"); ExitCode::SUCCESS }
            Err(error) => { eprintln!("hardest-batch scan failed: {error}"); ExitCode::FAILURE }
        };
    }
    if command == TrainingCommand::PrepareData {
        return match prepare_production_data(&options) {
            Ok(report) => { println!("{report}"); ExitCode::SUCCESS }
            Err(error) => { eprintln!("data inventory failed: {error}"); ExitCode::FAILURE }
        };
    }
    let TrainingCommand::Train(stop_at_step) = command else { unreachable!("non-training commands returned"); };
    if !options.trial && std::env::var_os("DRE_PROD_TRAIN_CHILD").is_none() {
        return supervise(path, &options, stop_at_step);
    }
    install_cuda_failure_hook(&options.output);
    match production_train(&options, stop_at_step) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("production training failed: {error}");
            if is_fatal_cuda_error(&error) {preserve_cuda_failure(&options.output,&error,std::process::id());}
            ExitCode::from(training_failure_exit(&error))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    #[test]
    fn profile_cli_accepts_only_explicit_supported_physical_batches() {
        for documents in ["1", "2", "4", "8", "16"] {
            let args = ["--profile-microbatch", documents, "--config", "profile.json"].map(Into::into);
            assert_eq!(parse_command_line(&args), Ok((Path::new("profile.json"),
                TrainingCommand::ProfileMicrobatch(documents.parse().unwrap()))));
        }
        for documents in ["0", "3", "5", "32", "-1", "not-a-number", "999999999999999999999999"] {
            let args = ["--profile-microbatch", documents, "--config", "profile.json"].map(Into::into);
            assert!(parse_command_line(&args).is_err());
        }
        let missing = ["--profile-microbatch", "1"].map(Into::into);
        assert!(parse_command_line(&missing).is_err());
        let reordered = ["--config", "profile.json", "--profile-microbatch", "1"].map(Into::into);
        assert!(parse_command_line(&reordered).is_err());
    }

    #[test]
    fn invalid_probability_output_is_fatal_without_reclassifying_other_errors() {
        assert_eq!(training_failure_exit(&format!("{INVALID_PROBABILITY_OUTPUT} confidence outside [0,1]")),78);
        for error in ["ordinary validation error","invalid probability output",
            "context: invalid probability output: confidence outside [0,1]","confidence not in [0,1]"] {
            assert_eq!(training_failure_exit(error),1,"only the typed fatal prefix changes exit status");
        }
    }

    #[test]
    fn cuda_illegal_address_and_context_poison_are_fatal_without_changing_oom_errors() {
        for error in ["CUDA_ERROR_ILLEGAL_ADDRESS","CUDA context is poisoned","CUDA_ERROR_LAUNCH_FAILED",
            "out of device memory; CUDA_ERROR_ILLEGAL_ADDRESS"] {
            assert_eq!(training_failure_exit(error),78,"execution faults must stop rather than enter OOM replay");
        }
        for error in ["CUDA_ERROR_OUT_OF_MEMORY","out of device memory allocating 64 bytes","ordinary training error"] {
            assert_eq!(training_failure_exit(error),1);
        }
    }

    #[test]
    fn memory_guard_and_a_full_disk_exit_as_environment_failures() {
        for error in ["memory guard: insufficient MemAvailable before training","memory guard: requested graceful checkpoint exit",
            "latest save: No space left on device (os error 28)"] {
            assert_eq!(training_failure_exit(error),75);
        }
        assert_eq!(training_failure_exit("No such file or directory (os error 2)"),1);
    }

    fn fixture_command(root: &Path, role: &str, exit: i32) -> Command {
        let mut command = Command::new(std::env::current_exe().expect("test executable"));
        command.args(["--ignored", "--exact", "tests::supervisor_signal_fixture", "--nocapture"])
            .env("DRE_SUPERVISOR_TEST_ROOT", root)
            .env("DRE_SUPERVISOR_TEST_ROLE", role)
            .env("DRE_SUPERVISOR_TEST_EXIT", exit.to_string());
        command
    }

    #[test]
    #[ignore = "subprocess fixture; run through the supervisor tests"]
    fn supervisor_signal_fixture() {
        let root = PathBuf::from(std::env::var_os("DRE_SUPERVISOR_TEST_ROOT")
            .expect("run through a parent supervisor test"));
        let exit = std::env::var("DRE_SUPERVISOR_TEST_EXIT").unwrap().parse::<i32>().unwrap();
        let role=std::env::var("DRE_SUPERVISOR_TEST_ROLE").unwrap();
        match role.as_str() {
            "supervisor"|"probability-supervisor"|"cuda-supervisor"|"panic-supervisor"|"signal-supervisor"
                |"replay-supervisor"|"stalled-supervisor" => {
                let child_role=match role.as_str() {
                    "probability-supervisor"=>"invalid-probability",
                    "cuda-supervisor"=>"cuda-fault","panic-supervisor"=>"opaque-panic",
                    "signal-supervisor"=>"abnormal-signal",
                    "replay-supervisor"=>"replay-child","stalled-supervisor"=>"stalled-child",_=>"child",
                };
                let status = supervise_command(&mut fixture_command(&root, child_role, exit), &root.join(JOURNAL_FILE));
                std::process::exit(i32::from(status));
            }
            "invalid-probability"|"cuda-fault"|"opaque-panic"|"abnormal-signal" => {
                let mut spawns=OpenOptions::new().create(true).append(true).open(root.join("spawns")).unwrap();
                writeln!(spawns,"{}",std::process::id()).unwrap();
                let journal=serde_json::json!({
                    "batches":{"batch":{"step":7,"max_documents":1,"reason":"test allocation refusal"}},
                    "skipped_documents":{}
                });
                fs::write(root.join(JOURNAL_FILE),serde_json::to_vec(&journal).unwrap()).unwrap();
                if role=="cuda-fault" {
                    install_cuda_failure_hook(&root);
                    panic!("CUDA_ERROR_ILLEGAL_ADDRESS while materializing gradient");
                }
                if role=="opaque-panic" {panic!("training worker stopped before returning an error");}
                if role=="abnormal-signal" {unsafe {kill(std::process::id() as i32,9);} unreachable!("SIGKILL");}
                let error=format!("{INVALID_PROBABILITY_OUTPUT} confidence outside [0,1]");
                std::process::exit(i32::from(training_failure_exit(&error)));
            }
            "replay-child"|"stalled-child" => {
                let path=root.join(JOURNAL_FILE);
                let before=RecoveryJournal::read(Some(&path)).unwrap();
                let mut spawns=OpenOptions::new().create(true).append(true).open(root.join("spawns")).unwrap();
                writeln!(spawns,"{}",std::process::id()).unwrap();
                let mut inputs=OpenOptions::new().create(true).append(true).open(root.join("replay-inputs")).unwrap();
                writeln!(inputs,"{}",serde_json::to_string(&before).unwrap()).unwrap();
                if before.skipped_documents.contains_key("document") {std::process::exit(0);}
                let old=before.batches.get("batch").map_or(8,|entry|entry.max_documents);
                let mut after=before;
                if role=="stalled-child"||old>1 {
                    after.batches.insert("batch".into(),
                        diffusion_relation_extractor::train::production_recovery::BatchRecovery {
                            step:7,max_documents:if role=="stalled-child" {4}else{old/2},reason:"fixture allocation refusal".into(),
                        });
                } else {
                    after.skipped_documents.insert("document".into(),"confirmed fresh-process singleton refusal".into());
                }
                fs::write(path,serde_json::to_vec(&after).unwrap()).unwrap();
                std::process::exit(RECOVERABLE_EXIT);
            }
            "child" => {
                install_shutdown_handlers().unwrap();
                let mut spawns = OpenOptions::new().create(true).append(true).open(root.join("spawns")).unwrap();
                writeln!(spawns, "{}", std::process::id()).unwrap();
                fs::write(root.join("child-pid"), std::process::id().to_string()).unwrap();
                fs::write(root.join("ready"), b"handlers installed").unwrap();
                while SHUTDOWN_SIGNAL.load(Ordering::Relaxed) == 0 {
                    std::thread::sleep(Duration::from_millis(10));
                }
                let number = SHUTDOWN_SIGNAL.load(Ordering::Relaxed);
                fs::write(root.join("forwarded-signal"), number.to_string()).unwrap();
                // Represent the child's graceful checkpoint work, not a GPU/model mock.
                std::thread::sleep(Duration::from_millis(100));
                fs::write(root.join("checkpoint-complete"), b"complete").unwrap();
                if exit == RECOVERABLE_EXIT {
                    // Real journal progress would normally allow a replay. Shutdown must still win.
                    let journal = serde_json::json!({
                        "batches":{"batch":{"step":7,"max_documents":1,"reason":"test allocation refusal"}},
                        "skipped_documents":{}
                    });
                    fs::write(root.join(JOURNAL_FILE), serde_json::to_vec(&journal).unwrap()).unwrap();
                }
                std::process::exit(exit);
            }
            role => panic!("unknown supervisor fixture role: {role}"),
        }
    }

    struct SupervisorFixture {
        process: Child,
        root: PathBuf,
        completed: bool,
    }

    impl SupervisorFixture {
        fn start(number: i32, exit: i32) -> Self {
            let root = std::env::temp_dir().join(format!("dre-supervisor-{}-{number}-{exit}", std::process::id()));
            fs::create_dir_all(&root).unwrap();
            let process = fixture_command(&root, "supervisor", exit).spawn().unwrap();
            let fixture = Self { process, root, completed: false };
            let deadline = Instant::now() + Duration::from_secs(10);
            while !fixture.root.join("ready").exists() {
                assert!(Instant::now() < deadline, "training child did not become ready");
                std::thread::sleep(Duration::from_millis(10));
            }
            fixture
        }

        fn signal_and_wait(&mut self, number: i32) -> ExitStatus {
            // Signal the launcher PID only, deliberately not its process group or child.
            assert_eq!(unsafe { kill(self.process.id() as i32, number) }, 0);
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                if let Some(status) = self.process.try_wait().unwrap() { return status; }
                assert!(Instant::now() < deadline, "supervisor did not finish shutdown");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    impl Drop for SupervisorFixture {
        fn drop(&mut self) {
            if !self.completed {
                if let Ok(pid) = fs::read_to_string(self.root.join("child-pid")) {
                    if let Ok(pid) = pid.parse::<i32>() { unsafe { kill(pid, 9); } }
                }
                let _ = self.process.kill();
                let _ = self.process.wait();
            }
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn assert_shutdown(number: i32, exit: i32) {
        let mut fixture = SupervisorFixture::start(number, exit);
        let status = fixture.signal_and_wait(number);
        assert_eq!(status.code(), Some(exit), "supervisor must retain the child's exit status");
        assert_eq!(fs::read_to_string(fixture.root.join("forwarded-signal")).unwrap(), number.to_string());
        assert_eq!(fs::read(fixture.root.join("checkpoint-complete")).unwrap(), b"complete");
        assert_eq!(fs::read_to_string(fixture.root.join("spawns")).unwrap().lines().count(), 1,
            "shutdown must never launch a replacement child");
        fixture.completed = true;
    }

    #[test]
    fn supervisor_forwards_single_pid_shutdown_and_waits_for_checkpoint() {
        for number in [SIGTERM, SIGINT] { assert_shutdown(number, 0); }
    }

    #[test]
    fn supervisor_never_replays_a_recoverable_exit_after_shutdown() {
        for number in [SIGTERM, SIGINT] { assert_shutdown(number, RECOVERABLE_EXIT); }
    }

    fn assert_fatal_without_replay(role:&str) {
        let root=std::env::temp_dir().join(format!("dre-supervisor-{role}-{}",std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("latest")).unwrap();
        fs::write(root.join("latest").join("checkpoint-marker"),b"last committed weights remain").unwrap();
        let status=fixture_command(&root,role,UNRECORDED_EXIT).status().unwrap();
        assert_eq!(status.code(),Some(UNRECORDED_EXIT));
        assert_eq!(fs::read_to_string(root.join("spawns")).unwrap().lines().count(),1,
            "fatal numeric recovery must not spawn another GPU-owning process");
        assert!(RecoveryJournal::read(Some(&root.join(JOURNAL_FILE))).unwrap()
            .has_progressed_from(&RecoveryJournal::default()));
        assert_eq!(fs::read(root.join("latest").join("checkpoint-marker")).unwrap(),b"last committed weights remain");
        if ["cuda-supervisor","panic-supervisor","signal-supervisor"].contains(&role) {
            assert_eq!(fs::read_dir(&root).unwrap().filter_map(Result::ok)
                .filter(|entry|entry.file_name().to_string_lossy().starts_with("cuda-failure-")).count(),1);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn supervisor_does_not_replay_invalid_probability_output_even_if_the_journal_progressed() {
        assert_fatal_without_replay("probability-supervisor");
    }

    #[test]
    fn supervisor_never_replays_cuda_poison_or_abnormal_children_cpu() {
        for role in ["cuda-supervisor","panic-supervisor","signal-supervisor"] {assert_fatal_without_replay(role);}
    }

    #[test]
    fn supervisor_replays_every_progressing_70_until_training_continues_cpu() {
        let root=std::env::temp_dir().join(format!("dre-supervisor-replay-{}",std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("latest")).unwrap();
        let checkpoint=b"latest committed checkpoint, not failed GPU state";
        fs::write(root.join("latest/checkpoint-marker"),checkpoint).unwrap();
        let output=fixture_command(&root,"replay-supervisor",RECOVERABLE_EXIT).output().unwrap();
        assert_eq!(output.status.code(),Some(0),"{}",String::from_utf8_lossy(&output.stderr));
        let spawns=fs::read_to_string(root.join("spawns")).unwrap();
        assert_eq!(spawns.lines().count(),5,"8 -> 4 -> 2 -> 1 -> confirmed exclusion -> successful fresh child");
        assert_eq!(spawns.lines().collect::<std::collections::BTreeSet<_>>().len(),5);
        let inputs=fs::read_to_string(root.join("replay-inputs")).unwrap().lines()
            .map(|line|serde_json::from_str::<RecoveryJournal>(line).unwrap()).collect::<Vec<_>>();
        assert!(inputs[0].batches.is_empty());
        for (input,limit) in inputs[1..4].iter().zip([4,2,1]) {
            assert_eq!(input.batches["batch"].max_documents,limit);
            assert!(input.skipped_documents.is_empty());
        }
        assert!(inputs[4].skipped_documents.contains_key("document"));
        assert_eq!(fs::read(root.join("latest/checkpoint-marker")).unwrap(),checkpoint);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn supervisor_stops_repeated_70_without_durable_plan_progress_cpu() {
        let root=std::env::temp_dir().join(format!("dre-supervisor-stalled-{}",std::process::id()));
        fs::create_dir(&root).unwrap();
        let output=fixture_command(&root,"stalled-supervisor",RECOVERABLE_EXIT).output().unwrap();
        assert_eq!(output.status.code(),Some(UNRECORDED_EXIT),"{}",String::from_utf8_lossy(&output.stderr));
        assert_eq!(fs::read_to_string(root.join("spawns")).unwrap().lines().count(),2,
            "an identical persisted plan cannot produce another replay");
        assert_eq!(RecoveryJournal::read(Some(&root.join(JOURNAL_FILE))).unwrap().batches["batch"].max_documents,4);
        fs::remove_dir_all(root).unwrap();
    }
}
