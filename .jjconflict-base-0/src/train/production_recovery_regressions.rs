//! Typed refusal formatting is CPU-only. Ignored guarded CUDA regressions exercise
//! embedding backward under a 100 KB cap and inherited AdamW moment failures under 2 MB.
use super::is_allocation_refusal;
use burn::cubecl::server::{IoError, ServerError};

#[test]
fn typed_allocator_error_display_and_debug_are_recognized() {
    let allocation = IoError::OutOfMemory { size: 65_536, backtrace: Default::default() };
    let wrapped = ServerError::Several {
        errors: vec![ServerError::Io(allocation.clone())],
        backtrace: Default::default(),
    };
    for message in [format!("{allocation}"), format!("{allocation:?}"),
        format!("{wrapped}"), format!("{wrapped:?}")] {
        assert!(is_allocation_refusal(&message), "{message}");
    }
}

#[cfg(feature = "cuda")]
mod backward {
    use super::*;
    use super::super::{ActiveBatch, AllocationRecovery, BatchRecovery, RecoveryJournal, JOURNAL_FILE, RECOVERABLE_EXIT, UNRECORDED_EXIT};
    use burn::{Tensor, module::{Module, Param}, optim::{AdamWConfig, GradientsParams, Optimizer}, tensor::{Int, TensorData}};
    use burn::backend::{DispatchDevice, fusion::Fusion, wgpu::CubeBackend};
    use std::{collections::BTreeMap, fs, path::PathBuf, process::Command};

    #[derive(Module, Debug)]
    struct EmbeddingFixture {
        weights: Param<Tensor<2>>,
    }

    #[test]
    #[ignore = "subprocess fixture; run through deferred_backward_refusal_is_attributed_before_leaving_microbatch"]
    fn deferred_allocator_refusal_child() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let root = PathBuf::from(std::env::var_os("DRE_BACKWARD_REFUSAL_TEST_ROOT")
            .expect("run through the parent backward-refusal test"));
        assert_eq!(std::env::var("DRE_CUDA_MEMORY_LIMIT_BYTES").unwrap(), "100000");
        let plain = dre_core::gpu_device();
        let device = plain.clone().autodiff();
        let DispatchDevice::Cube(raw_device) = plain.as_dispatch().clone() else {
            panic!("backward allocator regression requires the Cube backend");
        };
        let client = raw_device.client();
        // Exact-size allocations make the cap independent of adaptive pool page sizing.
        client.memory_dedicated_allocation((), |_| {
            let model = EmbeddingFixture {
                weights: Param::from_tensor(Tensor::from_data(
                    TensorData::new(vec![1.0f32; 128 * 128], [128, 128]), &device)),
            };
            let indices = Tensor::<2, Int>::from_data([[0i32]], &device);
            let loss = burn::tensor::module::embedding(model.weights.val(), indices).sum();
            assert_eq!(loss.clone().inner().into_scalar::<f32>(), 128.0);
            fs::write(root.join("forward-complete"), b"complete").unwrap();

            let path = root.join(JOURNAL_FILE);
            let recovery = AllocationRecovery::install(path.clone(), RecoveryJournal::read(Some(&path)).unwrap());
            *recovery.context.active.lock() = Some(ActiveBatch {
                hash: "backward-batch".into(), step: 7, documents: 8, single_document: None,
            });
            // The 65,536-byte weights remain live. Embedding backward genuinely needs a second
            // dense [128,128] allocation, so the process's 100,000-byte cap must refuse it.
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let fused = gradients.get::<2>(model.weights.id).expect("embedding weight gradient")
                .inner().try_into_primitive::<Fusion<CubeBackend>>().unwrap();
            let gradient = fused.client.clone().resolve_tensor_float::<CubeBackend>(fused);
            plain.sync().expect("a device barrier does not check failed gradient buffers");
            fs::write(root.join("plain-sync-complete"), b"complete").unwrap();
            let error = burn::cubecl::future::block_on(
                client.sync_buffers([&gradient.handle])).expect_err("dense gradient must exceed the real backing cap");
            assert!(is_allocation_refusal(&error.to_string()), "{error}");
            fs::write(root.join("before-finish-microbatch"), error.to_string()).unwrap();
            // This must inspect the failed gradient while the eight-document attribution is live.
            recovery.finish_microbatch(&model, &gradients);
            panic!("finish_microbatch returned instead of persisting a recoverable refusal");
        });
    }

    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn deferred_backward_refusal_is_attributed_before_leaving_microbatch() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let root = std::env::temp_dir().join(format!("dre-backward-refusal-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let path = root.join(JOURNAL_FILE);
        let previous = RecoveryJournal {
            batches: BTreeMap::from([("backward-batch".into(), BatchRecovery {
                step: 7, max_documents: 8, reason: "previous physical partition".into(),
            })]),
            skipped_documents: BTreeMap::new(),
        };
        previous.write(&path).unwrap();
        let output = Command::new("timeout").args(["--kill-after=10s", "600s"])
            .arg(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "train::production_recovery::regressions::backward::deferred_allocator_refusal_child", "--nocapture"])
            .env("DRE_BACKWARD_REFUSAL_TEST_ROOT", &root)
            .env("DRE_CUDA_MEMORY_LIMIT_BYTES", "100000")
            .output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(RECOVERABLE_EXIT), "{stderr}");
        assert!(root.join("forward-complete").exists(), "forward must fit before the backward refusal: {stderr}");
        assert!(root.join("plain-sync-complete").exists(), "plain sync must succeed despite the deferred failure: {stderr}");
        let real_error = fs::read_to_string(root.join("before-finish-microbatch")).unwrap();
        assert!(real_error.contains("out of device memory allocating"), "{real_error}");
        let recovered = RecoveryJournal::read(Some(&path)).unwrap();
        assert_eq!(recovered.batches["backward-batch"].max_documents, 4);
        assert!(recovered.has_progressed_from(&previous));
        assert!(recovered.skipped_documents.is_empty(), "a splittable batch must not exclude a document");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "subprocess fixture; run through deferred_optimizer_refusal_stops_without_document_recovery"]
    fn deferred_optimizer_refusal_child() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let root = PathBuf::from(std::env::var_os("DRE_OPTIMIZER_REFUSAL_TEST_ROOT")
            .expect("run through the parent optimizer-refusal test"));
        assert_eq!(std::env::var("DRE_CUDA_MEMORY_LIMIT_BYTES").unwrap(), "2000000");
        let plain = dre_core::gpu_device();
        let device = plain.clone().autodiff();
        let DispatchDevice::Cube(raw_device) = plain.as_dispatch().clone() else {
            panic!("optimizer allocator regression requires the Cube backend");
        };
        let client = raw_device.client();
        client.memory_dedicated_allocation((), |_| {
            let model = EmbeddingFixture {
                weights: Param::from_tensor(Tensor::from_data(
                    TensorData::new(vec![1.0f32; 128 * 128], [128, 128]), &device)),
            };
            let mut gradients = GradientsParams::new();
            gradients.register(model.weights.id,
                Tensor::<2>::from_floats([[1.0]], &plain).expand([128, 128]));
            let path = root.join(JOURNAL_FILE);
            let recovery = AllocationRecovery::install(path.clone(), RecoveryJournal::read(Some(&path)).unwrap());
            *recovery.context.active.lock() = Some(ActiveBatch {
                hash: "optimizer-batch".into(), step: 7, documents: 8, single_document: None,
            });
            recovery.finish_microbatch(&model, &gradients);
            fs::write(root.join("gradients-checked"), b"complete").unwrap();
            assert!(recovery.context.active.lock().is_none());

            // Use the same public AdamW implementation as ModuleOptimizer, exposing its real
            // moment state for the fault witness. The blocker leaves less than one dense moment
            // of headroom alongside the still-valid 65,536-byte parameter.
            let optimizer = AdamWConfig::new().with_weight_decay(0.0).build();
            let gradient = gradients.get::<2>(model.weights.id).unwrap();
            let blocker = client.create_from_slice(&vec![0u8; 1_920_000]);
            burn::cubecl::future::block_on(client.sync_buffers([&blocker])).unwrap();
            let (failed_updated, moment_state) = optimizer.step(
                2e-4, model.weights.val().inner(), gradient.clone(), None);
            let moment_state = moment_state.expect("AdamW must return its moment state");
            let moments = [moment_state.momentum.moment_1.clone(), moment_state.momentum.moment_2.clone()]
                .map(|moment| {
                    let fused = moment.try_into_primitive::<Fusion<CubeBackend>>().unwrap();
                    fused.client.clone().resolve_tensor_float::<CubeBackend>(fused)
                });
            plain.sync().unwrap();
            let mut moment_errors = Vec::new();
            for moment in &moments {
                let error = burn::cubecl::future::block_on(client.sync_buffers([&moment.handle]))
                    .expect_err("first AdamW step must genuinely refuse a moment backing allocation");
                assert!(!moment.handle.memory.descriptor().is_allocated(),
                    "moment witness must be an actual unbacked allocation, not only a skipped write");
                assert!(is_allocation_refusal(&error.to_string()), "{error}");
                moment_errors.push(error.to_string());
            }
            fs::write(root.join("moment-refusals-confirmed"), serde_json::to_vec(&moment_errors).unwrap()).unwrap();

            // An earlier strict-alias fixture failed (updated memory id 8 versus original 0);
            // it was not accepted as propagation proof. Here remove the pressure entirely
            // before reusing the genuinely failed moments in a second AdamW step.
            drop(failed_updated);
            drop(moments);
            drop(blocker);
            client.memory_cleanup().expect("release dedicated blocker before dependency-only stage");
            let usage = burn::cubecl::cuda::cuda_memory_usage();
            assert!(usage.reserved_bytes <= 200_000,
                "second step needs at least 1.8 MB of independently measured headroom: {usage:?}");
            eprintln!("STAGE2_HEADROOM reserved_bytes={}", usage.reserved_bytes);
            fs::write(root.join("stage-two-headroom"), usage.reserved_bytes.to_string()).unwrap();

            // No new refusal is allowed below this marker. Each 64 KB output and all ordinary
            // temporaries fit; any OOM on the updated parameter must come from the failed state.
            let (updated, _new_state) = optimizer.step(
                2e-4, model.weights.val().inner(), gradient, Some(moment_state));
            let updated = EmbeddingFixture { weights: Param::from_tensor(updated) };
            let fused = updated.weights.val().inner().try_into_primitive::<Fusion<CubeBackend>>().unwrap();
            let parameter = fused.client.clone().resolve_tensor_float::<CubeBackend>(fused);
            plain.sync().expect("device barrier does not report inherited optimizer buffer failures");
            fs::write(root.join("optimizer-plain-sync-complete"), b"complete").unwrap();
            let error = burn::cubecl::future::block_on(client.sync_buffers([&parameter.handle]))
                .expect_err("updated parameter must inherit the already-failed AdamW moments");
            assert!(is_allocation_refusal(&error.to_string()), "{error}");
            fs::write(root.join("before-finish-optimizer"), error.to_string()).unwrap();
            recovery.finish_optimizer(&updated);
            panic!("finish_optimizer returned instead of stopping an uncheckpointable update");
        });
    }

    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn deferred_optimizer_refusal_stops_without_document_recovery() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let root = std::env::temp_dir().join(format!("dre-optimizer-refusal-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let path = root.join(JOURNAL_FILE);
        let previous = RecoveryJournal {
            batches: BTreeMap::from([("optimizer-batch".into(), BatchRecovery {
                step: 7, max_documents: 8, reason: "previous physical partition".into(),
            })]),
            skipped_documents: BTreeMap::new(),
        };
        previous.write(&path).unwrap();
        let journal_before = fs::read(&path).unwrap();
        let output = Command::new("timeout").args(["--kill-after=10s", "600s"])
            .arg(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "train::production_recovery::regressions::backward::deferred_optimizer_refusal_child", "--nocapture"])
            .env("DRE_OPTIMIZER_REFUSAL_TEST_ROOT", &root)
            .env("DRE_CUDA_MEMORY_LIMIT_BYTES", "2000000")
            .env("DRE_CUDA_BUDGET_DIAGNOSTICS", "1")
            .output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(UNRECORDED_EXIT), "{stderr}");
        assert!(root.join("gradients-checked").exists(), "the refusal must be in the optimizer, not gradients: {stderr}");
        let moment_errors: Vec<String> = serde_json::from_slice(
            &fs::read(root.join("moment-refusals-confirmed")).unwrap()).unwrap();
        assert_eq!(moment_errors.len(), 2);
        assert!(moment_errors.iter().all(|error| error.contains("out of device memory allocating")),
            "both moment buffers must carry genuine allocation refusals: {moment_errors:?}");
        let reserved = fs::read_to_string(root.join("stage-two-headroom")).unwrap().parse::<u64>().unwrap();
        assert!(reserved <= 200_000, "second update must have at least 1.8 MB headroom");
        let (stage_one, stage_two) = stderr.split_once("STAGE2_HEADROOM")
            .expect("child must complete the blocker release before the dependency-only stage");
        assert!(stage_one.contains("DRE CUDA allocation:"), "first stage must exercise the real refusal diagnostics: {stderr}");
        assert!(!stage_two.contains("DRE CUDA allocation:"),
            "a fresh allocation refusal cannot count as inherited moment-error propagation: {stderr}");
        assert!(root.join("optimizer-plain-sync-complete").exists(), "plain sync must miss the deferred update failure: {stderr}");
        let real_error = fs::read_to_string(root.join("before-finish-optimizer")).unwrap();
        assert!(real_error.contains("out of device memory allocating"), "{real_error}");
        assert_eq!(fs::read(&path).unwrap(), journal_before,
            "optimizer allocation pressure must not split a batch or exclude any document");
        assert_eq!(RecoveryJournal::read(Some(&path)).unwrap(), previous);
        fs::remove_dir_all(root).unwrap();
    }
}
