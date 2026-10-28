#!/usr/bin/env bash
# Run from the local checkout. remote.sh syncs before each test; logs remain under runs/.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
mkdir -p runs/cuda-gates
selected=" $* "
overall_status=0
run_gate() {
  local label="$1" precision="$2"
  shift 2
  if (($# == 0)); then return 2; fi
  if [[ "$selected" != '  ' && "$selected" != *" $label "* ]]; then return; fi
  # The remote command does not stop or alter any existing GPU services.
  set +e
  ./scripts/remote.sh bash -c '
    label="$1"; precision="$2"; shift 2
    if [[ "$(systemctl --user is-active dre-prod-training.service)" != inactive ]] \
        || pgrep -x prod_train || pgrep -f "^([^ ]*/)?target/release/"; then
      echo "Stop production before GPU regression/trials; refusing a concurrent repository GPU executable" >&2; exit 2
    fi
    before=$(sudo dmesg | grep -c Xid || true)
    printf "GATE %s precision=%s Xid_before=%s\n" "$label" "$precision" "$before"
    if [[ "$precision" == bf16 ]]; then export DRE_BF16_GATE=1; else unset DRE_BF16_GATE; fi
    export DRE_TEST_GPU=1
    # timeout signals the entire command group; SIGKILL explicitly removes any children
    # that have not exited ten seconds after the 600-second deadline.
    timeout --kill-after=10s 600s "$@"
    status=$?
    after=$(sudo dmesg | grep -c Xid || true)
    printf "GATE %s status=%s Xid_before=%s Xid_after=%s\n" "$label" "$status" "$before" "$after"
    if [[ "$before" != "$after" ]]; then exit 3; fi
    exit "$status"
  ' cuda-gate "$label" "$precision" "$@" 2>&1 | tee "runs/cuda-gates/$label.log"
  local status=${PIPESTATUS[0]}
  set -e
  printf '%s\t%s\n' "$label" "$status" >> runs/cuda-gates/results.tsv
  if ((status != 0)); then overall_status=1; fi
  # Continue so every component gets a result, including BF16 failures.
}
run_gate matmul fp32 cargo test --release --features cuda -p dre-gpu-check gpu_matmul_correctness -- --ignored --nocapture --test-threads=1
run_gate fusion_scalar_initializers fp32 cargo test --release --locked --features cuda --lib -- --ignored --nocapture --test-threads=1 a5_empty_placeholder_preserves_nonempty_initializer_cuda a5_boundary_documents_cuda_masked_rounds_and_late_readback a5_grouped_boundary_129_rows_seven_rounds_masked_unknown_and_missing_rounds_f64_cuda
run_gate circuit_and_grouped_losses fp32 cargo test --release --locked --features cuda -p dre-relations --lib -- --ignored --nocapture --test-threads=1 circuit_message_fp64_forward_full_vjp_strides_support_and_empty_cuda joint_circuit_fused_s64_consumers_fp64_messages_events_padding_and_empty_cuda a5_grouped_binary_unequal_documents_missing_rounds_unknown_and_empty_f64_cuda
run_gate attention fp32 cargo test --release --features cuda -p dre-attention --lib attention_kernel -- --ignored --nocapture --test-threads=1
run_gate relay fp32 cargo test --release --features cuda -p dre-attention --lib relay_ -- --ignored --nocapture --test-threads=1
run_gate split fp32 cargo test --release --features cuda -p dre-attention --lib forced_split -- --ignored --nocapture --test-threads=1
# Kron/HOLA oracles currently exercise FP32; do not relabel them as BF16 gates.
run_gate kron_hola fp32 cargo test --release --features cuda -p dre-kron-hola --lib -- --ignored --nocapture --test-threads=1 kron_scan_gpu_ hola_gpu_ kron_hola_whole_layer_f64_forward_and_gradients_gpu
run_gate kron_hola_encoder fp32 cargo test --release --features cuda -p dre-encoder --lib kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_gpu -- --ignored --nocapture --test-threads=1
run_gate encoder_gradients fp32 cargo test --release --features cuda -p dre-encoder encoder_gradients_default_encoder -- --ignored --nocapture --test-threads=1
run_gate packing fp32 cargo test --release --features cuda -p dre-encoder packing_equivalence -- --ignored --nocapture --test-threads=1
run_gate train_smoke fp32 cargo test --release --features cuda --test integration train_smoke:: -- --ignored --nocapture --test-threads=1
run_gate bf16_support bf16 cargo test --release --features cuda -p dre-gpu-check gpu_bf16_supported -- --ignored --nocapture --test-threads=1
run_gate bf16_attention bf16 cargo test --release --features cuda -p dre-attention --lib attention_kernel -- --ignored --nocapture --test-threads=1
run_gate bf16_relay bf16 cargo test --release --features cuda -p dre-attention --lib bf16_tests -- --ignored --nocapture --test-threads=1
run_gate bf16_ohc bf16 cargo test --release --features cuda -p dre-ohc ohc_stage_stream_init_and_readout_match_f64_oracle -- --ignored --nocapture --test-threads=1
run_gate bf16_embedding bf16 cargo test --release --features cuda -p dre-encoder embedding_contract_matches_f64_oracle -- --ignored --nocapture --test-threads=1
run_gate bf16_swiglu bf16 cargo test --release --features cuda -p dre-encoder swiglu_matches_f64_oracle -- --ignored --nocapture --test-threads=1
run_gate bf16_wavelet bf16 cargo test --release --features cuda -p dre-wavelet wavelet_gradients_match_reference -- --ignored --nocapture --test-threads=1
run_gate bf16_lngram bf16 cargo test --release --features cuda -p dre-lngram matches_f64_oracle -- --ignored --nocapture --test-threads=1
run_gate bf16_encoder_gradients bf16 cargo test --release --features cuda -p dre-encoder encoder_gradients_default_encoder -- --ignored --nocapture --test-threads=1
run_gate bf16_relations_projection bf16 cargo test --release --features cuda -p dre-relations --test integration relations::precision_projection_reference -- --ignored --exact --nocapture --test-threads=1
run_gate bf16_mention_pool bf16 cargo test --release --features cuda -p dre-relations --test integration relations::mention_pool -- --ignored --exact --nocapture --test-threads=1
run_gate bf16_sparse_global bf16 cargo test --release --features cuda -p dre-relations --test integration relations::sparse_global_reference -- --ignored --exact --nocapture --test-threads=1
run_gate bf16_denoiser bf16 cargo test --release --features cuda -p dre-relations --test integration relations::denoiser_precision_reference -- --ignored --exact --nocapture --test-threads=1
run_gate production_checkpoint fp32 cargo test --release --features cuda --test integration production_checkpoint::production_optimizer_and_atomic_bundles_resume_exactly_cuda -- --ignored --exact --nocapture --test-threads=1
run_gate timing_fp32 fp32 cargo test --release --features cuda -p dre-encoder encoder_precision_step_time_b4_t2048 -- --ignored --nocapture --test-threads=1
run_gate timing_bf16 bf16 cargo test --release --features cuda -p dre-encoder encoder_precision_step_time_b4_t2048 -- --ignored --nocapture --test-threads=1
# These suites select the ndarray tests, including the ordinary twins of CUDA oracles.
run_gate attention_cpu fp32 cargo test --release -p dre-attention --lib -- --nocapture --test-threads=1
run_gate encoder_cpu fp32 cargo test --release -p dre-encoder --lib -- --nocapture --test-threads=1
run_gate kron_hola_cpu fp32 cargo test --release -p dre-kron-hola --lib -- --nocapture --test-threads=1
run_gate kron_hola_encoder_cpu fp32 cargo test --release -p dre-encoder --lib kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_cpu -- --nocapture --test-threads=1
run_gate lngram_cpu fp32 cargo test --release -p dre-lngram --test lngram -- --nocapture --test-threads=1
run_gate ohc_cpu fp32 cargo test --release -p dre-ohc --lib -- --nocapture --test-threads=1
run_gate wavelet_cpu fp32 cargo test --release -p dre-wavelet --test wavelet -- --nocapture --test-threads=1
exit "$overall_status"
