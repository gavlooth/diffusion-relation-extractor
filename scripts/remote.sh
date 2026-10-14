#!/usr/bin/env bash
set -euo pipefail

if (($# == 0)); then
  printf 'Usage: %s <cargo arguments...>\n' "$0" >&2
  printf 'Example: %s cargo test --release -p dre-attention --lib attention_kernel -- --nocapture\n' "$0" >&2
  exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
remote_dir='~/code/diffusion-relation-extractor'

# `--delete` makes the remote copy mirror the local tree. Excluded paths (build output, VCS) are kept, and so is
# `runs/`: training runs on the remote write their bundles and logs there.
rsync -az --delete --filter='P /runs/' --exclude='/target/' --exclude='/.jj/' "$repo_root/" "dgx-christos:${remote_dir}/"

printf -v remote_command '%q ' "$@"
ssh dgx-christos "cd ${remote_dir} && CARGO_BUILD_JOBS=12 ${remote_command}"
