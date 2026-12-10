#!/usr/bin/env bash
set -euo pipefail

if (($# == 0)); then
  printf 'Usage: %s <cargo arguments...>   (run in the remote rust/ directory)\n' "$0" >&2
  printf 'Example: %s cargo test --release -p dre-attention --lib attention_kernel -- --nocapture\n' "$0" >&2
  exit 2
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
remote_dir='~/code/diffusion-relation-extractor'

# `--delete` makes the remote copy mirror the local tree. Excluded paths (build output, VCS, local agent notes) are kept,
# and so is `runs/` (excluded, so neither copied nor deleted): training runs on the remote write their bundles and logs there.
# `/target/` is the build output of checkouts from before the Rust build moved into rust/; it is kept for them.
# Several agents call this script at once; concurrent `--delete` syncs remove each other's temporary files, so
# only one sync runs at a time. The remote command itself runs outside the lock.
(
  flock 9
  rsync -az --delete --exclude='/runs/' --exclude='/rust/target/' --exclude='/target/' --exclude='/.jj/' --exclude='/.agents/' "$repo_root/" "dgx-christos:${remote_dir}/"
) 9>"${TMPDIR:-/tmp}/dre-remote-sync.lock"

printf -v remote_command '%q ' "$@"
ssh dgx-christos "cd ${remote_dir}/rust && CARGO_BUILD_JOBS=12 ${remote_command}"
