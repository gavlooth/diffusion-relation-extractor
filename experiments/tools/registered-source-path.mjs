// Registered records (plans, receipts and check results under experiments/results/) name source files by their
// path from before the Rust build moved from the repository root into rust/. These map such a name to the file
// in the current checkout, and a current checkout path back to its registered name.
import { join, resolve } from 'node:path';

const MOVED_INTO_RUST = /^(Cargo\.toml$|Cargo\.lock$|cubecl\.toml$|burn\.toml$|\.cargo\/|crates\/|src\/|vendor\/|tests\/(common|fixtures|integration)\/|tests\/[^/]+\.rs$)/;

export const registeredSourcePath = (root, name) => resolve(root, MOVED_INTO_RUST.test(name) ? join('rust', name) : name);
export const registeredSourceName = file => file.startsWith('rust/') ? file.slice('rust/'.length) : file;
