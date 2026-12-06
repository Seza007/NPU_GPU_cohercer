# WP-M5 Rust `xdna-memguard` review (D4(b))

**Verdict: PASS**

Reviewed against `docs/rust_qwen4_plan_r2.md` §5 WP-M5 (lines 468–483). Scope was `tools/memguard/*`; no source, Cargo, or test files were edited during this review. `Cargo.toml` declares only `libc = "0.2"` under `[dependencies]`; `.gitignore` contains `/target`. Git status showed the crate directory as untracked, with no tracked modifications within it; the unrelated `M2-review-l1.md` was pre-existing and outside this review’s scope.

## Audit findings

- `src/guard.rs:58–99`: calls `getrlimit(RLIMIT_MEMLOCK)`, records soft/hard limits, then attempts `mlockall(MCL_CURRENT | MCL_FUTURE)`. Failure is logged and continues without locking.
- `src/guard.rs:19–31, 175–200, 254–283, 421–483, 495–610`: signal handler only stores the signal in an atomic. Spawned child calls `setpgid(0, 0)` in `pre_exec`; process-group signals reject PGIDs <= 1. External PID mode avoids the watchdog’s own PGID. No `kill(-1, ...)` found. Watchdog termination sends SIGTERM, waits configured grace, then escalates to SIGKILL; SIGINT/SIGTERM are forwarded.
- `src/guard.rs:291–315`: PID liveness honors `<proc_root>/<pid>/stat` first, falls back to `/proc/<pid>/stat` if custom entry is missing, and recognizes zombie/dead states. `src/guard.rs:202–220` rejects non-live PID and declines process-group signaling when target shares own PGID, reverting to the PID.
- `src/procfs.rs:13–30, 32–58, 89–119`: parses MemAvailable with unit conversion; extracts PSI `some avg10`; reads GTT and cgroup `memory.current`. Threshold defaults are in `src/cli.rs:3–7`: 100 ms interval, 1 GiB MemAvailable, 10.88 GiB GTT, and 3000 ms grace. GTT trigger is strictly greater than the configured limit; MemAvailable is strictly less.
- `src/jsonl.rs:14–31` escapes quotes, backslashes, and JSON control characters. `src/guard.rs:325–394` only invokes `posix_fadvise(DONTNEED)` when `--fadvise-file` config is supplied.
- Unsafe operations are confined to libc calls / initialization and the child `pre_exec` hook. The async signal handler performs only an atomic store, which is async-signal-safe in this use.
- `src/guard.rs:209–215` explicitly avoids signaling the watchdog’s own process group. PID-mode safety still has the usual TOCTOU window between liveness/PGID checks and signaling; no unsafe broad process-group target was found.

## Verification

1. `PATH="$HOME/.cargo/bin:$PATH" cargo test -j 2 --manifest-path .../tools/memguard/Cargo.toml`

   Result: **12 unit tests passed; 6 integration tests passed; 0 failed**.

2. `PATH="$HOME/.cargo/bin:$PATH" cargo build -j 2 --release --target x86_64-unknown-linux-musl --manifest-path .../tools/memguard/Cargo.toml`

   Result: success.

3. `stat -c '%s %n' .../target/x86_64-unknown-linux-musl/release/xdna-memguard`

   Result: `516784 .../xdna-memguard` bytes, below 2,097,152. `file` identified it as an ELF 64-bit x86-64 static-PIE executable, stripped.

4. Ran the musl binary under `mlockall` supervising `sleep 1` with a healthy temporary proc root. `/proc/<watchdog-pid>/status` reported `VmLck: 688 kB` and `VmRSS: 692 kB`, below the 4096 kB limit. Temporary `/tmp/memguard-rss.*` fixture was removed.
