use std::path::PathBuf;

pub const DEFAULT_INTERVAL_MS: u64 = 100;
pub const DEFAULT_MIN_MEM_AVAIL_BYTES: u64 = 1_073_741_824; // 1.0 GiB
pub const DEFAULT_MAX_GTT_BYTES: u64 = 11_682_311_045; // floor(10.88 * 1024^3)
pub const DEFAULT_KILL_GRACE_MS: u64 = 3_000;
pub const DEFAULT_FADVISE_INTERVAL_MS: u64 = 1_000;

pub const EXIT_USAGE: i32 = 2;
pub const EXIT_WATCHDOG_SIGTERM: i32 = 143;
pub const EXIT_WATCHDOG_SIGKILL: i32 = 137;

#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    Command { program: String, args: Vec<String> },
    Pid(i32),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FadviseConfig {
    pub path: PathBuf,
    pub offset: u64,
    pub len: u64,
    pub interval_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub proc_root: PathBuf,
    pub gtt_path: Option<PathBuf>,
    pub cgroup: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
    pub interval_ms: u64,
    pub sample_every_n: u64,
    pub min_mem_avail_bytes: u64,
    pub max_gtt_bytes: u64,
    pub max_psi_some_avg10: Option<f64>,
    pub max_cgroup_bytes: Option<u64>,
    pub kill_grace_ms: u64,
    pub no_mlock: bool,
    pub fadvise: Option<FadviseConfig>,
    pub target: Target,
}

#[derive(Debug, PartialEq)]
pub enum ParseOutcome {
    Run(Config),
    Help,
    Version,
}

pub fn help_text() -> &'static str {
    "\
xdna-memguard - lightweight static memory and GTT watchdog

USAGE:
    xdna-memguard [OPTIONS] -- <CMD> [ARGS...]
    xdna-memguard [OPTIONS] --pid <PID>

OPTIONS:
    -h, --help                      Print this help message and exit
    -V, --version                   Print version and exit
        --proc-root <DIR>           Procfs root directory (default: /proc)
        --gtt-path <PATH>           Path to mem_info_gtt_used (default: auto-discover /sys/class/drm/card*/device/mem_info_gtt_used)
        --cgroup <PATH>             Cgroup v2 directory containing memory.current (optional)
        --log <PATH>                Append JSONL events to PATH (default: stderr)
        --interval-ms <MS>          Polling interval in milliseconds (default: 100)
        --sample-every-n <N>        Emit JSONL sample event every N polls; 0 disables (default: 0)
        --min-mem-avail-bytes <B>   Trigger if MemAvailable < B bytes (default: 1073741824)
        --max-gtt-bytes <B>         Trigger if GTT used > B bytes (default: 11682311045)
        --max-psi-some-avg10 <F>    Trigger if PSI memory some avg10 > F (optional)
        --max-cgroup-bytes <B>      Trigger if cgroup memory.current > B bytes (optional)
        --kill-grace-ms <MS>        Grace period after SIGTERM before SIGKILL (default: 3000)
        --no-mlock                  Skip mlockall(MCL_CURRENT | MCL_FUTURE)
        --pid <PID>                 Monitor an existing PID instead of spawning a child
        --fadvise-file <PATH>       Enable periodic posix_fadvise(DONTNEED) on PATH
        --fadvise-offset <B>        Byte offset for posix_fadvise (default: 0)
        --fadvise-len <B>           Byte length for posix_fadvise; 0 = to EOF (default: 0)
        --fadvise-interval-ms <MS>  Interval between posix_fadvise calls (default: 1000)

EXIT CODES:
    0       Target exited with status 0 without watchdog trigger
    1..127  Target exit code (when not killed by watchdog)
    128+N   Target terminated by signal N (or forwarded signal)
    137     Watchdog triggered and escalated to SIGKILL
    143     Watchdog triggered and terminated target with SIGTERM
    2       Invalid CLI arguments or target launch failure
"
}

pub fn parse_args<I>(args: I) -> Result<ParseOutcome, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let _program_name = iter.next();

    let mut proc_root = PathBuf::from("/proc");
    let mut gtt_path: Option<PathBuf> = None;
    let mut cgroup: Option<PathBuf> = None;
    let mut log_path: Option<PathBuf> = None;
    let mut interval_ms = DEFAULT_INTERVAL_MS;
    let mut sample_every_n: u64 = 0;
    let mut min_mem_avail_bytes = DEFAULT_MIN_MEM_AVAIL_BYTES;
    let mut max_gtt_bytes = DEFAULT_MAX_GTT_BYTES;
    let mut max_psi_some_avg10: Option<f64> = None;
    let mut max_cgroup_bytes: Option<u64> = None;
    let mut kill_grace_ms = DEFAULT_KILL_GRACE_MS;
    let mut no_mlock = false;
    let mut pid: Option<i32> = None;
    let mut fadvise_file: Option<PathBuf> = None;
    let mut fadvise_offset: u64 = 0;
    let mut fadvise_len: u64 = 0;
    let mut fadvise_interval_ms = DEFAULT_FADVISE_INTERVAL_MS;
    let mut cmd_parts: Option<Vec<String>> = None;

    while let Some(arg) = iter.next() {
        if arg == "--" {
            let rest: Vec<String> = iter.collect();
            if rest.is_empty() {
                return Err("missing command after '--'".to_string());
            }
            cmd_parts = Some(rest);
            break;
        }
        if arg == "-h" || arg == "--help" {
            return Ok(ParseOutcome::Help);
        }
        if arg == "-V" || arg == "--version" {
            return Ok(ParseOutcome::Version);
        }
        if arg == "--no-mlock" {
            no_mlock = true;
            continue;
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (arg.as_str(), None),
        };

        let take_val = |flag: &str,
                        inline: Option<String>,
                        it: &mut dyn Iterator<Item = String>|
         -> Result<String, String> {
            match inline {
                Some(v) => Ok(v),
                None => it
                    .next()
                    .ok_or_else(|| format!("missing value for {flag}")),
            }
        };

        match flag {
            "--proc-root" => {
                proc_root = PathBuf::from(take_val(flag, inline_val, &mut iter)?);
            }
            "--gtt-path" => {
                gtt_path = Some(PathBuf::from(take_val(flag, inline_val, &mut iter)?));
            }
            "--cgroup" => {
                cgroup = Some(PathBuf::from(take_val(flag, inline_val, &mut iter)?));
            }
            "--log" => {
                log_path = Some(PathBuf::from(take_val(flag, inline_val, &mut iter)?));
            }
            "--interval-ms" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                interval_ms = parse_u64_positive(flag, &raw)?;
            }
            "--sample-every-n" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                sample_every_n = parse_u64(flag, &raw)?;
            }
            "--min-mem-avail-bytes" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                min_mem_avail_bytes = parse_u64(flag, &raw)?;
            }
            "--max-gtt-bytes" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                max_gtt_bytes = parse_u64(flag, &raw)?;
            }
            "--max-psi-some-avg10" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                let val: f64 = raw
                    .parse()
                    .map_err(|_| format!("invalid float for {flag}: {raw}"))?;
                if !val.is_finite() || val < 0.0 {
                    return Err(format!("{flag} must be a finite non-negative float"));
                }
                max_psi_some_avg10 = Some(val);
            }
            "--max-cgroup-bytes" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                max_cgroup_bytes = Some(parse_u64(flag, &raw)?);
            }
            "--kill-grace-ms" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                kill_grace_ms = parse_u64(flag, &raw)?;
            }
            "--pid" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                let p: i32 = raw
                    .parse()
                    .map_err(|_| format!("invalid PID for {flag}: {raw}"))?;
                if p <= 1 {
                    return Err("--pid must be > 1".to_string());
                }
                pid = Some(p);
            }
            "--fadvise-file" => {
                fadvise_file = Some(PathBuf::from(take_val(flag, inline_val, &mut iter)?));
            }
            "--fadvise-offset" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                let v = parse_u64(flag, &raw)?;
                if v > i64::MAX as u64 {
                    return Err(format!("{flag} exceeds off_t max"));
                }
                fadvise_offset = v;
            }
            "--fadvise-len" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                let v = parse_u64(flag, &raw)?;
                if v > i64::MAX as u64 {
                    return Err(format!("{flag} exceeds off_t max"));
                }
                fadvise_len = v;
            }
            "--fadvise-interval-ms" => {
                let raw = take_val(flag, inline_val, &mut iter)?;
                fadvise_interval_ms = parse_u64_positive(flag, &raw)?;
            }
            _ => {
                return Err(format!("unknown argument: {arg}"));
            }
        }
    }

    let target = match (pid, cmd_parts) {
        (Some(_), Some(_)) => {
            return Err("cannot specify both --pid and '-- <cmd>'".to_string());
        }
        (None, None) => {
            return Err("must specify either '-- <cmd> [args...]' or '--pid <PID>'".to_string());
        }
        (Some(p), None) => Target::Pid(p),
        (None, Some(mut parts)) => {
            let program = parts.remove(0);
            Target::Command {
                program,
                args: parts,
            }
        }
    };

    let fadvise = fadvise_file.map(|path| FadviseConfig {
        path,
        offset: fadvise_offset,
        len: fadvise_len,
        interval_ms: fadvise_interval_ms,
    });

    Ok(ParseOutcome::Run(Config {
        proc_root,
        gtt_path,
        cgroup,
        log_path,
        interval_ms,
        sample_every_n,
        min_mem_avail_bytes,
        max_gtt_bytes,
        max_psi_some_avg10,
        max_cgroup_bytes,
        kill_grace_ms,
        no_mlock,
        fadvise,
        target,
    }))
}

fn parse_u64(flag: &str, raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {raw}"))
}

fn parse_u64_positive(flag: &str, raw: &str) -> Result<u64, String> {
    let val = parse_u64(flag, raw)?;
    if val == 0 {
        return Err(format!("{flag} must be > 0"));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_s(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn defaults_with_command() {
        let out = parse_args(vec_s(&["xdna-memguard", "--", "sleep", "5"])).unwrap();
        let ParseOutcome::Run(cfg) = out else {
            panic!("expected Run");
        };
        assert_eq!(cfg.proc_root, PathBuf::from("/proc"));
        assert_eq!(cfg.interval_ms, 100);
        assert_eq!(cfg.min_mem_avail_bytes, 1_073_741_824);
        assert_eq!(cfg.max_gtt_bytes, 11_682_311_045);
        assert_eq!(cfg.kill_grace_ms, 3_000);
        assert!(!cfg.no_mlock);
        assert_eq!(
            cfg.target,
            Target::Command {
                program: "sleep".to_string(),
                args: vec_s(&["5"]),
            }
        );
    }

    #[test]
    fn inline_and_optional_flags() {
        let out = parse_args(vec_s(&[
            "xdna-memguard",
            "--proc-root=/tmp/proc",
            "--gtt-path",
            "/tmp/gtt",
            "--cgroup=/sys/fs/cgroup/test",
            "--log",
            "/tmp/guard.jsonl",
            "--interval-ms=50",
            "--sample-every-n",
            "5",
            "--min-mem-avail-bytes",
            "536870912",
            "--max-gtt-bytes=4294967296",
            "--max-psi-some-avg10",
            "25.5",
            "--max-cgroup-bytes",
            "8589934592",
            "--kill-grace-ms",
            "200",
            "--no-mlock",
            "--fadvise-file",
            "/tmp/model.gguf",
            "--fadvise-offset",
            "4096",
            "--fadvise-len",
            "8192",
            "--fadvise-interval-ms",
            "500",
            "--pid",
            "1234",
        ]))
        .unwrap();
        let ParseOutcome::Run(cfg) = out else {
            panic!("expected Run");
        };
        assert_eq!(cfg.proc_root, PathBuf::from("/tmp/proc"));
        assert_eq!(cfg.gtt_path, Some(PathBuf::from("/tmp/gtt")));
        assert_eq!(cfg.cgroup, Some(PathBuf::from("/sys/fs/cgroup/test")));
        assert_eq!(cfg.log_path, Some(PathBuf::from("/tmp/guard.jsonl")));
        assert_eq!(cfg.interval_ms, 50);
        assert_eq!(cfg.sample_every_n, 5);
        assert_eq!(cfg.min_mem_avail_bytes, 536_870_912);
        assert_eq!(cfg.max_gtt_bytes, 4_294_967_296);
        assert_eq!(cfg.max_psi_some_avg10, Some(25.5));
        assert_eq!(cfg.max_cgroup_bytes, Some(8_589_934_592));
        assert_eq!(cfg.kill_grace_ms, 200);
        assert!(cfg.no_mlock);
        assert_eq!(cfg.target, Target::Pid(1234));
        assert_eq!(
            cfg.fadvise,
            Some(FadviseConfig {
                path: PathBuf::from("/tmp/model.gguf"),
                offset: 4096,
                len: 8192,
                interval_ms: 500,
            })
        );
    }

    #[test]
    fn help_and_errors() {
        assert_eq!(
            parse_args(vec_s(&["xdna-memguard", "--help"])).unwrap(),
            ParseOutcome::Help
        );
        assert_eq!(
            parse_args(vec_s(&["xdna-memguard", "-V"])).unwrap(),
            ParseOutcome::Version
        );
        assert!(parse_args(vec_s(&["xdna-memguard"])).is_err());
        assert!(parse_args(vec_s(&["xdna-memguard", "--"])).is_err());
        assert!(parse_args(vec_s(&["xdna-memguard", "--pid", "1", "--", "true"])).is_err());
        assert!(parse_args(vec_s(&["xdna-memguard", "--pid", "1"])).is_err());
        assert!(parse_args(vec_s(&["xdna-memguard", "--interval-ms", "0", "--", "true"])).is_err());
        assert!(parse_args(vec_s(&[
            "xdna-memguard",
            "--max-psi-some-avg10",
            "-1.0",
            "--",
            "true"
        ]))
        .is_err());
    }
}
