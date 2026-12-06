use std::fs::File;
use std::io;
use std::os::fd::AsRawFd as _;
use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicI32, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::cli::{
    Config, FadviseConfig, Target, EXIT_USAGE, EXIT_WATCHDOG_SIGKILL, EXIT_WATCHDOG_SIGTERM,
};
use crate::jsonl::{JsonLine, Logger};
use crate::procfs::{discover_gtt_path, sample_all, SampleReadings};

static RECEIVED_SIGNAL: AtomicI32 = AtomicI32::new(0);

extern "C" fn handle_signal(sig: libc::c_int) {
    RECEIVED_SIGNAL.store(sig, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handle_signal as *const () as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = 0;
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        libc::SIGINT => "SIGINT",
        libc::SIGTERM => "SIGTERM",
        libc::SIGKILL => "SIGKILL",
        _ => "SIGNAL",
    }
}

#[derive(Debug, Clone, Copy)]
struct MemlockStatus {
    rlim_cur: Option<u64>,
    rlim_max: Option<u64>,
    mlocked: bool,
}

fn format_rlim(val: libc::rlim_t) -> Option<u64> {
    if val == libc::RLIM_INFINITY {
        None
    } else {
        Some(val as u64)
    }
}

fn apply_mlockall(no_mlock: bool, logger: &mut Logger) -> MemlockStatus {
    let mut rlim: libc::rlimit = unsafe { std::mem::zeroed() };
    let (rlim_cur, rlim_max) = unsafe {
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rlim) == 0 {
            (format_rlim(rlim.rlim_cur), format_rlim(rlim.rlim_max))
        } else {
            (None, None)
        }
    };

    if no_mlock {
        return MemlockStatus {
            rlim_cur,
            rlim_max,
            mlocked: false,
        };
    }

    let rc = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        let errno = err.raw_os_error().unwrap_or(0);
        let err_msg = err.to_string();
        logger.log_with("mlock_warning", |j| {
            j.field_i32("errno", errno);
            j.field_str("error", &err_msg);
            j.field_opt_u64("rlim_cur_bytes", rlim_cur);
            j.field_opt_u64("rlim_max_bytes", rlim_max);
        });
        MemlockStatus {
            rlim_cur,
            rlim_max,
            mlocked: false,
        }
    } else {
        MemlockStatus {
            rlim_cur,
            rlim_max,
            mlocked: true,
        }
    }
}

pub fn evaluate_triggers(cfg: &Config, readings: &SampleReadings) -> Vec<&'static str> {
    let mut reasons = Vec::new();
    if let Some(mem_avail) = readings.mem_avail_bytes {
        if mem_avail < cfg.min_mem_avail_bytes {
            reasons.push("mem_avail");
        }
    }
    if let Some(gtt) = readings.gtt_bytes {
        if gtt > cfg.max_gtt_bytes {
            reasons.push("gtt_used");
        }
    }
    if let (Some(limit), Some(psi)) = (cfg.max_psi_some_avg10, readings.psi_some_avg10) {
        if psi > limit {
            reasons.push("psi_some");
        }
    }
    if let (Some(limit), Some(cg)) = (cfg.max_cgroup_bytes, readings.cgroup_bytes) {
        if cg > limit {
            reasons.push("cgroup_mem");
        }
    }
    reasons
}

enum TargetExit {
    Child(ExitStatus),
    ExternalExited,
}

impl TargetExit {
    fn exit_code(&self) -> i32 {
        match self {
            TargetExit::Child(status) => {
                if let Some(code) = status.code() {
                    code
                } else if let Some(sig) = status.signal() {
                    128 + sig
                } else {
                    1
                }
            }
            TargetExit::ExternalExited => 0,
        }
    }

    fn detail_fields(&self, j: &mut JsonLine<'_>) {
        match self {
            TargetExit::Child(status) => {
                j.field_opt_u64("child_code", status.code().map(|c| c as u64));
                j.field_opt_u64("child_signal", status.signal().map(|s| s as u64));
            }
            TargetExit::ExternalExited => {
                j.field_opt_u64("child_code", None);
                j.field_opt_u64("child_signal", None);
            }
        }
    }
}

enum SupervisedTarget {
    Child {
        child: Child,
        pid: libc::pid_t,
        pgid: libc::pid_t,
    },
    ExternalPid {
        pid: libc::pid_t,
        pgid: Option<libc::pid_t>,
        proc_root: PathBuf,
    },
}

impl SupervisedTarget {
    fn start(target: &Target, proc_root: &Path) -> io::Result<Self> {
        match target {
            Target::Command { program, args } => {
                let mut cmd = Command::new(program);
                cmd.args(args);
                unsafe {
                    cmd.pre_exec(|| {
                        if libc::setpgid(0, 0) != 0 {
                            return Err(io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                let child = cmd.spawn()?;
                let pid = child.id() as libc::pid_t;
                if pid <= 1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "spawned child PID <= 1",
                    ));
                }
                Ok(SupervisedTarget::Child {
                    child,
                    pid,
                    pgid: pid,
                })
            }
            Target::Pid(pid) => {
                let pid = *pid;
                if !is_pid_alive(pid, proc_root) {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("target PID {pid} is not alive or inaccessible"),
                    ));
                }
                let own_pgid = unsafe { libc::getpgrp() };
                let target_pgid = unsafe { libc::getpgid(pid) };
                let pgid = if target_pgid > 1 && target_pgid != own_pgid {
                    Some(target_pgid)
                } else {
                    None
                };
                Ok(SupervisedTarget::ExternalPid {
                    pid,
                    pgid,
                    proc_root: proc_root.to_path_buf(),
                })
            }
        }
    }

    fn pid(&self) -> libc::pid_t {
        match self {
            SupervisedTarget::Child { pid, .. } | SupervisedTarget::ExternalPid { pid, .. } => *pid,
        }
    }

    fn pgid(&self) -> Option<libc::pid_t> {
        match self {
            SupervisedTarget::Child { pgid, .. } => Some(*pgid),
            SupervisedTarget::ExternalPid { pgid, .. } => *pgid,
        }
    }

    fn try_wait(&mut self) -> io::Result<Option<TargetExit>> {
        match self {
            SupervisedTarget::Child { child, .. } => {
                child.try_wait().map(|opt| opt.map(TargetExit::Child))
            }
            SupervisedTarget::ExternalPid { pid, proc_root, .. } => {
                if is_pid_alive(*pid, proc_root) {
                    Ok(None)
                } else {
                    Ok(Some(TargetExit::ExternalExited))
                }
            }
        }
    }

    fn send_signal(&self, sig: libc::c_int) -> io::Result<()> {
        let rc = match self {
            SupervisedTarget::Child { pgid, .. } => {
                if *pgid <= 1 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "refusing to signal pgid <= 1",
                    ));
                }
                unsafe { libc::kill(-*pgid, sig) }
            }
            SupervisedTarget::ExternalPid { pid, pgid, .. } => match pgid {
                Some(g) if *g > 1 => unsafe { libc::kill(-*g, sig) },
                _ => {
                    if *pid <= 1 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "refusing to signal pid <= 1",
                        ));
                    }
                    unsafe { libc::kill(*pid, sig) }
                }
            },
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

fn parse_proc_stat_state(stat_line: &str) -> Option<char> {
    let (_, after_comm) = stat_line.rsplit_once(')')?;
    after_comm.trim_start().chars().next()
}

fn is_pid_alive(pid: libc::pid_t, proc_root: &Path) -> bool {
    if pid <= 1 {
        return false;
    }
    let rc = unsafe { libc::kill(pid, 0) };
    if rc != 0 {
        let errno = io::Error::last_os_error().raw_os_error().unwrap_or(0);
        return errno == libc::EPERM;
    }
    // A zombie child waiting for its parent to reap it still responds to kill(pid, 0).
    let custom_stat_path = proc_root.join(pid.to_string()).join("stat");
    let stat_opt = std::fs::read_to_string(&custom_stat_path).ok().or_else(|| {
        if proc_root != Path::new("/proc") {
            std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()
        } else {
            None
        }
    });
    if let Some(stat) = stat_opt {
        if let Some(state) = parse_proc_stat_state(&stat) {
            return state != 'Z' && state != 'X';
        }
    }
    true
}

struct FadviseState {
    cfg: FadviseConfig,
    file: Option<File>,
    last_run: Option<Instant>,
    warned_open: bool,
    warned_advise: bool,
}

impl FadviseState {
    fn new(cfg: FadviseConfig) -> Self {
        Self {
            cfg,
            file: None,
            last_run: None,
            warned_open: false,
            warned_advise: false,
        }
    }

    fn maybe_run(&mut self, now: Instant, logger: &mut Logger) {
        let interval = Duration::from_millis(self.cfg.interval_ms);
        if let Some(prev) = self.last_run {
            if now.duration_since(prev) < interval {
                return;
            }
        }
        self.last_run = Some(now);

        if self.file.is_none() {
            match File::open(&self.cfg.path) {
                Ok(f) => {
                    self.file = Some(f);
                    self.warned_open = false;
                }
                Err(e) => {
                    if !self.warned_open {
                        let msg = e.to_string();
                        let path_str = self.cfg.path.to_string_lossy();
                        logger.log_with("fadvise_warning", |j| {
                            j.field_str("stage", "open");
                            j.field_str("path", &path_str);
                            j.field_str("error", &msg);
                        });
                        self.warned_open = true;
                    }
                    return;
                }
            }
        }

        if let Some(f) = &self.file {
            let rc = unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    self.cfg.offset as libc::off_t,
                    self.cfg.len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
            if rc != 0 {
                if !self.warned_advise {
                    let err_msg = io::Error::from_raw_os_error(rc).to_string();
                    let path_str = self.cfg.path.to_string_lossy();
                    logger.log_with("fadvise_warning", |j| {
                        j.field_str("stage", "posix_fadvise");
                        j.field_str("path", &path_str);
                        j.field_i32("errno", rc);
                        j.field_str("error", &err_msg);
                    });
                    self.warned_advise = true;
                }
                if rc == libc::EBADF {
                    self.file = None;
                }
            } else {
                self.warned_advise = false;
            }
        }
    }
}

fn log_readings(j: &mut JsonLine<'_>, r: &SampleReadings) {
    j.field_opt_u64("mem_avail_bytes", r.mem_avail_bytes);
    j.field_opt_u64("gtt_bytes", r.gtt_bytes);
    j.field_opt_f64("psi_some_avg10", r.psi_some_avg10);
    j.field_opt_f64("psi_full_avg10", r.psi_full_avg10);
    j.field_opt_u64("cgroup_bytes", r.cgroup_bytes);
}

fn wait_for_exit(target: &mut SupervisedTarget, max_wait: Duration) -> Option<TargetExit> {
    let deadline = Instant::now() + max_wait;
    loop {
        if let Ok(Some(status)) = target.try_wait() {
            return Some(status);
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        let rem = deadline.duration_since(now);
        thread::sleep(rem.min(Duration::from_millis(15)));
    }
}

fn trigger_and_kill(
    cfg: &Config,
    target: &mut SupervisedTarget,
    reasons: &[&str],
    readings: &SampleReadings,
    logger: &mut Logger,
) -> i32 {
    logger.log_with("trigger", |j| {
        j.field_str_array("reasons", reasons);
        log_readings(j, readings);
        j.field_u64("min_mem_avail_bytes", cfg.min_mem_avail_bytes);
        j.field_u64("max_gtt_bytes", cfg.max_gtt_bytes);
        j.field_opt_f64("max_psi_some_avg10", cfg.max_psi_some_avg10);
        j.field_opt_u64("max_cgroup_bytes", cfg.max_cgroup_bytes);
    });

    let pid = target.pid();
    let pgid = target.pgid();
    logger.log_with("sigterm", |j| {
        j.field_i32("pid", pid);
        j.field_opt_u64("pgid", pgid.map(|g| g as u64));
        j.field_u64("kill_grace_ms", cfg.kill_grace_ms);
    });
    if let Err(e) = target.send_signal(libc::SIGTERM) {
        let msg = e.to_string();
        logger.log_with("signal_error", |j| {
            j.field_str("signal", "SIGTERM");
            j.field_str("error", &msg);
        });
    }

    if let Some(exit_status) = wait_for_exit(target, Duration::from_millis(cfg.kill_grace_ms)) {
        logger.log_with("exit", |j| {
            j.field_str("reason", "watchdog_sigterm");
            j.field_i32("exit_code", EXIT_WATCHDOG_SIGTERM);
            exit_status.detail_fields(j);
        });
        return EXIT_WATCHDOG_SIGTERM;
    }

    logger.log_with("sigkill", |j| {
        j.field_i32("pid", pid);
        j.field_opt_u64("pgid", pgid.map(|g| g as u64));
    });
    if let Err(e) = target.send_signal(libc::SIGKILL) {
        let msg = e.to_string();
        logger.log_with("signal_error", |j| {
            j.field_str("signal", "SIGKILL");
            j.field_str("error", &msg);
        });
    }

    let final_status = wait_for_exit(target, Duration::from_millis(5_000));
    logger.log_with("exit", |j| {
        j.field_str("reason", "watchdog_sigkill");
        j.field_i32("exit_code", EXIT_WATCHDOG_SIGKILL);
        if let Some(st) = &final_status {
            st.detail_fields(j);
        } else {
            j.field_bool("reap_timeout", true);
        }
    });
    EXIT_WATCHDOG_SIGKILL
}

pub fn run(cfg: &Config) -> i32 {
    let mut logger = match Logger::open(cfg.log_path.as_deref()) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("xdna-memguard: failed to open log: {e}");
            return EXIT_USAGE;
        }
    };

    install_signal_handlers();
    let mlock_status = apply_mlockall(cfg.no_mlock, &mut logger);

    let gtt_path: Option<PathBuf> = cfg.gtt_path.clone().or_else(discover_gtt_path);

    let mut target = match SupervisedTarget::start(&cfg.target, &cfg.proc_root) {
        Ok(t) => t,
        Err(e) => {
            let msg = e.to_string();
            logger.log_with("start_error", |j| {
                j.field_str("error", &msg);
            });
            return EXIT_USAGE;
        }
    };

    let proc_str = cfg.proc_root.to_string_lossy();
    let gtt_str = gtt_path.as_ref().map(|p| p.to_string_lossy());
    let cg_str = cfg.cgroup.as_ref().map(|p| p.to_string_lossy());

    logger.log_with("start", |j| {
        j.field_i32("pid", target.pid());
        j.field_opt_u64("pgid", target.pgid().map(|g| g as u64));
        j.field_bool("mlocked", mlock_status.mlocked);
        j.field_opt_u64("rlim_memlock_cur", mlock_status.rlim_cur);
        j.field_opt_u64("rlim_memlock_max", mlock_status.rlim_max);
        j.field_str("proc_root", &proc_str);
        j.field_opt_str("gtt_path", gtt_str.as_deref());
        j.field_opt_str("cgroup", cg_str.as_deref());
        j.field_u64("interval_ms", cfg.interval_ms);
        j.field_u64("min_mem_avail_bytes", cfg.min_mem_avail_bytes);
        j.field_u64("max_gtt_bytes", cfg.max_gtt_bytes);
        j.field_opt_f64("max_psi_some_avg10", cfg.max_psi_some_avg10);
        j.field_opt_u64("max_cgroup_bytes", cfg.max_cgroup_bytes);
        j.field_u64("kill_grace_ms", cfg.kill_grace_ms);
    });

    let mut fadvise_state = cfg.fadvise.clone().map(FadviseState::new);
    let mut scratch = String::with_capacity(4096);
    let mut poll_count: u64 = 0;
    let mut forwarded_sig: Option<i32> = None;
    let poll_interval = Duration::from_millis(cfg.interval_ms);

    loop {
        let sig = RECEIVED_SIGNAL.swap(0, Ordering::SeqCst);
        if sig != 0 {
            forwarded_sig = Some(sig);
            logger.log_with("signal_forward", |j| {
                j.field_str("signal", signal_name(sig));
                j.field_i32("pid", target.pid());
                j.field_opt_u64("pgid", target.pgid().map(|g| g as u64));
            });
            let _ = target.send_signal(sig);
        }

        match target.try_wait() {
            Ok(Some(exit_status)) => {
                let code = match (&exit_status, forwarded_sig) {
                    (TargetExit::ExternalExited, Some(s)) => 128 + s,
                    _ => exit_status.exit_code(),
                };
                let reason = if forwarded_sig.is_some() {
                    "forwarded_signal"
                } else {
                    "target_exit"
                };
                logger.log_with("exit", |j| {
                    j.field_str("reason", reason);
                    j.field_i32("exit_code", code);
                    exit_status.detail_fields(j);
                });
                return code;
            }
            Ok(None) => {}
            Err(e) => {
                let msg = e.to_string();
                logger.log_with("wait_error", |j| {
                    j.field_str("error", &msg);
                });
                return 1;
            }
        }

        let readings = sample_all(
            &cfg.proc_root,
            gtt_path.as_deref(),
            cfg.cgroup.as_deref(),
            &mut scratch,
        );
        poll_count = poll_count.saturating_add(1);

        let reasons = evaluate_triggers(cfg, &readings);
        if !reasons.is_empty() {
            return trigger_and_kill(cfg, &mut target, &reasons, &readings, &mut logger);
        }

        if cfg.sample_every_n > 0 && poll_count % cfg.sample_every_n == 0 {
            logger.log_with("sample", |j| {
                j.field_u64("poll", poll_count);
                log_readings(j, &readings);
            });
        }

        if let Some(fa) = &mut fadvise_state {
            fa.maybe_run(Instant::now(), &mut logger);
        }

        // Sleep in <= 100 ms slices so forwarded signals are noticed promptly.
        let mut remaining = poll_interval;
        while !remaining.is_zero() {
            if RECEIVED_SIGNAL.load(Ordering::SeqCst) != 0 {
                break;
            }
            let slice = remaining.min(Duration::from_millis(100));
            thread::sleep(slice);
            remaining = remaining.saturating_sub(slice);
            if let Ok(Some(exit_status)) = target.try_wait() {
                let code = match (&exit_status, forwarded_sig) {
                    (TargetExit::ExternalExited, Some(s)) => 128 + s,
                    _ => exit_status.exit_code(),
                };
                let reason = if forwarded_sig.is_some() {
                    "forwarded_signal"
                } else {
                    "target_exit"
                };
                logger.log_with("exit", |j| {
                    j.field_str("reason", reason);
                    j.field_i32("exit_code", code);
                    exit_status.detail_fields(j);
                });
                return code;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> Config {
        Config {
            proc_root: PathBuf::from("/proc"),
            gtt_path: None,
            cgroup: None,
            log_path: None,
            interval_ms: 100,
            sample_every_n: 0,
            min_mem_avail_bytes: 1_000,
            max_gtt_bytes: 2_000,
            max_psi_some_avg10: Some(10.0),
            max_cgroup_bytes: Some(3_000),
            kill_grace_ms: 3000,
            no_mlock: true,
            fadvise: None,
            target: Target::Pid(9999),
        }
    }

    #[test]
    fn trigger_boundaries_and_missing_readings() {
        let cfg = test_config();

        // Missing readings never trigger
        assert!(evaluate_triggers(&cfg, &SampleReadings::default()).is_empty());

        // Exact boundaries do not trigger
        let boundary = SampleReadings {
            mem_avail_bytes: Some(1_000),
            gtt_bytes: Some(2_000),
            psi_some_avg10: Some(10.0),
            psi_full_avg10: None,
            cgroup_bytes: Some(3_000),
        };
        assert!(evaluate_triggers(&cfg, &boundary).is_empty());

        // Breached thresholds trigger with accurate names
        let breached = SampleReadings {
            mem_avail_bytes: Some(999),
            gtt_bytes: Some(2_001),
            psi_some_avg10: Some(10.01),
            psi_full_avg10: Some(5.0),
            cgroup_bytes: Some(3_001),
        };
        assert_eq!(
            evaluate_triggers(&cfg, &breached),
            vec!["mem_avail", "gtt_used", "psi_some", "cgroup_mem"]
        );
    }

    #[test]
    fn proc_stat_state_handles_spaces_and_parens() {
        assert_eq!(
            parse_proc_stat_state("1234 (weird (proc) name) Z 1 2 3"),
            Some('Z')
        );
        assert_eq!(parse_proc_stat_state("42 (sleep) S 1 2 3"), Some('S'));
        assert_eq!(parse_proc_stat_state("bad"), None);
    }

    #[test]
    fn is_pid_alive_honors_custom_proc_root_and_falls_back() {
        struct CleanDir(PathBuf);
        impl Drop for CleanDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let self_pid = std::process::id() as libc::pid_t;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_root = std::env::temp_dir().join(format!(
            "xdna-memguard-proc-test-{self_pid}-{nonce}"
        ));
        let pid_dir = tmp_root.join(self_pid.to_string());
        std::fs::create_dir_all(&pid_dir).expect("create fake proc/<pid>");
        let _cleanup = CleanDir(tmp_root.clone());

        let stat_path = pid_dir.join("stat");
        std::fs::write(&stat_path, format!("{self_pid} (test) Z 1 1 1"))
            .expect("write zombie stat");
        assert!(!is_pid_alive(self_pid, &tmp_root));

        std::fs::write(&stat_path, format!("{self_pid} (test) S 1 1 1"))
            .expect("write sleeping stat");
        assert!(is_pid_alive(self_pid, &tmp_root));

        std::fs::remove_file(&stat_path).expect("remove fake stat");
        assert!(is_pid_alive(self_pid, &tmp_root));
    }
}
