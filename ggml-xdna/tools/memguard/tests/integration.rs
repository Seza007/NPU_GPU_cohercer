use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("xdna_memguard_test_{prefix}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_xdna-memguard")
}

fn write_fake_proc(
    root: &Path,
    mem_avail_kb: u64,
    psi_some: &str,
    gtt_bytes: u64,
) -> PathBuf {
    let proc_dir = root.join("proc");
    let pressure_dir = proc_dir.join("pressure");
    fs::create_dir_all(&pressure_dir).expect("create fake proc/pressure");
    fs::write(
        proc_dir.join("meminfo"),
        format!(
            "MemTotal:       24000000 kB\nMemFree:         2000000 kB\nMemAvailable:   {mem_avail_kb} kB\n"
        ),
    )
    .expect("write meminfo");
    fs::write(
        pressure_dir.join("memory"),
        format!(
            "some avg10={psi_some} avg60=0.00 avg300=0.00 total=100\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=10\n"
        ),
    )
    .expect("write psi");

    let gtt_file = root.join("mem_info_gtt_used");
    fs::write(&gtt_file, format!("{gtt_bytes}\n")).expect("write gtt");
    proc_dir
}

#[test]
fn low_mem_avail_triggers_sigterm_and_logs_jsonl() {
    let tmp = TempDir::new("low_mem");
    // 100 MiB MemAvailable < default 1 GiB
    let proc_dir = write_fake_proc(tmp.path(), 100 * 1024, "0.00", 1_000_000);
    let gtt_file = tmp.path().join("mem_info_gtt_used");
    let log_file = tmp.path().join("guard.jsonl");

    let start = Instant::now();
    let output = Command::new(bin_path())
        .args([
            "--proc-root",
            proc_dir.to_str().unwrap(),
            "--gtt-path",
            gtt_file.to_str().unwrap(),
            "--log",
            log_file.to_str().unwrap(),
            "--interval-ms",
            "50",
            "--kill-grace-ms",
            "2000",
            "--",
            "sleep",
            "30",
        ])
        .output()
        .expect("run xdna-memguard");

    assert!(
        start.elapsed() < Duration::from_secs(5),
        "child was not terminated promptly"
    );
    assert_eq!(output.status.code(), Some(143));

    let log_text = fs::read_to_string(&log_file).expect("read jsonl log");
    let events: Vec<&str> = log_text.lines().collect();
    assert!(events.iter().any(|l| l.contains(r#""event":"start""#)));
    assert!(events
        .iter()
        .any(|l| l.contains(r#""event":"trigger""#) && l.contains(r#""mem_avail""#)));
    assert!(events.iter().any(|l| l.contains(r#""event":"sigterm""#)));
    assert!(events.iter().any(|l| l.contains(r#""event":"exit""#)));
    assert!(!events.iter().any(|l| l.contains(r#""event":"sigkill""#)));
}

#[test]
fn sigterm_trapping_child_escalates_to_sigkill() {
    let tmp = TempDir::new("sigkill");
    // Start healthy so sh finishes setting `trap "" TERM` before trigger fires.
    let proc_dir = write_fake_proc(tmp.path(), 8 * 1024 * 1024, "0.00", 1_000_000);
    let gtt_file = tmp.path().join("mem_info_gtt_used");
    let log_file = tmp.path().join("guard.jsonl");
    let ready_file = tmp.path().join("trap_ready");

    let mut child = Command::new(bin_path())
        .args([
            "--proc-root",
            proc_dir.to_str().unwrap(),
            "--gtt-path",
            gtt_file.to_str().unwrap(),
            "--log",
            log_file.to_str().unwrap(),
            "--interval-ms",
            "40",
            "--kill-grace-ms",
            "200",
            "--",
            "sh",
            "-c",
            "trap \"\" TERM; touch \"$1\"; exec sleep 30",
            "_",
            ready_file.to_str().unwrap(),
        ])
        .spawn()
        .expect("spawn xdna-memguard");

    let ready_deadline = Instant::now() + Duration::from_secs(3);
    while !ready_file.exists() {
        assert!(
            Instant::now() < ready_deadline,
            "child did not set trap in time"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    let trigger_start = Instant::now();
    // Drop MemAvailable below 1 GiB threshold
    fs::write(
        proc_dir.join("meminfo"),
        "MemTotal:       24000000 kB\nMemAvailable:   102400 kB\n",
    )
    .expect("update meminfo");

    let status = child.wait().expect("wait xdna-memguard");
    let elapsed = trigger_start.elapsed();
    assert!(
        elapsed < Duration::from_secs(4),
        "SIGKILL escalation took too long: {elapsed:?}"
    );
    assert_eq!(status.code(), Some(137));

    let log_text = fs::read_to_string(&log_file).expect("read jsonl log");
    assert!(log_text.contains(r#""event":"start""#));
    assert!(log_text.contains(r#""event":"trigger""#));
    assert!(log_text.contains(r#""event":"sigterm""#));
    assert!(log_text.contains(r#""event":"sigkill""#));
    assert!(log_text.contains(r#""event":"exit""#));
}

#[test]
fn healthy_proc_lets_short_child_exit_zero() {
    let tmp = TempDir::new("healthy");
    // 8 GiB MemAvailable, 100 MiB GTT
    let proc_dir = write_fake_proc(tmp.path(), 8 * 1024 * 1024, "0.00", 100 * 1024 * 1024);
    let gtt_file = tmp.path().join("mem_info_gtt_used");
    let log_file = tmp.path().join("guard.jsonl");

    let output = Command::new(bin_path())
        .args([
            "--proc-root",
            proc_dir.to_str().unwrap(),
            "--gtt-path",
            gtt_file.to_str().unwrap(),
            "--log",
            log_file.to_str().unwrap(),
            "--interval-ms",
            "25",
            "--sample-every-n",
            "1",
            "--",
            "sleep",
            "0.08",
        ])
        .output()
        .expect("run xdna-memguard");

    assert_eq!(output.status.code(), Some(0));
    let log_text = fs::read_to_string(&log_file).expect("read jsonl log");
    assert!(log_text.contains(r#""event":"start""#));
    assert!(log_text.contains(r#""event":"exit""#));
    assert!(!log_text.contains(r#""event":"trigger""#));
    assert!(!log_text.contains(r#""event":"sigterm""#));
}

#[test]
fn fadvise_file_succeeds_without_error() {
    let tmp = TempDir::new("fadvise");
    let proc_dir = write_fake_proc(tmp.path(), 8 * 1024 * 1024, "0.00", 100 * 1024 * 1024);
    let gtt_file = tmp.path().join("mem_info_gtt_used");
    let log_file = tmp.path().join("guard.jsonl");
    let ple_file = tmp.path().join("ple.bin");
    fs::write(&ple_file, vec![0xABu8; 65_536]).expect("write temp ple file");

    let output = Command::new(bin_path())
        .args([
            "--proc-root",
            proc_dir.to_str().unwrap(),
            "--gtt-path",
            gtt_file.to_str().unwrap(),
            "--log",
            log_file.to_str().unwrap(),
            "--interval-ms",
            "30",
            "--fadvise-file",
            ple_file.to_str().unwrap(),
            "--fadvise-offset",
            "4096",
            "--fadvise-len",
            "16384",
            "--fadvise-interval-ms",
            "20",
            "--",
            "sleep",
            "0.12",
        ])
        .output()
        .expect("run xdna-memguard");

    assert_eq!(output.status.code(), Some(0));
    let log_text = fs::read_to_string(&log_file).expect("read jsonl log");
    assert!(log_text.contains(r#""event":"start""#));
    assert!(log_text.contains(r#""event":"exit""#));
    assert!(!log_text.contains(r#""event":"fadvise_warning""#));
    assert!(!log_text.contains(r#""event":"trigger""#));
}

#[test]
fn sigterm_forwarded_to_child_group() {
    let tmp = TempDir::new("sigfwd");
    let proc_dir = write_fake_proc(tmp.path(), 8 * 1024 * 1024, "0.00", 100 * 1024 * 1024);
    let gtt_file = tmp.path().join("mem_info_gtt_used");
    let log_file = tmp.path().join("guard.jsonl");

    let mut guard = Command::new(bin_path())
        .args([
            "--proc-root",
            proc_dir.to_str().unwrap(),
            "--gtt-path",
            gtt_file.to_str().unwrap(),
            "--log",
            log_file.to_str().unwrap(),
            "--interval-ms",
            "50",
            "--",
            "sleep",
            "30",
        ])
        .spawn()
        .expect("spawn xdna-memguard");

    // Wait until start event is logged so signal handler is installed and child is spawned.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Ok(txt) = fs::read_to_string(&log_file) {
            if txt.contains(r#""event":"start""#) {
                break;
            }
        }
        assert!(Instant::now() < deadline, "start event not logged in time");
        std::thread::sleep(Duration::from_millis(10));
    }

    unsafe {
        libc::kill(guard.id() as libc::pid_t, libc::SIGTERM);
    }

    let status = guard.wait().expect("wait guard");
    assert_eq!(status.code(), Some(143));

    let log_text = fs::read_to_string(&log_file).expect("read jsonl log");
    assert!(log_text.contains(r#""event":"signal_forward""#));
    assert!(log_text.contains(r#""reason":"forwarded_signal""#));
}

#[test]
fn pid_mode_triggers_and_terminates_external_pid() {
    let tmp = TempDir::new("pid_mode");
    let proc_dir = write_fake_proc(tmp.path(), 8 * 1024 * 1024, "0.00", 50_000_000_000);
    let gtt_file = tmp.path().join("mem_info_gtt_used");
    let log_file = tmp.path().join("guard.jsonl");

    let mut victim = Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn victim sleep");
    let victim_pid = victim.id().to_string();

    let output = Command::new(bin_path())
        .args([
            "--proc-root",
            proc_dir.to_str().unwrap(),
            "--gtt-path",
            gtt_file.to_str().unwrap(),
            "--log",
            log_file.to_str().unwrap(),
            "--interval-ms",
            "40",
            "--kill-grace-ms",
            "1000",
            "--pid",
            &victim_pid,
        ])
        .output()
        .expect("run xdna-memguard --pid");

    let victim_status = victim.wait().expect("reap victim");
    assert!(!victim_status.success());
    assert_eq!(output.status.code(), Some(143));

    let log_text = fs::read_to_string(&log_file).expect("read jsonl log");
    assert!(log_text.contains(r#""gtt_used""#));
    assert!(log_text.contains(r#""event":"sigterm""#));
    assert!(log_text.contains(r#""event":"exit""#));
}
