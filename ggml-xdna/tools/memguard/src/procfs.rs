use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SampleReadings {
    pub mem_avail_bytes: Option<u64>,
    pub psi_some_avg10: Option<f64>,
    pub psi_full_avg10: Option<f64>,
    pub gtt_bytes: Option<u64>,
    pub cgroup_bytes: Option<u64>,
}

pub fn parse_meminfo_avail_bytes(content: &str) -> Option<u64> {
    for line in content.lines() {
        let Some(rest) = line.strip_prefix("MemAvailable:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let num_str = parts.next()?;
        let val: u64 = num_str.parse().ok()?;
        let mult: u64 = match parts.next() {
            Some("kB") | Some("KB") | Some("KiB") | None => 1024,
            Some("mB") | Some("MB") | Some("MiB") => 1024 * 1024,
            Some("B") | Some("bytes") => 1,
            Some(_) => return None,
        };
        return val.checked_mul(mult);
    }
    None
}

pub fn parse_psi_memory(content: &str) -> (Option<f64>, Option<f64>) {
    let mut some_avg10 = None;
    let mut full_avg10 = None;
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        let mut found = None;
        for token in parts {
            if let Some(raw) = token.strip_prefix("avg10=") {
                if let Ok(v) = raw.parse::<f64>() {
                    if v.is_finite() {
                        found = Some(v);
                    }
                }
                break;
            }
        }
        match kind {
            "some" => some_avg10 = found,
            "full" => full_avg10 = found,
            _ => {}
        }
    }
    (some_avg10, full_avg10)
}

pub fn parse_u64_trimmed(content: &str) -> Option<u64> {
    content.trim().parse::<u64>().ok()
}

pub fn discover_gtt_path_in(drm_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(drm_dir).ok()?;
    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(suffix) = name_str.strip_prefix("card") {
            if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                let candidate = entry.path().join("device").join("mem_info_gtt_used");
                if candidate.is_file() {
                    candidates.push(candidate);
                }
            }
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

pub fn discover_gtt_path() -> Option<PathBuf> {
    discover_gtt_path_in(Path::new("/sys/class/drm"))
}

pub fn sample_all(
    proc_root: &Path,
    gtt_path: Option<&Path>,
    cgroup_dir: Option<&Path>,
    scratch: &mut String,
) -> SampleReadings {
    let mut readings = SampleReadings::default();

    if read_into(proc_root.join("meminfo").as_path(), scratch) {
        readings.mem_avail_bytes = parse_meminfo_avail_bytes(scratch);
    }

    if read_into(proc_root.join("pressure").join("memory").as_path(), scratch) {
        let (some, full) = parse_psi_memory(scratch);
        readings.psi_some_avg10 = some;
        readings.psi_full_avg10 = full;
    }

    if let Some(path) = gtt_path {
        if read_into(path, scratch) {
            readings.gtt_bytes = parse_u64_trimmed(scratch);
        }
    }

    if let Some(cg) = cgroup_dir {
        if read_into(cg.join("memory.current").as_path(), scratch) {
            readings.cgroup_bytes = parse_u64_trimmed(scratch);
        }
    }

    readings
}

fn read_into(path: &Path, buf: &mut String) -> bool {
    use std::io::Read as _;
    buf.clear();
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    f.read_to_string(buf).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_parser() {
        let fixture = "\
MemTotal:       23862436 kB
MemFree:         3236836 kB
MemAvailable:   12083068 kB
Buffers:         1413356 kB
";
        assert_eq!(
            parse_meminfo_avail_bytes(fixture),
            Some(12_083_068 * 1024)
        );
        assert_eq!(parse_meminfo_avail_bytes("MemTotal: 100 kB\n"), None);
        assert_eq!(
            parse_meminfo_avail_bytes("MemAvailable: 512 B\n"),
            Some(512)
        );
    }

    #[test]
    fn psi_parser() {
        let fixture = "\
some avg10=1.25 avg60=0.50 avg300=0.10 total=253871742
full avg10=0.40 avg60=0.12 avg300=0.01 total=252739123
";
        assert_eq!(parse_psi_memory(fixture), (Some(1.25), Some(0.40)));
        assert_eq!(
            parse_psi_memory("some avg10=7.50 avg60=1.00 avg300=0.00 total=10\n"),
            (Some(7.50), None)
        );
        assert_eq!(parse_psi_memory("invalid"), (None, None));
    }

    #[test]
    fn gtt_and_cgroup_parser() {
        assert_eq!(parse_u64_trimmed("808841216\n"), Some(808_841_216));
        assert_eq!(parse_u64_trimmed("  4294967296 \n"), Some(4_294_967_296));
        assert_eq!(parse_u64_trimmed("not-a-num\n"), None);
    }

    #[test]
    fn sample_all_and_discover_gtt() {
        let base = std::env::temp_dir().join(format!("xdna_procfs_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let proc_dir = base.join("proc");
        let pressure_dir = proc_dir.join("pressure");
        let cg_dir = base.join("cgroup");
        let drm_dir = base.join("drm");
        let card1_dev = drm_dir.join("card1").join("device");
        let card1_dp = drm_dir.join("card1-DP-1").join("device");

        fs::create_dir_all(&pressure_dir).unwrap();
        fs::create_dir_all(&cg_dir).unwrap();
        fs::create_dir_all(&card1_dev).unwrap();
        fs::create_dir_all(&card1_dp).unwrap();

        fs::write(proc_dir.join("meminfo"), "MemAvailable: 2048 kB\n").unwrap();
        fs::write(
            pressure_dir.join("memory"),
            "some avg10=3.14 avg60=1.00 avg300=0.50 total=10\n",
        )
        .unwrap();
        fs::write(cg_dir.join("memory.current"), "987654321\n").unwrap();
        let gtt_file = card1_dev.join("mem_info_gtt_used");
        fs::write(&gtt_file, "123456789\n").unwrap();

        let discovered = discover_gtt_path_in(&drm_dir);
        assert_eq!(discovered.as_deref(), Some(gtt_file.as_path()));

        let mut scratch = String::new();
        let r = sample_all(&proc_dir, discovered.as_deref(), Some(&cg_dir), &mut scratch);
        assert_eq!(r.mem_avail_bytes, Some(2048 * 1024));
        assert_eq!(r.psi_some_avg10, Some(3.14));
        assert_eq!(r.psi_full_avg10, None);
        assert_eq!(r.gtt_bytes, Some(123_456_789));
        assert_eq!(r.cgroup_bytes, Some(987_654_321));

        let _ = fs::remove_dir_all(&base);
    }
}
