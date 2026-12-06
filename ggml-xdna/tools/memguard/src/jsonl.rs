use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn unix_ts_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub struct JsonLine<'a> {
    buf: &'a mut String,
    first: bool,
}

impl<'a> JsonLine<'a> {
    pub fn begin(buf: &'a mut String, event: &str, ts_ms: u64) -> Self {
        buf.clear();
        buf.push('{');
        let mut line = Self { buf, first: true };
        line.field_u64("ts_ms", ts_ms);
        line.field_str("event", event);
        line
    }

    fn sep(&mut self, key: &str) {
        if !self.first {
            self.buf.push(',');
        }
        self.first = false;
        push_json_str(self.buf, key);
        self.buf.push(':');
    }

    pub fn field_str(&mut self, key: &str, val: &str) {
        self.sep(key);
        push_json_str(self.buf, val);
    }

    pub fn field_opt_str(&mut self, key: &str, val: Option<&str>) {
        self.sep(key);
        match val {
            Some(v) => push_json_str(self.buf, v),
            None => self.buf.push_str("null"),
        }
    }

    pub fn field_u64(&mut self, key: &str, val: u64) {
        self.sep(key);
        let _ = write!(self.buf, "{val}");
    }

    pub fn field_opt_u64(&mut self, key: &str, val: Option<u64>) {
        self.sep(key);
        match val {
            Some(v) => {
                let _ = write!(self.buf, "{v}");
            }
            None => self.buf.push_str("null"),
        }
    }

    pub fn field_i32(&mut self, key: &str, val: i32) {
        self.sep(key);
        let _ = write!(self.buf, "{val}");
    }

    pub fn field_bool(&mut self, key: &str, val: bool) {
        self.sep(key);
        self.buf.push_str(if val { "true" } else { "false" });
    }

    pub fn field_opt_f64(&mut self, key: &str, val: Option<f64>) {
        self.sep(key);
        match val {
            Some(v) if v.is_finite() => {
                let _ = write!(self.buf, "{v:.2}");
            }
            _ => self.buf.push_str("null"),
        }
    }

    pub fn field_str_array(&mut self, key: &str, vals: &[&str]) {
        self.sep(key);
        self.buf.push('[');
        for (idx, v) in vals.iter().enumerate() {
            if idx > 0 {
                self.buf.push(',');
            }
            push_json_str(self.buf, v);
        }
        self.buf.push(']');
    }

    pub fn finish(&mut self) -> &str {
        self.buf.push_str("}\n");
        self.buf.as_str()
    }
}

pub struct Logger {
    file: Option<File>,
    buf: String,
}

impl Logger {
    pub fn open(path: Option<&Path>) -> io::Result<Self> {
        let file = match path {
            Some(p) => Some(OpenOptions::new().create(true).append(true).open(p)?),
            None => None,
        };
        Ok(Self {
            file,
            buf: String::with_capacity(512),
        })
    }

    pub fn log_with<F>(&mut self, event: &str, fill: F)
    where
        F: FnOnce(&mut JsonLine<'_>),
    {
        let ts = unix_ts_ms();
        let mut line = JsonLine::begin(&mut self.buf, event, ts);
        fill(&mut line);
        let bytes = line.finish().as_bytes();
        let _ = match &mut self.file {
            Some(f) => f.write_all(bytes),
            None => io::stderr().write_all(bytes),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_string_escaping() {
        let mut out = String::new();
        push_json_str(&mut out, "a\"b\\c\nd\re\tf\x08\x0c\x01");
        assert_eq!(out, r#""a\"b\\c\nd\re\tf\b\f\u0001""#);
    }

    #[test]
    fn json_line_formatting() {
        let mut buf = String::new();
        let mut line = JsonLine::begin(&mut buf, "trigger", 1700000000123);
        line.field_str_array("reasons", &["mem_avail", "psi_some"]);
        line.field_opt_u64("mem_avail_bytes", Some(512));
        line.field_opt_u64("gtt_bytes", None);
        line.field_opt_f64("psi_some_avg10", Some(12.345));
        line.field_opt_f64("psi_full_avg10", Some(f64::NAN));
        line.field_bool("mlocked", true);
        let text = line.finish();
        assert_eq!(
            text,
            "{\"ts_ms\":1700000000123,\"event\":\"trigger\",\"reasons\":[\"mem_avail\",\"psi_some\"],\"mem_avail_bytes\":512,\"gtt_bytes\":null,\"psi_some_avg10\":12.35,\"psi_full_avg10\":null,\"mlocked\":true}\n"
        );
    }
}
