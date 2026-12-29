//! The header that `kiban_doctor` shows in a terminal. Everything else must never see it.

#[allow(dead_code, reason = "the arguments are not tested here")]
#[path = "../examples/kiban_doctor.rs"]
mod doctor;

use doctor::{LOGO, header, is_for_people};
use kiban_omega::{hardware::HardwareProfile, simd::manifest};

/// `text` without its colors.
fn plain(text: &str) -> String {
    let mut parts = text.split("\x1b[");
    let first = parts.next().unwrap().to_owned();
    parts.fold(first, |out, part| out + part.split_once('m').unwrap().1)
}

#[test]
fn only_people_get_the_header() {
    let term = Some("xterm-256color");
    assert!(is_for_people(false, true, false, term));
    assert!(is_for_people(false, true, false, None));
    assert!(!is_for_people(true, true, false, term), "--json");
    assert!(!is_for_people(false, false, false, term), "a pipe");
    assert!(!is_for_people(false, true, true, term), "NO_COLOR");
    assert!(!is_for_people(false, true, false, Some("dumb")));
}

#[test]
fn the_logo_is_symmetric_and_the_lines_start_in_one_column() {
    for row in LOGO {
        let filled: Vec<_> = row.bytes().map(|pixel| pixel != b'.').collect();
        assert_eq!(filled.len(), 14);
        assert!(filled.iter().rev().eq(&filled), "{row}");
        assert!(row.bytes().all(|pixel| matches!(pixel, b'.' | b'3'..=b'9')));
    }
    let text = header(HardwareProfile::get());
    let rows: Vec<_> = text.lines().collect();
    // An empty line, and six rows for twelve of pixels.
    assert_eq!(rows.len(), 7);
    assert!(rows.iter().all(|row| row.is_empty() || row.ends_with("\x1b[0m")), "{text:?}");
    let kernels = manifest::probe().len();
    let checked = format!("{kernels}/{kernels} kernels verified against scalar");
    for (row, start) in rows[2..5].iter().zip(["kiban ", std::env::consts::ARCH, &checked]) {
        let line: String = plain(row).chars().skip(14).collect();
        assert!(line.strip_prefix("   ").is_some_and(|line| line.starts_with(start)), "{line:?}");
        assert!(line.chars().count() < 66, "too wide for 80 columns: {line:?}");
    }
}
