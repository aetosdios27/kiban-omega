//! Says what Kiban found out about this machine, and which version of each kernel runs on it.
//!
//! ```text
//! cargo run --example kiban_doctor              # for people
//! cargo run --example kiban_doctor -- --json    # for programs
//! cargo run --example kiban_doctor -- --strict  # also fails if a kernel runs as scalar code
//! ```
//!
//! A terminal also gets the logo. Pipes, `--json` and `NO_COLOR` do not.

use kiban_omega::{hardware::HardwareProfile, simd::manifest};
use std::{
    fmt::Write,
    io::{IsTerminal, stdout},
    process::ExitCode,
};

/// `assets/logo.svg` on 14 by 12 pixels, which most fonts make about as wide as high. A digit is how
/// much of the pixel the dots of the logo cover, from 3 to 9. The outline is the same on both sides.
pub const LOGO: [&str; 12] = [
    "....345565....",
    "..3479999887..",
    ".3599....9898.",
    ".489......899.",
    "459........895",
    "569........795",
    "579........896",
    "379........993",
    ".599......696.",
    "..7796..3499..",
    "566799..579779",
    "899999..999999",
];

type Rgb = [u8; 3];

/// The orange of the logo, for 9.
const ORANGE: Rgb = [0xFF, 0x47, 0x19];
/// For 0, which no pixel has, so that the outline stays visible.
const EMBER: Rgb = [0x90, 0x2C, 0x12];
const MUTED: Rgb = [0x8E, 0x8E, 0x93];
const DIM: Rgb = [0x6C, 0x6C, 0x70];

fn tone(pixel: u8) -> Option<Rgb> {
    let level = char::from(pixel).to_digit(10)?;
    Some(std::array::from_fn(|i| {
        let [from, to] = [EMBER[i], ORANGE[i]].map(u32::from);
        ((from * (9 - level) + to * level) / 9) as u8
    }))
}

fn color([r, g, b]: Rgb) -> String {
    format!("\x1b[38;2;{r};{g};{b}m")
}

/// Two rows of pixels as one row of text, always 14 columns wide.
fn half_blocks(top: &str, bottom: &str) -> String {
    let mut out = String::new();
    for (top, bottom) in top.bytes().zip(bottom.bytes()) {
        // Empty pixels keep the background of the terminal, whatever it is.
        match (tone(top), tone(bottom)) {
            (None, None) => out.push(' '),
            (Some(top), None) => out += &format!("{}▀\x1b[0m", color(top)),
            (None, Some(bottom)) => out += &format!("{}▄\x1b[0m", color(bottom)),
            (Some(top), Some(bottom)) if top == bottom => out += &format!("{}█\x1b[0m", color(top)),
            (Some(top), Some([r, g, b])) => {
                out += &format!("{}\x1b[48;2;{r};{g};{b}m▀\x1b[0m", color(top));
            }
        }
    }
    out
}

/// The logo with three lines next to the opening of the Ω.
pub fn header(hw: &HardwareProfile) -> String {
    let machine = format!(
        "{} · {} · {} threads · {} KiB L2",
        std::env::consts::ARCH,
        hw.simd.as_str(),
        hw.logical_cores,
        hw.l2_bytes >> 10,
    );
    let kernels = manifest::probe();
    let right = kernels.iter().filter(|kernel| kernel.matches_scalar == Some(true)).count();
    let checked = format!("{right}/{} kernels verified against scalar", kernels.len());
    let lines = [
        String::new(),
        // Bold in the color of the terminal, which is white on black and black on white.
        format!("\x1b[1mkiban\x1b[0m {}{}\x1b[0m", color(MUTED), env!("CARGO_PKG_VERSION")),
        format!("{}{machine}\x1b[0m", color(MUTED)),
        format!("{}{checked}\x1b[0m", color(DIM)),
        String::new(),
        String::new(),
    ];
    let mut out = String::from("\n");
    for (rows, line) in LOGO.as_chunks::<2>().0.iter().zip(lines) {
        let row = format!("{}   {line}", half_blocks(rows[0], rows[1]));
        writeln!(out, "{}", row.trim_end()).expect("writing to a string cannot fail");
    }
    out
}

/// Whether to show the header.
pub fn is_for_people(json: bool, terminal: bool, no_color: bool, term: Option<&str>) -> bool {
    !json && terminal && !no_color && term != Some("dumb")
}

fn main() -> ExitCode {
    let (mut json, mut strict) = (false, false);
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--json" => json = true,
            "--strict" => strict = true,
            _ => {
                eprintln!("usage: kiban_doctor [--json] [--strict]");
                return ExitCode::from(2);
            }
        }
    }
    let hw = HardwareProfile::get();
    let no_color = std::env::var_os("NO_COLOR").is_some();
    let term = std::env::var("TERM").ok();
    if is_for_people(json, stdout().is_terminal(), no_color, term.as_deref()) {
        println!("{}", header(hw));
    }
    println!("{}", if json { hw.doctor_json() } else { hw.doctor_report() });
    if strict && let Err(problems) = hw.doctor_strict() {
        eprintln!("{problems}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
