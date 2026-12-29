//! Says what Kiban found out about this machine, and which version of each kernel runs on it.
//!
//! ```text
//! cargo run --example kiban_doctor              # for people
//! cargo run --example kiban_doctor -- --json    # for programs
//! cargo run --example kiban_doctor -- --strict  # also fails if a kernel runs as scalar code
//! ```

use kiban_omega::hardware::HardwareProfile;
use std::process::ExitCode;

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
    println!("{}", if json { hw.doctor_json() } else { hw.doctor_report() });
    if strict && let Err(problems) = hw.doctor_strict() {
        eprintln!("{problems}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
