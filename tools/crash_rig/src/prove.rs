//! Puts the rig itself on trial: breaks something on purpose, and demands that the rig says so.

use std::path::Path;
use std::time::{Duration, Instant};

use crate::work::History;
use crate::{Plan, Rng, Setup, Tally, many};

/// Something that never happened, told to the checker as if it had been confirmed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lie {
    Put,
    Delete,
    Remember,
    Forget,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tamper {
    /// Every file is gone before the check.
    Empty,
    Lie(Lie),
    /// The process that checks dies, or never ends.
    Abort,
    Panic,
    Hang,
}

impl Tamper {
    /// Returns whether the check has to fail now.
    pub fn apply(self, dir: &Path, history: &mut History, rng: &mut Rng) -> bool {
        match self {
            Self::Empty => {
                std::fs::remove_dir_all(dir).unwrap();
                std::fs::create_dir(dir).unwrap();
                history.owes()
            }
            Self::Lie(lie) => history.lie(lie, rng),
            Self::Abort | Self::Panic | Self::Hang => true,
        }
    }
}

/// Reasons not to believe a run that found nothing.
pub fn weak(all: &Tally) -> Vec<String> {
    let needs = ["trials", "saves confirmed", "confirmed saves asked for", "disks checked", "power cuts", "power cuts with something unsafe", "faults that hit"];
    needs.iter().filter(|what| all.get(what) == 0).map(|what| format!("no {what}")).collect()
}

/// What the rig cannot notice, and why. Anything else that it does not notice is a failure.
const KNOWN: &[(&str, &str)] = &[
    ("fsync kiban_omega.ckpt.tmp", "harmless: a checkpoint with a wrong checksum is ignored, and the log read instead"),
    ("drop kiban_omega.ckpt.tmp", "harmless: a checkpoint with a wrong checksum is ignored, and the log read instead"),
    ("fsync wal_lane_N.ext.tmp", "harmless: a marker for versions before 0.2, which refuse it damaged too"),
    ("drop wal_lane_N.ext.tmp", "harmless: a marker for versions before 0.2, which refuse it damaged too"),
    ("fdatasync wal_lane_N.seal.par", "NOT COVERED: read only if a bad byte follows a power cut during a compaction"),
    ("drop wal_lane_N.seal.par", "NOT COVERED: read only if a bad byte follows a power cut during a compaction"),
];

pub fn prove(workers: u64, seconds: u64) -> i32 {
    let run = |setup: Setup, seconds: u64| {
        let begun = Instant::now();
        let first = setup.cheat.is_some() || setup.tamper.is_some();
        // Always the same seeds.
        let all = many(
            workers,
            |i| (begun.elapsed() < Duration::from_secs(seconds)).then_some(((1 << 40) + i, Plan::Random)),
            |t| t.findings.len() >= if first { 1 } else { 20 },
            &setup,
        );
        (all, begun.elapsed())
    };
    let mut bad = 0;

    println!("The engine as it is. There must be no finding.");
    let (honest, _) = run(Setup { gentle: true, ..Default::default() }, seconds);
    println!("    {} findings in {} trials, {} disks", honest.findings.len(), honest.get("trials"), honest.get("disks checked"));
    for finding in &honest.findings {
        println!("    FOUND {finding}");
    }
    for reason in weak(&honest) {
        println!("    PROVES NOTHING: {reason}");
        bad += 1;
    }
    bad += i32::from(!honest.findings.is_empty());

    println!("\nLies to the checker. It must see through each one, every time.");
    let lies = [Lie::Put, Lie::Delete, Lie::Remember, Lie::Forget].map(Tamper::Lie);
    for tamper in [Tamper::Empty, Tamper::Abort, Tamper::Panic, Tamper::Hang].into_iter().chain(lies) {
        let (all, _) = run(Setup { tamper: Some(tamper), gentle: true, ..Default::default() }, 3);
        let (told, believed) = (all.get("lies told"), all.get("lies believed"));
        println!("    {} {tamper:?}: believed {believed} of {told}", if told > 0 && believed == 0 { "ok  " } else { "FAIL" });
        bad += i32::from(told == 0 || believed > 0);
    }

    let mut cheats: Vec<String> = ["hide a write", "swallow syncs", "swallow writes", "forget"].map(String::from).into();
    for what in honest.counts.keys().filter(|w| !w.ends_with(" FAILED")) {
        if let Some(call) = what.strip_prefix("call fsync ").map(|c| format!("fsync {c}")).or(what.strip_prefix("call fdatasync ").map(|c| format!("fdatasync {c}"))) {
            cheats.push(call);
        } else if let Some(class) = what.strip_prefix("call write ") {
            cheats.push(format!("drop {class}"));
        }
    }
    println!("\nSafety steps left out, one at a time. Each must lead to a finding.");
    for cheat in cheats {
        let setup = Setup { cheat: Some(cheat.clone()), gentle: true, hot: cheat.contains("pocket"), ..Default::default() };
        let known = KNOWN.iter().find(|(c, _)| *c == cheat);
        // Some take a rare order of events.
        let (all, took) = run(setup, if known.is_some() { seconds } else { seconds * 4 });
        for finding in all.findings.iter().filter(|f| f.contains("WITHOUT THE CHEAT")) {
            println!("    THE ENGINE FAILED BY ITSELF: {finding}");
            bad += 1;
        }
        let found = all.findings.iter().find(|f| !f.contains("WITHOUT THE CHEAT")).map(|f| f.split(" | ").next().unwrap().split_once(": ").unwrap().1.to_string());
        let (verdict, why) = match (&found, known) {
            (Some(found), _) => ("ok  ", found.chars().take(110).collect()),
            (None, Some((_, why))) => ("    ", why.to_string()),
            (None, None) => {
                bad += 1;
                ("FAIL", "the rig did not notice".into())
            }
        };
        println!("    {verdict} {cheat}: {why} ({} trials, {:.1} s)", all.get("trials"), took.as_secs_f64());
    }
    println!("\n{}", if bad == 0 { "The rig noticed everything.".into() } else { format!("THE RIG FAILED {bad} TIMES") });
    i32::from(bad > 0)
}
