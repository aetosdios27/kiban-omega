//! An agent's memory: facts that change, search, and asking what it knew before.
//! The vectors would come from an embedding model of your choice.
use kiban_omega::cognitive::{HybridWeights, TimeTravel};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::wal::CausalTokenVec;

fn main() -> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!("kiban-agent-{}", std::process::id()));
    let db = KibanOmega::open(&dir, KibanOmegaOptions::default())?;
    let agent = 42;
    let (jan, jun, now) = (1_767_225_600.0, 1_780_272_000.0, 1_782_864_000.0);
    let v = [0.1, 0.9, 0.2, 0.4];

    // agent, text, vector, entities, decay per second, importance, time, what the fact is about
    let about = Some("home city");
    db.put_memory_cognitive(agent, "Ana lives in Lisbon", &v, &["Ana", "Lisbon"], 1e-9, 1.0, jan, about)?;
    let (_, token) = db.put_memory_cognitive(agent, "Ana moved to Oslo", &v, &["Ana", "Oslo"], 1e-9, 1.0, jun, about)?;

    let text = |id| String::from_utf8(db.get_id(id).unwrap().unwrap()).unwrap();
    let hits = db.search_cognitive(agent, "where does Ana live?", &v, now, 5, HybridWeights::default());
    assert_eq!(text(hits[0].memory_id), "Ana moved to Oslo");
    assert!(hits[1].superseded); // Lisbon is still there, marked as out of date

    let march = TimeTravel { as_of_valid: Some(jan + 60.0 * 86_400.0), ..Default::default() };
    let hits = db.search_cognitive_time_travel(agent, "where does Ana live?", &v, now, 5, HybridWeights::default(), march);
    assert_eq!(text(hits[0].memory_id), "Ana lives in Lisbon");

    // Say nothing before what it is based on is on disk.
    let mut causes = CausalTokenVec::default();
    causes.record_token(token);
    db.output_gate(&causes, || println!("Got it, Oslo."));

    drop(db);
    std::fs::remove_dir_all(dir)
}
