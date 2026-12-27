//! Memories of several projects in one agent.

use std::sync::Arc;

use kiban_omega::cognitive::{Bitemporal, HybridWeights, TimeTravel};
use kiban_omega::db::{KibanOmega, KibanOmegaOptions};
use kiban_omega::manifold::MemoryId;
use kiban_omega::sim::SimBackend;

const DIM: usize = 16;

type Db = KibanOmega<SimBackend>;

fn disk() -> Arc<SimBackend> {
    Arc::new(SimBackend::new(2))
}

fn open(disk: &Arc<SimBackend>) -> Db {
    let opts = KibanOmegaOptions { num_lanes: 2, arena_capacity: 256 * 1024, ..Default::default() };
    KibanOmega::open_with_backend(disk.clone(), opts).unwrap()
}

/// Every project has the same ten texts and embeddings. Only the people differ.
fn embedding(i: usize) -> Vec<f32> {
    (0..DIM).map(|d| if d == i % 10 { 1.0 } else { 0.01 * d as f32 }).collect()
}

fn put(db: &Db, scope: &str, who: &str, i: usize) -> MemoryId {
    let text = format!("The launch checklist, item {}", i % 10);
    let at = Bitemporal::point(1.0);
    db.put_memory_scoped(1, scope, &text, &embedding(i), &[who], 0.0, 1.0, 1.0, None, at).unwrap().0
}

fn ask(db: &Db, question: &str, tt: TimeTravel) -> Vec<MemoryId> {
    let hits = db.search_cognitive_time_travel(1, question, &embedding(3), 2.0, 30, HybridWeights::default(), tt);
    hits.iter().map(|hit| hit.memory_id).collect()
}

const PEOPLE: [(&str, &str); 3] = [("atlas", "Alice"), ("Borealis", "Boris"), ("cygnus", "Clara")];

fn fill(db: &Db, scoped: bool) -> Vec<MemoryId> {
    (0..30).map(|i| put(db, if scoped { PEOPLE[i / 10].0 } else { "" }, PEOPLE[i / 10].1, i)).collect()
}

/// The project that a question about the third item ranks first, by who is in it.
fn first(db: &Db, ids: &[MemoryId], who: &str) -> usize {
    let best = ask(db, &format!("What is item 3 of the launch checklist of {who}?"), TimeTravel::default())[0];
    let at = ids.iter().position(|id| *id == best).unwrap();
    assert_eq!(at % 10, 3);
    at / 10
}

#[test]
fn a_question_about_someone_prefers_their_project_and_hides_nothing() {
    let disk = disk();
    let mut db = open(&disk);
    let mut ids = fill(&db, true);
    // Someone who is only in one memory of the project, and not in the one that is asked for.
    ids.push(put(&db, " Cygnus ", "Dmitri", 7));
    for reopened in [false, true] {
        for (project, (_, who)) in PEOPLE.iter().enumerate() {
            assert_eq!(first(&db, &ids, who), project, "reopened: {reopened}");
        }
        assert_eq!(first(&db, &ids, "Dmitri"), 2, "reopened: {reopened}");
        let all = ask(&db, "What is item 3 of the launch checklist of Dmitri?", TimeTravel::default());
        assert!([3, 13, 23].iter().all(|i| all.contains(&ids[*i])));
        db.sync_all().unwrap();
        drop(db);
        db = open(&Arc::new(disk.crash_and_reboot(1)));
    }
}

#[test]
fn a_scope_survives_another_embedding_and_ends_with_the_memory() {
    let disk = disk();
    let db = open(&disk);
    let mut ids = fill(&db, true);
    ids.push(put(&db, "cygnus", "Dmitri", 7));
    let new: Vec<_> = (0..ids.len()).map(embedding).collect();
    let set: Vec<_> = ids.iter().zip(&new).map(|(id, e)| (*id, &e[..])).collect();
    assert_eq!(db.set_embeddings(1, &set[..30]).unwrap(), 30);
    assert_eq!(first(&db, &ids, "Dmitri"), 2);
    db.sync_all().unwrap();
    drop(db);

    let db = open(&disk);
    assert_eq!(first(&db, &ids, "Dmitri"), 2);
    db.delete_memory(1, ids[30]).unwrap().unwrap();
    db.delete_memory(1, ids[23]).unwrap().unwrap();
    let left = ask(&db, "What is item 3 of the launch checklist of Dmitri?", TimeTravel::default());
    assert!(!left.contains(&ids[23]) && !left.contains(&ids[30]));
    assert_eq!(first(&db, &ids, "Dmitri"), 0, "nobody knows them any more, so the first of two equals");
}

/// What came later must not change the answer about the past, and words alone are not enough.
#[test]
fn searches_of_the_past_or_by_words_alone_take_no_notice_of_scopes() {
    let past = TimeTravel { as_of_tx: Some(1.5), ..Default::default() };
    let question = "What is item 3 of the launch checklist of Dmitri?";
    let found = [false, true].map(|scoped| {
        let db = open(&disk());
        fill(&db, scoped);
        put(&db, if scoped { "cygnus" } else { "" }, "Dmitri", 7);
        [(past, &embedding(3)[..]), (TimeTravel::default(), &[])].map(|(tt, vector)| {
            let hits = db.search_cognitive_time_travel(1, question, vector, 2.0, 31, HybridWeights::default(), tt);
            assert!(hits.len() > 20);
            hits.iter().map(|hit| (hit.memory_id, hit.score)).collect::<Vec<_>>()
        })
    });
    assert_eq!(found[0], found[1]);
}

#[test]
fn a_scope_that_is_too_long_writes_nothing() {
    let disk = disk();
    let db = open(&disk);
    let (long, at) = ("x".repeat(1 << 16), Bitemporal::point(1.0));
    assert!(db.put_memory_scoped(1, &long, "text", &[], &[], 0.0, 1.0, 1.0, None, at).is_err());
    assert!(db.recent_for_agent(1, 10).is_empty());
    let id = db.put_memory_scoped(1, &long[1..], "text", &[], &[], 0.0, 1.0, 1.0, None, at).unwrap().0;
    db.sync_all().unwrap();
    drop(db);
    assert_eq!(ask(&open(&disk), "text", TimeTravel::default()), [id]);
}
