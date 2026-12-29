//! No memory goes back to the allocator with a registered secret, or a part of one, in it, and none
//! keeps one that was dropped.
//!
//! The allocator here looks at every block before it frees it, and knows those in use. Run it optimized too, since the
//! mistakes it is for are dead stores that only an optimizer removes:
//! `cargo test --profile ci-release --test secret_wipe`.

use kiban_omega::security::{
    KnownSecret, SecretRegistry, contains_secret_with_known, scrub_text_with_known,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
};

/// All the parts have bytes that nothing else in this program has next to each other. Each of the
/// quotes, slashes and line breaks makes the JSON-escaped form longer than the secret.
const RAW: &str = "ZqXj\"/\"/\n\n\"/\"/\"/\"/\"/\"/\"/\"/JxQz";
const OTHER: &str = "WvKq7Yp3Xz9QjZk5";
/// The start of `RAW` in Base64, which has no form in common with it.
const BASE64: &[u8] = b"WnFYaiIv";
const PARTS: [&[u8]; 8] = [
    b"ZqXj", b"JxQz", b"WvKq", b"7Yp3", b"Xz9Q", b"jZk5", b"\"/\"/\"/\"/\"/", BASE64,
];

fn parts_in(bytes: &[u8]) -> impl Iterator<Item = usize> {
    let has = |part: &[u8]| bytes.windows(part.len()).any(|bytes| bytes == part);
    (0..PARTS.len()).filter(move |&i| has(PARTS[i]))
}

struct Watching;

static WATCH: AtomicBool = AtomicBool::new(false);
static FREED: AtomicUsize = AtomicUsize::new(0);
static LEAKS: AtomicUsize = AtomicUsize::new(0);
/// One bit for each of `PARTS` that was found.
static WHICH: AtomicUsize = AtomicUsize::new(0);
/// Address and size of the blocks in use that were allocated while watching.
static IN_USE: [(AtomicUsize, AtomicUsize); 1024] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 1024];

// SAFETY: passes everything on to `System`. `realloc` is the default one, which allocates, copies
// and frees with the functions here.
unsafe impl GlobalAlloc for Watching {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // Zeroed, so that `dealloc` never reads memory that was not written.
        // SAFETY: the caller keeps to the same rules.
        let block = unsafe { System.alloc_zeroed(layout) };
        if WATCH.load(SeqCst) {
            let free = |slot: &&(AtomicUsize, AtomicUsize)| {
                slot.0.compare_exchange(0, block.expose_provenance(), SeqCst, SeqCst).is_ok()
            };
            match IN_USE.iter().find(free) {
                Some(slot) => slot.1.store(layout.size(), SeqCst),
                None => std::process::abort(),
            }
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if WATCH.load(SeqCst) {
            // SAFETY: the block is still allocated, and `alloc` initialized all of it.
            let bytes = unsafe { std::slice::from_raw_parts(block, layout.size()) };
            FREED.fetch_add(1, SeqCst);
            for i in parts_in(bytes) {
                LEAKS.fetch_add(1, SeqCst);
                WHICH.fetch_or(1 << i, SeqCst);
            }
        }
        if let Some(slot) = IN_USE.iter().find(|slot| slot.0.load(SeqCst) == block.addr()) {
            slot.1.store(0, SeqCst);
            slot.0.store(0, SeqCst);
        }
        // SAFETY: the caller keeps to the same rules.
        unsafe { System.dealloc(block, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Watching = Watching;

/// Runs `f` and returns how many freed blocks had a part of a secret, and which parts.
fn leaks(f: impl FnOnce()) -> (usize, usize) {
    LEAKS.store(0, SeqCst);
    WHICH.store(0, SeqCst);
    let before = FREED.load(SeqCst);
    WATCH.store(true, SeqCst);
    f();
    WATCH.store(false, SeqCst);
    assert!(FREED.load(SeqCst) > before, "nothing was freed");
    (LEAKS.load(SeqCst), WHICH.load(SeqCst))
}

/// How many blocks in use, of those that were allocated while watching, have a part of a secret. No
/// other thread may use any memory meanwhile.
fn kept() -> usize {
    let has_parts = |slot: &&(AtomicUsize, AtomicUsize)| {
        let (block, size) = (slot.0.load(SeqCst), slot.1.load(SeqCst));
        // SAFETY: the block is in use, `alloc` initialized all of it, and nobody writes to it now.
        size > 0
            && parts_in(unsafe {
                std::slice::from_raw_parts(std::ptr::with_exposed_provenance(block), size)
            })
            .next()
            .is_some()
    };
    IN_USE.iter().filter(has_parts).count()
}

fn secrets() -> Vec<KnownSecret> {
    // `KnownSecret::new` gets vectors of its own, and has to wipe them.
    [RAW, OTHER].map(|raw| KnownSecret::new("k", raw.as_bytes())).into()
}

// One test, because the allocator watches all threads.
#[test]
fn freed_memory_has_no_parts_of_secrets() {
    assert_ne!(leaks(|| drop(OTHER.to_owned())), (0, 0), "this does not notice anything");

    assert_eq!(leaks(|| drop(secrets())), (0, 0), "making and dropping secrets");
    assert_eq!(
        leaks(|| drop(KnownSecret::new("k", [OTHER.as_bytes(), &[0xFF]].concat()))),
        (0, 0),
        "a secret that is not UTF-8"
    );
    assert_eq!(leaks(|| drop(secrets().clone())), (0, 0), "clones");
    assert_eq!(leaks(|| drop(SecretRegistry::new(secrets()))), (0, 0), "a registry");

    let slices = || {
        let mut known = secrets();
        assert!(!contains_secret_with_known("nothing in here", &known));
        known.push(KnownSecret::new("k", "something else"));
        assert!(!contains_secret_with_known("nothing in here", &known));
        known.remove(0);
        assert!(!contains_secret_with_known("nothing in here", &known));
    };
    assert_eq!(leaks(slices), (0, 0), "lists for slices");

    // Threads that scanned with a secret do not keep any of it, though they are still there and do
    // nothing after it was dropped. One of them has it from the other, and did not make it.
    let other_threads = || {
        let mut known = secrets();
        std::thread::scope(|scope| {
            let (scanned, has_scanned) = mpsc::channel();
            let shared = std::sync::Arc::new(std::mem::take(&mut known));
            let threads: Vec<_> = (0..2)
                .map(|_| {
                    let (known, scanned) = (shared.clone(), scanned.clone());
                    let (end, ended) = mpsc::channel::<()>();
                    scope.spawn(move || {
                        assert!(!contains_secret_with_known("nothing in here", &known));
                        assert!(!scrub_text_with_known("nothing in here", &known).had_secrets());
                        drop(known);
                        scanned.send(()).unwrap();
                        ended.recv().unwrap();
                    });
                    has_scanned.recv().unwrap();
                    end
                })
                .collect();
            let mut known = std::sync::Arc::into_inner(shared).unwrap();
            let secrets_only = {
                let before = kept();
                let same = secrets();
                let more = kept() - before;
                drop(same);
                more
            };
            assert!(kept() > secrets_only, "this does not notice the list");
            drop(known.pop());
            // What is left are the forms of the first, and not the list with parts of both.
            assert!((1..secrets_only).contains(&kept()));
            drop(known);
            assert_eq!(kept(), 0, "blocks in use have parts of a dropped secret");
            threads.iter().for_each(|end| end.send(()).unwrap());
        });
    };
    assert_eq!(leaks(other_threads), (0, 0), "lists that other threads used");

    // Every rewrite but the last leaves secrets that a later one finds. The markers are longer than
    // what they replace, so that a buffer that is not large enough from the start has to grow.
    let text = format!(
        "A_KEY=1\nB_KEY=2\nC_KEY=3\n{} a_{OTHER}_b {RAW} -----BEGIN PRIVATE KEY-----{}",
        "ghp_12345678 ".repeat(20),
        " hf_12345678".repeat(20),
    );
    let registry = SecretRegistry::new(secrets());
    let known = secrets();
    let expected = scrub_text_with_known(&text, &known);
    assert!(expected.findings.len() > 24 && !expected.text.contains("WvKq"));
    let scrub = || {
        assert_eq!(registry.scrub_text(&text), expected);
        assert_eq!(scrub_text_with_known(&text, &known), expected);
    };
    assert_eq!(leaks(scrub), (0, 0), "scrubbing");
}
