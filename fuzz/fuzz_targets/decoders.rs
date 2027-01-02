#![no_main]
use kiban_omega::*;
use std::sync::LazyLock;
fn docs() -> [&'static [u8]; 3] { [b"the agent deployed the service to production", b"user prefers dark mode and short replies", b"remember: the database password rotates weekly"] }
static LANG: LazyLock<compress::LangCodec> = LazyLock::new(|| compress::LangCodec::train(docs()));
static ADAPT: LazyLock<compress::AdaptiveBlockCodec> = LazyLock::new(|| compress::AdaptiveBlockCodec::new(compress::LangCodec::train(docs())));
libfuzzer_sys::fuzz_target!(|d: &[u8]| {
    let Some((&which, d)) = d.split_first() else { return };
    match which % 9 {
        0 => { if let Ok(r) = branch::BranchRecord::decode(d) { std::hint::black_box(&r); } }
        1 => { let _ = cognitive::CognitiveRecord::decode(d); }
        2 => { let _ = compress::lang_codec::lz_decode(d); }
        3 => { let _ = LANG.decode(d); }
        4 => { let _ = ADAPT.decode(d); }
        5 => { let _ = retrieval::kernel_feedback::FeedbackReceipt::from_bytes(d); }
        6 => { let _ = wal::cold_segments::ColdManifest::decode(d); }
        7 => { if let Some((t, n)) = transport::TransportIndex::decode_from(d) { assert!(n <= d.len()); std::hint::black_box(&t); } }
        _ => { let _ = wal::checkpoint::LaneCheckpointMeta::decode_exact(d); }
    }
});
