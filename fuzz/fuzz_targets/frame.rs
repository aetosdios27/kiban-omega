#![no_main]
use kiban_omega::wal::frame::*;
libfuzzer_sys::fuzz_target!(|d: &[u8]| {
    if let Some((r, n)) = WalRecord::decode_from(d) {
        let mut out = Vec::new();
        r.encode_into(&mut out);
        let (again, m) = WalRecord::decode_from(&out).expect("own encoding must decode");
        assert_eq!(again, r);
        assert_eq!(m, out.len());
        assert!(n <= d.len());
    }
    let mut f = [0u8; FRAME_SIZE];
    let n = d.len().min(FRAME_SIZE);
    f[..n].copy_from_slice(&d[..n]);
    f[0..4].copy_from_slice(&0x4B57_414Cu32.to_le_bytes());
    let crc = compute_frame_crc(&f);
    f[44..48].copy_from_slice(&crc.to_le_bytes());
    let _ = decode_frame(&f);
});
