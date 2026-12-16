//! Run with IPU_TEST_DIR containing ipu_synth.m2v and ipu_synth.raw:
//! ffmpeg -f lavfi -i testsrc2=size=32x16:rate=25 -frames:v 1 -c:v mpeg2video -q:v 3 -f mpeg2video ipu_synth.m2v
//! ffmpeg -i ipu_synth.m2v -f rawvideo -pix_fmt rgba ipu_synth.raw
use aruanps2::ipu::Ipu;

#[test]
#[ignore = "requires generated H.262 test pattern"]
fn two_intra_blocks_against_reference_pixels() {
    let dir = std::path::PathBuf::from(std::env::var_os("IPU_TEST_DIR").unwrap());
    let stream = std::fs::read(dir.join("ipu_synth.m2v")).unwrap();
    let expected = std::fs::read(dir.join("ipu_synth.raw")).unwrap();
    let start = stream.windows(4).position(|w| w == [0, 0, 1, 1]).unwrap() + 4;
    let mut data = stream[start..].to_vec();
    data.extend([0, 0, 1, 0xb7]);
    data.extend([0; 32]);
    let mut ipu = Ipu::new();
    // Default MPEG intra matrix in stream order (H.262).
    let matrix: [u8; 64] = [
        8, 16, 16, 19, 16, 19, 22, 22, 22, 22, 22, 22, 26, 24, 26, 27, 27, 27, 26, 26, 26, 26, 27,
        27, 27, 29, 29, 29, 34, 34, 34, 29, 29, 29, 27, 27, 29, 29, 32, 32, 34, 34, 37, 38, 37, 35,
        35, 34, 35, 38, 38, 40, 40, 40, 48, 48, 46, 46, 56, 56, 58, 69, 69, 83,
    ];
    ipu.write(0, 0x50000000);
    for q in matrix.chunks_exact(16) {
        ipu.feed(u128::from_le_bytes(q.try_into().unwrap()));
    }
    ipu.write(0, 0x10030007);
    let mut result = Vec::new();
    for q in data.chunks_exact(16) {
        ipu.feed(u128::from_le_bytes(q.try_into().unwrap()));
        while let (Some(p), _) = ipu.pop() {
            result.extend(p.to_le_bytes());
        }
    }
    assert_eq!(ipu.read(1) & 0x8000c000, 0x8000);
    assert_eq!(result.len(), 2048);
    let mut diff = 0;
    for i in 0..512 {
        let xy = i / 256 * 16 + i % 16 + (i % 256) / 16 * 32;
        for c in 0..3 {
            diff += expected[xy * 4 + c].abs_diff(result[i * 4 + c]) as usize;
        }
    }
    let mean = diff as f32 / 1536.;
    println!("Mean RGB channel difference {mean}");
    assert!(mean < 4.);
}
