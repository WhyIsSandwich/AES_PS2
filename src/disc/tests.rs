use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use super::cdsector::{self, RAW};
use super::*;

/// A temp folder removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "aruanps2-disc-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn file(&self, name: &str, data: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, data).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn record(name: &[u8], lba: u32, size: u32, flags: u8) -> Vec<u8> {
    let mut len = 33 + name.len();
    if len % 2 == 1 {
        len += 1;
    }
    let mut r = vec![0u8; len];
    r[0] = len as u8;
    r[2..6].copy_from_slice(&lba.to_le_bytes());
    r[6..10].copy_from_slice(&lba.to_be_bytes());
    r[10..14].copy_from_slice(&size.to_le_bytes());
    r[14..18].copy_from_slice(&size.to_be_bytes());
    r[25] = flags;
    r[32] = name.len() as u8;
    r[33..33 + name.len()].copy_from_slice(name);
    r
}

const CNF: &[u8] = b"BOOT2 = cdrom0:\\SLUS_123.45;1\r\nVER = 1.01\r\nVMODE = NTSC\r\n";
const ROOT_LBA: u32 = 24;
const MOD_LBA: u32 = 26;

fn pattern(seed: u8, n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i as u8).wrapping_mul(13).wrapping_add(seed))
        .collect()
}

/// A small ISO 9660 volume: a two-sector root (records continue after
/// zero padding in the second sector), a sub-directory, SYSTEM.CNF and
/// a two-extent file.
fn build_iso(sectors: u32, udf: bool) -> Vec<u8> {
    let mut img = vec![0u8; sectors as usize * 2048];
    let put = |img: &mut Vec<u8>, lba: u32, data: &[u8]| {
        let o = lba as usize * 2048;
        img[o..o + data.len()].copy_from_slice(data);
    };
    let mut pvd = vec![0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[80..84].copy_from_slice(&sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&sectors.to_be_bytes());
    pvd[156..156 + 34].copy_from_slice(&record(&[0], ROOT_LBA, 4096, 2)[..34]);
    put(&mut img, 16, &pvd);
    put(&mut img, 17, b"\xFFCD001\x01");
    if udf {
        put(&mut img, 18, b"\x00BEA01\x01");
        put(&mut img, 19, b"\x00NSR02\x01");
        put(&mut img, 20, b"\x00TEA01\x01");
    }
    // Root, sector 1: ".", "..", BIG.DAT (two extents), MODULES, then
    // filler names up to the end of the sector.
    let mut root = Vec::new();
    root.extend(record(&[0], ROOT_LBA, 4096, 2));
    root.extend(record(&[1], ROOT_LBA, 4096, 2));
    root.extend(record(b"BIG.DAT;1", 40, 4096, 0x80));
    root.extend(record(b"BIG.DAT;1", 50, 100, 0));
    root.extend(record(b"MODULES", MOD_LBA, 2048, 2));
    let mut k = 0;
    loop {
        let r = record(format!("FILL{k:03}.BIN;1").as_bytes(), 33, 10, 0);
        if root.len() + r.len() > 2048 {
            break;
        }
        root.extend(r);
        k += 1;
    }
    root.resize(2048, 0);
    root.extend(record(b"SYSTEM.CNF;1", 30, CNF.len() as u32, 0));
    root.extend(record(b"SLUS_123.45;1", 31, 3000, 0));
    root.extend(record(b"README.;1", 33, 5, 0));
    put(&mut img, ROOT_LBA, &root);
    let mut m = Vec::new();
    m.extend(record(&[0], MOD_LBA, 2048, 2));
    m.extend(record(&[1], ROOT_LBA, 4096, 2));
    m.extend(record(b"X.IRX;1", 36, 700, 0));
    put(&mut img, MOD_LBA, &m);
    put(&mut img, 30, CNF);
    put(&mut img, 31, &pattern(1, 3000));
    put(&mut img, 33, b"hello");
    put(&mut img, 36, &pattern(2, 700));
    put(&mut img, 40, &pattern(3, 4096));
    put(&mut img, 50, &pattern(4, 100));
    img
}

fn check_fs(d: &mut Disc) {
    for p in [
        "cdrom0:\\SYSTEM.CNF;1",
        "\\SYSTEM.CNF;1",
        "/system.cnf",
        "SYSTEM.CNF",
    ] {
        let e = d.find(p).unwrap_or_else(|| panic!("{p}"));
        assert_eq!(
            (e.lba, e.size, e.is_dir),
            (30, CNF.len() as u64, false),
            "{p}"
        );
    }
    let cnf = d.system_cnf().unwrap();
    assert_eq!(cnf.boot2, "cdrom0:\\SLUS_123.45;1");
    assert_eq!((cnf.ver.as_str(), cnf.vmode.as_str()), ("1.01", "NTSC"));
    let boot = d.find(&cnf.boot2).unwrap();
    assert_eq!(boot.lba, 31);
    assert_eq!(d.read_file(&cnf.boot2).unwrap(), pattern(1, 3000));
    assert_eq!(d.read_file("/MODULES/X.IRX").unwrap(), pattern(2, 700));
    assert_eq!(
        d.read_file("cdrom0:\\modules\\x.irx;1").unwrap(),
        pattern(2, 700)
    );
    assert_eq!(d.read_file("\\README;1").unwrap(), b"hello");
    // Multi-extent: one entry, both extents, contents joined.
    let big = d.find("BIG.DAT").unwrap();
    assert_eq!(big.lba, 40);
    assert_eq!(big.size, 4196);
    assert_eq!(
        big.extents,
        vec![
            Extent {
                lba: 40,
                size: 4096
            },
            Extent { lba: 50, size: 100 }
        ]
    );
    let mut want = pattern(3, 4096);
    want.extend(pattern(4, 100));
    assert_eq!(d.read_file("BIG.DAT").unwrap(), want);
    // Listing: no "." / "..", records after the sector padding included.
    let root = d.list_dir("\\").unwrap();
    let names: Vec<&str> = root.iter().map(|e| e.name.as_str()).collect();
    assert!(
        names.contains(&"BIG.DAT") && names.contains(&"SYSTEM.CNF") && names.contains(&"README.")
    );
    assert_eq!(names.iter().filter(|n| **n == "BIG.DAT").count(), 1);
    assert!(root.iter().find(|e| e.name == "MODULES").unwrap().is_dir);
    assert_eq!(d.list_dir("/modules").unwrap().len(), 1);
    assert!(d.find("\\NOPE.BIN").is_none());
    assert!(d.find("\\SYSTEM.CNF\\X").is_none());
    assert!(d.read_file("\\MODULES").is_err());
    assert!(d.list_dir("\\SYSTEM.CNF").is_err());
    assert_eq!(d.find("").unwrap().lba, ROOT_LBA);
}

fn raw_image(iso: &[u8], mode: u8, stride: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (lba, s) in iso.chunks(2048).enumerate() {
        let data: [u8; 2048] = s.try_into().unwrap();
        let sec = if mode == 1 {
            cdsector::mode1(lba as u32, &data)
        } else {
            cdsector::mode2_form1(lba as u32, cdsector::SYNTH_SUBHEADER, &data)
        };
        out.extend_from_slice(&sec);
        out.resize(out.len() + stride - RAW, 0xAA);
    }
    out
}

#[test]
fn iso_2048_file_system() {
    let t = TempDir::new();
    let p = t.file("game.iso", &build_iso(64, false));
    let mut d = Disc::open(&p).unwrap();
    assert_eq!(d.sectors(), 64);
    assert!(!d.is_dvd());
    assert_eq!(d.layer_break(), None);
    check_fs(&mut d);
    let mut b = [0u8; 2048];
    assert!(d.read_sector(64, &mut b).is_err());
}

#[test]
fn udf_bridge_or_size_makes_a_dvd() {
    let t = TempDir::new();
    let mut d = Disc::open(&t.file("dvd.iso", &build_iso(64, true))).unwrap();
    assert!(d.is_dvd());
    check_fs(&mut d);
    let mut d = Disc::open(&t.file("cd.iso", &build_iso(64, false))).unwrap();
    assert!(!d.is_dvd());
    assert!(!d.has_udf());
}

#[test]
fn raw_2352_images_mode1_and_mode2() {
    let iso = build_iso(64, false);
    let t = TempDir::new();
    for (mode, name) in [(1u8, "m1.bin"), (2, "m2.iso")] {
        let raw = raw_image(&iso, mode, RAW);
        let mut d = Disc::open(&t.file(name, &raw)).unwrap();
        assert_eq!(d.sectors(), 64);
        assert!(!d.is_dvd());
        check_fs(&mut d);
        let mut full = vec![0u8; RAW];
        d.read_raw(31, 2352, &mut full).unwrap();
        assert_eq!(&full[..], &raw[31 * RAW..32 * RAW]);
        let mut b = vec![0u8; 2340];
        d.read_raw(31, 2340, &mut b).unwrap();
        assert_eq!(&b[..], &raw[31 * RAW + 12..32 * RAW]);
    }
}

#[test]
fn read_raw_synthesizes_cd_sectors_for_2048_images() {
    let iso = build_iso(64, false);
    let t = TempDir::new();
    let mut d = Disc::open(&t.file("g.iso", &iso)).unwrap();
    let mut full = vec![0u8; RAW];
    d.read_raw(31, 2352, &mut full).unwrap();
    let want = cdsector::mode2_form1(
        31,
        cdsector::SYNTH_SUBHEADER,
        iso[31 * 2048..32 * 2048].try_into().unwrap(),
    );
    assert_eq!(&full[..], &want[..]);
    assert_eq!(&full[12..16], &[0x00, 0x02, 0x31, 2]);
    let mut b = vec![0u8; 2328];
    d.read_raw(31, 2328, &mut b).unwrap();
    assert_eq!(&b[..2048], &iso[31 * 2048..32 * 2048]);
    let mut b = vec![0u8; 2048];
    d.read_raw(31, 2048, &mut b).unwrap();
    assert_eq!(&b[..], &iso[31 * 2048..32 * 2048]);
    assert!(d.read_raw(31, 2000, &mut vec![0u8; 2352]).is_err());
    assert!(d.read_raw(31, 2352, &mut vec![0u8; 100]).is_err());
    assert!(d.read_raw(64, 2352, &mut vec![0u8; 2352]).is_err());
}

#[test]
fn cue_bin_in_every_mode() {
    let iso = build_iso(64, false);
    let t = TempDir::new();
    let raw = raw_image(&iso, 2, RAW);
    let m2_2336: Vec<u8> = raw.chunks(RAW).flat_map(|s| s[16..].to_vec()).collect();
    let cases: [(&str, &str, Vec<u8>); 4] = [
        ("a", "MODE2/2352", raw.clone()),
        ("b", "MODE1/2352", raw_image(&iso, 1, RAW)),
        ("c", "MODE1/2048", iso.clone()),
        ("d", "MODE2/2336", m2_2336),
    ];
    for (stem, kind, data) in cases {
        t.file(&format!("{stem} (USA).BIN"), &data);
        let cue = format!(
            "FILE \"{stem} (usa).bin\" BINARY\r\n  TRACK 01 {kind}\r\n    INDEX 01 00:00:00\r\n"
        );
        let mut d = Disc::open(&t.file(&format!("{stem}.cue"), cue.as_bytes())).unwrap();
        assert_eq!(d.sectors(), 64, "{kind}");
        assert!(!d.is_dvd(), "{kind}");
        check_fs(&mut d);
        if kind == "MODE2/2336" {
            let mut full = vec![0u8; RAW];
            d.read_raw(31, 2352, &mut full).unwrap();
            assert_eq!(&full[..], &raw[31 * RAW..32 * RAW]);
        }
    }
    // A CUE pointing at a missing file.
    let bad = t.file(
        "x.cue",
        b"FILE \"gone.bin\" BINARY\nTRACK 01 MODE2/2352\nINDEX 01 00:00:00\n",
    );
    assert!(Disc::open(&bad).is_err());
}

#[test]
fn cue_audio_track_refuses_user_reads() {
    let iso = build_iso(64, false);
    let t = TempDir::new();
    let mut data = raw_image(&iso, 2, RAW);
    data.extend(vec![0x11u8; RAW * 10]);
    t.file("g.bin", &data);
    let cue = "FILE g.bin BINARY\nTRACK 01 MODE2/2352\nINDEX 01 00:00:00\nTRACK 02 AUDIO\nINDEX 01 00:00:64\n";
    let mut d = Disc::open(&t.file("g.cue", cue.as_bytes())).unwrap();
    assert_eq!(d.sectors(), 74);
    assert_eq!(
        d.tracks().collect::<Vec<_>>(),
        vec![(1, 0, false), (2, 64, true)]
    );
    let mut b = [0u8; 2048];
    assert!(d.read_sector(70, &mut b).is_err());
    let mut full = vec![0u8; RAW];
    d.read_raw(70, 2352, &mut full).unwrap();
    assert!(full.iter().all(|&x| x == 0x11));
    check_fs(&mut d);
}

#[test]
fn mds_mdf_cd_with_subchannel_and_folder_open() {
    let iso = build_iso(64, false);
    let t = TempDir::new();
    let sub = TempDir(t.0.join("Game"));
    std::fs::create_dir_all(&sub.0).unwrap();
    sub.file("CRASH.mdf", &raw_image(&iso, 2, RAW + 96));
    sub.file(
        "CRASH.mds",
        &image::tests::build_mds(false, 2448, 8, 64, "*.mdf", None),
    );
    sub.file(".DS_Store", b"junk");
    // The folder: the MDS wins over the MDF.
    let mut d = Disc::open(&sub.0).unwrap();
    assert!(d.path().ends_with("CRASH.mds"));
    assert!(!d.is_dvd());
    assert_eq!(d.sectors(), 64);
    check_fs(&mut d);
    // Opening the MDF finds its descriptor.
    let mut d = Disc::open(&sub.0.join("CRASH.mdf")).unwrap();
    check_fs(&mut d);
}

#[test]
fn mds_dvd_with_renamed_iso() {
    let t = TempDir::new();
    t.file("Final Game.ISO", &build_iso(64, true));
    // The descriptor names a file that was renamed since.
    let mds = image::tests::build_mds(true, 2048, 0, 64, "ORIGINAL_NAME.ISO", None);
    let mut d = Disc::open(&t.file("Final Game.MDS", &mds)).unwrap();
    assert!(d.is_dvd());
    assert_eq!(d.layer_break(), None);
    check_fs(&mut d);
}

#[test]
fn layer_break_from_the_second_volume_descriptor() {
    let total = 200u32;
    let lb = 100u32;
    let mut img = build_iso(total, true);
    // The first volume claims 120 sectors; layer 1's descriptor sits at
    // lb + 16 and covers the rest of the disc.
    img[16 * 2048 + 80..16 * 2048 + 84].copy_from_slice(&120u32.to_le_bytes());
    let o = (lb + 16) as usize * 2048;
    img[o] = 1;
    img[o + 1..o + 6].copy_from_slice(b"CD001");
    img[o + 6] = 1;
    img[o + 80..o + 84].copy_from_slice(&(total - lb).to_le_bytes());
    // A decoy descriptor whose size does not reach the end.
    let o2 = 140 * 2048;
    let pvd1 = img[o..o + 2048].to_vec();
    img[o2..o2 + 2048].copy_from_slice(&pvd1);
    let t = TempDir::new();
    let mut d = Disc::open(&t.file("dl.iso", &img)).unwrap();
    assert_eq!(d.layer_break(), None, "too small to be dual layer");
    assert_eq!(d.find_layer_break(), Some(lb));
    // Without the layer-1 descriptor: nothing.
    img[o] = 0;
    let mut d = Disc::open(&t.file("sl.iso", &img)).unwrap();
    assert_eq!(d.find_layer_break(), None);
}

#[test]
fn folder_picks_the_first_disc_and_unknown_types_fail() {
    let t = TempDir::new();
    t.file("G (Disc 2).iso", &build_iso(64, true));
    t.file("G (Disc 1).iso", &build_iso(64, false));
    let d = Disc::open(&t.0).unwrap();
    assert!(d.path().ends_with("G (Disc 1).iso"));
    assert!(Disc::open(&t.file("x.txt", b"x")).is_err());
    let empty = TempDir::new();
    assert!(Disc::open(&empty.0).is_err());
    assert!(Disc::open(&t.file("e.iso", b"")).is_err());
}

/// Real game, read-only in place: `PS2_GAME` = an image or folder.
#[test]
#[ignore]
fn real_game_system_cnf() {
    let Ok(game) = std::env::var("PS2_GAME") else {
        eprintln!("PS2_GAME not set");
        return;
    };
    let mut d = Disc::open(Path::new(&game)).unwrap();
    let cnf = d.system_cnf().unwrap();
    eprintln!(
        "{}: {} sectors, {}, layer break {:?}, BOOT2 {} VER {} VMODE {}",
        d.path().display(),
        d.sectors(),
        if d.is_dvd() { "DVD" } else { "CD" },
        d.layer_break(),
        cnf.boot2,
        cnf.ver,
        cnf.vmode
    );
    let elf = d.read_file(&cnf.boot2).unwrap();
    assert_eq!(&elf[..4], b"\x7FELF");
    // Raw sectors on the image: the synthesized EDC / parity must match
    // what the mastering wrote.
    let raw_track = d.tracks.iter().any(|t| t.layout == Layout::Raw2352);
    if raw_track {
        let mut full = vec![0u8; RAW];
        let mut compared = 0;
        for lba in [16u32, 17, 1000, d.sectors() / 2] {
            d.read_raw(lba, 2352, &mut full).unwrap();
            if full[15] != 2 || full[18] & 0x20 != 0 {
                continue;
            }
            let sub: [u8; 4] = full[16..20].try_into().unwrap();
            let data: [u8; 2048] = full[24..2072].try_into().unwrap();
            let synth = cdsector::mode2_form1(lba, sub, &data);
            assert_eq!(&synth[..], &full[..], "sector {lba}");
            compared += 1;
        }
        assert!(compared > 0, "no mode 2 form 1 sector to compare");
        eprintln!("EDC / parity of {compared} raw sectors match");
    }
}
