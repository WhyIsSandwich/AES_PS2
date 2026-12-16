//! Optional media probe. Runs no guest code and writes no console settings.
use aruanps2::{Ps2, bios::BiosFiles, cdvd::*};
use std::path::PathBuf;

#[test]
#[ignore = "set PS2_BIOS to a temporary copy and PS2_IMAGES to a path list"]
fn firmware_mounts_imports() {
    let bios = PathBuf::from(std::env::var_os("PS2_BIOS").unwrap());
    let images = std::env::var_os("PS2_IMAGES").unwrap();
    let mut count = 0;
    for path in std::env::split_paths(&images) {
        let files = BiosFiles::load(&bios).unwrap();
        let name = files.info.romver.clone();
        let descriptor = [
            name[..2].parse::<u8>().unwrap(),
            name[2..4].parse::<u8>().unwrap(),
            name.as_bytes()[4],
            name.as_bytes()[5],
        ];
        let mut p = Ps2::load_with_bios(Some(&path), files).unwrap();
        let disc = p.disc.as_mut().unwrap();
        let cnf = disc.system_cnf().unwrap();
        let cd = &mut p.bus.cdvd;
        let kind = cd.read8(R_TYPE, 0);
        assert!(matches!(kind, DISC_PS2_DVD | DISC_PS2_CD | DISC_PS2_CDDA));
        for v in descriptor {
            cd.write8(R_SSTAT, v, 0, None);
        }
        cd.write8(R_SCMD, S_BOOT_CERTIFY, 0, None);
        assert_eq!(cd.read8(R_SRESULT, IOP_HZ), 1);
        println!("{name} {:02X} {} {}", kind, cnf.boot2, cnf.vmode);
        count += 1;
    }
    assert!(count > 0);
}
