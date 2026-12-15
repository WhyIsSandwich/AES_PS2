//! CD sector framing (ECMA-130): sync pattern, MSF header, the EDC
//! (CRC-32 over the sector, polynomial x^32+x^31+x^16+x^15+x^4+x^3+x+1)
//! and the RSPC P / Q parity (Reed-Solomon product code over GF(2^8)
//! with the primitive polynomial x^8+x^4+x^3+x^2+1).
//!
//! Used to synthesize full 2352-byte sectors for images that only store
//! the 2048 bytes of user data, so the CDVD drive's raw read modes can be
//! served from any image.

/// Bytes of a full CD sector.
pub const RAW: usize = 2352;

/// Sectors of the 2-second lead-in pregap: LBA 0 is MSF 00:02:00.
pub const MSF_OFFSET: u32 = 150;

/// The 12-byte sync pattern every data sector starts with.
pub const SYNC: [u8; 12] = [
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00,
];

/// Assumption: the subheader written into sectors synthesized from a
/// 2048-byte image. The image does not keep the original subheader, so
/// every sector gets file 0, channel 0, submode "data" (0x08), coding 0.
/// The end-of-record / end-of-file bits a mastered disc sets on the last
/// sector of a file are therefore never set.
pub const SYNTH_SUBHEADER: [u8; 4] = [0x00, 0x00, 0x08, 0x00];

const EDC_POLY_REVERSED: u32 = 0xD801_8001;

const fn edc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = i as u32;
        let mut k = 0;
        while k < 8 {
            v = if v & 1 != 0 {
                (v >> 1) ^ EDC_POLY_REVERSED
            } else {
                v >> 1
            };
            k += 1;
        }
        t[i] = v;
        i += 1;
    }
    t
}

static EDC_TABLE: [u32; 256] = edc_table();

/// Multiplication by alpha (x) in GF(2^8), primitive polynomial 0x11D.
const fn gf_mul2_table() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let v = (i << 1) ^ if i & 0x80 != 0 { 0x11D } else { 0 };
        t[i] = v as u8;
        i += 1;
    }
    t
}

static GF_MUL2: [u8; 256] = gf_mul2_table();

/// Inverse of `v -> v ^ 2v` (= multiplication by alpha + 1).
const fn gf_div3_table() -> [u8; 256] {
    let mul2 = gf_mul2_table();
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i ^ mul2[i] as usize] = i as u8;
        i += 1;
    }
    t
}

static GF_DIV3: [u8; 256] = gf_div3_table();

/// EDC over `data` (CRC-32, reflected, initial value 0, no final xor).
pub fn edc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc = (crc >> 8) ^ EDC_TABLE[((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

fn to_bcd(v: u32) -> u8 {
    (((v / 10) << 4) | (v % 10)) as u8
}

/// BCD minute / second / frame of a logical block address.
pub fn msf(lba: u32) -> [u8; 3] {
    let a = lba + MSF_OFFSET;
    [to_bcd(a / (75 * 60)), to_bcd((a / 75) % 60), to_bcd(a % 75)]
}

/// One RSPC parity pass over the 2064 / 2236 bytes that start at the
/// sector header (byte 12). `major` counts the parity symbols per plane,
/// `minor` the symbols each one covers.
fn rspc(sec: &mut [u8; RAW], majors: usize, minors: usize, mult: usize, inc: usize, dest: usize) {
    let size = majors * minors;
    for major in 0..majors {
        let mut index = (major >> 1) * mult + (major & 1);
        let mut a = 0u8;
        let mut b = 0u8;
        for _ in 0..minors {
            let t = sec[12 + index];
            index += inc;
            if index >= size {
                index -= size;
            }
            a ^= t;
            b ^= t;
            a = GF_MUL2[a as usize];
        }
        a = GF_DIV3[(GF_MUL2[a as usize] ^ b) as usize];
        sec[dest + major] = a;
        sec[dest + major + majors] = a ^ b;
    }
}

/// P then Q parity (P over 0x00C..0x81C into 0x81C, Q over 0x00C..0x8C8
/// into 0x8C8).
fn ecc(sec: &mut [u8; RAW]) {
    rspc(sec, 86, 24, 2, 86, 0x81C);
    rspc(sec, 52, 43, 86, 88, 0x8C8);
}

/// A full mode 2 form 1 sector: sync, header, subheader (twice), user
/// data, EDC over subheader + data, P / Q parity computed with the
/// header treated as zero (mode 2 form 1 rule).
pub fn mode2_form1(lba: u32, subheader: [u8; 4], data: &[u8; 2048]) -> [u8; RAW] {
    let mut s = [0u8; RAW];
    s[..12].copy_from_slice(&SYNC);
    s[16..20].copy_from_slice(&subheader);
    s[20..24].copy_from_slice(&subheader);
    s[24..2072].copy_from_slice(data);
    let e = edc(&s[16..2072]);
    s[2072..2076].copy_from_slice(&e.to_le_bytes());
    ecc(&mut s);
    let m = msf(lba);
    s[12..15].copy_from_slice(&m);
    s[15] = 2;
    s
}

/// A full mode 1 sector: sync, header, user data, EDC over bytes
/// 0..2064, 8 zero bytes, P / Q parity including the header.
pub fn mode1(lba: u32, data: &[u8; 2048]) -> [u8; RAW] {
    let mut s = [0u8; RAW];
    s[..12].copy_from_slice(&SYNC);
    s[12..15].copy_from_slice(&msf(lba));
    s[15] = 1;
    s[16..2064].copy_from_slice(data);
    let e = edc(&s[..2064]);
    s[2064..2068].copy_from_slice(&e.to_le_bytes());
    ecc(&mut s);
    s
}

/// Sync + header for a stored 2336-byte mode 2 sector (images that keep
/// everything from the subheader on).
pub fn mode2_from_2336(lba: u32, stored: &[u8]) -> [u8; RAW] {
    let mut s = [0u8; RAW];
    s[..12].copy_from_slice(&SYNC);
    s[12..15].copy_from_slice(&msf(lba));
    s[15] = 2;
    let n = stored.len().min(RAW - 16);
    s[16..16 + n].copy_from_slice(&stored[..n]);
    s
}

/// Offset of the 2048 user-data bytes inside a full sector, from its
/// mode byte. `None` for mode 0 (empty) or garbage.
pub fn user_offset(sec: &[u8]) -> Option<usize> {
    match sec[15] {
        1 => Some(16),
        // Assumption: a mode 2 form 2 sector (submode bit 5) still hands
        // out the 2048 bytes after the subheader; the drive's 2048 mode
        // is only used on form 1 data.
        2 => Some(24),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msf_is_bcd_with_the_two_second_offset() {
        assert_eq!(msf(0), [0x00, 0x02, 0x00]);
        assert_eq!(msf(16), [0x00, 0x02, 0x16]);
        assert_eq!(msf(75 * 60 * 10 - 150 + 74), [0x10, 0x00, 0x74]);
    }

    #[test]
    fn edc_matches_the_crc_definition() {
        // Bitwise CRC over the same polynomial, one bit at a time.
        let data: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut crc = 0u32;
        for &b in &data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ EDC_POLY_REVERSED
                } else {
                    crc >> 1
                };
            }
        }
        assert_eq!(edc(&data), crc);
    }

    /// Every P and Q codeword (data symbols followed by its two parity
    /// symbols) must evaluate to zero against both check rows of the
    /// RSPC: sum(s_i) = 0 and sum(s_i * alpha^(n-1-i)) = 0.
    fn check_codewords(s: &[u8; RAW]) {
        let base = &s[12..];
        // P: 43 columns x 2 planes, 24 data symbols + 2 parity, stride 86.
        for col in 0..43 {
            for plane in 0..2 {
                let mut word = Vec::new();
                for row in 0..26 {
                    word.push(base[row * 86 + col * 2 + plane]);
                }
                assert_codeword(&word);
            }
        }
        // Q: 26 diagonals x 2 planes, 43 data symbols + 2 parity.
        for d in 0..26 {
            for plane in 0..2 {
                let mut word = Vec::new();
                for m in 0..43 {
                    let idx = ((d * 43 + m * 44) % 1118) * 2 + plane;
                    word.push(base[idx]);
                }
                word.push(base[2236 + d * 2 + plane]);
                word.push(base[2236 + 52 + d * 2 + plane]);
                assert_codeword(&word);
            }
        }
    }

    fn assert_codeword(w: &[u8]) {
        let mut s0 = 0u8;
        let mut s1 = 0u8;
        for &v in w {
            s0 ^= v;
            s1 = GF_MUL2[s1 as usize] ^ v;
        }
        assert_eq!(s0, 0, "parity row 0");
        assert_eq!(s1, 0, "parity row 1");
    }

    #[test]
    fn synthesized_sectors_carry_valid_parity() {
        let mut data = [0u8; 2048];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i * 31 + 5) as u8;
        }
        let s = mode1(1234, &data);
        check_codewords(&s);
        assert_eq!(&s[16..2064], &data[..]);
        let mut s2 = mode2_form1(1234, SYNTH_SUBHEADER, &data);
        assert_eq!(&s2[24..2072], &data[..]);
        assert_eq!(s2[15], 2);
        assert_eq!(&s2[..12], &SYNC);
        assert_eq!(
            u32::from_le_bytes(s2[2072..2076].try_into().unwrap()),
            edc(&s2[16..2072])
        );
        // Mode 2 form 1 parity is computed over a zero header.
        s2[12..16].fill(0);
        check_codewords(&s2);
    }
}
