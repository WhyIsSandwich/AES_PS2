//! 32-bit little-endian MIPS ELF files (System V ABI / MIPS supplement):
//! EE executables (`ET_EXEC`, PT_LOAD segments) and IOP modules (IRX,
//! the relocatable `ET_SCE_IOPRELEXEC` type 0xFF80 with an `.iopmod`
//! section, as the ps2sdk headers define them).

/// "Relocatable IOP executable" ELF type (ps2sdk `ET_SCE_IOPRELEXEC`).
pub const ET_IRX: u16 = 0xFF80;
/// Second IOP relocatable type (ps2sdk `ET_SCE_IOPRELEXEC2`).
pub const ET_IRX2: u16 = 0xFF81;
pub const ET_EXEC: u16 = 2;
pub const EM_MIPS: u16 = 8;
pub const PT_LOAD: u32 = 1;
/// Program header / section type of the `.iopmod` block.
pub const SHT_IOPMOD: u32 = 0x7000_0080;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_REL: u32 = 9;
pub const SHT_RELA: u32 = 4;
pub const SHF_ALLOC: u32 = 2;

pub const R_MIPS_NONE: u8 = 0;
pub const R_MIPS_32: u8 = 2;
pub const R_MIPS_26: u8 = 4;
pub const R_MIPS_HI16: u8 = 5;
pub const R_MIPS_LO16: u8 = 6;

/// "No module info" marker in the `.iopmod` header.
pub const NO_MODULE_INFO: u32 = 0xFFFF_FFFF;

/// Largest image a module or executable may claim (32 MiB, the EE's
/// main memory); a broken header must not allocate gigabytes.
const MAX_IMAGE: u64 = 32 << 20;

/// A loadable segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub vaddr: u32,
    /// The file bytes (`p_filesz`).
    pub data: Vec<u8>,
    /// Size in memory; the bytes past `data` are zero (bss).
    pub memsz: u32,
}

/// An executable: entry point and PT_LOAD segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Elf {
    pub entry: u32,
    pub segments: Vec<Segment>,
}

fn u16_at(b: &[u8], o: usize) -> Result<u16, String> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| "ELF truncated".to_string())
}

fn u32_at(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "ELF truncated".to_string())
}

fn slice(b: &[u8], off: u32, len: u32) -> Result<&[u8], String> {
    let end = off as u64 + len as u64;
    if end > b.len() as u64 {
        return Err(format!(
            "ELF data {off:#x}+{len:#x} past the end of the file"
        ));
    }
    Ok(&b[off as usize..end as usize])
}

struct Header {
    kind: u16,
    entry: u32,
    phoff: u32,
    shoff: u32,
    phentsize: u16,
    phnum: u16,
    shentsize: u16,
    shnum: u16,
    shstrndx: u16,
}

fn header(b: &[u8]) -> Result<Header, String> {
    if b.len() < 52 || &b[..4] != b"\x7FELF" {
        return Err("not an ELF file".into());
    }
    if b[4] != 1 {
        return Err("not a 32-bit ELF".into());
    }
    if b[5] != 1 {
        return Err("not a little-endian ELF".into());
    }
    let machine = u16_at(b, 18)?;
    if machine != EM_MIPS {
        return Err(format!("ELF machine {machine} is not MIPS"));
    }
    Ok(Header {
        kind: u16_at(b, 16)?,
        entry: u32_at(b, 24)?,
        phoff: u32_at(b, 28)?,
        shoff: u32_at(b, 32)?,
        phentsize: u16_at(b, 42)?,
        phnum: u16_at(b, 44)?,
        shentsize: u16_at(b, 46)?,
        shnum: u16_at(b, 48)?,
        shstrndx: u16_at(b, 50)?,
    })
}

struct Phdr {
    kind: u32,
    offset: u32,
    vaddr: u32,
    filesz: u32,
    memsz: u32,
}

fn phdrs(b: &[u8], h: &Header) -> Result<Vec<Phdr>, String> {
    if h.phnum > 0 && h.phentsize < 32 {
        return Err("ELF program header entries too small".into());
    }
    (0..h.phnum as usize)
        .map(|i| {
            let o = h.phoff as usize + i * h.phentsize as usize;
            slice(b, o as u32, 32).map_err(|_| "ELF program headers truncated".to_string())?;
            Ok(Phdr {
                kind: u32_at(b, o)?,
                offset: u32_at(b, o + 4)?,
                vaddr: u32_at(b, o + 8)?,
                filesz: u32_at(b, o + 16)?,
                memsz: u32_at(b, o + 20)?,
            })
        })
        .collect()
}

fn load_segments(b: &[u8], ph: &[Phdr]) -> Result<Vec<Segment>, String> {
    let mut out = Vec::new();
    for p in ph.iter().filter(|p| p.kind == PT_LOAD) {
        if p.filesz > p.memsz {
            return Err(format!(
                "segment at {:#x}: file size larger than memory size",
                p.vaddr
            ));
        }
        if p.memsz as u64 > MAX_IMAGE {
            return Err(format!("segment at {:#x} too large", p.vaddr));
        }
        out.push(Segment {
            vaddr: p.vaddr,
            data: slice(b, p.offset, p.filesz)?.to_vec(),
            memsz: p.memsz,
        });
    }
    Ok(out)
}

/// Parses an executable: entry point + PT_LOAD segments.
pub fn parse(bytes: &[u8]) -> Result<Elf, String> {
    let h = header(bytes)?;
    if h.kind == ET_IRX || h.kind == ET_IRX2 {
        return Err("relocatable IOP module (IRX), not an executable".into());
    }
    if h.kind != ET_EXEC {
        return Err(format!("ELF type {:#x} is not an executable", h.kind));
    }
    let segments = load_segments(bytes, &phdrs(bytes, &h)?)?;
    if segments.is_empty() {
        return Err("ELF has no loadable segment".into());
    }
    Ok(Elf {
        entry: h.entry,
        segments,
    })
}

impl Elf {
    /// Copies the segments into `mem` (indexed by `vaddr & mask`),
    /// zero-filling bss.
    pub fn load_into(&self, mem: &mut [u8], mask: u32) {
        for s in &self.segments {
            for i in 0..s.memsz {
                let a = (s.vaddr.wrapping_add(i) & mask) as usize;
                if a < mem.len() {
                    mem[a] = s.data.get(i as usize).copied().unwrap_or(0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- IRX

/// The `.iopmod` header (ps2sdk iopmod layout): module info address,
/// entry, gp, text / data / bss sizes, version, name. Addresses are
/// image-relative (the module is linked at 0).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IopMod {
    pub module_info: u32,
    pub entry: u32,
    pub gp: u32,
    pub text_size: u32,
    pub data_size: u32,
    pub bss_size: u32,
    /// Major in the high byte, minor in the low byte.
    pub version: u16,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub kind: u32,
    pub flags: u32,
    pub addr: u32,
    pub offset: u32,
    pub size: u32,
    pub link: u32,
    pub info: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reloc {
    /// Image address of the word to patch.
    pub offset: u32,
    pub kind: u8,
}

/// A relocatable IOP module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Irx {
    pub iopmod: IopMod,
    pub sections: Vec<Section>,
    pub relocs: Vec<Reloc>,
    /// The image as linked at address 0 (text + data, bss zeroed).
    pub image: Vec<u8>,
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn sections(b: &[u8], h: &Header) -> Result<Vec<Section>, String> {
    if h.shnum == 0 {
        return Ok(Vec::new());
    }
    if h.shentsize < 40 {
        return Err("ELF section header entries too small".into());
    }
    let mut raw = Vec::new();
    for i in 0..h.shnum as usize {
        let o = h.shoff as usize + i * h.shentsize as usize;
        slice(b, o as u32, 40).map_err(|_| "ELF section headers truncated".to_string())?;
        let f = |k: usize| u32_at(b, o + 4 * k);
        raw.push([f(0)?, f(1)?, f(2)?, f(3)?, f(4)?, f(5)?, f(6)?, f(7)?]);
    }
    let strtab = raw
        .get(h.shstrndx as usize)
        .and_then(|s| slice(b, s[4], s[5]).ok())
        .unwrap_or(&[]);
    Ok(raw
        .iter()
        .map(|s| Section {
            name: strtab.get(s[0] as usize..).map(cstr).unwrap_or_default(),
            kind: s[1],
            flags: s[2],
            addr: s[3],
            offset: s[4],
            size: s[5],
            link: s[6],
            info: s[7],
        })
        .collect())
}

/// True for an IOP module: the IRX ELF type or an `.iopmod` section.
pub fn is_irx(bytes: &[u8]) -> bool {
    let Ok(h) = header(bytes) else { return false };
    if h.kind == ET_IRX || h.kind == ET_IRX2 {
        return true;
    }
    sections(bytes, &h)
        .map(|s| {
            s.iter()
                .any(|s| s.kind == SHT_IOPMOD || s.name == ".iopmod")
        })
        .unwrap_or(false)
}

fn parse_iopmod(b: &[u8]) -> Result<IopMod, String> {
    if b.len() < 26 {
        return Err(".iopmod section too small".into());
    }
    let w = |k: usize| u32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap());
    Ok(IopMod {
        module_info: w(0),
        entry: w(1),
        gp: w(2),
        text_size: w(3),
        data_size: w(4),
        bss_size: w(5),
        version: u16::from_le_bytes([b[24], b[25]]),
        name: cstr(&b[26..]),
    })
}

/// Parses an IRX: `.iopmod`, sections, REL relocations and the image.
pub fn parse_irx(bytes: &[u8]) -> Result<Irx, String> {
    let h = header(bytes)?;
    let secs = sections(bytes, &h)?;
    let iopmod_sec = secs
        .iter()
        .find(|s| s.kind == SHT_IOPMOD || s.name == ".iopmod")
        .ok_or("no .iopmod section: not an IOP module")?;
    let iopmod = parse_iopmod(slice(bytes, iopmod_sec.offset, iopmod_sec.size)?)?;

    // The image: PT_LOAD segments when present, else the allocated
    // sections at their addresses.
    let ph = phdrs(bytes, &h)?;
    let segs = load_segments(bytes, &ph)?;
    let mut image = Vec::new();
    let mut place = |addr: u32, data: &[u8], memsz: u32| -> Result<(), String> {
        let end = addr as u64 + memsz as u64;
        if end > MAX_IMAGE {
            return Err("IRX image too large".into());
        }
        if image.len() < end as usize {
            image.resize(end as usize, 0);
        }
        image[addr as usize..addr as usize + data.len()].copy_from_slice(data);
        Ok(())
    };
    if !segs.is_empty() {
        for s in &segs {
            place(s.vaddr, &s.data, s.memsz)?;
        }
    } else {
        for s in secs
            .iter()
            .filter(|s| s.flags & SHF_ALLOC != 0 && s.kind != SHT_IOPMOD)
        {
            let data = if s.kind == SHT_NOBITS {
                &[][..]
            } else {
                slice(bytes, s.offset, s.size)?
            };
            place(s.addr, data, s.size)?;
        }
    }
    let total = iopmod.text_size as u64 + iopmod.data_size as u64 + iopmod.bss_size as u64;
    if total <= MAX_IMAGE && (image.len() as u64) < total {
        image.resize(total as usize, 0);
    }

    let mut relocs = Vec::new();
    for s in &secs {
        if s.kind == SHT_RELA {
            return Err(format!(
                "section {}: RELA relocations are not used by IOP modules",
                s.name
            ));
        }
        if s.kind != SHT_REL {
            continue;
        }
        let data = slice(bytes, s.offset, s.size)?;
        for e in data.chunks_exact(8) {
            let offset = u32::from_le_bytes(e[..4].try_into().unwrap());
            let kind = e[4];
            match kind {
                R_MIPS_NONE => continue,
                R_MIPS_32 | R_MIPS_26 | R_MIPS_HI16 | R_MIPS_LO16 => {}
                k => return Err(format!("unsupported relocation type {k} at {offset:#x}")),
            }
            if offset as u64 + 4 > image.len() as u64 {
                return Err(format!("relocation at {offset:#x} outside the image"));
            }
            relocs.push(Reloc { offset, kind });
        }
    }
    Ok(Irx {
        iopmod,
        sections: secs,
        relocs,
        image,
    })
}

fn word(img: &[u8], a: u32) -> u32 {
    u32::from_le_bytes(img[a as usize..a as usize + 4].try_into().unwrap())
}

fn put(img: &mut [u8], a: u32, v: u32) {
    img[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
}

/// Assumption: an R_MIPS_26 target is `(index << 2) + base` truncated to
/// the 26-bit field; the jump's upper four address bits come from the
/// delay slot's PC at run time, so a module never spans a 256 MiB
/// boundary (the IOP has 2 MiB).
fn reloc26(w: u32, base: u32) -> u32 {
    let target = ((w & 0x03FF_FFFF) << 2).wrapping_add(base);
    (w & 0xFC00_0000) | ((target >> 2) & 0x03FF_FFFF)
}

/// High half of an address as a LUI immediate, rounded so that adding
/// the sign-extended low half gives the address back.
fn hi_half(addr: u32) -> u32 {
    (addr.wrapping_add(0x8000) >> 16) & 0xFFFF
}

impl Irx {
    /// The module's image loaded at `base`: every relocation entry is
    /// relative to address 0, so loading adds `base`. HI16 entries pair
    /// with the next LO16 (several HI16s may share one LO16); the
    /// combined value `(hi << 16) + sign_extend(lo)` is relocated and
    /// split again with carry rounding.
    /// Assumption: a HI16 left without a following LO16 is relocated
    /// with a low half of 0.
    pub fn relocate(&self, base: u32) -> Vec<u8> {
        let mut img = self.image.clone();
        let orig = &self.image;
        let mut pending: Vec<u32> = Vec::new();
        for r in &self.relocs {
            let w = word(orig, r.offset);
            match r.kind {
                R_MIPS_32 => put(&mut img, r.offset, w.wrapping_add(base)),
                R_MIPS_26 => put(&mut img, r.offset, reloc26(w, base)),
                R_MIPS_HI16 => pending.push(r.offset),
                R_MIPS_LO16 => {
                    let lo = (w & 0xFFFF) as u16 as i16 as i32 as u32;
                    for hi_at in pending.drain(..) {
                        let hw = word(orig, hi_at);
                        let ahl = ((hw & 0xFFFF) << 16).wrapping_add(lo);
                        put(
                            &mut img,
                            hi_at,
                            (hw & 0xFFFF_0000) | hi_half(ahl.wrapping_add(base)),
                        );
                    }
                    let v = lo.wrapping_add(base) & 0xFFFF;
                    put(&mut img, r.offset, (w & 0xFFFF_0000) | v);
                }
                _ => {}
            }
        }
        for hi_at in pending {
            let hw = word(orig, hi_at);
            put(
                &mut img,
                hi_at,
                (hw & 0xFFFF_0000) | hi_half(((hw & 0xFFFF) << 16).wrapping_add(base)),
            );
        }
        img
    }

    pub fn name(&self) -> &str {
        &self.iopmod.name
    }

    /// Entry point when loaded at `base`.
    pub fn entry(&self, base: u32) -> u32 {
        self.iopmod.entry.wrapping_add(base)
    }

    /// gp when loaded at `base`.
    pub fn gp(&self, base: u32) -> u32 {
        self.iopmod.gp.wrapping_add(base)
    }

    /// Address of the module info structure when loaded at `base`.
    pub fn module_info(&self, base: u32) -> Option<u32> {
        (self.iopmod.module_info != NO_MODULE_INFO)
            .then(|| self.iopmod.module_info.wrapping_add(base))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an ELF from a type, entry, program headers (type, vaddr,
    /// data, memsz) and sections (name, type, flags, addr, data, size).
    struct Builder {
        kind: u16,
        entry: u32,
        phdrs: Vec<(u32, u32, Vec<u8>, u32)>,
        secs: Vec<(String, u32, u32, u32, Vec<u8>, u32, u32)>,
    }

    impl Builder {
        fn build(&self) -> Vec<u8> {
            let phnum = self.phdrs.len();
            let mut b = vec![0u8; 52 + phnum * 32];
            b[..4].copy_from_slice(b"\x7FELF");
            b[4] = 1;
            b[5] = 1;
            b[6] = 1;
            b[16..18].copy_from_slice(&self.kind.to_le_bytes());
            b[18..20].copy_from_slice(&EM_MIPS.to_le_bytes());
            b[20..24].copy_from_slice(&1u32.to_le_bytes());
            b[24..28].copy_from_slice(&self.entry.to_le_bytes());
            b[28..32].copy_from_slice(&(if phnum > 0 { 52u32 } else { 0 }).to_le_bytes());
            b[40..42].copy_from_slice(&52u16.to_le_bytes());
            b[42..44].copy_from_slice(&32u16.to_le_bytes());
            b[44..46].copy_from_slice(&(phnum as u16).to_le_bytes());
            b[46..48].copy_from_slice(&40u16.to_le_bytes());
            for (i, (t, vaddr, data, memsz)) in self.phdrs.iter().enumerate() {
                let off = b.len() as u32;
                b.extend_from_slice(data);
                let o = 52 + i * 32;
                let f = [*t, off, *vaddr, *vaddr, data.len() as u32, *memsz, 7, 16];
                for (k, v) in f.iter().enumerate() {
                    b[o + k * 4..o + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            if !self.secs.is_empty() {
                // Section 0 is null; the last one is .shstrtab.
                let mut strtab = vec![0u8];
                let mut hdrs: Vec<[u32; 10]> = vec![[0; 10]];
                for (name, kind, flags, addr, data, size, info) in &self.secs {
                    let name_off = strtab.len() as u32;
                    strtab.extend_from_slice(name.as_bytes());
                    strtab.push(0);
                    let off = b.len() as u32;
                    b.extend_from_slice(data);
                    hdrs.push([name_off, *kind, *flags, *addr, off, *size, 0, *info, 4, 0]);
                }
                let name_off = strtab.len() as u32;
                strtab.extend_from_slice(b".shstrtab\0");
                let off = b.len() as u32;
                b.extend_from_slice(&strtab);
                hdrs.push([name_off, 3, 0, 0, off, strtab.len() as u32, 0, 0, 1, 0]);
                while b.len() % 4 != 0 {
                    b.push(0);
                }
                let shoff = b.len() as u32;
                for h in &hdrs {
                    for v in h {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                }
                b[32..36].copy_from_slice(&shoff.to_le_bytes());
                b[48..50].copy_from_slice(&(hdrs.len() as u16).to_le_bytes());
                b[50..52].copy_from_slice(&((hdrs.len() - 1) as u16).to_le_bytes());
            }
            b
        }
    }

    fn exec() -> Builder {
        Builder {
            kind: ET_EXEC,
            entry: 0x0010_0008,
            phdrs: vec![
                (PT_LOAD, 0x0010_0000, vec![1, 2, 3, 4, 5, 6, 7, 8], 8),
                (4, 0, vec![9; 4], 4), // PT_NOTE: ignored
                (PT_LOAD, 0x0020_0000, vec![0xAA; 16], 64),
            ],
            secs: Vec::new(),
        }
    }

    #[test]
    fn executable_segments_and_bss() {
        let e = parse(&exec().build()).unwrap();
        assert_eq!(e.entry, 0x0010_0008);
        assert_eq!(e.segments.len(), 2);
        assert_eq!(
            e.segments[0],
            Segment {
                vaddr: 0x0010_0000,
                data: vec![1, 2, 3, 4, 5, 6, 7, 8],
                memsz: 8
            }
        );
        assert_eq!(e.segments[1].data, vec![0xAA; 16]);
        assert_eq!(e.segments[1].memsz, 64);
        let mut mem = vec![0x55u8; 0x0030_0000];
        e.load_into(&mut mem, 0x01FF_FFFF);
        assert_eq!(&mem[0x0010_0000..0x0010_0008], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&mem[0x0020_0000..0x0020_0010], &[0xAA; 16]);
        assert!(
            mem[0x0020_0010..0x0020_0040].iter().all(|&b| b == 0),
            "bss zeroed"
        );
        assert_eq!(mem[0x0020_0040], 0x55);
        assert!(!is_irx(&exec().build()));
    }

    #[test]
    fn executable_errors() {
        let good = exec().build();
        let mut b = good.clone();
        b[0] = 0;
        assert!(parse(&b).unwrap_err().contains("not an ELF"));
        let mut b = good.clone();
        b[4] = 2;
        assert!(parse(&b).unwrap_err().contains("32-bit"));
        let mut b = good.clone();
        b[5] = 2;
        assert!(parse(&b).unwrap_err().contains("little-endian"));
        let mut b = good.clone();
        b[18] = 3;
        assert!(parse(&b).unwrap_err().contains("MIPS"));
        let mut b = good.clone();
        b[16] = 1;
        assert!(parse(&b).unwrap_err().contains("not an executable"));
        assert!(
            parse(&good[..60])
                .unwrap_err()
                .contains("program headers truncated")
        );
        // Segment data past the end of the file.
        let mut b = good.clone();
        b[52 + 16..52 + 20].copy_from_slice(&0x10000u32.to_le_bytes());
        b[52 + 20..52 + 24].copy_from_slice(&0x10000u32.to_le_bytes());
        assert!(parse(&b).unwrap_err().contains("past the end"));
        // File size above memory size.
        let mut b = good.clone();
        b[52 + 20..52 + 24].copy_from_slice(&4u32.to_le_bytes());
        assert!(parse(&b).unwrap_err().contains("larger than memory"));
        // No PT_LOAD at all.
        let none = Builder {
            kind: ET_EXEC,
            entry: 0,
            phdrs: vec![(4, 0, vec![0; 4], 4)],
            secs: vec![],
        };
        assert!(parse(&none.build()).is_err());
        assert!(parse(&[0x7F, b'E', b'L', b'F']).is_err());
    }

    fn ins(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn rel(entries: &[(u32, u8)]) -> Vec<u8> {
        entries
            .iter()
            .flat_map(|&(o, t)| [o.to_le_bytes(), (t as u32).to_le_bytes()].concat())
            .collect()
    }

    fn iopmod(name: &str) -> Vec<u8> {
        let mut m = ins(&[0x40, 0x0, 0x8010, 0x40, 0x10, 0x20]);
        m.extend_from_slice(&0x0102u16.to_le_bytes());
        m.extend_from_slice(name.as_bytes());
        m.push(0);
        m
    }

    /// A module linked at 0: text (0x40 bytes), data (0x10), bss (0x20).
    fn irx(with_phdr: bool) -> Builder {
        let text = ins(&[
            0x3C02_0001, // 0x00 lui v0, %hi(0x8030)
            0x2442_8030, // 0x04 addiu v0, v0, %lo(0x8030) (= -0x7FD0)
            0x3C03_0001, // 0x08 lui v1, %hi(0x18000) shared by two LO16s
            0x3C04_0001, // 0x0C lui a0, %hi(0x18000)
            0x8C65_8000, // 0x10 lw a1, %lo(0x18000)(v1)
            0x0C00_0010, // 0x14 jal 0x40
            0x0000_0000, // 0x18
            0x3C06_1234, // 0x1C lui with no following LO16
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        let data = ins(&[0x0000_0020, 0xDEAD_BEEF, 0, 0]); // 0x40: pointer to 0x20
        let relocs = rel(&[
            (0x00, R_MIPS_HI16),
            (0x04, R_MIPS_LO16),
            (0x08, R_MIPS_HI16),
            (0x0C, R_MIPS_HI16),
            (0x10, R_MIPS_LO16),
            (0x14, R_MIPS_26),
            (0x40, R_MIPS_32),
            (0x18, R_MIPS_NONE),
            (0x1C, R_MIPS_HI16),
        ]);
        let mut image = text.clone();
        image.extend_from_slice(&data);
        Builder {
            kind: ET_IRX,
            entry: 0,
            phdrs: if with_phdr {
                vec![(PT_LOAD, 0, image, 0x70)]
            } else {
                vec![]
            },
            secs: vec![
                (".iopmod".into(), SHT_IOPMOD, 0, 0, iopmod("testmod"), 0, 0),
                (".text".into(), 1, SHF_ALLOC | 4, 0, text, 0x40, 0),
                (".data".into(), 1, SHF_ALLOC | 1, 0x40, data, 0x10, 0),
                (
                    ".bss".into(),
                    SHT_NOBITS,
                    SHF_ALLOC | 1,
                    0x50,
                    vec![],
                    0x20,
                    0,
                ),
                (".rel.text".into(), SHT_REL, 0, 0, relocs, 72, 2),
            ],
        }
    }

    fn fix_sizes(b: &mut Builder) {
        for s in &mut b.secs {
            if s.1 != SHT_NOBITS {
                s.5 = s.4.len() as u32;
            }
        }
    }

    #[test]
    fn irx_header_sections_and_relocation() {
        for with_phdr in [true, false] {
            let mut b = irx(with_phdr);
            fix_sizes(&mut b);
            let bytes = b.build();
            assert!(is_irx(&bytes));
            assert!(parse(&bytes).unwrap_err().contains("IRX"));
            let m = parse_irx(&bytes).unwrap();
            assert_eq!(
                m.iopmod,
                IopMod {
                    module_info: 0x40,
                    entry: 0,
                    gp: 0x8010,
                    text_size: 0x40,
                    data_size: 0x10,
                    bss_size: 0x20,
                    version: 0x0102,
                    name: "testmod".into()
                }
            );
            assert_eq!(m.name(), "testmod");
            assert_eq!(m.image.len(), 0x70);
            assert_eq!(m.relocs.len(), 8, "R_MIPS_NONE dropped");
            assert!(
                m.sections
                    .iter()
                    .any(|s| s.name == ".bss" && s.kind == SHT_NOBITS)
            );
            let base = 0x0009_8000u32;
            let img = m.relocate(base);
            let w = |a: usize| u32::from_le_bytes(img[a..a + 4].try_into().unwrap());
            // HI16 / LO16: 0x8030 + base, LO16 sign-extended -> carry.
            let a = 0x8030 + base;
            assert_eq!(w(0x00), 0x3C02_0000 | ((a + 0x8000) >> 16));
            assert_eq!(w(0x04), 0x2442_0000 | (a & 0xFFFF));
            let hi = (w(0x00) & 0xFFFF) << 16;
            assert_eq!(
                hi.wrapping_add((w(0x04) & 0xFFFF) as u16 as i16 as i32 as u32),
                a
            );
            // Two HI16s sharing one LO16.
            let a = 0x0001_0000u32.wrapping_add(0xFFFF_8000).wrapping_add(base);
            assert_eq!(w(0x08) & 0xFFFF, (a + 0x8000) >> 16);
            assert_eq!(w(0x0C) & 0xFFFF, (a + 0x8000) >> 16);
            assert_eq!(w(0x10), 0x8C65_0000 | (a & 0xFFFF));
            // R_MIPS_26: jal 0x40 -> jal base + 0x40.
            assert_eq!(w(0x14), 0x0C00_0000 | ((base + 0x40) >> 2));
            // R_MIPS_32 pointer.
            assert_eq!(w(0x40), 0x20 + base);
            assert_eq!(w(0x44), 0xDEAD_BEEF);
            // Lone HI16.
            assert_eq!(
                w(0x1C),
                0x3C06_0000 | (((0x1234u32 << 16) + base + 0x8000) >> 16)
            );
            assert!(img[0x50..0x70].iter().all(|&x| x == 0));
            assert_eq!(m.entry(base), base);
            assert_eq!(m.gp(base), base + 0x8010);
            assert_eq!(m.module_info(base), Some(base + 0x40));
            // Relocating at 0 changes nothing.
            assert_eq!(m.relocate(0), m.image);
        }
    }

    #[test]
    fn irx_errors() {
        let mut b = irx(true);
        fix_sizes(&mut b);
        b.secs.remove(0);
        assert!(parse_irx(&b.build()).unwrap_err().contains(".iopmod"));
        // Unsupported relocation type.
        let mut b = irx(true);
        b.secs[4].4 = rel(&[(0, 7)]);
        fix_sizes(&mut b);
        assert!(parse_irx(&b.build()).unwrap_err().contains("type 7"));
        // Relocation outside the image.
        let mut b = irx(true);
        b.secs[4].4 = rel(&[(0x1000, R_MIPS_32)]);
        fix_sizes(&mut b);
        assert!(parse_irx(&b.build()).unwrap_err().contains("outside"));
        // RELA sections are refused.
        let mut b = irx(true);
        b.secs[4].1 = SHT_RELA;
        fix_sizes(&mut b);
        assert!(parse_irx(&b.build()).is_err());
        // Truncated .iopmod.
        let mut b = irx(true);
        b.secs[0].4.truncate(10);
        fix_sizes(&mut b);
        assert!(parse_irx(&b.build()).unwrap_err().contains("too small"));
        assert!(!is_irx(b"junk"));
    }
}
