//! ISO 9660 (ECMA-119) reader: the primary volume descriptor at sector
//! 16, directory records, path lookup and SYSTEM.CNF.
//!
//! Directory record (ECMA-119 9.1): byte 0 length, 2..6 extent LBA (LE
//! half of the both-endian pair), 10..14 data length, 18..25 recording
//! date, 25 flags (bit 1 directory, bit 7 "more extents follow"), 32
//! name length, 33.. name. Records never cross a sector boundary; a zero
//! length byte means "continue in the next sector".

use super::Disc;

/// One extent of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub lba: u32,
    pub size: u32,
}

/// A file or directory found on the disc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileEntry {
    /// Name as recorded, without the ";1" version.
    pub name: String,
    /// LBA of the first extent.
    pub lba: u32,
    /// Size over all extents.
    pub size: u64,
    pub is_dir: bool,
    /// Every extent in order (one for ordinary files; several for
    /// multi-extent files, ECMA-119 6.5.1).
    pub extents: Vec<Extent>,
}

pub type DirEntry = FileEntry;

/// The keys of SYSTEM.CNF the drive and the boot need.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemCnf {
    /// "cdrom0:\SLUS_123.45;1"
    pub boot2: String,
    pub ver: String,
    /// "NTSC" / "PAL"
    pub vmode: String,
}

const FLAG_DIR: u8 = 0x02;
const FLAG_MULTI_EXTENT: u8 = 0x80;
/// Directories larger than this are refused (a broken record would
/// otherwise allocate gigabytes).
const MAX_DIR_BYTES: u32 = 16 << 20;

pub fn is_pvd(s: &[u8]) -> bool {
    s.len() >= 2048 && s[0] == 1 && &s[1..6] == b"CD001" && s[6] == 1
}

pub fn volume_space_size(pvd: &[u8]) -> u32 {
    u32::from_le_bytes(pvd[80..84].try_into().unwrap())
}

/// The name a record is matched by: upper case, no ";version", no
/// trailing '.' (files without an extension are recorded as "NAME.").
fn normalize(name: &str) -> String {
    let base = name.split(';').next().unwrap_or("");
    let base = base.strip_suffix('.').unwrap_or(base);
    base.to_ascii_uppercase()
}

/// Splits "cdrom0:\DIR\FILE.EXT;1", "\FILE;1" or "/dir/file" into
/// normalized components (device prefix dropped).
fn components(path: &str) -> Vec<String> {
    let p = match path.find(':') {
        Some(i) => &path[i + 1..],
        None => path,
    };
    p.split(['\\', '/'])
        .filter(|c| !c.is_empty() && *c != ".")
        .map(normalize)
        .collect()
}

struct Raw {
    name: String,
    lba: u32,
    size: u32,
    flags: u8,
}

/// Parses the records of a directory's data. Skips "." and "..".
fn parse_records(data: &[u8]) -> Vec<Raw> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let len = data[pos] as usize;
        if len == 0 {
            pos = (pos / 2048 + 1) * 2048;
            continue;
        }
        let Some(r) = data.get(pos..pos + len) else {
            break;
        };
        if len < 34 {
            break;
        }
        let name_len = r[32] as usize;
        let name_bytes = r.get(33..33 + name_len).unwrap_or(&[]);
        pos += len;
        if name_bytes == [0] || name_bytes == [1] || name_bytes.is_empty() {
            continue;
        }
        out.push(Raw {
            name: String::from_utf8_lossy(name_bytes).into_owned(),
            lba: u32::from_le_bytes(r[2..6].try_into().unwrap()),
            size: u32::from_le_bytes(r[10..14].try_into().unwrap()),
            flags: r[25],
        });
    }
    out
}

/// Joins multi-extent records into one entry each.
fn entries(records: Vec<Raw>) -> Vec<FileEntry> {
    let mut out: Vec<FileEntry> = Vec::new();
    let mut open = false; // the last entry expects more extents
    for r in records {
        let display = r.name.split(';').next().unwrap_or("").to_string();
        let ext = Extent {
            lba: r.lba,
            size: r.size,
        };
        match out.last_mut() {
            Some(last) if open && normalize(&last.name) == normalize(&display) => {
                last.extents.push(ext);
                last.size += r.size as u64;
            }
            _ => out.push(FileEntry {
                name: display,
                lba: r.lba,
                size: r.size as u64,
                is_dir: r.flags & FLAG_DIR != 0,
                extents: vec![ext],
            }),
        }
        open = r.flags & FLAG_MULTI_EXTENT != 0;
    }
    out
}

/// Parses SYSTEM.CNF text: "KEY = VALUE" lines, keys in any case.
pub fn parse_system_cnf(text: &str) -> Result<SystemCnf, String> {
    let mut cnf = SystemCnf::default();
    let mut boot = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim().to_string();
        match k.trim().to_ascii_uppercase().as_str() {
            "BOOT2" => cnf.boot2 = v,
            "BOOT" => boot = Some(v),
            "VER" => cnf.ver = v,
            "VMODE" => cnf.vmode = v,
            _ => {}
        }
    }
    if cnf.boot2.is_empty() {
        return Err(match boot {
            Some(b) => format!("SYSTEM.CNF has BOOT = {b} but no BOOT2: a PlayStation disc"),
            None => "SYSTEM.CNF has no BOOT2 line".into(),
        });
    }
    Ok(cnf)
}

impl Disc {
    fn root(&mut self) -> Result<FileEntry, String> {
        let mut pvd = [0u8; 2048];
        self.read_sector(16, &mut pvd)?;
        if !is_pvd(&pvd) {
            return Err("no ISO 9660 primary volume descriptor at sector 16".into());
        }
        let r = &pvd[156..190];
        let lba = u32::from_le_bytes(r[2..6].try_into().unwrap());
        let size = u32::from_le_bytes(r[10..14].try_into().unwrap());
        Ok(FileEntry {
            name: String::new(),
            lba,
            size: size as u64,
            is_dir: true,
            extents: vec![Extent { lba, size }],
        })
    }

    fn dir_entries(&mut self, dir: &FileEntry) -> Result<Vec<FileEntry>, String> {
        if dir.size > MAX_DIR_BYTES as u64 {
            return Err(format!("directory {} too large", dir.name));
        }
        let data = self.read_entry(dir)?;
        Ok(entries(parse_records(&data)))
    }

    fn lookup(&mut self, path: &str) -> Result<FileEntry, String> {
        let mut cur = self.root()?;
        for c in components(path) {
            if !cur.is_dir {
                return Err(format!("{path}: {} is not a directory", cur.name));
            }
            let list = self.dir_entries(&cur)?;
            cur = list
                .into_iter()
                .find(|e| normalize(&e.name) == c)
                .ok_or_else(|| format!("{path}: not found"))?;
        }
        Ok(cur)
    }

    /// Looks a path up (case-insensitive; device prefix, ";1" versions and
    /// either slash accepted). "" or "\" is the root directory.
    pub fn find(&mut self, path: &str) -> Option<FileEntry> {
        self.lookup(path).ok()
    }

    /// The contents of an entry, over all its extents.
    pub fn read_entry(&mut self, e: &FileEntry) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(e.size as usize);
        for x in &e.extents {
            let n = x.size.div_ceil(2048);
            let start = out.len();
            out.resize(start + n as usize * 2048, 0);
            self.read_sectors(x.lba, n, &mut out[start..])?;
            out.truncate(start + x.size as usize);
        }
        Ok(out)
    }

    pub fn read_file(&mut self, path: &str) -> Result<Vec<u8>, String> {
        let e = self.lookup(path)?;
        if e.is_dir {
            return Err(format!("{path} is a directory"));
        }
        self.read_entry(&e)
    }

    /// The entries of a directory ("." and ".." left out).
    pub fn list_dir(&mut self, path: &str) -> Result<Vec<DirEntry>, String> {
        let e = self.lookup(path)?;
        if !e.is_dir {
            return Err(format!("{path} is not a directory"));
        }
        self.dir_entries(&e)
    }

    /// SYSTEM.CNF of a PS2 disc.
    pub fn system_cnf(&mut self) -> Result<SystemCnf, String> {
        let b = self.read_file("\\SYSTEM.CNF;1")?;
        parse_system_cnf(&String::from_utf8_lossy(&b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_components_accept_every_spelling() {
        assert_eq!(components("cdrom0:\\SLUS_123.45;1"), vec!["SLUS_123.45"]);
        assert_eq!(components("\\SYSTEM.CNF;1"), vec!["SYSTEM.CNF"]);
        assert_eq!(components("/modules/x.irx"), vec!["MODULES", "X.IRX"]);
        assert_eq!(
            components("cdrom:\\DATA\\README.;1"),
            vec!["DATA", "README"]
        );
        assert!(components("\\").is_empty());
    }

    #[test]
    fn system_cnf_parsing() {
        let c =
            parse_system_cnf("BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n")
                .unwrap();
        assert_eq!(c.boot2, "cdrom0:\\SLUS_200.62;1");
        assert_eq!(c.ver, "1.00");
        assert_eq!(c.vmode, "NTSC");
        let c = parse_system_cnf("boot2=cdrom0:\\A.ELF;1\nvmode=PAL").unwrap();
        assert_eq!(
            (c.boot2.as_str(), c.vmode.as_str(), c.ver.as_str()),
            ("cdrom0:\\A.ELF;1", "PAL", "")
        );
        assert!(
            parse_system_cnf("BOOT = cdrom:\\SCUS_944.26;1\n")
                .unwrap_err()
                .contains("PlayStation")
        );
        assert!(parse_system_cnf("VER = 1").is_err());
    }
}
