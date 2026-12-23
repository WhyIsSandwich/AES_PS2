//! PS2 8 MiB memory card image, as the public descriptions of the card's
//! file system lay it out:
//!
//! * 16384 pages of 512 bytes, each followed by a 16-byte spare area
//!   holding the ECC (0x840000 bytes in all); 16 pages form an erase
//!   block, 2 pages a cluster (8192 clusters).
//! * Page 0: the superblock ("Sony PS2 Memory Card Format ", sizes,
//!   allocation bounds, indirect FAT cluster list, bad block list, card
//!   type / flags).
//! * The FAT: one 32-bit entry per allocatable cluster, reached through
//!   two levels (superblock `ifc_list` -> indirect FAT clusters -> FAT
//!   clusters, 256 entries per cluster). Entry: bit 31 = in use, bits
//!   0-30 = next cluster, 0xFFFFFFFF = end of chain, 0x7FFFFFFF = free.
//!   Cluster numbers in the FAT and in directory entries are relative to
//!   `alloc_offset`.
//! * Directories: 512-byte entries (mode, length, created, first
//!   cluster, parent entry, modified, attributes, name); a directory's
//!   "." entry holds its entry count.
//!
//! The card is the page store the SIO2 memory-card commands work on:
//! [`Card::read_page`], [`Card::write_page`], [`Card::erase_block`].
//! Nothing here reads the host clock: [`format`] takes the time to
//! stamp.

use std::path::Path;
pub(crate) mod fs;

pub const PAGE: usize = 512;
pub const SPARE: usize = 16;
pub const RAW_PAGE: usize = PAGE + SPARE;
pub const PAGES: u32 = 16384;
pub const PAGES_PER_CLUSTER: u32 = 2;
pub const PAGES_PER_BLOCK: u32 = 16;
pub const BLOCKS: u32 = PAGES / PAGES_PER_BLOCK;
pub const CLUSTER: usize = PAGE * PAGES_PER_CLUSTER as usize;
pub const CLUSTERS: u32 = PAGES / PAGES_PER_CLUSTER;
/// Bytes of a card image with ECC.
pub const CARD_BYTES: usize = PAGES as usize * RAW_PAGE;

pub const MAGIC: &[u8; 28] = b"Sony PS2 Memory Card Format ";
pub const VERSION: &[u8; 12] = b"1.2.0.0\0\0\0\0\0";
const FAT_PER_CLUSTER: u32 = (CLUSTER / 4) as u32;

/// Assumption: the layout of a freshly formatted card. The indirect FAT
/// cluster sits at cluster 8, the FAT right after it (32 clusters cover
/// 8192 entries), the allocatable area starts at cluster 41 and ends
/// before the two backup blocks (1022 and 1023) at the end of the card.
pub const IFC_CLUSTER: u32 = 8;
pub const FAT_CLUSTERS: u32 = CLUSTERS / FAT_PER_CLUSTER;
pub const ALLOC_OFFSET: u32 = IFC_CLUSTER + 1 + FAT_CLUSTERS;
pub const BACKUP_BLOCK1: u32 = BLOCKS - 1;
pub const BACKUP_BLOCK2: u32 = BLOCKS - 2;
pub const ALLOC_END: u32 = CLUSTERS - 2 * (PAGES_PER_BLOCK / PAGES_PER_CLUSTER) - ALLOC_OFFSET;

/// Assumption: card type 2 (PS2 card) and the flags formatted cards
/// carry (0x52). Of the documented bits, 0x10 says erased pages read as
/// zeros; [`erased_byte`] follows it.
pub const CARD_TYPE: u8 = 2;
pub const CARD_FLAGS: u8 = 0x52;
const FLAG_ERASE_ZEROES: u8 = 0x10;

pub const FAT_FREE: u32 = 0x7FFF_FFFF;
pub const FAT_END: u32 = 0xFFFF_FFFF;
const FAT_USED: u32 = 0x8000_0000;
/// Assumption: FAT entries past `alloc_end` (no cluster behind them)
/// and unused indirect slots are written as 0xFFFFFFFF.
const FAT_NONE: u32 = 0xFFFF_FFFF;

// Directory entry mode bits.
pub const MODE_READ: u16 = 0x0001;
pub const MODE_WRITE: u16 = 0x0002;
pub const MODE_EXEC: u16 = 0x0004;
pub const MODE_PROTECTED: u16 = 0x0008;
pub const MODE_FILE: u16 = 0x0010;
pub const MODE_DIR: u16 = 0x0020;
pub const MODE_HIDDEN: u16 = 0x2000;
pub const MODE_EXISTS: u16 = 0x8000;
/// Assumption: the modes of the root's "." and ".." entries on a fresh
/// card (directory, rwx, exists, plus the bits the public descriptions
/// list for them: 0x0400 on both, hidden on "..", no exec bit on "..").
pub const ROOT_DOT_MODE: u16 = 0x8427;
pub const ROOT_DOTDOT_MODE: u16 = 0xA426;

/// Directory entry size.
pub const ENTRY: usize = 512;

/// A card time stamp (the card stores local Japanese time; whatever the
/// caller supplies is written as is).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timestamp {
    pub sec: u8,
    pub min: u8,
    pub hour: u8,
    pub day: u8,
    pub month: u8,
    pub year: u16,
}

impl Timestamp {
    fn to_bytes(self) -> [u8; 8] {
        let y = self.year.to_le_bytes();
        [
            0, self.sec, self.min, self.hour, self.day, self.month, y[0], y[1],
        ]
    }
    pub(crate) fn from_bytes(b: &[u8]) -> Timestamp {
        Timestamp {
            sec: b[1],
            min: b[2],
            hour: b[3],
            day: b[4],
            month: b[5],
            year: u16::from_le_bytes([b[6], b[7]]),
        }
    }
}

/// The value an erased page reads as.
pub fn erased_byte(card_flags: u8) -> u8 {
    if card_flags & FLAG_ERASE_ZEROES != 0 {
        0x00
    } else {
        0xFF
    }
}

/// The bits of a data byte behind bits 0, 1, 2, 4, 5 and 6 of the ECC's
/// first byte: every group in its lower half, its complement in the upper.
const COLUMN_GROUPS: [u8; 6] = [0x55, 0x33, 0x0F, 0xAA, 0xCC, 0xF0];
/// The order cards of this core were written with at first. The consoles'
/// own drivers take such pages for damaged, see `Card::from_bytes`.
const COLUMN_GROUPS_OLD: [u8; 6] = [0x55, 0xAA, 0x33, 0xCC, 0x0F, 0xF0];

/// Column parity of one byte, packed as the ECC's first byte expects.
fn column_parity(b: u8, g: &[u8; 6]) -> u8 {
    let p = |k: usize| ((b & g[k]).count_ones() & 1) as u8;
    p(0) | p(1) << 1 | p(2) << 2 | p(3) << 4 | p(4) << 5 | p(5) << 6
}

/// The three ECC bytes of a 128-byte chunk: column parity, then the line
/// parities (the XOR of `!index` and of `index` over every byte with odd
/// parity), all inverted.
pub fn ecc_chunk(chunk: &[u8]) -> [u8; 3] {
    ecc_with(chunk, &COLUMN_GROUPS)
}

fn ecc_with(chunk: &[u8], groups: &[u8; 6]) -> [u8; 3] {
    let mut cp = 0u8;
    let mut lp0 = 0u8;
    let mut lp1 = 0u8;
    for (i, &b) in chunk.iter().enumerate() {
        cp ^= column_parity(b, groups);
        if b.count_ones() & 1 != 0 {
            lp0 ^= !(i as u8);
            lp1 ^= i as u8;
        }
    }
    [!cp & 0x77, !lp0 & 0x7F, !lp1 & 0x7F]
}

/// The spare area of a page: 4 x 3 ECC bytes, then 4 bytes nobody checks
/// (0 here; the consoles' own drivers leave them erased).
pub fn page_spare(page: &[u8]) -> [u8; SPARE] {
    let mut s = [0u8; SPARE];
    for (k, chunk) in page.chunks(128).take(4).enumerate() {
        s[k * 3..k * 3 + 3].copy_from_slice(&ecc_chunk(chunk));
    }
    s
}

/// Superblock fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Superblock {
    pub version: String,
    pub page_len: u16,
    pub pages_per_cluster: u16,
    pub pages_per_block: u16,
    pub clusters_per_card: u32,
    pub alloc_offset: u32,
    pub alloc_end: u32,
    pub rootdir_cluster: u32,
    pub backup_block1: u32,
    pub backup_block2: u32,
    pub ifc_list: [u32; 32],
    pub bad_blocks: [i32; 32],
    pub card_type: u8,
    pub card_flags: u8,
}

impl Superblock {
    fn fresh() -> Superblock {
        let mut ifc_list = [0u32; 32];
        ifc_list[0] = IFC_CLUSTER;
        Superblock {
            version: "1.2.0.0".into(),
            page_len: PAGE as u16,
            pages_per_cluster: PAGES_PER_CLUSTER as u16,
            pages_per_block: PAGES_PER_BLOCK as u16,
            clusters_per_card: CLUSTERS,
            alloc_offset: ALLOC_OFFSET,
            alloc_end: ALLOC_END,
            rootdir_cluster: 0,
            backup_block1: BACKUP_BLOCK1,
            backup_block2: BACKUP_BLOCK2,
            ifc_list,
            bad_blocks: [-1; 32],
            card_type: CARD_TYPE,
            card_flags: CARD_FLAGS,
        }
    }

    fn to_page(&self) -> [u8; PAGE] {
        let mut p = [0u8; PAGE];
        p[..28].copy_from_slice(MAGIC);
        p[0x1C..0x28].copy_from_slice(VERSION);
        p[0x28..0x2A].copy_from_slice(&self.page_len.to_le_bytes());
        p[0x2A..0x2C].copy_from_slice(&self.pages_per_cluster.to_le_bytes());
        p[0x2C..0x2E].copy_from_slice(&self.pages_per_block.to_le_bytes());
        p[0x2E..0x30].copy_from_slice(&0xFF00u16.to_le_bytes());
        let mut put = |o: usize, v: u32| p[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put(0x30, self.clusters_per_card);
        put(0x34, self.alloc_offset);
        put(0x38, self.alloc_end);
        put(0x3C, self.rootdir_cluster);
        put(0x40, self.backup_block1);
        put(0x44, self.backup_block2);
        for (i, v) in self.ifc_list.iter().enumerate() {
            put(0x50 + i * 4, *v);
        }
        for (i, v) in self.bad_blocks.iter().enumerate() {
            put(0xD0 + i * 4, *v as u32);
        }
        p[0x150] = self.card_type;
        p[0x151] = self.card_flags;
        p
    }

    pub fn parse(p: &[u8]) -> Result<Superblock, String> {
        if p.len() < 0x152 || &p[..28] != MAGIC {
            return Err("not a formatted PS2 memory card".into());
        }
        let u16_at = |o: usize| u16::from_le_bytes([p[o], p[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        let ver_end = p[0x1C..0x28].iter().position(|&c| c == 0).unwrap_or(12);
        let sb = Superblock {
            version: String::from_utf8_lossy(&p[0x1C..0x1C + ver_end]).into_owned(),
            page_len: u16_at(0x28),
            pages_per_cluster: u16_at(0x2A),
            pages_per_block: u16_at(0x2C),
            clusters_per_card: u32_at(0x30),
            alloc_offset: u32_at(0x34),
            alloc_end: u32_at(0x38),
            rootdir_cluster: u32_at(0x3C),
            backup_block1: u32_at(0x40),
            backup_block2: u32_at(0x44),
            ifc_list: std::array::from_fn(|i| u32_at(0x50 + i * 4)),
            bad_blocks: std::array::from_fn(|i| u32_at(0xD0 + i * 4) as i32),
            card_type: p[0x150],
            card_flags: p[0x151],
        };
        if sb.page_len as usize != PAGE || sb.pages_per_cluster as u32 != PAGES_PER_CLUSTER {
            return Err(format!(
                "unsupported card geometry {} x {}",
                sb.page_len, sb.pages_per_cluster
            ));
        }
        Ok(sb)
    }
}

/// A directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub mode: u16,
    /// Bytes for a file, entries for a directory.
    pub length: u32,
    pub created: Timestamp,
    /// First cluster, relative to `alloc_offset`.
    pub cluster: u32,
    /// Index of this directory's entry in its parent.
    pub dir_entry: u32,
    pub modified: Timestamp,
    pub attr: u32,
    pub name: String,
}

impl DirEntry {
    pub fn is_dir(&self) -> bool {
        self.mode & MODE_DIR != 0
    }
    pub fn exists(&self) -> bool {
        self.mode & MODE_EXISTS != 0
    }

    pub fn to_bytes(&self) -> [u8; ENTRY] {
        let mut e = [0u8; ENTRY];
        e[0..2].copy_from_slice(&self.mode.to_le_bytes());
        e[4..8].copy_from_slice(&self.length.to_le_bytes());
        e[8..16].copy_from_slice(&self.created.to_bytes());
        e[16..20].copy_from_slice(&self.cluster.to_le_bytes());
        e[20..24].copy_from_slice(&self.dir_entry.to_le_bytes());
        e[24..32].copy_from_slice(&self.modified.to_bytes());
        e[32..36].copy_from_slice(&self.attr.to_le_bytes());
        let n = self.name.as_bytes();
        let n = &n[..n.len().min(31)];
        e[64..64 + n.len()].copy_from_slice(n);
        e
    }

    pub fn parse(e: &[u8]) -> DirEntry {
        let u32_at = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap());
        let name = &e[64..96];
        let end = name.iter().position(|&c| c == 0).unwrap_or(32);
        DirEntry {
            mode: u16::from_le_bytes([e[0], e[1]]),
            length: u32_at(4),
            created: Timestamp::from_bytes(&e[8..16]),
            cluster: u32_at(16),
            dir_entry: u32_at(20),
            modified: Timestamp::from_bytes(&e[24..32]),
            attr: u32_at(32),
            name: String::from_utf8_lossy(&name[..end]).into_owned(),
        }
    }
}

/// A freshly formatted card image (with ECC), stamped with `clock`.
pub fn format(clock: Timestamp) -> Vec<u8> {
    let sb = Superblock::fresh();
    let mut card = Card {
        data: vec![erased_byte(sb.card_flags); CARD_BYTES],
        dirty: false,
    };
    card.write_page(0, &sb.to_page()).unwrap();
    // Indirect FAT cluster: the FAT clusters, in order.
    let mut ifc = vec![0u8; CLUSTER];
    for i in 0..FAT_PER_CLUSTER {
        let v = if i < FAT_CLUSTERS {
            IFC_CLUSTER + 1 + i
        } else {
            FAT_NONE
        };
        ifc[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    card.write_cluster(IFC_CLUSTER, &ifc);
    // FAT: the root directory's one cluster, everything else free.
    for f in 0..FAT_CLUSTERS {
        let mut fat = vec![0u8; CLUSTER];
        for i in 0..FAT_PER_CLUSTER {
            let n = f * FAT_PER_CLUSTER + i;
            let v = if n == 0 {
                FAT_END
            } else if n < ALLOC_END {
                FAT_FREE
            } else {
                FAT_NONE
            };
            fat[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        card.write_cluster(IFC_CLUSTER + 1 + f, &fat);
    }
    // Root directory: "." and "..".
    let dot = DirEntry {
        mode: ROOT_DOT_MODE,
        length: 2,
        created: clock,
        cluster: 0,
        dir_entry: 0,
        modified: clock,
        attr: 0,
        name: ".".into(),
    };
    let dotdot = DirEntry {
        mode: ROOT_DOTDOT_MODE,
        length: 0,
        name: "..".into(),
        ..dot.clone()
    };
    let mut root = Vec::with_capacity(CLUSTER);
    root.extend_from_slice(&dot.to_bytes());
    root.extend_from_slice(&dotdot.to_bytes());
    card.write_cluster(ALLOC_OFFSET, &root);
    card.data
}

/// A card image: pages with their spare areas.
#[derive(Clone)]
pub struct Card {
    data: Vec<u8>,
    dirty: bool,
}

impl Card {
    /// A freshly formatted card.
    pub fn formatted(clock: Timestamp) -> Card {
        Card {
            data: format(clock),
            dirty: false,
        }
    }

    /// Writes a fresh file system over the whole card (libmc's format).
    pub fn reformat(&mut self, clock: Timestamp) {
        self.data = format(clock);
        self.dirty = true;
    }

    /// Erases every block, leaving no file system (libmc's unformat).
    /// The erased value is the one the card's flags selected before.
    pub fn unformat(&mut self) {
        let v = erased_byte(self.data[0x151]);
        self.data.fill(v);
        self.dirty = true;
    }

    /// A card from image bytes: 0x840000 bytes with ECC, or a plain
    /// 8 MiB dump without spare areas (ECC is computed for it). Pages
    /// whose ECC is in the old group order get the right one.
    pub fn from_bytes(mut data: Vec<u8>) -> Result<Card, String> {
        if data.len() == CARD_BYTES {
            let mut dirty = false;
            for p in data.chunks_mut(PAGE + SPARE) {
                let (page, spare) = p.split_at_mut(PAGE);
                let old = |k: usize| ecc_with(&page[k * 128..k * 128 + 128], &COLUMN_GROUPS_OLD);
                if (0..4).all(|k| spare[k * 3..k * 3 + 3] == old(k)) {
                    let new = page_spare(page);
                    dirty |= spare[..12] != new[..12];
                    spare[..12].copy_from_slice(&new[..12]);
                }
            }
            return Ok(Card { data, dirty });
        }
        if data.len() == PAGES as usize * PAGE {
            let mut out = Vec::with_capacity(CARD_BYTES);
            for p in data.chunks(PAGE) {
                out.extend_from_slice(p);
                out.extend_from_slice(&page_spare(p));
            }
            return Ok(Card {
                data: out,
                dirty: true,
            });
        }
        Err(format!(
            "memory card image of {} bytes (expected {CARD_BYTES:#x})",
            data.len()
        ))
    }

    pub fn load(path: &Path) -> Result<Card, String> {
        Card::from_bytes(std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    /// Writes the image to `path` (through a temp file next to it).
    pub fn save(&mut self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &self.data).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.dirty = false;
        Ok(())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn is_dirty(&self) -> bool { self.dirty }

    /// True when pages changed since the last save / take.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    fn page_range(page: u32) -> Result<std::ops::Range<usize>, String> {
        if page >= PAGES {
            return Err(format!("page {page} past the end of the card"));
        }
        let o = page as usize * RAW_PAGE;
        Ok(o..o + RAW_PAGE)
    }

    /// Reads a page with its spare area.
    pub fn read_page(&self, page: u32, out: &mut [u8; RAW_PAGE]) -> Result<(), String> {
        out.copy_from_slice(&self.data[Card::page_range(page)?]);
        Ok(())
    }

    /// Programs a page: 512 bytes (the spare is computed) or 528 bytes
    /// (data + spare as given, the way the SIO2 transfer carries them).
    /// Assumption: a write replaces the page's contents; NAND program
    /// semantics (bits only cleared) are not modelled, the IOP driver
    /// erases a block before writing it.
    pub fn write_page(&mut self, page: u32, data: &[u8]) -> Result<(), String> {
        let r = Card::page_range(page)?;
        let dst = &mut self.data[r];
        match data.len() {
            PAGE => {
                dst[..PAGE].copy_from_slice(data);
                dst[PAGE..].copy_from_slice(&page_spare(data));
            }
            RAW_PAGE => dst.copy_from_slice(data),
            n => return Err(format!("page write of {n} bytes")),
        }
        self.dirty = true;
        Ok(())
    }

    /// Erases the 16 pages of a block (data and spare) to the erased
    /// value the card's flags give.
    pub fn erase_block(&mut self, block: u32) -> Result<(), String> {
        if block >= BLOCKS {
            return Err(format!("block {block} past the end of the card"));
        }
        let v = erased_byte(self.data[0x151]);
        let o = (block * PAGES_PER_BLOCK) as usize * RAW_PAGE;
        self.data[o..o + PAGES_PER_BLOCK as usize * RAW_PAGE].fill(v);
        self.dirty = true;
        Ok(())
    }

    /// True when every page's spare matches its data (erased pages, data
    /// and spare all one erased value, count as valid).
    pub fn ecc_ok(&self, page: u32) -> bool {
        let Ok(r) = Card::page_range(page) else {
            return false;
        };
        let p = &self.data[r];
        let erased = erased_byte(self.data[0x151]);
        p.iter().all(|&b| b == erased) || p[PAGE..PAGE + 12] == page_spare(&p[..PAGE])[..12]
    }

    fn write_cluster(&mut self, cluster: u32, data: &[u8]) {
        for k in 0..PAGES_PER_CLUSTER {
            let mut page = [0u8; PAGE];
            let src = data.get(k as usize * PAGE..).unwrap_or(&[]);
            let n = src.len().min(PAGE);
            page[..n].copy_from_slice(&src[..n]);
            self.write_page(cluster * PAGES_PER_CLUSTER + k, &page)
                .unwrap();
        }
    }

    /// The 1024 data bytes of an absolute cluster.
    pub fn read_cluster(&self, cluster: u32) -> Result<Vec<u8>, String> {
        if cluster >= CLUSTERS {
            return Err(format!("cluster {cluster} past the end of the card"));
        }
        let mut out = Vec::with_capacity(CLUSTER);
        for k in 0..PAGES_PER_CLUSTER {
            let r = Card::page_range(cluster * PAGES_PER_CLUSTER + k)?;
            out.extend_from_slice(&self.data[r.start..r.start + PAGE]);
        }
        Ok(out)
    }

    pub fn superblock(&self) -> Result<Superblock, String> {
        Superblock::parse(&self.data[..PAGE])
    }

    fn word(&self, cluster: u32, index: u32) -> Result<u32, String> {
        let c = self.read_cluster(cluster)?;
        let i = index as usize * 4;
        Ok(u32::from_le_bytes(c[i..i + 4].try_into().unwrap()))
    }

    /// The FAT entry of a relative cluster.
    pub fn fat_entry(&self, sb: &Superblock, n: u32) -> Result<u32, String> {
        let indirect_index = n / FAT_PER_CLUSTER;
        let ifc = *sb
            .ifc_list
            .get((indirect_index / FAT_PER_CLUSTER) as usize)
            .ok_or_else(|| format!("cluster {n} past the FAT"))?;
        let fat_cluster = self.word(ifc, indirect_index % FAT_PER_CLUSTER)?;
        self.word(fat_cluster, n % FAT_PER_CLUSTER)
    }

    /// The relative clusters of a chain starting at `first`.
    pub fn chain(&self, sb: &Superblock, first: u32) -> Result<Vec<u32>, String> {
        if sb.alloc_end > CLUSTERS || sb.alloc_offset > CLUSTERS - sb.alloc_end { return Err("invalid card geometry".into()); }
        let mut out = vec![first];
        let mut cur = first;
        loop {
            if cur >= sb.alloc_end {return Err("invalid card chain".into());}
            let e = self.fat_entry(sb, cur)?;
            if e == FAT_END {
                return Ok(out);
            }
            if e & FAT_USED == 0 {
                return Err(format!("cluster {cur}: chain runs into a free cluster"));
            }
            cur = e & !FAT_USED;
            if out.len() as u32 > sb.alloc_end {
                return Err("FAT chain loops".into());
            }
            out.push(cur);
        }
    }

    /// The bytes of a chain, `len` of them.
    fn read_chain(&self, sb: &Superblock, first: u32, len: usize) -> Result<Vec<u8>, String> {
        if len > PAGES as usize * PAGE { return Err("invalid card file length".into()); }
        let mut out = Vec::with_capacity(len);
        for c in self.chain(sb, first)? {
            if out.len() >= len {
                break;
            }
            out.extend_from_slice(&self.read_cluster(sb.alloc_offset + c)?);
        }
        if out.len() < len {
            return Err("FAT chain shorter than the entry's length".into());
        }
        out.truncate(len);
        Ok(out)
    }

    fn read_dir_at(&self, sb: &Superblock, first: u32) -> Result<Vec<DirEntry>, String> {
        let head = self.read_cluster(sb.alloc_offset + first)?;
        let count = DirEntry::parse(&head[..ENTRY]).length as usize;
        let data = self.read_chain(sb, first, count * ENTRY)?;
        Ok(data.chunks(ENTRY).map(DirEntry::parse).collect())
    }

    /// The root directory's entries, "." and ".." included.
    pub fn list_root(&self) -> Result<Vec<DirEntry>, String> {
        let sb = self.superblock()?;
        self.read_dir_at(&sb, sb.rootdir_cluster)
    }

    /// The entries of a sub-directory entry.
    pub fn list_dir(&self, dir: &DirEntry) -> Result<Vec<DirEntry>, String> {
        if !dir.is_dir() {
            return Err(format!("{} is not a directory", dir.name));
        }
        let sb = self.superblock()?;
        let data = self.read_chain(&sb, dir.cluster, dir.length as usize * ENTRY)?;
        Ok(data.chunks(ENTRY).map(DirEntry::parse).collect())
    }

    /// The contents of a file entry.
    pub fn read_file(&self, file: &DirEntry) -> Result<Vec<u8>, String> {
        if file.is_dir() {
            return Err(format!("{} is a directory", file.name));
        }
        if file.length == 0 {
            return Ok(Vec::new());
        }
        let sb = self.superblock()?;
        self.read_chain(&sb, file.cluster, file.length as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    const CLOCK: Timestamp = Timestamp {
        sec: 5,
        min: 4,
        hour: 3,
        day: 2,
        month: 1,
        year: 2005,
    };

    #[test]
    fn ecc_follows_the_parity_definition() {
        assert_eq!(ecc_chunk(&[0u8; 128]), [0x77, 0x7F, 0x7F]);
        assert_eq!(ecc_chunk(&[0xFFu8; 128]), [0x77, 0x7F, 0x7F]);
        // One set bit (bit 0) at byte i: the line parities encode i.
        for i in [0usize, 1, 77, 127] {
            let mut c = [0u8; 128];
            c[i] = 0x01;
            let e = ecc_chunk(&c);
            assert_eq!(e[1], (i as u8) & 0x7F, "byte {i}");
            assert_eq!(e[2], !(i as u8) & 0x7F, "byte {i}");
        }
        // The column part of each data bit: the lower groups in bits 0-2
        // (bit 0 is in all of them), the upper ones in bits 4-6.
        for (bit, want) in [0x07u8, 0x16, 0x25, 0x34, 0x43, 0x52, 0x61, 0x70]
            .into_iter()
            .enumerate()
        {
            let mut c = [0u8; 128];
            c[3] = 1 << bit;
            assert_eq!(ecc_chunk(&c)[0], !want & 0x77, "bit {bit}");
        }
        let page: Vec<u8> = (0..512u32).map(|i| (i * 7) as u8).collect();
        let s = page_spare(&page);
        assert_eq!(&s[3..6], &ecc_chunk(&page[128..256]));
        assert_eq!(&s[12..], &[0, 0, 0, 0]);
    }

    #[test]
    fn format_writes_the_documented_layout() {
        let img = format(CLOCK);
        assert_eq!(img.len(), 0x84_0000);
        let card = Card::from_bytes(img.clone()).unwrap();
        let sb = card.superblock().unwrap();
        assert_eq!(&img[..28], MAGIC);
        assert_eq!(sb.version, "1.2.0.0");
        assert_eq!(
            (sb.page_len, sb.pages_per_cluster, sb.pages_per_block),
            (512, 2, 16)
        );
        assert_eq!(
            (sb.clusters_per_card, sb.alloc_offset, sb.alloc_end),
            (8192, 41, 8135)
        );
        assert_eq!(
            (sb.backup_block1, sb.backup_block2, sb.rootdir_cluster),
            (1023, 1022, 0)
        );
        assert_eq!(sb.ifc_list[0], 8);
        assert!(sb.bad_blocks.iter().all(|&b| b == -1));
        assert_eq!((sb.card_type, sb.card_flags), (2, 0x52));
        for p in 0..PAGES {
            assert!(card.ecc_ok(p), "page {p}");
        }
        assert_eq!(card.fat_entry(&sb, 0).unwrap(), FAT_END);
        assert_eq!(card.fat_entry(&sb, 1).unwrap(), FAT_FREE);
        assert_eq!(card.fat_entry(&sb, ALLOC_END - 1).unwrap(), FAT_FREE);
        assert_eq!(card.fat_entry(&sb, ALLOC_END).unwrap(), FAT_NONE);
        let root = card.list_root().unwrap();
        assert_eq!(root.len(), 2);
        assert_eq!(
            (root[0].name.as_str(), root[0].mode, root[0].length),
            (".", 0x8427, 2)
        );
        assert_eq!((root[1].name.as_str(), root[1].mode), ("..", 0xA426));
        assert_eq!(root[0].created, CLOCK);
        assert_eq!(root[1].modified, CLOCK);
        assert!(root[0].is_dir() && root[0].exists());
        // Same clock, same bytes.
        assert_eq!(format(CLOCK), img);
        assert_ne!(format(Timestamp { sec: 6, ..CLOCK }), img);
    }

    #[test]
    fn cards_with_the_old_ecc_order_are_corrected() {
        let good = format(CLOCK);
        let mut old = good.clone();
        for p in old.chunks_mut(PAGE + SPARE) {
            let (page, spare) = p.split_at_mut(PAGE);
            for k in 0..4 {
                let e = ecc_with(&page[k * 128..k * 128 + 128], &COLUMN_GROUPS_OLD);
                spare[k * 3..k * 3 + 3].copy_from_slice(&e);
            }
        }
        // Erased pages have no ECC, a damaged one keeps what it holds.
        let erased = 100 * (PAGE + SPARE);
        old[erased..erased + PAGE + SPARE].fill(0);
        let bad = 200 * (PAGE + SPARE);
        old[bad + PAGE] ^= 0x01;
        let bad_spare = old[bad + PAGE..bad + PAGE + SPARE].to_vec();
        assert_ne!(old, good);
        let mut card = Card::from_bytes(old).unwrap();
        assert!(card.dirty);
        for p in 0..PAGES {
            assert_eq!(card.ecc_ok(p), p != 200, "page {p}");
        }
        assert_eq!(card.data[bad + PAGE..bad + PAGE + SPARE], bad_spare[..]);
        assert!(card.data[erased..erased + PAGE + SPARE].iter().all(|&b| b == 0));
        // A card in the right order is taken as it is.
        card = Card::from_bytes(good.clone()).unwrap();
        assert!(!card.dirty && card.data == good);
    }

    /// Adds "BASLUS-12345" with a file spanning two clusters by plain page
    /// writes, the way the IOP's driver would.
    fn add_save(card: &mut Card) {
        let sb = card.superblock().unwrap();
        let set_fat = |card: &mut Card, n: u32, v: u32| {
            let indirect = n / FAT_PER_CLUSTER;
            let fat_cluster = card.word(sb.ifc_list[0], indirect).unwrap();
            let mut c = card.read_cluster(fat_cluster).unwrap();
            let i = (n % FAT_PER_CLUSTER) as usize * 4;
            c[i..i + 4].copy_from_slice(&v.to_le_bytes());
            card.write_cluster(fat_cluster, &c);
        };
        // Root grows to 3 entries: a second cluster (relative 1).
        let mut root = card.read_cluster(sb.alloc_offset).unwrap();
        let mut dot = DirEntry::parse(&root[..ENTRY]);
        dot.length = 3;
        root[..ENTRY].copy_from_slice(&dot.to_bytes());
        card.write_cluster(sb.alloc_offset, &root);
        set_fat(card, 0, FAT_USED | 1);
        set_fat(card, 1, FAT_END);
        let dir = DirEntry {
            mode: MODE_EXISTS | MODE_DIR | 0x0400 | MODE_EXEC | MODE_WRITE | MODE_READ,
            length: 3,
            created: CLOCK,
            cluster: 2,
            dir_entry: 0,
            modified: CLOCK,
            attr: 0,
            name: "BASLUS-12345".into(),
        };
        card.write_cluster(sb.alloc_offset + 1, &dir.to_bytes());
        // The save directory: ".", "..", one file at clusters 4 -> 7.
        let file = DirEntry {
            mode: MODE_EXISTS | MODE_FILE | 0x0400 | MODE_EXEC | MODE_WRITE | MODE_READ,
            length: 1500,
            cluster: 4,
            name: "icon.sys".into(),
            ..dir.clone()
        };
        let mut d = Vec::new();
        d.extend_from_slice(
            &DirEntry {
                name: ".".into(),
                cluster: 0,
                ..dir.clone()
            }
            .to_bytes(),
        );
        d.extend_from_slice(
            &DirEntry {
                name: "..".into(),
                length: 0,
                ..dir.clone()
            }
            .to_bytes(),
        );
        card.write_cluster(sb.alloc_offset + 2, &d);
        card.write_cluster(sb.alloc_offset + 3, &file.to_bytes());
        set_fat(card, 2, FAT_USED | 3);
        set_fat(card, 3, FAT_END);
        let body: Vec<u8> = (0..1500u32).map(|i| (i % 251) as u8).collect();
        card.write_cluster(sb.alloc_offset + 4, &body[..1024]);
        card.write_cluster(sb.alloc_offset + 7, &body[1024..]);
        set_fat(card, 4, FAT_USED | 7);
        set_fat(card, 7, FAT_END);
    }

    #[test]
    fn file_system_reader_follows_fat_chains() {
        let mut card = Card::formatted(CLOCK);
        add_save(&mut card);
        let root = card.list_root().unwrap();
        assert_eq!(root.len(), 3);
        let dir = &root[2];
        assert_eq!(dir.name, "BASLUS-12345");
        let inside = card.list_dir(dir).unwrap();
        assert_eq!(
            inside.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            vec![".", "..", "icon.sys"]
        );
        let body = card.read_file(&inside[2]).unwrap();
        assert_eq!(
            body,
            (0..1500u32).map(|i| (i % 251) as u8).collect::<Vec<_>>()
        );
        assert!(card.read_file(dir).is_err());
        assert!(card.list_dir(&inside[2]).is_err());
        let sb = card.superblock().unwrap();
        assert_eq!(card.chain(&sb, 4).unwrap(), vec![4, 7]);
        assert!(card.chain(&sb, 100).is_err(), "free cluster");
    }

    #[test]
    fn page_io_and_erase() {
        let mut card = Card::formatted(CLOCK);
        assert!(!card.take_dirty());
        let data: Vec<u8> = (0..512u32).map(|i| (i * 3) as u8).collect();
        card.write_page(5000, &data).unwrap();
        assert!(card.take_dirty());
        let mut out = [0u8; RAW_PAGE];
        card.read_page(5000, &mut out).unwrap();
        assert_eq!(&out[..PAGE], &data[..]);
        assert_eq!(&out[PAGE..], &page_spare(&data));
        assert!(card.ecc_ok(5000));
        // A raw write with a wrong spare is stored as is (ECC is the
        // driver's business) and shows as a mismatch.
        let mut raw = out;
        raw[PAGE] ^= 1;
        card.write_page(5001, &raw).unwrap();
        assert!(!card.ecc_ok(5001));
        card.erase_block(5000 / PAGES_PER_BLOCK).unwrap();
        card.read_page(5000, &mut out).unwrap();
        assert!(out.iter().all(|&b| b == erased_byte(CARD_FLAGS)));
        assert!(card.ecc_ok(5001));
        assert!(card.read_page(PAGES, &mut out).is_err());
        assert!(card.write_page(0, &[0u8; 100]).is_err());
        assert!(card.erase_block(BLOCKS).is_err());
        assert_eq!(erased_byte(0x00), 0xFF);
    }

    #[test]
    fn save_and_load_through_a_temp_folder() {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "aruanps2-memcard-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("Mcd001.ps2");
        let mut card = Card::formatted(CLOCK);
        add_save(&mut card);
        card.save(&path).unwrap();
        assert!(!card.take_dirty());
        let back = Card::load(&path).unwrap();
        assert_eq!(back.bytes(), card.bytes());
        // A dump without spare areas gets ECC.
        let plain: Vec<u8> = card
            .bytes()
            .chunks(RAW_PAGE)
            .flat_map(|p| p[..PAGE].to_vec())
            .collect();
        let mut from_plain = Card::from_bytes(plain).unwrap();
        assert!(from_plain.take_dirty());
        assert_eq!(from_plain.list_root().unwrap().len(), 3);
        assert!(Card::from_bytes(vec![0; 100]).is_err());
        let mut junk = Card::from_bytes(vec![0; CARD_BYTES]).unwrap();
        assert!(junk.list_root().is_err());
        assert!(!junk.take_dirty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
