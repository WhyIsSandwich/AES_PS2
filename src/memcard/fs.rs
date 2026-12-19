//! Cluster allocation and directory updates for the IOP's memory card service.
//! Work in card-relative indices. No guest filename becomes a host path.
use super::*;
pub(crate) type ResultMc<T> = Result<T, i32>;
pub(crate) const INVALID: i32 = -2;
pub(crate) const FULL: i32 = -3;
pub(crate) const MISSING: i32 = -4;
pub(crate) const DENIED: i32 = -5;
/// Assumption: renaming onto an existing name answers
/// sceMcResFailReplace (-8, libmc-common.h); the reply is not documented.
pub(crate) const RENAME_TAKEN: i32 = -8;
/// Assumption: the attribute bits a caller can change (read, write,
/// execute, copy protection, PDA application, PS1 data, hidden); the type
/// bits (file, directory, closed, 0x0400, exists) stay the card's.
const SETTABLE_MODE: u16 = MODE_READ | MODE_WRITE | MODE_EXEC | MODE_PROTECTED | 0x0800 | 0x1000 | MODE_HIDDEN;

pub(crate) struct Volume<'a> {
    card: &'a mut Card,
    sb: Superblock,
    fat: Vec<u32>,
    clock: Timestamp,
}

impl<'a> Volume<'a> {
    pub fn mount(card: &'a mut Card, clock: Timestamp) -> ResultMc<Self> {
        let sb = card.superblock().map_err(|_| INVALID)?;
        if sb.clusters_per_card != CLUSTERS
            || sb.alloc_end == 0
            || sb.alloc_offset >= CLUSTERS
            || sb.alloc_end > CLUSTERS - sb.alloc_offset
            || sb.rootdir_cluster >= sb.alloc_end
            || sb.card_type != CARD_TYPE
            || sb.ifc_list[0] >= sb.alloc_offset
        {
            return Err(INVALID);
        }
        let mut fat = vec![];
        for i in 0..sb.alloc_end.div_ceil(FAT_PER_CLUSTER) {
            let c = card.word(sb.ifc_list[0], i).map_err(|_| INVALID)?;
            if c == 0 || c >= sb.alloc_offset || c == sb.ifc_list[0] || fat.contains(&c) {
                return Err(INVALID);
            }
            fat.push(c);
        }
        Ok(Self {
            card,
            sb,
            fat,
            clock,
        })
    }
    fn chain(&self, start: u32) -> ResultMc<Vec<u32>> {
        if start == FAT_END {
            return Ok(vec![]);
        }
        let mut v = vec![];
        let mut c = start;
        loop {
            if c >= self.sb.alloc_end || v.len() >= self.sb.alloc_end as usize {
                return Err(INVALID);
            }
            v.push(c);
            let e = self.link(c);
            if e == FAT_END {
                return Ok(v);
            }
            if e & FAT_USED == 0 {
                return Err(INVALID);
            }
            c = e & !FAT_USED;
        }
    }
    fn link_addr(&self, c: u32) -> (u32, usize) {
        let page = self.fat[(c / FAT_PER_CLUSTER) as usize] * 2 + (c % FAT_PER_CLUSTER) / 128;
        (page, 4 * (c as usize % 128))
    }
    fn link(&self, c: u32) -> u32 {
        let (p, b) = self.link_addr(c);
        let a = p as usize * RAW_PAGE + b;
        u32::from_le_bytes(self.card.data[a..a + 4].try_into().unwrap())
    }
    fn set(&mut self, c: u32, value: u32) {
        let (p, b) = self.link_addr(c);
        let mut data = self.page(p);
        data[b..b + 4].copy_from_slice(&value.to_le_bytes());
        self.card.write_page(p, &data).unwrap();
    }
    fn page(&self, p: u32) -> [u8; PAGE] {
        let o = p as usize * RAW_PAGE;
        self.card.data[o..o + PAGE].try_into().unwrap()
    }
    fn abs(&self, c: u32) -> u32 {
        self.sb.alloc_offset + c
    }
    pub fn free(&self) -> usize {
        (0..self.sb.alloc_end)
            .filter(|&i| self.link(i) == FAT_FREE)
            .count()
    }
    fn grow(&mut self, chain: &mut Vec<u32>, n: usize) -> ResultMc<()> {
        if n > self.sb.alloc_end as usize {
            return Err(FULL);
        }
        let free: Vec<_> = (0..self.sb.alloc_end)
            .filter(|&i| self.link(i) == FAT_FREE)
            .take(n)
            .collect();
        if free.len() != n {
            return Err(FULL);
        }
        for c in free {
            self.set(c, FAT_END);
            self.card.write_cluster(self.abs(c), &[]);
            if let Some(&prev) = chain.last() {
                self.set(prev, FAT_USED | c)
            }
            chain.push(c);
        }
        Ok(())
    }
    fn write_entry(&mut self, p: u32, e: &DirEntry) -> ResultMc<()> {
        self.card.write_page(p, &e.to_bytes()).map_err(|_| INVALID)
    }
    fn root(&self) -> (u32, DirEntry) {
        let p = self.abs(self.sb.rootdir_cluster) * 2;
        (p, DirEntry::parse(&self.page(p)))
    }
    fn entries(&self, dir: &DirEntry) -> ResultMc<Vec<(u32, DirEntry)>> {
        if !dir.is_dir() {
            return Err(MISSING);
        }
        let chain = self.chain(dir.cluster)?;
        if dir.length < 2 || dir.length as usize > chain.len() * 2 {
            return Err(INVALID);
        }
        Ok((0..dir.length)
            .map(|i| {
                let p = self.abs(chain[i as usize / 2]) * 2 + i % 2;
                (p, DirEntry::parse(&self.page(p)))
            })
            .collect())
    }
    pub fn find(&self, path: &str) -> ResultMc<(u32, DirEntry)> {
        let mut at = self.root();
        for part in path.split('/').filter(|s| !s.is_empty()) {
            if part == "." || part == ".." {
                return Err(DENIED);
            }
            at = self
                .entries(&at.1)?
                .into_iter()
                .skip(2)
                .find(|(_, e)| e.exists() && e.name == part)
                .ok_or(MISSING)?;
        }
        Ok(at)
    }
    pub fn list(&self, path: &str) -> ResultMc<Vec<DirEntry>> {
        let (_, e) = self.find(path)?;
        Ok(self
            .entries(&e)?
            .into_iter()
            .filter_map(|(_, e)| e.exists().then_some(e))
            .collect())
    }
    pub fn create(&mut self, path: &str, dir: bool) -> ResultMc<()> {
        let (parent, name) = path.rsplit_once('/').unwrap_or(("", path));
        if name.is_empty() || name.len() > 31 || name == "." || name == ".." {
            return Err(DENIED);
        }
        let (pp, mut d) = self.find(parent)?;
        let entries = self.entries(&d)?;
        if entries.iter().any(|(_, e)| e.exists() && e.name == name) {
            return Err(DENIED);
        }
        let i = entries
            .iter()
            .skip(2)
            .position(|(_, e)| !e.exists())
            .map_or(entries.len(), |i| i + 2);
        let mut chain = self.chain(d.cluster)?;
        let more = i / 2 == chain.len();
        if self.free() < dir as usize + more as usize {
            return Err(FULL);
        }
        if more {
            self.grow(&mut chain, 1)?;
        }
        let mut new = DirEntry {
            mode: if dir { ROOT_DOT_MODE } else { 0x8497 },
            length: 0,
            created: self.clock,
            modified: self.clock,
            cluster: FAT_END,
            dir_entry: 0,
            attr: 0,
            name: name.into(),
        };
        if dir {
            let mut child = vec![];
            self.grow(&mut child, 1)?;
            new.cluster = child[0];
            new.length = 2;
            let first = self.abs(new.cluster) * 2;
            let dot = DirEntry {
                cluster: d.cluster,
                dir_entry: i as u32,
                name: ".".into(),
                ..new.clone()
            };
            let up = &entries[0].1;
            let back = DirEntry {
                mode: ROOT_DOTDOT_MODE,
                name: "..".into(),
                length: 0,
                cluster: up.cluster,
                dir_entry: up.dir_entry,
                ..new.clone()
            };
            self.write_entry(first, &dot)?;
            self.write_entry(first + 1, &back)?;
        }
        self.write_entry(self.abs(chain[i / 2]) * 2 + (i % 2) as u32, &new)?;
        d.length = d.length.max(i as u32 + 1);
        d.modified = self.clock;
        self.write_entry(pp, &d)
    }
    pub fn remove(&mut self, path: &str) -> ResultMc<()> {
        let (p, mut e) = self.find(path)?;
        if p == self.root().0 {
            return Err(DENIED);
        }
        if e.is_dir() && self.entries(&e)?.iter().skip(2).any(|(_, e)| e.exists()) {
            return Err(-6);
        }
        for c in self.chain(e.cluster)? {
            self.set(c, FAT_FREE)
        }
        e.mode &= !MODE_EXISTS;
        self.write_entry(p, &e)
    }
    /// libmc's set file information: `info` is a `sceMcTblGetDir` (64
    /// bytes, libmc-common.h); `flags` selects the creation time (1), the
    /// modification time (2), the attributes (4) and the name (0x10, the
    /// rename form).
    pub fn set_info(&mut self, path: &str, info: &[u8; 64], flags: u32) -> ResultMc<()> {
        let (p, mut e) = self.find(path)?;
        if p == self.root().0 {
            return Err(DENIED);
        }
        if flags & 1 != 0 {
            e.created = Timestamp::from_bytes(&info[0..8]);
        }
        if flags & 2 != 0 {
            e.modified = Timestamp::from_bytes(&info[8..16]);
        }
        if flags & 4 != 0 {
            let attr = u16::from_le_bytes([info[20], info[21]]);
            e.mode = (e.mode & !SETTABLE_MODE) | (attr & SETTABLE_MODE);
        }
        if flags & 0x10 != 0 {
            let raw = &info[32..64];
            let raw = &raw[..raw.iter().position(|&c| c == 0).unwrap_or(32)];
            let name = std::str::from_utf8(raw).map_err(|_| DENIED)?;
            if name.is_empty() || name.len() > 31 || name.contains('/') || name == "." || name == ".." {
                return Err(DENIED);
            }
            if name != e.name {
                let parent = path.rsplit_once('/').map_or("", |(d, _)| d);
                let (_, dir) = self.find(parent)?;
                if self.entries(&dir)?.iter().skip(2).any(|(_, x)| x.exists() && x.name == name) {
                    return Err(RENAME_TAKEN);
                }
                e.name = name.to_string();
            }
        }
        self.write_entry(p, &e)
    }

    pub fn read(&self, path: &str, pos: usize, len: usize) -> ResultMc<Vec<u8>> {
        let (_, e) = self.find(path)?;
        if e.is_dir() {
            return Err(DENIED);
        }
        let chain = self.chain(e.cluster)?;
        if e.length as usize > chain.len() * CLUSTER {
            return Err(INVALID);
        }
        let mut out = vec![];
        let mut at = pos;
        let end = pos.saturating_add(len).min(e.length as usize);
        while at < end {
            let page = self.abs(chain[at / CLUSTER]) * 2 + ((at / PAGE) & 1) as u32;
            let n = (end - at).min(PAGE - at % PAGE);
            out.extend_from_slice(&self.page(page)[at % PAGE..at % PAGE + n]);
            at += n;
        }
        Ok(out)
    }
    pub fn write(&mut self, path: &str, pos: usize, data: &[u8]) -> ResultMc<()> {
        let (p, mut e) = self.find(path)?;
        if e.is_dir() || e.mode & MODE_WRITE == 0 {
            return Err(DENIED);
        }
        let end = pos.checked_add(data.len()).ok_or(FULL)?;
        let mut chain = self.chain(e.cluster)?;
        let extra = end.div_ceil(CLUSTER).saturating_sub(chain.len());
        self.grow(&mut chain, extra)?;
        let mut at = pos.min(e.length as usize);
        while at < end {
            let page = self.abs(chain[at / CLUSTER]) * 2 + ((at / PAGE) & 1) as u32;
            let mut b = self.page(page);
            let next = end.min(at + PAGE - at % PAGE);
            let dst = &mut b[at % PAGE..at % PAGE + next - at];
            let skip = (pos.saturating_sub(at)).min(dst.len());
            dst[..skip].fill(0);
            if next > pos {
                dst[skip..].copy_from_slice(&data[at.saturating_sub(pos)..next - pos])
            }
            self.card.write_page(page, &b).map_err(|_| INVALID)?;
            at = next;
        }
        e.cluster = chain.first().copied().unwrap_or(FAT_END);
        e.length = e.length.max(end as u32);
        e.modified = self.clock;
        self.write_entry(p, &e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_overwrite_holes_full_volume_and_reused_directory_slot() {
        let clock = Timestamp::default();
        let mut card = Card::formatted(clock);
        let mut fs = Volume::mount(&mut card, clock).unwrap();
        fs.create("/SAVE", true).unwrap();
        fs.create("/SAVE/slot", false).unwrap();
        fs.write("/SAVE/slot", 1021, b"initial").unwrap();
        fs.write("/SAVE/slot", 1023, b"AB").unwrap();
        let contents = fs.read("/SAVE/slot", 0, usize::MAX).unwrap();
        assert_eq!(&contents[..1021], &[0; 1021]);
        assert_eq!(&contents[1021..], b"inABial");
        let free = fs.free();
        assert_eq!(fs.remove("/SAVE"), Err(-6));
        assert_eq!(
            fs.write("/SAVE/slot", CLUSTERS as usize * CLUSTER, b"x"),
            Err(FULL)
        );
        assert_eq!(fs.free(), free);
        assert_eq!(fs.read("/SAVE/slot", 0, usize::MAX).unwrap(), contents);
        fs.remove("/SAVE/slot").unwrap();
        fs.create("/SAVE/new", false).unwrap();
        assert_eq!(fs.find("/SAVE").unwrap().1.length, 3);
        assert_eq!(fs.free(), free + 2);
    }

    #[test]
    fn invalid_fat_loop_cannot_free_the_root() {
        let clock = Timestamp::default();
        let mut card = Card::formatted(clock);
        let mut fs = Volume::mount(&mut card, clock).unwrap();
        fs.create("/slot", false).unwrap();
        fs.write("/slot", 0, b"test").unwrap();
        let c = fs.find("/slot").unwrap().1.cluster;
        fs.set(c, FAT_USED | c);
        assert_eq!(fs.remove("/slot"), Err(INVALID));
        assert_eq!(fs.read("/slot", 0, 4), Err(INVALID));
        assert_eq!(fs.link(c), FAT_USED | c);
        assert!(fs.find("/slot").is_ok());
    }
}
