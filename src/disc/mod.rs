//! Disc images for the CDVD drive: plain ISO (2048-byte sectors or raw
//! 2352), CUE + BIN, Alcohol MDS + MDF / ISO, a lone BIN, or a folder
//! holding one of these. On top of the sectors: the ISO 9660 file system
//! (ECMA-119) and SYSTEM.CNF.
//!
//! Files are opened read-only and kept open; nothing is cached between
//! `Disc`s.
//!
//! Media type rule ([`Disc::is_dvd`]):
//! 1. An MDS says it: medium type 0x10 and up is a DVD.
//! 2. An image with raw 2352 / 2336-byte sectors or audio tracks (CUE,
//!    raw BIN / ISO) is a CD — DVDs have no such sectors.
//! 3. A 2048-byte image is a DVD when its volume recognition sequence
//!    (sectors 16..32) carries a UDF "NSR02" / "NSR03" descriptor (PS2
//!    DVDs are UDF / ISO 9660 bridge discs; PS2 CDs are plain ISO 9660)
//!    or when it is larger than the biggest CD ([`CD_MAX_SECTORS`]).
//!
//! Layer break rule ([`Disc::layer_break`]): the MDS's physical format
//! information when it says two layers; otherwise, for a DVD larger than
//! a single layer ([`DVD5_MAX_SECTORS`]), the LBA `b` of layer 1, found
//! as the sector `b + 16` holding a second ISO 9660 primary volume
//! descriptor whose volume space size is `sectors - b`. PS2 dual-layer
//! discs are mastered with such a descriptor at the start of layer 1
//! (measured on Rogue Galaxy: break 2061888, descriptor at 2061904).
//! The search starts at the first volume's size and moves outwards.

pub mod cdsector;
pub mod image;
mod iso9660;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub use iso9660::{DirEntry, Extent, FileEntry, SystemCnf};

use cdsector::RAW;
use image::{Image, Layout, Track};

/// Assumption: the largest CD image (80-minute disc, 359 849 sectors,
/// rounded up). A 2048-byte image above it can only be a DVD.
pub const CD_MAX_SECTORS: u32 = 360_000;

/// Sectors of a single-layer DVD (4.7 GB). Only images above it are
/// searched for a layer break when the container does not give one.
pub const DVD5_MAX_SECTORS: u32 = 2_295_104;

/// Assumption: how far (in sectors) from the first volume's end the
/// layer-1 descriptor is searched for.
const LAYER_SEARCH_WINDOW: u32 = 0x40000;
/// Sectors read per step of the layer search.
const LAYER_SEARCH_CHUNK: u32 = 64;

/// Extensions recognized as images when a folder is opened, in order of
/// preference (descriptors first: they say what the data file is).
/// Assumption: with several images of one kind (multi-disc sets) the
/// first by name wins ("(Disc 1)" before "(Disc 2)").
const FOLDER_PREFERENCE: &[&str] = &["cue", "mds", "iso", "bin", "img", "mdf"];

/// An opened disc image.
pub struct Disc {
    path: PathBuf,
    files: Vec<File>,
    tracks: Vec<Track>,
    sectors: u32,
    dvd: bool,
    layer_break: Option<u32>,
    scratch: Vec<u8>,
}

impl std::fmt::Debug for Disc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Disc")
            .field("path", &self.path)
            .field("sectors", &self.sectors)
            .field("dvd", &self.dvd)
            .field("layer_break", &self.layer_break)
            .field("tracks", &self.tracks)
            .finish()
    }
}

/// Picks the image inside a folder.
fn pick_in_folder(dir: &Path) -> Result<PathBuf, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    for want in FOLDER_PREFERENCE {
        let hit = files.iter().find(|p| {
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase());
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            ext.as_deref() == Some(want) && !name.starts_with('.')
        });
        if let Some(p) = hit {
            return Ok(p.clone());
        }
    }
    Err(format!("{}: no disc image in this folder", dir.display()))
}

impl Disc {
    /// Opens an image file or a folder holding one.
    pub fn open(path: &Path) -> Result<Disc, String> {
        if path.is_dir() {
            return Disc::open(&pick_in_folder(path)?);
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let img = match ext.as_str() {
            "cue" => image::open_cue(path)?,
            "mds" => image::open_mds(path)?,
            "mdf" => match image::find_ci(
                path.parent().unwrap_or(Path::new(".")),
                &format!(
                    "{}.mds",
                    path.file_stem().and_then(|s| s.to_str()).unwrap_or("")
                ),
            ) {
                Some(mds) => image::open_mds(&mds)?,
                None => image::open_plain(path)?,
            },
            "iso" | "bin" | "img" => image::open_plain(path)?,
            _ => return Err(format!("{}: unsupported disc image type", path.display())),
        };
        Disc::from_image(path, img)
    }

    fn from_image(path: &Path, img: Image) -> Result<Disc, String> {
        let mut files = Vec::new();
        for p in &img.files {
            files.push(File::open(p).map_err(|e| format!("{}: {e}", p.display()))?);
        }
        let sectors = img
            .tracks
            .iter()
            .map(|t| t.start + t.count)
            .max()
            .unwrap_or(0);
        let mut disc = Disc {
            path: path.to_path_buf(),
            files,
            tracks: img.tracks,
            sectors,
            dvd: false,
            layer_break: None,
            scratch: vec![0; RAW + 96],
        };
        disc.dvd = match img.mds_media {
            Some(m) => m >= image::MDS_FIRST_DVD_TYPE,
            None if disc.tracks.iter().any(|t| t.layout != Layout::User2048) => false,
            None => disc.has_udf() || sectors > CD_MAX_SECTORS,
        };
        disc.layer_break = match img.mds_layer_break {
            Some(b) => Some(b),
            None if disc.dvd && sectors > DVD5_MAX_SECTORS => disc.find_layer_break(),
            None => None,
        };
        Ok(disc)
    }

    /// The path the disc was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Sectors on the disc (the end of the last track).
    pub fn sectors(&self) -> u32 {
        self.sectors
    }

    pub fn is_dvd(&self) -> bool {
        self.dvd
    }

    /// LBA of the first sector of layer 1 on a dual-layer DVD.
    pub fn layer_break(&self) -> Option<u32> {
        self.layer_break
    }

    /// Track numbers and start LBAs (for the drive's TOC).
    pub fn tracks(&self) -> impl Iterator<Item = (u8, u32, bool)> + '_ {
        self.tracks
            .iter()
            .map(|t| (t.number, t.start, t.layout == Layout::Audio))
    }

    fn track_of(&self, lba: u32) -> Option<usize> {
        self.tracks
            .iter()
            .position(|t| lba >= t.start && lba - t.start < t.count)
    }

    /// Reads `n` payload bytes of a stored sector into the scratch buffer.
    fn load(&mut self, ti: usize, lba: u32) -> Result<(), String> {
        let t = &self.tracks[ti];
        let n = t.layout.payload();
        let off = t.offset + (lba - t.start) as u64 * t.stride as u64;
        let f = &mut self.files[t.file];
        f.seek(SeekFrom::Start(off))
            .and_then(|_| f.read_exact(&mut self.scratch[..n]))
            .map_err(|e| format!("sector {lba}: {e}"))
    }

    /// Reads the 2048 bytes of user data of one sector. Sectors inside
    /// the disc but outside every track (CUE pregaps) read as zeros.
    pub fn read_sector(&mut self, lba: u32, buf: &mut [u8; 2048]) -> Result<(), String> {
        if lba >= self.sectors {
            return Err(format!("sector {lba} past the end ({})", self.sectors));
        }
        let Some(ti) = self.track_of(lba) else {
            buf.fill(0);
            return Ok(());
        };
        self.load(ti, lba)?;
        let off = match self.tracks[ti].layout {
            Layout::User2048 => 0,
            Layout::Raw2336 => 8,
            Layout::Audio => return Err(format!("sector {lba} is audio")),
            Layout::Raw2352 => match cdsector::user_offset(&self.scratch) {
                Some(o) => o,
                None => {
                    buf.fill(0);
                    return Ok(());
                }
            },
        };
        buf.copy_from_slice(&self.scratch[off..off + 2048]);
        Ok(())
    }

    /// Reads `count` consecutive sectors of user data into `out`
    /// (`count * 2048` bytes); one file read when the run is stored as
    /// plain 2048-byte sectors.
    pub fn read_sectors(&mut self, lba: u32, count: u32, out: &mut [u8]) -> Result<(), String> {
        if out.len() < count as usize * 2048 {
            return Err("buffer too small".into());
        }
        let mut done = 0u32;
        while done < count {
            let cur = lba + done;
            if let Some(ti) = self.track_of(cur) {
                let t = &self.tracks[ti];
                if t.layout == Layout::User2048 && t.stride == 2048 {
                    let run = (t.start + t.count - cur).min(count - done);
                    let off = t.offset + (cur - t.start) as u64 * 2048;
                    let dst = &mut out[done as usize * 2048..(done + run) as usize * 2048];
                    let f = &mut self.files[t.file];
                    f.seek(SeekFrom::Start(off))
                        .and_then(|_| f.read_exact(dst))
                        .map_err(|e| format!("sector {cur}: {e}"))?;
                    done += run;
                    continue;
                }
            }
            let mut one = [0u8; 2048];
            self.read_sector(cur, &mut one)?;
            out[done as usize * 2048..(done as usize + 1) * 2048].copy_from_slice(&one);
            done += 1;
        }
        Ok(())
    }

    /// Reads one sector in a CDVD read mode: `size` = 2048 (user data),
    /// 2328 (everything after sync, header and subheader: bytes
    /// 24..2352), 2340 (everything after the sync: bytes 12..2352) or
    /// 2352 (the whole sector).
    ///
    /// Images without the full sector (2048-byte ISO, DVD) get one
    /// synthesized as a mode 2 form 1 sector with [`cdsector::SYNTH_SUBHEADER`],
    /// EDC and P / Q parity; 2336-byte images get sync and header added.
    /// Assumption: DVD images answer the CD raw modes the same way (the
    /// drive's DVD raw format is not modelled).
    pub fn read_raw(&mut self, lba: u32, size: usize, buf: &mut [u8]) -> Result<(), String> {
        let range = match size {
            2048 => {
                let mut b = [0u8; 2048];
                self.read_sector(lba, &mut b)?;
                buf.get_mut(..2048)
                    .ok_or("buffer too small")?
                    .copy_from_slice(&b);
                return Ok(());
            }
            2328 => 24..RAW,
            2340 => 12..RAW,
            2352 => 0..RAW,
            _ => return Err(format!("unsupported raw read size {size}")),
        };
        if buf.len() < size {
            return Err("buffer too small".into());
        }
        if lba >= self.sectors {
            return Err(format!("sector {lba} past the end ({})", self.sectors));
        }
        let full: [u8; RAW] = match self.track_of(lba) {
            None => [0u8; RAW],
            Some(ti) => {
                self.load(ti, lba)?;
                match self.tracks[ti].layout {
                    Layout::Raw2352 | Layout::Audio => self.scratch[..RAW].try_into().unwrap(),
                    Layout::Raw2336 => cdsector::mode2_from_2336(lba, &self.scratch[..2336]),
                    Layout::User2048 => {
                        let data: [u8; 2048] = self.scratch[..2048].try_into().unwrap();
                        cdsector::mode2_form1(lba, cdsector::SYNTH_SUBHEADER, &data)
                    }
                }
            }
        };
        buf[..size].copy_from_slice(&full[range]);
        Ok(())
    }

    /// True when sectors 16..32 hold a UDF NSR descriptor.
    fn has_udf(&mut self) -> bool {
        let mut b = [0u8; 2048];
        (16..32.min(self.sectors)).any(|s| {
            self.read_sector(s, &mut b).is_ok() && (&b[1..6] == b"NSR02" || &b[1..6] == b"NSR03")
        })
    }

    /// Searches for layer 1's volume descriptor (see the module docs).
    fn find_layer_break(&mut self) -> Option<u32> {
        let mut pvd = [0u8; 2048];
        self.read_sector(16, &mut pvd).ok()?;
        if !iso9660::is_pvd(&pvd) {
            return None;
        }
        let v0 = iso9660::volume_space_size(&pvd);
        let total = self.sectors;
        let mut chunk = vec![0u8; (LAYER_SEARCH_CHUNK * 2048) as usize];
        let mut check = |disc: &mut Disc, first: u32| -> Option<u32> {
            let first = first.max(17);
            if first >= total {
                return None;
            }
            let n = LAYER_SEARCH_CHUNK.min(total - first);
            disc.read_sectors(first, n, &mut chunk).ok()?;
            for i in 0..n {
                let s = &chunk[(i * 2048) as usize..((i + 1) * 2048) as usize];
                let at = first + i;
                if iso9660::is_pvd(s)
                    && at >= 16
                    && at - 16 + iso9660::volume_space_size(s) == total
                {
                    return Some(at - 16);
                }
            }
            None
        };
        let centre = v0.min(total);
        let mut d = 0;
        while d < LAYER_SEARCH_WINDOW {
            if let Some(b) = check(self, centre + d) {
                return Some(b);
            }
            if centre > d + LAYER_SEARCH_CHUNK {
                if let Some(b) = check(self, centre - d - LAYER_SEARCH_CHUNK) {
                    return Some(b);
                }
            }
            d += LAYER_SEARCH_CHUNK;
        }
        None
    }
}

#[cfg(test)]
mod tests;
