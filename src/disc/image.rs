//! Image containers: plain 2048 / raw 2352 images, CUE sheets and
//! Alcohol 120% MDS descriptors. Each one is turned into a list of
//! [`Track`]s that map disc LBAs onto byte ranges of the data files.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::cdsector::{RAW, SYNC};

/// How a track's sectors are stored in its file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// 2048 bytes of user data per sector (ISO, MODE1/2048, DVD).
    User2048,
    /// Full 2352-byte data sectors (sync + header [+ subheader]); the
    /// mode byte of each sector says where the user data starts.
    Raw2352,
    /// Mode 2 sectors without sync and header (subheader first).
    Raw2336,
    /// CD-DA audio, 2352 bytes of samples.
    Audio,
}

impl Layout {
    /// Bytes of one sector's payload in the file (without subchannel).
    pub fn payload(self) -> usize {
        match self {
            Layout::User2048 => 2048,
            Layout::Raw2336 => 2336,
            Layout::Raw2352 | Layout::Audio => RAW,
        }
    }
}

/// A run of sectors stored contiguously in one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Track {
    /// Track number (1..=99).
    pub number: u8,
    /// First disc LBA.
    pub start: u32,
    /// Sectors stored.
    pub count: u32,
    /// Index into [`Image::files`].
    pub file: usize,
    /// Byte offset of the first sector in the file.
    pub offset: u64,
    /// Bytes per sector in the file (payload + any subchannel data).
    pub stride: u32,
    pub layout: Layout,
}

/// What a container describes.
#[derive(Debug, Default)]
pub struct Image {
    pub files: Vec<PathBuf>,
    pub tracks: Vec<Track>,
    /// MDS medium type when the image came from an MDS.
    pub mds_media: Option<u16>,
    /// Layer break from the MDS's DVD physical format information.
    pub mds_layer_break: Option<u32>,
}

fn file_len(p: &Path) -> Result<u64, String> {
    std::fs::metadata(p)
        .map(|m| m.len())
        .map_err(|e| format!("{}: {e}", p.display()))
}

fn read_at(f: &mut File, off: u64, buf: &mut [u8]) -> bool {
    f.seek(SeekFrom::Start(off)).is_ok() && f.read_exact(buf).is_ok()
}

fn has_sync(f: &mut File, off: u64) -> bool {
    let mut b = [0u8; 12];
    read_at(f, off, &mut b) && b == SYNC
}

/// A file found in `dir` by name, ignoring case.
pub fn find_ci(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    let lower = name.to_ascii_lowercase();
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.to_ascii_lowercase())
                    == Some(lower.clone())
        })
}

/// A sibling of `path` with the same stem and one of `exts` (any case).
fn sibling(path: &Path, exts: &[&str]) -> Option<PathBuf> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let stem = path.file_stem()?.to_str()?;
    exts.iter()
        .find_map(|e| find_ci(dir, &format!("{stem}.{e}")))
}

/// A plain image (`.iso`, `.bin`, `.img`, a lone `.mdf`): one track.
/// Raw sectors are recognized by the sync pattern at sector 0 or 16
/// with a whole number of 2352 (or 2448, with subchannel) byte sectors;
/// anything else is 2048-byte user data.
pub fn open_plain(path: &Path) -> Result<Image, String> {
    let len = file_len(path)?;
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut layout = Layout::User2048;
    let mut stride = 2048u32;
    for s in [RAW as u32, RAW as u32 + 96] {
        if len % s as u64 == 0 && (has_sync(&mut f, 0) || has_sync(&mut f, 16 * s as u64)) {
            layout = Layout::Raw2352;
            stride = s;
            break;
        }
    }
    let count = (len / stride as u64) as u32;
    if count == 0 {
        return Err(format!("{}: image is empty", path.display()));
    }
    Ok(Image {
        files: vec![path.to_path_buf()],
        tracks: vec![Track {
            number: 1,
            start: 0,
            count,
            file: 0,
            offset: 0,
            stride,
            layout,
        }],
        ..Image::default()
    })
}

// ---------------------------------------------------------------- CUE

/// Splits a CUE line into words; double quotes group words.
fn cue_words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut any = false;
    for c in line.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                any = true;
            }
            c if c.is_whitespace() && !quoted => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            c => {
                cur.push(c);
                any = true;
            }
        }
    }
    if any {
        out.push(cur);
    }
    out
}

fn cue_msf(s: &str) -> Result<u32, String> {
    let p: Vec<&str> = s.split(':').collect();
    if p.len() != 3 {
        return Err(format!("bad CUE time {s}"));
    }
    let n = |x: &str| {
        x.trim()
            .parse::<u32>()
            .map_err(|_| format!("bad CUE time {s}"))
    };
    Ok((n(p[0])? * 60 + n(p[1])?) * 75 + n(p[2])?)
}

fn cue_layout(kind: &str) -> Result<(Layout, u32), String> {
    Ok(match kind.to_ascii_uppercase().as_str() {
        "MODE1/2048" | "MODE2/2048" => (Layout::User2048, 2048),
        "MODE1/2352" | "MODE2/2352" => (Layout::Raw2352, 2352),
        "MODE2/2336" => (Layout::Raw2336, 2336),
        "AUDIO" => (Layout::Audio, 2352),
        "CDG" => (Layout::Audio, 2448),
        other => return Err(format!("unsupported CUE track type {other}")),
    })
}

/// One TRACK of a CUE sheet before the LBAs are laid out.
struct CueTrack {
    number: u8,
    file: usize,
    layout: Layout,
    stride: u32,
    /// INDEX 01 in sectors from the start of the file.
    index1: Option<u32>,
    /// PREGAP sectors (not stored in the file).
    pregap: u32,
}

/// Parses a CUE sheet's text. `resolve` maps a FILE name to a path.
pub fn parse_cue(
    text: &str,
    mut resolve: impl FnMut(&str) -> Result<PathBuf, String>,
    mut size_of: impl FnMut(&Path) -> Result<u64, String>,
) -> Result<Image, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut raw: Vec<CueTrack> = Vec::new();
    for line in text.lines() {
        let w = cue_words(line);
        let Some(cmd) = w.first() else { continue };
        match cmd.to_ascii_uppercase().as_str() {
            "FILE" => {
                let name = w.get(1).ok_or("CUE FILE without a name")?;
                files.push(resolve(name)?);
            }
            "TRACK" => {
                if files.is_empty() {
                    return Err("CUE TRACK before FILE".into());
                }
                let number = w
                    .get(1)
                    .and_then(|n| n.parse::<u8>().ok())
                    .ok_or("bad CUE TRACK number")?;
                let (layout, stride) = cue_layout(w.get(2).ok_or("CUE TRACK without a type")?)?;
                raw.push(CueTrack {
                    number,
                    file: files.len() - 1,
                    layout,
                    stride,
                    index1: None,
                    pregap: 0,
                });
            }
            "INDEX" => {
                let t = raw.last_mut().ok_or("CUE INDEX before TRACK")?;
                let idx = w
                    .get(1)
                    .and_then(|n| n.parse::<u32>().ok())
                    .ok_or("bad CUE INDEX")?;
                if idx == 1 {
                    t.index1 = Some(cue_msf(w.get(2).ok_or("CUE INDEX without a time")?)?);
                }
            }
            "PREGAP" => {
                let t = raw.last_mut().ok_or("CUE PREGAP before TRACK")?;
                t.pregap = cue_msf(w.get(1).ok_or("CUE PREGAP without a time")?)?;
            }
            _ => {}
        }
    }
    if raw.is_empty() {
        return Err("CUE sheet has no tracks".into());
    }
    let mut tracks = Vec::new();
    let mut base = 0u32; // disc LBA of the current file's first sector
    let mut gaps = 0u32; // PREGAP sectors inserted so far
    for fi in 0..files.len() {
        let len = size_of(&files[fi])?;
        let in_file: Vec<&CueTrack> = raw.iter().filter(|t| t.file == fi).collect();
        // Byte offsets: walk the tracks, each sector between two INDEX 01
        // marks stored at the earlier track's stride.
        let mut offset = 0u64;
        let mut prev_index = 0u32;
        let mut prev_stride = in_file.first().map(|t| t.stride).unwrap_or(2352);
        let mut file_sectors = 0u32;
        for (k, t) in in_file.iter().enumerate() {
            let i1 = t
                .index1
                .ok_or_else(|| format!("CUE track {} has no INDEX 01", t.number))?;
            if i1 < prev_index {
                return Err("CUE INDEX times go backwards".into());
            }
            offset += (i1 - prev_index) as u64 * prev_stride as u64;
            gaps += t.pregap;
            let count = match in_file.get(k + 1) {
                Some(n) => n.index1.unwrap_or(i1).saturating_sub(i1),
                None => (len.saturating_sub(offset) / t.stride as u64) as u32,
            };
            tracks.push(Track {
                number: t.number,
                start: base + gaps + i1,
                count,
                file: fi,
                offset,
                stride: t.stride,
                layout: t.layout,
            });
            prev_index = i1;
            prev_stride = t.stride;
            file_sectors = i1 + count;
        }
        base += file_sectors;
    }
    Ok(Image {
        files,
        tracks,
        ..Image::default()
    })
}

pub fn open_cue(path: &Path) -> Result<Image, String> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&text);
    let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    parse_cue(
        &text,
        |name| {
            let file_name = Path::new(name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(name);
            find_ci(&dir, name)
                .or_else(|| find_ci(&dir, file_name))
                .or_else(|| sibling(path, &["bin", "img", "iso"]))
                .ok_or_else(|| format!("CUE: data file {name} not found"))
        },
        |p| file_len(p),
    )
}

// ---------------------------------------------------------------- MDS
//
// Layout of the Alcohol 120% descriptor (version 1.x), little-endian:
//
// header (0x58 bytes)
//   0x00 "MEDIA DESCRIPTOR"     0x10 version (2 bytes)
//   0x12 u16 medium type        0x14 u16 session count
//   0x40 u32 disc-structure offset (DVD; 0 = none)
//   0x50 u32 session blocks offset
// session block (0x18 bytes)
//   0x00 i32 start sector       0x04 i32 end sector
//   0x08 u16 session number     0x0A u8 block count  0x0B u8 lead-in blocks
//   0x0C u16 first track        0x0E u16 last track
//   0x14 u32 track blocks offset
// track block (0x50 bytes)
//   0x00 u8 mode                0x01 u8 subchannel mode (8 = 96 bytes)
//   0x02 u8 ADR/control         0x04 u8 point (track number, 0xA0+ = TOC)
//   0x0C u32 extra offset (CD: -> {u32 pregap, u32 length};
//                              DVD: the track length itself)
//   0x10 u16 sector size        0x24 u32 start sector
//   0x28 u64 start offset in the data file
//   0x30 u32 file count         0x34 u32 file block offset
// file block (0x10 bytes)
//   0x00 u32 name offset        0x04 u8 0 = 8-bit, 1 = UTF-16 name
// DVD disc structures: per layer u32 + 2048 bytes DMI + 2048 bytes
// physical format information (PFI).

const MDS_MAGIC: &[u8; 16] = b"MEDIA DESCRIPTOR";
const MDS_TRACK_BLOCK: usize = 0x50;
const MDS_SESSION_BLOCK: usize = 0x18;
/// Medium types from 0x10 on are DVDs (0x10 DVD-ROM, 0x12 DVD-R, ...).
pub const MDS_FIRST_DVD_TYPE: u16 = 0x10;
/// Start PSN of the data zone on a DVD (physical sector of LBA 0).
const DVD_DATA_START_PSN: u32 = 0x30000;

fn u16le(b: &[u8], o: usize) -> Result<u16, String> {
    b.get(o..o + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| "MDS truncated".to_string())
}
fn u32le(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "MDS truncated".to_string())
}
fn u64le(b: &[u8], o: usize) -> Result<u64, String> {
    b.get(o..o + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "MDS truncated".to_string())
}

fn mds_name(b: &[u8], file_block: usize) -> Result<String, String> {
    let off = u32le(b, file_block)? as usize;
    let wide = *b.get(file_block + 4).ok_or("MDS truncated")? != 0;
    let tail = b.get(off..).ok_or("MDS file name out of range")?;
    Ok(if wide {
        let units: Vec<u16> = tail
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
        String::from_utf8_lossy(&tail[..end]).into_owned()
    })
}

/// Layer break from DVD physical format information: number of layers
/// in byte 2 bits 5-6 (0 = one layer), data start PSN in bytes 4-7 and
/// the end PSN of layer 0 in bytes 12-15 (big-endian). Layer 1 starts at
/// LBA `end0 - start + 1` (opposite track path, as PS2 dual-layer discs
/// are mastered; for a parallel path the same formula gives the size of
/// layer 0, which is also where layer 1's data begins in the image).
pub fn pfi_layer_break(pfi: &[u8]) -> Option<u32> {
    if pfi.len() < 16 || (pfi[2] >> 5) & 3 == 0 {
        return None;
    }
    let be = |o: usize| u32::from_be_bytes(pfi[o..o + 4].try_into().unwrap());
    let start = match be(4) {
        0 => DVD_DATA_START_PSN,
        s => s,
    };
    let end0 = be(12);
    (end0 >= start).then(|| end0 - start + 1)
}

/// Parses an MDS descriptor. `resolve` maps a file name from the MDS to
/// a path (it handles the "*.ext" shorthand and missing files).
pub fn parse_mds(
    b: &[u8],
    mut resolve: impl FnMut(&str) -> Result<PathBuf, String>,
) -> Result<Image, String> {
    if b.len() < 0x58 || &b[..16] != MDS_MAGIC {
        return Err("not an MDS file".into());
    }
    if b[16] != 1 {
        return Err(format!("unsupported MDS version {}.{}", b[16], b[17]));
    }
    let media = u16le(b, 0x12)?;
    let sessions = u16le(b, 0x14)? as usize;
    let structs = u32le(b, 0x40)? as usize;
    let sess_off = u32le(b, 0x50)? as usize;
    let dvd = media >= MDS_FIRST_DVD_TYPE;
    let mut img = Image {
        mds_media: Some(media),
        ..Image::default()
    };
    if dvd && structs != 0 {
        if let Some(pfi) = b.get(structs + 4 + 2048..structs + 4 + 4096) {
            img.mds_layer_break = pfi_layer_break(pfi);
        }
    }
    for s in 0..sessions {
        let so = sess_off + s * MDS_SESSION_BLOCK;
        let blocks = *b.get(so + 0x0A).ok_or("MDS truncated")? as usize;
        let track_off = u32le(b, so + 0x14)? as usize;
        for t in 0..blocks {
            let to = track_off + t * MDS_TRACK_BLOCK;
            let tb = b.get(to..to + MDS_TRACK_BLOCK).ok_or("MDS truncated")?;
            let point = tb[4];
            if point == 0 || point > 99 {
                continue; // TOC entries (A0 / A1 / A2)
            }
            let mode = tb[0];
            let sub = tb[1];
            let extra = u32le(b, to + 0x0C)?;
            let sector_size = u16le(b, to + 0x10)? as u32;
            let start = u32le(b, to + 0x24)?;
            let offset = u64le(b, to + 0x28)?;
            let nfiles = u32le(b, to + 0x30)?;
            let fblock = u32le(b, to + 0x34)? as usize;
            if nfiles == 0 {
                return Err(format!("MDS track {point} has no data file"));
            }
            let count = if dvd {
                extra
            } else {
                // {pregap, length} block.
                u32le(b, extra as usize + 4)?
            };
            let sub_bytes = if sub == 8 { 96 } else { 0 };
            let layout = match (mode & 0x0F, sector_size - sub_bytes) {
                (_, 2048) => Layout::User2048,
                (0x9, 2352) => Layout::Audio,
                (_, 2352) => Layout::Raw2352,
                (_, 2336) => Layout::Raw2336,
                (m, n) => {
                    return Err(format!(
                        "MDS track {point}: unsupported mode {m:#x} / {n} bytes"
                    ));
                }
            };
            let name = mds_name(b, fblock)?;
            let path = resolve(&name)?;
            let file = match img.files.iter().position(|p| *p == path) {
                Some(i) => i,
                None => {
                    img.files.push(path);
                    img.files.len() - 1
                }
            };
            img.tracks.push(Track {
                number: point,
                start,
                count,
                file,
                offset,
                stride: sector_size,
                layout,
            });
        }
    }
    if img.tracks.is_empty() {
        return Err("MDS has no tracks".into());
    }
    Ok(img)
}

pub fn open_mds(path: &Path) -> Result<Image, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    parse_mds(&b, |name| {
        let named = match name.strip_prefix('*') {
            // "*.mdf": the descriptor's own name with that extension.
            Some(ext) => {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                find_ci(&dir, &format!("{stem}{ext}"))
            }
            None => find_ci(&dir, name),
        };
        // Assumption: a descriptor whose data file was renamed (the name
        // inside no longer exists) uses the sibling with its own stem.
        named
            .or_else(|| sibling(path, &["mdf", "iso", "bin", "img"]))
            .ok_or_else(|| format!("MDS: data file {name} not found"))
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn no_size(_: &Path) -> Result<u64, String> {
        Ok(0)
    }

    #[test]
    fn cue_single_mode2_track() {
        let cue =
            "FILE \"Game (USA).bin\" BINARY\r\n  TRACK 01 MODE2/2352\r\n    INDEX 01 00:00:00\r\n";
        let img = parse_cue(cue, |n| Ok(PathBuf::from(n)), |_| Ok(2352 * 1000)).unwrap();
        assert_eq!(img.files, vec![PathBuf::from("Game (USA).bin")]);
        assert_eq!(
            img.tracks,
            vec![Track {
                number: 1,
                start: 0,
                count: 1000,
                file: 0,
                offset: 0,
                stride: 2352,
                layout: Layout::Raw2352
            }]
        );
    }

    #[test]
    fn cue_layouts_and_multi_track_offsets() {
        let cue = "REM x\nFILE a.bin BINARY\nTRACK 01 MODE1/2048\nINDEX 01 00:00:00\n\
                   TRACK 02 AUDIO\nINDEX 00 00:00:10\nINDEX 01 00:00:20\n\
                   FILE \"b c.bin\" BINARY\nTRACK 03 MODE2/2336\nPREGAP 00:02:00\nINDEX 01 00:00:00\n";
        let sizes = |p: &Path| {
            Ok(if p == Path::new("a.bin") {
                20 * 2048 + 30 * 2352
            } else {
                2336 * 5
            })
        };
        let img = parse_cue(cue, |n| Ok(PathBuf::from(n)), sizes).unwrap();
        assert_eq!(img.files.len(), 2);
        let t = &img.tracks;
        assert_eq!(
            (t[0].start, t[0].count, t[0].offset, t[0].layout),
            (0, 20, 0, Layout::User2048)
        );
        assert_eq!(
            (t[1].start, t[1].count, t[1].offset, t[1].layout),
            (20, 30, 20 * 2048, Layout::Audio)
        );
        assert_eq!(
            (t[2].start, t[2].count, t[2].offset, t[2].layout),
            (50 + 150, 5, 0, Layout::Raw2336)
        );
        assert_eq!(cue_layout("MODE1/2352").unwrap(), (Layout::Raw2352, 2352));
    }

    #[test]
    fn cue_errors() {
        assert!(parse_cue("TRACK 01 MODE1/2048\n", |n| Ok(PathBuf::from(n)), no_size).is_err());
        assert!(
            parse_cue(
                "FILE a BINARY\nTRACK 01 MODE9/1\n",
                |n| Ok(PathBuf::from(n)),
                no_size
            )
            .is_err()
        );
        assert!(
            parse_cue(
                "FILE a BINARY\nTRACK 01 MODE1/2048\n",
                |n| Ok(PathBuf::from(n)),
                no_size
            )
            .is_err()
        );
        assert!(parse_cue("", |n| Ok(PathBuf::from(n)), no_size).is_err());
        assert!(cue_msf("1:2").is_err());
        assert_eq!(cue_msf("01:02:03").unwrap(), (62 * 75) + 3);
    }

    /// Builds an MDS the way the format description lays it out.
    pub fn build_mds(
        dvd: bool,
        sector_size: u16,
        sub: u8,
        count: u32,
        name: &str,
        pfi: Option<[u8; 16]>,
    ) -> Vec<u8> {
        let mut b = vec![0u8; 0x58];
        b[..16].copy_from_slice(MDS_MAGIC);
        b[16] = 1;
        b[17] = 3;
        b[0x12..0x14].copy_from_slice(&(if dvd { 0x10u16 } else { 0 }).to_le_bytes());
        b[0x14..0x16].copy_from_slice(&1u16.to_le_bytes());
        b[0x50..0x54].copy_from_slice(&0x58u32.to_le_bytes());
        // session
        let mut s = vec![0u8; MDS_SESSION_BLOCK];
        s[0x0A] = if dvd { 1 } else { 4 };
        s[0x0C] = 1;
        s[0x0E] = 1;
        s[0x14..0x18].copy_from_slice(&0x70u32.to_le_bytes());
        b.extend_from_slice(&s);
        let ntracks = if dvd { 1 } else { 4 };
        let after_tracks = 0x70 + ntracks * MDS_TRACK_BLOCK;
        let extra_off = after_tracks;
        let file_off = extra_off + 8;
        let name_off = file_off + 16;
        let struct_off = name_off + name.len() + 1;
        if !dvd {
            for p in [0xA0u8, 0xA1, 0xA2] {
                let mut t = vec![0u8; MDS_TRACK_BLOCK];
                t[4] = p;
                b.extend_from_slice(&t);
            }
        }
        let mut t = vec![0u8; MDS_TRACK_BLOCK];
        t[0] = if dvd { 0x02 } else { 0xEC };
        t[1] = sub;
        t[4] = 1;
        let extra = if dvd { count } else { extra_off as u32 };
        t[0x0C..0x10].copy_from_slice(&extra.to_le_bytes());
        t[0x10..0x12].copy_from_slice(&sector_size.to_le_bytes());
        t[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
        t[0x34..0x38].copy_from_slice(&(file_off as u32).to_le_bytes());
        b.extend_from_slice(&t);
        let mut e = [0u8; 8];
        e[..4].copy_from_slice(&150u32.to_le_bytes());
        e[4..].copy_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&e);
        let mut f = [0u8; 16];
        f[..4].copy_from_slice(&(name_off as u32).to_le_bytes());
        b.extend_from_slice(&f);
        b.extend_from_slice(name.as_bytes());
        b.push(0);
        if let Some(pfi) = pfi {
            b[0x40..0x44].copy_from_slice(&(struct_off as u32).to_le_bytes());
            let mut d = vec![0u8; 4 + 4096];
            d[4 + 2048..4 + 2048 + 16].copy_from_slice(&pfi);
            b.extend_from_slice(&d);
        }
        b
    }

    #[test]
    fn mds_cd_with_subchannel() {
        let b = build_mds(false, 2448, 8, 256172, "*.mdf", None);
        let mut asked = String::new();
        let img = parse_mds(&b, |n| {
            asked = n.to_string();
            Ok(PathBuf::from("x.mdf"))
        })
        .unwrap();
        assert_eq!(asked, "*.mdf");
        assert_eq!(img.mds_media, Some(0));
        assert_eq!(img.mds_layer_break, None);
        assert_eq!(
            img.tracks,
            vec![Track {
                number: 1,
                start: 0,
                count: 256172,
                file: 0,
                offset: 0,
                stride: 2448,
                layout: Layout::Raw2352
            }]
        );
    }

    #[test]
    fn mds_dvd_dual_layer_from_pfi() {
        let mut pfi = [0u8; 16];
        pfi[2] = 0x21; // two layers, opposite track path
        pfi[4..8].copy_from_slice(&0x30000u32.to_be_bytes());
        pfi[8..12].copy_from_slice(&0x00FC_FFFFu32.to_be_bytes());
        pfi[12..16].copy_from_slice(&(0x30000u32 + 2061888 - 1).to_be_bytes());
        let b = build_mds(true, 2048, 0, 4142288, "GAME.ISO", Some(pfi));
        let img = parse_mds(&b, |n| Ok(PathBuf::from(n))).unwrap();
        assert_eq!(img.mds_media, Some(0x10));
        assert_eq!(img.mds_layer_break, Some(2061888));
        assert_eq!(img.files, vec![PathBuf::from("GAME.ISO")]);
        assert_eq!(img.tracks[0].count, 4142288);
        assert_eq!(img.tracks[0].layout, Layout::User2048);
        // Single layer: no break.
        pfi[2] = 0x01;
        let b = build_mds(true, 2048, 0, 100, "GAME.ISO", Some(pfi));
        assert_eq!(
            parse_mds(&b, |n| Ok(PathBuf::from(n)))
                .unwrap()
                .mds_layer_break,
            None
        );
    }

    #[test]
    fn mds_errors() {
        assert!(parse_mds(b"nope", |n| Ok(PathBuf::from(n))).is_err());
        let mut b = build_mds(true, 2048, 0, 10, "A.ISO", None);
        b[16] = 2;
        assert!(parse_mds(&b, |n| Ok(PathBuf::from(n))).is_err());
        let b = build_mds(true, 1234, 0, 10, "A.ISO", None);
        assert!(parse_mds(&b, |n| Ok(PathBuf::from(n))).is_err());
        let b = build_mds(false, 2448, 8, 10, "*.mdf", None);
        assert!(parse_mds(&b[..0x90], |n| Ok(PathBuf::from(n))).is_err());
        assert!(parse_mds(&b, |_| Err("missing".into())).is_err());
    }
}
