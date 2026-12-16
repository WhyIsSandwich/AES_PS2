//! Virtual memory-card RPC. Wire layouts and operation IDs follow the
//! public PS2SDK libmc-common.h, libmc.h and mcserv protocol documentation.
//! SIF handles the receive DMA, including unaligned destinations.
use super::*;
use crate::iop_hle::{MC_NO_CARD, SID_MC};
use crate::memcard::{Timestamp, fs::*};
type Blocks = Vec<(u32, Vec<u8>)>;

#[derive(Clone, Default)]
pub(super) struct Service {
    handles: [Option<(u32, String, u32, u32)>; 3],
    cwd: [String; 2],
    cursor: [u32; 2],
}
snap_struct!(Service {
    handles,
    cwd,
    cursor
});

fn word(b: &[u8], i: usize) -> u32 {
    b.get(i * 4..i * 4 + 4)
        .map_or(0, |v| u32::from_le_bytes(v.try_into().unwrap()))
}
fn matches_name(pattern: &[u8], s: &[u8]) -> bool {
    let (mut i, mut j, mut star, mut retry) = (0, 0, None, 0);
    while j < s.len() {
        if pattern.get(i) == Some(&b'*') {
            i += 1;
            star = Some(i);
            retry = j;
        } else if i < pattern.len() && (pattern[i] == b'?' || pattern[i] == s[j]) {
            i += 1;
            j += 1;
        } else if let Some(at) = star {
            retry += 1;
            j = retry;
            i = at;
        } else {
            return false;
        }
    }
    pattern[i..].iter().all(|&b| b == b'*')
}

impl IopKernel {
    pub(crate) fn mc_call(&mut self, h: &[u32], send: &[u8], ctx: &mut IopCtx) {
        let command = h[4];
        if matches!(command, 0xfe | 0x70) {
            self.card_service = Service::default();
            self.answer(SID_MC, h, &[0, 0x20b, 0x212], Vec::new());
            return;
        }
        let mut blocks = Vec::new();
        let value = self
            .card_op(command, send, ctx, &mut blocks)
            .unwrap_or_else(|e| e);
        if self.trace {
            eprintln!("mcserv {command:x} result {value}");
        }
        self.answer(SID_MC, h, &[value as u32], blocks);
    }
    fn card_op(&mut self, f: u32, b: &[u8], ctx: &mut IopCtx, out: &mut Blocks) -> ResultMc<i32> {
        let cmd = match f {
            0x71 => 2,
            0x72 => 3,
            0x73 => 5,
            0x74 => 6,
            0x75 => 4,
            0x76 => 13,
            0x77 => 16,
            0x78 => 1,
            0x79 => 15,
            0x7a => 10,
            0x7b => 12,
            0x7c => 14,
            0x80 => 17,
            _ => f,
        };
        let fd = word(b, 0) as usize;
        let port = match cmd {
            3..=6 | 10 => {
                self.card_service
                    .handles
                    .get(fd)
                    .and_then(Option::as_ref)
                    .ok_or(MISSING)?
                    .0
            }
            1 | 16 | 17 => word(b, 1),
            _ => word(b, 0),
        };
        if port >= 2 {
            return Err(MC_NO_CARD);
        }
        let i = port as usize;
        let send = |out: &mut Blocks, addr: u32, data: Vec<u8>| {
            if addr != 0 && !data.is_empty() {
                out.push((addr, data))
            }
        };
        if self.iop.hw.sio2.cards[i].is_none() {
            if cmd == 1 {
                send(out, word(b, 7), vec![0; if f == 1 { 192 } else { 64 }]);
            }
            self.mc_present(port, ctx);
            return Err(MC_NO_CARD);
        }
        let (year, month, day, hour, min, sec) = crate::cdvd::civil(
            ctx.cdvd
                .as_ref()
                .map_or(0, |c| c.rtc_seconds)
                .min(3155759999),
        );
        let clock = Timestamp {
            year: year as u16,
            month: month as u8,
            day: day as u8,
            hour: hour as u8,
            min: min as u8,
            sec: sec as u8,
        };
        let slot = self.iop.hw.sio2.cards[i].as_mut().unwrap();
        let mut vol = Volume::mount(&mut slot.card, clock)?;
        let svc = &mut self.card_service;
        if cmd == 1 {
            let mut info = vec![0; if f == 1 { 192 } else { 64 }];
            info[..4].copy_from_slice(&2u32.to_le_bytes());
            info[4..8].copy_from_slice(&(vol.free() as u32).to_le_bytes());
            if f == 1 {
                info[144] = 1;
            }
            send(out, word(b, 7), info);
            return Ok(0);
        }
        if matches!(cmd, 3..=6 | 10) {
            let (_, path, pos, mode) = svc.handles[fd].as_mut().unwrap();
            let size = word(b, 3) as usize;
            let off = word(b, 4);
            let buf = word(b, 6);
            match cmd {
                3 => {
                    svc.handles[fd] = None;
                    Ok(0)
                }
                4 => {
                    let base = match word(b, 5) {
                        0 => 0,
                        1 => *pos,
                        2 => vol.find(path)?.1.length,
                        _ => return Err(DENIED),
                    };
                    let n = base as i64 + off as i32 as i64;
                    if !(0..=0x800000).contains(&n) {
                        return Err(DENIED);
                    }
                    *pos = n as u32;
                    Ok(n as i32)
                }
                5 if *mode & 1 != 0 => {
                    let data = vol.read(path, *pos as usize, size)?;
                    let n = data.len() as u32;
                    send(out, buf, data);
                    send(out, word(b, 7), vec![0; if f == 5 { 192 } else { 64 }]);
                    *pos += n;
                    Ok(n as i32)
                }
                6 if *mode & 2 != 0 => {
                    // For a write, origin holds the inline prefix length.
                    // Offset may still contain flags from an earlier request.
                    let off = word(b, 5);
                    if self.trace {
                        eprintln!("mcserv write {size} + {off} at {buf:#x}");
                    }
                    if off > 16 || size > 0x800000 {
                        return Err(DENIED);
                    }
                    let mut data = b.get(32..32 + off as usize).ok_or(DENIED)?.to_vec();
                    let at = (buf & 0x1fff_ffff) as usize;
                    if size != 0 {
                        data.extend_from_slice(ctx.ee_ram.get(at..at + size).ok_or(DENIED)?)
                    }
                    if !data.is_empty() {
                        vol.write(path, *pos as usize, &data)?;
                    }
                    *pos += data.len() as u32;
                    Ok(data.len() as i32)
                }
                10 => Ok(0),
                _ => Err(DENIED),
            }
        } else {
            let raw = b
                .get(20..)
                .ok_or(DENIED)?
                .split(|&c| c == 0)
                .next()
                .unwrap();
            let name = std::str::from_utf8(raw).map_err(|_| DENIED)?;
            if self.trace && cmd == 2 {
                eprintln!("mcserv open {name:?} flags={:#x}", word(b, 2));
            }
            let mut path = if name.starts_with('/') {
                String::new()
            } else {
                svc.cwd[i].clone()
            };
            for part in name.split('/') {
                match part {
                    "" | "." => (),
                    ".." => path.truncate(path.rfind('/').unwrap_or(0)),
                    _ => {
                        path.push('/');
                        path.push_str(part)
                    }
                }
            }
            if path.len() > 1023 {
                return Err(DENIED);
            }
            let flags = word(b, 2);
            match cmd {
                2 if flags & 0x40 != 0 => {
                    vol.create(&path, true)?;
                    Ok(0)
                }
                2 => {
                    let id = svc.handles.iter().position(Option::is_none).ok_or(-7)?;
                    match vol.find(&path) {
                        Err(MISSING) if flags & 0x200 != 0 => vol.create(&path, false)?,
                        Err(err) => return Err(err),
                        Ok((_, e)) if e.is_dir() => return Err(DENIED),
                        _ => (),
                    }
                    svc.handles[id] = Some((port, path, 0, flags));
                    Ok(id as i32)
                }
                12 => {
                    vol.list(&path)?;
                    let mut prev = svc.cwd[i].as_bytes().to_vec();
                    prev.push(0);
                    send(out, word(b, 4), prev);
                    svc.cwd[i] = path;
                    Ok(0)
                }
                13 => {
                    let (parent, pattern) = path.rsplit_once('/').unwrap_or(("", "*"));
                    if flags == 0 {
                        svc.cursor[i] = 0
                    }
                    let entries = vol.list(parent)?;
                    let mut data = Vec::new();
                    for entry in entries
                        .iter()
                        .filter(|e| matches_name(pattern.as_bytes(), e.name.as_bytes()))
                        .skip(svc.cursor[i] as usize)
                        .take(word(b, 3) as usize)
                    {
                        let src = entry.to_bytes();
                        let mut record = [0; 64];
                        record[..8].copy_from_slice(&src[8..16]);
                        record[8..16].copy_from_slice(&src[24..32]);
                        record[16..20].copy_from_slice(&src[4..8]);
                        record[20..22].copy_from_slice(&src[..2]);
                        record[24..28].copy_from_slice(&src[32..36]);
                        record[32..].copy_from_slice(&src[64..96]);
                        data.extend_from_slice(&record);
                    }
                    let n = (data.len() / 64) as u32;
                    svc.cursor[i] = svc.cursor[i].saturating_add(n);
                    send(out, word(b, 4), data);
                    Ok(n as i32)
                }
                15 => {
                    if svc
                        .handles
                        .iter()
                        .flatten()
                        .any(|(p, s, _, _)| *p == port && s == &path)
                    {
                        return Err(DENIED);
                    }
                    vol.remove(&path)?;
                    Ok(0)
                }
                18 => Ok((vol.free() * 2) as i32),
                _ => Err(DENIED),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{memcard::Card, pad::Pad, sif::Sif};

    fn request(words: &[u32], name: &str) -> Vec<u8> {
        let mut b = vec![0; 1044];
        for (i, w) in words.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        b[20..20 + name.len()].copy_from_slice(name.as_bytes());
        b
    }

    #[test]
    fn save_reopen_read_delete_across_protocols_and_snapshot() {
        let mut k = IopKernel::new();
        k.iop
            .hw
            .sio2
            .insert_card(0, Card::formatted(Timestamp::default()));
        let mut ctx = IopCtx {
            ee_ram: &[0x7b; 2048],
            sif: &mut Sif::new(),
            rom: &[],
            rom1: &[],
            rom2: &[],
            cdvd: None,
            disc: None,
            pads: &mut [Pad::new(), Pad::new()],
        };
        let mut out = vec![];
        let info = request(&[0, 0, 0, 1, 1, 1, 0, 0x1000], "");
        assert_eq!(k.card_op(1, &info, &mut ctx, &mut out), Ok(0));
        assert_eq!(word(&out[0].1, 0), 2);
        assert_eq!(out[0].1[144], 1);
        let before = word(&out[0].1, 1);
        let dir = request(&[0, 0, 0x40], "/GAME");
        let file = request(&[0, 0, 0x203], "/GAME/save");
        assert_eq!(k.card_op(0x71, &dir, &mut ctx, &mut out), Ok(0));
        assert_eq!(k.card_op(2, &file, &mut ctx, &mut out), Ok(0));
        let mut data = request(&[0, 0, 0, 2048, 1, 3, 0], "");
        data[32..35].copy_from_slice(b"ABC");
        assert_eq!(k.card_op(6, &data, &mut ctx, &mut out), Ok(2051));
        let mut snap = Writer::new();
        k.save(&mut snap);
        k.load(&mut Reader::new(&snap.buf)).unwrap();
        let zero = request(&[0], "");
        assert_eq!(k.card_op(0x75, &zero, &mut ctx, &mut out), Ok(0));
        assert_eq!(k.card_op(3, &zero, &mut ctx, &mut out), Ok(0));
        let card = &mut k.iop.hw.sio2.cards[0].as_mut().unwrap().card;
        assert!(card.is_dirty());
        let path = std::env::temp_dir().join(format!(
            "ps2-mc-test-{}-{}.ps2",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        card.save(&path).unwrap();
        assert!(!card.is_dirty());
        let fresh = Card::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(fresh.bytes(), card.bytes());
        let root = fresh.list_root().unwrap();
        let files = fresh.list_dir(&root[2]).unwrap();
        assert_eq!(files[2].name, "save");
        assert_eq!(fresh.read_file(&files[2]).unwrap().len(), 2051);
        let mut k = IopKernel::new();
        k.iop.hw.sio2.insert_card(0, fresh);
        let query = request(&[0, 0, 0, 10, 0x2000], "/GAME/s*");
        assert_eq!(k.card_op(13, &query, &mut ctx, &mut out), Ok(1));
        assert_eq!(&out.last().unwrap().1[32..37], b"save\0");
        assert_eq!(
            k.card_op(2, &request(&[0, 0, 1], "/GAME/save"), &mut ctx, &mut out),
            Ok(0)
        );
        let read = request(&[0, 0, 0, 3000, 0, 0, 0x4000], "");
        assert_eq!(k.card_op(0x73, &read, &mut ctx, &mut out), Ok(2051));
        let bytes = &out.last().unwrap().1;
        assert_eq!(&bytes[..3], b"ABC");
        assert_eq!(&bytes[3..], ctx.ee_ram);
        assert_eq!(k.card_op(15, &file, &mut ctx, &mut out), Err(DENIED));
        assert_eq!(k.card_op(3, &zero, &mut ctx, &mut out), Ok(0));
        assert_eq!(k.card_op(15, &file, &mut ctx, &mut out), Ok(0));
        assert_eq!(k.card_op(15, &dir, &mut ctx, &mut out), Ok(0));
        assert_eq!(k.card_op(1, &info, &mut ctx, &mut out), Ok(0));
        // Root retains its second directory cluster for reuse.
        assert_eq!(word(&out.last().unwrap().1, 1), before - 1);
    }
}
