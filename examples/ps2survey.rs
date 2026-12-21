//! Boots every game in a folder without a BIOS and reports how far each
//! gets.
//!
//! ```text
//! cargo run --release --example ps2survey -- [folder]
//! ```
//!
//! Folder: the argument, else `PS2_DIR`, else the owner's game folder
//! (read only). Environment: `PS2_FRAMES` (fields per game, default
//! 1200), `PS2_ONLY` (substring filter on the file name), `PS2_OUT`
//! (screenshot folder, default the scratch folder below), `PS2_SHOTS`
//! (screenshots per game, default 4), `PS2_REPORT=1` (print the full
//! machine report at the end of each game), `PS2_DUMP=1` (save an F9 dump
//! under PS2_OUT for each selected game), `PS2_IOP=hle` (the RPC-level
//! IOP instead of the games' own IOP modules on the built-in IOP kernel,
//! the default), `PS2_GPU=1` + `PS2_SCALE=k` (the host GPU renderer,
//! 1..=8) and `PS2_PROF=1` (where the host time went, ms per field).
//!
//! Pad script: from field 300, Start is held for 6 fields every 180
//! fields, and Cross for 6 fields 90 fields later.

use std::path::{Path, PathBuf};
use std::time::Instant;

use aruanps2::Ps2;
use aruanps2::pad::{BTN_CROSS, BTN_START};

const DEFAULT_DIR: &str = "F:\\Gaming\\Games\\Consoles\\Playstation\\PS2";
const DEFAULT_OUT: &str = "aruanps2_survey";

fn env_num(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn save_png(path: &Path, px: &[u32], w: usize, h: usize) {
    let Ok(f) = std::fs::File::create(path) else {
        return;
    };
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let Ok(mut wr) = e.write_header() else {
        return;
    };
    let mut rgb = Vec::with_capacity(w * h * 3);
    for &p in &px[..w * h] {
        rgb.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
    }
    let _ = wr.write_image_data(&rgb);
}

fn games(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|r| r.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    v.retain(|p| {
        p.is_dir()
            || p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "iso" | "cue" | "mds" | "bin" | "img"
                )
            })
    });
    v.sort();
    v
}

fn pick(report: &str, key: &str) -> Vec<String> {
    report
        .lines()
        .filter(|l| l.contains(key))
        .map(|l| l.trim().to_string())
        .collect()
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("PS2_DIR").ok())
        .unwrap_or_else(|| DEFAULT_DIR.to_string());
    let out = std::env::var("PS2_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join(DEFAULT_OUT));
    let _ = std::fs::create_dir_all(&out);
    let frames = env_num("PS2_FRAMES", 1200);
    let shots = env_num("PS2_SHOTS", 4).max(1);
    let only = std::env::var("PS2_ONLY")
        .ok()
        .map(|s| s.to_ascii_lowercase());
    for g in games(Path::new(&dir)) {
        let name = g.file_name().unwrap().to_string_lossy().to_string();
        if let Some(o) = &only
            && !name.to_ascii_lowercase().contains(o)
        {
            continue;
        }
        println!("=== {name}");
        let mut ps2 = match Ps2::load(&g) {
            Ok(p) => p,
            Err(e) => {
                println!("  boot failed: {e}");
                continue;
            }
        };
        let stem: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(40)
            .collect();
        if std::env::var("PS2_GPU").as_deref() == Ok("1") {
            ps2.set_scale(env_num("PS2_SCALE", 1) as u32);
            ps2.set_renderer_gpu(true);
            // How a front end drives it: the emulation thread never
            // waits for the GPU.
            ps2.set_lazy_present(std::env::var("PS2_SYNC_GS").is_err());
            // Open it now so the first fields already draw on the GPU.
            ps2.run_cycles(0);
            if !ps2.gpu_active() {
                println!("  GPU renderer not available: {}", ps2.gpu_note());
            }
        }
        let t = Instant::now();
        let mut lit = 0u64;
        let mut first_lit = None;
        for f in 0..frames {
            let mut b = 0u16;
            if f >= 300 {
                let k = (f - 300) % 180;
                if k < 6 {
                    b |= BTN_START;
                }
                if (90..96).contains(&k) {
                    b |= BTN_CROSS;
                }
            }
            ps2.set_pad(0, b, 0x80, 0x80, 0x80, 0x80);
            ps2.run_frame();
            ps2.refresh_picture();
            let (px, w, h) = ps2.framebuffer();
            if px[..w * h].iter().any(|&p| p & 0xF0F0F0 != 0) {
                lit += 1;
                first_lit.get_or_insert(f);
            }
            if (f + 1) % (frames / shots).max(1) == 0 {
                save_png(&out.join(format!("{stem}_{:05}.png", f + 1)), px, w, h);
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        if std::env::var("PS2_PROF").as_deref() == Ok("1") {
            println!("  {}", ps2.take_profile().line());
        }
        if std::env::var("PS2_DUMP").as_deref() == Ok("1") {
            match ps2.write_dump(&out.join(&stem)) {
                Ok(path) => println!("  dump {}", path.display()),
                Err(e) => eprintln!("  dump failed: {e}"),
            }
        }
        let rep = ps2.debug_report();
        let pc = ps2.ee.pc;
        println!(
            "  last EE pc {pc:08X}, {lit}/{frames} fields with a picture (first {first_lit:?}), {ms:.1} ms/field"
        );
        for key in [
            "HALTED",
            "LoadExecPS2",
            "exec ",
            "unknown syscalls",
            "modules:",
            "IOP resets",
            "servers:",
            "defaulted",
            "cd sectors",
            "thread ",
            "handlers:",
            "IOP HALTED",
            "IOP modules:",
            "IOP resets:",
            "IOP libraries",
            "IOP RPC servers",
            "IOP thread",
            "IOP unimplemented",
        ] {
            for l in pick(&rep, key) {
                println!("  {l}");
            }
        }
        if std::env::var("PS2_REPORT").is_ok() {
            println!("{rep}");
        }
    }
}
