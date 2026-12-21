//! `ps2shot`: replay a savestate or an F9 dump headless and write the
//! pictures.
//!
//! Environment:
//! - `STATE=<file or folder>` (required): a `core.state`, a dump folder
//!   (its `core.state` is used) or a front end's `.stateN` file (the
//!   `AESSTATE` wrapper is stripped).
//! - `PS2_GAME=<disc image>`: mount the same game for built-in or BIOS states.
//! - `PS2_BIOS=<file>`: use a temporary copy of the same firmware for BIOS states.
//! - `FRAMES=<n>`: fields to run after the load (default 1; 0 writes the
//!   picture the state carries).
//! - `SCALE=<1-8>`: internal resolution of the GPU renderer.
//! - `GPU=1`: the GPU renderer (falls back to software with a note when
//!   there is no usable adapter; `AES_PS2_RENDERER=software` forces it).
//! - `OUT=<file.png>`: the last picture (default `ps2shot.png`).
//! - `EVERY=<n>`: also `<OUT without .png>_<frame>.png` every n fields.
//! - `DUMP=<dir>`: a debug dump of the last frame into that folder.
//! - `PROF=1`: where the host time went; `PS2_DETAIL=0` turns the
//!   per-slice component timers off (only the frame total remains).
//! - `PS2_SYNC_GS=1`: wait for the GPU every field instead of the
//!   front end's lazy presentation.
//!
//! Prints the frame counter, the renderer and the first lines of the
//! debug report.

use std::io::BufWriter;
use std::path::{Path, PathBuf};

use aruanps2::Ps2;

fn write_png(path: &Path, px: &[u32], w: usize, h: usize) {
    let f = std::fs::File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = px[..w * h]
        .iter()
        .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
        .collect();
    e.write_header()
        .and_then(|mut w| w.write_image_data(&data))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// The core's bytes inside a front end's state file: `AESSTATE`, u32
/// version, u32 PNG length, the PNG, then the core's state.
fn core_state(b: &[u8]) -> &[u8] {
    if b.len() >= 16 && &b[..8] == b"AESSTATE" {
        let n = u32::from_le_bytes([b[12], b[13], b[14], b[15]]) as usize;
        return b.get(16 + n..).unwrap_or(&[]);
    }
    b
}

fn env_u64(name: &str, default: u64) -> u64 {
    match std::env::var(name) {
        Ok(v) => v
            .parse()
            .unwrap_or_else(|_| panic!("{name}={v}: not a number")),
        Err(_) => default,
    }
}

fn main() {
    let Some(state) = std::env::var_os("STATE").map(PathBuf::from) else {
        eprintln!(
            "usage: STATE=<core.state | dump folder> [FRAMES=n] [SCALE=k] [GPU=1] [OUT=file.png] [EVERY=n] [DUMP=dir] [PROF=1] ps2shot"
        );
        std::process::exit(2);
    };
    let file = if state.is_dir() {
        state.join("core.state")
    } else {
        state
    };
    let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let frames = env_u64("FRAMES", 1);
    let scale = env_u64("SCALE", 1) as u32;
    let every = env_u64("EVERY", 0);
    let gpu = std::env::var("GPU").is_ok_and(|v| v == "1");
    let out = PathBuf::from(std::env::var("OUT").unwrap_or_else(|_| "ps2shot.png".into()));
    let stem = out.with_extension("");

    let game = std::env::var_os("PS2_GAME").map(PathBuf::from);
    let mut p = if let Some(bios) = std::env::var_os("PS2_BIOS") {
        let files = aruanps2::bios::BiosFiles::load(Path::new(&bios))
            .unwrap_or_else(|e| panic!("BIOS: {e}"));
        Ps2::load_with_bios(game.as_deref(), files).unwrap_or_else(|e| panic!("{e}"))
    } else if let Some(game) = game {
        Ps2::load(&game).unwrap_or_else(|e| panic!("{}: {e}", game.display()))
    } else {
        Ps2::new()
    };
    p.set_scale(scale);
    if std::env::var("PS2_DETAIL").as_deref() == Ok("0") {
        p.set_detailed_profile(false);
    }
    if gpu {
        p.set_renderer_gpu(true);
        // How a front end drives it: the emulation thread never waits
        // for the GPU.
        p.set_lazy_present(std::env::var("PS2_SYNC_GS").is_err());
        // Open it now so the loaded picture is already the GPU's.
        p.run_cycles(0);
        if !p.gpu_active() {
            eprintln!("GPU renderer not available: {}", p.gpu_note());
        }
    }
    if let Err(e) = p.load_state(core_state(&bytes)) {
        eprintln!("{}: {e}", file.display());
        std::process::exit(1);
    }
    let _ = p.take_profile();
    for i in 1..=frames {
        p.run_frame();
        p.refresh_picture();
        if every > 0 && i % every == 0 {
            let (px, w, h) = p.framebuffer();
            let name = format!("{}_{}.png", stem.display(), p.frame_count());
            write_png(Path::new(&name), px, w, h);
        }
    }
    p.refresh_picture();
    let (px, w, h) = p.framebuffer();
    write_png(&out, px, w, h);
    println!(
        "frame {} picture {w}x{h} -> {} (renderer: {}, scale {})",
        p.frame_count(),
        out.display(),
        if p.gpu_active() { "GPU" } else { "software" },
        p.active_scale()
    );
    if std::env::var("PROF").is_ok_and(|v| v == "1") {
        println!("{}", p.take_profile().line());
    }
    if let Some(dir) = std::env::var_os("DUMP") {
        match p.write_dump(Path::new(&dir)) {
            Ok(d) => println!("dump: {}", d.display()),
            Err(e) => eprintln!("dump: {e}"),
        }
    }
    for line in p.debug_report().lines().take(4) {
        println!("{line}");
    }
}
