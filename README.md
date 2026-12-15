# AruanPS2

AES Oxide - PlayStation 2 emulator core in Rust.

A standalone library crate, written from public hardware documentation
and observed behaviour. The host loads a disc, drives `run_frame`,
pulls the picture and stereo audio, and feeds controller input back in.

## Layout

- `cpu/ee` (`aruanps2-ee`): R5900 interpreter - 128-bit GPRs, MMI,
  COP0 with the TLB, the COP1 FPU with the PS2 float rules, COP2
  transfers.
- `cpu/vu` (`aruanps2-vu`): VU0 / VU1 - micro mode with its pipelines,
  flags, Q / P units, and the COP2 macro mode.
- `cpu/iop` (`aruanps2-iop`): R3000A interpreter for the IOP.
- `src/`: the machine - memory map, DMAC, INTC, timers, VIF, GIF, SIF,
  GS (software reference renderer and a wgpu compute renderer with
  internal resolution 1x-4x), SPU2, CDVD, SIO2 pads and memory cards,
  disc images (ISO / CUE / MDS), ELF / IRX loading.

## Boot modes

- Built-in (default): no BIOS. The EE kernel services and the IOP-side
  services are provided by the core; the game's ELF runs on the EE.
- Real BIOS: a dump from the user boots the way the console does.

## API

`Ps2::load` / `Ps2::boot`, `run_frame`, `framebuffer`,
`framebuffer_shared`, `take_audio`, `set_pad`, `save_state` /
`load_state`, `native_preview`, `set_scale`, `set_renderer_gpu`,
`set_lazy_present`, `set_present_opts`, `take_profile`, `write_dump`.

## Examples

- `ps2survey`: runs each game in a folder and saves screenshots.
- `ps2bios`: boots a BIOS dump with hardware traffic summaries.
- `ps2shot`: replays a savestate or debug dump to PNG.

## Tests

```sh
cargo test --release --workspace
```

Real-game and real-BIOS tests are `#[ignore]` and read `PS2_GAME` /
`PS2_BIOS`.
