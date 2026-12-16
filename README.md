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

## Execution and movies

On x86-64 the core recompiles frequently executed integer blocks on the EE
and IOP. EE blocks handle guarded RAM accesses, signed overflow checks,
packed integer arithmetic, timed multiply and HI/LO reads, selected
CP0 reads, FPU and vector transfers, and timed
VU operations at block boundaries. Predecoded macro sequences cover
arithmetic, masked moves and rotations, division, and conversions. The EE uses SSE2 and detects SSE4.1
for packed word minimum and maximum. EE scalar arithmetic and VU
arithmetic can use AVX-512F
with explicit rounding on supported x86-64 hosts. Exceptional operand
ranges use the scalar implementation. Stable polling loops retire whole
iterations up to the next scheduler deadline. Unsupported operations and
device accesses use the interpreters. Set `ARUANPS2_INTERPRETER=1` to
compare the same workload without native code. VU microcode uses a decoded
instruction cache that checks both words on every hit.

On x86-64, scalar EE runs keep live values in four volatile host registers
and spill on eviction or exit. Contiguous same-width accesses with a shared
base can use one checked RAM pointer across a run. Kernel cached and
uncached aliases map directly. Other segments retain translation and
permission checks. A page crossing, an unsafe store into the executing
page or a device access outside the approved status reads ends the fast
path before the block runs. This does not require reserving the guest
address space in the host process.

The x86-64 VU1 compiler emits a block on first use for every decoded
microinstruction family. It carries branch and end delays across block
boundaries, emits flag tests and random-register operations, and batches
pipeline events until an observer or a block exit. Stores read the old
vector lanes before the upper pipe commits. On AVX-512F hosts, guarded
arithmetic and fixed-to-float conversions use embedded truncation.
Native blocks call shared Rust routines for exceptional arithmetic,
baseline arithmetic on hosts without AVX-512F, division, elementary
functions, pipeline retirement and GIF submission. VU0 and other host
architectures retain the interpreter for microcode.
The scheduler still observes lane dependencies, delay slots and the cycle
budget at each pair. The VU1 worker is opt-in with
`ARUANPS2_THREADED_VU1=1`.

Within one process, each CPU can reuse an idle native code arena from
the previous machine. Both EE and IOP keep separate firmware and game pools. The cache keeps
compiled blocks displaced by address collisions and rechecks instruction
bytes before use. VU1 keeps two older versions at each microcode address
during play. Native code is never loaded from disk or included in saves.

To measure reuse, run the ps2bios example with `JIT_RUNS=2` and
`ARUANPS2_JIT_STATS=1`. Add `AUTO_HANDOFF=1` with a disc to test the transition into gameplay.
The counters include short block prefixes.
`ARUANPS2_COLD_JIT=1` disables the cross-launch pool for comparison.
The GPU device and pipelines can stay warm independently of the JIT.

On multicore hosts the GPU renderer can submit a field on a dedicated
worker while the EE advances. Only one field can be outstanding. VRAM
synchronization and scale changes wait for the worker. Set
`ARUANPS2_SYNC_GS=1` to compare synchronous submission.

The IPU handles bitstream commands, MPEG block decoding, inverse transforms,
color conversion and packing through the EE FIFOs and DMA channels 3 and 4.
The game supplies the stream and manages motion compensation. Timing and
movie compatibility are experimental. State version 4 includes pending IPU
work and requires new save slots. In-game memory cards are separate.

## Boot modes

- Built-in (default): no BIOS. The EE kernel services and the IOP-side
  services are provided by the core; the game's ELF runs on the EE.
- Real BIOS: a dump from the user boots the way the console does.

The drive derives disc identification data from the BOOT2 product code.
AES Auto lets the firmware read the disc logo and play its sound before
switching to the built-in loader on subsequent file reads. A repeated
identification request also triggers the handoff. Explicit BIOS selection
leaves the entire boot under firmware control. The loader replaces machine
state and retains the GPU renderer. This transition is experimental.

The PS2 handler follows the host language by default with English as the
fallback. A manual selection overrides it. Fresh American and European
BIOS configurations use the host UTC offset in minutes. The layout was
tested with the American SCPH-39001. Firmware settings are stored separately
from the user's firmware files.

## API

`Ps2::load` / `Ps2::boot`, `run_frame`, `framebuffer`,
`framebuffer_shared`, `take_audio`, `set_pad`, `save_state` /
`load_state`, `native_preview`, `set_scale`, `set_renderer_gpu`,
`set_lazy_present`, `set_present_opts`, `take_profile`, `write_dump`.

## Examples

- `ps2survey`: runs each game in a folder and saves screenshots.
- `ps2bios`: boots a BIOS dump with hardware traffic summaries. Use
  `DIRECT=1` with `PS2_GAME` to benchmark built-in startup. Set
  `CHECKPOINT` to a field interval and `OUT` to a temporary path prefix
  to save replay points. Set `RESUME` to a matching core state.
- `ps2shot`: replays a savestate or debug dump to PNG. Set `STATE` to a
  copy of the state or F9 directory and `PS2_GAME` to the matching image.
  For firmware boots also set `PS2_BIOS` to a copy of the same firmware.

## Tests

```sh
cargo test --release --workspace
```

Real-game and real-BIOS tests are `#[ignore]` and read `PS2_GAME` /
`PS2_BIOS`.
