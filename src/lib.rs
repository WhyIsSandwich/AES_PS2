//! AruanPS2 - PlayStation 2 emulator core.

pub mod disc;
pub mod elf;
pub mod gs;
pub mod memcard;
pub mod pad;
pub mod bios;
pub mod boot;
pub mod bus;
pub mod cdvd;
pub mod dmac;
pub mod dcache;
pub mod dump;
pub mod hle;
pub mod intc;
pub mod ipu;
#[cfg(target_arch = "x86_64")]
mod code;
#[cfg(target_arch = "x86_64")]
mod jit;
#[cfg(target_arch = "x86_64")]
mod vujit;
pub mod iop_bus;
pub mod iop_hle;
pub mod iopk;
pub mod kernel;
pub mod machine;
pub mod sif;
pub mod sio2;
pub mod spu2;
pub mod timer;
pub mod vif;

pub use machine::{Profile, Ps2};

#[cfg(test)]
mod tests;
