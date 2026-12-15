//! The 2 MiB sound memory both cores share, and the IRQ address match that
//! watches every access to it.

/// Sound memory in 16-bit words (2 MiB).
pub(super) const RAM_WORDS: usize = 0x10_0000;
/// Word addresses are 20 bits.
pub(super) const ADDR_MASK: u32 = (RAM_WORDS as u32) - 1;

pub(super) struct SoundMem {
    pub ram: Vec<u16>,
    /// IRQA of each core (word address).
    pub irqa: [u32; 2],
    /// ATTR bit 6 of each core.
    pub irq_enable: [bool; 2],
    /// Raised interrupt flags (IRQINFO bits 2 / 3), until acknowledged.
    pub irq_flag: [bool; 2],
}

impl SoundMem {
    pub fn new() -> Self {
        SoundMem {
            ram: vec![0; RAM_WORDS],
            irqa: [0; 2],
            irq_enable: [false; 2],
            irq_flag: [false; 2],
        }
    }

    /// An access to `len` words from `addr`: raise the IRQ of every core
    /// whose IRQA lies inside. Assumption (SPU2): both cores' IRQA watch
    /// every access to the shared memory, whichever core or transfer makes
    /// it.
    #[inline]
    pub fn touch(&mut self, addr: u32, len: u32) {
        for c in 0..2 {
            if self.irq_enable[c] {
                let d = self.irqa[c].wrapping_sub(addr) & ADDR_MASK;
                if d < len {
                    self.irq_flag[c] = true;
                }
            }
        }
    }

    #[inline]
    pub fn read(&mut self, addr: u32) -> u16 {
        let a = addr & ADDR_MASK;
        self.touch(a, 1);
        self.ram[a as usize]
    }

    #[inline]
    pub fn write(&mut self, addr: u32, v: u16) {
        let a = addr & ADDR_MASK;
        self.touch(a, 1);
        self.ram[a as usize] = v;
    }

    /// One ADPCM block (8 words) as a voice reads it.
    pub fn read_block(&mut self, addr: u32) -> [u16; 8] {
        let a = addr & ADDR_MASK;
        self.touch(a, 8);
        let mut out = [0u16; 8];
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.ram[((a + i as u32) & ADDR_MASK) as usize];
        }
        out
    }
}
