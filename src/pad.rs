//! DualShock 2 controller on the SIO2 pad port, after the public
//! descriptions of the PlayStation 2 controller protocol (and the
//! libpad / padman headers of ps2sdk).
//!
//! An exchange is full duplex, one reply byte per command byte:
//!
//! ```text
//! host: 01  cmd  00   p0 p1 p2 ...
//! pad:  FF  id   5A   d0 d1 d2 ...
//! ```
//!
//! `id` = mode in the high nibble, payload length in 16-bit halfwords in
//! the low nibble: 0x41 digital (buttons), 0x73 analog (buttons + four
//! stick axes), 0x79 DualShock 2 native (+ 12 pressure bytes), 0xF3
//! configuration mode (6 bytes).
//!
//! Commands: 0x42 poll (+ motor values), 0x43 enter / exit config; in
//! config mode 0x40, 0x41 (response mask query), 0x44 set mode + lock,
//! 0x45 model query, 0x46 / 0x47 / 0x4C constant tables, 0x4D actuator
//! mapping, 0x4F response mask (pressure mode).
//!
//! Buttons are active low, bit order as on the wire (first byte bits
//! 0-7, second byte bits 8-15): Select, L3, R3, Start, Up, Right, Down,
//! Left, L2, R2, L1, R1, Triangle, Circle, Cross, Square.

use aruan_snap::{Reader, Writer};

pub const BTN_SELECT: u16 = 1 << 0;
pub const BTN_L3: u16 = 1 << 1;
pub const BTN_R3: u16 = 1 << 2;
pub const BTN_START: u16 = 1 << 3;
pub const BTN_UP: u16 = 1 << 4;
pub const BTN_RIGHT: u16 = 1 << 5;
pub const BTN_DOWN: u16 = 1 << 6;
pub const BTN_LEFT: u16 = 1 << 7;
pub const BTN_L2: u16 = 1 << 8;
pub const BTN_R2: u16 = 1 << 9;
pub const BTN_L1: u16 = 1 << 10;
pub const BTN_R1: u16 = 1 << 11;
pub const BTN_TRIANGLE: u16 = 1 << 12;
pub const BTN_CIRCLE: u16 = 1 << 13;
pub const BTN_CROSS: u16 = 1 << 14;
pub const BTN_SQUARE: u16 = 1 << 15;

/// Pressure byte order in the native (0x79) reply: Right, Left, Up,
/// Down, Triangle, Circle, Cross, Square, L1, R1, L2, R2.
pub const PRESSURE_ORDER: [u16; 12] = [
    BTN_RIGHT,
    BTN_LEFT,
    BTN_UP,
    BTN_DOWN,
    BTN_TRIANGLE,
    BTN_CIRCLE,
    BTN_CROSS,
    BTN_SQUARE,
    BTN_L1,
    BTN_R1,
    BTN_L2,
    BTN_R2,
];

/// Address byte of the pad port.
pub const ADDR_PAD: u8 = 0x01;

pub const ID_DIGITAL: u8 = 0x41;
pub const ID_ANALOG: u8 = 0x73;
pub const ID_NATIVE: u8 = 0x79;
pub const ID_CONFIG: u8 = 0xF3;

/// Byte the pad answers the header with.
const ACK: u8 = 0x5A;
/// Assumption: reply bytes the pad does not drive (address bytes for
/// another device, bytes past the reply) read as 0xFF (the data line's
/// idle level).
pub const IDLE: u8 = 0xFF;
/// Model byte of the 0x45 reply: 0x03 DualShock 2 (0x01 = DualShock).
pub const MODEL_DUALSHOCK2: u8 = 0x03;
/// Actuator map value: unmapped.
pub const ACT_NONE: u8 = 0xFF;
/// Actuator map value: this poll byte drives the small (on / off) motor.
pub const ACT_SMALL: u8 = 0x00;
/// Actuator map value: this poll byte drives the large (variable) motor.
pub const ACT_LARGE: u8 = 0x01;

const SNAP_VERSION: u8 = 1;

/// Assumption: the small motor is on for any non-zero byte (libpad
/// sends 1 for on); its speed is fixed, reported as 0xFF.
fn small_motor(v: u8) -> u8 {
    if v != 0 { 0xFF } else { 0 }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pad {
    /// Active low, wire order.
    buttons: u16,
    lx: u8,
    ly: u8,
    rx: u8,
    ry: u8,
    pressure: [u8; 12],
    analog: bool,
    locked: bool,
    config: bool,
    /// Response mask set by 0x4F (18 bits used, three bytes).
    mask: [u8; 3],
    actuators: [u8; 6],
    small: u8,
    large: u8,
}

impl Default for Pad {
    fn default() -> Pad {
        Pad::new()
    }
}

impl Pad {
    /// A pad at power on: digital mode, unlocked, nothing pressed, sticks
    /// centred, motors unmapped and off.
    pub fn new() -> Pad {
        Pad {
            buttons: 0xFFFF,
            lx: 0x80,
            ly: 0x80,
            rx: 0x80,
            ry: 0x80,
            pressure: [0; 12],
            analog: false,
            locked: false,
            config: false,
            mask: [0; 3],
            actuators: [ACT_NONE; 6],
            small: 0,
            large: 0,
        }
    }

    /// The host side's input: buttons active low in wire order, stick
    /// axes (0x00 left / up, 0x80 centre, 0xFF right / down) and the 12
    /// pressure bytes in [`PRESSURE_ORDER`].
    pub fn set_state(&mut self, buttons: u16, lx: u8, ly: u8, rx: u8, ry: u8, pressure: [u8; 12]) {
        self.buttons = buttons;
        self.lx = lx;
        self.ly = ly;
        self.rx = rx;
        self.ry = ry;
        self.pressure = pressure;
    }

    /// The ANALOG button: toggles the mode unless the game locked it.
    pub fn press_analog_button(&mut self) {
        if !self.locked {
            self.set_analog(!self.analog);
        }
    }

    fn set_analog(&mut self, analog: bool) {
        self.analog = analog;
        // Assumption: a mode change drops the pressure mode; a game that
        // wants it sends 0x4F again (libpad does, after 0x44).
        self.mask = [0; 3];
    }

    pub fn is_analog(&self) -> bool {
        self.analog
    }

    pub fn is_locked(&self) -> bool {
        self.locked
    }

    pub fn in_config(&self) -> bool {
        self.config
    }

    /// Assumption: the native (0x79) reply is on when the pad is analog
    /// and the 0x4F mask selects any byte beyond the analog set.
    fn native(&self) -> bool {
        self.analog && (self.mask[0] & !0x3F != 0 || self.mask[1] != 0 || self.mask[2] != 0)
    }

    /// The id byte of the next reply.
    pub fn mode_id(&self) -> u8 {
        if self.config {
            ID_CONFIG
        } else if self.native() {
            ID_NATIVE
        } else if self.analog {
            ID_ANALOG
        } else {
            ID_DIGITAL
        }
    }

    /// (small motor 0 / 0xFF, large motor 0..=0xFF).
    pub fn rumble(&self) -> (u8, u8) {
        (self.small, self.large)
    }

    fn poll_data(&self, id: u8) -> Vec<u8> {
        // Decide at poll time. A game can negotiate analog mode between
        // host updates, in which case only the physical buttons are sent.
        let mut buttons = self.buttons;
        const DPAD: u16 = BTN_UP | BTN_DOWN | BTN_LEFT | BTN_RIGHT;
        if id == ID_DIGITAL && buttons & DPAD == DPAD {
            let x = self.lx as i32 - 128;
            let y = self.ly as i32 - 128;
            // Radial dead zone and eight sectors (tan 22.5° ≈ 0.414).
            if x*x + y*y >= 48*48 {
                if x.abs()*1000 >= y.abs()*414 {
                    buttons &= !if x < 0 { BTN_LEFT } else { BTN_RIGHT };
                }
                if y.abs()*1000 >= x.abs()*414 {
                    buttons &= !if y < 0 { BTN_UP } else { BTN_DOWN };
                }
            }
        }
        let mut d = buttons.to_le_bytes().to_vec();
        if id != ID_DIGITAL {
            d.extend_from_slice(&[self.rx, self.ry, self.lx, self.ly]);
        }
        if id == ID_NATIVE {
            d.extend_from_slice(&self.pressure);
        }
        d
    }

    fn drive_motors(&mut self, params: &[u8]) {
        for (i, &map) in self.actuators.iter().enumerate() {
            let Some(&v) = params.get(i) else { break };
            match map {
                ACT_SMALL => self.small = small_motor(v),
                ACT_LARGE => self.large = v,
                _ => {}
            }
        }
    }

    /// One full exchange: `cmd` as the SIO2 sends it, the reply of the
    /// same length.
    pub fn transfer(&mut self, cmd: &[u8]) -> Vec<u8> {
        let mut out = vec![IDLE; cmd.len()];
        if cmd.len() < 2 || cmd[0] != ADDR_PAD {
            return out;
        }
        let id = self.mode_id();
        let p = |i: usize| cmd.get(3 + i).copied().unwrap_or(0);
        let params = cmd.get(3..).unwrap_or(&[]);
        let data: Vec<u8> = if !self.config {
            // Outside config mode every command answers as a poll; 0x43
            // also enters config mode. Assumption: config-only commands
            // sent here are answered as polls and change nothing.
            let d = self.poll_data(id);
            match cmd[1] {
                0x42 => self.drive_motors(params),
                0x43 if p(0) == 1 => self.config = true,
                _ => {}
            }
            d
        } else {
            match cmd[1] {
                0x42 => {
                    let mut d = self.poll_data(ID_ANALOG);
                    d.truncate(6);
                    self.drive_motors(params);
                    d
                }
                0x43 => {
                    if p(0) == 0 {
                        self.config = false;
                    }
                    vec![0; 6]
                }
                0x40 => vec![0, 0, 2, 0, 0, ACK],
                0x41 => {
                    // Report what the analog pad supports. Waiting for 0x4F
                    // first prevents drivers from ever requesting pressure.
                    if self.analog {
                        vec![0xFF, 0xFF, 0x03, 0, 0, ACK]
                    } else {
                        vec![0; 6]
                    }
                }
                0x44 => {
                    self.set_analog(p(0) == 1);
                    self.locked = p(1) == 3;
                    vec![0; 6]
                }
                0x45 => vec![MODEL_DUALSHOCK2, 0x02, self.analog as u8, 0x02, 0x01, 0x00],
                0x46 => {
                    if p(0) == 0 {
                        vec![0, 0, 1, 2, 0, 0x0A]
                    } else {
                        vec![0, 0, 1, 1, 1, 0x14]
                    }
                }
                0x47 => vec![0, 0, 2, 0, 1, 0],
                0x4C => {
                    if p(0) == 0 {
                        vec![0, 0, 0, 4, 0, 0]
                    } else {
                        vec![0, 0, 0, 7, 0, 0]
                    }
                }
                0x4D => {
                    let old = self.actuators.to_vec();
                    for i in 0..6 {
                        self.actuators[i] = cmd.get(3 + i).copied().unwrap_or(ACT_NONE);
                    }
                    // Unmapped motors stop.
                    if !self.actuators.contains(&ACT_SMALL) {
                        self.small = 0;
                    }
                    if !self.actuators.contains(&ACT_LARGE) {
                        self.large = 0;
                    }
                    old
                }
                0x4F => {
                    self.mask = [p(0), p(1), p(2)];
                    vec![0, 0, 0, 0, 0, ACK]
                }
                _ => vec![0; 6],
            }
        };
        let full = [IDLE, id, ACK].into_iter().chain(data);
        for (o, v) in out.iter_mut().zip(full) {
            *o = v;
        }
        out
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(SNAP_VERSION);
        w.u16(self.buttons);
        w.buf
            .extend_from_slice(&[self.lx, self.ly, self.rx, self.ry]);
        w.bytes(&self.pressure);
        w.bool(self.analog);
        w.bool(self.locked);
        w.bool(self.config);
        w.bytes(&self.mask);
        w.bytes(&self.actuators);
        w.u8(self.small);
        w.u8(self.large);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let v = r.u8()?;
        if v != SNAP_VERSION {
            return Err(format!("pad state version {v} not supported"));
        }
        let mut p = Pad::new();
        p.buttons = r.u16()?;
        p.lx = r.u8()?;
        p.ly = r.u8()?;
        p.rx = r.u8()?;
        p.ry = r.u8()?;
        r.bytes_into(&mut p.pressure)?;
        p.analog = r.bool()?;
        p.locked = r.bool()?;
        p.config = r.bool()?;
        r.bytes_into(&mut p.mask)?;
        r.bytes_into(&mut p.actuators)?;
        p.small = r.u8()?;
        p.large = r.u8()?;
        *self = p;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poll(pad: &mut Pad, len: usize) -> Vec<u8> {
        let mut c = vec![0u8; len];
        c[0] = 1;
        c[1] = 0x42;
        pad.transfer(&c)
    }

    fn cfg(pad: &mut Pad, cmd: u8, params: &[u8]) -> Vec<u8> {
        let mut c = vec![1, cmd, 0];
        c.extend_from_slice(params);
        c.resize(9, 0);
        pad.transfer(&c)
    }

    const PRESS: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

    #[test]
    fn left_stick_only_supplies_directions_in_digital_polls() {
        let mut pad = Pad::new();
        for (x, y, expected) in [
            (128, 128, 0), (149, 124, 0), (128, 0, BTN_UP), (255, 96, BTN_RIGHT),
            (218, 38, BTN_RIGHT | BTN_UP), (218, 218, BTN_RIGHT | BTN_DOWN),
            (38, 218, BTN_LEFT | BTN_DOWN), (38, 38, BTN_LEFT | BTN_UP),
        ] {
            pad.set_state(!BTN_CROSS, x, y, 0, 0, PRESS);
            let d = poll(&mut pad, 5);
            assert_eq!(u16::from_le_bytes([d[3], d[4]]), !(BTN_CROSS | expected));
            pad.press_analog_button();
            let a = poll(&mut pad, 9);
            assert_eq!(&a[3..], &[0xff, !((BTN_CROSS >> 8) as u8), 0, 0, x, y]);
            pad.press_analog_button();
        }
        // Physical directions have priority, even against a deflected stick.
        pad.set_state(!BTN_LEFT, 255, 0, 128, 128, PRESS);
        assert_eq!(poll(&mut pad, 5)[3], !BTN_LEFT as u8);
    }

    #[test]
    fn digital_poll_at_power_on() {
        let mut pad = Pad::new();
        pad.set_state(!(BTN_CROSS | BTN_START), 0x80, 0x80, 0x30, 0x40, PRESS);
        let r = poll(&mut pad, 5);
        assert_eq!(
            r,
            vec![
                0xFF,
                0x41,
                0x5A,
                !(BTN_START as u8),
                !((BTN_CROSS >> 8) as u8)
            ]
        );
        // Longer exchanges: undriven bytes idle high.
        let r = poll(&mut pad, 9);
        assert_eq!(&r[5..], &[0xFF; 4]);
        // Another device's address: no answer.
        assert_eq!(pad.transfer(&[0x81, 0x42, 0, 0]), vec![0xFF; 4]);
        assert!(pad.transfer(&[]).is_empty());
    }

    /// The sequence libpad uses to switch a pad to analog + pressure.
    #[test]
    fn config_sequence_to_native_mode() {
        let mut pad = Pad::new();
        pad.set_state(0xFFFF, 0x11, 0x22, 0x33, 0x44, PRESS);
        // Enter config: answered as a digital poll.
        let r = cfg(&mut pad, 0x43, &[1]);
        assert_eq!(&r[..5], &[0xFF, 0x41, 0x5A, !(BTN_LEFT | BTN_UP) as u8, 0xFF]);
        assert!(pad.in_config());
        // Model query.
        assert_eq!(
            cfg(&mut pad, 0x45, &[]),
            vec![0xFF, 0xF3, 0x5A, 3, 2, 0, 2, 1, 0]
        );
        assert_eq!(
            cfg(&mut pad, 0x46, &[0]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 1, 2, 0, 0x0A]
        );
        assert_eq!(
            cfg(&mut pad, 0x46, &[1]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 1, 1, 1, 0x14]
        );
        assert_eq!(
            cfg(&mut pad, 0x47, &[0]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 2, 0, 1, 0]
        );
        assert_eq!(
            cfg(&mut pad, 0x4C, &[0]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 0, 4, 0, 0]
        );
        assert_eq!(
            cfg(&mut pad, 0x4C, &[1]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 0, 7, 0, 0]
        );
        assert_eq!(
            cfg(&mut pad, 0x40, &[]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 2, 0, 0, 0x5A]
        );
        // Analog + lock.
        assert_eq!(
            cfg(&mut pad, 0x44, &[1, 3]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 0, 0, 0, 0]
        );
        assert!(pad.is_analog() && pad.is_locked());
        assert_eq!(cfg(&mut pad, 0x45, &[])[5], 1, "analog flag");
        // Actuators: byte 0 small, byte 1 large.
        let r = cfg(&mut pad, 0x4D, &[0, 1, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(&r[3..], &[0xFF; 6], "previous mapping");
        assert_eq!(
            cfg(&mut pad, 0x41, &[]),
            vec![0xFF, 0xF3, 0x5A, 0xFF, 0xFF, 3, 0, 0, 0x5A],
            "pressure capability must be visible before pressure is enabled"
        );
        // Pressure mask: all 18 bytes.
        assert_eq!(
            cfg(&mut pad, 0x4F, &[0xFF, 0xFF, 0x03]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 0, 0, 0, 0x5A]
        );
        assert_eq!(
            cfg(&mut pad, 0x41, &[]),
            vec![0xFF, 0xF3, 0x5A, 0xFF, 0xFF, 3, 0, 0, 0x5A]
        );
        // A poll in config mode: buttons + sticks.
        assert_eq!(
            poll(&mut pad, 9),
            vec![0xFF, 0xF3, 0x5A, 0xFF, 0xFF, 0x33, 0x44, 0x11, 0x22]
        );
        // Exit config: answered with the config id.
        assert_eq!(
            cfg(&mut pad, 0x43, &[0]),
            vec![0xFF, 0xF3, 0x5A, 0, 0, 0, 0, 0, 0]
        );
        assert!(!pad.in_config());
        let r = poll(&mut pad, 21);
        assert_eq!(
            &r[..9],
            &[0xFF, 0x79, 0x5A, 0xFF, 0xFF, 0x33, 0x44, 0x11, 0x22]
        );
        assert_eq!(&r[9..], &PRESS);
        // Locked: the ANALOG button does nothing.
        pad.press_analog_button();
        assert!(pad.is_analog());
    }

    #[test]
    fn analog_without_pressure_and_the_analog_button() {
        let mut pad = Pad::new();
        pad.press_analog_button();
        assert_eq!(pad.mode_id(), ID_ANALOG);
        pad.set_state(!BTN_L1, 1, 2, 3, 4, PRESS);
        assert_eq!(
            poll(&mut pad, 9),
            vec![0xFF, 0x73, 0x5A, 0xFF, !(BTN_L1 >> 8) as u8, 3, 4, 1, 2]
        );
        // A mask covering only the analog bytes keeps 0x73.
        cfg(&mut pad, 0x43, &[1]);
        cfg(&mut pad, 0x4F, &[0x3F, 0, 0]);
        cfg(&mut pad, 0x43, &[0]);
        assert_eq!(pad.mode_id(), ID_ANALOG);
        // Back to digital via 0x44 (unlocked).
        cfg(&mut pad, 0x43, &[1]);
        cfg(&mut pad, 0x44, &[0, 0]);
        cfg(&mut pad, 0x43, &[0]);
        assert_eq!(pad.mode_id(), ID_DIGITAL);
        pad.press_analog_button();
        assert_eq!(pad.mode_id(), ID_ANALOG);
        // Config-only commands outside config mode answer as polls.
        let r = cfg(&mut pad, 0x45, &[]);
        assert_eq!(r[1], ID_ANALOG);
        assert!(!pad.in_config());
    }

    #[test]
    fn rumble_follows_the_actuator_map() {
        let mut pad = Pad::new();
        // Unmapped: poll bytes move nothing.
        pad.transfer(&[1, 0x42, 0, 1, 0xC0, 0, 0, 0, 0]);
        assert_eq!(pad.rumble(), (0, 0));
        cfg(&mut pad, 0x43, &[1]);
        cfg(&mut pad, 0x4D, &[0xFF, 0x01, 0x00, 0xFF, 0xFF, 0xFF]);
        cfg(&mut pad, 0x43, &[0]);
        pad.transfer(&[1, 0x42, 0, 0, 0xC0, 1, 0, 0, 0]);
        assert_eq!(pad.rumble(), (0xFF, 0xC0));
        pad.transfer(&[1, 0x42, 0, 0, 0x10, 0, 0, 0, 0]);
        assert_eq!(pad.rumble(), (0, 0x10));
        // A short poll leaves the unmentioned motor as it was.
        pad.transfer(&[1, 0x42, 0, 0, 0x20]);
        assert_eq!(pad.rumble(), (0, 0x20));
        // Remapping away stops the motors; 0x4D answers the old map.
        cfg(&mut pad, 0x43, &[1]);
        let r = cfg(&mut pad, 0x4D, &[0xFF; 6]);
        assert_eq!(&r[3..], &[0xFF, 0x01, 0x00, 0xFF, 0xFF, 0xFF]);
        assert_eq!(pad.rumble(), (0, 0));
    }

    #[test]
    fn save_and_load_round_trip() {
        let mut pad = Pad::new();
        pad.set_state(0x1234, 5, 6, 7, 8, PRESS);
        cfg(&mut pad, 0x43, &[1]);
        cfg(&mut pad, 0x44, &[1, 3]);
        cfg(&mut pad, 0x4D, &[0, 1, 0xFF, 0xFF, 0xFF, 0xFF]);
        cfg(&mut pad, 0x4F, &[0xFF, 0xFF, 3]);
        let mut w = Writer::new();
        pad.save(&mut w);
        let mut back = Pad::new();
        back.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(back, pad);
        // Truncated or a different version: refused, state untouched.
        let mut other = Pad::new();
        assert!(
            other
                .load(&mut Reader::new(&w.buf[..w.buf.len() - 1]))
                .is_err()
        );
        assert_eq!(other, Pad::new());
        let mut bad = w.buf.clone();
        bad[0] = 99;
        assert!(other.load(&mut Reader::new(&bad)).is_err());
    }
}
