//! Savestate plumbing for the IOP kernel's state: a small trait over the
//! shared `aruan_snap` writer / reader, with a macro for plain structs.

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};

pub trait Snap: Sized {
    fn put(&self, w: &mut Writer);
    fn get(r: &mut Reader) -> Result<Self, String>;
}

macro_rules! snap_prim {
    ($t:ty, $w:ident, $r:ident) => {
        impl Snap for $t {
            fn put(&self, w: &mut Writer) {
                w.$w(*self);
            }
            fn get(r: &mut Reader) -> Result<Self, String> {
                r.$r()
            }
        }
    };
}

snap_prim!(u8, u8, u8);
snap_prim!(u16, u16, u16);
snap_prim!(u32, u32, u32);
snap_prim!(i32, i32, i32);
snap_prim!(u64, u64, u64);
snap_prim!(bool, bool, bool);

impl Snap for usize {
    fn put(&self, w: &mut Writer) {
        w.u64(*self as u64);
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok(r.u64()? as usize)
    }
}

impl Snap for String {
    fn put(&self, w: &mut Writer) {
        w.bytes(self.as_bytes());
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        String::from_utf8(r.bytes()?).map_err(|_| "iopk: bad string".to_string())
    }
}

/// Upper bound for any element count read back (a corrupt length must not
/// allocate without limit).
const MAX_LEN: u32 = 1 << 24;

fn len(r: &mut Reader) -> Result<usize, String> {
    let n = r.u32()?;
    if n > MAX_LEN {
        return Err("iopk: bad length".into());
    }
    Ok(n as usize)
}

impl<T: Snap> Snap for Vec<T> {
    fn put(&self, w: &mut Writer) {
        w.u32(self.len() as u32);
        for x in self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        let n = len(r)?;
        let mut v = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            v.push(T::get(r)?);
        }
        Ok(v)
    }
}

impl<T: Snap> Snap for VecDeque<T> {
    fn put(&self, w: &mut Writer) {
        w.u32(self.len() as u32);
        for x in self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok(Vec::<T>::get(r)?.into())
    }
}

impl<T: Snap> Snap for Option<T> {
    fn put(&self, w: &mut Writer) {
        match self {
            Some(x) => {
                w.bool(true);
                x.put(w);
            }
            None => w.bool(false),
        }
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok(if r.bool()? { Some(T::get(r)?) } else { None })
    }
}

impl<T: Snap, const N: usize> Snap for [T; N] {
    fn put(&self, w: &mut Writer) {
        for x in self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        let mut v = Vec::with_capacity(N);
        for _ in 0..N {
            v.push(T::get(r)?);
        }
        v.try_into().map_err(|_| "iopk: array".to_string())
    }
}

impl<A: Snap, B: Snap> Snap for (A, B) {
    fn put(&self, w: &mut Writer) {
        self.0.put(w);
        self.1.put(w);
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?))
    }
}

impl<A: Snap, B: Snap, C: Snap> Snap for (A, B, C) {
    fn put(&self, w: &mut Writer) {
        self.0.put(w);
        self.1.put(w);
        self.2.put(w);
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?, C::get(r)?))
    }
}

impl<A: Snap, B: Snap, C: Snap, D: Snap> Snap for (A, B, C, D) {
    fn put(&self, w: &mut Writer) {
        self.0.put(w);
        self.1.put(w);
        self.2.put(w);
        self.3.put(w);
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok((A::get(r)?, B::get(r)?, C::get(r)?, D::get(r)?))
    }
}

/// `Snap` for a struct with named fields, written in the listed order.
macro_rules! snap_struct {
    ($t:ident { $($f:ident),* $(,)? }) => {
        impl $crate::iopk::snap::Snap for $t {
            fn put(&self, w: &mut aruan_snap::Writer) {
                $( $crate::iopk::snap::Snap::put(&self.$f, w); )*
            }
            fn get(r: &mut aruan_snap::Reader) -> Result<Self, String> {
                Ok($t { $( $f: $crate::iopk::snap::Snap::get(r)?, )* })
            }
        }
    };
}

pub(crate) use snap_struct;
