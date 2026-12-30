// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! What the vector decoders share: the models as segments, the lanes' state
//! between vector steps, and the step of a single lane.
//!
//! The symbol search uses no table: a model's segment b > 0 holds the 2^(b-1)
//! symbols of bit length b at equal frequency, so the segment of a slot is the
//! count of segment starts at or below it, and the symbol inside it a division,
//! done as a multiply by the reciprocal and one correction.

use super::{
    is_legal_end_state, model, BASE_TABLE, DRAIN, HDR0, HDR1, HDR2, IDLE, L, MAX_LANES, PROC,
};

pub(super) const SEGMENTS: usize = 10;

/// AVX2 compares u16 only as signed, so it takes the segment starts with the
/// top bit flipped; NEON compares them as they are.
const START_FLIP: u16 = if cfg!(target_arch = "x86_64") {
    0x8000
} else {
    0
};

/// A model as segments: segment 0 is symbol 0 alone in slots `1..start[1]`
/// (slot 0 is never coded), segment b > 0 the symbols of bit length b, each
/// `freq[b]` slots wide.
pub(super) struct Segments {
    eab: u8,
    q: u8,
    start: [u32; SEGMENTS + 1],
    freq: [u32; SEGMENTS],
}

impl Segments {
    const fn build(eab: usize, q: usize) -> Segments {
        let used = eab + 2;
        let mut start = [0x10000; SEGMENTS + 1];
        start[0] = 1;
        let mut b = 1;
        while b < used {
            start[b] = BASE_TABLE[eab][q][b] as u32;
            b += 1;
        }
        let mut freq = [0; SEGMENTS];
        b = 0;
        while b < used {
            freq[b] = (start[b + 1] - start[b]) >> b.saturating_sub(1);
            b += 1;
        }
        Segments {
            eab: eab as u8,
            q: q as u8,
            start,
            freq,
        }
    }

    /// `(symbol, frequency, cumulative frequency)` of a slot, as
    /// [`super::DecodeTable::entry`] gives it.
    fn entry(&self, slot: u16) -> (u32, u32, u32) {
        if slot == 0 {
            let m = model(self.eab, self.q);
            let sym = m.inverse_exact(0);
            let (f, cf) = m.forward(sym);
            return (sym.into(), f, cf);
        }
        let slot = u32::from(slot);
        let b = (1..SEGMENTS).filter(|&b| self.start[b] <= slot).count();
        let q = (slot - self.start[b]) / self.freq[b];
        (
            (1 << b >> 1) + q,
            self.freq[b],
            self.start[b] + q * self.freq[b],
        )
    }

    /// `65536 / freq`, at most 0xffff: `mulhi(offset, magic)` is the quotient
    /// or one less.
    fn magic(&self, b: usize) -> u16 {
        match self.freq[b] {
            0 => 0,
            f => (0x10000 / f).min(0xffff) as u16,
        }
    }

    /// Segment starts 1-9 for the vector search: `start - 1` (0xffff, which no
    /// slot is above, for a segment the model lacks) through [`START_FLIP`].
    fn starts(&self) -> [u16; SEGMENTS - 1] {
        std::array::from_fn(|k| (self.start[k + 1] - 1) as u16 ^ START_FLIP)
    }
}

pub(super) fn segments(eab: u8, q: u8) -> &'static Segments {
    static ALL: [[Segments; 16]; 9] = {
        let mut all = [const { [const { Segments::build(0, 0) }; 16] }; 9];
        let mut i = 0;
        while i < 9 * 16 {
            all[i / 16][i % 16] = Segments::build(i / 16, i % 16);
            i += 1;
        }
        all
    };
    &ALL[usize::from(eab)][usize::from(q)]
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
pub(super) struct V32(pub(super) [u32; 16]);

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(super) struct V16(pub(super) [u16; 16]);

pub(super) struct Lanes {
    pub(super) x: V32,
    pub(super) ib: V32,
    pub(super) in_rem: V32,
    pub(super) out_rem: V32,
    /// The symbol a full lane holds for its slot.
    pub(super) out: V32,
    /// The bytes of the fragments a lane has started: what it was fed, once done.
    pub(super) nbytes: [u32; MAX_LANES],
    /// Per segment 1-9, [`Segments::starts`] of each lane's model.
    pub(super) starts: [V16; SEGMENTS - 1],
    /// Per segment, each lane's symbol frequency and [`Segments::magic`].
    pub(super) freqs: [V16; SEGMENTS],
    pub(super) magic: [V16; SEGMENTS],
    pub(super) seg: [&'static Segments; MAX_LANES],
    pub(super) state: [u8; MAX_LANES],
    pub(super) ab: [u8; MAX_LANES],
    pub(super) eab: [u8; MAX_LANES],
    pub(super) q: [u8; MAX_LANES],
    pub(super) nfrags: [u32; MAX_LANES],
    pub(super) final_state: [u32; MAX_LANES],
    pub(super) hdr3: u32,
    pub(super) flush: u32,
    pub(super) go: u32,
    pub(super) done: u32,
    pub(super) ib_full: u32,
    pub(super) needs: u32,
    pub(super) full: u32,
    pub(super) in_proc: u32,
    pub(super) in_drain: u32,
    pub(super) pending: u32,
    pub(super) state_sum: u32,
    pub(super) target: u32,
    pub(super) lanes: usize,
    pub(super) allow_slot0: bool,
}

impl Lanes {
    pub(super) fn new(alphabet_bits: &[u8], target: u32) -> Lanes {
        let n = alphabet_bits.len();
        let mut s = Lanes {
            x: V32::default(),
            ib: V32::default(),
            in_rem: V32::default(),
            out_rem: V32::default(),
            out: V32::default(),
            nbytes: [0; MAX_LANES],
            starts: [V16([0xffff ^ START_FLIP; 16]); SEGMENTS - 1],
            freqs: [V16([0; 16]); SEGMENTS],
            magic: [V16([0; 16]); SEGMENTS],
            seg: [segments(0, 0); MAX_LANES],
            state: [IDLE; MAX_LANES],
            ab: [0; MAX_LANES],
            eab: [0; MAX_LANES],
            q: [0; MAX_LANES],
            nfrags: [0; MAX_LANES],
            final_state: [0; MAX_LANES],
            hdr3: 0,
            flush: 0,
            go: (1 << n) - 1,
            done: 0,
            ib_full: 0,
            needs: 0,
            full: 0,
            in_proc: 0,
            in_drain: 0,
            pending: (1 << n) - 1,
            state_sum: 0,
            target,
            lanes: n,
            allow_slot0: true,
        };
        s.ab[..n].copy_from_slice(alphabet_bits);
        s
    }

    pub(super) fn set_model(&mut self, j: usize, eab: u8, q: u8) {
        let s = segments(eab, q);
        self.seg[j] = s;
        for (k, v) in s.starts().into_iter().enumerate() {
            self.starts[k].0[j] = v;
        }
        for b in 0..SEGMENTS {
            self.freqs[b].0[j] = s.freq[b] as u16;
            self.magic[b].0[j] = s.magic(b);
        }
    }

    fn need_byte(&self, j: usize) -> bool {
        self.ib_full >> j & 1 == 0
            && match self.state[j] {
                HDR0 | HDR1 | HDR2 => true,
                PROC => self.in_rem.0[j] > 0,
                _ => false,
            }
    }

    /// Phase 1 of lane `j`, as the scalar decoder runs it; `None` on an error.
    fn step_one(&mut self, j: usize) -> Option<()> {
        let bit = 1u32 << j;
        let old = self.state[j];
        match old {
            PROC | DRAIN => {
                let p1 = self.x.0[j];
                // An unstalled PROCESSING lane always has a buffered byte.
                let take = old == PROC && p1 < L;
                let x = if take { p1 << 8 | self.ib.0[j] } else { p1 };
                if take {
                    self.ib_full &= !bit;
                    self.in_rem.0[j] -= 1;
                }
                self.x.0[j] = x;
                if x > L && self.out_rem.0[j] != 0 {
                    if x as u16 == 0 && !self.allow_slot0 {
                        return None;
                    }
                    let (sym, f, cf) = self.seg[j].entry(x as u16);
                    self.out.0[j] = sym;
                    self.out_rem.0[j] -= 1;
                    self.x.0[j] = f
                        .wrapping_mul(x >> 16)
                        .wrapping_add(x & 0xffff)
                        .wrapping_sub(cf);
                    self.full |= bit;
                }
                if old == PROC && self.in_rem.0[j] != 0 {
                    self.needs |= u32::from(take) << j;
                    return Some(());
                }
                if old == DRAIN && x > L {
                    return Some(());
                }
                if old == DRAIN && self.flush & bit != 0 && !is_legal_end_state(x) {
                    return None;
                }
                self.in_proc &= !bit;
                self.in_drain &= !bit;
                if self.out_rem.0[j] == 0 {
                    self.done |= bit;
                    self.state[j] = IDLE;
                    self.final_state[j] = self.x.0[j];
                } else if old == PROC && x != L {
                    self.state[j] = DRAIN;
                    self.in_drain |= bit;
                } else {
                    self.state[j] = HDR0;
                    if self.flush & bit != 0 {
                        self.x.0[j] = 0;
                    }
                }
            }
            IDLE => {
                if self.go & bit != 0 {
                    self.go &= !bit;
                    self.state[j] = HDR0;
                    self.out_rem.0[j] = self.target;
                    self.x.0[j] = 0;
                }
            }
            HDR0 => {
                if self.ib_full & bit != 0 {
                    let b = self.ib.0[j] as u8;
                    self.ib_full &= !bit;
                    self.in_rem.0[j] = 0;
                    self.state[j] = HDR1;
                    self.q[j] = b & 15;
                    self.hdr3 = self.hdr3 & !bit | u32::from(b >> 5 & 1) << j;
                    self.flush = self.flush & !bit | u32::from(b >> 4 & 1) << j;
                    let e = (i32::from(self.ab[j]) - i32::from(b >> 6)) & 15;
                    self.nfrags[j] += 1;
                    if e > 8 {
                        return None;
                    }
                    self.eab[j] = e as u8;
                }
            }
            HDR1 => {
                if self.ib_full & bit != 0 {
                    self.ib_full &= !bit;
                    self.set_model(j, self.eab[j], self.q[j]);
                    let b = self.ib.0[j];
                    if self.hdr3 & bit != 0 {
                        self.in_rem.0[j] = b;
                        self.state[j] = HDR2;
                    } else {
                        self.in_rem.0[j] = b + 1;
                        self.nbytes[j] += 2 + self.in_rem.0[j];
                        self.state[j] = PROC;
                        self.in_proc |= bit;
                    }
                }
            }
            _ => {
                if self.ib_full & bit != 0 {
                    self.ib_full &= !bit;
                    self.in_rem.0[j] = (self.ib.0[j] << 8 | self.in_rem.0[j] & 0xff) + 257;
                    self.nbytes[j] += 3 + self.in_rem.0[j];
                    self.state[j] = PROC;
                    self.in_proc |= bit;
                }
            }
        }
        self.state_sum = self.state_sum - u32::from(old) + u32::from(self.state[j]);
        if self.done & bit != 0 && self.full & bit == 0 {
            self.pending &= !bit;
        }
        self.needs |= u32::from(self.need_byte(j)) << j;
        Some(())
    }

    /// [`Lanes::step_one`] for each lane in `lanes`, with `out_rem` rebuilt
    /// first: a running lane has decoded `row` symbols, one more if its slot
    /// holds one, and one more if it is full.
    #[cold]
    #[inline(never)]
    pub(super) fn step_lanes(&mut self, mut lanes: u32, row: u32, slots: u32) -> Option<()> {
        for j in 0..self.lanes {
            self.out_rem.0[j] = self
                .target
                .wrapping_sub(row + (slots >> j & 1) + (self.full >> j & 1));
        }
        while lanes != 0 {
            let j = lanes.trailing_zeros() as usize;
            lanes &= lanes - 1;
            self.step_one(j)?;
        }
        Some(())
    }
}

/// Per 8-bit mask, its lowest `k` set bits, for each `k` up to 8.
pub(super) const KEEP: [[u8; 9]; 256] = {
    let mut t = [[0u8; 9]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut j, mut k, mut kept) = (0, 1, 0u8);
        while j < 8 {
            if m >> j & 1 == 1 {
                kept |= 1 << j;
                t[m][k] = kept;
                k += 1;
            }
            j += 1;
        }
        while k < 9 {
            t[m][k] = kept;
            k += 1;
        }
        m += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_match_the_decode_table_for_every_slot() {
        for eab in 0..9u8 {
            for q in 0..16u8 {
                let table = model(eab, q).decode_table().unwrap();
                let seg = segments(eab, q);
                for slot in 0..=u16::MAX {
                    let (sym, f, cf) = table.entry(slot);
                    assert_eq!(
                        seg.entry(slot),
                        (sym.into(), f, cf),
                        "model {eab}/{q}, slot {slot}"
                    );
                }
            }
        }
    }
}
