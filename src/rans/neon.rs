// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! [`super::decode_lanes_fast`] with the lanes' state in NEON vectors.
//!
//! `avx2.rs` for aarch64, clock for clock: the lanes that are mid-fragment step
//! together, a u16 a lane (the state as two halves), a lane that reads a header
//! byte or ends its fragment steps on its own, and symbols come out one row per
//! lockstep release. The 16 lanes take two registers here. The symbol search is
//! the one [`super::lanes`] describes, but finds the segment by halving instead
//! of counting: half the compares, and fewer selects behind one another.
//!
//! Every error, and every input outside the checked range, returns `None`: the
//! caller then runs the scalar decoder, which reports the exact error.
#![warn(unsafe_op_in_unsafe_fn)]

use super::lanes::{Lanes, KEEP, SEGMENTS, V16};
use super::{
    is_legal_end_state, LaneOutput, LaneStats, FEED_WINDOW, LANES, MAX_LANES, RECORDS1, RECORDS2,
    RECORD_SLACK,
};
use std::arch::aarch64::*;

/// NEON is part of the aarch64 baseline.
pub fn available() -> bool {
    !cfg!(feature = "force-scalar")
}

/// A u16 for each of the 16 lanes.
type Row = [uint16x8_t; 2];

/// Per 8-bit mask, how many of its bits lie below each of its set bits, and an
/// index outside the byte window for each clear one.
const RANK: [[u8; 8]; 256] = {
    let mut t = [[0x80u8; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut j, mut below) = (0, 0);
        while j < 8 {
            if m >> j & 1 == 1 {
                t[m][j] = below;
                below += 1;
            }
            j += 1;
        }
        m += 1;
    }
    t
};

/// Per 8-bit mask, its set bits: a load where `count_ones` goes through a
/// vector register and back.
const COUNT: [u8; 256] = {
    let mut t = [0; 256];
    let mut m = 0;
    while m < 256 {
        t[m] = (m as u8).count_ones() as u8;
        m += 1;
    }
    t
};

#[inline]
#[target_feature(enable = "neon")]
fn load(v: &[u16; 16]) -> Row {
    // SAFETY: 16 u16 are two vectors.
    unsafe { [vld1q_u16(v.as_ptr()), vld1q_u16(v.as_ptr().add(8))] }
}

#[inline]
#[target_feature(enable = "neon")]
fn store(v: &mut [u16; 16], a: Row) {
    // SAFETY: as for `load`.
    unsafe {
        vst1q_u16(v.as_mut_ptr(), a[0]);
        vst1q_u16(v.as_mut_ptr().add(8), a[1]);
    }
}

const LANE_BITS: [u16; 16] = {
    let mut t = [0; 16];
    let mut j = 0;
    while j < 16 {
        t[j] = 1 << j;
        j += 1;
    }
    t
};

/// A 16-bit mask as one all-ones or all-zero u16 a lane.
#[inline]
#[target_feature(enable = "neon")]
fn expand(m: u32) -> Row {
    let bits = load(&LANE_BITS);
    let m = vdupq_n_u16(m as u16);
    [vtstq_u16(m, bits[0]), vtstq_u16(m, bits[1])]
}

/// The lanes of a row of all-ones or all-zero u16, as a 16-bit mask.
#[inline]
#[target_feature(enable = "neon")]
fn movemask(r: Row) -> u32 {
    let bits = load(&LANE_BITS);
    // No bit is in both halves, so the sum of all of them carries nowhere.
    let both = vorrq_u16(vandq_u16(r[0], bits[0]), vandq_u16(r[1], bits[1]));
    vaddvq_u16(both).into()
}

/// What the feed and the vector step change every clock, in registers, a u16
/// a lane (the state as two halves); lanes in `wide` have more bytes left in
/// the fragment than a u16 holds, and step one at a time.
///
/// It stays in registers only while no call takes its address, so its
/// functions are always inlined. That rules out `target_feature` on them, and
/// makes them unsafe: the target must have NEON.
struct Hot {
    xh: Row,
    xl: Row,
    ib: [uint8x8_t; 2],
    in_rem: Row,
    out: Row,
    /// `in_proc` a lane: only the single steps change it.
    proc_: Row,
    wide: u32,
    ib_full: u32,
    needs: u32,
    full: u32,
    in_proc: u32,
    in_drain: u32,
    pending: u32,
    state_sum: u32,
}

impl Hot {
    #[inline(always)]
    unsafe fn load(s: &Lanes) -> Hot {
        let mut wide = 0;
        for (j, &rem) in s.in_rem.0.iter().enumerate() {
            wide |= u32::from(rem > 0xffff) << j;
        }
        // SAFETY: the caller has NEON.
        unsafe {
            let ib = load(&s.ib.0.map(|v| v as u16));
            Hot {
                xh: load(&s.x.0.map(|v| (v >> 16) as u16)),
                xl: load(&s.x.0.map(|v| v as u16)),
                ib: [vmovn_u16(ib[0]), vmovn_u16(ib[1])],
                in_rem: load(&s.in_rem.0.map(|v| v.min(0xffff) as u16)),
                out: load(&s.out.0.map(|v| v as u16)),
                proc_: expand(s.in_proc),
                wide,
                ib_full: s.ib_full,
                needs: s.needs,
                full: s.full,
                in_proc: s.in_proc,
                in_drain: s.in_drain,
                pending: s.pending,
                state_sum: s.state_sum,
            }
        }
    }

    #[inline(always)]
    unsafe fn store(&self, s: &mut Lanes) {
        let mut v = [[0; 16]; 5];
        // SAFETY: the caller has NEON.
        unsafe {
            let ib = [vmovl_u8(self.ib[0]), vmovl_u8(self.ib[1])];
            store(&mut v[0], self.xh);
            store(&mut v[1], self.xl);
            store(&mut v[2], ib);
            store(&mut v[3], self.in_rem);
            store(&mut v[4], self.out);
        }
        for j in 0..MAX_LANES {
            s.x.0[j] = u32::from(v[0][j]) << 16 | u32::from(v[1][j]);
            s.ib.0[j] = v[2][j].into();
            if self.wide >> j & 1 == 0 {
                s.in_rem.0[j] = v[3][j].into();
            }
            s.out.0[j] = v[4][j].into();
        }
        s.ib_full = self.ib_full;
        s.needs = self.needs;
        s.full = self.full;
        s.in_proc = self.in_proc;
        s.in_drain = self.in_drain;
        s.pending = self.pending;
        s.state_sum = self.state_sum;
    }

    /// The state's halves of lanes `8i..8i + 8` with a byte shifted in where
    /// `take` says so.
    #[inline(always)]
    unsafe fn renormalized(&self, i: usize, take: uint16x8_t) -> (uint16x8_t, uint16x8_t) {
        let (xh, xl) = (self.xh[i], self.xl[i]);
        // SAFETY: the caller has NEON.
        unsafe {
            let high = vsriq_n_u16::<8>(vshlq_n_u16::<8>(xh), xl);
            let low = vsliq_n_u16::<8>(vmovl_u8(self.ib[i]), xl);
            (vbslq_u16(take, high, xh), vbslq_u16(take, low, xl))
        }
    }

    /// Phase 1 of every lane in `run` at once, all of them in PROC or DRAIN
    /// with symbols left to decode, except the lanes that would end their
    /// fragment or decode slot 0: those are left as they were, and returned.
    /// Only `LANES` may have a lane with a ninth segment (an alphabet of 512).
    #[inline(always)]
    unsafe fn step_vector<const OUT: u8>(&mut self, s: &Lanes, run: u32) -> u32 {
        let nine = OUT == LANES;
        // SAFETY: the caller has NEON; a V16 is two vectors.
        unsafe {
            let zero = vdupq_n_u16(0);
            let one = vdupq_n_u16(1);
            let l_high = vdupq_n_u16(256);
            let act = expand(run);
            let (mut take, mut dec, mut bad) = ([zero; 2], [zero; 2], [zero; 2]);
            let (mut xh, mut xl) = ([zero; 2], [zero; 2]);
            for i in 0..2 {
                let running = vandq_u16(act[i], self.proc_[i]);
                take[i] = vandq_u16(running, vcltq_u16(self.xh[i], l_high));
                (xh[i], xl[i]) = self.renormalized(i, take[i]);
                // x > L: the high half above 256, or 256 with something in the low half.
                let above = vcgtq_u16(vorrq_u16(xh[i], vminq_u16(xl[i], one)), l_high);
                dec[i] = vandq_u16(act[i], above);
                let last_byte = vandq_u16(take[i], vceqq_u16(self.in_rem[i], one));
                let drain_end = vbicq_u16(vbicq_u16(act[i], self.proc_[i]), above);
                let slot0 = vandq_u16(dec[i], vceqzq_u16(xl[i]));
                bad[i] = vorrq_u16(vorrq_u16(last_byte, drain_end), slot0);
            }
            let mut bad_lanes = 0;
            if vmaxvq_u16(vorrq_u16(bad[0], bad[1])) != 0 {
                for i in 0..2 {
                    take[i] = vbicq_u16(take[i], bad[i]);
                    dec[i] = vbicq_u16(dec[i], bad[i]);
                    (xh[i], xl[i]) = self.renormalized(i, take[i]);
                }
                bad_lanes = movemask(bad);
            }

            for i in 0..2 {
                let half = |v: &V16| vld1q_u16(v.0.as_ptr().add(8 * i));
                let slot = xl[i];
                // Per segment its start less one, frequency and magic. Each
                // compare drops the half of the segments the slot is not in:
                // `r4` says it is in segment 4 or a later one.
                let mut v: [[uint16x8_t; SEGMENTS]; 3] = [
                    std::array::from_fn(|b| if b == 0 { zero } else { half(&s.starts[b - 1]) }),
                    std::array::from_fn(|b| half(&s.freqs[b])),
                    std::array::from_fn(|b| half(&s.magic[b])),
                ];
                let r8 = vcgtq_u16(slot, v[0][8]);
                let r4 = vcgtq_u16(slot, v[0][4]);
                for v in &mut v {
                    for b in 0..4 {
                        v[b] = vbslq_u16(r4, v[b + 4], v[b]);
                    }
                }
                let r2 = vcgtq_u16(slot, v[0][2]);
                for v in &mut v {
                    for b in 0..2 {
                        v[b] = vbslq_u16(r2, v[b + 2], v[b]);
                    }
                }
                let r1 = vcgtq_u16(slot, v[0][1]);
                let seg = vbslq_u16(vdupq_n_u16(4), r4, vandq_u16(r2, vdupq_n_u16(2)));
                let mut seg = vbslq_u16(r8, vdupq_n_u16(8), vsubq_u16(seg, r1));
                if nine {
                    let r9 = vcgtq_u16(slot, v[0][9]);
                    for v in &mut v {
                        v[8] = vbslq_u16(r9, v[9], v[8]);
                    }
                    seg = vsubq_u16(seg, r9);
                }
                let [start, f, m] = v.map(|v| vbslq_u16(r8, v[8], vbslq_u16(r1, v[1], v[0])));
                let off = vsubq_u16(vsubq_u16(slot, one), start);

                let q = vuzp2q_u16(
                    vreinterpretq_u16_u32(vmull_u16(vget_low_u16(off), vget_low_u16(m))),
                    vreinterpretq_u16_u32(vmull_high_u16(off, m)),
                );
                let r = vmlsq_u16(off, q, f);
                let q = vsubq_u16(q, vcgeq_u16(r, f));
                // Below f already, or the subtraction does not wrap.
                let r = vminq_u16(r, vsubq_u16(r, f));
                // The segment's first symbol is 1 << segment >> 1.
                let sym = vsraq_n_u16::<1>(q, vshlq_u16(one, vreinterpretq_s16_u16(seg)));

                let low = vaddw_u16(
                    vmull_u16(vget_low_u16(xh[i]), vget_low_u16(f)),
                    vget_low_u16(r),
                );
                let high = vaddw_high_u16(vmull_high_u16(xh[i], f), r);
                let (low, high) = (vreinterpretq_u16_u32(low), vreinterpretq_u16_u32(high));
                self.out[i] = vbslq_u16(dec[i], sym, self.out[i]);
                self.xh[i] = vbslq_u16(dec[i], vuzp2q_u16(low, high), xh[i]);
                self.xl[i] = vbslq_u16(dec[i], vuzp1q_u16(low, high), xl[i]);
                self.in_rem[i] = vaddq_u16(self.in_rem[i], take[i]);
            }
            let took = movemask(take);
            self.ib_full &= !took;
            self.needs |= took;
            self.full |= movemask(dec);
            bad_lanes
        }
    }
}

/// Eight rows of eight as columns: each round interleaves the first four with
/// the last four.
#[inline]
#[target_feature(enable = "neon")]
fn transpose(mut r: [uint16x8_t; 8]) -> [uint16x8_t; 8] {
    for _ in 0..3 {
        r = [
            vzip1q_u16(r[0], r[4]),
            vzip2q_u16(r[0], r[4]),
            vzip1q_u16(r[1], r[5]),
            vzip2q_u16(r[1], r[5]),
            vzip1q_u16(r[2], r[6]),
            vzip2q_u16(r[2], r[6]),
            vzip1q_u16(r[3], r[7]),
            vzip2q_u16(r[3], r[7]),
        ];
    }
    r
}

/// Rows `first..first + 8` of the lanes from `rows`, the symbols of a release each.
#[inline]
#[target_feature(enable = "neon")]
fn transpose_into(rows: &[Row; 8], symbols: &mut [u16], target: usize, lanes: usize, first: usize) {
    assert!(first + 8 <= target && lanes <= MAX_LANES && symbols.len() >= lanes * target);
    for half in 0..2 {
        let columns = transpose(rows.map(|r| r[half]));
        for (k, c) in columns.into_iter().enumerate() {
            let lane = 8 * half + k;
            if lane < lanes {
                // SAFETY: the assert keeps the store inside `symbols`.
                unsafe { vst1q_u16(symbols.as_mut_ptr().add(lane * target + first), c) };
            }
        }
    }
}

/// [`super::decode_lanes_fast`]'s output for valid input, `None` for anything
/// else.
#[target_feature(enable = "neon")]
pub fn decode(data: &[u8], alphabet_bits: &[u8], target: usize) -> Option<LaneOutput> {
    let n = alphabet_bits.len();
    if n == 0 || n > MAX_LANES || target == 0 || target > u32::MAX as usize / 2 {
        return None;
    }
    let mut symbols = Vec::new();
    symbols.try_reserve_exact(n.checked_mul(target)?).ok()?;
    symbols.resize(n * target, 0u16);
    let mut s = Lanes::new(alphabet_bits, target as u32);
    let (consumed, cycles) = run::<LANES>(&mut s, data, &mut symbols, &mut [])?;
    let stats = (0..n)
        .map(|j| LaneStats {
            bytes: s.nbytes[j],
            fragments: s.nfrags[j],
            final_state: s.final_state[j],
        })
        .collect();
    Some(LaneOutput {
        lanes: n,
        target,
        symbols,
        consumed,
        cycles,
        stats,
    })
}

/// [`super::decode_records`] for the arguments it checked, into its buffer:
/// `None` for anything [`decode`] would not return, or a symbol decoded from
/// slot 0 (the alphabet check needs those).
#[target_feature(enable = "neon")]
pub fn decode_records(
    data: &[u8],
    alphabet_bits: &[u8],
    target: usize,
    per: usize,
    records: &mut [u8],
) -> Option<(usize, u64)> {
    let mut s = Lanes::new(alphabet_bits, target as u32);
    s.allow_slot0 = false;
    if per == 1 {
        run::<RECORDS1>(&mut s, data, &mut [], records)
    } else {
        run::<RECORDS2>(&mut s, data, &mut [], records)
    }
}

/// The clocks of [`decode`], the released rows going to `symbols` (`LANES`)
/// or to records of one or two symbols a lane.
#[target_feature(enable = "neon")]
fn run<const OUT: u8>(
    s: &mut Lanes,
    data: &[u8],
    symbols: &mut [u16],
    records: &mut [u8],
) -> Option<(usize, u64)> {
    let n = s.lanes;
    let target = s.target as usize;
    if s.ab[..n].iter().any(|&ab| ab > 8) || data.is_empty() {
        return None;
    }
    let stride = n * usize::from(OUT);
    assert!(match OUT {
        LANES => symbols.len() == n * target,
        _ => records.len() >= target / usize::from(OUT) * stride + RECORD_SLACK,
    });
    let len = data.len();
    let max_cycles = 64u64
        .saturating_mul(
            (n as u64)
                .saturating_mul(target as u64)
                .saturating_add(len as u64),
        )
        .saturating_add(1000);
    let (mut pos, mut slots, mut cycle, mut last_change, mut row) =
        (0usize, 0u32, 0u64, 0u64, 0usize);
    let mut cur = [vdupq_n_u16(0); 2];
    let mut rows = [cur; 8];
    let mut first = vdupq_n_u8(0);
    // SAFETY: this function has NEON, here and for `h` below.
    let mut h = unsafe { Hot::load(s) };
    loop {
        if cycle >= max_cycles {
            return None;
        }
        // Phase 0: the low lanes win the feeder; unserved requests and
        // occupied slots hold a lane for the clock.
        let pos_before = pos;
        let blocked = h.full & slots;
        let requests = h.needs & !blocked;
        let avail = (len - pos).min(FEED_WINDOW);
        let (req_low, req_high) = ((requests & 0xff) as usize, (requests >> 8 & 0xff) as usize);
        let below_high = usize::from(COUNT[req_low]);
        let wanted = below_high + usize::from(COUNT[req_high]);
        // Most clocks serve every request. Predicting that lets the clock go on
        // without waiting for the lookups.
        let (low, high) = if wanted <= avail {
            (req_low as u8, req_high as u8)
        } else {
            (
                KEEP[req_low][avail],
                KEEP[req_high][avail.saturating_sub(below_high)],
            )
        };
        let fed = u32::from(low) | u32::from(high) << 8;
        // A fed lane takes the byte at its rank among the requests, which `fed`
        // keeps the lowest of; the others' indices leave their byte alone. The
        // high lanes' bytes start after those of the low lanes.
        let mut tail;
        let window: &[u8; 16] = match data.get(pos..pos + 16) {
            Some(b) => b.try_into().unwrap(),
            None => {
                tail = [0; 16];
                tail[..len - pos].copy_from_slice(&data[pos..]);
                &tail
            }
        };
        // SAFETY: `below_high` is at most 8, so both loads are inside `window`.
        unsafe {
            let bytes = |at| vcombine_u8(vld1_u8(window.as_ptr().add(at)), vdup_n_u8(0));
            let rank = |m: u8| vld1_u8(RANK[usize::from(m)].as_ptr());
            h.ib[0] = vqtbx1_u8(h.ib[0], bytes(0), rank(low));
            h.ib[1] = vqtbx1_u8(h.ib[1], bytes(below_high), rank(high));
        }
        h.ib_full |= fed;
        pos += wanted.min(avail);
        let stalled = blocked | (requests & !fed);
        let pushes = h.full & !stalled;
        slots |= pushes;
        let pushed = expand(pushes);
        for i in 0..2 {
            cur[i] = vbslq_u16(pushed[i], h.out[i], cur[i]);
        }
        h.needs &= stalled;
        h.full &= stalled;

        // Phase 1. A lane whose slot holds its last symbol has none to decode.
        let state_before = h.state_sum;
        let run = h.pending & !stalled;
        let exhausted = match target - row {
            0 => !0,
            1 => slots,
            _ => 0,
        };
        let vector = run & (h.in_proc | h.in_drain) & !exhausted & !h.wide;
        let mut scalar = run & !vector;
        if vector != 0 {
            scalar |= unsafe { h.step_vector::<OUT>(s, vector) };
        }
        if scalar != 0 {
            unsafe { h.store(s) };
            s.step_lanes(scalar, row as u32, slots)?;
            h = unsafe { Hot::load(s) };
        }
        if slots & h.pending == h.pending {
            if slots != 0 {
                if row == target {
                    return None;
                }
                if OUT == LANES {
                    rows[row & 7] = cur;
                    if row & 7 == 7 {
                        transpose_into(&rows, symbols, target, n, row - 7);
                    }
                } else {
                    let bytes =
                        vuzp1q_u8(vreinterpretq_u8_u16(cur[0]), vreinterpretq_u8_u16(cur[1]));
                    // SAFETY: the stores end within `RECORD_SLACK` past the last record.
                    unsafe {
                        if OUT == RECORDS1 {
                            vst1q_u8(records.as_mut_ptr().add(row * stride), bytes);
                        } else if row & 1 == 0 {
                            first = bytes;
                        } else {
                            let at = records.as_mut_ptr().add(row / 2 * stride);
                            vst1q_u8(at, vzip1q_u8(first, bytes));
                            vst1q_u8(at.add(16), vzip2q_u8(first, bytes));
                        }
                    }
                }
                row += 1;
            }
            slots = 0;
        }
        cycle += 1;
        if h.pending == 0 {
            break;
        }
        if cycle == 1 || pos != pos_before || pushes != 0 || h.state_sum != state_before {
            last_change = cycle;
        } else if cycle - last_change > 64 {
            return None;
        }
    }
    unsafe { h.store(s) };
    if row != target || s.final_state[..n].iter().any(|&x| !is_legal_end_state(x)) {
        return None;
    }
    if OUT == LANES {
        for k in target & !7..target {
            let mut row = [0u16; MAX_LANES];
            store(&mut row, rows[k & 7]);
            for (lane, &sym) in row[..n].iter().enumerate() {
                symbols[lane * target + k] = sym;
            }
        }
    }
    Some((pos, cycle))
}

#[cfg(test)]
mod tests {
    use super::super::model;
    use super::*;

    #[test]
    fn dispatch_respects_the_scalar_override() {
        assert_eq!(available(), !cfg!(feature = "force-scalar"));
    }

    #[test]
    fn vector_step_matches_the_decode_table_for_every_slot() {
        for eab in 0..9u8 {
            for q in 0..16u8 {
                let table = model(eab, q).decode_table().unwrap();
                // Sixteen DRAIN lanes, one slot each; slot 0 is left to the scalar step.
                for first in (0..0x10000u32).step_by(16) {
                    let mut s = Lanes::new(&[8; 16], 2);
                    for j in 0..16 {
                        s.set_model(j, eab, q);
                        s.x.0[j] = 0x0123_0000 | (first + j as u32);
                    }
                    s.in_drain = 0xffff;
                    // SAFETY: NEON is part of the aarch64 baseline.
                    let left = unsafe {
                        let mut h = Hot::load(&s);
                        let left = if eab < 8 && q & 1 == 0 {
                            h.step_vector::<RECORDS1>(&s, 0xffff)
                        } else {
                            h.step_vector::<LANES>(&s, 0xffff)
                        };
                        h.store(&mut s);
                        left
                    };
                    assert_eq!(left, u32::from(first == 0));
                    for j in usize::from(first == 0)..16 {
                        let slot = first + j as u32;
                        let (sym, f, cf) = table.entry(slot as u16);
                        assert_eq!(s.out.0[j], u32::from(sym), "model {eab}/{q}, slot {slot}");
                        assert_eq!(
                            s.x.0[j],
                            f * 0x0123 + slot - cf,
                            "model {eab}/{q}, slot {slot}"
                        );
                    }
                }
            }
        }
    }
}
