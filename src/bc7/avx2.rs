// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! [`super::rebuild`] with AVX2 and BMI2, for CPUs that run `pext` in hardware.
//!
//! A block's three endpoint rows are one vector and its two index sets
//! another, whatever its mode: a [`Shape`] per mode, rotation and index
//! selection holds the masks, factors and shuffles that differ, so that no
//! branch depends on the control.
//!
//! * Endpoints: lanes 2-9 lie in a record as rows 0 and 1 do in a state, and
//!   a shuffle brings row 2's lanes together. The rows a state lacks are kept
//!   as copies of its row 0, which is what they predict.
//! * Indices: shuffles as tables of 16 split each symbol in its two codes and
//!   turn a code into the residual.
//! * Packing: a shuffle puts the endpoint bytes in the block's field order,
//!   the bytes with p-bits once more behind them, and one `pext` a word drops
//!   the bits that are not in the block. An index set is one word, a nibble a
//!   pixel, and one more `pext`.
//!
//! AMD and Hygon CPUs before family 19h (Zen 3) run `pext` in microcode; there
//! [`fast`] is false and the scalar [`super::rebuild`] runs.
#![warn(unsafe_op_in_unsafe_fn)]

use super::{
    channel_order, control_code, index_residual, kind, Control, Run, State, Tables, ANCHOR_2,
    ANCHOR_3A, ANCHOR_3B, PARTITION_BITS,
};
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Whether the CPU has the instructions [`assemble_complete`] is built for.
pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2")
}

/// Whether to rebuild blocks with [`assemble_complete`]: the CPU has it
/// ([`available`]) and runs `pext` in hardware.
pub fn fast() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| available() && !microcoded())
}

/// AMD and Hygon CPUs before family 19h (Zen 1 and Zen 2, Hygon's Dhyana)
/// run `pext` and `pdep` in microcode.
fn microcoded() -> bool {
    // SAFETY: every x86-64 CPU has CPUID leaves 0 and 1.
    #[allow(unused_unsafe)]
    let (id, eax) = unsafe { (__cpuid(0), __cpuid(1).eax) };
    let vendor = [id.ebx, id.edx, id.ecx].map(u32::to_le_bytes);
    let base = eax >> 8 & 0xf;
    let family = if base == 0xf {
        base + (eax >> 20 & 0xff)
    } else {
        base
    };
    matches!(vendor.as_flattened(), b"AuthenticAMD" | b"HygonGenuine") && family < 0x19
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct Bytes([u8; 32]);

const ZERO: Bytes = Bytes([0; 32]);

impl Bytes {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(&self) -> __m256i {
        // SAFETY: 32 aligned bytes.
        unsafe { _mm256_load_si256(self.0.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(&mut self, v: __m256i) {
        // SAFETY: 32 aligned bytes.
        unsafe { _mm256_store_si256(self.0.as_mut_ptr().cast(), v) }
    }
}

/// A [`State`] as later blocks refer to it.
#[derive(Clone, Copy)]
struct Past {
    /// The three endpoint rows, row 0 in place of those the block lacks.
    ep: Bytes,
    ix: Bytes,
}

const NOTHING: Past = Past { ep: ZERO, ix: ZERO };

impl Past {
    fn of(st: &State) -> Past {
        let row = |r: usize| st.ep[if r < usize::from(st.subsets) { r } else { 0 }];
        let mut past = NOTHING;
        for (r, to) in past.ep.0.as_chunks_mut::<8>().0[..3].iter_mut().enumerate() {
            to.copy_from_slice(&row(r));
        }
        past.ix.0.copy_from_slice(st.ix.as_flattened());
        past
    }
}

/// What a control but for its partition does to a block.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// The top `precision` bits of each endpoint byte the block has.
    ep_keep: Bytes,
    /// Per pair of endpoint bytes, the factor (a u16) that aligns a residual
    /// to the top of its byte.
    ep_align: Bytes,
    /// [`Past::ep`] from the block's rows, as indices of u32.
    fill: Bytes,
    /// The index bits of each byte, set 0 in the low half.
    ix_keep: Bytes,
    /// Per set, the residual of each index code.
    ix_residual: Bytes,
    /// The bytes of three words of endpoint fields, in block order, from rows
    /// 0 and 1 and from row 2.
    fields: [Bytes; 2],
    /// The bits of those words that are in the block.
    field_bits: [u64; 3],
    /// Where they go: the first in the block's low word, the second from
    /// there on across both, the third in the high word.
    field_at: [u32; 3],
    /// The mode bit, rotation and index selection.
    header: u64,
    partition_at: u32,
    /// Subsets - 1, for [`ANCHOR_TOPS`].
    anchors: usize,
    /// Per index set, the index bits of each nibble and where they go.
    index_bits: [u64; 2],
    index_runs: [Run; 2],
}

impl Shape {
    fn of(c: Control) -> Shape {
        let mode = u32::from(c.mode);
        let (subsets, prec) = (c.subsets(), c.precision());
        let mut s = Shape {
            ep_keep: ZERO,
            ep_align: ZERO,
            fill: ZERO,
            ix_keep: ZERO,
            ix_residual: ZERO,
            fields: [Bytes([0x80; 32]); 2],
            field_bits: [0; 3],
            field_at: [0; 3],
            header: 1 << mode,
            partition_at: mode + 1,
            anchors: subsets - 1,
            index_bits: [0; 2],
            index_runs: [Run::default(); 2],
        };
        for row in 0..4 {
            let from = if row < subsets { row } else { 0 };
            for half in 0..2 {
                s.fill.0[8 * row + 4 * half] = (2 * from + half) as u8;
            }
            for (ch, &p) in prec.iter().enumerate().filter(|(_, &p)| p != 0) {
                let at = 8 * row + 2 * ch;
                s.ep_align.0[at..at + 2].copy_from_slice(&(1u16 << (8 - p)).to_le_bytes());
                if row < subsets {
                    s.ep_keep.0[at..at + 2].fill(0xff << (8 - p));
                }
            }
        }

        let mut at = s.partition_at + u32::from(PARTITION_BITS[c.mode as usize]);
        if mode == 4 || mode == 5 {
            s.header |= u64::from(c.rotation) << at;
            at += 2;
        }
        if mode == 4 {
            s.header |= u64::from(c.index_selection) << at;
            at += 1;
        }

        // The endpoint fields in block order: byte of the rows, bits of the byte.
        let mut fields = [(0usize, 0u8); 24];
        let mut count = 0;
        let mut add = |byte: usize, bits: u8| {
            fields[count] = (byte, bits);
            count += 1;
        };
        for ch in channel_order(c.rotation) {
            // red's lowest bit is the p-bit, below the field
            let n = u32::from(prec[ch]) - u32::from(ch == 0 && c.has_pbits());
            if n != 0 {
                let bits = (0xff00u32 >> n) as u8;
                for e in 0..2 * subsets {
                    add(e / 2 * 8 + 2 * ch + e % 2, bits);
                }
            }
        }
        if c.has_pbits() {
            // mode 1 has one p-bit per subset
            let step = if c.mode == 1 { 2 } else { 1 };
            let bit = 1 << (8 - prec[0]);
            for e in (0..2 * subsets).step_by(step) {
                add(e / 2 * 8 + e % 2, bit);
            }
        }
        let (mut word, mut used) = (0, 0);
        s.field_at[0] = at;
        for &(byte, bits) in &fields[..count] {
            if used == 8 || word == 0 && at + bits.count_ones() > 64 {
                (word, used) = (word + 1, 0);
                s.field_at[word] = at;
            }
            s.fields[byte / 16].0[8 * word + used] = byte as u8 % 16;
            s.field_bits[word] |= u64::from(bits) << (8 * used);
            used += 1;
            at += bits.count_ones();
        }
        if word == 0 {
            // an empty second word may go anywhere inside the low one
            s.field_at[1] = 1;
        }
        debug_assert!(at <= 64 || word > 0);
        debug_assert!((1..64).contains(&s.field_at[1]));
        debug_assert!(word < 2 || s.field_at[2] >= 64);
        s.field_at[2] %= 64;

        let order: &[usize] = match c.mode {
            4 => &[1, 0],
            5 => &[0, 1],
            _ => &[0],
        };
        for &set in order {
            let b = usize::from(c.index_bits()[set]);
            let keep = 0xf0u8 >> b & 0xf;
            s.ix_keep.0[16 * set..][..16].fill(keep);
            for code in 0..16 {
                s.ix_residual.0[16 * set + code] = index_residual(code as i32, b) as u8;
            }
            s.index_bits[set] = u64::from(keep) * (u64::MAX / 0xf);
            // one anchor per subset
            let bits = (16 * b - subsets) as u32;
            s.index_runs[set] = Run::new(at, bits);
            at += bits;
        }
        debug_assert_eq!(at, 128, "{c:?}");
        s
    }
}

/// The shapes by [`kind`]; mode 0's where no control has that kind.
fn shapes() -> &'static [Shape; 64] {
    static ALL: OnceLock<[Shape; 64]> = OnceLock::new();
    ALL.get_or_init(|| {
        std::array::from_fn(|k| {
            let c = Control {
                mode: (k >> 3) as u8,
                partition: 0,
                rotation: (k >> 1 & 3) as u8,
                index_selection: (k & 1) as u8,
            };
            Shape::of(Control::from_word(c.word()).unwrap_or_default())
        })
    })
}

/// Per subset count and partition, the top bit of each anchor's nibble in an
/// index set of one nibble a pixel.
const ANCHOR_TOPS: [[u64; 64]; 3] = {
    let mut t = [[8; 64]; 3];
    let mut part = 0;
    while part < 64 {
        t[1][part] |= 8 << (4 * ANCHOR_2[part]);
        t[2][part] |= 8 << (4 * ANCHOR_3A[part]) | 8 << (4 * ANCHOR_3B[part]);
        part += 1;
    }
    t
};

/// The state of a block of shape `s` with record `r`, its endpoints predicted
/// from `e` and its indices from `x`: the endpoint rows and the index sets.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn predict(s: &Shape, r: &[u8; 32], e: &Past, x: &Past) -> (__m256i, __m256i) {
    // SAFETY: all three end inside the record.
    let (from4, from8, from16) = unsafe {
        let at = |k: usize| r.as_ptr().add(k).cast();
        (
            _mm_loadu_si128(at(4)),
            _mm_loadu_si128(at(8)),
            _mm_loadu_si128(at(16)),
        )
    };
    // Rows 0 and 1 are lanes 2-9; row 2 is lanes 10, 5 and 9.
    let row2 = _mm_setr_epi8(12, 13, 2, 3, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let codes = _mm256_set_m128i(_mm_shuffle_epi8(from8, row2), from4);
    let one = _mm256_set1_epi8(1);
    let magnitude = _mm256_and_si256(_mm256_srli_epi16::<1>(codes), _mm256_set1_epi8(0x7f));
    let sign = _mm256_cmpeq_epi8(_mm256_and_si256(codes, one), one);
    // What a byte's shift carries into the next one stays below the bits kept.
    let residual = _mm256_mullo_epi16(_mm256_xor_si256(magnitude, sign), s.ep_align.load());
    let keep = s.ep_keep.load();
    let base = _mm256_and_si256(e.ep.load(), keep);
    let ep = _mm256_and_si256(_mm256_add_epi8(base, residual), keep);

    // Set 0 is lanes 11-14; set 1 is lanes 6, 7, 8 and 10.
    let sets = _mm256_setr_epi8(
        6, 7, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, //
        4, 5, 6, 7, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let symbols = _mm256_shuffle_epi8(_mm256_set_m128i(from8, from16), sets);
    // A nibble's even bits at bits 0-1, its odd bits at bits 4-5.
    let split = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0x00, 0x01, 0x10, 0x11, 0x02, 0x03, 0x12, 0x13, 0x20, 0x21, 0x30, 0x31, 0x22, 0x23, 0x32,
        0x33,
    ));
    let nibble = _mm256_set1_epi8(0xf);
    let upper = |v| _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
    let codes = _mm256_or_si256(
        _mm256_shuffle_epi8(split, _mm256_and_si256(symbols, nibble)),
        _mm256_slli_epi16::<2>(_mm256_shuffle_epi8(split, upper(symbols))),
    );
    // The odd bits are the left pixel, but the right one in row 3.
    let codes = _mm256_unpacklo_epi8(upper(codes), _mm256_and_si256(codes, nibble));
    let row3 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 12, 15, 14,
    ));
    let residual = _mm256_shuffle_epi8(s.ix_residual.load(), _mm256_shuffle_epi8(codes, row3));
    let keep = s.ix_keep.load();
    let ix = _mm256_and_si256(_mm256_add_epi8(x.ix.load(), residual), keep);
    (ep, ix)
}

/// [`super::pack`] of what [`predict`] returned.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn pack(s: &Shape, partition: u8, ep: __m256i, ix: __m256i) -> [u64; 2] {
    let fields = _mm256_or_si256(
        _mm256_shuffle_epi8(
            _mm256_permute4x64_epi64::<0b01_00_01_00>(ep),
            s.fields[0].load(),
        ),
        _mm256_shuffle_epi8(
            _mm256_permute4x64_epi64::<0b11_10_11_10>(ep),
            s.fields[1].load(),
        ),
    );
    let low = _mm256_castsi256_si128(fields);
    let words = [
        _mm_cvtsi128_si64(low),
        _mm_extract_epi64::<1>(low),
        _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(fields)),
    ];
    let field = |k: usize| _pext_u64(words[k] as u64, s.field_bits[k]);
    let mut block = [
        s.header | u64::from(partition) << (s.partition_at & 63) | field(0) << (s.field_at[0] & 63),
        field(2) << (s.field_at[2] & 63),
    ];
    let across = field(1);
    block[0] |= across << (s.field_at[1] & 63);
    block[1] |= across >> (s.field_at[1].wrapping_neg() & 63);

    // Two pixels a byte, then the bytes of each set together.
    let pairs = _mm256_maddubs_epi16(ix, _mm256_set1_epi16(0x1001));
    let pairs = _mm256_packus_epi16(pairs, pairs);
    let sets = [
        _mm_cvtsi128_si64(_mm256_castsi256_si128(pairs)),
        _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(pairs)),
    ];
    let tops = ANCHOR_TOPS[s.anchors & 3][usize::from(partition & 63)];
    for k in 0..2 {
        s.index_runs[k].put(
            _pext_u64(sets[k] as u64, s.index_bits[k] & !tops),
            &mut block,
        );
    }
    block
}

/// The two references of a record, as [`crate::format::references`] gives
/// them for its first four symbols interleaved.
#[inline]
fn references(r: &[u8; 32]) -> (usize, usize) {
    let mut w = u32::from_le_bytes([r[0], r[1], r[2], r[3]]) & 0x0f0f_0f0f;
    w = (w | w << 2) & 0x3333_3333;
    w = (w | w << 1) & 0x5555_5555;
    w |= w >> 7;
    crate::format::references(w as u8, (w >> 16) as u8)
}

/// [`super::rebuild`] in vectors.
///
/// # Safety
///
/// The CPU must have AVX2 and BMI2 ([`available`]).
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn assemble_complete(
    out: &mut [u8],
    record: impl Fn(usize) -> [u8; 32],
    t: &Tables,
) -> Option<usize> {
    let shapes = shapes();
    // The ring of `super::rebuild`.
    let mut hist: [Past; 256] = std::array::from_fn(|s| match s {
        0 => NOTHING,
        s => Past::of(&t.dictionary[255 - s].0),
    });
    let mut dict_refs = 0usize;
    for (i, block) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let r = record(i);
        let (er, xr) = references(&r);
        let c = t.control[control_code(r[30].into(), r[31].into())]?;
        dict_refs += usize::from(er > i) + usize::from(xr > i);
        // No reference reaches the block's own slot but 0, the zero state.
        hist[i & 255] = NOTHING;
        let (e, x) = (
            &hist[i.wrapping_sub(er) & 255],
            &hist[i.wrapping_sub(xr) & 255],
        );
        let s = &shapes[kind(c)];
        let (ep, ix) = predict(s, &r, e, x);
        let words = pack(s, c.partition, ep, ix);
        block.copy_from_slice(words.map(u64::to_le_bytes).as_flattened());
        let now = &mut hist[i & 255];
        now.ep.store(_mm256_permutevar8x32_epi32(ep, s.fill.load()));
        now.ix.store(ix);
    }
    Some(dict_refs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::Rng;

    fn records(rng: &mut Rng, codes: &[usize], blocks: usize) -> Vec<[u8; 32]> {
        (0..blocks)
            .map(|_| {
                let mut r: [u8; 32] = std::array::from_fn(|_| rng.below(256) as u8);
                let code = codes[rng.below(codes.len() as u64) as usize];
                (r[30], r[31]) = ((code & 31) as u8, (code >> 5) as u8);
                r
            })
            .collect()
    }

    fn assert_matches_the_scalar_one(records: &[[u8; 32]], t: &Tables) {
        let len = records.len() * 16;
        let (mut fast, mut scalar) = (vec![0; len], vec![0; len]);
        // SAFETY: the callers checked `available`.
        let refs = unsafe { assemble_complete(&mut fast, |i| records[i], t) };
        let scalar_refs = super::super::rebuild(&mut scalar, |i| records[i], t);
        assert_eq!((fast, refs), (scalar, scalar_refs));
    }

    #[test]
    fn rebuild_matches_the_scalar_one() {
        if !available() {
            return;
        }
        let tables = crate::Tables::parse(&crate::encode::synthetic_tables(11)).unwrap();
        let t = &tables.bc7;
        let codes: Vec<usize> = (0..512).filter(|&c| t.control[c].is_some()).collect();
        let free = (0..512).find(|&c| t.control[c].is_none()).unwrap();
        let mut rng = Rng(0x7e3);
        for blocks in [1, 2, 255, 256, 257, 3000] {
            let mut records = records(&mut rng, &codes, blocks);
            assert_matches_the_scalar_one(&records, t);
            records[blocks - 1][30] = (free & 31) as u8;
            records[blocks - 1][31] = (free >> 5) as u8;
            // SAFETY: checked above.
            let refs = unsafe { assemble_complete(&mut vec![0; blocks * 16], |i| records[i], t) };
            assert_eq!(refs, None);
        }
    }

    #[test]
    fn every_control_matches_the_scalar_one() {
        if !available() {
            return;
        }
        let tables = crate::Tables::parse(&crate::encode::synthetic_tables(12)).unwrap();
        let mut rng = Rng(0xb312);
        for c in Control::all() {
            let code = tables.bc7.code_of(c).unwrap();
            assert_matches_the_scalar_one(&records(&mut rng, &[code], 300), &tables.bc7);
        }
    }
}
