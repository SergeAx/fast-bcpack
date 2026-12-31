// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! [`super::rebuild`] with AVX2 and BMI2, for CPUs that run `pext` in hardware.
//!
//! The twelve endpoint values of a block are one vector of u16, whatever its
//! mode: a [`Shape`] per mode holds the masks, factors and shuffles that
//! differ, so that no branch depends on the mode. The vector has endpoints 0
//! and 1 in the low half, each with its three channels, and in the high half
//! endpoints 2 and 3 of each channel in turn, as the lanes have them.
//!
//! The endpoints' bits are scattered over the block, but in every mode they
//! are at most 24 pieces of bytes in some order: [`Fields`]. The indices are
//! one word, a nibble a pixel, and one more `pext`.
#![warn(unsafe_op_in_unsafe_fn)]

use super::{add_residuals, index_residuals, Tables, ANCHORS, BITS, NIBBLE_TOP, OPS, PREFIX};
use crate::format;
use crate::pext::{Bytes, Fields, ZERO};
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// What later blocks predict from.
#[derive(Clone, Copy)]
struct Past {
    endpoints: Bytes,
    /// A 4-bit two's complement nibble a pixel.
    indices: u64,
}

const NOTHING: Past = Past {
    endpoints: ZERO,
    indices: 0,
};

/// Where channel `c` of endpoint `e` is in the vector, in u16.
const fn slot(c: usize, e: usize) -> usize {
    if e < 2 {
        3 * e + c
    } else {
        8 + 2 * c + e - 2
    }
}

impl Past {
    fn of(tables: &Tables, preset: usize) -> Past {
        let mut past = NOTHING;
        if let Some(values) = &tables.endpoints[preset] {
            for (c, channel) in values.iter().enumerate() {
                for (e, v) in channel.iter().enumerate() {
                    past.endpoints.0[2 * slot(c, e)..][..2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        if let Some(x) = tables.indices[preset] {
            past.indices = super::index_nibbles(&x);
        }
        past
    }
}

/// What a mode does to a block.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// Per u16, the bits its value has at the top, and the factor that aligns
    /// a residual to them.
    keep: Bytes,
    align: Bytes,
    /// Modes of one region: all ones for the endpoints 2 and 3 they do not
    /// have, for which later blocks take endpoint 0 at the width of the
    /// others, and endpoint 1. The two shifts that change the width.
    one_region: Bytes,
    down: u64,
    up: u64,
    fields: Fields,
    mode_bits: u64,
    /// The bits of an index the mode has, on every nibble, how far they are
    /// from the nibble's low end, and where the indices start in the block's
    /// high word.
    index_keep: u64,
    index_align: u32,
    indices_at: u32,
    /// For [`ANCHOR_TOPS`], which has the modes of one region apart.
    regions: usize,
}

impl Shape {
    fn of(m: usize) -> Shape {
        let wide = m >= 10;
        let mut s = Shape {
            keep: ZERO,
            align: ZERO,
            one_region: ZERO,
            down: 0,
            up: 0,
            fields: Fields::new(&[], 0),
            mode_bits: PREFIX[m].into(),
            index_keep: if wide { u64::MAX } else { 14 * (u64::MAX / 15) },
            index_align: u32::from(!wide),
            indices_at: if wide { 1 } else { 18 },
            regions: usize::from(!wide),
        };
        let width = |c: usize, e: usize| u32::from(BITS[if e == 0 { 0 } else { c + 1 }][m]);
        for c in 0..3 {
            for e in 0..4 {
                let at = 2 * slot(c, e);
                let align = 1u16 << (16 - width(c, e));
                s.align.0[at..at + 2].copy_from_slice(&align.to_le_bytes());
                s.keep.0[at..at + 2].copy_from_slice(&align.wrapping_neg().to_le_bytes());
            }
        }
        if wide {
            s.one_region.0[16..28].fill(0xff);
            (s.down, s.up) = ((16 - width(0, 0)).into(), (16 - width(0, 1)).into());
            debug_assert!((0..3).all(|c| width(c, 1) == width(0, 1)));
        }

        let mut fields = [(0usize, 0u8); 24];
        let mut count = 0;
        // The partition comes last and is not a field.
        for &[ch, e, _, bits, shift] in OPS[m].iter().filter(|op| op[0] != 3) {
            let (c, e) = (usize::from(ch), usize::from(e));
            let from = 16 - width(c, e) + u32::from(shift);
            debug_assert!(from + u32::from(bits) <= 16);
            let mask = ((1u32 << bits) - 1) << from;
            for (half, bits) in [mask as u8, (mask >> 8) as u8].into_iter().enumerate() {
                if bits != 0 {
                    fields[count] = (2 * slot(c, e) + half, bits);
                    count += 1;
                }
            }
        }
        s.fields = Fields::new(&fields[..count], if m < 2 { 2 } else { 5 });
        s
    }
}

fn shapes() -> &'static [Shape; 14] {
    static ALL: OnceLock<[Shape; 14]> = OnceLock::new();
    ALL.get_or_init(|| std::array::from_fn(Shape::of))
}

/// For modes of one and two regions, per partition, the top bit of each
/// anchor's nibble.
const ANCHOR_TOPS: [[u64; 32]; 2] = {
    let mut t = [[8; 32]; 2];
    let mut part = 0;
    while part < 32 {
        t[1][part] |= 8 << (4 * ANCHORS[part]);
        part += 1;
    }
    t
};

/// The endpoint values of a block of shape `s` with record `r`, predicted
/// from `prior`. Those of a mode of one region are as later blocks take them.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn predict(s: &Shape, r: &[u8; 32], prior: &Bytes) -> __m256i {
    // SAFETY: both end inside the record.
    let (pairs, singles) = unsafe {
        (
            _mm_loadu_si128(r.as_ptr().add(4).cast()),
            _mm_loadl_epi64(r.as_ptr().add(16).cast()),
        )
    };
    // Endpoints 0 and 1 have two symbols each, the even and the odd bits of
    // the code: spread a nibble's bits, then add the pair, the odd ones twice.
    let spread = _mm_setr_epi8(
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54,
        0x55,
    );
    let nibble = _mm_set1_epi8(0xf);
    let weights = _mm_set1_epi16(0x0201);
    let merge = |v| _mm_maddubs_epi16(_mm_shuffle_epi8(spread, _mm_and_si128(v, nibble)), weights);
    let low = _mm_or_si128(
        merge(pairs),
        _mm_slli_epi16::<8>(merge(_mm_srli_epi16::<4>(pairs))),
    );
    // Endpoints 2 and 3 have one symbol each.
    let codes = _mm256_set_m128i(_mm_cvtepu8_epi16(singles), low);
    let one = _mm256_set1_epi16(1);
    let sign = _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_and_si256(codes, one));
    let residual = _mm256_xor_si256(_mm256_srli_epi16::<1>(codes), sign);
    let residual = _mm256_mullo_epi16(residual, s.align.load());
    let v = _mm256_and_si256(_mm256_add_epi16(prior.load(), residual), s.keep.load());

    let low = _mm256_castsi256_si128(v);
    let first = _mm_sll_epi16(
        _mm_sra_epi16(low, _mm_cvtsi64_si128(s.down as i64)),
        _mm_cvtsi64_si128(s.up as i64),
    );
    let first = _mm_shuffle_epi8(
        first,
        _mm_setr_epi8(0, 1, -1, -1, 2, 3, -1, -1, 4, 5, -1, -1, -1, -1, -1, -1),
    );
    let second = _mm_shuffle_epi8(
        low,
        _mm_setr_epi8(-1, -1, 6, 7, -1, -1, 8, 9, -1, -1, 10, 11, -1, -1, -1, -1),
    );
    let copies = _mm256_set_m128i(_mm_or_si128(first, second), low);
    _mm256_blendv_epi8(v, copies, s.one_region.load())
}

/// [`super::rebuild`] in vectors, for records it would not refuse.
///
/// # Safety
///
/// The CPU must have AVX2 and BMI2 ([`crate::pext::available`]).
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn rebuild(out: &mut [u8], records: &[[u8; 32]], tables: &Tables) -> usize {
    let shapes = shapes();
    // The ring of `super::rebuild`.
    let mut ring: [Past; 256] = std::array::from_fn(|s| match s {
        0 => NOTHING,
        s => Past::of(tables, 256 - s),
    });
    let mut dictionary_refs = 0;
    let blocks = out.as_chunks_mut::<16>().0;
    for (i, (block, r)) in blocks.iter_mut().zip(records).enumerate() {
        let (er, xr) = format::references(
            format::interleave(r[0].into(), r[1].into()),
            format::interleave(r[2].into(), r[3].into()),
        );
        dictionary_refs += usize::from(er > i) + usize::from(xr > i);
        // No reference reaches the block's own slot but 0, the zero state.
        ring[i & 255] = NOTHING;
        let s = &shapes[usize::from(r[30])];
        let endpoints = predict(s, r, &ring[i.wrapping_sub(er) & 255].endpoints);
        let prior = ring[i.wrapping_sub(xr) & 255].indices & s.index_keep;
        let residuals = index_residuals(r) << s.index_align & s.index_keep;
        let indices = add_residuals(prior, residuals);

        // One-region modes have no partition; the SDK decoder ignores the field.
        let part = usize::from(r[31] & 31) * s.regions;
        let mut words = [s.mode_bits, (part as u64) << 13];
        let signs = _mm256_set1_epi16(i16::MIN);
        s.fields.put(_mm256_xor_si256(endpoints, signs), &mut words);
        let keep = s.index_keep & !ANCHOR_TOPS[s.regions & 1][part & 31];
        words[1] |= _pext_u64(indices ^ NIBBLE_TOP, keep) << (s.indices_at & 63);
        block.copy_from_slice(words.map(u64::to_le_bytes).as_flattened());

        let now = &mut ring[i & 255];
        now.endpoints.store(endpoints);
        now.indices = indices;
    }
    dictionary_refs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::Rng;

    fn assert_matches_the_scalar_one(records: &[[u8; 32]], tables: &Tables) {
        let len = records.len() * 16;
        let (mut fast, mut scalar) = (vec![0; len], vec![0; len]);
        // SAFETY: the callers checked `available`.
        let refs = unsafe { rebuild(&mut fast, records, tables) };
        let scalar_refs = super::super::rebuild(&mut scalar, |i| records[i], tables).unwrap();
        assert_eq!((fast, refs), (scalar, scalar_refs));
    }

    #[test]
    fn rebuild_matches_the_scalar_one() {
        if !crate::pext::available() {
            return;
        }
        let tables = crate::Tables::parse(&crate::encode::synthetic_tables(5)).unwrap();
        let mut rng = Rng(0x6bc6);
        // One mode at a time, then all of them in turn.
        for (first, count) in (0..14).map(|m| (m, 1)).chain([(0, 14)]) {
            for blocks in [1, 2, 255, 256, 257, 3000] {
                let records: Vec<[u8; 32]> = (0..blocks)
                    .map(|_| {
                        let mut r: [u8; 32] = std::array::from_fn(|_| rng.below(256) as u8);
                        r[30] = first + rng.below(count) as u8;
                        r[31] = rng.below(32) as u8;
                        r
                    })
                    .collect();
                assert_matches_the_scalar_one(&records, &tables.bc6h);
            }
        }
    }
}
