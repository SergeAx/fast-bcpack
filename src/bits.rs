// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! Runs of bits in a 16-byte block, held as its low and high word.

/// The lowest `bits` bits, at most 64.
pub(crate) const fn low_bits(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else {
        u64::MAX >> (64 - bits)
    }
}

/// A run of at most 64 bits of a block: where it starts, and the bits it has
/// in the block's low and high word.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Run {
    at: u32,
    keep: [u64; 2],
}

impl Run {
    pub(crate) fn new(at: u32, bits: u32) -> Run {
        let keep = u128::from(low_bits(bits)) << at;
        Run {
            at,
            keep: [keep as u64, (keep >> 64) as u64],
        }
    }

    /// Writes the low bits of `x`, as many as the run has: rotated to the
    /// start, those past the low word's end are at the high word's start.
    #[inline(always)]
    pub(crate) fn put(&self, x: u64, block: &mut [u64; 2]) {
        let x = x.rotate_left(self.at);
        block[0] |= x & self.keep[0];
        block[1] |= x & self.keep[1];
    }
}
