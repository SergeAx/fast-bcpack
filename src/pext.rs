// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! What the block rebuilds with AVX2 and BMI2 share: which CPUs they are for,
//! and packing the fields of a block's state with a shuffle and `pext`.
//!
//! AMD and Hygon CPUs before family 19h (Zen 3) run `pext` in microcode; there
//! [`fast`] is false and the scalar rebuilds run.
#![warn(unsafe_op_in_unsafe_fn)]

use crate::bits::Run;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Whether the CPU has AVX2 and BMI2.
pub(crate) fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2")
}

/// Whether to rebuild blocks with them: the CPU has both ([`available`]) and
/// runs `pext` in hardware.
pub(crate) fn fast() -> bool {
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
pub(crate) struct Bytes(pub(crate) [u8; 32]);

pub(crate) const ZERO: Bytes = Bytes([0; 32]);

impl Bytes {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn load(&self) -> __m256i {
        // SAFETY: 32 aligned bytes.
        unsafe { _mm256_load_si256(self.0.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn store(&mut self, v: __m256i) {
        // SAFETY: 32 aligned bytes.
        unsafe { _mm256_store_si256(self.0.as_mut_ptr().cast(), v) }
    }
}

/// Where the fields of a state of 32 bytes go in a block: a shuffle puts the
/// bytes that hold them in block order, as three words, and one `pext` a word
/// drops the bits that are not in the block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fields {
    /// The bytes of the words from the state's low and high half.
    from: [Bytes; 2],
    keep: [u64; 3],
    /// The first word's bits all go in the block's low word.
    first_at: u32,
    runs: [Run; 2],
}

impl Fields {
    /// For the bits `fields` lists in block order, as a byte of the state and
    /// a mask of it, from bit `at` of the block on. At most 24 of them, fewer
    /// if the first 8 reach past the block's low word.
    pub(crate) fn new(fields: &[(usize, u8)], mut at: u32) -> Fields {
        let mut f = Fields {
            from: [Bytes([0x80; 32]); 2],
            keep: [0; 3],
            first_at: at,
            runs: [Run::default(); 2],
        };
        let (mut end, mut low) = (at, 0);
        for &(_, bits) in fields.iter().take(8) {
            end += bits.count_ones();
            low += usize::from(end <= 64);
        }
        let (first, rest) = fields.split_at(low);
        for (word, fields) in std::iter::once(first).chain(rest.chunks(8)).enumerate() {
            for (k, &(byte, bits)) in fields.iter().enumerate() {
                f.from[byte / 16].0[8 * word + k] = byte as u8 % 16;
                f.keep[word] |= u64::from(bits) << (8 * k);
            }
            let bits = f.keep[word].count_ones();
            if word > 0 {
                f.runs[word - 1] = Run::new(at, bits);
            }
            at += bits;
        }
        f
    }

    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    pub(crate) fn put(&self, state: __m256i, block: &mut [u64; 2]) {
        let words = _mm256_or_si256(
            _mm256_shuffle_epi8(
                _mm256_permute4x64_epi64::<0b01_00_01_00>(state),
                self.from[0].load(),
            ),
            _mm256_shuffle_epi8(
                _mm256_permute4x64_epi64::<0b11_10_11_10>(state),
                self.from[1].load(),
            ),
        );
        let low = _mm256_castsi256_si128(words);
        let words = [
            _mm_cvtsi128_si64(low),
            _mm_extract_epi64::<1>(low),
            _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(words)),
        ];
        let field = |k: usize| _pext_u64(words[k] as u64, self.keep[k]);
        block[0] |= field(0) << (self.first_at & 63);
        self.runs[0].put(field(1), block);
        self.runs[1].put(field(2), block);
    }
}
