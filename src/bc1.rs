// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
//! BC1 semantics: lane symbols -> BC1 blocks.
//!
//! Lane layout of a BC1 chunk (12 lanes, each with one symbol per block):
//!
//! | lane | width | meaning |
//! |---|---|---|
//! | 0 | 8 | endpoint delta `unzigzag(v)`, added to the index reference |
//! | 1 | 8 | index reference `x` (blocks back, 0 = none; 0 in the retail data measured so far) |
//! | 2-7 | 5,6,5,5,6,5 | zigzag residuals of R0 G0 B0 R1 G1 B1 |
//! | 8-11 | 8 | 2x2 index quadrants TL, TR, BL, BR (codebook symbols) |
//!
//! The two references are those of [`crate::format::references`]: the index
//! reference is `x` blocks back and the endpoint reference is
//! `d = (x + unzigzag(lane 0)) mod 256` blocks back (0 = the zero state).
//! Endpoint fields of block i = fields of block `i - d` (or zero when d = 0)
//! plus the residual, modulo 2^width. An endpoint reference before block 0
//! reads slot `(i - d) mod 256` of a fixed preset window ([`Window`]). The
//! index residuals come from the four quadrant patterns of a fixed codebook
//! ([`QuadTable`]); each pixel's residual is added, along the endpoint line
//! and modulo 4, to the same pixel of block `i - x`. An index reference
//! before block 0 reads [`IndexHistory`], using the same ring-slot addressing.
//! Blocks come out in stream order, which is the stored Gfx10
//! tile order of the texture.

use crate::rans::{DecodeError, LaneOutput};
use serde_json::Value;
use std::sync::OnceLock;

/// Verilog `alphabet_bits` (symbol width - 1) of the 12 BC1 lanes.
pub const BC1_ALPHABET_BITS: [u8; 12] = [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7];
/// Bit widths of the endpoint fields R0 G0 B0 R1 G1 B1 (lanes 2-7).
pub const ENDPOINT_WIDTHS: [u32; 6] = [5, 6, 5, 5, 6, 5];

/// Default preset window, `data/bc1_window.json`.
pub const DEFAULT_WINDOW_JSON: &str = include_str!("../data/bc1_window.json");
/// Default index codebook, `data/bc1_quad_table.json`.
pub const DEFAULT_QUAD_JSON: &str = include_str!("../data/bc1_quad_table.json");

/// The 256-slot preset endpoint window read by references before block 0.
#[derive(Clone, Debug)]
pub struct Window {
    pub slots: [[u8; 6]; 256],
    pub fitted: [bool; 256],
}

impl Window {
    /// Parse `{"slots": [null | {"value": [r0,g0,b0,r1,g1,b1], ...}, x256]}`.
    pub fn from_json(text: &str) -> Result<Window, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let arr = v["slots"]
            .as_array()
            .ok_or("window: missing \"slots\" array")?;
        if arr.len() != 256 {
            return Err(format!("window: {} slots, need 256", arr.len()));
        }
        let mut w = Window {
            slots: [[0; 6]; 256],
            fitted: [false; 256],
        };
        for (s, e) in arr.iter().enumerate() {
            if e.is_null() {
                continue;
            }
            let val = e["value"]
                .as_array()
                .ok_or("window: slot without \"value\"")?;
            if val.len() != 6 {
                return Err(format!("window: slot {s} has {} fields", val.len()));
            }
            for k in 0..6 {
                let x = val[k].as_u64().ok_or("window: non-integer field")?;
                if x >> ENDPOINT_WIDTHS[k] != 0 {
                    return Err(format!("window: slot {s} field {k} = {x} too wide"));
                }
                w.slots[s][k] = x as u8;
            }
            w.fitted[s] = true;
        }
        Ok(w)
    }

    pub fn default_table() -> Window {
        Window::from_json(DEFAULT_WINDOW_JSON).expect("embedded window table")
    }

    pub fn fitted_count(&self) -> usize {
        self.fitted.iter().filter(|&&f| f).count()
    }
}

/// Pre-chunk index history in endpoint-line order, addressed by `(block - distance) & 255`.
#[derive(Clone, Debug)]
pub struct IndexHistory {
    pub lines: [u32; 256],
    pub known: [bool; 256],
}

impl IndexHistory {
    pub fn empty() -> Self {
        Self {
            lines: [0; 256],
            known: [false; 256],
        }
    }

    /// Each slot is null or 16 row-major endpoint-line positions in 0..=3.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let slots = v["slots"]
            .as_array()
            .filter(|a| a.len() == 256)
            .ok_or("index history: need 256 slots")?;
        let mut out = Self::empty();
        for (i, row) in slots.iter().enumerate() {
            if row.is_null() {
                continue;
            }
            let row = row
                .as_array()
                .filter(|a| a.len() == 16)
                .ok_or("index history: need 16 positions per slot")?;
            for (p, v) in row.iter().enumerate() {
                let v = v
                    .as_u64()
                    .filter(|&v| v < 4)
                    .ok_or("index history: positions must be integers in 0..=3")?;
                out.lines[i] |= (v as u32) << (2 * p);
            }
            out.known[i] = true;
        }
        Ok(out)
    }

    pub fn default_table() -> &'static Self {
        static TABLE: OnceLock<IndexHistory> = OnceLock::new();
        TABLE.get_or_init(|| {
            Self::from_json(include_str!("../data/bc1_index_history.json"))
                .expect("embedded BC1 index history")
        })
    }
}

/// Index codebook: for each quadrant (TL, TR, BL, BR) and symbol, the bits that
/// symbol contributes to the 32-bit BC1 index word (pixel (x, y) at bit 2*(4y+x)).
#[derive(Clone, Debug)]
pub struct QuadTable {
    pub codes: [[u8; 4]; 256],
    pub masks: [[u32; 256]; 4],
    /// False for missing or withdrawn quadrant observations.
    pub known: [bool; 256],
}

/// (x, y) of the top-left pixel of quadrants TL, TR, BL, BR.
const QUAD_ORIGIN: [(u32, u32); 4] = [(0, 0), (2, 0), (0, 2), (2, 2)];
/// Pixel offsets of a quadrant's four codes, in table order TL TR BL BR.
const GROUP_PIXEL: [(u32, u32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

impl QuadTable {
    pub fn from_codes(codes: [[u8; 4]; 256]) -> QuadTable {
        let mut masks = [[0u32; 256]; 4];
        for (q, &(ox, oy)) in QUAD_ORIGIN.iter().enumerate() {
            for s in 0..256 {
                let mut w = 0u32;
                for (k, &(dx, dy)) in GROUP_PIXEL.iter().enumerate() {
                    let (x, y) = (ox + dx, oy + dy);
                    w |= (codes[s][k] as u32 & 3) << (2 * (4 * y + x));
                }
                masks[q][s] = w;
            }
        }
        QuadTable {
            codes,
            masks,
            known: [true; 256],
        }
    }

    /// Parse `{"entries": [{"sym": s, "codes": [tl, tr, bl, br]}, ...]}`.
    pub fn from_json(text: &str) -> Result<QuadTable, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let arr = v["entries"]
            .as_array()
            .ok_or("quad table: missing \"entries\"")?;
        let mut codes = [[0u8; 4]; 256];
        let mut seen = [false; 256];
        let mut known = [false; 256];
        for e in arr {
            let s_u64 = e["sym"].as_u64().ok_or("quad table: bad sym")?;
            if s_u64 > 255 {
                return Err("quad table: bad symbol".into());
            }
            let c = if e["codes"].is_null() {
                None
            } else {
                Some(
                    e["codes"]
                        .as_array()
                        .filter(|a| a.len() == 4)
                        .ok_or("quad table: bad codes")?,
                )
            };
            let s = s_u64 as usize;
            if seen[s] {
                return Err(format!("quad table: bad entry for symbol {s}"));
            }
            seen[s] = true;
            let Some(c) = c else { continue };
            known[s] = true;
            for k in 0..4 {
                let x = c[k].as_u64().ok_or("quad table: bad code")?;
                if x > 3 {
                    return Err(format!("quad table: code {x} > 3"));
                }
                codes[s][k] = x as u8;
            }
        }
        if !seen.iter().all(|&b| b) {
            return Err("quad table: needs all 256 symbols".into());
        }
        let mut result = QuadTable::from_codes(codes);
        result.known = known;
        Ok(result)
    }

    pub fn default_table() -> QuadTable {
        QuadTable::from_json(DEFAULT_QUAD_JSON).expect("embedded quad table")
    }
}

/// Lane 0 symbol -> back-reference distance (`unzigzag(v) mod 256`).
#[inline]
pub fn back_distance(v: u16) -> usize {
    let v = v as usize & 0xFF;
    if v & 1 == 0 {
        v >> 1
    } else {
        255 - (v >> 1)
    }
}

/// Zigzag: 0, 1, 2, 3, 4 -> 0, -1, +1, -2, +2.
#[inline]
pub fn unzigzag(v: u16) -> i32 {
    let v = v as i32;
    v >> 1 ^ -(v & 1)
}

/// Endpoints and index words assembled from decoded lanes.
#[derive(Clone, Debug)]
pub struct Bc1Output {
    /// BC1 blocks, 8 bytes each (c0, c1 little endian, then the index word).
    pub blocks: Vec<u8>,
    /// Blocks whose endpoint or index dependencies reach an unavailable table entry.
    pub unfitted_blocks: usize,
    /// Number of references that pointed before block 0.
    pub prestart_refs: usize,
}

/// Turn the 12 decoded BC1 lanes into BC1 blocks.
pub fn assemble(lanes: &LaneOutput, window: &Window, quads: &QuadTable) -> Bc1Output {
    assemble_with_history(lanes, window, quads, IndexHistory::default_table())
}

/// Diagnostic assembly with explicit histories; inspect `unfitted_blocks` before using output.
pub fn assemble_with_history(
    lanes: &LaneOutput,
    window: &Window,
    quads: &QuadTable,
    history: &IndexHistory,
) -> Bc1Output {
    let lane: [&[u16]; 12] = std::array::from_fn(|l| lanes.lane(l));
    let record = |i: usize| std::array::from_fn(|l| lane[l][i] as u8);
    if complete(window, quads, history) {
        assemble_tracked::<false>(lanes.target, record, window, quads, history)
    } else {
        assemble_tracked::<true>(lanes.target, record, window, quads, history)
    }
}

/// [`assemble_with_history`] from one 12-byte record per block, lane `l`'s
/// symbol at `l`.
pub(crate) fn assemble_records(
    records: &[u8],
    blocks: usize,
    window: &Window,
    quads: &QuadTable,
    history: &IndexHistory,
) -> Bc1Output {
    let records = &records.as_chunks::<12>().0[..blocks];
    if complete(window, quads, history) {
        assemble_tracked::<false>(blocks, |i| records[i], window, quads, history)
    } else {
        assemble_tracked::<true>(blocks, |i| records[i], window, quads, history)
    }
}

/// Whether every table entry is known, so that no block can be unfitted.
/// Slot 0 is never read: block 0 overwrites it before any block can reach it.
fn complete(window: &Window, quads: &QuadTable, history: &IndexHistory) -> bool {
    window.fitted[1..].iter().all(|&f| f)
        && history.known[1..].iter().all(|&k| k)
        && quads.known.iter().all(|&k| k)
}

/// Bit offset of each endpoint field (R, G, B of c0, then of c1) in `c0 | c1 << 16`.
const ENDPOINT_SHIFTS: [u32; 6] = [11, 5, 0, 27, 21, 16];
/// The top bit of each endpoint field: a field-wise add keeps its carries below them.
const ENDPOINT_TOPS: u32 = 0x8410_8410;
const ODD: u32 = 0x5555_5555;

/// Endpoint fields as `c0 | c1 << 16`.
fn pack_endpoints(e: &[u8; 6]) -> u32 {
    (0..6).fold(0, |acc, k| {
        acc | (u32::from(e[k]) & ((1 << ENDPOINT_WIDTHS[k]) - 1)) << ENDPOINT_SHIFTS[k]
    })
}

/// [`assemble_with_history`] for `n` blocks, block `i`'s symbols (the low
/// byte is all that counts) from `record(i)`; counts blocks that depend on
/// unknown table entries only if `TRACK`.
fn assemble_tracked<const TRACK: bool>(
    n: usize,
    record: impl Fn(usize) -> [u8; 12],
    window: &Window,
    quads: &QuadTable,
    history: &IndexHistory,
) -> Bc1Output {
    // References reach back at most 255 blocks: a 256-slot ring. While block
    // i < 256 is decoded, the slots past it hold what stands for the blocks
    // before the chunk: the window's endpoints and the history's index lines.
    let mut endpoints: [u32; 256] = std::array::from_fn(|s| pack_endpoints(&window.slots[s]));
    let mut lines = history.lines;
    let mut endpoint_tainted: [bool; 256] = std::array::from_fn(|s| !window.fitted[s]);
    let mut index_tainted: [bool; 256] = std::array::from_fn(|s| !history.known[s]);
    let mut out = vec![0u8; n * 8];
    let mut unfitted = 0usize;
    let mut prestart = 0usize;
    for (i, o) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let r = record(i);
        let (d, x) = crate::format::references(r[0], r[1]);
        let (ds, xs, s) = (i.wrapping_sub(d) & 255, i.wrapping_sub(x) & 255, i & 255);
        prestart += usize::from(d > i);
        let pred = if d == 0 { 0 } else { endpoints[ds] };
        let delta = endpoint_delta(r);
        let e =
            ((pred & !ENDPOINT_TOPS) + (delta & !ENDPOINT_TOPS)) ^ ((pred ^ delta) & ENDPOINT_TOPS);
        endpoints[s] = e;
        let residual = quads.masks[0][usize::from(r[8])]
            | quads.masks[1][usize::from(r[9])]
            | quads.masks[2][usize::from(r[10])]
            | quads.masks[3][usize::from(r[11])];
        let ref_line = if x == 0 { 0 } else { lines[xs] };
        let line = add_lines(codes_to_lines(residual), ref_line);
        lines[s] = line;
        if TRACK {
            let t = d != 0 && endpoint_tainted[ds];
            let ref_t = x != 0 && index_tainted[xs];
            let bad_rank = (0..4).any(|q| !quads.known[usize::from(r[8 + q])]);
            endpoint_tainted[s] = t;
            index_tainted[s] = ref_t || bad_rank;
            unfitted += usize::from(t || ref_t || bad_rank);
        }
        *o = (u64::from(e) | u64::from(lines_to_codes(line)) << 32).to_le_bytes();
    }
    Bc1Output {
        blocks: out,
        unfitted_blocks: unfitted,
        prestart_refs: prestart,
    }
}

/// The endpoint residuals of a record, lanes 2-7, as an endpoint word: all
/// six unzigzagged a byte apiece in one word, then moved into place.
#[inline]
fn endpoint_delta(r: [u8; 12]) -> u32 {
    let b = u64::from_le_bytes([r[2], r[3], r[4], r[5], r[6], r[7], 0, 0]);
    let odd = b & 0x0101_0101_0101;
    let v = (b >> 1 & 0x7f7f_7f7f_7f7f ^ (odd * 0xff)) & 0x1f3f_1f1f_3f1f;
    (0..6).fold(0, |acc, k| {
        acc | ((v >> (8 * k)) as u32 & ((1 << ENDPOINT_WIDTHS[k]) - 1)) << ENDPOINT_SHIFTS[k]
    })
}

/// A BC1 index word (16 2-bit codes) -> the same pixels as line positions
/// along the endpoint line (c0, 1/3, 2/3, c1): codes 0, 2, 3, 1 are positions
/// 0, 1, 2, 3.
#[inline]
fn codes_to_lines(w: u32) -> u32 {
    (w & ODD) << 1 | (w >> 1 ^ w) & ODD
}

/// Line positions -> a BC1 index word.
#[inline]
fn lines_to_codes(l: u32) -> u32 {
    ((l ^ l >> 1) & ODD) << 1 | l >> 1 & ODD
}

/// Per-pixel sum of two line-position words, modulo 4.
#[inline]
fn add_lines(a: u32, b: u32) -> u32 {
    ((a & ODD) + (b & ODD)) ^ (a ^ b) & !ODD
}

/// Decode the 12 lane symbol streams of a BCPack BC1 chunk.
pub fn decode_symbols(chunk: &[u8], blocks: usize) -> Result<LaneOutput, DecodeError> {
    crate::format::Mode::Bc1.decode_symbols(chunk, blocks)
}

/// BCPack BC1 chunk bytes + block count -> BC1 blocks (stream / Gfx10 order).
pub fn decode(
    chunk: &[u8],
    blocks: usize,
    window: &Window,
    quads: &QuadTable,
) -> Result<Bc1Output, DecodeError> {
    decode_with_history(chunk, blocks, window, quads, IndexHistory::default_table())
}

/// Strict decode with explicit index histories; unavailable dependencies are errors.
pub fn decode_with_history(
    chunk: &[u8],
    blocks: usize,
    window: &Window,
    quads: &QuadTable,
    history: &IndexHistory,
) -> Result<Bc1Output, DecodeError> {
    let lanes = decode_symbols(chunk, blocks)?;
    let out = assemble_with_history(&lanes, window, quads, history);
    if out.unfitted_blocks != 0 {
        return Err(DecodeError::Invalid(format!(
            "{} BC1 blocks depend on unknown table entries",
            out.unfitted_blocks
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_delta_matches_the_field_at_a_time_form() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..100_000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut r = [0; 12];
            r.copy_from_slice(
                &[seed.to_le_bytes(), seed.rotate_left(17).to_le_bytes()].concat()[..12],
            );
            let expected = (0..6).fold(0, |acc, k| {
                acc | (unzigzag(r[2 + k].into()) as u32 & ((1 << ENDPOINT_WIDTHS[k]) - 1))
                    << ENDPOINT_SHIFTS[k]
            });
            assert_eq!(endpoint_delta(r), expected, "{r:?}");
        }
    }
}
