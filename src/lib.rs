// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
//! Decoder for Xbox Series BCPack texture streams (BC1, BC3, BC4, BC5, BC6H and BC7).
//!
//! BCPack is the rANS entropy layer the Xbox Series MDU puts over BCn blocks.
//! This crate decodes BC1 (`0x04`), BC3 (`0x0C`), BC4 (`0x10`), BC5 (`0x14`)
//! and BC7 (`0x1C`) chunks to plain BCn blocks:
//!
//! ```no_run
//! let chunk = std::fs::read("chunk.bin").unwrap();
//! let window = bcpack::bc1::Window::default_table();
//! let quads = bcpack::bc1::QuadTable::default_table();
//! let out = bcpack::bc1::decode(&chunk, 4096, &window, &quads).unwrap();
//! assert_eq!(out.blocks.len(), 4096 * 8);
//! ```
//!
//! For BC3/BC4/BC5 use [`bcn::decode`] with [`bcn::Tables::default_for`], and
//! for BC7 use [`bc7::decode`] with [`bc7::Tables::default_table`].
//! BC6H uses [`bc6h::decode`] with [`bc6h::Tables::default_table`] or caller-supplied histories.
//!
//! Modules:
//! * [`rans`]: the cycle-level MDU rANS decoder (entropy layer, 12 or 16 lanes);
//! * [`bc1`]: lane symbols -> BC1 endpoints and index words;
//! * [`format`]: mode metadata, lane widths, back-references and dictionary addressing;
//! * [`bcn`]: lane symbols -> BC3, BC4 and BC5 blocks;
//! * [`bc6h`]: native BC6H reconstruction with caller-supplied preset histories;
//! * [`bc7`]: lane symbols -> BC7 blocks (plus block pack/unpack);
//! * [`pixels`]: BC1/BC3/BC4/BC5/BC7 blocks -> RGBA8 pixels;
//! * [`ttpf`]: RDS5 texture stores, Gfx10 detiling, DDS and PNG output;
//! * [`encode`]: a synthetic encoder used by the tests;
//! * [`tables`]: the exact model tables, generated from Microsoft's
//!   MIT-licensed `silicon-rans` Verilog.
//!
//! See `docs/BCPACK_SPEC.md` and `docs/findings/bc345-bc7.md` for the format
//! and the evidence behind it.

pub mod bc1;
pub mod bc6h;
mod bc6h_layout;
mod bc6h_pixels;
pub mod bc7;
pub mod bcn;
pub mod encode;
pub mod format;
pub mod pixels;
pub mod rans;
pub mod tables;
#[cfg(feature = "ttpf")]
pub mod ttpf;

#[cfg(feature = "ttpf")]
mod texture;
#[cfg(feature = "ttpf")]
pub use texture::*;

/// A decoded chunk in stored block order, including entropy and rebuild diagnostics.
pub struct DecodedChunk {
    pub blocks: Vec<u8>,
    pub dictionary_refs: usize,
    pub unfitted_blocks: usize,
    pub consumed: usize,
    pub cycles: u64,
}

/// Decode one chunk using its block count. The supplied window and quads apply to BC1.
pub fn decode_chunk(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    window: &bc1::Window,
    quads: &bc1::QuadTable,
) -> Result<DecodedChunk, rans::DecodeError> {
    decode_chunk_with_bc6h_tables(mode, chunk, blocks, window, quads, None)
}

/// Decode using bundled histories, or an explicit caller-supplied BC6H table.
/// Missing entries in an override refuse; they never fall back to bundled values.
pub fn decode_chunk_with_bc6h_tables(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    window: &bc1::Window,
    quads: &bc1::QuadTable,
    bc6h_tables: Option<&bc6h::Tables>,
) -> Result<DecodedChunk, rans::DecodeError> {
    match decode_chunk_records(mode, chunk, blocks, window, quads, bc6h_tables) {
        Some(done) => Ok(done),
        None => decode_chunk_lanes(mode, chunk, blocks, window, quads, bc6h_tables),
    }
}

fn decode_chunk_lanes(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    window: &bc1::Window,
    quads: &bc1::QuadTable,
    bc6h_tables: Option<&bc6h::Tables>,
) -> Result<DecodedChunk, rans::DecodeError> {
    use format::Mode;
    let lanes = mode.decode_symbols(chunk, blocks)?;
    let (blocks, dictionary_refs, unfitted_blocks) = match mode {
        Mode::Bc6h => {
            let tables = bc6h_tables.unwrap_or_else(|| bc6h::Tables::default_table());
            let r = bc6h::assemble(&lanes, tables)?;
            (r.blocks, r.dictionary_refs, 0)
        }
        Mode::Bc1 => {
            let r = bc1::assemble(&lanes, window, quads);
            (r.blocks, r.prestart_refs, r.unfitted_blocks)
        }
        Mode::Bc7 => {
            let r = bc7::assemble(&lanes, bc7::Tables::default_table());
            if r.unknown_controls != 0 {
                return Err(rans::DecodeError::Invalid(format!(
                    "{} unknown BC7 controls",
                    r.unknown_controls
                )));
            }
            (r.blocks, r.dictionary_refs, r.unfitted_blocks)
        }
        mode => {
            let tables = bcn::Tables::default_for(mode).expect("BC3/BC4/BC5 tables");
            let r = bcn::assemble(&lanes, tables);
            (r.blocks, r.dictionary_refs, r.unfitted_blocks)
        }
    };
    if unfitted_blocks != 0 {
        return Err(rans::DecodeError::Invalid(format!(
            "{unfitted_blocks} blocks depend on unknown table entries"
        )));
    }
    Ok(DecodedChunk {
        blocks,
        dictionary_refs,
        unfitted_blocks,
        consumed: lanes.consumed,
        cycles: lanes.cycles,
    })
}

/// [`decode_chunk`] through one record per block, where the lane decoder can
/// give them; `None` sends the chunk down the general path, which also
/// reports every error.
fn decode_chunk_records(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    window: &bc1::Window,
    quads: &bc1::QuadTable,
    bc6h_tables: Option<&bc6h::Tables>,
) -> Option<DecodedChunk> {
    use format::Mode;
    let mut records = Vec::new();
    let (consumed, cycles) = rans::decode_records(
        chunk,
        mode.alphabet_bits(),
        blocks,
        mode.symbols_per_block(),
        &mut records,
    )?;
    let (blocks, dictionary_refs) = match mode {
        Mode::Bc1 => {
            let r = bc1::assemble_records(
                &records,
                blocks,
                window,
                quads,
                bc1::IndexHistory::default_table(),
            );
            if r.unfitted_blocks != 0 {
                return None;
            }
            (r.blocks, r.prestart_refs)
        }
        Mode::Bc7 => {
            let r = bc7::assemble_records(&records, blocks, bc7::Tables::default_table())?;
            (r.blocks, r.dictionary_refs)
        }
        Mode::Bc6h => {
            let tables = bc6h_tables.unwrap_or_else(|| bc6h::Tables::default_table());
            let r = bc6h::assemble_records(&records, blocks, tables)?;
            (r.blocks, r.dictionary_refs)
        }
        mode => {
            let r = bcn::assemble_records(&records, blocks, bcn::Tables::default_for(mode)?)?;
            (r.blocks, r.dictionary_refs)
        }
    };
    Some(DecodedChunk {
        blocks,
        dictionary_refs,
        unfitted_blocks: 0,
        consumed,
        cycles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use format::Mode;

    #[test]
    fn record_path_matches_the_lane_path() {
        let (window, quads) = (
            bc1::Window::default_table(),
            bc1::QuadTable::default_table(),
        );
        let mut rng = encode::Rng(0x2ec0);
        for mode in Mode::ALL {
            let mut taken = 0;
            for (seed, blocks) in [(1, 1), (2, 17), (3, 256), (4, 1000), (5, 4096)] {
                let (stream, _) = encode::synthetic(mode, seed, blocks, 300);
                let mut inputs = vec![stream.clone(), stream[..stream.len() - 1].to_vec()];
                for _ in 0..16 {
                    let mut damaged = stream.clone();
                    let at = rng.below(stream.len() as u64) as usize;
                    damaged[at] ^= 1 << rng.below(8);
                    inputs.push(damaged);
                }
                let mut padded = stream.clone();
                padded.extend([0, 0, 0, 7]);
                inputs.push(padded);
                for input in &inputs {
                    let lanes = decode_chunk_lanes(mode, input, blocks, &window, &quads, None);
                    let Some(fast) =
                        decode_chunk_records(mode, input, blocks, &window, &quads, None)
                    else {
                        continue;
                    };
                    taken += 1;
                    let lanes = lanes.expect("the record path takes only chunks that decode");
                    assert_eq!(
                        (
                            fast.blocks,
                            fast.dictionary_refs,
                            fast.unfitted_blocks,
                            fast.consumed,
                            fast.cycles
                        ),
                        (
                            lanes.blocks,
                            lanes.dictionary_refs,
                            lanes.unfitted_blocks,
                            lanes.consumed,
                            lanes.cycles
                        ),
                        "{mode:?}, {blocks} blocks"
                    );
                }
            }
            if rans::decode_records(&[0], &[0], 1, 1, &mut Vec::new()).is_some()
                || cfg!(target_arch = "x86_64")
            {
                assert!(
                    taken >= 5,
                    "{mode:?}: the record path decoded only {taken} chunks"
                );
            }
        }
    }
}
