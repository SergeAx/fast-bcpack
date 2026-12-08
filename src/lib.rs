// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
//! Decoder for Xbox Series BCPack texture streams (BC1, BC3, BC4, BC5, BC6H and BC7).
//!
//! BCPack is the rANS entropy layer the Xbox Series MDU puts over BCn blocks.
//! This crate decodes BC1 (`0x04`), BC3 (`0x0C`), BC4 (`0x10`), BC5 (`0x14`),
//! BC6H (`0x18`) and BC7 (`0x1C`) chunks to plain BCn blocks, with the
//! format's constant tables from the file ports already ship
//! (`bcpack-tables.bin`, [`TABLES_SIZE`] bytes):
//!
//! ```no_run
//! let tables = bcpack::Tables::parse(&std::fs::read("bcpack-tables.bin")?)?;
//! let chunk = std::fs::read("chunk.bin")?;
//! let mut blocks = vec![0; 4096 * 8];
//! bcpack::decode(1, &chunk, &mut blocks, &tables)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The format modules also decode with the bundled tables. For BC1 use
//! [`bc1::decode`] with [`bc1::Window::default_table`] and
//! [`bc1::QuadTable::default_table`], for BC3/BC4/BC5 use [`bcn::decode`] with [`bcn::Tables::default_for`], and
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
//! * [`encode`]: a synthetic encoder used by the tests;
//! * [`tables`]: the exact model tables, generated from Microsoft's
//!   MIT-licensed `silicon-rans` Verilog.
//!
//! See bcpack-rs' [spec](https://github.com/Ahmet-Dedeler/bcpack-rs/blob/master/docs/BCPACK_SPEC.md) and
//! [findings](https://github.com/Ahmet-Dedeler/bcpack-rs/blob/master/docs/findings/bc345-bc7.md) for the format and the evidence
//! behind it.

pub mod bc1;
pub mod bc6h;
mod bc6h_layout;
pub mod bc7;
pub mod bcn;
pub mod encode;
pub mod format;
pub mod rans;
mod table_file;
pub mod tables;

pub use table_file::{Tables, TABLES_SIZE};

use std::fmt;

/// The crate's version. Decoded blocks depend on it and on the table file
/// alone, so the two can key a cache of them.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Why a stream or a table file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    pub(crate) fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

impl From<rans::DecodeError> for Error {
    fn from(e: rans::DecodeError) -> Error {
        Error(e.to_string())
    }
}

/// Unpacks `src`, a stream of BC format `bc` (1 and 3-7), into `dst`, whose
/// length gives the block count. Zero padding may follow the stream; a stream
/// that runs out, or has anything else after its end, is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    use format::Mode;
    let mode = match bc {
        1 => Mode::Bc1,
        3 => Mode::Bc3,
        4 => Mode::Bc4,
        5 => Mode::Bc5,
        6 => Mode::Bc6h,
        7 => Mode::Bc7,
        _ => return Err(Error::new("unsupported BC format")),
    };
    let size = mode.block_bytes();
    if dst.is_empty() || !dst.len().is_multiple_of(size) {
        return Err(Error::new(
            "the destination is not a whole number of blocks",
        ));
    }
    let out = decode_set(mode, src, dst.len() / size, tables.set())?;
    dst.copy_from_slice(&out.blocks);
    Ok(())
}

/// A decoded chunk in stored block order, including entropy and rebuild diagnostics.
pub struct DecodedChunk {
    pub blocks: Vec<u8>,
    pub dictionary_refs: usize,
    pub unfitted_blocks: usize,
    pub consumed: usize,
    pub cycles: u64,
}

/// The tables one decode reads.
#[derive(Clone, Copy)]
struct Set<'a> {
    window: &'a bc1::Window,
    quads: &'a bc1::QuadTable,
    history: &'a bc1::IndexHistory,
    bcn: [&'a bcn::Tables; 3],
    packed: [Option<&'a bcn::Packed>; 3],
    bc6h: &'a bc6h::Tables,
    bc7: &'a bc7::Tables,
}

impl Tables {
    fn set(&self) -> Set<'_> {
        Set {
            window: &self.window,
            quads: &self.quads,
            history: &self.history,
            bcn: self.bcn.each_ref(),
            packed: self.packed.each_ref().map(Option::as_ref),
            bc6h: &self.bc6h,
            bc7: &self.bc7,
        }
    }
}

impl<'a> Set<'a> {
    fn bundled(
        window: &'a bc1::Window,
        quads: &'a bc1::QuadTable,
        bc6h_tables: Option<&'a bc6h::Tables>,
    ) -> Set<'a> {
        use format::Mode;
        Set {
            window,
            quads,
            history: bc1::IndexHistory::default_table(),
            bcn: [Mode::Bc3, Mode::Bc4, Mode::Bc5]
                .map(|m| bcn::Tables::default_for(m).expect("BC3/BC4/BC5 tables")),
            packed: [None; 3],
            bc6h: bc6h_tables.unwrap_or_else(|| bc6h::Tables::default_table()),
            bc7: bc7::Tables::default_table(),
        }
    }
}

/// Where BC3, BC4 and BC5 keep their tables in a [`Set`].
fn bcn_slot(mode: format::Mode) -> usize {
    match mode {
        format::Mode::Bc3 => 0,
        format::Mode::Bc4 => 1,
        _ => 2,
    }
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
    decode_set(
        mode,
        chunk,
        blocks,
        Set::bundled(window, quads, bc6h_tables),
    )
}

fn decode_set(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    set: Set<'_>,
) -> Result<DecodedChunk, rans::DecodeError> {
    match decode_chunk_records(mode, chunk, blocks, set) {
        Some(done) => Ok(done),
        None => decode_chunk_lanes(mode, chunk, blocks, set),
    }
}

fn decode_chunk_lanes(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    set: Set<'_>,
) -> Result<DecodedChunk, rans::DecodeError> {
    use format::Mode;
    let lanes = mode.decode_symbols(chunk, blocks)?;
    let (blocks, dictionary_refs, unfitted_blocks) = match mode {
        Mode::Bc6h => {
            let r = bc6h::assemble(&lanes, set.bc6h)?;
            (r.blocks, r.dictionary_refs, 0)
        }
        Mode::Bc1 => {
            let r = bc1::assemble_with_history(&lanes, set.window, set.quads, set.history);
            (r.blocks, r.prestart_refs, r.unfitted_blocks)
        }
        Mode::Bc7 => {
            let r = bc7::assemble(&lanes, set.bc7);
            if r.unknown_controls != 0 {
                return Err(rans::DecodeError::Invalid(format!(
                    "{} unknown BC7 controls",
                    r.unknown_controls
                )));
            }
            (r.blocks, r.dictionary_refs, r.unfitted_blocks)
        }
        mode => {
            let r = bcn::assemble(&lanes, set.bcn[bcn_slot(mode)]);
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

/// [`decode_set`] through one record per block, where the lane decoder can
/// give them; `None` sends the chunk down the general path, which also
/// reports every error.
fn decode_chunk_records(
    mode: format::Mode,
    chunk: &[u8],
    blocks: usize,
    set: Set<'_>,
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
            let r = bc1::assemble_records(&records, blocks, set.window, set.quads, set.history);
            if r.unfitted_blocks != 0 {
                return None;
            }
            (r.blocks, r.prestart_refs)
        }
        Mode::Bc7 => {
            let r = bc7::assemble_records(&records, blocks, set.bc7)?;
            (r.blocks, r.dictionary_refs)
        }
        Mode::Bc6h => {
            let r = bc6h::assemble_records(&records, blocks, set.bc6h)?;
            (r.blocks, r.dictionary_refs)
        }
        mode => {
            let k = bcn_slot(mode);
            let r = bcn::assemble_records(&records, blocks, set.bcn[k], set.packed[k])?;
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
        let synthetic = Tables::parse(&encode::synthetic_tables(0x7ab1e)).unwrap();
        let mut rng = encode::Rng(0x2ec0);
        for (set, mode) in [Set::bundled(&window, &quads, None), synthetic.set()]
            .into_iter()
            .flat_map(|set| Mode::ALL.map(|mode| (set, mode)))
        {
            let mut taken = 0;
            for (seed, blocks) in [(1, 1), (2, 17), (3, 256), (4, 1000), (5, 4096)] {
                let (stream, _) = encode::synthetic(mode, seed, blocks, 300, set.bc7);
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
                    let lanes = decode_chunk_lanes(mode, input, blocks, set);
                    let Some(fast) = decode_chunk_records(mode, input, blocks, set) else {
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
