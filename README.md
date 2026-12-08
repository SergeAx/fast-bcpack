# bcpack-rs

Decoder for **BCPack**, the rANS entropy codec that the Xbox Series X|S Media Decompression Unit (MDU) uses for block-compressed (`BC1`-`BC7`) textures. A Rust library that turns a chunk's entropy-coded bytes back into BCn blocks.

<p align="center">
  <a href="https://discord.gg/CjcDBg3nf"><img src="https://img.shields.io/badge/Join%20the%20Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Discord" height="36" /></a>
  <br />
  <sub>Questions, previews, bug reports and format research. Come say hi.</sub>
</p>

Source is offered under `MIT OR Apache-2.0`. The repository contains no game data; committed tests use synthetic streams.

## Status

**BC1, BC3, BC4, BC5, BC6H and BC7 decode when the required table entries are available.** BC6H presets are bundled alongside the other format tables.

| Part | Status |
|---|---|
| Entropy layer (rANS) | **Exact.** Microsoft's MDU tables from the public [`silicon-rans`](https://github.com/microsoft/silicon-rans) Verilog (MIT), a clock-for-clock port of its lane decoder, bytes fed in lane order (8 per clock) with all lanes (12 or 16) in lockstep. Every lane must consume exactly its byte budget and end in a legal state, so a wrong rule fails loudly |
| BC1 (`bcpack::bc1`) | Complete bundled endpoint/index presets and all 256 quadrant ranks, including corrected ranks 229, 235, 247 and 248. Pre-chunk index references are reconstructed; incomplete caller overrides still refuse affected chunks. |
| BC3, BC4, BC5 (`bcpack::bcn`) | Block reconstruction and bundled pair/quadrant/dictionary tables. The audit compared 3 BC3, 77 BC4 and 13 BC5 chunks byte for byte with independent SDK results; all agreed. |
| BC7 (`bcpack::bc7`) | Block reconstruction, controls and dictionary support. All 28 replayed audit chunks agreed byte for byte with independent SDK results. Unknown controls or dictionary precision cause refusal. |
| BC6H (`bcpack::bc6h`) | Native reconstruction of all 14 modes, endpoint/index prediction and bundled histories. |

High-level `decode` / `decode_chunk` refuse unknown dependencies. Low-level `assemble` remains a diagnostic API: callers must inspect its unknown counts before using the bytes.

## Usage

Ports that decode BCPack ship the format's constant tables as one file, `bcpack-tables.bin` (77,982 bytes). Pass it to `Tables::parse`, then decode a stream into a buffer whose length gives the block count:

```rust
let tables = bcpack::Tables::parse(&std::fs::read("bcpack-tables.bin")?)?;
let mut blocks = vec![0u8; block_count * 16]; // 8 bytes a block for BC1 and BC4
bcpack::decode(7, &chunk, &mut blocks, &tables)?; // BC number: 1, 3, 4, 5, 6 (BC6H) or 7
```

The format modules decode with the bundled tables:

```rust
// BC1 (8 bytes per block)
let window = bcpack::bc1::Window::default_table();
let quads = bcpack::bc1::QuadTable::default_table();
let bc1_out = bcpack::bc1::decode(&chunk, blocks, &window, &quads)?; // blocks * 8 bytes

// BC3 / BC4 / BC5 (`unpacked_len` is the chunk's virtual byte length)
let bc5_tables = bcpack::bcn::Tables::default_for(bcpack::format::Mode::Bc5).unwrap();
let bc5_out = bcpack::bcn::decode(&chunk, unpacked_len, bc5_tables)?;

// BC6H (bundled presets; optional overrides use Tables::from_json)
let bc6h_out = bcpack::bc6h::decode(
    &chunk, unpacked_len, bcpack::bc6h::Tables::default_table(),
)?;

// BC7 (`unpacked_len` is the chunk's virtual byte length)
let bc7_tables = bcpack::bc7::Tables::default_table();
let bc7_out = bcpack::bc7::decode(&chunk, unpacked_len, bc7_tables)?;
```

## Layout

- `src/rans.rs`: the clocked MDU rANS decoder (12 or 16 lanes; a reference version generic over the byte source, and a fast slice version; tests check they agree)
- `src/format.rs`: mode metadata (BC1/BC3/BC4/BC5/BC6H/BC7), lane widths, back-reference and dictionary addressing
- `src/bc1.rs`: lane symbols to BC1 blocks (back references, preset window, quadrant codebook)
- `src/bcn.rs`: lane symbols to BC3, BC4 and BC5 blocks (pair ranks, BC3 quadrant ranks, 255-entry dictionaries)
- `src/bc6h.rs`, `src/bc6h_layout.rs`: BC6H reconstruction and public field layouts
- `src/bc7.rs`: lane symbols to BC7 blocks (control codes, 255-entry dictionary, BC7 block pack/unpack)
- `src/encode.rs`: synthetic stream encoder for tests (reverse rANS per fragment, interleaved by replaying the feeder)
- `src/tables.rs`: generated from `mdu_minirans.v` by `tools/gen_tables.py`
- `data/`: built-in constant tables (`bc1_window.json`, `bc1_quad_table.json`, `bc1_index_history.json`, `bc3.json`, `bc4.json`, `bc5.json`, `bc6h.json`, `bc7.json`)

## Tests

```bash
cargo test --locked --release
```

The tests check the Verilog table checksum, that the reciprocal inverse equals exact division for every model and cf, synthetic round trips through the encoder (random symbols, all 16 models, alphabet narrowing, 2- and 3-byte headers, multi-fragment lanes, padding, truncation), that the fast and reference decoders agree clock for clock, the block assembly on hand-built cases, and golden SHA-256 hashes of decoded synthetic output. Synthetic tests show the decoder is self-consistent; independent SDK agreement is limited to the audit cases above.

## Credits

- Microsoft [`silicon-rans`](https://github.com/microsoft/silicon-rans) (MIT): the reference MDU rANS decoder and its exact model tables. See `THIRD_PARTY_NOTICES.md`. The same design is described in patent US11234023B2.
- SixNG format notes (holdmysocks, walkthestars, TrinitronClient and contributors): RDS5/ETPF container, chunk table, Gfx10 layouts, BCPack header observations.
- Xbox2Windows (R0Y00) and MarlomMedeiros' corpus-wide BCPack measurements (issue #15): fixed 8-byte rounds, demand-driven refills, the 2/3-byte length flag, lane-dependent constant models.
- Leonida (Kam471): per-codec chunk counts and size statistics across all pools.

## Related projects

- [Percy6Stars](https://github.com/Ahmet-Dedeler/Percy6Stars): RPF9/TTPF archive explorer for macOS and Windows
- [awesome-gta6-reverse-engineering](https://github.com/Ahmet-Dedeler/awesome-gta6-reverse-engineering): every open-source GTA VI reverse engineering project in one list
- [rage9-re](https://github.com/Ahmet-Dedeler/rage9-re): `script.rpf` and `anim.rpf` decoder with glTF export
- [bink-player-mac](https://github.com/Ahmet-Dedeler/bink-player-mac): Bink 2 (`.bk2`) video player for macOS
- [weather-study](https://github.com/Ahmet-Dedeler/weather-study): WebGL2 weather and timecycle visualizer

Questions, previews and format research: [join the Discord](https://discord.gg/CjcDBg3nf).
