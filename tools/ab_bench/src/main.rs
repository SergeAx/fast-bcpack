// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! Decode speed of this checkout against another version, on synthetic chunks
//! (no game data). The two take turns, so that a change of the machine's speed
//! hits both, and their outputs are compared.
//!
//! The other version is a checkout in `target/base` with a version number of
//! its own, which Cargo needs to tell the two apart:
//!
//! ```bash
//! git worktree add --detach target/base origin/master
//! sed -i '0,/^version = .*/s//version = "0.0.1-base"/' target/base/Cargo.toml
//! cargo run --release --manifest-path tools/ab_bench/Cargo.toml
//! ```
use base::encode::Fragment;
use base::format::Mode;
use std::time::Instant;

const BLOCKS: usize = 16_384;
const ROUNDS: usize = 60;

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// A BC6H chunk whose blocks all have mode `m`: random modes, as the other
/// chunk has, are the worst case of a decoder that branches on them.
fn bc6h_of_mode(m: u16, fragment: usize, tables: &base::Tables) -> Vec<u8> {
    let mut lanes = base::encode::synthetic(Mode::Bc6h, 7, BLOCKS, fragment, tables).1;
    lanes[15].iter_mut().step_by(2).for_each(|s| *s = m);
    let fragments = |symbols: &Vec<u16>| {
        let part = |s: &[u16]| Fragment {
            symbols: s.to_vec(),
            q: 7,
            z: 0,
        };
        symbols.chunks(fragment).map(part).collect()
    };
    let lanes: Vec<Vec<Fragment>> = lanes.iter().map(fragments).collect();
    base::encode::encode_lanes(Mode::Bc6h.alphabet_bits(), &lanes).unwrap()
}

fn main() {
    let tables = base::encode::tables(1);
    let work_tables = work::encode::tables(1);
    let mut cases = Vec::new();
    for (k, mode) in Mode::ALL.into_iter().enumerate() {
        // The BC7 modes a chunk's blocks have; the other formats have no such choice.
        let choices: &[(&str, &[u8])] = match mode {
            Mode::Bc7 => &[
                ("bc7, all modes", &[0, 1, 2, 3, 4, 5, 6, 7]),
                ("bc7, mode 6", &[6]),
                ("bc7, modes 1 and 6", &[1, 6]),
                ("bc7, modes 4 and 5", &[4, 5]),
            ],
            Mode::Bc6h => &[("bc6h, all modes", &[])],
            _ => &[(mode.name(), &[])],
        };
        for &(name, modes) in choices {
            let mut bc7 = tables.bc7.clone();
            for c in &mut bc7.control {
                *c = c.filter(|c| modes.contains(&c.mode));
            }
            for fragment in [4096, 300] {
                let stream = base::encode::synthetic_with(mode, 7, BLOCKS, fragment, &bc7).0;
                let size = BLOCKS * mode.block_bytes();
                cases.push((name, fragment, k as u8 + 1, size, stream));
            }
        }
    }
    for (name, m) in [("bc6h, mode 2", 2), ("bc6h, mode 10", 10)] {
        for fragment in [4096, 300] {
            let stream = bc6h_of_mode(m, fragment, &tables);
            cases.push((name, fragment, 6, BLOCKS * 16, stream));
        }
    }
    println!("| Format | Fragments up to | Base, MB/s | This, MB/s | Ratio |");
    println!("|---|---|---|---|---|");
    for (name, fragment, bc, size, stream) in cases {
        let (mut a, mut b) = (vec![0u8; size], vec![0u8; size]);
        let (mut base_times, mut work_times) = (Vec::new(), Vec::new());
        for round in 0..ROUNDS {
            for turn in 0..2 {
                let start = Instant::now();
                if (round + turn) % 2 == 0 {
                    base::decode(bc, &stream, &mut a, &tables).unwrap();
                    base_times.push(start.elapsed().as_secs_f64());
                } else {
                    work::decode(bc, &stream, &mut b, &work_tables).unwrap();
                    work_times.push(start.elapsed().as_secs_f64());
                }
            }
        }
        assert!(a == b, "{name}: the outputs differ");
        let speed = |times| size as f64 / 1e6 / median(times);
        let (base, work) = (speed(base_times), speed(work_times));
        println!(
            "| {name} | {fragment} | {base:.1} | {work:.1} | {:.3} |",
            work / base
        );
    }
}
