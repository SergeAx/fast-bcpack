// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit bcpack-rs in your README.
use bcpack::{decode, encode, format::Mode, Tables, TABLES_SIZE};

const RANKS: usize = 128 * 9 * 2;
const CONTROLS: usize = RANKS + 256 + 64 + 256 + 64 + 64;
const BC1: usize = CONTROLS + 512 * 2;
const BC3: usize = BC1 + 255 * 22;
const BC6H: usize = BC3 + 255 * (40 + 18 + 36);
const BC7: usize = BC6H + 255 * 58;

fn refused(bytes: &[u8]) -> String {
    Tables::parse(bytes).err().expect("refused").to_string()
}

#[test]
fn synthetic_file_parses() {
    let file = encode::synthetic_tables(1);
    assert_eq!((file.len(), TABLES_SIZE), (77_982, 77_982));
    assert_eq!(BC7 + 255 * 116, TABLES_SIZE);
    Tables::parse(&file).unwrap();
}

#[test]
fn malformed_files_are_refused() {
    let file = encode::synthetic_tables(2);
    assert!(refused(&file[1..]).contains("wrong size"));
    let mut wrong = file.clone();
    wrong[2] ^= 1;
    assert!(refused(&wrong).contains("rANS models"));
    let mut wrong = file.clone();
    let code = (0..512)
        .find(|c| file[CONTROLS + 2 * c..][..2] == [0, 0])
        .unwrap();
    wrong[CONTROLS + 2 * code] = 0xc8;
    assert!(refused(&wrong).contains("BC7 control"));
    let mut wrong = file.clone();
    wrong[BC1] = 32;
    assert!(refused(&wrong).contains("BC1 dictionary"));
    let mut wrong = file.clone();
    wrong[BC3 + 1] = 64;
    assert!(refused(&wrong).contains("BC3 dictionary"));
    let mut wrong = file.clone();
    wrong[BC6H + 25] = 0;
    assert!(refused(&wrong).contains("BC6H dictionary entry has no mode"));
    let mut wrong = file.clone();
    wrong[BC7 + 50] = 5;
    assert!(refused(&wrong).contains("BC7 dictionary"));
}

#[test]
fn decode_checks_its_arguments() {
    let tables = Tables::parse(&encode::synthetic_tables(3)).unwrap();
    let (stream, _) = encode::synthetic_bc1(3, 4, 16);
    for (bc, len) in [(0, 32), (2, 64), (8, 64), (1, 0), (1, 12), (3, 40)] {
        let err = decode(bc, &stream, &mut vec![0; len], &tables).unwrap_err();
        assert!(err.to_string().starts_with("BCPack: "), "{err}");
    }
}

#[test]
fn decode_accepts_zero_padding_only() {
    let tables = Tables::parse(&encode::synthetic_tables(4)).unwrap();
    let file = encode::synthetic_tables(4);
    let bc7 = {
        let mut t = bcpack::bc7::Tables::empty();
        for (code, c) in t.control.iter_mut().enumerate() {
            let w = u16::from_le_bytes([file[CONTROLS + 2 * code], file[CONTROLS + 2 * code + 1]]);
            *c = bcpack::bc7::Control::from_word(w);
        }
        t
    };
    for mode in Mode::ALL {
        let bc = mode.name()[2..3].parse().unwrap();
        let (stream, _) = encode::synthetic(mode, 4, 300, 64, &bc7);
        let mut out = vec![0; 300 * mode.block_bytes()];
        decode(bc, &stream, &mut out, &tables).unwrap();
        let mut again = vec![0; out.len()];
        let mut padded = stream.clone();
        padded.extend([0; 8]);
        decode(bc, &padded, &mut again, &tables).unwrap();
        assert_eq!(again, out, "{mode:?}");
        padded.push(1);
        assert!(
            decode(bc, &padded, &mut again, &tables).is_err(),
            "{mode:?}"
        );
        assert!(decode(bc, &stream[..stream.len() - 1], &mut again, &tables).is_err());
    }
}

#[test]
fn tables_can_be_shared_between_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<Tables>();
}
