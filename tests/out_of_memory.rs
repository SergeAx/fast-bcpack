// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! `decode` where large allocations fail: its usual result or a typed error, never an abort.

use fast_bcpack::{decode, encode, format::Mode};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// The scalar decoder's tables; the decoders' other fixed allocations are smaller.
const LARGE: usize = 1 << 16;

struct Failing;

thread_local! {
    /// Bit n: this thread's large allocation n from now fails.
    static FAIL: Cell<u64> = const { Cell::new(0) };
    static FAILED: Cell<bool> = const { Cell::new(false) };
}

// SAFETY: every call goes to the system allocator unchanged, or fails.
unsafe impl GlobalAlloc for Failing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= LARGE {
            let fail = FAIL.try_with(|f| f.replace(f.get() >> 1) & 1 != 0);
            if fail.unwrap_or(false) {
                FAILED.set(true);
                return std::ptr::null_mut();
            }
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static FAILING: Failing = Failing;

#[test]
fn a_failed_allocation_is_a_typed_error() {
    let t = encode::tables(1);
    for mode in Mode::ALL {
        // The output is as small as an allocation that fails, and the other
        // buffers are larger.
        let blocks = LARGE / mode.block_bytes();
        let (stream, _) = encode::synthetic(mode, 9, blocks, 300, &t);
        let bc = mode.codec() / 4;
        // The cut stream goes through every decoder, the scalar one last. That
        // one keeps its tables once they are built, so the cut stream is first.
        for cut in [true, false] {
            let src = &stream[..stream.len() >> u32::from(cut)];
            // A thread of its own: `decode` keeps its records between calls.
            let run = |fail: u64| {
                let decoded = || {
                    let mut dst = vec![7; LARGE];
                    FAIL.set(fail);
                    let result = decode(bc, src, &mut dst, &t);
                    FAIL.set(0);
                    (result, dst, FAILED.get())
                };
                std::thread::scope(|s| s.spawn(decoded).join().unwrap())
            };
            let mut runs = Vec::new();
            // Every allocation from n on fails, until the decode makes no more than n.
            for n in 0.. {
                runs.push(run(u64::MAX << n));
                if !runs[n].2 {
                    break;
                }
            }
            // The records fail, and every choice of the next three: the symbols
            // of the vector and of the scalar decoder, and the output.
            runs.extend((1..16).step_by(2).map(run));
            let (usual, want, _) = run(0);
            match &usual {
                Ok(()) => assert!(!cut, "{mode:?}: half a stream decoded"),
                Err(e) => assert!(cut && !e.is_out_of_memory(), "{mode:?}: {e}"),
            }
            let mut refused = 0;
            for (result, dst, _) in &runs {
                if *result == usual {
                    assert!(*dst == want, "{mode:?}, cut {cut}");
                    continue;
                }
                let e = result.as_ref().unwrap_err();
                assert!(e.is_out_of_memory(), "{mode:?}, cut {cut}: {e}");
                assert!(dst.iter().all(|&b| b == 7), "{mode:?}: a refusal wrote");
                refused += 1;
            }
            assert!(refused != 0, "{mode:?}, cut {cut}: no allocation mattered");
        }
    }
}
