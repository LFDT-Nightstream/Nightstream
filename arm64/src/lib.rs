#![no_std]
#![cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_feature = "neon"
))]

use core::mem::{offset_of, size_of};
use pgl_arith::{E, Fq, Q};

const _: () = {
    assert!(Q == u64::MAX - 58);
    assert!(size_of::<E>() == 16);
    assert!(offset_of!(E, re) == 0 && offset_of!(E, im) == 8);
};

/// Bind adjacent `[witness, weight]` pairs at `challenge` into the first half of
/// `entries`. For each two resulting rows `[w₀, g₀]` and `[w₁, g₁]`, accumulate
/// w₀g₀ and (w₁ − w₀)(g₁ − g₀). Returns the two sums in that order.
///
/// # Panics
///
/// Panics unless the input consists of whole groups of four and has at most 2¹⁴ rows.
pub fn bind_and_sum(entries: &mut [[E; 2]], challenge: E) -> [E; 2] {
    assert!(entries.len().is_multiple_of(4) && entries.len() <= 1 << 14);
    if entries.is_empty() {
        return [E::ZERO; 2];
    }
    let mut sums = [[0u64; 3]; 4];
    // SAFETY: Each iteration reads four rows before writing two into the same
    // slice's prefix. The layout assertions pin both transparent Fq words.
    // The loop uses only the declared registers and no stack space.
    unsafe {
        core::arch::asm!(
            include_str!("affine.s"),
            include_str!("bind.s"),
            inout("x0") entries.as_mut_ptr() => _,
            inout("x1") entries.len() / 4 => _,
            in("x2") challenge.re.get(),
            in("x3") challenge.im.get(),
            in("x4") (challenge.im + challenge.im).get(),
            out("x5") _, out("x6") _, out("x7") _, out("x8") _,
            out("x9") _, out("x10") _, out("x11") _, out("x12") _,
            out("x13") _, out("x14") _,
            out("x15") sums[0][0], out("x16") sums[0][1], out("x17") sums[0][2],
            out("x20") sums[1][0], out("x21") sums[1][1], out("x22") sums[1][2],
            out("x23") sums[2][0], out("x24") sums[2][1], out("x25") sums[2][2],
            out("x26") sums[3][0], out("x27") sums[3][1], out("x28") sums[3][2],
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            options(nostack, raw)
        );
    }
    let [constant_re, constant_im, quadratic_re, quadratic_im] = sums.map(|[lo, hi, carries]| {
        Fq::from_u160(u128::from(lo) | (u128::from(hi) << 64), carries as u32)
    });
    [
        E {
            re: constant_re,
            im: constant_im,
        },
        E {
            re: quadratic_re,
            im: quadratic_im,
        },
    ]
}

/// Write each input multiplied by `factor` to the corresponding output.
///
/// # Panics
///
/// Panics if the slices differ in length.
pub fn scale(input: &[E], factor: E, out: &mut [E]) {
    transform::<false>(input, factor, out);
}

/// Write `a + (b - a) * challenge` for each consecutive pair `[a, b]`.
///
/// # Panics
///
/// Panics unless the input has exactly twice as many elements as the output.
pub fn bind_pairs(input: &[E], challenge: E, out: &mut [E]) {
    transform::<true>(input, challenge, out);
}

fn transform<const BIND: bool>(input: &[E], factor: E, out: &mut [E]) {
    assert_eq!(input.len(), out.len() << usize::from(BIND));
    if out.is_empty() {
        return;
    }
    // SAFETY: The checked lengths give each result one input E (two when binding)
    // to read and one disjoint E to write. Layout is checked above. The loop
    // uses only the declared registers and does not touch the stack.
    unsafe {
        core::arch::asm!(
            include_str!("affine.s"),
            "mov x6, #59",
            "dup v0.2d, x6",
            "movi v5.2s, #59",
            "tbz x1, #0, 2f",
            "pgl_affine v16, 0, 16, {bind}",
            "add x0, x0, #{stride}",
            "str q16, [x5], #16",
            "subs x1, x1, #1",
            "b.eq 3f",
            ".p2align 4",
            "2:",
            "pgl_affine v16, 0, 16, {bind}",
            "pgl_affine v17, {stride}, {next}, {bind}",
            "add x0, x0, #{step}",
            "stp q16, q17, [x5], #32",
            "subs x1, x1, #2",
            "b.ne 2b",
            "3:",
            ".purgem pgl_coordinate",
            ".purgem pgl_affine",
            bind = const BIND as u8,
            next = const 16 + (16 << BIND as usize),
            step = const 32 << BIND as usize,
            stride = const size_of::<E>() << (BIND as usize),
            inout("x0") input.as_ptr() => _,
            inout("x1") out.len() => _,
            in("x2") factor.re.get(),
            in("x3") factor.im.get(),
            in("x4") (factor.im + factor.im).get(),
            inout("x5") out.as_mut_ptr() => _,
            out("x6") _, out("x7") _, out("x8") _, out("x9") _, out("x10") _,
            out("x11") _, out("x12") _, out("x13") _, out("x14") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v16") _, out("v17") _,
            options(nostack)
        );
    }
}
