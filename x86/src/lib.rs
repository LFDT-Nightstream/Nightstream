#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::{__m512i, _mm512_reduce_add_epi64};
use core::mem::{offset_of, size_of};
use pgl_arith::{E, Fq, Q};

const _: () = {
    assert!(Q == u64::MAX - 58);
    assert!(size_of::<E>() == 16);
    assert!(offset_of!(E, re) == 0 && offset_of!(E, im) == 8);
};

#[target_feature(enable = "avx512ifma")]
unsafe fn affine<const PAIRS: bool, const BASE: bool>(input: *const u64, factor: E, out: &mut [E]) {
    let x = factor.re;
    let y = factor.im;
    let second = if BASE { y } else { x };
    let shift = Fq::reduce(1 << 32);
    let factors = [
        x,
        second,
        y + y,
        y,
        x * shift,
        second * shift,
        (y + y) * shift,
        y * shift,
    ];
    // SAFETY: The caller checks IFMA and supplies disjoint input and output.
    // Each batch writes four E and reads four E, eight Fq or eight E according
    // to the specialization. The factor table holds four 16-byte broadcasts.
    unsafe {
        core::arch::asm!(
            include_str!("scale.s"),
            input = inout(reg) input => _,
            output = inout(reg) out.as_mut_ptr() => _,
            count = inout(reg) out.len()/4 => _,
            pairs = const PAIRS as u8, base = const BASE as u8,
            factors = in(reg) factors.as_ptr(),
            offset = in(reg) 59u64,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("k1") _,
            options(nostack)
        );
    }
}

/// Writes each element of `input` multiplied by `factor` to `out`.
///
/// # Panics
///
/// Panics when the slice lengths differ.
pub fn scale(input: &[E], factor: E, out: &mut [E]) {
    assert_eq!(input.len(), out.len());
    let mut start = 0;
    if input.len() >= 16 && std::is_x86_feature_detected!("avx512ifma") {
        // SAFETY: IFMA is available and the checked slices contain whole batches.
        unsafe { affine::<false, false>(input.as_ptr().cast(), factor, out) }
        start = input.len() / 4 * 4;
    }
    for (v, dst) in input[start..].iter().zip(&mut out[start..]) {
        *dst = *v * factor;
    }
}

/// Writes `a + (b - a) * challenge` for each adjacent pair of extension elements.
///
/// # Panics
///
/// Panics unless input contains exactly two entries per output.
pub fn bind_pairs(input: &[E], challenge: E, out: &mut [E]) {
    let (pairs, tail) = input.as_chunks::<2>();
    assert!(tail.is_empty() && pairs.len() == out.len());
    let mut start = 0;
    if out.len() >= 16 && std::is_x86_feature_detected!("avx512ifma") {
        // SAFETY: IFMA is available and each full batch has eight E inputs and four E outputs.
        unsafe { affine::<true, false>(input.as_ptr().cast(), challenge, out) }
        start = out.len() / 4 * 4;
    }
    for (&[a, b], dst) in pairs[start..].iter().zip(&mut out[start..]) {
        *dst = a.fused_lerp(b, challenge);
    }
}

/// Interpolates adjacent base-field pairs at an extension-field challenge.
///
/// # Panics
///
/// Panics unless input contains exactly two entries per output.
pub fn bind_base_pairs(input: &[Fq], challenge: E, out: &mut [E]) {
    let (pairs, tail) = input.as_chunks::<2>();
    assert!(tail.is_empty() && pairs.len() == out.len());
    let mut start = 0;
    if out.len() >= 16 && std::is_x86_feature_detected!("avx512ifma") {
        // SAFETY: IFMA is available and each full batch has eight Fq inputs and four E outputs.
        unsafe { affine::<true, true>(input.as_ptr().cast(), challenge, out) }
        start = out.len() / 4 * 4;
    }
    for (&[a, b], dst) in pairs[start..].iter().zip(&mut out[start..]) {
        *dst = E::fused_lerp_base(a, b, challenge);
    }
}

/// Returns the sum of pairwise extension-field products.
///
/// # Panics
///
/// Panics if the input lengths differ.
pub fn dot(left: &[E], right: &[E]) -> E {
    assert_eq!(left.len(), right.len());
    left.chunks(1 << 16)
        .zip(right.chunks(1 << 16))
        .fold(E::ZERO, |sum, (a, b)| {
            let (r0, r1, r2, i0, i1, i2): (u64, u64, u64, u64, u64, u64);
            // SAFETY: Both chunks have the same nonzero length. Each step reads
            // exactly one E from each input. At most 3 * 2^16 products per
            // coordinate fit in three words, with the top word below 2^32.
            unsafe {
                core::arch::asm!(
                    include_str!("dot.s"),
                    a = inout(reg) a.as_ptr() => _, b = inout(reg) b.as_ptr() => _,
                    n = inout(reg) a.len() => _,
                    r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2,
                    i0 = out(reg) i0, i1 = out(reg) i1, i2 = out(reg) i2,
                    out("rax") _, out("rdx") _,
                    options(nostack, readonly, pure)
                );
            }
            let reduce =
                |lo, mid, hi| Fq::from_u160(u128::from(lo) | (u128::from(mid) << 64), hi as u32);
            sum + E {
                re: reduce(r0, r1, r2),
                im: reduce(i0, i1, i2),
            }
        })
}

#[target_feature(enable = "avx512ifma")]
unsafe fn vector_products<const EXTENSION: bool>(a: *const Fq, b: &[Fq]) -> [__m512i; 3] {
    use core::arch::x86_64::_mm512_setr_epi64;
    let (lo, mid, hi): (__m512i, __m512i, __m512i);
    let batch = if EXTENSION { 4 } else { 8 };
    let lanes = if EXTENSION {
        _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3)
    } else {
        core::arch::x86_64::_mm512_setzero_si512()
    };
    // SAFETY: The caller supplies 32 to 1024 elements in both inputs.
    // Each full batch loads eight words from a and four or eight from b.
    unsafe {
        core::arch::asm!(
            include_str!("base.s"),
            a = inout(reg) a => _, b = inout(reg) b.as_ptr() => _,
            count = inout(reg) b.len()/batch => _, extension = const EXTENSION as u8,
            out("zmm0") lo, out("zmm1") mid, out("zmm2") _, out("zmm3") _, out("zmm4") hi,
            out("zmm5") _, out("zmm6") _, out("zmm7") _, out("zmm8") _, out("zmm9") _, out("zmm10") _,
            in("zmm11") lanes,
            options(nostack, readonly, pure)
        );
    }
    [lo, mid, hi]
}

#[inline(never)]
fn from_limbs([lo, mid, hi]: [u64; 3]) -> Fq {
    let mask = (1u64 << 52) - 1;
    let mid = mid + (lo >> 52);
    let hi = hi + (mid >> 52);
    let word = u128::from(lo & mask) | (u128::from(mid & mask) << 52) | (u128::from(hi) << 104);
    Fq::from_u160(word, (hi >> 24) as u32)
}

#[target_feature(enable = "avx512ifma")]
unsafe fn base_vectors(a: &[Fq], b: &[Fq]) -> Fq {
    // SAFETY: Each coefficient is paired with one base element and IFMA is enabled.
    let [lo, mid, hi] = unsafe { vector_products::<false>(a.as_ptr(), b) };
    from_limbs([
        _mm512_reduce_add_epi64(lo) as u64,
        _mm512_reduce_add_epi64(mid) as u64,
        _mm512_reduce_add_epi64(hi) as u64,
    ])
}

#[target_feature(enable = "avx512ifma")]
unsafe fn extension_vectors(a: &[E], b: &[Fq]) -> E {
    use core::arch::x86_64::*;
    #[target_feature(enable = "avx512ifma")]
    fn sum(x: __m512i) -> [u64; 2] {
        let halves = _mm256_add_epi64(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x));
        let total = _mm_add_epi64(
            _mm256_castsi256_si128(halves),
            _mm256_extracti128_si256::<1>(halves),
        );
        [
            _mm_cvtsi128_si64(total) as u64,
            _mm_extract_epi64::<1>(total) as u64,
        ]
    }
    // SAFETY: Each E has two consecutive words. Duplicating one coefficient
    // per pair keeps real and imaginary products in separate lanes.
    let [lo, mid, hi] = unsafe { vector_products::<true>(a.as_ptr().cast(), b) };
    let [[r0, i0], [r1, i1], [r2, i2]] = [sum(lo), sum(mid), sum(hi)];
    E {
        re: from_limbs([r0, r1, r2]),
        im: from_limbs([i0, i1, i2]),
    }
}

/// Returns the sum of extension-field values scaled by their base-field weights.
///
/// # Panics
///
/// Panics if the input lengths differ.
pub fn weighted_sum(values: &[E], weights: &[Fq]) -> E {
    assert_eq!(values.len(), weights.len());
    if values.len() < 32 {
        return scalar_weighted_sum(values, weights);
    }
    let vector = std::is_x86_feature_detected!("avx512ifma");
    let mut total = E::ZERO;
    for (a, b) in values.chunks(1024).zip(weights.chunks(1024)) {
        let mut first = 0;
        if vector && a.len() >= 32 {
            // SAFETY: IFMA is present and this block contains 32 to 1024 pairs.
            total += unsafe { extension_vectors(a, b) };
            first = a.len() / 4 * 4;
        }
        if first < a.len() {
            total += scalar_weighted_sum(&a[first..], &b[first..]);
        }
    }
    total
}

fn scalar_weighted_sum(a: &[E], b: &[Fq]) -> E {
    let mut sums = [0u128; 2];
    let mut carries = [0u32; 2];
    for (&row, &weight) in a.iter().zip(b) {
        for (i, v) in [row.re, row.im].into_iter().enumerate() {
            let term = u128::from(v.get()) * u128::from(weight.get());
            let (next, c) = sums[i].overflowing_add(term);
            sums[i] = next;
            carries[i] += u32::from(c);
        }
    }
    E {
        re: Fq::from_u160(sums[0], carries[0]),
        im: Fq::from_u160(sums[1], carries[1]),
    }
}

/// Returns the sum of the pairwise products of two base-field slices.
///
/// # Panics
///
/// Panics when the slice lengths differ.
pub fn base_dot(a: &[Fq], b: &[Fq]) -> Fq {
    assert_eq!(a.len(), b.len());
    let mut total = Fq::ZERO;
    for (x, y) in a.chunks(1024).zip(b.chunks(1024)) {
        let mut start = 0;
        if x.len() >= 32 && std::is_x86_feature_detected!("avx512ifma") {
            // SAFETY: IFMA is present and this block contains 32 to 1024 pairs.
            total += unsafe { base_vectors(x, y) };
            start = x.len() / 8 * 8;
        }
        total += scalar(&x[start..], &y[start..]);
    }
    total
}
fn scalar(a: &[Fq], b: &[Fq]) -> Fq {
    let mut sum = 0u128;
    let mut carries = 0u32;
    for (&x, &y) in a.iter().zip(b) {
        let (next, c) = sum.overflowing_add(u128::from(x.get()) * u128::from(y.get()));
        sum = next;
        carries += u32::from(c);
    }
    Fq::from_u160(sum, carries)
}

/// Returns four weighted sums of `w³ − w`. For each pair `(a, b)` in `values`,
/// use `w = a + t * (b - a)` at `t = 0, 1, 2, 3` with the corresponding weight.
///
/// # Panics
///
/// Panics unless `values` contains exactly two entries per weight.
pub fn lane_sums(values: &[E], weights: &[E]) -> [E; 4] {
    assert!(values.len().is_multiple_of(2) && values.len() / 2 == weights.len());
    let mut total = [E::ZERO; 4];
    for (z, h) in values.chunks(512).zip(weights.chunks(256)) {
        let mut start = 0;
        if h.len() >= 16 && std::is_x86_feature_detected!("avx512ifma") {
            // SAFETY: IFMA is present, with two inputs per weight and 16 to 256 weights.
            let block = unsafe { lane_vectors(z, h) };
            for (dst, x) in total.iter_mut().zip(block) {
                *dst += x;
            }
            start = h.len() / 4 * 4;
        }
        for (&[a, b], &weight) in z[2 * start..].as_chunks::<2>().0.iter().zip(&h[start..]) {
            let mut w = a;
            let delta = b - a;
            for dst in &mut total {
                *dst += weight * w * (w.square() - E::ONE);
                w += delta;
            }
        }
    }
    total
}

#[target_feature(enable = "avx512ifma")]
unsafe fn lane_vectors(z: &[E], h: &[E]) -> [E; 4] {
    let mut out = [[[0u64; 8]; 3]; 4];
    // SAFETY: Each iteration reads eight E and four weights in complete batches.
    // The twelve disjoint 64-byte stores cover the entire output. Each of the
    // three radix-2^52 sums receives at most 6 * 256 terms below 2^52.
    unsafe {
        core::arch::asm!(
            include_str!("lane.s"),
            z = inout(reg) z.as_ptr() => _,
            h = inout(reg) h.as_ptr() => _,
            n = inout(reg) h.len() / 4 => _,
            out = in(reg) out.as_mut_ptr(),
            offset = in(reg) 59u64,
            odd = in(reg) 0xaau32,
            out("k1") _, out("k2") _, out("k3") _,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
            out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
            out("zmm28") _,
            options(nostack)
        );
    }
    out.map(|bands| {
        let sum = |i: usize| from_limbs(bands.map(|v| v[i] + v[i + 2] + v[i + 4] + v[i + 6]));
        E {
            re: sum(0),
            im: sum(1),
        }
    })
}
